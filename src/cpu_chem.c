// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/chem.h>
#include <baremetal/eigen.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define CHEM_PI 3.14159265358979323846264338327950288
#define CHEM_SQRT_PI 1.77245385090551602729816748334114518
#define CHEM_TWO_PI_5_2 34.9868366552497256933106669201493263
#define CHEM_INV_SQRT3 0.577350269189625764509148780501957456f

#define CHEM_BOYS_GRID_N 145u
#define CHEM_BOYS_COLS 14u
#define CHEM_BOYS_T_ASYM 36.0f
#define CHEM_DEFAULT_E_TOL 1.0e-6f
#define CHEM_DEFAULT_COMM_TOL 1.0e-5f
#define CHEM_DEFAULT_SCHWARZ_TOL 1.0e-10f
#define CHEM_DEFAULT_DIIS_MAX 8u
#define CHEM_DEFAULT_RHO_TOL 1.0e-12f
#define CHEM_OV_MIN_EIG 1.0e-7f

// Cartesian component ordering for L = 0 (s), L = 1 (p), L = 2 (d).
static const uint8_t k_cart_lx[3][6] = {
    {0, 0, 0, 0, 0, 0},
    {1, 0, 0, 0, 0, 0},
    {2, 1, 1, 0, 0, 0},
};
static const uint8_t k_cart_ly[3][6] = {
    {0, 0, 0, 0, 0, 0},
    {0, 1, 0, 0, 0, 0},
    {0, 1, 0, 2, 1, 0},
};
static const uint8_t k_cart_lz[3][6] = {
    {0, 0, 0, 0, 0, 0},
    {0, 0, 1, 0, 0, 0},
    {0, 0, 1, 0, 1, 2},
};
static const float k_cart_norm[3][6] = {
    {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {CHEM_INV_SQRT3, 1.0f, 1.0f, CHEM_INV_SQRT3, 1.0f, CHEM_INV_SQRT3},
};

// Asymptotic Boys constants c_m = (2m - 1)!! / 2^(m + 1) * sqrt(pi), m = 0..8.
static const double k_boys_asym_f64[9] = {
    0.5 * CHEM_SQRT_PI,
    0.25 * CHEM_SQRT_PI,
    0.375 * CHEM_SQRT_PI,
    0.9375 * CHEM_SQRT_PI,
    3.28125 * CHEM_SQRT_PI,
    14.765625 * CHEM_SQRT_PI,
    81.2109375 * CHEM_SQRT_PI,
    527.87109375 * CHEM_SQRT_PI,
    3959.033203125 * CHEM_SQRT_PI,
};
static const float k_boys_asym_hi[9] = {
    (float)(0.5 * CHEM_SQRT_PI),
    (float)(0.25 * CHEM_SQRT_PI),
    (float)(0.375 * CHEM_SQRT_PI),
    (float)(0.9375 * CHEM_SQRT_PI),
    (float)(3.28125 * CHEM_SQRT_PI),
    (float)(14.765625 * CHEM_SQRT_PI),
    (float)(81.2109375 * CHEM_SQRT_PI),
    (float)(527.87109375 * CHEM_SQRT_PI),
    (float)(3959.033203125 * CHEM_SQRT_PI),
};
static const float k_boys_asym_lo[9] = {
    (float)(0.5 * CHEM_SQRT_PI - (double)(float)(0.5 * CHEM_SQRT_PI)),
    (float)(0.25 * CHEM_SQRT_PI - (double)(float)(0.25 * CHEM_SQRT_PI)),
    (float)(0.375 * CHEM_SQRT_PI - (double)(float)(0.375 * CHEM_SQRT_PI)),
    (float)(0.9375 * CHEM_SQRT_PI - (double)(float)(0.9375 * CHEM_SQRT_PI)),
    (float)(3.28125 * CHEM_SQRT_PI - (double)(float)(3.28125 * CHEM_SQRT_PI)),
    (float)(14.765625 * CHEM_SQRT_PI -
            (double)(float)(14.765625 * CHEM_SQRT_PI)),
    (float)(81.2109375 * CHEM_SQRT_PI -
            (double)(float)(81.2109375 * CHEM_SQRT_PI)),
    (float)(527.87109375 * CHEM_SQRT_PI -
            (double)(float)(527.87109375 * CHEM_SQRT_PI)),
    (float)(3959.033203125 * CHEM_SQRT_PI -
            (double)(float)(3959.033203125 * CHEM_SQRT_PI)),
};

static pthread_once_t g_boys_once = PTHREAD_ONCE_INIT;
static float g_boys_table[CHEM_BOYS_GRID_N * CHEM_BOYS_COLS];

static double boys_series_f64(uint32_t m, double T)
{
    if (T == 0.0) return 1.0 / (double)(2u * m + 1u);
    double denom = (double)(2u * m + 1u);
    double term = 1.0 / denom;
    double sum = term;
    const double two_t = 2.0 * T;
    for (uint32_t k = 1u; k < 400u; k++) {
        denom += 2.0;
        term *= two_t / denom;
        sum += term;
        if (term <= sum * 1.0e-17) break;
    }
    return sum * exp(-T);
}

static void init_boys_table(void)
{
    for (uint32_t k = 0u; k < CHEM_BOYS_GRID_N; k++) {
        const double T = 0.25 * (double)k;
        float *row = g_boys_table + (size_t)k * CHEM_BOYS_COLS;
        for (uint32_t m = 0u; m < CHEM_BOYS_COLS; m++) {
            row[m] = (float)boys_series_f64(m, T);
        }
    }
}

__attribute__((visibility("hidden"))) const float *bm_chem_boys_table_ptr(void)
{
    pthread_once(&g_boys_once, init_boys_table);
    return g_boys_table;
}

typedef struct df_pair {
    float hi;
    float lo;
} df_pair;

static inline df_pair df_two_sum(float a, float b)
{
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    df_pair r = {s, e};
    return r;
}

static inline df_pair df_mul(df_pair a, df_pair b)
{
    float p = a.hi * b.hi;
    float e = fmaf(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi);
    return df_two_sum(p, e);
}

static inline void boys_eval_f32_fast(uint32_t m_max, float T,
                                      const float *tab, float *out)
{
    if (T < CHEM_BOYS_T_ASYM) {
        uint32_t k = (uint32_t)(4.0f * T + 0.5f);
        if (k >= CHEM_BOYS_GRID_N) k = CHEM_BOYS_GRID_N - 1u;
        const float *row = tab + (size_t)k * CHEM_BOYS_COLS;
        const float nd = 0.25f * (float)k - T;
        const float nd2 = nd * 0.5f;
        const float nd3 = nd * (1.0f / 3.0f);
        const float nd4 = nd * 0.25f;
        const float nd5 = nd * 0.2f;
        for (uint32_t m = 0u; m <= m_max; m++) {
            float s = fmaf(nd5, row[m + 5u], row[m + 4u]);
            s = fmaf(nd4, s, row[m + 3u]);
            s = fmaf(nd3, s, row[m + 2u]);
            s = fmaf(nd2, s, row[m + 1u]);
            out[m] = fmaf(nd, s, row[m]);
        }
        return;
    }
    if (T > 1.0e30f) {
        out[0] = k_boys_asym_hi[0] / sqrtf(T);
        for (uint32_t m = 1u; m <= m_max; m++) out[m] = 0.0f;
        return;
    }
    // 48-bit refined inv_sqrt(T) and inv(T) scaled by 2^40 to prevent
    // intermediate subnormal rounding loss down to FLT_MIN.
    const float isq_hi = 1.0f / sqrtf(T);
    const float isq_lo =
        0.5f * isq_hi * fmaf(-(T * isq_hi), isq_hi, 1.0f);
    df_pair cur = df_two_sum(isq_hi * 0x1.0p40f, isq_lo * 0x1.0p40f);

    const float it_hi = 1.0f / T;
    const float it_lo = fmaf(-T, it_hi, 1.0f) * it_hi;
    const df_pair inv_t = df_two_sum(it_hi, it_lo);

    for (uint32_t m = 0u; m <= m_max; m++) {
        const df_pair cm = {k_boys_asym_hi[m], k_boys_asym_lo[m]};
        const df_pair v = df_mul(cm, cur);
        out[m] = (v.hi + v.lo) * 0x1.0p-40f;
        if (m < m_max) cur = df_mul(cur, inv_t);
    }
}

// Fast normal-mode 4-wide NEON expf(x) for x in [-88, 88] (< 1 ULP).
static inline float32x4_t neon_exp4_f32(float32x4_t x)
{
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187045e-6f);
    const float32x4_t lo_clamp = vdupq_n_f32(-87.33654475f);
    const float32x4_t hi_clamp = vdupq_n_f32(88.72283905f);

    uint32x4_t under = vcltq_f32(x, lo_clamp);
    float32x4_t xc = vmaxq_f32(vminq_f32(x, hi_clamp), lo_clamp);
    float32x4_t kf = vrndnq_f32(vmulq_f32(xc, log2e));
    int32x4_t ki = vcvtq_s32_f32(kf);

    float32x4_t r = vfmsq_f32(xc, kf, ln2_hi);
    r = vfmsq_f32(r, kf, ln2_lo);

    float32x4_t p = vdupq_n_f32(1.98412698e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.38888889e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.33333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.16666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.66666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.00000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);

    int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    float32x4_t scale = vreinterpretq_f32_s32(exp_bits);
    float32x4_t res = vmulq_f32(p, scale);
    return vbslq_f32(under, vdupq_n_f32(0.0f), res);
}

// ---------------------------------------------------------------------------
// Public Helpers & Parameter Validators
// ---------------------------------------------------------------------------

uint32_t bm_chem_shell_ncart(uint32_t L)
{
    if (L == 0u) return 1u;
    if (L == 1u) return 3u;
    if (L == 2u) return 6u;
    return 0u;
}

bm_status bm_chem_boys_f32(uint32_t m_max, float T, float *out)
{
    if (out == NULL) return BM_ERR_ARG;
    if (!isfinite(T)) return BM_ERR_NONFINITE;
    if (m_max > BM_CHEM_MAX_BOYS_M || T < 0.0f) return BM_ERR_RANGE;
    const float *tab = bm_chem_boys_table_ptr();
    boys_eval_f32_fast(m_max, T, tab, out);
    return BM_OK;
}

bm_status bm_chem_boys_f64(uint32_t m_max, double T, double *out)
{
    if (out == NULL) return BM_ERR_ARG;
    if (!isfinite(T)) return BM_ERR_NONFINITE;
    if (m_max > BM_CHEM_MAX_BOYS_M || T < 0.0) return BM_ERR_RANGE;
    if (T == 0.0) {
        for (uint32_t m = 0u; m <= m_max; m++) {
            out[m] = 1.0 / (double)(2u * m + 1u);
        }
        return BM_OK;
    }
    if (T < 70.0) {
        for (uint32_t m = 0u; m <= m_max; m++) {
            out[m] = boys_series_f64(m, T);
        }
        return BM_OK;
    }
    const double inv_sq = 1.0 / sqrt(T);
    const double inv_t = 1.0 / T;
    double pw = inv_sq;
    for (uint32_t m = 0u; m <= m_max; m++) {
        out[m] = k_boys_asym_f64[m] * pw;
        pw *= inv_t;
    }
    return BM_OK;
}

bm_status bm_chem_shell_normalize_f32(uint32_t L, uint32_t n_prim,
                                      const float *alphas,
                                      const float *raw_coeffs,
                                      float *eff_coeffs_out)
{
    if (alphas == NULL || raw_coeffs == NULL || eff_coeffs_out == NULL) {
        return BM_ERR_ARG;
    }
    if (L > BM_CHEM_MAX_L || n_prim == 0u || n_prim > BM_CHEM_MAX_PRIM) {
        return BM_ERR_RANGE;
    }
    uint32_t emask = 0u;
    for (uint32_t p = 0u; p < n_prim; p++) {
        if (!isfinite(alphas[p]) || !isfinite(raw_coeffs[p])) emask |= 1u;
        else if (alphas[p] <= 0.0f) emask |= 2u;
    }
    if (emask & 1u) return BM_ERR_NONFINITE;
    if (emask & 2u) return BM_ERR_RANGE;

    double p_eff[BM_CHEM_MAX_PRIM];
    for (uint32_t p = 0u; p < n_prim; p++) {
        const double a = (double)alphas[p];
        const double n_rad =
            pow(2.0 * a / CHEM_PI, 0.75) * pow(4.0 * a, 0.5 * (double)L);
        p_eff[p] = (double)raw_coeffs[p] * n_rad;
        if (!isfinite(p_eff[p])) return BM_ERR_NONFINITE;
    }
    double ov_self = 0.0;
    for (uint32_t p = 0u; p < n_prim; p++) {
        for (uint32_t q = 0u; q < n_prim; q++) {
            const double g = (double)alphas[p] + (double)alphas[q];
            const double rad = pow(CHEM_PI / g, 1.5) / pow(2.0 * g, (double)L);
            ov_self += p_eff[p] * p_eff[q] * rad;
        }
    }
    if (!isfinite(ov_self)) return BM_ERR_NONFINITE;
    if (ov_self <= 0.0) return BM_ERR_RANGE;
    const double inv_norm = 1.0 / sqrt(ov_self);
    for (uint32_t p = 0u; p < n_prim; p++) {
        const float v = (float)(p_eff[p] * inv_norm);
        if (!isfinite(v)) return BM_ERR_NONFINITE;
        eff_coeffs_out[p] = v;
    }
    return BM_OK;
}

bm_status bm_chem_basis_desc_check(const bm_chem_basis_desc *b,
                                   int require_atoms)
{
    if (b == NULL) return BM_ERR_ARG;
    if (require_atoms && (b->n_atoms == 0u || b->n_atoms > BM_CHEM_MAX_ATOMS)) {
        return BM_ERR_RANGE;
    }
    if (!require_atoms && b->n_atoms > BM_CHEM_MAX_ATOMS) return BM_ERR_RANGE;
    if (b->n_shells == 0u || b->n_shells > BM_CHEM_MAX_SHELLS) {
        return BM_ERR_RANGE;
    }
    if (b->n_bf == 0u || b->n_bf > BM_CHEM_MAX_BF) return BM_ERR_RANGE;
    if (b->n_prims < b->n_shells ||
        (uint64_t)b->n_prims > (uint64_t)b->n_shells * BM_CHEM_MAX_PRIM) {
        return BM_ERR_RANGE;
    }
    if ((uint64_t)b->n_bf > (uint64_t)b->n_shells * 6ull) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_chem_one_electron_params_check(
    const bm_chem_one_electron_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    bm_status bst = bm_chem_basis_desc_check(&p->basis, 1);
    if (bst != BM_OK) return bst;
    if (p->threads > BM_CHEM_MAX_THREADS) return BM_ERR_RANGE;
    if (p->flags != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_chem_eri_params_check(const bm_chem_eri_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    bm_status bst = bm_chem_basis_desc_check(&p->basis, 0);
    if (bst != BM_OK) return bst;
    if (p->n_quartets == 0u || p->n_quartets > (1u << 26)) return BM_ERR_RANGE;
    if (!isfinite(p->schwarz_tol)) return BM_ERR_NONFINITE;
    if (p->schwarz_tol < 0.0f) return BM_ERR_RANGE;
    if (p->threads > BM_CHEM_MAX_THREADS) return BM_ERR_RANGE;
    if (p->flags != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_chem_fock_params_check(const bm_chem_fock_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    bm_status bst = bm_chem_basis_desc_check(&p->basis, 0);
    if (bst != BM_OK) return bst;
    if (!isfinite(p->schwarz_tol)) return BM_ERR_NONFINITE;
    if (p->schwarz_tol < 0.0f) return BM_ERR_RANGE;
    if (p->threads > BM_CHEM_MAX_THREADS) return BM_ERR_RANGE;
    if (p->flags != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_chem_rhf_scf_params_check(const bm_chem_rhf_scf_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    bm_status bst = bm_chem_basis_desc_check(&p->basis, 1);
    if (bst != BM_OK) return bst;
    if (p->basis.n_bf > BM_CHEM_MAX_SCF_BF) return BM_ERR_RANGE;
    if (p->n_electrons < 2u || (p->n_electrons & 1u) != 0u ||
        (p->n_electrons / 2u) > p->basis.n_bf) {
        return BM_ERR_RANGE;
    }
    if (p->max_iter == 0u || p->max_iter > BM_CHEM_MAX_SCF_ITERS) {
        return BM_ERR_RANGE;
    }
    if (p->diis_max != 0u &&
        (p->diis_max < 2u || p->diis_max > BM_CHEM_MAX_DIIS)) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(p->energy_tol) || !isfinite(p->comm_tol) ||
        !isfinite(p->schwarz_tol)) {
        return BM_ERR_NONFINITE;
    }
    if (p->energy_tol < 0.0f || p->comm_tol < 0.0f || p->schwarz_tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (p->threads > BM_CHEM_MAX_THREADS) return BM_ERR_RANGE;
    const uint32_t valid_flags =
        BM_CHEM_FLAG_SCF_NO_DIIS | BM_CHEM_FLAG_SCF_FIXED_ITERS;
    if ((p->flags & ~valid_flags) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_chem_dft_xc_params_check(const bm_chem_dft_xc_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    bm_status bst = bm_chem_basis_desc_check(&p->basis, 0);
    if (bst != BM_OK) return bst;
    if (p->n_grid == 0u || p->n_grid > (1u << 24)) return BM_ERR_RANGE;
    if (p->functional != BM_CHEM_XC_LDA && p->functional != BM_CHEM_XC_PBE) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->rho_tol)) return BM_ERR_NONFINITE;
    if (p->rho_tol < 0.0f) return BM_ERR_RANGE;
    if (p->threads > BM_CHEM_MAX_THREADS) return BM_ERR_RANGE;
    if (p->flags != 0u) return BM_ERR_ARG;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Validation, Pointer Overlap, & Thread Helpers
// ---------------------------------------------------------------------------

static inline int ptrs_overlap(const void *a, size_t a_bytes, const void *b,
                               size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) return 0;
    const uintptr_t pa = (uintptr_t)a;
    const uintptr_t pb = (uintptr_t)b;
    return pa < pb + b_bytes && pb < pa + a_bytes;
}

static bm_status check_cpu_overlaps(const void *const *outs,
                                    const size_t *o_len, int n_out,
                                    const void *const *ins, const size_t *i_len,
                                    int n_in)
{
    for (int i = 0; i < n_out; i++) {
        if (outs[i] == NULL || o_len[i] == 0u) continue;
        for (int j = i + 1; j < n_out; j++) {
            if (outs[j] == NULL || o_len[j] == 0u) continue;
            if (ptrs_overlap(outs[i], o_len[i], outs[j], o_len[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < n_in; k++) {
            if (ins[k] == NULL || i_len[k] == 0u) continue;
            if (ptrs_overlap(outs[i], o_len[i], ins[k], i_len[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

static inline uint32_t choose_threads(uint32_t req, uint32_t work_items)
{
    uint32_t t = req == 0u ? 10u : req;
    if (t > BM_SME_MAX_THREADS) t = BM_SME_MAX_THREADS;
    if (work_items < t) t = work_items;
    return t == 0u ? 1u : t;
}

static inline bm_status emask_to_status(uint32_t emask)
{
    if (emask & 1u) return BM_ERR_NONFINITE;
    if (emask & 2u) return BM_ERR_RANGE;
    return BM_OK;
}

static uint32_t validate_basis_arrays(const bm_chem_basis_desc *b,
                                      const float *atom_xyzq,
                                      int check_atom_pairs,
                                      const float *shell_geom,
                                      const uint32_t *shell_meta,
                                      const float *prim_data)
{
    uint32_t emask = 0u;
    if (atom_xyzq != NULL) {
        for (uint32_t a = 0u; a < b->n_atoms; a++) {
            const float x = atom_xyzq[4u * a + 0u];
            const float y = atom_xyzq[4u * a + 1u];
            const float z = atom_xyzq[4u * a + 2u];
            const float q = atom_xyzq[4u * a + 3u];
            if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(q)) {
                emask |= 1u;
            } else if (q < 0.0f) {
                emask |= 2u;
            }
        }
        if (check_atom_pairs) {
            for (uint32_t a = 0u; a < b->n_atoms; a++) {
                const float qa = atom_xyzq[4u * a + 3u];
                if (!isfinite(qa) || qa <= 0.0f) continue;
                for (uint32_t c = a + 1u; c < b->n_atoms; c++) {
                    const float qc = atom_xyzq[4u * c + 3u];
                    if (!isfinite(qc) || qc <= 0.0f) continue;
                    const double dx = (double)atom_xyzq[4u * a + 0u] -
                                      (double)atom_xyzq[4u * c + 0u];
                    const double dy = (double)atom_xyzq[4u * a + 1u] -
                                      (double)atom_xyzq[4u * c + 1u];
                    const double dz = (double)atom_xyzq[4u * a + 2u] -
                                      (double)atom_xyzq[4u * c + 2u];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (!isfinite(r2)) emask |= 1u;
                    else if (r2 <= 0.0) emask |= 2u;
                }
            }
        }
    }
    uint32_t run_bf = 0u;
    for (uint32_t s = 0u; s < b->n_shells; s++) {
        for (uint32_t k = 0u; k < 4u; k++) {
            if (!isfinite(shell_geom[4u * s + k])) emask |= 1u;
        }
        const uint32_t L = shell_meta[4u * s + 0u];
        const uint32_t poff = shell_meta[4u * s + 1u];
        const uint32_t nprim = shell_meta[4u * s + 2u];
        const uint32_t bfoff = shell_meta[4u * s + 3u];
        const uint32_t nc = bm_chem_shell_ncart(L);
        if (nc == 0u || nprim == 0u || nprim > BM_CHEM_MAX_PRIM ||
            poff > b->n_prims || nprim > b->n_prims - poff ||
            bfoff != run_bf || nc > b->n_bf - run_bf) {
            emask |= 2u;
        } else {
            run_bf += nc;
        }
    }
    if (run_bf != b->n_bf) emask |= 2u;
    for (uint32_t p = 0u; p < b->n_prims; p++) {
        const float alpha = prim_data[2u * p + 0u];
        const float coeff = prim_data[2u * p + 1u];
        if (!isfinite(alpha) || !isfinite(coeff)) emask |= 1u;
        else if (alpha <= 0.0f) emask |= 2u;
    }
    return emask;
}

static uint32_t validate_f32_array(const float *arr, size_t n)
{
    uint32_t emask = 0u;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(arr[i])) {
            emask |= 1u;
            break;
        }
    }
    return emask;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_chem_validate_inputs(
    const bm_chem_basis_desc *b, const float *atom_xyzq, int check_atom_pairs,
    const float *shell_geom, const uint32_t *shell_meta, const float *prim_data,
    const float *density)
{
    uint32_t emask = validate_basis_arrays(b, atom_xyzq, check_atom_pairs,
                                           shell_geom, shell_meta, prim_data);
    if (density != NULL) {
        emask |= validate_f32_array(density, (size_t)b->n_bf * b->n_bf);
    }
    return emask_to_status(emask);
}

// ---------------------------------------------------------------------------
// 1D Hermite Expansion Coefficients E_t^{i, j} & Axis-Collapsed R Contraction
// ---------------------------------------------------------------------------

// Builds E[i][j][t] for 0 <= i <= la, 0 <= j <= lb, 0 <= t <= i + j (la,lb<=2).
static inline void build_hermite_e1d(uint32_t la, uint32_t lb, float pa,
                                     float pb, float p_inv,
                                     float E[3][3][5])
{
    for (uint32_t i = 0u; i <= la; i++) {
        for (uint32_t j = 0u; j <= lb; j++) {
            for (uint32_t t = 0u; t <= i + j; t++) E[i][j][t] = 0.0f;
        }
    }
    E[0][0][0] = 1.0f;
    for (uint32_t i = 0u; i < la; i++) {
        for (uint32_t t = 0u; t <= i + 1u; t++) {
            float v = 0.0f;
            if (t > 0u) v += p_inv * E[i][0][t - 1u];
            if (t <= i) v += pa * E[i][0][t];
            if (t + 1u <= i) v += (float)(t + 1u) * E[i][0][t + 1u];
            E[i + 1u][0][t] = v;
        }
    }
    for (uint32_t j = 0u; j < lb; j++) {
        for (uint32_t i = 0u; i <= la; i++) {
            for (uint32_t t = 0u; t <= i + j + 1u; t++) {
                float v = 0.0f;
                if (t > 0u) v += p_inv * E[i][j][t - 1u];
                if (t <= i + j) v += pb * E[i][j][t];
                if (t + 1u <= i + j) v += (float)(t + 1u) * E[i][j][t + 1u];
                E[i][j + 1u][t] = v;
            }
        }
    }
}

// Builds 1D overlap ov[i][j] for 0 <= i <= la, 0 <= j <= lb + 2 (la, lb <= 2).
static inline void build_ov_1d(uint32_t la, uint32_t lb, float pa, float pb,
                               float p_inv, float ov[3][5])
{
    ov[0][0] = 1.0f;
    for (uint32_t i = 0u; i < la; i++) {
        float v = pa * ov[i][0];
        if (i > 0u) v += (float)i * p_inv * ov[i - 1u][0];
        ov[i + 1u][0] = v;
    }
    const uint32_t jmax = lb + 2u;
    for (uint32_t j = 0u; j < jmax; j++) {
        for (uint32_t i = 0u; i <= la; i++) {
            float v = pb * ov[i][j];
            if (i > 0u) v += (float)i * p_inv * ov[i - 1u][j];
            if (j > 0u) v += (float)j * p_inv * ov[i][j - 1u];
            ov[i][j + 1u] = v;
        }
    }
}

static inline float kinetic_1d(const float ov[3][5], uint32_t i, uint32_t j,
                               float beta)
{
    float v = beta * (float)(2u * j + 1u) * ov[i][j] -
              2.0f * beta * beta * ov[i][j + 2u];
    if (j >= 2u) v -= 0.5f * (float)(j * (j - 1u)) * ov[i][j - 2u];
    return v;
}

// Single-axis 1D recurrence and contraction:
// Given in[0..m_hi], computes out[0..m_out] where
// out[m] = sum_{t=0}^{t_max} W[t] * R_t^{(m)}, with
// R_0^{(m)} = in[m], R_{t+1}^{(m)} = t * R_{t-1}^{(m+1)} + d * R_t^{(m+1)}.
static inline void hermite_axis_contract(uint32_t t_max, uint32_t m_out,
                                         float d, const float *W,
                                         const float *in, float *out)
{
    const uint32_t m_tot = m_out + t_max;
    float prev[9], cur[9], nxt[9];
    for (uint32_t m = 0u; m <= m_tot; m++) cur[m] = in[m];
    const float w0 = W[0];
    for (uint32_t m = 0u; m <= m_out; m++) out[m] = w0 * cur[m];
    if (t_max == 0u) return;

    // t = 1: R_1^{(m)} = d * R_0^{(m+1)}
    const float w1 = W[1];
    for (uint32_t m = 0u; m <= m_tot - 1u; m++) {
        prev[m] = cur[m];
        nxt[m] = d * cur[m + 1u];
    }
    for (uint32_t m = 0u; m <= m_out; m++) out[m] += w1 * nxt[m];
    for (uint32_t m = 0u; m <= m_tot - 1u; m++) cur[m] = nxt[m];

    for (uint32_t t = 2u; t <= t_max; t++) {
        const uint32_t m_lim = m_tot - t;
        const float tm1 = (float)(t - 1u);
        for (uint32_t m = 0u; m <= m_lim; m++) {
            nxt[m] = tm1 * prev[m + 1u] + d * cur[m + 1u];
        }
        const float wt = W[t];
        for (uint32_t m = 0u; m <= m_out; m++) out[m] += wt * nxt[m];
        for (uint32_t m = 0u; m <= m_lim + 1u; m++) prev[m] = cur[m];
        for (uint32_t m = 0u; m <= m_lim; m++) cur[m] = nxt[m];
    }
}

// Builds full 3D Hermite Coulomb tensor R_{t,u,v}^{(0)} for t+u+v <= lmax (<= 4)
// accumulated with weight `scale` (-Z_C) into R_tot[35] indexed by packed
// (t, u, v) order via table offset. For nuclear attraction (lmax <= 4, max 35).
static inline uint32_t h3_idx(uint32_t t, uint32_t u, uint32_t v)
{
    // Pack into flat [5][5][5] stride-25 layout (only 125 floats, fits L1/regs).
    return (t * 5u + u) * 5u + v;
}

static inline void accum_hermite_r_nuc(uint32_t lmax, float gamma, float pcx,
                                       float pcy, float pcz, float scale,
                                       const float *boys_tab, double *R_tot)
{
    const float T = gamma * (pcx * pcx + pcy * pcy + pcz * pcz);
    float F[5];
    boys_eval_f32_fast(lmax, T, boys_tab, F);

    if (lmax == 0u) {
        R_tot[0] += (double)scale * (double)F[0];
        return;
    }

    // Layer R[m][t][u][v]: since lmax <= 4, keep current and next m layers.
    // Layer m has t+u+v <= lmax - m.
    float lay_hi[125], lay_lo[125];
    const float m2g = -2.0f * gamma;
    float pw = 1.0f;
    float r0[5];
    for (uint32_t m = 0u; m <= lmax; m++) {
        r0[m] = pw * F[m];
        pw *= m2g;
    }

    // Start at m = lmax: only (0,0,0) = r0[lmax].
    lay_hi[0] = r0[lmax];
    for (int m = (int)lmax - 1; m >= 0; m--) {
        const uint32_t lim = lmax - (uint32_t)m;
        lay_lo[0] = r0[m];
        for (uint32_t deg = 1u; deg <= lim; deg++) {
            for (uint32_t t = 0u; t <= deg; t++) {
                for (uint32_t u = 0u; u <= deg - t; u++) {
                    const uint32_t v = deg - t - u;
                    float val;
                    if (t > 0u) {
                        val = pcx * lay_hi[h3_idx(t - 1u, u, v)];
                        if (t > 1u) {
                            val += (float)(t - 1u) *
                                   lay_hi[h3_idx(t - 2u, u, v)];
                        }
                    } else if (u > 0u) {
                        val = pcy * lay_hi[h3_idx(0u, u - 1u, v)];
                        if (u > 1u) {
                            val += (float)(u - 1u) *
                                   lay_hi[h3_idx(0u, u - 2u, v)];
                        }
                    } else {
                        val = pcz * lay_hi[h3_idx(0u, 0u, v - 1u)];
                        if (v > 1u) {
                            val += (float)(v - 1u) *
                                   lay_hi[h3_idx(0u, 0u, v - 2u)];
                        }
                    }
                    lay_lo[h3_idx(t, u, v)] = val;
                }
            }
        }
        if (m == 0) {
            for (uint32_t t = 0u; t <= lmax; t++) {
                for (uint32_t u = 0u; u <= lmax - t; u++) {
                    for (uint32_t v = 0u; v <= lmax - t - u; v++) {
                        const uint32_t idx = h3_idx(t, u, v);
                        R_tot[idx] += (double)scale * (double)lay_lo[idx];
                    }
                }
            }
        } else {
            for (uint32_t t = 0u; t <= lim; t++) {
                for (uint32_t u = 0u; u <= lim - t; u++) {
                    for (uint32_t v = 0u; v <= lim - t - u; v++) {
                        const uint32_t idx = h3_idx(t, u, v);
                        lay_hi[idx] = lay_lo[idx];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pillar 1: 1-Electron Molecular Integrals (S, T, V)
// ---------------------------------------------------------------------------

typedef struct one_e_pool_ctx {
    const float *atom_xyzq;
    const float *shell_geom;
    const uint32_t *shell_meta;
    const float *prim_data;
    const float *boys_tab;
    float *s_out;
    float *t_out;
    float *v_out;
    uint32_t n_atoms;
    uint32_t n_bf;
    uint32_t row_start;
    uint32_t row_end;
    int mirror_lower;
    uint32_t n_pairs;
    const uint32_t *pair_a;
    const uint32_t *pair_b;
    uint32_t n_parts;
    uint32_t err_mask;
} one_e_pool_ctx;

static void one_e_pool_part(void *vctx, uint32_t part)
{
    one_e_pool_ctx *ctx = (one_e_pool_ctx *)vctx;
    const uint32_t n_bf = ctx->n_bf;
    const uint32_t n_atoms = ctx->n_atoms;
    const float *atoms = ctx->atom_xyzq;
    const float *sgeom = ctx->shell_geom;
    const uint32_t *smeta = ctx->shell_meta;
    const float *prims = ctx->prim_data;
    const float *btab = ctx->boys_tab;
    uint32_t local_err = 0u;

    for (uint32_t pidx = part; pidx < ctx->n_pairs; pidx += ctx->n_parts) {
        const uint32_t sa = ctx->pair_a[pidx];
        const uint32_t sb = ctx->pair_b[pidx];
        const uint32_t la = smeta[4u * sa + 0u];
        const uint32_t pa_off = smeta[4u * sa + 1u];
        const uint32_t na_p = smeta[4u * sa + 2u];
        const uint32_t bfa = smeta[4u * sa + 3u];
        const uint32_t nca = bm_chem_shell_ncart(la);

        const uint32_t lb = smeta[4u * sb + 0u];
        const uint32_t pb_off = smeta[4u * sb + 1u];
        const uint32_t nb_p = smeta[4u * sb + 2u];
        const uint32_t bfb = smeta[4u * sb + 3u];
        const uint32_t ncb = bm_chem_shell_ncart(lb);

        const float ax = sgeom[4u * sa + 0u];
        const float ay = sgeom[4u * sa + 1u];
        const float az = sgeom[4u * sa + 2u];
        const float bx = sgeom[4u * sb + 0u];
        const float by = sgeom[4u * sb + 1u];
        const float bz = sgeom[4u * sb + 2u];
        const float dx_ab = ax - bx;
        const float dy_ab = ay - by;
        const float dz_ab = az - bz;
        const float r2_ab = dx_ab * dx_ab + dy_ab * dy_ab + dz_ab * dz_ab;

        double s_blk[36], t_blk[36], v_blk[36];
        const uint32_t n_elem = nca * ncb;
        for (uint32_t k = 0u; k < n_elem; k++) {
            s_blk[k] = 0.0;
            t_blk[k] = 0.0;
            v_blk[k] = 0.0;
        }

        const uint32_t lsum = la + lb;
        for (uint32_t ip = 0u; ip < na_p; ip++) {
            const float alpha = prims[2u * (pa_off + ip) + 0u];
            const float ca = prims[2u * (pa_off + ip) + 1u];
            for (uint32_t jp = 0u; jp < nb_p; jp++) {
                const float beta = prims[2u * (pb_off + jp) + 0u];
                const float cb = prims[2u * (pb_off + jp) + 1u];
                const float gamma = alpha + beta;
                const float inv_g = 1.0f / gamma;
                const float mu = alpha * beta * inv_g;
                const float kab = expf(-mu * r2_ab);
                const float cc_k = ca * cb * kab;
                if (cc_k == 0.0f) continue;

                const float px = (ax == bx) ? ax : ((alpha * ax + beta * bx) * inv_g);
                const float py = (ay == by) ? ay : ((alpha * ay + beta * by) * inv_g);
                const float pz = (az == bz) ? az : ((alpha * az + beta * bz) * inv_g);
                const float fb = beta * inv_g, fa = alpha * inv_g;
                const float pax = fb * (bx - ax), pay = fb * (by - ay),
                            paz = fb * (bz - az);
                const float pbx = -fa * (bx - ax), pby = -fa * (by - ay),
                            pbz = -fa * (bz - az);
                const float p_inv = 0.5f * inv_g;

                const double pi_g = CHEM_PI * (double)inv_g;
                const double pref_st =
                    (double)cc_k * pi_g * sqrt(pi_g);
                const double pref_v =
                    (double)cc_k * (2.0 * CHEM_PI * (double)inv_g);

                float ovx[3][5], ovy[3][5], ovz[3][5];
                build_ov_1d(la, lb, pax, pbx, p_inv, ovx);
                build_ov_1d(la, lb, pay, pby, p_inv, ovy);
                build_ov_1d(la, lb, paz, pbz, p_inv, ovz);

                float Ex[3][3][5], Ey[3][3][5], Ez[3][3][5];
                build_hermite_e1d(la, lb, pax, pbx, p_inv, Ex);
                build_hermite_e1d(la, lb, pay, pby, p_inv, Ey);
                build_hermite_e1d(la, lb, paz, pbz, p_inv, Ez);

                double R_tot[125];
                if (lsum == 0u) {
                    double r000 = 0.0;
                    for (uint32_t at = 0u; at < n_atoms; at++) {
                        const float zc = atoms[4u * at + 3u];
                        if (zc == 0.0f) continue;
                        const float pcx = px - atoms[4u * at + 0u];
                        const float pcy = py - atoms[4u * at + 1u];
                        const float pcz = pz - atoms[4u * at + 2u];
                        const float T =
                            gamma * (pcx * pcx + pcy * pcy + pcz * pcz);
                        float f0;
                        boys_eval_f32_fast(0u, T, btab, &f0);
                        r000 -= (double)zc * (double)f0;
                    }
                    R_tot[0] = r000;
                } else if (lsum == 1u) {
                    double r000 = 0.0, r100 = 0.0, r010 = 0.0, r001 = 0.0;
                    const float m2g = -2.0f * gamma;
                    for (uint32_t at = 0u; at < n_atoms; at++) {
                        const float zc = atoms[4u * at + 3u];
                        if (zc == 0.0f) continue;
                        const float pcx = px - atoms[4u * at + 0u];
                        const float pcy = py - atoms[4u * at + 1u];
                        const float pcz = pz - atoms[4u * at + 2u];
                        const float T =
                            gamma * (pcx * pcx + pcy * pcy + pcz * pcz);
                        float F[2];
                        boys_eval_f32_fast(1u, T, btab, F);
                        const double sc = -(double)zc;
                        const double w1 = sc * (double)(m2g * F[1]);
                        r000 += sc * (double)F[0];
                        r100 += w1 * (double)pcx;
                        r010 += w1 * (double)pcy;
                        r001 += w1 * (double)pcz;
                    }
                    R_tot[h3_idx(0u, 0u, 0u)] = r000;
                    R_tot[h3_idx(1u, 0u, 0u)] = r100;
                    R_tot[h3_idx(0u, 1u, 0u)] = r010;
                    R_tot[h3_idx(0u, 0u, 1u)] = r001;
                } else if (lsum == 2u) {
                    double r000 = 0.0, r100 = 0.0, r010 = 0.0, r001 = 0.0;
                    double r200 = 0.0, r020 = 0.0, r002 = 0.0;
                    double r110 = 0.0, r101 = 0.0, r011 = 0.0;
                    const float m2g = -2.0f * gamma;
                    const float g2_4 = 4.0f * gamma * gamma;
                    for (uint32_t at = 0u; at < n_atoms; at++) {
                        const float zc = atoms[4u * at + 3u];
                        if (zc == 0.0f) continue;
                        const float pcx = px - atoms[4u * at + 0u];
                        const float pcy = py - atoms[4u * at + 1u];
                        const float pcz = pz - atoms[4u * at + 2u];
                        const float T =
                            gamma * (pcx * pcx + pcy * pcy + pcz * pcz);
                        float F[3];
                        boys_eval_f32_fast(2u, T, btab, F);
                        const double sc = -(double)zc;
                        const double w1 = sc * (double)(m2g * F[1]);
                        const double w2 = sc * (double)(g2_4 * F[2]);
                        const double dx = (double)pcx, dy = (double)pcy,
                                     dz = (double)pcz;
                        r000 += sc * (double)F[0];
                        r100 += w1 * dx;
                        r010 += w1 * dy;
                        r001 += w1 * dz;
                        r200 += w2 * dx * dx + w1;
                        r020 += w2 * dy * dy + w1;
                        r002 += w2 * dz * dz + w1;
                        r110 += w2 * dx * dy;
                        r101 += w2 * dx * dz;
                        r011 += w2 * dy * dz;
                    }
                    R_tot[h3_idx(0u, 0u, 0u)] = r000;
                    R_tot[h3_idx(1u, 0u, 0u)] = r100;
                    R_tot[h3_idx(0u, 1u, 0u)] = r010;
                    R_tot[h3_idx(0u, 0u, 1u)] = r001;
                    R_tot[h3_idx(2u, 0u, 0u)] = r200;
                    R_tot[h3_idx(0u, 2u, 0u)] = r020;
                    R_tot[h3_idx(0u, 0u, 2u)] = r002;
                    R_tot[h3_idx(1u, 1u, 0u)] = r110;
                    R_tot[h3_idx(1u, 0u, 1u)] = r101;
                    R_tot[h3_idx(0u, 1u, 1u)] = r011;
                } else {
                    for (uint32_t t = 0u; t <= lsum; t++) {
                        for (uint32_t u = 0u; u <= lsum - t; u++) {
                            for (uint32_t v = 0u; v <= lsum - t - u; v++) {
                                R_tot[h3_idx(t, u, v)] = 0.0;
                            }
                        }
                    }
                    for (uint32_t at = 0u; at < n_atoms; at++) {
                        const float zc = atoms[4u * at + 3u];
                        if (zc == 0.0f) continue;
                        const float pcx = px - atoms[4u * at + 0u];
                        const float pcy = py - atoms[4u * at + 1u];
                        const float pcz = pz - atoms[4u * at + 2u];
                        accum_hermite_r_nuc(lsum, gamma, pcx, pcy, pcz, -zc,
                                            btab, R_tot);
                    }
                }

                for (uint32_t ia = 0u; ia < nca; ia++) {
                    const uint32_t lx_a = k_cart_lx[la][ia];
                    const uint32_t ly_a = k_cart_ly[la][ia];
                    const uint32_t lz_a = k_cart_lz[la][ia];
                    const double nca_f = (double)k_cart_norm[la][ia];
                    for (uint32_t ib = 0u; ib < ncb; ib++) {
                        const uint32_t lx_b = k_cart_lx[lb][ib];
                        const uint32_t ly_b = k_cart_ly[lb][ib];
                        const uint32_t lz_b = k_cart_lz[lb][ib];
                        const double n_ab =
                            nca_f * (double)k_cart_norm[lb][ib];
                        const double sx = (double)ovx[lx_a][lx_b];
                        const double sy = (double)ovy[ly_a][ly_b];
                        const double sz = (double)ovz[lz_a][lz_b];
                        const double tx =
                            (double)kinetic_1d(ovx, lx_a, lx_b, beta);
                        const double ty =
                            (double)kinetic_1d(ovy, ly_a, ly_b, beta);
                        const double tz =
                            (double)kinetic_1d(ovz, lz_a, lz_b, beta);
                        const uint32_t out_k = ia * ncb + ib;
                        s_blk[out_k] += n_ab * pref_st * (sx * sy * sz);
                        t_blk[out_k] +=
                            n_ab * pref_st *
                            (tx * sy * sz + sx * ty * sz + sx * sy * tz);

                        double v_sum = 0.0;
                        for (uint32_t t = 0u; t <= lx_a + lx_b; t++) {
                            const double ex = (double)Ex[lx_a][lx_b][t];
                            if (ex == 0.0) continue;
                            for (uint32_t u = 0u; u <= ly_a + ly_b; u++) {
                                const double exy =
                                    ex * (double)Ey[ly_a][ly_b][u];
                                if (exy == 0.0) continue;
                                for (uint32_t v = 0u; v <= lz_a + lz_b; v++) {
                                    const double ez = (double)Ez[lz_a][lz_b][v];
                                    v_sum += exy * ez * R_tot[h3_idx(t, u, v)];
                                }
                            }
                        }
                        v_blk[out_k] += n_ab * pref_v * v_sum;
                    }
                }
            }
        }

        // Write upper triangle rows overlapping [row_start, row_end).
        for (uint32_t ia = 0u; ia < nca; ia++) {
            const uint32_t mu = bfa + ia;
            if (mu < ctx->row_start || mu >= ctx->row_end) continue;
            for (uint32_t ib = 0u; ib < ncb; ib++) {
                const uint32_t nu = bfb + ib;
                if (nu < mu) continue;
                const uint32_t k = ia * ncb + ib;
                const float sv = (float)s_blk[k];
                const float tv = (float)t_blk[k];
                const float vv = (float)v_blk[k];
                if (!isfinite(sv) || !isfinite(tv) || !isfinite(vv)) {
                    local_err |= 1u;
                }
                const size_t idx_up = (size_t)mu * n_bf + nu;
                ctx->s_out[idx_up] = sv;
                ctx->t_out[idx_up] = tv;
                ctx->v_out[idx_up] = vv;
                if (ctx->mirror_lower && nu > mu) {
                    const size_t idx_lo = (size_t)nu * n_bf + mu;
                    ctx->s_out[idx_lo] = sv;
                    ctx->t_out[idx_lo] = tv;
                    ctx->v_out[idx_lo] = vv;
                }
            }
        }
    }
    if (local_err != 0u) {
        __atomic_fetch_or(&ctx->err_mask, local_err, __ATOMIC_RELAXED);
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_chem_one_electron_range(
    const float *atom_xyzq, const float *shell_geom, const uint32_t *shell_meta,
    const float *prim_data, float *s_out, float *t_out, float *v_out,
    const bm_chem_one_electron_params *params, uint32_t row_start,
    uint32_t row_end, int mirror_lower)
{
    const bm_chem_basis_desc *b = &params->basis;
    const uint32_t ns = b->n_shells;
    if (row_start >= row_end || row_end > b->n_bf) return BM_OK;

    // Collect shell pairs (sa <= sb) whose row span overlaps [row_start, row_end).
    const size_t max_pairs = ((size_t)ns * (size_t)(ns + 1u)) / 2u;
    uint32_t *pa = (uint32_t *)malloc(max_pairs * sizeof(uint32_t));
    uint32_t *pb = (uint32_t *)malloc(max_pairs * sizeof(uint32_t));
    if (pa == NULL || pb == NULL) {
        free(pa);
        free(pb);
        return BM_ERR_MEMORY;
    }
    uint32_t np = 0u;
    for (uint32_t sa = 0u; sa < ns; sa++) {
        const uint32_t bfa = shell_meta[4u * sa + 3u];
        const uint32_t nca = bm_chem_shell_ncart(shell_meta[4u * sa + 0u]);
        if (bfa + nca <= row_start || bfa >= row_end) continue;
        for (uint32_t sb = sa; sb < ns; sb++) {
            pa[np] = sa;
            pb[np] = sb;
            np++;
        }
    }
    if (np == 0u) {
        free(pa);
        free(pb);
        return BM_OK;
    }

    const uint32_t n_parts = choose_threads(params->threads, np);
    one_e_pool_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.atom_xyzq = atom_xyzq;
    ctx.shell_geom = shell_geom;
    ctx.shell_meta = shell_meta;
    ctx.prim_data = prim_data;
    ctx.boys_tab = bm_chem_boys_table_ptr();
    ctx.s_out = s_out;
    ctx.t_out = t_out;
    ctx.v_out = v_out;
    ctx.n_atoms = b->n_atoms;
    ctx.n_bf = b->n_bf;
    ctx.row_start = row_start;
    ctx.row_end = row_end;
    ctx.mirror_lower = mirror_lower;
    ctx.n_pairs = np;
    ctx.pair_a = pa;
    ctx.pair_b = pb;
    ctx.n_parts = n_parts;
    ctx.err_mask = 0u;

    if (n_parts == 1u) {
        one_e_pool_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(one_e_pool_part, &ctx, n_parts);
    }
    free(pa);
    free(pb);
    return emask_to_status(
        __atomic_load_n(&ctx.err_mask, __ATOMIC_RELAXED));
}

bm_status bm_cpu_chem_one_electron_f32(
    const float *atom_xyzq, const float *shell_geom, const uint32_t *shell_meta,
    const float *prim_data, float *s_out, float *t_out, float *v_out,
    const bm_chem_one_electron_params *params, bm_chem_info *info)
{
    bm_status pst = bm_chem_one_electron_params_check(params);
    if (pst != BM_OK) return pst;
    if (atom_xyzq == NULL || shell_geom == NULL || shell_meta == NULL ||
        prim_data == NULL || s_out == NULL || t_out == NULL || v_out == NULL) {
        return BM_ERR_ARG;
    }
    const bm_chem_basis_desc *b = &params->basis;
    const size_t mat_b = (size_t)b->n_bf * (size_t)b->n_bf * sizeof(float);
    const void *outs[3] = {s_out, t_out, v_out};
    const size_t olen[3] = {mat_b, mat_b, mat_b};
    const void *ins[4] = {atom_xyzq, shell_geom, shell_meta, prim_data};
    const size_t ilen[4] = {
        (size_t)b->n_atoms * 16u, (size_t)b->n_shells * 16u,
        (size_t)b->n_shells * 16u, (size_t)b->n_prims * 8u};
    if (check_cpu_overlaps(outs, olen, 3, ins, ilen, 4) != BM_OK) {
        return BM_ERR_ARG;
    }
    const uint32_t emask =
        validate_basis_arrays(b, atom_xyzq, 0, shell_geom, shell_meta, prim_data);
    if (emask != 0u) return emask_to_status(emask);

    bm_status st = bm_cpu_chem_one_electron_range(
        atom_xyzq, shell_geom, shell_meta, prim_data, s_out, t_out, v_out,
        params, 0u, b->n_bf, 1);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = b->n_bf;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Core 4-Center ERI Evaluator (Axis-Collapsed McMurchie-Davidson)
// ---------------------------------------------------------------------------

typedef struct bf_pair_prim {
    float gamma;
    float px, py, pz;
    float cc_k;
    float Ex[5];
    float Ey[5];
    float Ez[5];
} bf_pair_prim;

static inline uint32_t build_bf_pair_prims(
    uint32_t sa, uint32_t ca_idx, uint32_t sb, uint32_t cb_idx,
    const float *sgeom, const uint32_t *smeta, const float *prims,
    bf_pair_prim *out, uint32_t *lx_sum, uint32_t *ly_sum, uint32_t *lz_sum,
    float *ncart_ab)
{
    const uint32_t la = smeta[4u * sa + 0u];
    const uint32_t pa_off = smeta[4u * sa + 1u];
    const uint32_t na_p = smeta[4u * sa + 2u];
    const uint32_t lb = smeta[4u * sb + 0u];
    const uint32_t pb_off = smeta[4u * sb + 1u];
    const uint32_t nb_p = smeta[4u * sb + 2u];

    const uint32_t lxa = k_cart_lx[la][ca_idx];
    const uint32_t lya = k_cart_ly[la][ca_idx];
    const uint32_t lza = k_cart_lz[la][ca_idx];
    const uint32_t lxb = k_cart_lx[lb][cb_idx];
    const uint32_t lyb = k_cart_ly[lb][cb_idx];
    const uint32_t lzb = k_cart_lz[lb][cb_idx];
    *lx_sum = lxa + lxb;
    *ly_sum = lya + lyb;
    *lz_sum = lza + lzb;
    *ncart_ab = k_cart_norm[la][ca_idx] * k_cart_norm[lb][cb_idx];

    const float ax = sgeom[4u * sa + 0u], ay = sgeom[4u * sa + 1u],
                az = sgeom[4u * sa + 2u];
    const float bx = sgeom[4u * sb + 0u], by = sgeom[4u * sb + 1u],
                bz = sgeom[4u * sb + 2u];
    const float dx = ax - bx, dy = ay - by, dz = az - bz;
    const float r2 = dx * dx + dy * dy + dz * dz;

    uint32_t cnt = 0u;
    for (uint32_t ip = 0u; ip < na_p; ip++) {
        const float alpha = prims[2u * (pa_off + ip) + 0u];
        const float c_a = prims[2u * (pa_off + ip) + 1u];
        for (uint32_t jp = 0u; jp < nb_p; jp++) {
            const float beta = prims[2u * (pb_off + jp) + 0u];
            const float c_b = prims[2u * (pb_off + jp) + 1u];
            const float g = alpha + beta;
            const float inv_g = 1.0f / g;
            const float mr2 = (alpha * beta * inv_g) * r2;
            if (mr2 > 28.0f) continue;
            const float kab = expf(-mr2);
            const float cck = c_a * c_b * kab;
            if (fabsf(cck) == 0.0f) continue;

            bf_pair_prim *dst = &out[cnt++];
            dst->gamma = g;
            dst->px = (ax == bx) ? ax : ((alpha * ax + beta * bx) * inv_g);
            dst->py = (ay == by) ? ay : ((alpha * ay + beta * by) * inv_g);
            dst->pz = (az == bz) ? az : ((alpha * az + beta * bz) * inv_g);
            dst->cc_k = cck;
            const float fb = beta * inv_g, fa = alpha * inv_g;
            if (*lx_sum == 0u) {
                dst->Ex[0] = 1.0f;
            } else {
                float E[3][3][5];
                build_hermite_e1d(lxa, lxb, fb * (bx - ax), -fa * (bx - ax),
                                  0.5f * inv_g, E);
                for (uint32_t t = 0u; t <= *lx_sum; t++) {
                    dst->Ex[t] = E[lxa][lxb][t];
                }
            }
            if (*ly_sum == 0u) {
                dst->Ey[0] = 1.0f;
            } else {
                float E[3][3][5];
                build_hermite_e1d(lya, lyb, fb * (by - ay), -fa * (by - ay),
                                  0.5f * inv_g, E);
                for (uint32_t t = 0u; t <= *ly_sum; t++) {
                    dst->Ey[t] = E[lya][lyb][t];
                }
            }
            if (*lz_sum == 0u) {
                dst->Ez[0] = 1.0f;
            } else {
                float E[3][3][5];
                build_hermite_e1d(lza, lzb, fb * (bz - az), -fa * (bz - az),
                                  0.5f * inv_g, E);
                for (uint32_t t = 0u; t <= *lz_sum; t++) {
                    dst->Ez[t] = E[lza][lzb][t];
                }
            }
        }
    }
    return cnt;
}

static inline float eval_eri_bf_quartet(
    uint32_t sa, uint32_t ca, uint32_t sb, uint32_t cb, uint32_t sc,
    uint32_t cc, uint32_t sd, uint32_t cd, const float *sgeom,
    const uint32_t *smeta, const float *prims, const float *btab)
{
    bf_pair_prim bra[BM_CHEM_MAX_PRIM * BM_CHEM_MAX_PRIM];
    bf_pair_prim ket[BM_CHEM_MAX_PRIM * BM_CHEM_MAX_PRIM];
    uint32_t lx_ab = 0u, ly_ab = 0u, lz_ab = 0u;
    uint32_t lx_cd = 0u, ly_cd = 0u, lz_cd = 0u;
    float nc_ab = 1.0f, nc_cd = 1.0f;
    const uint32_t n_bra = build_bf_pair_prims(
        sa, ca, sb, cb, sgeom, smeta, prims, bra, &lx_ab, &ly_ab, &lz_ab,
        &nc_ab);
    if (n_bra == 0u) return 0.0f;
    const uint32_t n_ket = build_bf_pair_prims(
        sc, cc, sd, cd, sgeom, smeta, prims, ket, &lx_cd, &ly_cd, &lz_cd,
        &nc_cd);
    if (n_ket == 0u) return 0.0f;

    const uint32_t tx_max = lx_ab + lx_cd;
    const uint32_t ty_max = ly_ab + ly_cd;
    const uint32_t tz_max = lz_ab + lz_cd;
    const uint32_t l_tot = tx_max + ty_max + tz_max;

    double total = 0.0;
    if (l_tot == 0u) {
        // Ultra-fast (ss|ss) path.
        for (uint32_t i = 0u; i < n_bra; i++) {
            const float gp = bra[i].gamma;
            const float px = bra[i].px, py = bra[i].py, pz = bra[i].pz;
            const float cb_k = bra[i].cc_k;
            for (uint32_t j = 0u; j < n_ket; j++) {
                const float gq = ket[j].gamma;
                const float gsum = gp + gq;
                const float rho = (gp * gq) / gsum;
                const float pqx = px - ket[j].px;
                const float pqy = py - ket[j].py;
                const float pqz = pz - ket[j].pz;
                const float T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
                float f0;
                boys_eval_f32_fast(0u, T, btab, &f0);
                const double pref =
                    CHEM_TWO_PI_5_2 /
                    ((double)gp * (double)gq * sqrt((double)gsum));
                total += pref * (double)cb_k * (double)ket[j].cc_k * (double)f0;
            }
        }
        return (float)(total * (double)(nc_ab * nc_cd));
    }

    for (uint32_t i = 0u; i < n_bra; i++) {
        const float gp = bra[i].gamma;
        const float px = bra[i].px, py = bra[i].py, pz = bra[i].pz;
        const float cb_k = bra[i].cc_k;
        for (uint32_t j = 0u; j < n_ket; j++) {
            const float gq = ket[j].gamma;
            const float gsum = gp + gq;
            const float rho = (gp * gq) / gsum;
            const float pqx = px - ket[j].px;
            const float pqy = py - ket[j].py;
            const float pqz = pz - ket[j].pz;
            const float T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            float F[9];
            boys_eval_f32_fast(l_tot, T, btab, F);
            float r0[9];
            const float m2r = -2.0f * rho;
            float pw = 1.0f;
            for (uint32_t m = 0u; m <= l_tot; m++) {
                r0[m] = pw * F[m];
                pw *= m2r;
            }

            // Convolve bra & sign-flipped ket 1D Hermite coefficients.
            float Wx[9], Wy[9], Wz[9];
            for (uint32_t t = 0u; t <= tx_max; t++) Wx[t] = 0.0f;
            for (uint32_t t = 0u; t <= lx_ab; t++) {
                const float ea = bra[i].Ex[t];
                for (uint32_t tau = 0u; tau <= lx_cd; tau++) {
                    const float sgn = (tau & 1u) ? -1.0f : 1.0f;
                    Wx[t + tau] += ea * sgn * ket[j].Ex[tau];
                }
            }
            for (uint32_t u = 0u; u <= ty_max; u++) Wy[u] = 0.0f;
            for (uint32_t u = 0u; u <= ly_ab; u++) {
                const float ea = bra[i].Ey[u];
                for (uint32_t nu = 0u; nu <= ly_cd; nu++) {
                    const float sgn = (nu & 1u) ? -1.0f : 1.0f;
                    Wy[u + nu] += ea * sgn * ket[j].Ey[nu];
                }
            }
            for (uint32_t v = 0u; v <= tz_max; v++) Wz[v] = 0.0f;
            for (uint32_t v = 0u; v <= lz_ab; v++) {
                const float ea = bra[i].Ez[v];
                for (uint32_t phi = 0u; phi <= lz_cd; phi++) {
                    const float sgn = (phi & 1u) ? -1.0f : 1.0f;
                    Wz[v + phi] += ea * sgn * ket[j].Ez[phi];
                }
            }

            // 3-step exact axis-collapsed contraction (zero 3D array!).
            float b_buf[9], c_buf[9], val_z[1];
            hermite_axis_contract(tx_max, ty_max + tz_max, pqx, Wx, r0, b_buf);
            hermite_axis_contract(ty_max, tz_max, pqy, Wy, b_buf, c_buf);
            hermite_axis_contract(tz_max, 0u, pqz, Wz, c_buf, val_z);

            const double pref =
                CHEM_TWO_PI_5_2 /
                ((double)gp * (double)gq * sqrt((double)gsum));
            total += pref * (double)cb_k * (double)ket[j].cc_k *
                     (double)val_z[0];
        }
    }
    return (float)(total * (double)(nc_ab * nc_cd));
}

// ---------------------------------------------------------------------------
// Pillar 2: Batched 4-Center ERI with Schwarz Screening
// ---------------------------------------------------------------------------

typedef struct eri_pool_ctx {
    const float *shell_geom;
    const uint32_t *shell_meta;
    const float *prim_data;
    const uint32_t *bf_shell;
    const uint32_t *bf_comp;
    const float *schwarz_bf;
    const uint32_t *quartets;
    const float *boys_tab;
    float *eri_out;
    uint32_t n_bf;
    uint32_t q_start;
    uint32_t q_end;
    float schwarz_tol;
    uint32_t n_parts;
    uint32_t err_mask;
} eri_pool_ctx;

static void eri_pool_part(void *vctx, uint32_t part)
{
    eri_pool_ctx *ctx = (eri_pool_ctx *)vctx;
    const uint32_t total = ctx->q_end - ctx->q_start;
    const uint32_t base =
        ctx->q_start + (uint32_t)(((uint64_t)total * part) / ctx->n_parts);
    const uint32_t end =
        ctx->q_start +
        (uint32_t)(((uint64_t)total * (part + 1u)) / ctx->n_parts);
    const uint32_t n_bf = ctx->n_bf;
    const float tol = ctx->schwarz_tol;
    const float *qmat = ctx->schwarz_bf;
    uint32_t local_err = 0u;

    for (uint32_t q = base; q < end; q++) {
        const uint32_t mu = ctx->quartets[4u * q + 0u];
        const uint32_t nu = ctx->quartets[4u * q + 1u];
        const uint32_t lam = ctx->quartets[4u * q + 2u];
        const uint32_t sig = ctx->quartets[4u * q + 3u];
        if (mu >= n_bf || nu >= n_bf || lam >= n_bf || sig >= n_bf) {
            local_err |= 2u;
            ctx->eri_out[q] = 0.0f;
            continue;
        }
        if (qmat != NULL &&
            qmat[(size_t)mu * n_bf + nu] * qmat[(size_t)lam * n_bf + sig] <
                tol) {
            ctx->eri_out[q] = 0.0f;
            continue;
        }
        const float val = eval_eri_bf_quartet(
            ctx->bf_shell[mu], ctx->bf_comp[mu], ctx->bf_shell[nu],
            ctx->bf_comp[nu], ctx->bf_shell[lam], ctx->bf_comp[lam],
            ctx->bf_shell[sig], ctx->bf_comp[sig], ctx->shell_geom,
            ctx->shell_meta, ctx->prim_data, ctx->boys_tab);
        if (!isfinite(val)) local_err |= 1u;
        ctx->eri_out[q] = val;
    }
    if (local_err != 0u) {
        __atomic_fetch_or(&ctx->err_mask, local_err, __ATOMIC_RELAXED);
    }
}

typedef struct schwarz_bf_ctx {
    const float *sgeom;
    const uint32_t *smeta;
    const float *prims;
    const uint32_t *bf_shell;
    const uint32_t *bf_comp;
    const float *btab;
    float *q_bf;
    uint32_t n_bf;
    uint32_t n_parts;
    uint32_t err_mask;
} schwarz_bf_ctx;

static void schwarz_bf_part(void *vctx, uint32_t part)
{
    schwarz_bf_ctx *ctx = (schwarz_bf_ctx *)vctx;
    const uint32_t n_bf = ctx->n_bf;
    uint32_t local_err = 0u;
    for (uint32_t mu = part; mu < n_bf; mu += ctx->n_parts) {
        const uint32_t sa = ctx->bf_shell[mu];
        const uint32_t ca = ctx->bf_comp[mu];
        for (uint32_t nu = mu; nu < n_bf; nu++) {
            const uint32_t sb = ctx->bf_shell[nu];
            const uint32_t cb = ctx->bf_comp[nu];
            const float v = eval_eri_bf_quartet(
                sa, ca, sb, cb, sa, ca, sb, cb, ctx->sgeom, ctx->smeta,
                ctx->prims, ctx->btab);
            if (!isfinite(v)) local_err |= 1u;
            const float qv = v > 0.0f ? sqrtf(v) : 0.0f;
            ctx->q_bf[(size_t)mu * n_bf + nu] = qv;
            ctx->q_bf[(size_t)nu * n_bf + mu] = qv;
        }
    }
    if (local_err != 0u) {
        __atomic_fetch_or(&ctx->err_mask, local_err, __ATOMIC_RELAXED);
    }
}

static bm_status compute_bf_lookup_and_schwarz(
    const bm_chem_basis_desc *b, const float *sgeom, const uint32_t *smeta,
    const float *prims, uint32_t threads, int need_schwarz,
    uint32_t **bf_shell_out, uint32_t **bf_comp_out, float **q_bf_out)
{
    const uint32_t n_bf = b->n_bf;
    uint32_t *bfs = (uint32_t *)malloc((size_t)n_bf * sizeof(uint32_t));
    uint32_t *bfc = (uint32_t *)malloc((size_t)n_bf * sizeof(uint32_t));
    float *qbf = need_schwarz
                     ? (float *)malloc((size_t)n_bf * n_bf * sizeof(float))
                     : NULL;
    if (bfs == NULL || bfc == NULL || (need_schwarz && qbf == NULL)) {
        free(bfs);
        free(bfc);
        free(qbf);
        return BM_ERR_MEMORY;
    }
    for (uint32_t s = 0u; s < b->n_shells; s++) {
        const uint32_t nc = bm_chem_shell_ncart(smeta[4u * s + 0u]);
        const uint32_t off = smeta[4u * s + 3u];
        for (uint32_t c = 0u; c < nc; c++) {
            bfs[off + c] = s;
            bfc[off + c] = c;
        }
    }
    if (need_schwarz) {
        const uint32_t n_parts = choose_threads(threads, n_bf);
        schwarz_bf_ctx sc = {sgeom, smeta, prims, bfs,     bfc,
                             bm_chem_boys_table_ptr(), qbf, n_bf, n_parts, 0u};
        if (n_parts == 1u) schwarz_bf_part(&sc, 0u);
        else bm_sme_pool_run(schwarz_bf_part, &sc, n_parts);
        uint32_t em = __atomic_load_n(&sc.err_mask, __ATOMIC_RELAXED);
        if (em != 0u) {
            free(bfs);
            free(bfc);
            free(qbf);
            return emask_to_status(em);
        }
    }
    *bf_shell_out = bfs;
    *bf_comp_out = bfc;
    *q_bf_out = qbf;
    return BM_OK;
}

static bm_status eri_precomp_range_fast(
    const float *shell_geom, const uint32_t *shell_meta, const float *prim_data,
    const uint32_t *quartets, float *eri_out, const bm_chem_eri_params *params,
    uint32_t q_start, uint32_t q_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_chem_eri_range(
    const float *shell_geom, const uint32_t *shell_meta, const float *prim_data,
    const uint32_t *quartets, float *eri_out, const bm_chem_eri_params *params,
    uint32_t q_start, uint32_t q_end)
{
    if (q_start >= q_end || q_end > params->n_quartets) return BM_OK;
    const bm_chem_basis_desc *b = &params->basis;
    const uint32_t total = q_end - q_start;
    if (b->n_bf <= 128u && total >= 512u) {
        return eri_precomp_range_fast(shell_geom, shell_meta, prim_data,
                                      quartets, eri_out, params, q_start,
                                      q_end);
    }
    uint32_t *bfs = NULL, *bfc = NULL;
    float *qbf = NULL;
    bm_status lst = compute_bf_lookup_and_schwarz(
        b, shell_geom, shell_meta, prim_data, params->threads,
        params->schwarz_tol > 0.0f, &bfs, &bfc, &qbf);
    if (lst != BM_OK) return lst;

    const uint32_t n_parts = choose_threads(params->threads, total);
    eri_pool_ctx ctx = {shell_geom,
                        shell_meta,
                        prim_data,
                        bfs,
                        bfc,
                        qbf,
                        quartets,
                        bm_chem_boys_table_ptr(),
                        eri_out,
                        b->n_bf,
                        q_start,
                        q_end,
                        params->schwarz_tol,
                        n_parts,
                        0u};
    if (n_parts == 1u) eri_pool_part(&ctx, 0u);
    else bm_sme_pool_run(eri_pool_part, &ctx, n_parts);
    free(bfs);
    free(bfc);
    free(qbf);
    return emask_to_status(__atomic_load_n(&ctx.err_mask, __ATOMIC_RELAXED));
}

bm_status bm_cpu_chem_eri_f32(const float *shell_geom,
                              const uint32_t *shell_meta,
                              const float *prim_data, const uint32_t *quartets,
                              float *eri_out, const bm_chem_eri_params *params,
                              bm_chem_info *info)
{
    bm_status pst = bm_chem_eri_params_check(params);
    if (pst != BM_OK) return pst;
    if (shell_geom == NULL || shell_meta == NULL || prim_data == NULL ||
        quartets == NULL || eri_out == NULL) {
        return BM_ERR_ARG;
    }
    const bm_chem_basis_desc *b = &params->basis;
    const void *outs[1] = {eri_out};
    const size_t olen[1] = {(size_t)params->n_quartets * sizeof(float)};
    const void *ins[4] = {shell_geom, shell_meta, prim_data, quartets};
    const size_t ilen[4] = {
        (size_t)b->n_shells * 16u, (size_t)b->n_shells * 16u,
        (size_t)b->n_prims * 8u, (size_t)params->n_quartets * 16u};
    if (check_cpu_overlaps(outs, olen, 1, ins, ilen, 4) != BM_OK) {
        return BM_ERR_ARG;
    }
    uint32_t emask =
        validate_basis_arrays(b, NULL, 0, shell_geom, shell_meta, prim_data);
    for (uint32_t q = 0u; q < params->n_quartets; q++) {
        if (quartets[4u * q + 0u] >= b->n_bf ||
            quartets[4u * q + 1u] >= b->n_bf ||
            quartets[4u * q + 2u] >= b->n_bf ||
            quartets[4u * q + 3u] >= b->n_bf) {
            emask |= 2u;
            break;
        }
    }
    if (emask != 0u) return emask_to_status(emask);

    bm_status st = bm_cpu_chem_eri_range(shell_geom, shell_meta, prim_data,
                                         quartets, eri_out, params, 0u,
                                         params->n_quartets);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_quartets;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 3: Direct Schwarz-Screened J & K Fock Matrix Construction
// ---------------------------------------------------------------------------
// Uses precomputed basis-function pair primitive tables sorted descending by
// Schwarz bound Q_{mu, nu} = sqrt((mu nu | mu nu)) so both J and K exit loops
// early with zero O(N^4) tensor storage and 100% cache-line-disjoint rows.

typedef struct fock_bf_pair {
    uint16_t a;
    uint16_t b;
    uint8_t lx;
    uint8_t ly;
    uint8_t lz;
    uint8_t pad0;
    uint16_t n_prim;
    uint16_t pad1;
    uint32_t prim_off;
    float q_bound;
    float ncart_ab;
} fock_bf_pair;

typedef struct fock_pair_prim {
    float gamma;
    float px, py, pz;
    float cc_k;
    float Ex[5];
    float Ey[5];
    float Ez[5];
} fock_pair_prim;

typedef struct fock_precomp {
    uint32_t n_bf;
    uint32_t n_sym_pairs; // upper-triangle significant pairs (a <= b) sorted Q desc
    fock_bf_pair *sym_pairs;
    fock_pair_prim *prims;
    uint32_t *row_off;   // [n_bf + 1] offsets into row_pairs
    uint32_t *row_pair;  // indices into sym_pairs (wait: directed (mu, lam) list)
    uint16_t *row_nbr;   // lam for each entry in row_off[mu]..row_off[mu+1]
    uint32_t *row_pidx;  // index into sym_pairs (canonical a<=b) for (mu, lam)
    float *row_q;        // Q[mu, lam], sorted descending per row mu
    float q_max;
} fock_precomp;

static void fock_precomp_free(fock_precomp *fp)
{
    if (fp == NULL) return;
    free(fp->sym_pairs);
    free(fp->prims);
    free(fp->row_off);
    free(fp->row_pair);
    free(fp->row_nbr);
    free(fp->row_pidx);
    free(fp->row_q);
    memset(fp, 0, sizeof *fp);
}

static int cmp_sym_pair_desc(const void *pa, const void *pb)
{
    const fock_bf_pair *a = (const fock_bf_pair *)pa;
    const fock_bf_pair *b = (const fock_bf_pair *)pb;
    if (a->q_bound < b->q_bound) return 1;
    if (a->q_bound > b->q_bound) return -1;
    if (a->a != b->a) return a->a < b->a ? -1 : 1;
    return a->b < b->b ? -1 : (a->b > b->b ? 1 : 0);
}

typedef struct row_nbr_tmp {
    float q;
    uint32_t pidx;
    uint16_t nbr;
} row_nbr_tmp;

static int cmp_row_nbr_desc(const void *pa, const void *pb)
{
    const row_nbr_tmp *a = (const row_nbr_tmp *)pa;
    const row_nbr_tmp *b = (const row_nbr_tmp *)pb;
    if (a->q < b->q) return 1;
    if (a->q > b->q) return -1;
    return a->nbr < b->nbr ? -1 : (a->nbr > b->nbr ? 1 : 0);
}

static bm_status fock_precomp_build(const bm_chem_basis_desc *b,
                                    const float *sgeom, const uint32_t *smeta,
                                    const float *prims, float schwarz_tol,
                                    uint32_t threads, fock_precomp *out)
{
    memset(out, 0, sizeof *out);
    const uint32_t n_bf = b->n_bf;
    uint32_t *bfs = NULL, *bfc = NULL;
    float *qbf = NULL;
    bm_status lst = compute_bf_lookup_and_schwarz(
        b, sgeom, smeta, prims, threads, 1, &bfs, &bfc, &qbf);
    if (lst != BM_OK) return lst;

    float qmax = 0.0f;
    for (size_t i = 0u; i < (size_t)n_bf * n_bf; i++) {
        if (qbf[i] > qmax) qmax = qbf[i];
    }
    out->n_bf = n_bf;
    out->q_max = qmax;

    const size_t max_sym = ((size_t)n_bf * (size_t)(n_bf + 1u)) / 2u;
    fock_bf_pair *sp = (fock_bf_pair *)malloc(max_sym * sizeof(fock_bf_pair));
    if (sp == NULL) {
        free(bfs);
        free(bfc);
        free(qbf);
        return BM_ERR_MEMORY;
    }

    // Count significant upper-triangle pairs (a <= b) and total prim pairs.
    uint32_t n_sym = 0u;
    size_t total_pp = 0u;
    for (uint32_t mu = 0u; mu < n_bf; mu++) {
        const uint32_t sa = bfs[mu];
        const uint32_t nap = smeta[4u * sa + 2u];
        for (uint32_t nu = mu; nu < n_bf; nu++) {
            const float qv = qbf[(size_t)mu * n_bf + nu];
            if (schwarz_tol > 0.0f && qv * qmax < schwarz_tol) continue;
            const uint32_t sb = bfs[nu];
            const uint32_t nbp = smeta[4u * sb + 2u];
            sp[n_sym].a = (uint16_t)mu;
            sp[n_sym].b = (uint16_t)nu;
            sp[n_sym].q_bound = qv;
            sp[n_sym].lx = 0u;
            sp[n_sym].ly = 0u;
            sp[n_sym].lz = 0u;
            sp[n_sym].n_prim = 0u;
            sp[n_sym].prim_off = 0u;
            sp[n_sym].ncart_ab = 1.0f;
            n_sym++;
            total_pp += (size_t)nap * (size_t)nbp;
        }
    }
    if (n_sym > 1u) {
        qsort(sp, n_sym, sizeof(fock_bf_pair), cmp_sym_pair_desc);
    }

    fock_pair_prim *pp = (fock_pair_prim *)malloc(
        (total_pp > 0u ? total_pp : 1u) * sizeof(fock_pair_prim));
    uint32_t *row_off = (uint32_t *)calloc((size_t)n_bf + 1u, sizeof(uint32_t));
    if (pp == NULL || row_off == NULL) {
        free(bfs);
        free(bfc);
        free(qbf);
        free(sp);
        free(pp);
        free(row_off);
        return BM_ERR_MEMORY;
    }

    uint32_t p_cursor = 0u;
    for (uint32_t i = 0u; i < n_sym; i++) {
        const uint32_t mu = sp[i].a;
        const uint32_t nu = sp[i].b;
        bf_pair_prim tmp[BM_CHEM_MAX_PRIM * BM_CHEM_MAX_PRIM];
        uint32_t lx = 0u, ly = 0u, lz = 0u;
        float nc = 1.0f;
        const uint32_t cnt = build_bf_pair_prims(
            bfs[mu], bfc[mu], bfs[nu], bfc[nu], sgeom, smeta, prims, tmp, &lx,
            &ly, &lz, &nc);
        sp[i].lx = (uint8_t)lx;
        sp[i].ly = (uint8_t)ly;
        sp[i].lz = (uint8_t)lz;
        sp[i].ncart_ab = nc;
        sp[i].prim_off = p_cursor;
        sp[i].n_prim = (uint16_t)cnt;
        for (uint32_t k = 0u; k < cnt; k++) {
            pp[p_cursor].gamma = tmp[k].gamma;
            pp[p_cursor].px = tmp[k].px;
            pp[p_cursor].py = tmp[k].py;
            pp[p_cursor].pz = tmp[k].pz;
            pp[p_cursor].cc_k = tmp[k].cc_k;
            for (uint32_t t = 0u; t < 5u; t++) {
                pp[p_cursor].Ex[t] = tmp[k].Ex[t];
                pp[p_cursor].Ey[t] = tmp[k].Ey[t];
                pp[p_cursor].Ez[t] = tmp[k].Ez[t];
            }
            p_cursor++;
        }
        row_off[mu + 1u]++;
        if (nu != mu) row_off[nu + 1u]++;
    }
    for (uint32_t mu = 0u; mu < n_bf; mu++) row_off[mu + 1u] += row_off[mu];
    const uint32_t total_dir = row_off[n_bf];

    uint16_t *rnbr = (uint16_t *)malloc((total_dir > 0u ? total_dir : 1u) *
                                        sizeof(uint16_t));
    uint32_t *rpidx = (uint32_t *)malloc((total_dir > 0u ? total_dir : 1u) *
                                         sizeof(uint32_t));
    float *rq = (float *)malloc((total_dir > 0u ? total_dir : 1u) *
                                sizeof(float));
    row_nbr_tmp *rtmp = (row_nbr_tmp *)malloc(
        (total_dir > 0u ? total_dir : 1u) * sizeof(row_nbr_tmp));
    uint32_t *rcur = (uint32_t *)malloc((size_t)n_bf * sizeof(uint32_t));
    if (rnbr == NULL || rpidx == NULL || rq == NULL || rtmp == NULL ||
        rcur == NULL) {
        free(bfs);
        free(bfc);
        free(qbf);
        free(sp);
        free(pp);
        free(row_off);
        free(rnbr);
        free(rpidx);
        free(rq);
        free(rtmp);
        free(rcur);
        return BM_ERR_MEMORY;
    }
    for (uint32_t mu = 0u; mu < n_bf; mu++) rcur[mu] = row_off[mu];
    for (uint32_t i = 0u; i < n_sym; i++) {
        const uint32_t mu = sp[i].a;
        const uint32_t nu = sp[i].b;
        const float qv = sp[i].q_bound;
        rtmp[rcur[mu]++] = (row_nbr_tmp){qv, i, (uint16_t)nu};
        if (nu != mu) {
            rtmp[rcur[nu]++] = (row_nbr_tmp){qv, i, (uint16_t)mu};
        }
    }
    for (uint32_t mu = 0u; mu < n_bf; mu++) {
        const uint32_t beg = row_off[mu];
        const uint32_t cnt = row_off[mu + 1u] - beg;
        if (cnt > 1u) qsort(rtmp + beg, cnt, sizeof(row_nbr_tmp), cmp_row_nbr_desc);
        for (uint32_t k = 0u; k < cnt; k++) {
            rnbr[beg + k] = rtmp[beg + k].nbr;
            rpidx[beg + k] = rtmp[beg + k].pidx;
            rq[beg + k] = rtmp[beg + k].q;
        }
    }

    free(bfs);
    free(bfc);
    free(qbf);
    free(rtmp);
    free(rcur);

    out->n_sym_pairs = n_sym;
    out->sym_pairs = sp;
    out->prims = pp;
    out->row_off = row_off;
    out->row_nbr = rnbr;
    out->row_pidx = rpidx;
    out->row_q = rq;
    return BM_OK;
}

static inline float eval_eri_le4_scalar(
    float r0, float r1, float r2, float r3, float r4, float pqx, float pqy,
    float pqz, float wx0, float wx1, float wx2, float wx3, float wx4, float wy0,
    float wy1, float wy2, float wy3, float wy4, float wz0, float wz1, float wz2,
    float wz3, float wz4)
{
    const float x2 = pqx * pqx;
    const float ax0 = wx0;
    const float ax1 = pqx * wx1 + wx2;
    const float ax2 = x2 * wx2 + 3.0f * pqx * wx3 + 3.0f * wx4;
    const float ax3 = x2 * pqx * wx3 + 6.0f * x2 * wx4;
    const float ax4 = x2 * x2 * wx4;
    const float b0 = ax0 * r0 + ax1 * r1 + ax2 * r2 + ax3 * r3 + ax4 * r4;
    const float b1 = ax0 * r1 + ax1 * r2 + ax2 * r3 + ax3 * r4;
    const float b2 = ax0 * r2 + ax1 * r3 + ax2 * r4;
    const float b3 = ax0 * r3 + ax1 * r4;
    const float b4 = ax0 * r4;

    const float y2 = pqy * pqy;
    const float ay0 = wy0;
    const float ay1 = pqy * wy1 + wy2;
    const float ay2 = y2 * wy2 + 3.0f * pqy * wy3 + 3.0f * wy4;
    const float ay3 = y2 * pqy * wy3 + 6.0f * y2 * wy4;
    const float ay4 = y2 * y2 * wy4;
    const float c0 = ay0 * b0 + ay1 * b1 + ay2 * b2 + ay3 * b3 + ay4 * b4;
    const float c1 = ay0 * b1 + ay1 * b2 + ay2 * b3 + ay3 * b4;
    const float c2 = ay0 * b2 + ay1 * b3 + ay2 * b4;
    const float c3 = ay0 * b3 + ay1 * b4;
    const float c4 = ay0 * b4;

    const float z2 = pqz * pqz;
    const float az0 = wz0;
    const float az1 = pqz * wz1 + wz2;
    const float az2 = z2 * wz2 + 3.0f * pqz * wz3 + 3.0f * wz4;
    const float az3 = z2 * pqz * wz3 + 6.0f * z2 * wz4;
    const float az4 = z2 * z2 * wz4;
    return az0 * c0 + az1 * c1 + az2 * c2 + az3 * c3 + az4 * c4;
}

static inline float eval_eri_precomp_pair(const fock_bf_pair *pa,
                                          const fock_bf_pair *pb,
                                          const fock_pair_prim *prims,
                                          const float *btab)
{
    const uint32_t n_bra = pa->n_prim;
    const uint32_t n_ket = pb->n_prim;
    if (n_bra == 0u || n_ket == 0u) return 0.0f;
    const fock_pair_prim *bra = prims + pa->prim_off;
    const fock_pair_prim *ket = prims + pb->prim_off;
    const uint32_t tx_max = (uint32_t)pa->lx + (uint32_t)pb->lx;
    const uint32_t ty_max = (uint32_t)pa->ly + (uint32_t)pb->ly;
    const uint32_t tz_max = (uint32_t)pa->lz + (uint32_t)pb->lz;
    const uint32_t l_tot = tx_max + ty_max + tz_max;

    double total = 0.0;
    if (l_tot == 0u) {
        for (uint32_t i = 0u; i < n_bra; i++) {
            const float gp = bra[i].gamma;
            const float px = bra[i].px, py = bra[i].py, pz = bra[i].pz;
            const float cb = bra[i].cc_k;
            for (uint32_t j = 0u; j < n_ket; j++) {
                const float gq = ket[j].gamma;
                const float gsum = gp + gq;
                const float rho = (gp * gq) / gsum;
                const float pqx = px - ket[j].px;
                const float pqy = py - ket[j].py;
                const float pqz = pz - ket[j].pz;
                const float T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
                float f0;
                boys_eval_f32_fast(0u, T, btab, &f0);
                const float pref =
                    ((float)CHEM_TWO_PI_5_2 / (gp * gq * sqrtf(gsum))) *
                    (cb * ket[j].cc_k);
                total += (double)(pref * f0);
            }
        }
        return (float)(total * (double)(pa->ncart_ab * pb->ncart_ab));
    }
    if (l_tot <= 4u && pa->lx <= 2u && pb->lx <= 2u && pa->ly <= 2u &&
        pb->ly <= 2u && pa->lz <= 2u && pb->lz <= 2u) {
        for (uint32_t i = 0u; i < n_bra; i++) {
            const float gp = bra[i].gamma;
            const float px = bra[i].px, py = bra[i].py, pz = bra[i].pz;
            const float cb = bra[i].cc_k;
            const float ex0 = bra[i].Ex[0];
            const float ex1 = pa->lx >= 1u ? bra[i].Ex[1] : 0.0f;
            const float ex2 = pa->lx >= 2u ? bra[i].Ex[2] : 0.0f;
            const float ey0 = bra[i].Ey[0];
            const float ey1 = pa->ly >= 1u ? bra[i].Ey[1] : 0.0f;
            const float ey2 = pa->ly >= 2u ? bra[i].Ey[2] : 0.0f;
            const float ez0 = bra[i].Ez[0];
            const float ez1 = pa->lz >= 1u ? bra[i].Ez[1] : 0.0f;
            const float ez2 = pa->lz >= 2u ? bra[i].Ez[2] : 0.0f;
            for (uint32_t j = 0u; j < n_ket; j++) {
                const float gq = ket[j].gamma;
                const float gsum = gp + gq;
                const float rho = (gp * gq) / gsum;
                const float pqx = px - ket[j].px;
                const float pqy = py - ket[j].py;
                const float pqz = pz - ket[j].pz;
                const float T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
                float F[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                boys_eval_f32_fast(l_tot, T, btab, F);
                const float m2r = -2.0f * rho;
                const float r0 = F[0];
                const float r1 = m2r * F[1];
                const float p2 = m2r * m2r;
                const float r2 = p2 * F[2];
                const float r3 = (p2 * m2r) * F[3];
                const float r4 = (p2 * p2) * F[4];

                const float fx0 = ket[j].Ex[0];
                const float fx1 = pb->lx >= 1u ? -ket[j].Ex[1] : 0.0f;
                const float fx2 = pb->lx >= 2u ? ket[j].Ex[2] : 0.0f;
                const float fy0 = ket[j].Ey[0];
                const float fy1 = pb->ly >= 1u ? -ket[j].Ey[1] : 0.0f;
                const float fy2 = pb->ly >= 2u ? ket[j].Ey[2] : 0.0f;
                const float fz0 = ket[j].Ez[0];
                const float fz1 = pb->lz >= 1u ? -ket[j].Ez[1] : 0.0f;
                const float fz2 = pb->lz >= 2u ? ket[j].Ez[2] : 0.0f;

                const float val = eval_eri_le4_scalar(
                    r0, r1, r2, r3, r4, pqx, pqy, pqz, ex0 * fx0,
                    ex1 * fx0 + ex0 * fx1, ex2 * fx0 + ex1 * fx1 + ex0 * fx2,
                    ex2 * fx1 + ex1 * fx2, ex2 * fx2, ey0 * fy0,
                    ey1 * fy0 + ey0 * fy1, ey2 * fy0 + ey1 * fy1 + ey0 * fy2,
                    ey2 * fy1 + ey1 * fy2, ey2 * fy2, ez0 * fz0,
                    ez1 * fz0 + ez0 * fz1, ez2 * fz0 + ez1 * fz1 + ez0 * fz2,
                    ez2 * fz1 + ez1 * fz2, ez2 * fz2);
                const float pref =
                    ((float)CHEM_TWO_PI_5_2 / (gp * gq * sqrtf(gsum))) *
                    (cb * ket[j].cc_k);
                total += (double)(pref * val);
            }
        }
        return (float)(total * (double)(pa->ncart_ab * pb->ncart_ab));
    }

    for (uint32_t i = 0u; i < n_bra; i++) {
        const float gp = bra[i].gamma;
        const float px = bra[i].px, py = bra[i].py, pz = bra[i].pz;
        const float cb = bra[i].cc_k;
        for (uint32_t j = 0u; j < n_ket; j++) {
            const float gq = ket[j].gamma;
            const float gsum = gp + gq;
            const float rho = (gp * gq) / gsum;
            const float pqx = px - ket[j].px;
            const float pqy = py - ket[j].py;
            const float pqz = pz - ket[j].pz;
            const float T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
            float F[9];
            boys_eval_f32_fast(l_tot, T, btab, F);
            float r0[9];
            const float m2r = -2.0f * rho;
            float pw = 1.0f;
            for (uint32_t m = 0u; m <= l_tot; m++) {
                r0[m] = pw * F[m];
                pw *= m2r;
            }
            float Wx[9], Wy[9], Wz[9];
            for (uint32_t t = 0u; t <= tx_max; t++) Wx[t] = 0.0f;
            for (uint32_t t = 0u; t <= pa->lx; t++) {
                const float ea = bra[i].Ex[t];
                for (uint32_t tau = 0u; tau <= pb->lx; tau++) {
                    const float sgn = (tau & 1u) ? -1.0f : 1.0f;
                    Wx[t + tau] += ea * sgn * ket[j].Ex[tau];
                }
            }
            for (uint32_t u = 0u; u <= ty_max; u++) Wy[u] = 0.0f;
            for (uint32_t u = 0u; u <= pa->ly; u++) {
                const float ea = bra[i].Ey[u];
                for (uint32_t nu = 0u; nu <= pb->ly; nu++) {
                    const float sgn = (nu & 1u) ? -1.0f : 1.0f;
                    Wy[u + nu] += ea * sgn * ket[j].Ey[nu];
                }
            }
            for (uint32_t v = 0u; v <= tz_max; v++) Wz[v] = 0.0f;
            for (uint32_t v = 0u; v <= pa->lz; v++) {
                const float ea = bra[i].Ez[v];
                for (uint32_t phi = 0u; phi <= pb->lz; phi++) {
                    const float sgn = (phi & 1u) ? -1.0f : 1.0f;
                    Wz[v + phi] += ea * sgn * ket[j].Ez[phi];
                }
            }
            float b_buf[9], c_buf[9], val_z[1];
            hermite_axis_contract(tx_max, ty_max + tz_max, pqx, Wx, r0, b_buf);
            hermite_axis_contract(ty_max, tz_max, pqy, Wy, b_buf, c_buf);
            hermite_axis_contract(tz_max, 0u, pqz, Wz, c_buf, val_z);
            const double pref =
                CHEM_TWO_PI_5_2 /
                ((double)gp * (double)gq * sqrt((double)gsum));
            total += pref * (double)cb * (double)ket[j].cc_k * (double)val_z[0];
        }
    }
    return (float)(total * (double)(pa->ncart_ab * pb->ncart_ab));
}

typedef struct eri_precomp_ctx {
    const fock_bf_pair *sp;
    const fock_pair_prim *prims;
    const uint32_t *sym_map;
    const uint32_t *quartets;
    const float *btab;
    float *eri_out;
    uint32_t n_bf;
    uint32_t q_start;
    uint32_t q_end;
    float schwarz_tol;
    uint32_t n_parts;
    uint32_t err_mask;
} eri_precomp_ctx;

static void eri_precomp_part(void *vctx, uint32_t part)
{
    eri_precomp_ctx *ctx = (eri_precomp_ctx *)vctx;
    const uint32_t total = ctx->q_end - ctx->q_start;
    const uint32_t lo =
        ctx->q_start + (uint32_t)(((uint64_t)total * part) / ctx->n_parts);
    const uint32_t hi =
        ctx->q_start +
        (uint32_t)(((uint64_t)total * (part + 1u)) / ctx->n_parts);
    const uint32_t n = ctx->n_bf;
    const float tol = ctx->schwarz_tol;
    const fock_bf_pair *sp = ctx->sp;
    const fock_pair_prim *prims = ctx->prims;
    const uint32_t *smap = ctx->sym_map;
    const float *btab = ctx->btab;
    uint32_t local_err = 0u;
    for (uint32_t q = lo; q < hi; q++) {
        const uint32_t a = ctx->quartets[4u * q + 0u];
        const uint32_t b_i = ctx->quartets[4u * q + 1u];
        const uint32_t c = ctx->quartets[4u * q + 2u];
        const uint32_t d = ctx->quartets[4u * q + 3u];
        if (a >= n || b_i >= n || c >= n || d >= n) {
            local_err |= 2u;
            continue;
        }
        const uint32_t ia = smap[(size_t)a * n + b_i];
        const uint32_t ib = smap[(size_t)c * n + d];
        if (ia == UINT32_MAX || ib == UINT32_MAX) {
            ctx->eri_out[q] = 0.0f;
            continue;
        }
        const fock_bf_pair *pab = &sp[ia];
        const fock_bf_pair *pcd = &sp[ib];
        if (tol > 0.0f && pab->q_bound * pcd->q_bound < tol) {
            ctx->eri_out[q] = 0.0f;
            continue;
        }
        const float v = eval_eri_precomp_pair(pab, pcd, prims, btab);
        if (!isfinite(v)) local_err |= 1u;
        ctx->eri_out[q] = v;
    }
    if (local_err != 0u) {
        __atomic_fetch_or(&ctx->err_mask, local_err, __ATOMIC_RELAXED);
    }
}

static bm_status eri_precomp_range_fast(
    const float *shell_geom, const uint32_t *shell_meta, const float *prim_data,
    const uint32_t *quartets, float *eri_out, const bm_chem_eri_params *params,
    uint32_t q_start, uint32_t q_end)
{
    const bm_chem_basis_desc *b = &params->basis;
    const uint32_t n = b->n_bf;
    fock_precomp fp;
    bm_status bst = fock_precomp_build(b, shell_geom, shell_meta, prim_data,
                                       params->schwarz_tol, params->threads,
                                       &fp);
    if (bst != BM_OK) return bst;
    uint32_t *smap = (uint32_t *)malloc((size_t)n * n * sizeof(uint32_t));
    if (smap == NULL) {
        fock_precomp_free(&fp);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < (size_t)n * n; i++) smap[i] = UINT32_MAX;
    for (uint32_t k = 0u; k < fp.n_sym_pairs; k++) {
        uint32_t a = fp.sym_pairs[k].a, b_i = fp.sym_pairs[k].b;
        smap[(size_t)a * n + b_i] = k;
        smap[(size_t)b_i * n + a] = k;
    }
    const uint32_t total = q_end - q_start;
    const uint32_t n_parts = choose_threads(params->threads, total);
    eri_precomp_ctx ctx = {fp.sym_pairs,
                           fp.prims,
                           smap,
                           quartets,
                           bm_chem_boys_table_ptr(),
                           eri_out,
                           n,
                           q_start,
                           q_end,
                           params->schwarz_tol,
                           n_parts,
                           0u};
    if (n_parts == 1u) eri_precomp_part(&ctx, 0u);
    else bm_sme_pool_run(eri_precomp_part, &ctx, n_parts);
    free(smap);
    fock_precomp_free(&fp);
    return emask_to_status(__atomic_load_n(&ctx.err_mask, __ATOMIC_RELAXED));
}

typedef struct fock_pool_ctx {
    const fock_precomp *fp;
    const float *density;
    const float *p_sym; // scaled P[lam, sig] * (lam == sig ? 1 : 2) for sym_pairs
    const uint32_t *sym_map; // [n_bf * n_bf] -> sym_pairs idx or UINT32_MAX
    const float *btab;
    float *j_out;
    float *k_out;
    uint32_t row_start;
    uint32_t row_end;
    int mirror_lower;
    float schwarz_tol;
    uint32_t n_parts;
    uint32_t err_mask;
} fock_pool_ctx;

static void fock_pool_part(void *vctx, uint32_t part)
{
    fock_pool_ctx *ctx = (fock_pool_ctx *)vctx;
    const fock_precomp *fp = ctx->fp;
    const uint32_t n_bf = fp->n_bf;
    const float tol = ctx->schwarz_tol;
    const float *P = ctx->density;
    const float *psym = ctx->p_sym;
    const fock_bf_pair *sp = fp->sym_pairs;
    const fock_pair_prim *prims = fp->prims;
    const float *btab = ctx->btab;
    uint32_t local_err = 0u;

    for (uint32_t mu = ctx->row_start + part; mu < ctx->row_end;
         mu += ctx->n_parts) {
        const uint32_t rb_mu = fp->row_off[mu];
        const uint32_t re_mu = fp->row_off[mu + 1u];
        for (uint32_t nu = mu; nu < n_bf; nu++) {
            double j_acc = 0.0;
            const uint32_t bra_idx = ctx->sym_map[(size_t)mu * n_bf + nu];
            if (ctx->j_out != NULL && bra_idx != UINT32_MAX) {
                const fock_bf_pair *pab = &sp[bra_idx];
                const float q_ab = pab->q_bound;
                for (uint32_t ki = 0u; ki < fp->n_sym_pairs; ki++) {
                    const float q_prod = q_ab * sp[ki].q_bound;
                    if (tol > 0.0f && q_prod < tol) break;
                    const float pv = psym[ki];
                    if (pv == 0.0f) continue;
                    if (tol > 0.0f && q_prod * fabsf(pv) < tol) continue;
                    const float eri =
                        eval_eri_precomp_pair(pab, &sp[ki], prims, btab);
                    j_acc += (double)eri * (double)pv;
                }
            }

            double k_acc = 0.0;
            if (ctx->k_out != NULL) {
                const uint32_t rb_nu = fp->row_off[nu];
                const uint32_t re_nu = fp->row_off[nu + 1u];
                const float q_nu_max =
                    (rb_nu < re_nu) ? fp->row_q[rb_nu] : 0.0f;
                for (uint32_t ia = rb_mu; ia < re_mu; ia++) {
                    const float q_ml = fp->row_q[ia];
                    if (tol > 0.0f && q_ml * q_nu_max < tol) break;
                    const uint32_t lam = fp->row_nbr[ia];
                    const fock_bf_pair *p_ml = &sp[fp->row_pidx[ia]];
                    const float *p_row = P + (size_t)lam * n_bf;
                    for (uint32_t ib = rb_nu; ib < re_nu; ib++) {
                        const float q_prod = q_ml * fp->row_q[ib];
                        if (tol > 0.0f && q_prod < tol) break;
                        const uint32_t sig = fp->row_nbr[ib];
                        const float pv = p_row[sig];
                        if (pv == 0.0f) continue;
                        if (tol > 0.0f && q_prod * fabsf(pv) < tol) continue;
                        const float eri = eval_eri_precomp_pair(
                            p_ml, &sp[fp->row_pidx[ib]], prims, btab);
                        k_acc += (double)eri * (double)pv;
                    }
                }
            }

            const size_t idx_up = (size_t)mu * n_bf + nu;
            const size_t idx_lo = (size_t)nu * n_bf + mu;
            if (ctx->j_out != NULL) {
                const float jv = (float)j_acc;
                if (!isfinite(jv)) local_err |= 1u;
                ctx->j_out[idx_up] = jv;
                if (ctx->mirror_lower && nu > mu) ctx->j_out[idx_lo] = jv;
            }
            if (ctx->k_out != NULL) {
                const float kv = (float)k_acc;
                if (!isfinite(kv)) local_err |= 1u;
                ctx->k_out[idx_up] = kv;
                if (ctx->mirror_lower && nu > mu) ctx->k_out[idx_lo] = kv;
            }
        }
    }
    if (local_err != 0u) {
        __atomic_fetch_or(&ctx->err_mask, local_err, __ATOMIC_RELAXED);
    }
}

static bm_status fock_eval_precomp_range(const fock_precomp *fp,
                                         const float *density, float *j_out,
                                         float *k_out, float schwarz_tol,
                                         uint32_t threads, uint32_t row_start,
                                         uint32_t row_end, int mirror_lower)
{
    if (row_start >= row_end || row_end > fp->n_bf) return BM_OK;
    const uint32_t n_bf = fp->n_bf;
    float *psym = (float *)malloc((fp->n_sym_pairs > 0u ? fp->n_sym_pairs : 1u) *
                                  sizeof(float));
    uint32_t *smap =
        (uint32_t *)malloc((size_t)n_bf * n_bf * sizeof(uint32_t));
    if (psym == NULL || smap == NULL) {
        free(psym);
        free(smap);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < (size_t)n_bf * n_bf; i++) smap[i] = UINT32_MAX;
    for (uint32_t i = 0u; i < fp->n_sym_pairs; i++) {
        const uint32_t a = fp->sym_pairs[i].a;
        const uint32_t b = fp->sym_pairs[i].b;
        smap[(size_t)a * n_bf + b] = i;
        smap[(size_t)b * n_bf + a] = i;
        psym[i] = (a == b) ? density[(size_t)a * n_bf + b]
                           : (density[(size_t)a * n_bf + b] +
                              density[(size_t)b * n_bf + a]);
    }

    const uint32_t rows = row_end - row_start;
    const uint32_t n_parts = choose_threads(threads, rows);
    fock_pool_ctx ctx = {fp,
                         density,
                         psym,
                         smap,
                         bm_chem_boys_table_ptr(),
                         j_out,
                         k_out,
                         row_start,
                         row_end,
                         mirror_lower,
                         schwarz_tol,
                         n_parts,
                         0u};
    if (n_parts == 1u) fock_pool_part(&ctx, 0u);
    else bm_sme_pool_run(fock_pool_part, &ctx, n_parts);

    free(psym);
    free(smap);
    return emask_to_status(__atomic_load_n(&ctx.err_mask, __ATOMIC_RELAXED));
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_chem_fock_build_range(
    const float *shell_geom, const uint32_t *shell_meta, const float *prim_data,
    const float *density, float *j_out, float *k_out,
    const bm_chem_fock_params *params, uint32_t row_start, uint32_t row_end,
    int mirror_lower)
{
    if (row_start >= row_end || row_end > params->basis.n_bf) return BM_OK;
    fock_precomp fp;
    bm_status st = fock_precomp_build(&params->basis, shell_geom, shell_meta,
                                      prim_data, params->schwarz_tol,
                                      params->threads, &fp);
    if (st != BM_OK) return st;
    st = fock_eval_precomp_range(&fp, density, j_out, k_out,
                                 params->schwarz_tol, params->threads,
                                 row_start, row_end, mirror_lower);
    fock_precomp_free(&fp);
    return st;
}

bm_status bm_cpu_chem_fock_build_f32(const float *shell_geom,
                                     const uint32_t *shell_meta,
                                     const float *prim_data,
                                     const float *density, float *j_out,
                                     float *k_out,
                                     const bm_chem_fock_params *params,
                                     bm_chem_info *info)
{
    bm_status pst = bm_chem_fock_params_check(params);
    if (pst != BM_OK) return pst;
    if (shell_geom == NULL || shell_meta == NULL || prim_data == NULL ||
        density == NULL || (j_out == NULL && k_out == NULL)) {
        return BM_ERR_ARG;
    }
    const bm_chem_basis_desc *b = &params->basis;
    const size_t mat_b = (size_t)b->n_bf * (size_t)b->n_bf * sizeof(float);
    const void *outs[2] = {j_out, k_out};
    const size_t olen[2] = {j_out != NULL ? mat_b : 0u,
                            k_out != NULL ? mat_b : 0u};
    const void *ins[4] = {shell_geom, shell_meta, prim_data, density};
    const size_t ilen[4] = {(size_t)b->n_shells * 16u,
                            (size_t)b->n_shells * 16u, (size_t)b->n_prims * 8u,
                            mat_b};
    if (check_cpu_overlaps(outs, olen, 2, ins, ilen, 4) != BM_OK) {
        return BM_ERR_ARG;
    }
    uint32_t emask =
        validate_basis_arrays(b, NULL, 0, shell_geom, shell_meta, prim_data);
    emask |= validate_f32_array(density, (size_t)b->n_bf * b->n_bf);
    if (emask != 0u) return emask_to_status(emask);

    bm_status st = bm_cpu_chem_fock_build_range(shell_geom, shell_meta,
                                                prim_data, density, j_out,
                                                k_out, params, 0u, b->n_bf, 1);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = b->n_bf;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 4: Direct Closed-Shell RHF-SCF + Pulay DIIS Solver
// ---------------------------------------------------------------------------

static bm_status cpu_sgemm_baremetal(size_t m, size_t n, size_t k,
                                     const float *a, const float *b, float *c,
                                     uint32_t threads)
{
    if (bm_sme_present() && m * n * k >= 4096u) {
        return bm_sme_sgemm(m, n, k, a, b, c, threads);
    }
    for (size_t i = 0u; i < m; i++) {
        float *ci = c + i * n;
        for (size_t j = 0u; j < n; j++) ci[j] = 0.0f;
        for (size_t p = 0u; p < k; p++) {
            const float aip = a[i * k + p];
            const float *bp = b + p * n;
            size_t j = 0u;
            const float32x4_t va = vdupq_n_f32(aip);
            for (; j + 4u <= n; j += 4u) {
                vst1q_f32(ci + j, vfmaq_f32(vld1q_f32(ci + j), va,
                                            vld1q_f32(bp + j)));
            }
            for (; j < n; j++) ci[j] = fmaf(aip, bp[j], ci[j]);
        }
    }
    return BM_OK;
}

// Solves equilibrated (m+1)x(m+1) Pulay DIIS system in double with partial pivoting.
static int solve_diis_f64(uint32_t m, const double *B_raw, double *c_out)
{
    const uint32_t dim = m + 1u;
    double A[(BM_CHEM_MAX_DIIS + 1u) * (BM_CHEM_MAX_DIIS + 1u)];
    double rhs[BM_CHEM_MAX_DIIS + 1u];
    double s_vec[BM_CHEM_MAX_DIIS], u_vec[BM_CHEM_MAX_DIIS];
    double s_min = 1.0e300;
    for (uint32_t i = 0u; i < m; i++) {
        const double d = B_raw[i * m + i];
        if (!(d > 0.0) || !isfinite(d)) return 0;
        const double si = sqrt(d);
        s_vec[i] = si;
        if (si < s_min) s_min = si;
    }
    if (!(s_min > 0.0) || !isfinite(s_min)) return 0;
    for (uint32_t i = 0u; i < m; i++) {
        u_vec[i] = s_min / s_vec[i];
        for (uint32_t j = 0u; j < m; j++) {
            A[i * dim + j] =
                (i == j) ? 1.0 : (B_raw[i * m + j] / (s_vec[i] * s_vec[j]));
        }
        A[i * dim + m] = -u_vec[i];
        A[m * dim + i] = -u_vec[i];
        rhs[i] = 0.0;
    }
    A[m * dim + m] = 0.0;
    rhs[m] = -1.0;

    for (uint32_t k = 0u; k < dim; k++) {
        uint32_t piv = k;
        double mx = fabs(A[k * dim + k]);
        for (uint32_t r = k + 1u; r < dim; r++) {
            const double v = fabs(A[r * dim + k]);
            if (v > mx) {
                mx = v;
                piv = r;
            }
        }
        if (!isfinite(mx) || mx < 1.0e-13) return 0;
        if (piv != k) {
            for (uint32_t j = k; j < dim; j++) {
                double t = A[k * dim + j];
                A[k * dim + j] = A[piv * dim + j];
                A[piv * dim + j] = t;
            }
            double tr = rhs[k];
            rhs[k] = rhs[piv];
            rhs[piv] = tr;
        }
        const double inv_p = 1.0 / A[k * dim + k];
        for (uint32_t r = k + 1u; r < dim; r++) {
            const double fac = A[r * dim + k] * inv_p;
            for (uint32_t j = k + 1u; j < dim; j++) {
                A[r * dim + j] -= fac * A[k * dim + j];
            }
            rhs[r] -= fac * rhs[k];
        }
    }
    double sol[BM_CHEM_MAX_DIIS + 1u];
    for (int i = (int)dim - 1; i >= 0; i--) {
        double s = rhs[i];
        for (uint32_t j = (uint32_t)i + 1u; j < dim; j++) {
            s -= A[(uint32_t)i * dim + j] * sol[j];
        }
        const double d = A[(uint32_t)i * dim + (uint32_t)i];
        if (fabs(d) < 1.0e-13) return 0;
        sol[i] = s / d;
        if (!isfinite(sol[i])) return 0;
    }
    double csum = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        const double ci = sol[i] * u_vec[i];
        if (!isfinite(ci) || fabs(ci) > 1.0e3) return 0;
        c_out[i] = ci;
        csum += ci;
    }
    if (!isfinite(csum) || fabs(csum - 1.0) > 1.0e-3) return 0;
    return 1;
}

static double overflow_safe_frob_f32(const float *mat, size_t n)
{
    double gmx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const float v = mat[i];
        if (!isfinite(v)) return (double)INFINITY;
        const double av = fabs((double)v);
        if (av > gmx) gmx = av;
    }
    if (gmx == 0.0) return 0.0;
    const double inv = (gmx > 1.0e15) ? (1.0 / gmx) : 1.0;
    double s2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double x = (double)mat[i] * inv;
        s2 += x * x;
    }
    return sqrt(s2) * ((gmx > 1.0e15) ? gmx : 1.0);
}

static void form_density_from_c(uint32_t n_bf, uint32_t n_occ, const float *C,
                                float *P)
{
    for (uint32_t mu = 0u; mu < n_bf; mu++) {
        const float *cm = C + (size_t)mu * n_bf;
        for (uint32_t nu = mu; nu < n_bf; nu++) {
            const float *cn = C + (size_t)nu * n_bf;
            double acc = 0.0;
            for (uint32_t i = 0u; i < n_occ; i++) {
                acc += (double)cm[i] * (double)cn[i];
            }
            const float pv = (float)(2.0 * acc);
            P[(size_t)mu * n_bf + nu] = pv;
            P[(size_t)nu * n_bf + mu] = pv;
        }
    }
}

bm_status bm_cpu_chem_rhf_scf_f32(
    const float *atom_xyzq, const float *shell_geom, const uint32_t *shell_meta,
    const float *prim_data, float *density_out, float *fock_out, float *eps_out,
    float *coeff_out, float *energies_out,
    const bm_chem_rhf_scf_params *params, bm_chem_info *info)
{
    bm_status pst = bm_chem_rhf_scf_params_check(params);
    if (pst != BM_OK) return pst;
    if (atom_xyzq == NULL || shell_geom == NULL || shell_meta == NULL ||
        prim_data == NULL || density_out == NULL || eps_out == NULL) {
        return BM_ERR_ARG;
    }
    const bm_chem_basis_desc *b = &params->basis;
    const uint32_t n = b->n_bf;
    const size_t nn = (size_t)n * (size_t)n;
    const size_t mat_b = nn * sizeof(float);

    const void *outs[5] = {density_out, fock_out, eps_out, coeff_out,
                           energies_out};
    const size_t olen[5] = {mat_b, fock_out != NULL ? mat_b : 0u,
                            (size_t)n * sizeof(float),
                            coeff_out != NULL ? mat_b : 0u,
                            energies_out != NULL ? 16u : 0u};
    const void *ins[4] = {atom_xyzq, shell_geom, shell_meta, prim_data};
    const size_t ilen[4] = {
        (size_t)b->n_atoms * 16u, (size_t)b->n_shells * 16u,
        (size_t)b->n_shells * 16u, (size_t)b->n_prims * 8u};
    if (check_cpu_overlaps(outs, olen, 5, ins, ilen, 4) != BM_OK) {
        return BM_ERR_ARG;
    }

    const uint32_t emask = validate_basis_arrays(b, atom_xyzq, 1, shell_geom,
                                                 shell_meta, prim_data);
    if (emask != 0u) return emask_to_status(emask);

    const uint32_t n_occ = params->n_electrons / 2u;
    const uint32_t diis_cap =
        (params->flags & BM_CHEM_FLAG_SCF_NO_DIIS) != 0u
            ? 0u
            : (params->diis_max == 0u ? CHEM_DEFAULT_DIIS_MAX
                                      : params->diis_max);
    const double e_tol = (double)(params->energy_tol == 0.0f
                                      ? CHEM_DEFAULT_E_TOL
                                      : params->energy_tol);
    const double c_tol = (double)(params->comm_tol == 0.0f
                                      ? CHEM_DEFAULT_COMM_TOL
                                      : params->comm_tol);
    const float s_tol = params->schwarz_tol == 0.0f ? CHEM_DEFAULT_SCHWARZ_TOL
                                                    : params->schwarz_tol;
    const int fixed_iters =
        (params->flags & BM_CHEM_FLAG_SCF_FIXED_ITERS) != 0u;

    // 1. Nuclear repulsion energy E_nuc.
    double e_nuc = 0.0;
    for (uint32_t a = 0u; a < b->n_atoms; a++) {
        const double qa = (double)atom_xyzq[4u * a + 3u];
        if (qa <= 0.0) continue;
        for (uint32_t c = a + 1u; c < b->n_atoms; c++) {
            const double qc = (double)atom_xyzq[4u * c + 3u];
            if (qc <= 0.0) continue;
            const double dx = (double)atom_xyzq[4u * a + 0u] -
                              (double)atom_xyzq[4u * c + 0u];
            const double dy = (double)atom_xyzq[4u * a + 1u] -
                              (double)atom_xyzq[4u * c + 1u];
            const double dz = (double)atom_xyzq[4u * a + 2u] -
                              (double)atom_xyzq[4u * c + 2u];
            e_nuc += (qa * qc) / sqrt(dx * dx + dy * dy + dz * dz);
        }
    }
    if (!isfinite(e_nuc)) return BM_ERR_NONFINITE;

    // Allocate workspace matrices.
    float *S = (float *)malloc(mat_b);
    float *T = (float *)malloc(mat_b);
    float *V = (float *)malloc(mat_b);
    float *Hcore = (float *)malloc(mat_b);
    float *X = (float *)malloc(mat_b);
    float *F = (float *)malloc(mat_b);
    float *F_ext = (float *)malloc(mat_b);
    float *J = (float *)malloc(mat_b);
    float *K = (float *)malloc(mat_b);
    float *P = (float *)malloc(mat_b);
    float *C = (float *)malloc(mat_b);
    float *W1 = (float *)malloc(mat_b);
    float *W2 = (float *)malloc(mat_b);
    float *Rao = (float *)malloc(mat_b);
    float *diis_F = diis_cap > 0u ? (float *)malloc(diis_cap * mat_b) : NULL;
    float *diis_E = diis_cap > 0u ? (float *)malloc(diis_cap * mat_b) : NULL;
    float *s_eig = (float *)malloc((size_t)n * sizeof(float));
    if (!S || !T || !V || !Hcore || !X || !F || !F_ext || !J || !K || !P ||
        !C || !W1 || !W2 || !Rao || !s_eig ||
        (diis_cap > 0u && (!diis_F || !diis_E))) {
        free(S);
        free(T);
        free(V);
        free(Hcore);
        free(X);
        free(F);
        free(F_ext);
        free(J);
        free(K);
        free(P);
        free(C);
        free(W1);
        free(W2);
        free(Rao);
        free(diis_F);
        free(diis_E);
        free(s_eig);
        return BM_ERR_MEMORY;
    }

    bm_status st = BM_OK;
    fock_precomp fp;
    memset(&fp, 0, sizeof fp);

    // 2. 1-electron integrals S, T, V and H_core = T + V.
    bm_chem_one_electron_params oep = {*b, params->threads, 0u};
    st = bm_cpu_chem_one_electron_range(atom_xyzq, shell_geom, shell_meta,
                                        prim_data, S, T, V, &oep, 0u, n, 1);
    if (st != BM_OK) goto cleanup;
    for (size_t i = 0u; i < nn; i++) {
        Hcore[i] = T[i] + V[i];
        if (!isfinite(Hcore[i])) {
            st = BM_ERR_NONFINITE;
            goto cleanup;
        }
    }

    // 3. Symmetric Lowdin orthogonalization X = S^(-1/2) via baremetal SYEVD.
    memcpy(W1, S, mat_b);
    st = bm_cpu_eigen_ssyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, n, W1, n, s_eig,
                             params->threads);
    if (st != BM_OK) goto cleanup;
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(s_eig[i])) {
            st = BM_ERR_NONFINITE;
            goto cleanup;
        }
        if (s_eig[i] <= CHEM_OV_MIN_EIG) {
            st = BM_ERR_RANGE;
            goto cleanup;
        }
    }
    // W1 holds orthonormal eigenvectors U in columns. Form X = U * lam^(-1/2) * U^T.
    for (uint32_t i = 0u; i < n; i++) {
        const float *ui = W1 + (size_t)i * n;
        for (uint32_t j = i; j < n; j++) {
            const float *uj = W1 + (size_t)j * n;
            double acc = 0.0;
            for (uint32_t k = 0u; k < n; k++) {
                acc += ((double)ui[k] * (double)uj[k]) / sqrt((double)s_eig[k]);
            }
            const float xv = (float)acc;
            X[(size_t)i * n + j] = xv;
            X[(size_t)j * n + i] = xv;
        }
    }

    // 4. Precompute Schwarz-screened pair table once for all SCF iterations.
    st = fock_precomp_build(b, shell_geom, shell_meta, prim_data, s_tol,
                            params->threads, &fp);
    if (st != BM_OK) goto cleanup;

    // 5. Core Hamiltonian initial guess: F' = X * Hcore * X.
    st = cpu_sgemm_baremetal(n, n, n, Hcore, X, W1, params->threads);
    if (st != BM_OK) goto cleanup;
    st = cpu_sgemm_baremetal(n, n, n, X, W1, W2, params->threads);
    if (st != BM_OK) goto cleanup;
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = i + 1u; j < n; j++) {
            const float avg =
                0.5f * (W2[(size_t)i * n + j] + W2[(size_t)j * n + i]);
            W2[(size_t)i * n + j] = avg;
            W2[(size_t)j * n + i] = avg;
        }
    }
    st = bm_cpu_eigen_ssyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, n, W2, n,
                             eps_out, params->threads);
    if (st != BM_OK) goto cleanup;
    st = cpu_sgemm_baremetal(n, n, n, X, W2, C, params->threads);
    if (st != BM_OK) goto cleanup;
    form_density_from_c(n, n_occ, C, P);

    // 6. RHF-SCF + Pulay DIIS loop.
    uint32_t diis_cnt = 0u;
    uint32_t diis_head = 0u;
    double e_elec = 0.0;
    double e_prev = 0.0;
    double comm_norm = 0.0;
    uint32_t iters_done = 0u;
    int converged = 0;

    for (uint32_t iter = 0u; iter < params->max_iter; iter++) {
        iters_done = iter + 1u;
        st = fock_eval_precomp_range(&fp, P, J, K, s_tol, params->threads, 0u,
                                     n, 1);
        if (st != BM_OK) goto cleanup;

        double ee = 0.0;
        for (size_t i = 0u; i < nn; i++) {
            const float fv = Hcore[i] + J[i] - 0.5f * K[i];
            if (!isfinite(fv)) {
                st = BM_ERR_NONFINITE;
                goto cleanup;
            }
            F[i] = fv;
            ee += (double)P[i] * ((double)Hcore[i] + (double)fv);
        }
        e_elec = 0.5 * ee;
        if (!isfinite(e_elec)) {
            st = BM_ERR_NONFINITE;
            goto cleanup;
        }

        // Commutator R_ao = F * P * S - S * P * F.
        // Note: (F*P*S)^T = S*P*F because F, P, S are symmetric!
        st = cpu_sgemm_baremetal(n, n, n, F, P, W1, params->threads);
        if (st != BM_OK) goto cleanup;
        st = cpu_sgemm_baremetal(n, n, n, W1, S, W2, params->threads);
        if (st != BM_OK) goto cleanup;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                Rao[(size_t)i * n + j] =
                    W2[(size_t)i * n + j] - W2[(size_t)j * n + i];
            }
        }
        comm_norm = overflow_safe_frob_f32(Rao, nn);
        if (!isfinite(comm_norm)) {
            st = BM_ERR_NONFINITE;
            goto cleanup;
        }

        if (!fixed_iters && iter > 0u && comm_norm <= c_tol &&
            fabs(e_elec - e_prev) <= e_tol) {
            converged = 1;
            // Diagonalize final converged F so eps_out & coeff_out match F.
            st = cpu_sgemm_baremetal(n, n, n, F, X, W1, params->threads);
            if (st != BM_OK) goto cleanup;
            st = cpu_sgemm_baremetal(n, n, n, X, W1, W2, params->threads);
            if (st != BM_OK) goto cleanup;
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = i + 1u; j < n; j++) {
                    const float avg =
                        0.5f * (W2[(size_t)i * n + j] + W2[(size_t)j * n + i]);
                    W2[(size_t)i * n + j] = avg;
                    W2[(size_t)j * n + i] = avg;
                }
            }
            st = bm_cpu_eigen_ssyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, n, W2, n,
                                     eps_out, params->threads);
            if (st != BM_OK) goto cleanup;
            st = cpu_sgemm_baremetal(n, n, n, X, W2, C, params->threads);
            if (st != BM_OK) goto cleanup;
            break;
        }
        e_prev = e_elec;

        // Pulay DIIS extrapolation in orthonormal basis e = X * R_ao * X.
        const float *F_use = F;
        if (diis_cap > 0u) {
            st = cpu_sgemm_baremetal(n, n, n, Rao, X, W1, params->threads);
            if (st != BM_OK) goto cleanup;
            st = cpu_sgemm_baremetal(n, n, n, X, W1, W2, params->threads);
            if (st != BM_OK) goto cleanup;

            const uint32_t slot = diis_head;
            diis_head = (diis_head + 1u) % diis_cap;
            if (diis_cnt < diis_cap) diis_cnt++;
            memcpy(diis_F + (size_t)slot * nn, F, mat_b);
            memcpy(diis_E + (size_t)slot * nn, W2, mat_b);

            if (diis_cnt >= 2u) {
                const uint32_t m = diis_cnt;
                double B_full[BM_CHEM_MAX_DIIS * BM_CHEM_MAX_DIIS];
                for (uint32_t i = 0u; i < m; i++) {
                    const float *ei = diis_E + (size_t)i * nn;
                    for (uint32_t j = i; j < m; j++) {
                        const float *ej = diis_E + (size_t)j * nn;
                        double dot = 0.0;
                        for (size_t q = 0u; q < nn; q++) {
                            dot += (double)ei[q] * (double)ej[q];
                        }
                        B_full[i * BM_CHEM_MAX_DIIS + j] = dot;
                        B_full[j * BM_CHEM_MAX_DIIS + i] = dot;
                    }
                }
                double coeffs[BM_CHEM_MAX_DIIS];
                int solved = 0;
                for (uint32_t msub = m; msub >= 2u && !solved; msub--) {
                    uint32_t idx[BM_CHEM_MAX_DIIS];
                    double B_sub[BM_CHEM_MAX_DIIS * BM_CHEM_MAX_DIIS];
                    double c_sub[BM_CHEM_MAX_DIIS];
                    for (uint32_t k = 0u; k < msub; k++) {
                        idx[k] = (slot + diis_cap - k) % diis_cap;
                    }
                    for (uint32_t i = 0u; i < msub; i++) {
                        for (uint32_t j = 0u; j < msub; j++) {
                            B_sub[i * msub + j] =
                                B_full[idx[i] * BM_CHEM_MAX_DIIS + idx[j]];
                        }
                    }
                    if (solve_diis_f64(msub, B_sub, c_sub)) {
                        for (uint32_t i = 0u; i < m; i++) coeffs[i] = 0.0;
                        for (uint32_t i = 0u; i < msub; i++) {
                            coeffs[idx[i]] = c_sub[i];
                        }
                        solved = 1;
                    }
                }
                if (solved) {
                    for (size_t q = 0u; q < nn; q++) {
                        double acc = 0.0;
                        for (uint32_t i = 0u; i < m; i++) {
                            acc += coeffs[i] *
                                   (double)diis_F[(size_t)i * nn + q];
                        }
                        F_ext[q] = (float)acc;
                    }
                    F_use = F_ext;
                }
            }
        }

        // Transform F' = X * F_use * X, diagonalize, update C and P.
        st = cpu_sgemm_baremetal(n, n, n, F_use, X, W1, params->threads);
        if (st != BM_OK) goto cleanup;
        st = cpu_sgemm_baremetal(n, n, n, X, W1, W2, params->threads);
        if (st != BM_OK) goto cleanup;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = i + 1u; j < n; j++) {
                const float avg =
                    0.5f * (W2[(size_t)i * n + j] + W2[(size_t)j * n + i]);
                W2[(size_t)i * n + j] = avg;
                W2[(size_t)j * n + i] = avg;
            }
        }
        st = bm_cpu_eigen_ssyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, n, W2, n,
                                 eps_out, params->threads);
        if (st != BM_OK) goto cleanup;
        st = cpu_sgemm_baremetal(n, n, n, X, W2, C, params->threads);
        if (st != BM_OK) goto cleanup;
        form_density_from_c(n, n_occ, C, P);
    }

    const double e_tot = e_elec + e_nuc;
    if (!isfinite(e_tot) || !isfinite(e_elec) || !isfinite(e_nuc) ||
        !isfinite(comm_norm)) {
        st = BM_ERR_NONFINITE;
        goto cleanup;
    }

    memcpy(density_out, P, mat_b);
    if (fock_out != NULL) memcpy(fock_out, F, mat_b);
    if (coeff_out != NULL) memcpy(coeff_out, C, mat_b);
    if (energies_out != NULL) {
        energies_out[0] = (float)e_tot;
        energies_out[1] = (float)e_elec;
        energies_out[2] = (float)e_nuc;
        energies_out[3] = (float)comm_norm;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = n;
        info->scf_iters = iters_done;
        info->scf_converged = converged;
        info->e_nuc = e_nuc;
        info->e_elec = e_elec;
        info->e_tot = e_tot;
        info->comm_norm = comm_norm;
    }

cleanup:
    fock_precomp_free(&fp);
    free(S);
    free(T);
    free(V);
    free(Hcore);
    free(X);
    free(F);
    free(F_ext);
    free(J);
    free(K);
    free(P);
    free(C);
    free(W1);
    free(W2);
    free(Rao);
    free(diis_F);
    free(diis_E);
    free(s_eig);
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 5: Molecular DFT Becke-Grid XC (Slater+VWN5 LDA & PBE GGA)
// ---------------------------------------------------------------------------

// Evaluates Slater + VWN5 LDA at (rho). Outputs f_xc = rho * eps_xc, v_rho.
static inline void xc_lda_vwn5_f64(double rho, double *f_xc_out,
                                   double *v_rho_out)
{
    // Slater exchange
    const double cx = 0.75 * cbrt(3.0 / CHEM_PI);
    const double rho13 = cbrt(rho);
    const double ex = -cx * rho13;
    const double vx = (4.0 / 3.0) * ex;

    // VWN5 paramagnetic correlation (Hartree)
    const double A = 0.0310907;
    const double x0 = -0.10498;
    const double b = 3.72744;
    const double c = 12.9352;
    const double Q = sqrt(4.0 * c - b * b);
    const double X0 = x0 * x0 + b * x0 + c;

    const double rs = cbrt(3.0 / (4.0 * CHEM_PI * rho));
    const double x = sqrt(rs);
    const double X = x * x + b * x + c;
    const double at = atan(Q / (2.0 * x + b));
    const double term1 = log((x * x) / X) + (2.0 * b / Q) * at;
    const double dx0 = x - x0;
    const double term2 =
        log((dx0 * dx0) / X) + (2.0 * (b + 2.0 * x0) / Q) * at;
    const double ec = A * (term1 - (b * x0 / X0) * term2);
    const double dec_dx =
        A * (2.0 / x - 2.0 * (x + b) / X -
             (b * x0 / X0) * (2.0 / dx0 - 2.0 * (x + b + x0) / X));
    const double vc = ec - (x / 6.0) * dec_dx;

    *f_xc_out = rho * (ex + ec);
    *v_rho_out = vx + vc;
}

// Evaluates PBE GGA (Slater+PBE exchange + PW92+PBE correlation) at (rho, gamma).
static inline void xc_pbe_gga_f64(double rho, double gamma, double *f_xc_out,
                                  double *v_rho_out, double *v_gamma_out)
{
    // 1. PBE Exchange
    const double cx = 0.75 * cbrt(3.0 / CHEM_PI);
    const double kappa = 0.804;
    const double mu_x = 0.2195149727645171;
    const double c3pi2 = 3.0 * CHEM_PI * CHEM_PI;
    const double rho13 = cbrt(rho);
    const double ex_lda = -cx * rho13;
    const double kf = cbrt(c3pi2) * rho13;
    const double inv_4kf2r2 = 1.0 / (4.0 * kf * kf * rho * rho);
    const double s2 = gamma * inv_4kf2r2;
    const double denom_x = 1.0 + (mu_x / kappa) * s2;
    const double Fx = 1.0 + (mu_x * s2) / denom_x;
    const double dFx_ds2 = mu_x / (denom_x * denom_x);

    const double fx = rho * ex_lda * Fx;
    const double vx_rho = (4.0 / 3.0) * ex_lda * (Fx - 2.0 * s2 * dFx_ds2);
    const double vx_gamma = rho * ex_lda * dFx_ds2 * inv_4kf2r2;

    // 2. PW92 Paramagnetic Correlation
    const double Ac = 0.0310907;
    const double a1 = 0.21370;
    const double b1 = 7.5957;
    const double b2 = 3.5876;
    const double b3 = 1.6382;
    const double b4 = 0.49294;
    const double rs = cbrt(3.0 / (4.0 * CHEM_PI * rho));
    const double sqrs = sqrt(rs);
    const double Q0 = -2.0 * Ac * (1.0 + a1 * rs);
    const double Q1 =
        2.0 * Ac * (b1 * sqrs + b2 * rs + b3 * rs * sqrs + b4 * rs * rs);
    const double dQ1 =
        Ac * (b1 / sqrs + 2.0 * b2 + 3.0 * b3 * sqrs + 4.0 * b4 * rs);
    const double log1p_invQ1 = log1p(1.0 / Q1);
    const double ec_lda = Q0 * log1p_invQ1;
    const double dec_drs =
        -2.0 * Ac * a1 * log1p_invQ1 - (Q0 * dQ1) / (Q1 * (Q1 + 1.0));
    const double vc_lda = ec_lda - (rs / 3.0) * dec_drs;

    // 3. PBE Correlation gradient correction H(rho, gamma)
    const double gamma_c = (1.0 - log(2.0)) / (CHEM_PI * CHEM_PI);
    const double beta_c = 0.06672455060314922;
    const double ks2 = (4.0 * kf) / CHEM_PI;
    const double inv_4ks2r2 = 1.0 / (4.0 * ks2 * rho * rho);
    const double t2 = gamma * inv_4ks2r2;

    const double arg = -ec_lda / gamma_c;
    double H = 0.0;
    double dH_dt2 = 0.0;
    double dH_dec = 0.0;
    if (arg > 60.0) {
        // E_a -> +inf, A_pbe -> 0, y -> 0, g -> 1.
        const double QH = 1.0 + (beta_c / gamma_c) * t2;
        H = gamma_c * log(QH);
        dH_dt2 = beta_c / QH;
        dH_dec = 0.0;
    } else {
        const double Ea = expm1(arg);
        const double A_pbe = (beta_c / gamma_c) / Ea;
        const double y = A_pbe * t2;
        if (y > 1.0e8) {
            const double inv_y = 1.0 / y;
            const double QH = 1.0 + (beta_c / gamma_c) * (1.0 / A_pbe) *
                                        (1.0 + inv_y) / (1.0 + inv_y + inv_y * inv_y);
            H = gamma_c * log(QH);
            const double dH_dA =
                (beta_c / QH) * (-t2 * inv_y * inv_y / A_pbe);
            const double dA_dec = A_pbe * (Ea + 1.0) / (gamma_c * Ea);
            dH_dt2 = (beta_c / QH) * (2.0 * inv_y * inv_y * inv_y);
            dH_dec = dH_dA * dA_dec;
        } else {
            const double D = 1.0 + y + y * y;
            const double g = (1.0 + y) / D;
            const double QH = 1.0 + (beta_c / gamma_c) * t2 * g;
            H = gamma_c * log(QH);
            const double inv_D2 = 1.0 / (D * D);
            dH_dt2 = (beta_c / QH) * ((1.0 + 2.0 * y) * inv_D2);
            const double dH_dA =
                (beta_c / QH) * (-t2 * t2 * y * (2.0 + y) * inv_D2);
            const double dA_dec = A_pbe * (Ea + 1.0) / (gamma_c * Ea);
            dH_dec = dH_dA * dA_dec;
        }
    }

    const double fc = rho * (ec_lda + H);
    const double rho_dH_drho =
        -(7.0 / 3.0) * t2 * dH_dt2 + dH_dec * (-(rs / 3.0) * dec_drs);
    const double vc_rho = vc_lda + H + rho_dH_drho;
    const double vc_gamma = rho * dH_dt2 * inv_4ks2r2;

    *f_xc_out = fx + fc;
    *v_rho_out = vx_rho + vc_rho;
    *v_gamma_out = vx_gamma + vc_gamma;
}

typedef struct dft_basis_ctx {
    const float *sgeom;
    const uint32_t *smeta;
    const float *prims;
    const float *grid_xyzw;
    float *phi;
    float *gx;
    float *gy;
    float *gz;
    uint32_t n_shells;
    uint32_t n_bf;
    uint32_t g_base;
    uint32_t b_cnt;
    int need_grad;
    uint32_t n_parts;
} dft_basis_ctx;

static void dft_basis_part(void *vctx, uint32_t part)
{
    dft_basis_ctx *ctx = (dft_basis_ctx *)vctx;
    const uint32_t b0 = (uint32_t)(((uint64_t)ctx->b_cnt * part) / ctx->n_parts);
    const uint32_t b1 =
        (uint32_t)(((uint64_t)ctx->b_cnt * (part + 1u)) / ctx->n_parts);
    const uint32_t n_bf = ctx->n_bf;
    const uint32_t ns = ctx->n_shells;
    const int need_g = ctx->need_grad;

    // 4-wide NEON over 4 grid points at a time.
    uint32_t g = b0;
    for (; g + 4u <= b1; g += 4u) {
        const uint32_t gg = ctx->g_base + g;
        float rx_a[4], ry_a[4], rz_a[4];
        for (uint32_t k = 0u; k < 4u; k++) {
            rx_a[k] = ctx->grid_xyzw[4u * (gg + k) + 0u];
            ry_a[k] = ctx->grid_xyzw[4u * (gg + k) + 1u];
            rz_a[k] = ctx->grid_xyzw[4u * (gg + k) + 2u];
        }
        const float32x4_t vrx = vld1q_f32(rx_a);
        const float32x4_t vry = vld1q_f32(ry_a);
        const float32x4_t vrz = vld1q_f32(rz_a);

        for (uint32_t s = 0u; s < ns; s++) {
            const uint32_t L = ctx->smeta[4u * s + 0u];
            const uint32_t poff = ctx->smeta[4u * s + 1u];
            const uint32_t nprim = ctx->smeta[4u * s + 2u];
            const uint32_t bfoff = ctx->smeta[4u * s + 3u];

            const float32x4_t vx =
                vsubq_f32(vrx, vdupq_n_f32(ctx->sgeom[4u * s + 0u]));
            const float32x4_t vy =
                vsubq_f32(vry, vdupq_n_f32(ctx->sgeom[4u * s + 1u]));
            const float32x4_t vz =
                vsubq_f32(vrz, vdupq_n_f32(ctx->sgeom[4u * s + 2u]));
            const float32x4_t vr2 =
                vfmaq_f32(vfmaq_f32(vmulq_f32(vx, vx), vy, vy), vz, vz);

            float32x4_t R = vdupq_n_f32(0.0f);
            float32x4_t Rp = vdupq_n_f32(0.0f);
            int any_nz = 0;
            for (uint32_t p = 0u; p < nprim; p++) {
                const float alpha = ctx->prims[2u * (poff + p) + 0u];
                const float32x4_t varg = vmulq_f32(vdupq_n_f32(-alpha), vr2);
                if (vmaxvq_f32(varg) < -30.0f) continue;
                any_nz = 1;
                const float coeff = ctx->prims[2u * (poff + p) + 1u];
                const float32x4_t e = neon_exp4_f32(varg);
                const float32x4_t ce = vmulq_f32(vdupq_n_f32(coeff), e);
                R = vaddq_f32(R, ce);
                if (need_g) {
                    Rp = vfmaq_f32(Rp, vdupq_n_f32(-2.0f * alpha), ce);
                }
            }
            if (!any_nz) {
                const uint32_t nc = bm_chem_shell_ncart(L);
                for (uint32_t k = 0u; k < 4u; k++) {
                    const size_t base = (size_t)(g + k) * n_bf + bfoff;
                    for (uint32_t c = 0u; c < nc; c++) {
                        ctx->phi[base + c] = 0.0f;
                        if (need_g) {
                            ctx->gx[base + c] = 0.0f;
                            ctx->gy[base + c] = 0.0f;
                            ctx->gz[base + c] = 0.0f;
                        }
                    }
                }
                continue;
            }

            float r_arr[4], rp_arr[4], x_arr[4], y_arr[4], z_arr[4];
            vst1q_f32(r_arr, R);
            if (need_g) vst1q_f32(rp_arr, Rp);
            if (L > 0u || need_g) {
                vst1q_f32(x_arr, vx);
                vst1q_f32(y_arr, vy);
                vst1q_f32(z_arr, vz);
            }

            for (uint32_t k = 0u; k < 4u; k++) {
                const size_t base = (size_t)(g + k) * n_bf + bfoff;
                const float rv = r_arr[k];
                const float rpv = need_g ? rp_arr[k] : 0.0f;
                const uint32_t nc = bm_chem_shell_ncart(L);
                if (rv == 0.0f && rpv == 0.0f) {
                    for (uint32_t c = 0u; c < nc; c++) {
                        ctx->phi[base + c] = 0.0f;
                        if (need_g) {
                            ctx->gx[base + c] = 0.0f;
                            ctx->gy[base + c] = 0.0f;
                            ctx->gz[base + c] = 0.0f;
                        }
                    }
                    continue;
                }
                const float dx = (L > 0u || need_g) ? x_arr[k] : 0.0f;
                const float dy = (L > 0u || need_g) ? y_arr[k] : 0.0f;
                const float dz = (L > 0u || need_g) ? z_arr[k] : 0.0f;
                if (L == 0u) {
                    ctx->phi[base] = rv;
                    if (need_g) {
                        ctx->gx[base] = dx * rpv;
                        ctx->gy[base] = dy * rpv;
                        ctx->gz[base] = dz * rpv;
                    }
                } else if (L == 1u) {
                    ctx->phi[base + 0u] = dx * rv;
                    ctx->phi[base + 1u] = dy * rv;
                    ctx->phi[base + 2u] = dz * rv;
                    if (need_g) {
                        ctx->gx[base + 0u] = rv + dx * dx * rpv;
                        ctx->gy[base + 0u] = dx * dy * rpv;
                        ctx->gz[base + 0u] = dx * dz * rpv;
                        ctx->gx[base + 1u] = dy * dx * rpv;
                        ctx->gy[base + 1u] = rv + dy * dy * rpv;
                        ctx->gz[base + 1u] = dy * dz * rpv;
                        ctx->gx[base + 2u] = dz * dx * rpv;
                        ctx->gy[base + 2u] = dz * dy * rpv;
                        ctx->gz[base + 2u] = rv + dz * dz * rpv;
                    }
                } else {
                    const float n0 = CHEM_INV_SQRT3;
                    ctx->phi[base + 0u] = n0 * dx * dx * rv;
                    ctx->phi[base + 1u] = dx * dy * rv;
                    ctx->phi[base + 2u] = dx * dz * rv;
                    ctx->phi[base + 3u] = n0 * dy * dy * rv;
                    ctx->phi[base + 4u] = dy * dz * rv;
                    ctx->phi[base + 5u] = n0 * dz * dz * rv;
                    if (need_g) {
                        // dxx
                        ctx->gx[base + 0u] = n0 * (2.0f * dx * rv + dx * dx * dx * rpv);
                        ctx->gy[base + 0u] = n0 * (dx * dx * dy * rpv);
                        ctx->gz[base + 0u] = n0 * (dx * dx * dz * rpv);
                        // dxy
                        ctx->gx[base + 1u] = dy * (rv + dx * dx * rpv);
                        ctx->gy[base + 1u] = dx * (rv + dy * dy * rpv);
                        ctx->gz[base + 1u] = dx * dy * dz * rpv;
                        // dxz
                        ctx->gx[base + 2u] = dz * (rv + dx * dx * rpv);
                        ctx->gy[base + 2u] = dx * dy * dz * rpv;
                        ctx->gz[base + 2u] = dx * (rv + dz * dz * rpv);
                        // dyy
                        ctx->gx[base + 3u] = n0 * (dy * dy * dx * rpv);
                        ctx->gy[base + 3u] = n0 * (2.0f * dy * rv + dy * dy * dy * rpv);
                        ctx->gz[base + 3u] = n0 * (dy * dy * dz * rpv);
                        // dyz
                        ctx->gx[base + 4u] = dx * dy * dz * rpv;
                        ctx->gy[base + 4u] = dz * (rv + dy * dy * rpv);
                        ctx->gz[base + 4u] = dy * (rv + dz * dz * rpv);
                        // dzz
                        ctx->gx[base + 5u] = n0 * (dz * dz * dx * rpv);
                        ctx->gy[base + 5u] = n0 * (dz * dz * dy * rpv);
                        ctx->gz[base + 5u] = n0 * (2.0f * dz * rv + dz * dz * dz * rpv);
                    }
                }
            }
        }
    }

    // Scalar tail for remaining 0..3 grid points.
    for (; g < b1; g++) {
        const uint32_t gg = ctx->g_base + g;
        const float rx = ctx->grid_xyzw[4u * gg + 0u];
        const float ry = ctx->grid_xyzw[4u * gg + 1u];
        const float rz = ctx->grid_xyzw[4u * gg + 2u];
        for (uint32_t s = 0u; s < ns; s++) {
            const uint32_t L = ctx->smeta[4u * s + 0u];
            const uint32_t poff = ctx->smeta[4u * s + 1u];
            const uint32_t nprim = ctx->smeta[4u * s + 2u];
            const uint32_t bfoff = ctx->smeta[4u * s + 3u];
            const float dx = rx - ctx->sgeom[4u * s + 0u];
            const float dy = ry - ctx->sgeom[4u * s + 1u];
            const float dz = rz - ctx->sgeom[4u * s + 2u];
            const float r2 = dx * dx + dy * dy + dz * dz;
            float rv = 0.0f, rpv = 0.0f;
            for (uint32_t p = 0u; p < nprim; p++) {
                const float alpha = ctx->prims[2u * (poff + p) + 0u];
                const float arg = -alpha * r2;
                if (arg < -30.0f) continue;
                const float coeff = ctx->prims[2u * (poff + p) + 1u];
                const float ce = coeff * expf(arg);
                rv += ce;
                if (need_g) rpv += (-2.0f * alpha) * ce;
            }
            const size_t base = (size_t)g * n_bf + bfoff;
            const uint32_t nc = bm_chem_shell_ncart(L);
            if (rv == 0.0f && rpv == 0.0f) {
                for (uint32_t c = 0u; c < nc; c++) {
                    ctx->phi[base + c] = 0.0f;
                    if (need_g) {
                        ctx->gx[base + c] = 0.0f;
                        ctx->gy[base + c] = 0.0f;
                        ctx->gz[base + c] = 0.0f;
                    }
                }
                continue;
            }
            if (L == 0u) {
                ctx->phi[base] = rv;
                if (need_g) {
                    ctx->gx[base] = dx * rpv;
                    ctx->gy[base] = dy * rpv;
                    ctx->gz[base] = dz * rpv;
                }
            } else if (L == 1u) {
                ctx->phi[base + 0u] = dx * rv;
                ctx->phi[base + 1u] = dy * rv;
                ctx->phi[base + 2u] = dz * rv;
                if (need_g) {
                    ctx->gx[base + 0u] = rv + dx * dx * rpv;
                    ctx->gy[base + 0u] = dx * dy * rpv;
                    ctx->gz[base + 0u] = dx * dz * rpv;
                    ctx->gx[base + 1u] = dy * dx * rpv;
                    ctx->gy[base + 1u] = rv + dy * dy * rpv;
                    ctx->gz[base + 1u] = dy * dz * rpv;
                    ctx->gx[base + 2u] = dz * dx * rpv;
                    ctx->gy[base + 2u] = dz * dy * rpv;
                    ctx->gz[base + 2u] = rv + dz * dz * rpv;
                }
            } else {
                const float n0 = CHEM_INV_SQRT3;
                ctx->phi[base + 0u] = n0 * dx * dx * rv;
                ctx->phi[base + 1u] = dx * dy * rv;
                ctx->phi[base + 2u] = dx * dz * rv;
                ctx->phi[base + 3u] = n0 * dy * dy * rv;
                ctx->phi[base + 4u] = dy * dz * rv;
                ctx->phi[base + 5u] = n0 * dz * dz * rv;
                if (need_g) {
                    ctx->gx[base + 0u] = n0 * (2.0f * dx * rv + dx * dx * dx * rpv);
                    ctx->gy[base + 0u] = n0 * (dx * dx * dy * rpv);
                    ctx->gz[base + 0u] = n0 * (dx * dx * dz * rpv);
                    ctx->gx[base + 1u] = dy * (rv + dx * dx * rpv);
                    ctx->gy[base + 1u] = dx * (rv + dy * dy * rpv);
                    ctx->gz[base + 1u] = dx * dy * dz * rpv;
                    ctx->gx[base + 2u] = dz * (rv + dx * dx * rpv);
                    ctx->gy[base + 2u] = dx * dy * dz * rpv;
                    ctx->gz[base + 2u] = dx * (rv + dz * dz * rpv);
                    ctx->gx[base + 3u] = n0 * (dy * dy * dx * rpv);
                    ctx->gy[base + 3u] = n0 * (2.0f * dy * rv + dy * dy * dy * rpv);
                    ctx->gz[base + 3u] = n0 * (dy * dy * dz * rpv);
                    ctx->gx[base + 4u] = dx * dy * dz * rpv;
                    ctx->gy[base + 4u] = dz * (rv + dy * dy * rpv);
                    ctx->gz[base + 4u] = dy * (rv + dz * dz * rpv);
                    ctx->gx[base + 5u] = n0 * (dz * dz * dx * rpv);
                    ctx->gy[base + 5u] = n0 * (dz * dz * dy * rpv);
                    ctx->gz[base + 5u] = n0 * (2.0f * dz * rv + dz * dz * dz * rpv);
                }
            }
        }
    }
}

typedef struct dft_xc_weight_ctx {
    const float *phi;
    const float *gx;
    const float *gy;
    const float *gz;
    const float *U;
    const float *grid_xyzw;
    float *W;
    float *phi_t;
    double part_exc[BM_SME_MAX_THREADS];
    double part_ne[BM_SME_MAX_THREADS];
    uint32_t n_bf;
    uint32_t g_base;
    uint32_t b_cnt;
    bm_chem_xc_functional func;
    float rho_tol;
    uint32_t n_parts;
    uint32_t err_mask;
} dft_xc_weight_ctx;

static void dft_xc_weight_part(void *vctx, uint32_t part)
{
    dft_xc_weight_ctx *ctx = (dft_xc_weight_ctx *)vctx;
    const uint32_t b0 = (uint32_t)(((uint64_t)ctx->b_cnt * part) / ctx->n_parts);
    const uint32_t b1 =
        (uint32_t)(((uint64_t)ctx->b_cnt * (part + 1u)) / ctx->n_parts);
    const uint32_t n_bf = ctx->n_bf;
    const int is_pbe = (ctx->func == BM_CHEM_XC_PBE);
    const double rtol = (double)ctx->rho_tol;
    double exc_sum = 0.0;
    double ne_sum = 0.0;
    uint32_t local_err = 0u;

    // L1-blocked 16x16 transpose of phi[b0..b1, 0..n_bf) -> phi_t[0..n_bf, b0..b1)
    for (uint32_t gb = b0; gb < b1; gb += 16u) {
        const uint32_t ge = (gb + 16u < b1) ? (gb + 16u) : b1;
        for (uint32_t mb = 0u; mb < n_bf; mb += 16u) {
            const uint32_t me = (mb + 16u < n_bf) ? (mb + 16u) : n_bf;
            for (uint32_t g = gb; g < ge; g++) {
                const float *src = ctx->phi + (size_t)g * n_bf;
                for (uint32_t mu = mb; mu < me; mu++) {
                    ctx->phi_t[(size_t)mu * ctx->b_cnt + g] = src[mu];
                }
            }
        }
    }

    for (uint32_t g = b0; g < b1; g++) {
        const float *g4 = ctx->grid_xyzw + (size_t)4u * (ctx->g_base + g);
        const float wg = g4[3];
        float *wrow = ctx->W + (size_t)g * n_bf;
        if (!isfinite(g4[0]) || !isfinite(g4[1]) || !isfinite(g4[2]) ||
            !isfinite(wg)) {
            local_err |= 1u;
            memset(wrow, 0, (size_t)n_bf * sizeof(float));
            continue;
        }
        if (wg < 0.0f) {
            local_err |= 2u;
            memset(wrow, 0, (size_t)n_bf * sizeof(float));
            continue;
        }
        const float *ph = ctx->phi + (size_t)g * n_bf;
        const float *ug = ctx->U + (size_t)g * n_bf;

        if (!is_pbe) {
            float32x4_t vrho = vdupq_n_f32(0.0f);
            uint32_t mu = 0u;
            for (; mu + 4u <= n_bf; mu += 4u) {
                vrho = vfmaq_f32(vrho, vld1q_f32(ph + mu), vld1q_f32(ug + mu));
            }
            double rho = (double)vaddvq_f32(vrho);
            for (; mu < n_bf; mu++) rho += (double)ph[mu] * (double)ug[mu];
            if (!isfinite(rho)) {
                local_err |= 1u;
                memset(wrow, 0, (size_t)n_bf * sizeof(float));
                continue;
            }
            if (rho > 0.0) ne_sum += (double)wg * rho;
            if (rho <= rtol) {
                memset(wrow, 0, (size_t)n_bf * sizeof(float));
                continue;
            }
            double fxc = 0.0, vr = 0.0;
            xc_lda_vwn5_f64(rho, &fxc, &vr);
            if (!isfinite(fxc) || !isfinite(vr)) local_err |= 1u;
            exc_sum += (double)wg * fxc;
            const float fac = (float)(0.5 * (double)wg * vr);
            const float32x4_t vfac = vdupq_n_f32(fac);
            mu = 0u;
            for (; mu + 4u <= n_bf; mu += 4u) {
                vst1q_f32(wrow + mu, vmulq_f32(vfac, vld1q_f32(ph + mu)));
            }
            for (; mu < n_bf; mu++) wrow[mu] = fac * ph[mu];
        } else {
            const float *gx = ctx->gx + (size_t)g * n_bf;
            const float *gy = ctx->gy + (size_t)g * n_bf;
            const float *gz = ctx->gz + (size_t)g * n_bf;
            float32x4_t vrho = vdupq_n_f32(0.0f);
            float32x4_t vdx = vdupq_n_f32(0.0f);
            float32x4_t vdy = vdupq_n_f32(0.0f);
            float32x4_t vdz = vdupq_n_f32(0.0f);
            uint32_t mu = 0u;
            for (; mu + 4u <= n_bf; mu += 4u) {
                const float32x4_t vu = vld1q_f32(ug + mu);
                vrho = vfmaq_f32(vrho, vld1q_f32(ph + mu), vu);
                vdx = vfmaq_f32(vdx, vld1q_f32(gx + mu), vu);
                vdy = vfmaq_f32(vdy, vld1q_f32(gy + mu), vu);
                vdz = vfmaq_f32(vdz, vld1q_f32(gz + mu), vu);
            }
            double rho = (double)vaddvq_f32(vrho);
            double drx = (double)vaddvq_f32(vdx);
            double dry = (double)vaddvq_f32(vdy);
            double drz = (double)vaddvq_f32(vdz);
            for (; mu < n_bf; mu++) {
                const double u = (double)ug[mu];
                rho += (double)ph[mu] * u;
                drx += (double)gx[mu] * u;
                dry += (double)gy[mu] * u;
                drz += (double)gz[mu] * u;
            }
            if (!isfinite(rho)) {
                local_err |= 1u;
                memset(wrow, 0, (size_t)n_bf * sizeof(float));
                continue;
            }
            if (rho > 0.0) ne_sum += (double)wg * rho;
            if (rho <= rtol) {
                memset(wrow, 0, (size_t)n_bf * sizeof(float));
                continue;
            }
            drx *= 2.0;
            dry *= 2.0;
            drz *= 2.0;
            const double gamma = drx * drx + dry * dry + drz * drz;
            if (!isfinite(gamma)) {
                local_err |= 1u;
                memset(wrow, 0, (size_t)n_bf * sizeof(float));
                continue;
            }
            double fxc = 0.0, vr = 0.0, vg = 0.0;
            xc_pbe_gga_f64(rho, gamma, &fxc, &vr, &vg);
            if (!isfinite(fxc) || !isfinite(vr) || !isfinite(vg)) {
                local_err |= 1u;
            }
            exc_sum += (double)wg * fxc;
            const float fr = (float)(0.5 * (double)wg * vr);
            const float fgx = (float)(2.0 * (double)wg * vg * drx);
            const float fgy = (float)(2.0 * (double)wg * vg * dry);
            const float fgz = (float)(2.0 * (double)wg * vg * drz);
            mu = 0u;
            const float32x4_t vfr = vdupq_n_f32(fr);
            const float32x4_t vfgx = vdupq_n_f32(fgx);
            const float32x4_t vfgy = vdupq_n_f32(fgy);
            const float32x4_t vfgz = vdupq_n_f32(fgz);
            for (; mu + 4u <= n_bf; mu += 4u) {
                float32x4_t acc = vmulq_f32(vfr, vld1q_f32(ph + mu));
                acc = vfmaq_f32(acc, vfgx, vld1q_f32(gx + mu));
                acc = vfmaq_f32(acc, vfgy, vld1q_f32(gy + mu));
                acc = vfmaq_f32(acc, vfgz, vld1q_f32(gz + mu));
                vst1q_f32(wrow + mu, acc);
            }
            for (; mu < n_bf; mu++) {
                wrow[mu] = fmaf(fgz, gz[mu],
                                fmaf(fgy, gy[mu],
                                     fmaf(fgx, gx[mu], fr * ph[mu])));
            }
        }
    }
    ctx->part_exc[part] = exc_sum;
    ctx->part_ne[part] = ne_sum;
    if (local_err != 0u) {
        __atomic_fetch_or(&ctx->err_mask, local_err, __ATOMIC_RELAXED);
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_chem_dft_xc_range(
    const float *shell_geom, const uint32_t *shell_meta, const float *prim_data,
    const float *grid_xyzw, const float *density, float *vxc_out,
    double *exc_out, double *ne_out, const bm_chem_dft_xc_params *params,
    uint32_t g_start, uint32_t g_end)
{
    const uint32_t n_bf = params->basis.n_bf;
    const size_t nn = (size_t)n_bf * (size_t)n_bf;
    if (g_start >= g_end || g_end > params->n_grid) {
        for (size_t i = 0u; i < nn; i++) vxc_out[i] = 0.0f;
        if (exc_out != NULL) *exc_out = 0.0;
        if (ne_out != NULL) *ne_out = 0.0;
        return BM_OK;
    }
    uint32_t gmask = 0u;
    for (uint32_t g = g_start; g < g_end; g++) {
        const float x = grid_xyzw[4u * g + 0u];
        const float y = grid_xyzw[4u * g + 1u];
        const float z = grid_xyzw[4u * g + 2u];
        const float w = grid_xyzw[4u * g + 3u];
        if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(w)) {
            gmask |= 1u;
        } else if (w < 0.0f) {
            gmask |= 2u;
        }
    }
    if (gmask != 0u) return emask_to_status(gmask);

    const int is_pbe = (params->functional == BM_CHEM_XC_PBE);
    const float rtol =
        params->rho_tol == 0.0f ? CHEM_DEFAULT_RHO_TOL : params->rho_tol;
    const uint32_t total_g = g_end - g_start;
    // Choose L2-friendly chunk size B so 6 * B * n_bf * 4 <= ~6 MiB.
    uint32_t chunk_g = 2048u;
    if (n_bf > 256u) chunk_g = 512u;
    if (n_bf > 1024u) chunk_g = 128u;
    if (chunk_g > total_g) chunk_g = total_g;

    const size_t bn = (size_t)chunk_g * (size_t)n_bf;
    float *phi = (float *)malloc(bn * sizeof(float));
    float *phi_t = (float *)malloc(bn * sizeof(float));
    float *U = (float *)malloc(bn * sizeof(float));
    float *W = (float *)malloc(bn * sizeof(float));
    float *gx = is_pbe ? (float *)malloc(bn * sizeof(float)) : NULL;
    float *gy = is_pbe ? (float *)malloc(bn * sizeof(float)) : NULL;
    float *gz = is_pbe ? (float *)malloc(bn * sizeof(float)) : NULL;
    float *M_chunk = (float *)malloc(nn * sizeof(float));
    double *M_tot = (double *)calloc(nn, sizeof(double));
    if (!phi || !phi_t || !U || !W || !M_chunk || !M_tot ||
        (is_pbe && (!gx || !gy || !gz))) {
        free(phi);
        free(phi_t);
        free(U);
        free(W);
        free(gx);
        free(gy);
        free(gz);
        free(M_chunk);
        free(M_tot);
        return BM_ERR_MEMORY;
    }

    double exc_total = 0.0;
    double ne_total = 0.0;
    bm_status st = BM_OK;

    for (uint32_t g0 = g_start; g0 < g_end; g0 += chunk_g) {
        const uint32_t bc = (g_end - g0 < chunk_g) ? (g_end - g0) : chunk_g;
        const uint32_t n_parts = choose_threads(params->threads, bc);

        dft_basis_ctx bctx = {shell_geom,
                              shell_meta,
                              prim_data,
                              grid_xyzw,
                              phi,
                              gx,
                              gy,
                              gz,
                              params->basis.n_shells,
                              n_bf,
                              g0,
                              bc,
                              is_pbe,
                              n_parts};
        if (n_parts == 1u) dft_basis_part(&bctx, 0u);
        else bm_sme_pool_run(dft_basis_part, &bctx, n_parts);

        // U = Phi * P  ([bc, n_bf] * [n_bf, n_bf])
        st = cpu_sgemm_baremetal(bc, n_bf, n_bf, phi, density, U,
                                 params->threads);
        if (st != BM_OK) break;

        dft_xc_weight_ctx wctx;
        memset(&wctx, 0, sizeof wctx);
        wctx.phi = phi;
        wctx.gx = gx;
        wctx.gy = gy;
        wctx.gz = gz;
        wctx.U = U;
        wctx.grid_xyzw = grid_xyzw;
        wctx.W = W;
        wctx.phi_t = phi_t;
        wctx.n_bf = n_bf;
        wctx.g_base = g0;
        wctx.b_cnt = bc;
        wctx.func = params->functional;
        wctx.rho_tol = rtol;
        wctx.n_parts = n_parts;
        wctx.err_mask = 0u;
        if (n_parts == 1u) dft_xc_weight_part(&wctx, 0u);
        else bm_sme_pool_run(dft_xc_weight_part, &wctx, n_parts);

        uint32_t wem = __atomic_load_n(&wctx.err_mask, __ATOMIC_RELAXED);
        if (wem != 0u) {
            if ((wem & 1u) == 0u) {
                for (uint32_t gr = g0 + bc; gr < g_end; gr++) {
                    const float *g4 = grid_xyzw + (size_t)4u * gr;
                    if (!isfinite(g4[0]) || !isfinite(g4[1]) ||
                        !isfinite(g4[2]) || !isfinite(g4[3])) {
                        wem |= 1u;
                        break;
                    }
                }
            }
            st = emask_to_status(wem);
            break;
        }
        for (uint32_t p = 0u; p < n_parts; p++) {
            exc_total += wctx.part_exc[p];
            ne_total += wctx.part_ne[p];
        }

        // M_chunk = Phi^T * W  ([n_bf, bc] * [bc, n_bf])
        st = cpu_sgemm_baremetal(n_bf, n_bf, bc, phi_t, W, M_chunk,
                                 params->threads);
        if (st != BM_OK) break;
        for (size_t i = 0u; i < nn; i++) {
            if (!isfinite(M_chunk[i])) {
                st = BM_ERR_NONFINITE;
                break;
            }
            M_tot[i] += (double)M_chunk[i];
        }
        if (st != BM_OK) break;
    }

    if (st == BM_OK) {
        if (!isfinite(exc_total) || !isfinite(ne_total)) {
            st = BM_ERR_NONFINITE;
        } else {
            for (uint32_t mu = 0u; mu < n_bf; mu++) {
                for (uint32_t nu = mu; nu < n_bf; nu++) {
                    const float vv = (float)(M_tot[(size_t)mu * n_bf + nu] +
                                             M_tot[(size_t)nu * n_bf + mu]);
                    if (!isfinite(vv)) st = BM_ERR_NONFINITE;
                    vxc_out[(size_t)mu * n_bf + nu] = vv;
                    vxc_out[(size_t)nu * n_bf + mu] = vv;
                }
            }
            if (exc_out != NULL) *exc_out = exc_total;
            if (ne_out != NULL) *ne_out = ne_total;
        }
    }

    free(phi);
    free(phi_t);
    free(U);
    free(W);
    free(gx);
    free(gy);
    free(gz);
    free(M_chunk);
    free(M_tot);
    return st;
}

bm_status bm_cpu_chem_dft_xc_f32(const float *shell_geom,
                                 const uint32_t *shell_meta,
                                 const float *prim_data, const float *grid_xyzw,
                                 const float *density, float *vxc_out,
                                 float *exc_ne_out,
                                 const bm_chem_dft_xc_params *params,
                                 bm_chem_info *info)
{
    bm_status pst = bm_chem_dft_xc_params_check(params);
    if (pst != BM_OK) return pst;
    if (shell_geom == NULL || shell_meta == NULL || prim_data == NULL ||
        grid_xyzw == NULL || density == NULL || vxc_out == NULL) {
        return BM_ERR_ARG;
    }
    const bm_chem_basis_desc *b = &params->basis;
    const size_t mat_b = (size_t)b->n_bf * (size_t)b->n_bf * sizeof(float);
    const void *outs[2] = {vxc_out, exc_ne_out};
    const size_t olen[2] = {mat_b, exc_ne_out != NULL ? 8u : 0u};
    const void *ins[5] = {shell_geom, shell_meta, prim_data, grid_xyzw,
                          density};
    const size_t ilen[5] = {(size_t)b->n_shells * 16u,
                            (size_t)b->n_shells * 16u, (size_t)b->n_prims * 8u,
                            (size_t)params->n_grid * 16u, mat_b};
    if (check_cpu_overlaps(outs, olen, 2, ins, ilen, 5) != BM_OK) {
        return BM_ERR_ARG;
    }
    uint32_t emask =
        validate_basis_arrays(b, NULL, 0, shell_geom, shell_meta, prim_data);
    emask |= validate_f32_array(density, (size_t)b->n_bf * b->n_bf);
    for (uint32_t g = 0u; g < params->n_grid; g++) {
        const float x = grid_xyzw[4u * g + 0u];
        const float y = grid_xyzw[4u * g + 1u];
        const float z = grid_xyzw[4u * g + 2u];
        const float w = grid_xyzw[4u * g + 3u];
        if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(w)) {
            emask |= 1u;
        } else if (w < 0.0f) {
            emask |= 2u;
        }
    }
    if (emask != 0u) return emask_to_status(emask);

    double exc = 0.0, ne = 0.0;
    bm_status st = bm_cpu_chem_dft_xc_range(shell_geom, shell_meta, prim_data,
                                            grid_xyzw, density, vxc_out, &exc,
                                            &ne, params, 0u, params->n_grid);
    if (st == BM_OK) {
        if (exc_ne_out != NULL) {
            exc_ne_out[0] = (float)exc;
            exc_ne_out[1] = (float)ne;
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = params->n_grid;
            info->e_xc = exc;
            info->n_elec_grid = ne;
        }
    }
    return st;
}
