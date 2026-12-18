// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/lp.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define LP_ERR_NF 1u
#define LP_ERR_RANGE 2u
#define LP_INV_SQRT2 0.70710678118654752440f
#define LP_INV_SQRT2_D 0.70710678118654752440
#define LP_MAX_SCRATCH_BYTES ((size_t)2u << 30)

// ---------------------------------------------------------------------------
// Threading, overflow, overlap, and error-priority helpers
// ---------------------------------------------------------------------------

static pthread_once_t g_lp_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_lp_pcores = 1u;

static void detect_lp_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_LP_MAX_THREADS) cores = BM_LP_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_lp_pcores = cores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t items,
                                uint64_t min_per_thread)
{
    pthread_once(&g_lp_pcores_once, detect_lp_pcores);
    uint32_t n = requested == 0u ? g_lp_pcores : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    uint64_t cap = min_per_thread > 0u ? items / min_per_thread : items;
    if (cap < 1u) cap = 1u;
    if ((uint64_t)n > cap) n = (uint32_t)cap;
    return n < 1u ? 1u : n;
}

typedef struct lp_pool_wrap {
    void (*fn)(void *arg, uint32_t tid, uint32_t nth);
    void *arg;
    uint32_t nth;
} lp_pool_wrap;

static void lp_pool_trampoline(void *ctx, uint32_t tid)
{
    const lp_pool_wrap *W = (const lp_pool_wrap *)ctx;
    W->fn(W->arg, tid, W->nth);
}

static void lp_pool_run(uint32_t nth,
                        void (*fn)(void *arg, uint32_t tid, uint32_t nth),
                        void *arg)
{
    if (nth <= 1u) {
        fn(arg, 0u, 1u);
        return;
    }
    lp_pool_wrap W = {fn, arg, nth};
    bm_sme_pool_run(lp_pool_trampoline, &W, nth);
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline bm_status err_to_status(uint32_t e)
{
    if ((e & LP_ERR_NF) != 0u) return BM_ERR_NONFINITE;
    if ((e & LP_ERR_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

typedef struct ptr_range {
    const void *ptr;
    size_t bytes;
} ptr_range;

static inline int ptr_ranges_overlap(ptr_range a, ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.bytes == 0u || b.bytes == 0u) {
        return 0;
    }
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (size_t)(b0 - a0) < a.bytes;
    return (size_t)(a0 - b0) < b.bytes;
}

static int check_ptr_overlaps(const ptr_range *outs, size_t n_outs,
                              const ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].bytes == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptr_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptr_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline uint32_t f32_to_nonneg_bits(float v)
{
    if (v == 0.0f) return 0u;
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof u);
    return u;
}

static inline float bits_to_f32(uint32_t u)
{
    float v = 0.0f;
    memcpy(&v, &u, sizeof v);
    return v;
}

static inline float det_seed_val(uint32_t j)
{
    uint32_t h = (j + 1u) * 2654435761u;
    h ^= h >> 16;
    return ((float)(h & 0xFFFFu) * (1.0f / 32768.0f)) - 0.875f;
}

static inline float clamp_f32(float v, float lo, float hi)
{
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    return v;
}

static inline double clamp_f64(double v, double lo, double hi)
{
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    return v;
}

// ---------------------------------------------------------------------------
// Public Validators
// ---------------------------------------------------------------------------

bm_status bm_lp_params_check(const bm_lp_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->flags != 0u) return BM_ERR_ARG;
    if (params->threads > BM_LP_MAX_THREADS ||
        params->threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_lp_equilibrate_desc_check(const bm_lp_equilibrate_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if ((desc->flags & ~BM_LP_EQUIL_ZERO_RUIZ) != 0u) return BM_ERR_ARG;
    if (desc->pock_chambolle > 1u) return BM_ERR_ARG;
    if (!isfinite(desc->min_norm) || !isfinite(desc->max_scale)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->m == 0u || desc->n == 0u || desc->m > BM_LP_MAX_DIM ||
        desc->n > BM_LP_MAX_DIM || desc->nnz > BM_LP_MAX_NNZ ||
        desc->ruiz_iters > BM_LP_MAX_RUIZ_ITERS) {
        return BM_ERR_RANGE;
    }
    if (desc->min_norm < 0.0f) return BM_ERR_RANGE;
    if (desc->min_norm > 0.0f) {
        float sr = sqrtf(desc->min_norm);
        if (sr <= 0.0f || !isfinite(1.0f / sr)) return BM_ERR_RANGE;
    }
    if (desc->max_scale < 0.0f ||
        (desc->max_scale > 0.0f &&
         (desc->max_scale <= 1.0f || !isfinite(1.0f / desc->max_scale)))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_lp_pdlp_desc_check(const bm_lp_pdlp_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    const uint32_t valid_f = BM_LP_PDLP_FIXED_ITERS | BM_LP_PDLP_NO_RESTART |
                             BM_LP_PDLP_NO_ADAPT_STEP |
                             BM_LP_PDLP_NO_INFEAS_CHECK;
    if ((desc->flags & ~valid_f) != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->tol_primal) || !isfinite(desc->tol_dual) ||
        !isfinite(desc->tol_gap) || !isfinite(desc->init_step) ||
        !isfinite(desc->init_weight)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->m == 0u || desc->n == 0u || desc->m > BM_LP_MAX_DIM ||
        desc->n > BM_LP_MAX_DIM || desc->nnz > BM_LP_MAX_NNZ ||
        desc->n_batch == 0u || desc->n_batch > BM_LP_MAX_BATCH ||
        desc->max_iters > BM_LP_MAX_ITERS ||
        desc->check_interval > BM_LP_MAX_ITERS) {
        return BM_ERR_RANGE;
    }
    if (desc->tol_primal < 0.0f || desc->tol_dual < 0.0f ||
        desc->tol_gap < 0.0f || desc->init_step < 0.0f ||
        desc->init_weight < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (desc->init_step > 0.0f && !isfinite(1.0f / desc->init_step)) {
        return BM_ERR_RANGE;
    }
    if (desc->init_weight > 0.0f && !isfinite(1.0f / desc->init_weight)) {
        return BM_ERR_RANGE;
    }
    size_t bn = 0u, bm = 0u, tmp = 0u;
    if (mul_sz_ovf(desc->n_batch, desc->n, &bn) ||
        mul_sz_ovf(desc->n_batch, desc->m, &bm) ||
        mul_sz_ovf(bn, sizeof(float), &tmp) ||
        mul_sz_ovf(bm, sizeof(float), &tmp) || bn > BM_LP_MAX_DIM ||
        bm > BM_LP_MAX_DIM) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_lp_qp_desc_check(const bm_lp_qp_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    const uint32_t valid_f = BM_LP_QP_FIXED_ITERS | BM_LP_QP_NO_ADAPT_RHO;
    if ((desc->flags & ~valid_f) != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->rho) || !isfinite(desc->sigma) ||
        !isfinite(desc->alpha) || !isfinite(desc->eps_abs) ||
        !isfinite(desc->eps_rel) || !isfinite(desc->cg_tol)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->n == 0u || desc->n > BM_LP_MAX_DIM || desc->m > BM_LP_MAX_DIM ||
        desc->p_nnz > BM_LP_MAX_NNZ || desc->a_nnz > BM_LP_MAX_NNZ ||
        (desc->m == 0u && desc->a_nnz != 0u) || desc->n_batch == 0u ||
        desc->n_batch > BM_LP_MAX_BATCH || desc->max_iters > BM_LP_MAX_ITERS ||
        desc->cg_max_iters > BM_LP_MAX_CG_ITERS ||
        desc->check_interval > BM_LP_MAX_ITERS) {
        return BM_ERR_RANGE;
    }
    if (desc->rho < 0.0f || desc->sigma < 0.0f || desc->alpha < 0.0f ||
        desc->alpha >= 2.0f || desc->eps_abs < 0.0f || desc->eps_rel < 0.0f ||
        desc->cg_tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (desc->rho > 0.0f && !isfinite(1.0f / desc->rho)) return BM_ERR_RANGE;
    if (desc->sigma > 0.0f && !isfinite(1.0f / desc->sigma)) {
        return BM_ERR_RANGE;
    }
    size_t bn = 0u, bm = 0u, tmp = 0u;
    if (mul_sz_ovf(desc->n_batch, desc->n, &bn) ||
        mul_sz_ovf(desc->n_batch, desc->m, &bm) ||
        mul_sz_ovf(bn, sizeof(float), &tmp) ||
        mul_sz_ovf(bm, sizeof(float), &tmp) || bn > BM_LP_MAX_DIM ||
        bm > BM_LP_MAX_DIM) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static inline int valid_cone_type(uint32_t t, int allow_box)
{
    if (t > (uint32_t)BM_LP_CONE_FREE) return 0;
    if (!allow_box && t == (uint32_t)BM_LP_CONE_BOX) return 0;
    return 1;
}

static inline int valid_cone_dim(uint32_t t, uint32_t d)
{
    if (d == 0u) return 0;
    if (t == (uint32_t)BM_LP_CONE_RSOC && d < 3u) return 0;
    return 1;
}

bm_status bm_lp_cone_desc_check(const bm_lp_cone_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->flags != 0u) return BM_ERR_ARG;
    if (desc->n == 0u || desc->n > BM_LP_MAX_DIM || desc->n_cones == 0u ||
        desc->n_cones > desc->n) {
        return BM_ERR_RANGE;
    }
    if (desc->uniform_dim > 0u) {
        if (!valid_cone_type((uint32_t)desc->uniform_type, 1) ||
            !valid_cone_dim((uint32_t)desc->uniform_type, desc->uniform_dim)) {
            return BM_ERR_RANGE;
        }
        if ((uint64_t)desc->n_cones * (uint64_t)desc->uniform_dim !=
            (uint64_t)desc->n) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_lp_socp_desc_check(const bm_lp_socp_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    const uint32_t valid_f = BM_LP_SOCP_FIXED_ITERS | BM_LP_SOCP_NO_RESTART |
                             BM_LP_SOCP_NO_ADAPT_STEP |
                             BM_LP_SOCP_NO_INFEAS_CHECK;
    if ((desc->flags & ~valid_f) != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->tol_primal) || !isfinite(desc->tol_dual) ||
        !isfinite(desc->tol_gap) || !isfinite(desc->init_step) ||
        !isfinite(desc->init_weight)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->m == 0u || desc->n == 0u || desc->m > BM_LP_MAX_DIM ||
        desc->n > BM_LP_MAX_DIM || desc->nnz > BM_LP_MAX_NNZ ||
        desc->n_cones == 0u || desc->n_cones > desc->m ||
        desc->max_iters > BM_LP_MAX_ITERS ||
        desc->check_interval > BM_LP_MAX_ITERS) {
        return BM_ERR_RANGE;
    }
    if (desc->tol_primal < 0.0f || desc->tol_dual < 0.0f ||
        desc->tol_gap < 0.0f || desc->init_step < 0.0f ||
        desc->init_weight < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (desc->init_step > 0.0f && !isfinite(1.0f / desc->init_step)) {
        return BM_ERR_RANGE;
    }
    if (desc->init_weight > 0.0f && !isfinite(1.0f / desc->init_weight)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Input validation helpers (strict NONFINITE > RANGE priority)
// ---------------------------------------------------------------------------

static uint32_t check_f32_finite_err(const float *a, size_t n)
{
    if (a == NULL || n == 0u) return 0u;
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(a + i));
        uint32x4_t bad = vceqq_u32(vandq_u32(u, exp_m), exp_m);
        if (vmaxvq_u32(bad) != 0u) return LP_ERR_NF;
    }
    for (; i < n; i++) {
        if (!isfinite(a[i])) return LP_ERR_NF;
    }
    return 0u;
}

static uint32_t check_csr_err(uint32_t m, uint32_t n, uint32_t nnz,
                              const uint32_t *row_ptr, const uint32_t *col_idx,
                              const float *val)
{
    uint32_t err = check_f32_finite_err(val, nnz);
    if (row_ptr[0] != 0u || row_ptr[m] != nnz) err |= LP_ERR_RANGE;
    for (uint32_t i = 0u; i < m; i++) {
        if (row_ptr[i] > row_ptr[i + 1u]) {
            err |= LP_ERR_RANGE;
            break;
        }
    }
    for (uint32_t p = 0u; p < nnz; p++) {
        if (col_idx[p] >= n) {
            err |= LP_ERR_RANGE;
            break;
        }
    }
    return err;
}

static uint32_t check_bounds_err(const float *lo, const float *hi, size_t n)
{
    uint32_t err = 0u;
    for (size_t i = 0u; i < n; i++) {
        float lv = lo != NULL ? lo[i] : -INFINITY;
        float uv = hi != NULL ? hi[i] : INFINITY;
        if (isnan(lv) || isnan(uv)) return LP_ERR_NF;
        if ((isinf(lv) && lv > 0.0f) || (isinf(uv) && uv < 0.0f) || lv > uv) {
            err |= LP_ERR_RANGE;
        }
    }
    return err;
}

static uint32_t check_cones_err(uint32_t n, uint32_t n_cones,
                                const uint32_t *cone_types,
                                const uint32_t *cone_offsets, int allow_box)
{
    uint32_t err = 0u;
    if (cone_offsets[0] != 0u || cone_offsets[n_cones] != n) {
        err |= LP_ERR_RANGE;
    }
    for (uint32_t k = 0u; k < n_cones; k++) {
        uint32_t a = cone_offsets[k];
        uint32_t b = cone_offsets[k + 1u];
        uint32_t t = cone_types[k];
        if (b <= a || b > n || !valid_cone_type(t, allow_box) ||
            !valid_cone_dim(t, b - a)) {
            err |= LP_ERR_RANGE;
        }
    }
    return err;
}

// ---------------------------------------------------------------------------
// Public CSR Transpose Helper (CSR of A -> CSR of A^T)
// ---------------------------------------------------------------------------

bm_status bm_lp_csr_transpose_f32(uint32_t m, uint32_t n, uint32_t nnz,
                                  const uint32_t *a_row_ptr,
                                  const uint32_t *a_col_idx, const float *a_val,
                                  uint32_t *at_row_ptr_out,
                                  uint32_t *at_col_idx_out, float *at_val_out)
{
    if (m == 0u || n == 0u || m > BM_LP_MAX_DIM || n > BM_LP_MAX_DIM ||
        nnz > BM_LP_MAX_NNZ) {
        return BM_ERR_RANGE;
    }
    if (a_row_ptr == NULL || at_row_ptr_out == NULL) return BM_ERR_ARG;
    if (nnz > 0u && (a_col_idx == NULL || a_val == NULL ||
                     at_col_idx_out == NULL || at_val_out == NULL)) {
        return BM_ERR_ARG;
    }
    ptr_range outs[3] = {
        {at_row_ptr_out, (size_t)(n + 1u) * sizeof(uint32_t)},
        {at_col_idx_out, (size_t)nnz * sizeof(uint32_t)},
        {at_val_out, (size_t)nnz * sizeof(float)},
    };
    ptr_range ins[3] = {
        {a_row_ptr, (size_t)(m + 1u) * sizeof(uint32_t)},
        {a_col_idx, (size_t)nnz * sizeof(uint32_t)},
        {a_val, (size_t)nnz * sizeof(float)},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    uint32_t err = check_csr_err(m, n, nnz, a_row_ptr, a_col_idx, a_val);
    if (err != 0u) return err_to_status(err);

    memset(at_row_ptr_out, 0, (size_t)(n + 1u) * sizeof(uint32_t));
    for (uint32_t p = 0u; p < nnz; p++) {
        at_row_ptr_out[a_col_idx[p] + 1u] += 1u;
    }
    for (uint32_t j = 0u; j < n; j++) {
        at_row_ptr_out[j + 1u] += at_row_ptr_out[j];
    }
    if (nnz == 0u) return BM_OK;

    uint32_t *cursor = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (cursor == NULL) return BM_ERR_MEMORY;
    memcpy(cursor, at_row_ptr_out, (size_t)n * sizeof(uint32_t));
    for (uint32_t i = 0u; i < m; i++) {
        uint32_t rs = a_row_ptr[i], re = a_row_ptr[i + 1u];
        for (uint32_t p = rs; p < re; p++) {
            uint32_t j = a_col_idx[p];
            uint32_t dst = cursor[j]++;
            at_col_idx_out[dst] = i;
            at_val_out[dst] = a_val[p];
        }
    }
    free(cursor);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 1. Modified Ruiz + Pock-Chambolle Sparse Matrix Equilibration (CPU NEON)
// ---------------------------------------------------------------------------

typedef struct equil_sweep_job {
    const uint32_t *row_ptr;
    const uint32_t *col_idx;
    const float *val;
    const float *dr;
    const float *dc;
    float *r_norm;
    _Atomic uint32_t *c_bits;
    uint32_t m;
    uint32_t n;
    uint32_t row_start;
    uint32_t row_end;
    int is_l1;
    _Atomic uint32_t err;
} equil_sweep_job;

static inline void atomic_max_f32(_Atomic uint32_t *dst, float v)
{
    uint32_t vb = f32_to_nonneg_bits(v);
    uint32_t cur = atomic_load_explicit(dst, memory_order_relaxed);
    while (vb > cur) {
        if (atomic_compare_exchange_weak_explicit(
                dst, &cur, vb, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

static inline void atomic_add_f32_cpu(_Atomic uint32_t *dst, float v)
{
    if (v == 0.0f) return;
    uint32_t cur = atomic_load_explicit(dst, memory_order_relaxed);
    for (;;) {
        float next = bits_to_f32(cur) + v;
        uint32_t nb = f32_to_nonneg_bits(next);
        if (atomic_compare_exchange_weak_explicit(
                dst, &cur, nb, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

static void equil_sweep_worker(void *arg, uint32_t tid, uint32_t nth)
{
    equil_sweep_job *J = (equil_sweep_job *)arg;
    const uint32_t total = J->row_end - J->row_start;
    const uint32_t r0 =
        J->row_start + (uint32_t)(((uint64_t)total * tid) / nth);
    const uint32_t r1 =
        J->row_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / nth);
    uint32_t local_err = 0u;
    for (uint32_t i = r0; i < r1; i++) {
        const float dri = J->dr[i];
        const uint32_t ps = J->row_ptr[i], pe = J->row_ptr[i + 1u];
        if (!J->is_l1) {
            float rmax = 0.0f;
            for (uint32_t p = ps; p < pe; p++) {
                uint32_t j = J->col_idx[p];
                float v = fabsf(dri * J->val[p] * J->dc[j]);
                if (!isfinite(v)) {
                    local_err |= LP_ERR_NF;
                    break;
                }
                if (v > rmax) rmax = v;
                atomic_max_f32(&J->c_bits[j], v);
            }
            J->r_norm[i] = rmax;
        } else {
            double rsum = 0.0;
            for (uint32_t p = ps; p < pe; p++) {
                uint32_t j = J->col_idx[p];
                float v = fabsf(dri * J->val[p] * J->dc[j]);
                if (!isfinite(v)) {
                    local_err |= LP_ERR_NF;
                    break;
                }
                rsum += (double)v;
                atomic_add_f32_cpu(&J->c_bits[j], v);
            }
            float rf = (float)rsum;
            if (!isfinite(rf)) local_err |= LP_ERR_NF;
            J->r_norm[i] = rf;
        }
        if (local_err != 0u) break;
    }
    if (local_err != 0u) {
        atomic_fetch_or_explicit(&J->err, local_err, memory_order_relaxed);
    }
}

typedef struct equil_scale_job {
    const uint32_t *row_ptr;
    const uint32_t *col_idx;
    const float *val;
    const float *dr;
    const float *dc;
    float *a_scaled;
    uint32_t row_start;
    uint32_t row_end;
    float min_norm;
    _Atomic uint32_t err;
    double rmin[BM_SME_MAX_THREADS];
    double rmax[BM_SME_MAX_THREADS];
} equil_scale_job;

static void equil_scale_worker(void *arg, uint32_t tid, uint32_t nth)
{
    equil_scale_job *J = (equil_scale_job *)arg;
    const uint32_t total = J->row_end - J->row_start;
    const uint32_t r0 =
        J->row_start + (uint32_t)(((uint64_t)total * tid) / nth);
    const uint32_t r1 =
        J->row_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / nth);
    double rmin = DBL_MAX, rmax = 0.0;
    uint32_t local_err = 0u;
    for (uint32_t i = r0; i < r1; i++) {
        const float dri = J->dr[i];
        const uint32_t ps = J->row_ptr[i], pe = J->row_ptr[i + 1u];
        float row_inf = 0.0f;
        for (uint32_t p = ps; p < pe; p++) {
            uint32_t j = J->col_idx[p];
            float sv = dri * J->val[p] * J->dc[j];
            if (!isfinite(sv)) {
                local_err |= LP_ERR_NF;
                break;
            }
            if (J->a_scaled != NULL) J->a_scaled[p] = sv;
            float av = fabsf(sv);
            if (av > row_inf) row_inf = av;
        }
        if (local_err != 0u) break;
        if (row_inf > J->min_norm) {
            if ((double)row_inf < rmin) rmin = (double)row_inf;
            if ((double)row_inf > rmax) rmax = (double)row_inf;
        }
    }
    J->rmin[tid] = rmin;
    J->rmax[tid] = rmax;
    if (local_err != 0u) {
        atomic_fetch_or_explicit(&J->err, local_err, memory_order_relaxed);
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_lp_equil_scale_range_f32(uint32_t m, uint32_t n, uint32_t nnz,
                                const uint32_t *a_row_ptr,
                                const uint32_t *a_col_idx, const float *a_val,
                                const float *dr, const float *dc,
                                float *a_scaled_out, uint32_t row_start,
                                uint32_t row_end, float min_norm,
                                uint32_t threads, double *rmin_out,
                                double *rmax_out)
{
    (void)m;
    (void)n;
    (void)nnz;
    if (row_start >= row_end) {
        if (rmin_out != NULL) *rmin_out = DBL_MAX;
        if (rmax_out != NULL) *rmax_out = 0.0;
        return BM_OK;
    }
    equil_scale_job J;
    memset(&J, 0, sizeof J);
    J.row_ptr = a_row_ptr;
    J.col_idx = a_col_idx;
    J.val = a_val;
    J.dr = dr;
    J.dc = dc;
    J.a_scaled = a_scaled_out;
    J.row_start = row_start;
    J.row_end = row_end;
    J.min_norm = min_norm;
    atomic_init(&J.err, 0u);
    uint32_t nth = resolve_threads(threads, (uint64_t)(row_end - row_start),
                                   256u);
    if (nth <= 1u) {
        equil_scale_worker(&J, 0u, 1u);
    } else {
        lp_pool_run(nth, equil_scale_worker, &J);
    }
    uint32_t e = atomic_load_explicit(&J.err, memory_order_relaxed);
    if (e != 0u) return err_to_status(e);
    double rmin = DBL_MAX, rmax = 0.0;
    for (uint32_t t = 0u; t < nth; t++) {
        if (J.rmin[t] < rmin) rmin = J.rmin[t];
        if (J.rmax[t] > rmax) rmax = J.rmax[t];
    }
    if (rmin_out != NULL) *rmin_out = rmin;
    if (rmax_out != NULL) *rmax_out = rmax;
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_lp_equil_sweep_range_f32(const uint32_t *a_row_ptr,
                                const uint32_t *a_col_idx, const float *a_val,
                                const float *dr, const float *dc,
                                float *r_norm_out, float *c_norm_out,
                                uint32_t m, uint32_t n, uint32_t row_start,
                                uint32_t row_end, int is_l1, uint32_t threads)
{
    if (row_start >= row_end) {
        if (c_norm_out != NULL && n > 0u) {
            memset(c_norm_out, 0, (size_t)n * sizeof(float));
        }
        return BM_OK;
    }
    _Atomic uint32_t *cb =
        (_Atomic uint32_t *)calloc((size_t)n, sizeof(_Atomic uint32_t));
    if (cb == NULL) return BM_ERR_MEMORY;

    equil_sweep_job J;
    memset(&J, 0, sizeof J);
    J.row_ptr = a_row_ptr;
    J.col_idx = a_col_idx;
    J.val = a_val;
    J.dr = dr;
    J.dc = dc;
    J.r_norm = r_norm_out;
    J.c_bits = cb;
    J.m = m;
    J.n = n;
    J.row_start = row_start;
    J.row_end = row_end;
    J.is_l1 = is_l1;
    atomic_init(&J.err, 0u);

    uint32_t nth =
        resolve_threads(threads, (uint64_t)(row_end - row_start), 256u);
    if (nth <= 1u) {
        equil_sweep_worker(&J, 0u, 1u);
    } else {
        lp_pool_run(nth, equil_sweep_worker, &J);
    }
    uint32_t e = atomic_load_explicit(&J.err, memory_order_relaxed);
    if (e == 0u) {
        for (uint32_t j = 0u; j < n; j++) {
            float cv = bits_to_f32(
                atomic_load_explicit(&cb[j], memory_order_relaxed));
            if (!isfinite(cv)) {
                e |= LP_ERR_NF;
                break;
            }
            c_norm_out[j] = cv;
        }
    }
    free(cb);
    return err_to_status(e);
}

bm_status bm_cpu_lp_equilibrate_f32(const bm_lp_equilibrate_desc *desc,
                                    const uint32_t *a_row_ptr,
                                    const uint32_t *a_col_idx,
                                    const float *a_val, float *dr_out,
                                    float *dc_out, float *a_scaled_out,
                                    const bm_lp_params *params,
                                    bm_lp_equilibrate_info *info)
{
    bm_status st = bm_lp_equilibrate_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_lp_params_check(params);
    if (st != BM_OK) return st;
    if (a_row_ptr == NULL || dr_out == NULL || dc_out == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->nnz > 0u && (a_col_idx == NULL || a_val == NULL)) {
        return BM_ERR_ARG;
    }
    ptr_range outs[3] = {
        {dr_out, (size_t)desc->m * sizeof(float)},
        {dc_out, (size_t)desc->n * sizeof(float)},
        {a_scaled_out, (size_t)desc->nnz * sizeof(float)},
    };
    ptr_range ins[3] = {
        {a_row_ptr, (size_t)(desc->m + 1u) * sizeof(uint32_t)},
        {a_col_idx, (size_t)desc->nnz * sizeof(uint32_t)},
        {a_val, (size_t)desc->nnz * sizeof(float)},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    uint32_t err = check_csr_err(desc->m, desc->n, desc->nnz, a_row_ptr,
                                 a_col_idx, a_val);
    if (err != 0u) return err_to_status(err);

    const uint32_t m = desc->m, n = desc->n, nnz = desc->nnz;
    const uint32_t ruiz_iters =
        (desc->ruiz_iters == 0u && (desc->flags & BM_LP_EQUIL_ZERO_RUIZ) == 0u)
            ? 10u
            : desc->ruiz_iters;
    const float min_norm = desc->min_norm > 0.0f ? desc->min_norm : 1.0e-6f;
    const float max_s = desc->max_scale > 0.0f ? desc->max_scale : 1.0e8f;
    const float inv_max_s = 1.0f / max_s;
    const uint32_t threads = params ? params->threads : 0u;

    for (uint32_t i = 0u; i < m; i++) dr_out[i] = 1.0f;
    for (uint32_t j = 0u; j < n; j++) dc_out[j] = 1.0f;

    float *r_norm = (float *)malloc((size_t)m * sizeof(float));
    _Atomic uint32_t *c_bits =
        (_Atomic uint32_t *)malloc((size_t)n * sizeof(_Atomic uint32_t));
    if (r_norm == NULL || c_bits == NULL) {
        free(r_norm);
        free(c_bits);
        return BM_ERR_MEMORY;
    }

    double init_row_ratio = 1.0;
    int captured_init = 0;
    const uint32_t nth = resolve_threads(threads, (uint64_t)m, 256u);

    for (uint32_t k = 0u; k < ruiz_iters; k++) {
        memset(c_bits, 0, (size_t)n * sizeof(_Atomic uint32_t));
        equil_sweep_job J;
        memset(&J, 0, sizeof J);
        J.row_ptr = a_row_ptr;
        J.col_idx = a_col_idx;
        J.val = a_val;
        J.dr = dr_out;
        J.dc = dc_out;
        J.r_norm = r_norm;
        J.c_bits = c_bits;
        J.m = m;
        J.n = n;
        J.row_start = 0u;
        J.row_end = m;
        J.is_l1 = 0;
        atomic_init(&J.err, 0u);
        if (nth <= 1u) {
            equil_sweep_worker(&J, 0u, 1u);
        } else {
            lp_pool_run(nth, equil_sweep_worker, &J);
        }
        uint32_t se = atomic_load_explicit(&J.err, memory_order_relaxed);
        if (se != 0u) {
            free(r_norm);
            free(c_bits);
            return err_to_status(se);
        }
        if (!captured_init && info != NULL) {
            double rmin = DBL_MAX, rmax = 0.0;
            for (uint32_t i = 0u; i < m; i++) {
                if (r_norm[i] > min_norm) {
                    if ((double)r_norm[i] < rmin) rmin = (double)r_norm[i];
                    if ((double)r_norm[i] > rmax) rmax = (double)r_norm[i];
                }
            }
            init_row_ratio = (rmax > 0.0 && rmin < DBL_MAX && rmin > 0.0)
                                 ? (rmax / rmin)
                                 : 1.0;
            captured_init = 1;
        }
        for (uint32_t i = 0u; i < m; i++) {
            float rn = r_norm[i];
            if (rn > min_norm) {
                float d = dr_out[i] / sqrtf(rn);
                dr_out[i] = clamp_f32(d, inv_max_s, max_s);
            }
        }
        for (uint32_t j = 0u; j < n; j++) {
            float cn = bits_to_f32(
                atomic_load_explicit(&c_bits[j], memory_order_relaxed));
            if (cn > min_norm) {
                float d = dc_out[j] / sqrtf(cn);
                dc_out[j] = clamp_f32(d, inv_max_s, max_s);
            }
        }
    }

    if (desc->pock_chambolle != 0u) {
        memset(c_bits, 0, (size_t)n * sizeof(_Atomic uint32_t));
        equil_sweep_job J;
        memset(&J, 0, sizeof J);
        J.row_ptr = a_row_ptr;
        J.col_idx = a_col_idx;
        J.val = a_val;
        J.dr = dr_out;
        J.dc = dc_out;
        J.r_norm = r_norm;
        J.c_bits = c_bits;
        J.m = m;
        J.n = n;
        J.row_start = 0u;
        J.row_end = m;
        J.is_l1 = 1;
        atomic_init(&J.err, 0u);
        if (nth <= 1u) {
            equil_sweep_worker(&J, 0u, 1u);
        } else {
            lp_pool_run(nth, equil_sweep_worker, &J);
        }
        uint32_t se = atomic_load_explicit(&J.err, memory_order_relaxed);
        if (se != 0u) {
            free(r_norm);
            free(c_bits);
            return err_to_status(se);
        }
        for (uint32_t i = 0u; i < m; i++) {
            float rn = r_norm[i];
            if (rn > min_norm) {
                float d = dr_out[i] / sqrtf(rn);
                dr_out[i] = clamp_f32(d, inv_max_s, max_s);
            }
        }
        for (uint32_t j = 0u; j < n; j++) {
            float cn = bits_to_f32(
                atomic_load_explicit(&c_bits[j], memory_order_relaxed));
            if (!isfinite(cn)) {
                free(r_norm);
                free(c_bits);
                return BM_ERR_NONFINITE;
            }
            if (cn > min_norm) {
                float d = dc_out[j] / sqrtf(cn);
                dc_out[j] = clamp_f32(d, inv_max_s, max_s);
            }
        }
    }

    // Final scaling pass A_tilde = D_r * A * D_c.
    double frmin = DBL_MAX, frmax = 0.0;
    st = bm_cpu_lp_equil_scale_range_f32(m, n, nnz, a_row_ptr, a_col_idx, a_val,
                                         dr_out, dc_out, a_scaled_out, 0u, m,
                                         min_norm, threads, &frmin, &frmax);
    if (st != BM_OK) {
        free(r_norm);
        free(c_bits);
        return st;
    }

    if (info != NULL) {
        if (!captured_init) {
            double rmin = DBL_MAX, rmax = 0.0;
            for (uint32_t i = 0u; i < m; i++) {
                float row_inf = 0.0f;
                for (uint32_t p = a_row_ptr[i]; p < a_row_ptr[i + 1u]; p++) {
                    float av = fabsf(a_val[p]);
                    if (av > row_inf) row_inf = av;
                }
                if (row_inf > min_norm) {
                    if ((double)row_inf < rmin) rmin = (double)row_inf;
                    if ((double)row_inf > rmax) rmax = (double)row_inf;
                }
            }
            init_row_ratio = (rmax > 0.0 && rmin < DBL_MAX && rmin > 0.0)
                                 ? (rmax / rmin)
                                 : 1.0;
        }
        // Final column L_inf condition ratio.
        memset(c_bits, 0, (size_t)n * sizeof(_Atomic uint32_t));
        equil_sweep_job J;
        memset(&J, 0, sizeof J);
        J.row_ptr = a_row_ptr;
        J.col_idx = a_col_idx;
        J.val = a_val;
        J.dr = dr_out;
        J.dc = dc_out;
        J.r_norm = r_norm;
        J.c_bits = c_bits;
        J.m = m;
        J.n = n;
        J.row_start = 0u;
        J.row_end = m;
        J.is_l1 = 0;
        atomic_init(&J.err, 0u);
        if (nth <= 1u) {
            equil_sweep_worker(&J, 0u, 1u);
        } else {
            lp_pool_run(nth, equil_sweep_worker, &J);
        }
        double fcmin = DBL_MAX, fcmax = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            float cn = bits_to_f32(
                atomic_load_explicit(&c_bits[j], memory_order_relaxed));
            if (cn > min_norm) {
                if ((double)cn < fcmin) fcmin = (double)cn;
                if ((double)cn > fcmax) fcmax = (double)cn;
            }
        }
        double min_dr = DBL_MAX, max_dr = 0.0;
        for (uint32_t i = 0u; i < m; i++) {
            if ((double)dr_out[i] < min_dr) min_dr = (double)dr_out[i];
            if ((double)dr_out[i] > max_dr) max_dr = (double)dr_out[i];
        }
        double min_dc = DBL_MAX, max_dc = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            if ((double)dc_out[j] < min_dc) min_dc = (double)dc_out[j];
            if ((double)dc_out[j] > max_dc) max_dc = (double)dc_out[j];
        }
        info->init_row_ratio = init_row_ratio;
        info->final_row_ratio = (frmax > 0.0 && frmin < DBL_MAX && frmin > 0.0)
                                    ? (frmax / frmin)
                                    : 1.0;
        info->final_col_ratio = (fcmax > 0.0 && fcmin < DBL_MAX && fcmin > 0.0)
                                    ? (fcmax / fcmin)
                                    : 1.0;
        info->min_dr = min_dr;
        info->max_dr = max_dr;
        info->min_dc = min_dc;
        info->max_dc = max_dc;
        info->gpu_ns = 0.0;
    }

    free(r_norm);
    free(c_bits);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4. Batched Product-Cone Euclidean Projection (CPU NEON)
// ---------------------------------------------------------------------------

// Overflow-proof Euclidean norm of float[d] using NEON max + fast normal path.
static double vec_norm_safe_f32(const float *v, uint32_t d, uint32_t *err_out)
{
    if (d == 0u) return 0.0;
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    float32x4_t vmx = vdupq_n_f32(0.0f);
    float32x4_t vsq = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 4u <= d; i += 4u) {
        float32x4_t x = vld1q_f32(v + i);
        uint32x4_t bad =
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(x), exp_m), exp_m);
        if (vmaxvq_u32(bad) != 0u) {
            *err_out |= LP_ERR_NF;
            return 0.0;
        }
        vmx = vmaxq_f32(vmx, vabsq_f32(x));
        vsq = vfmaq_f32(vsq, x, x);
    }
    float mx = vmaxvq_f32(vmx);
    double sq_f = (double)vaddvq_f32(vsq);
    for (; i < d; i++) {
        float x = v[i];
        if (!isfinite(x)) {
            *err_out |= LP_ERR_NF;
            return 0.0;
        }
        float ax = fabsf(x);
        if (ax > mx) mx = ax;
        sq_f += (double)x * (double)x;
    }
    if (mx == 0.0f) return 0.0;
    if (mx < 1.0e15f && mx > 1.0e-15f && d <= 64u && isfinite(sq_f)) {
        return sqrt(sq_f);
    }
    double inv_mx = 1.0 / (double)mx;
    double sum = 0.0;
    for (uint32_t k = 0u; k < d; k++) {
        double s = (double)v[k] * inv_mx;
        sum += s * s;
    }
    return (double)mx * sqrt(sum);
}

static uint32_t project_one_cone_f32(uint32_t ctype, const float *z,
                                     const float *bl, const float *bu, float *x,
                                     uint32_t d, int dual_cone)
{
    uint32_t err = 0u;
    if (dual_cone) {
        if (ctype == (uint32_t)BM_LP_CONE_ZERO) {
            ctype = (uint32_t)BM_LP_CONE_FREE;
        } else if (ctype == (uint32_t)BM_LP_CONE_FREE) {
            ctype = (uint32_t)BM_LP_CONE_ZERO;
        }
        // NONNEG, SOC, RSOC are self-dual.
    }

    switch (ctype) {
    case BM_LP_CONE_ZERO: {
        err |= check_f32_finite_err(z, d);
        if (err != 0u) return err;
        memset(x, 0, (size_t)d * sizeof(float));
        return 0u;
    }
    case BM_LP_CONE_FREE: {
        err |= check_f32_finite_err(z, d);
        if (err != 0u) return err;
        if (x != z) memcpy(x, z, (size_t)d * sizeof(float));
        return 0u;
    }
    case BM_LP_CONE_NONNEG: {
        const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
        const float32x4_t zero = vdupq_n_f32(0.0f);
        uint32_t i = 0u;
        for (; i + 4u <= d; i += 4u) {
            float32x4_t zv = vld1q_f32(z + i);
            uint32x4_t bad =
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(zv), exp_m), exp_m);
            if (vmaxvq_u32(bad) != 0u) return LP_ERR_NF;
            vst1q_f32(x + i, vmaxq_f32(zv, zero));
        }
        for (; i < d; i++) {
            float zv = z[i];
            if (!isfinite(zv)) return LP_ERR_NF;
            x[i] = zv > 0.0f ? zv : 0.0f;
        }
        return 0u;
    }
    case BM_LP_CONE_BOX: {
        const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
        const float32x4_t v_ninf = vdupq_n_f32(-INFINITY);
        const float32x4_t v_pinf = vdupq_n_f32(INFINITY);
        uint32_t i = 0u;
        for (; i + 4u <= d; i += 4u) {
            float32x4_t zv = vld1q_f32(z + i);
            float32x4_t lv = bl != NULL ? vld1q_f32(bl + i) : v_ninf;
            float32x4_t uv = bu != NULL ? vld1q_f32(bu + i) : v_pinf;
            uint32x4_t bad_z =
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(zv), exp_m), exp_m);
            uint32x4_t nan_l = vmvnq_u32(vceqq_f32(lv, lv));
            uint32x4_t nan_u = vmvnq_u32(vceqq_f32(uv, uv));
            if (vmaxvq_u32(vorrq_u32(bad_z, vorrq_u32(nan_l, nan_u))) != 0u) {
                return LP_ERR_NF;
            }
            uint32x4_t bad_rng =
                vorrq_u32(vcgtq_f32(lv, uv),
                          vorrq_u32(vceqq_f32(lv, v_pinf),
                                    vceqq_f32(uv, v_ninf)));
            if (vmaxvq_u32(bad_rng) != 0u) {
                err |= LP_ERR_RANGE;
                continue;
            }
            if (err == 0u) {
                vst1q_f32(x + i, vminq_f32(vmaxq_f32(zv, lv), uv));
            }
        }
        for (; i < d; i++) {
            float zv = z[i];
            float lv = bl != NULL ? bl[i] : -INFINITY;
            float uv = bu != NULL ? bu[i] : INFINITY;
            if (!isfinite(zv) || isnan(lv) || isnan(uv)) return LP_ERR_NF;
            if ((isinf(lv) && lv > 0.0f) || (isinf(uv) && uv < 0.0f) ||
                lv > uv) {
                err |= LP_ERR_RANGE;
                continue;
            }
            if (err == 0u) {
                float r = zv;
                if (r < lv) r = lv;
                if (r > uv) r = uv;
                x[i] = r;
            }
        }
        return err;
    }
    case BM_LP_CONE_SOC: {
        float t = z[0];
        if (!isfinite(t)) return LP_ERR_NF;
        if (d == 1u) {
            x[0] = t > 0.0f ? t : 0.0f;
            return 0u;
        }
        double s = vec_norm_safe_f32(z + 1u, d - 1u, &err);
        if (err != 0u) return err;
        double td = (double)t;
        if (s <= td) {
            if (x != z) memcpy(x, z, (size_t)d * sizeof(float));
            return 0u;
        }
        if (s <= -td) {
            memset(x, 0, (size_t)d * sizeof(float));
            return 0u;
        }
        double alpha = 0.5 * (1.0 + td / s);
        float t_out = (float)(0.5 * (td + s));
        float af = (float)alpha;
        x[0] = t_out > 0.0f ? t_out : 0.0f;
        uint32_t i = 1u;
        float32x4_t vaf = vdupq_n_f32(af);
        for (; i + 4u <= d; i += 4u) {
            vst1q_f32(x + i, vmulq_f32(vld1q_f32(z + i), vaf));
        }
        for (; i < d; i++) x[i] = z[i] * af;
        return 0u;
    }
    case BM_LP_CONE_RSOC: {
        if (d < 3u) return LP_ERR_RANGE;
        float u = z[0], v = z[1];
        if (!isfinite(u) || !isfinite(v)) return LP_ERR_NF;
        double wn = vec_norm_safe_f32(z + 2u, d - 2u, &err);
        if (err != 0u) return err;
        double ud = (double)u, vd = (double)v;
        // Exact scaled cone membership checks: 2*u*v >= ||w||^2.
        double geom = (ud >= 0.0 && vd >= 0.0) ? sqrt(2.0) * sqrt(ud) * sqrt(vd)
                                               : -1.0;
        if (ud >= 0.0 && vd >= 0.0 && wn <= geom) {
            if (x != z) memcpy(x, z, (size_t)d * sizeof(float));
            return 0u;
        }
        double ngeom = (ud <= 0.0 && vd <= 0.0)
                           ? sqrt(2.0) * sqrt(-ud) * sqrt(-vd)
                           : -1.0;
        if (ud <= 0.0 && vd <= 0.0 && wn <= ngeom) {
            memset(x, 0, (size_t)d * sizeof(float));
            return 0u;
        }
        // Orthogonal isometry T(u, v, w) = ((u+v)/sqrt2, (u-v)/sqrt2, w)
        // maps Q_d^r bijectively onto Q_d; T^{-1} = T.
        double td = (ud + vd) * LP_INV_SQRT2_D;
        double v0 = (ud - vd) * LP_INV_SQRT2_D;
        double s = hypot(v0, wn);
        if (s <= td) {
            if (x != z) memcpy(x, z, (size_t)d * sizeof(float));
            return 0u;
        }
        if (s <= -td) {
            memset(x, 0, (size_t)d * sizeof(float));
            return 0u;
        }
        double alpha = 0.5 * (1.0 + td / s);
        double t_p = 0.5 * (td + s);
        double v0_p = alpha * v0;
        double u_out = (t_p + v0_p) * LP_INV_SQRT2_D;
        double v_out = (t_p - v0_p) * LP_INV_SQRT2_D;
        x[0] = u_out > 0.0 ? (float)u_out : 0.0f;
        x[1] = v_out > 0.0 ? (float)v_out : 0.0f;
        float af = (float)alpha;
        uint32_t i = 2u;
        float32x4_t vaf = vdupq_n_f32(af);
        for (; i + 4u <= d; i += 4u) {
            vst1q_f32(x + i, vmulq_f32(vld1q_f32(z + i), vaf));
        }
        for (; i < d; i++) x[i] = z[i] * af;
        return 0u;
    }
    default:
        return LP_ERR_RANGE;
    }
}

typedef struct cone_range_job {
    const bm_lp_cone_desc *desc;
    const uint32_t *types;
    const uint32_t *offsets;
    const float *z;
    const float *bl;
    const float *bu;
    float *x;
    uint32_t c_start;
    uint32_t c_end;
    int need_stats;
    _Atomic uint32_t err;
    double max_abs[BM_SME_MAX_THREADS];
    double l2_out[BM_SME_MAX_THREADS];
    double l2_diff[BM_SME_MAX_THREADS];
} cone_range_job;

static inline void neon_rsoc8_4x(const float *z, float *x, uint32_t *err_out)
{
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t is2 = vdupq_n_f32(LP_INV_SQRT2);
    const float32x4_t eps = vdupq_n_f32(1.0e-30f);

    float32x4_t a0 = vld1q_f32(z + 0u), b0 = vld1q_f32(z + 4u);
    float32x4_t a1 = vld1q_f32(z + 8u), b1 = vld1q_f32(z + 12u);
    float32x4_t a2 = vld1q_f32(z + 16u), b2 = vld1q_f32(z + 20u);
    float32x4_t a3 = vld1q_f32(z + 24u), b3 = vld1q_f32(z + 28u);

    uint32x4_t bad = vorrq_u32(
        vorrq_u32(
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a0), exp_m), exp_m),
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(b0), exp_m), exp_m)),
        vorrq_u32(
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a1), exp_m), exp_m),
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(b1), exp_m), exp_m)));
    bad = vorrq_u32(
        bad,
        vorrq_u32(
            vorrq_u32(
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a2), exp_m), exp_m),
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(b2), exp_m), exp_m)),
            vorrq_u32(
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a3), exp_m), exp_m),
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(b3), exp_m),
                          exp_m))));
    if (__builtin_expect(vmaxvq_u32(bad) != 0u, 0)) {
        *err_out |= LP_ERR_NF;
        return;
    }

    float32x4_t m0 = vmaxq_f32(vabsq_f32(a0), vabsq_f32(b0));
    float32x4_t m1 = vmaxq_f32(vabsq_f32(a1), vabsq_f32(b1));
    float32x4_t m2 = vmaxq_f32(vabsq_f32(a2), vabsq_f32(b2));
    float32x4_t m3 = vmaxq_f32(vabsq_f32(a3), vabsq_f32(b3));
    float32x4_t cmx = vpmaxq_f32(vpmaxq_f32(m0, m1), vpmaxq_f32(m2, m3));
    uint32x4_t extreme = vorrq_u32(
        vcgeq_f32(cmx, vdupq_n_f32(1.0e15f)),
        vandq_u32(vcgtq_f32(cmx, zero), vcleq_f32(cmx, vdupq_n_f32(1.0e-15f))));
    if (__builtin_expect(vmaxvq_u32(extreme) != 0u, 0)) {
        for (uint32_t k = 0u; k < 4u; k++) {
            *err_out |= project_one_cone_f32(BM_LP_CONE_RSOC, z + k * 8u, NULL,
                                             NULL, x + k * 8u, 8u, 0);
        }
        return;
    }

    float32x4_t uv01 = vreinterpretq_f32_u64(
        vtrn1q_u64(vreinterpretq_u64_f32(a0), vreinterpretq_u64_f32(a1)));
    float32x4_t uv23 = vreinterpretq_f32_u64(
        vtrn1q_u64(vreinterpretq_u64_f32(a2), vreinterpretq_u64_f32(a3)));
    float32x4_t u4 = vuzp1q_f32(uv01, uv23);
    float32x4_t v4 = vuzp2q_f32(uv01, uv23);

    const uint32x4_t hi2_mask = {0u, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu};
    float32x4_t w0a =
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a0), hi2_mask));
    float32x4_t w1a =
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a1), hi2_mask));
    float32x4_t w2a =
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a2), hi2_mask));
    float32x4_t w3a =
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a3), hi2_mask));
    float32x4_t q0 = vfmaq_f32(vmulq_f32(w0a, w0a), b0, b0);
    float32x4_t q1 = vfmaq_f32(vmulq_f32(w1a, w1a), b1, b1);
    float32x4_t q2 = vfmaq_f32(vmulq_f32(w2a, w2a), b2, b2);
    float32x4_t q3 = vfmaq_f32(vmulq_f32(w3a, w3a), b3, b3);
    float32x4_t w2_4 = vpaddq_f32(vpaddq_f32(q0, q1), vpaddq_f32(q2, q3));

    float32x4_t td4 = vmulq_f32(vaddq_f32(u4, v4), is2);
    float32x4_t v04 = vmulq_f32(vsubq_f32(u4, v4), is2);
    float32x4_t s4 = vsqrtq_f32(vfmaq_f32(w2_4, v04, v04));
    float32x4_t s_safe = vmaxq_f32(s4, eps);
    float32x4_t al4 = vmulq_f32(half, vaddq_f32(one, vdivq_f32(td4, s_safe)));
    float32x4_t tp4 = vmulq_f32(half, vaddq_f32(td4, s4));
    float32x4_t v0p4 = vmulq_f32(al4, v04);
    float32x4_t uo4 = vmaxq_f32(vmulq_f32(vaddq_f32(tp4, v0p4), is2), zero);
    float32x4_t vo4 = vmaxq_f32(vmulq_f32(vsubq_f32(tp4, v0p4), is2), zero);

    uint32x4_t in_cone = vcleq_f32(s4, td4);
    uint32x4_t in_neg = vcleq_f32(s4, vnegq_f32(td4));
    float32x4_t al_e = vbslq_f32(in_cone, one, vbslq_f32(in_neg, zero, al4));
    float32x4_t u_e = vbslq_f32(in_cone, u4, vbslq_f32(in_neg, zero, uo4));
    float32x4_t v_e = vbslq_f32(in_cone, v4, vbslq_f32(in_neg, zero, vo4));

    uint64x2_t uv_e01 = vreinterpretq_u64_f32(vzip1q_f32(u_e, v_e));
    uint64x2_t uv_e23 = vreinterpretq_u64_f32(vzip2q_f32(u_e, v_e));
    float32x4_t o0 = vmulq_laneq_f32(a0, al_e, 0);
    float32x4_t o1 = vmulq_laneq_f32(a1, al_e, 1);
    float32x4_t o2 = vmulq_laneq_f32(a2, al_e, 2);
    float32x4_t o3 = vmulq_laneq_f32(a3, al_e, 3);
    o0 = vreinterpretq_f32_u64(
        vsetq_lane_u64(vgetq_lane_u64(uv_e01, 0), vreinterpretq_u64_f32(o0), 0));
    o1 = vreinterpretq_f32_u64(
        vsetq_lane_u64(vgetq_lane_u64(uv_e01, 1), vreinterpretq_u64_f32(o1), 0));
    o2 = vreinterpretq_f32_u64(
        vsetq_lane_u64(vgetq_lane_u64(uv_e23, 0), vreinterpretq_u64_f32(o2), 0));
    o3 = vreinterpretq_f32_u64(
        vsetq_lane_u64(vgetq_lane_u64(uv_e23, 1), vreinterpretq_u64_f32(o3), 0));

    vst1q_f32(x + 0u, o0);
    vst1q_f32(x + 4u, vmulq_laneq_f32(b0, al_e, 0));
    vst1q_f32(x + 8u, o1);
    vst1q_f32(x + 12u, vmulq_laneq_f32(b1, al_e, 1));
    vst1q_f32(x + 16u, o2);
    vst1q_f32(x + 20u, vmulq_laneq_f32(b2, al_e, 2));
    vst1q_f32(x + 24u, o3);
    vst1q_f32(x + 28u, vmulq_laneq_f32(b3, al_e, 3));
}

static inline void neon_soc8_4x(const float *z, float *x, uint32_t *err_out)
{
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t eps = vdupq_n_f32(1.0e-30f);

    float32x4_t a0 = vld1q_f32(z + 0u), b0 = vld1q_f32(z + 4u);
    float32x4_t a1 = vld1q_f32(z + 8u), b1 = vld1q_f32(z + 12u);
    float32x4_t a2 = vld1q_f32(z + 16u), b2 = vld1q_f32(z + 20u);
    float32x4_t a3 = vld1q_f32(z + 24u), b3 = vld1q_f32(z + 28u);

    uint32x4_t bad = vorrq_u32(
        vorrq_u32(
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a0), exp_m), exp_m),
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(b0), exp_m), exp_m)),
        vorrq_u32(
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a1), exp_m), exp_m),
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(b1), exp_m), exp_m)));
    bad = vorrq_u32(
        bad,
        vorrq_u32(
            vorrq_u32(
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a2), exp_m), exp_m),
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(b2), exp_m), exp_m)),
            vorrq_u32(
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a3), exp_m), exp_m),
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(b3), exp_m),
                          exp_m))));
    if (__builtin_expect(vmaxvq_u32(bad) != 0u, 0)) {
        *err_out |= LP_ERR_NF;
        return;
    }

    float32x4_t m0 = vmaxq_f32(vabsq_f32(a0), vabsq_f32(b0));
    float32x4_t m1 = vmaxq_f32(vabsq_f32(a1), vabsq_f32(b1));
    float32x4_t m2 = vmaxq_f32(vabsq_f32(a2), vabsq_f32(b2));
    float32x4_t m3 = vmaxq_f32(vabsq_f32(a3), vabsq_f32(b3));
    float32x4_t cmx = vpmaxq_f32(vpmaxq_f32(m0, m1), vpmaxq_f32(m2, m3));
    uint32x4_t extreme = vorrq_u32(
        vcgeq_f32(cmx, vdupq_n_f32(1.0e15f)),
        vandq_u32(vcgtq_f32(cmx, zero), vcleq_f32(cmx, vdupq_n_f32(1.0e-15f))));
    if (__builtin_expect(vmaxvq_u32(extreme) != 0u, 0)) {
        for (uint32_t k = 0u; k < 4u; k++) {
            *err_out |= project_one_cone_f32(BM_LP_CONE_SOC, z + k * 8u, NULL,
                                             NULL, x + k * 8u, 8u, 0);
        }
        return;
    }

    float32x4_t t4 = {vgetq_lane_f32(a0, 0), vgetq_lane_f32(a1, 0),
                      vgetq_lane_f32(a2, 0), vgetq_lane_f32(a3, 0)};
    const uint32x4_t hi3_mask = {0u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    float32x4_t w0a =
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a0), hi3_mask));
    float32x4_t w1a =
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a1), hi3_mask));
    float32x4_t w2a =
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a2), hi3_mask));
    float32x4_t w3a =
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a3), hi3_mask));
    float32x4_t q0 = vfmaq_f32(vmulq_f32(w0a, w0a), b0, b0);
    float32x4_t q1 = vfmaq_f32(vmulq_f32(w1a, w1a), b1, b1);
    float32x4_t q2 = vfmaq_f32(vmulq_f32(w2a, w2a), b2, b2);
    float32x4_t q3 = vfmaq_f32(vmulq_f32(w3a, w3a), b3, b3);
    float32x4_t s4 =
        vsqrtq_f32(vpaddq_f32(vpaddq_f32(q0, q1), vpaddq_f32(q2, q3)));
    float32x4_t s_safe = vmaxq_f32(s4, eps);
    float32x4_t al4 = vmulq_f32(half, vaddq_f32(one, vdivq_f32(t4, s_safe)));
    float32x4_t tp4 = vmaxq_f32(vmulq_f32(half, vaddq_f32(t4, s4)), zero);

    uint32x4_t in_cone = vcleq_f32(s4, t4);
    uint32x4_t in_neg = vcleq_f32(s4, vnegq_f32(t4));
    float32x4_t al_e = vbslq_f32(in_cone, one, vbslq_f32(in_neg, zero, al4));
    float32x4_t t_e = vbslq_f32(in_cone, t4, vbslq_f32(in_neg, zero, tp4));

    vst1q_f32(x + 0u,
              vsetq_lane_f32(vgetq_lane_f32(t_e, 0),
                             vmulq_laneq_f32(a0, al_e, 0), 0));
    vst1q_f32(x + 4u, vmulq_laneq_f32(b0, al_e, 0));
    vst1q_f32(x + 8u,
              vsetq_lane_f32(vgetq_lane_f32(t_e, 1),
                             vmulq_laneq_f32(a1, al_e, 1), 0));
    vst1q_f32(x + 12u, vmulq_laneq_f32(b1, al_e, 1));
    vst1q_f32(x + 16u,
              vsetq_lane_f32(vgetq_lane_f32(t_e, 2),
                             vmulq_laneq_f32(a2, al_e, 2), 0));
    vst1q_f32(x + 20u, vmulq_laneq_f32(b2, al_e, 2));
    vst1q_f32(x + 24u,
              vsetq_lane_f32(vgetq_lane_f32(t_e, 3),
                             vmulq_laneq_f32(a3, al_e, 3), 0));
    vst1q_f32(x + 28u, vmulq_laneq_f32(b3, al_e, 3));
}

static void cone_range_worker(void *arg, uint32_t tid, uint32_t nth)
{
    cone_range_job *J = (cone_range_job *)arg;
    const uint32_t total = J->c_end - J->c_start;
    const uint32_t c0 =
        J->c_start + (uint32_t)(((uint64_t)total * tid) / nth);
    const uint32_t c1 =
        J->c_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / nth);
    const uint32_t udim = J->desc->uniform_dim;
    const uint32_t utype = (uint32_t)J->desc->uniform_type;
    uint32_t local_err = 0u;
    double mx = 0.0, s_out = 0.0, s_diff = 0.0;
    double scale_out = 1.0, scale_diff = 1.0;

    uint32_t c = c0;
    if (!J->need_stats && udim == 8u &&
        (utype == (uint32_t)BM_LP_CONE_RSOC ||
         utype == (uint32_t)BM_LP_CONE_SOC)) {
        for (; c + 4u <= c1; c += 4u) {
            const uint32_t off = c * 8u;
            if (utype == (uint32_t)BM_LP_CONE_RSOC) {
                neon_rsoc8_4x(J->z + off, J->x + off, &local_err);
            } else {
                neon_soc8_4x(J->z + off, J->x + off, &local_err);
            }
            if (__builtin_expect((local_err & LP_ERR_NF) != 0u, 0)) break;
        }
    }

    for (; c < c1 && (local_err & LP_ERR_NF) == 0u; c++) {
        uint32_t off, d, ct;
        if (udim > 0u) {
            off = c * udim;
            d = udim;
            ct = utype;
        } else {
            off = J->offsets[c];
            uint32_t next = J->offsets[c + 1u];
            ct = J->types[c];
            if (next <= off || next > J->desc->n || !valid_cone_type(ct, 1) ||
                !valid_cone_dim(ct, next - off)) {
                local_err |= LP_ERR_RANGE;
                if (next > off && next <= J->desc->n) {
                    local_err |= check_f32_finite_err(J->z + off, next - off);
                    if ((local_err & LP_ERR_NF) != 0u) break;
                }
                continue;
            }
            d = next - off;
        }
        const float *blp = J->bl != NULL ? J->bl + off : NULL;
        const float *bup = J->bu != NULL ? J->bu + off : NULL;
        uint32_t ce =
            project_one_cone_f32(ct, J->z + off, blp, bup, J->x + off, d, 0);
        if (ce != 0u) {
            local_err |= ce;
            if ((local_err & LP_ERR_NF) != 0u) break;
            continue;
        }
        if (J->need_stats && local_err == 0u) {
            for (uint32_t k = 0u; k < d; k++) {
                double xv = (double)J->x[off + k];
                double ax = fabs(xv);
                if (ax > mx) mx = ax;
                if (ax > 0.0) {
                    if (ax > scale_out) {
                        double r = scale_out / ax;
                        s_out = s_out * (r * r) + 1.0;
                        scale_out = ax;
                    } else {
                        double r = xv / scale_out;
                        s_out += r * r;
                    }
                }
                double dv = fabs(xv - (double)J->z[off + k]);
                if (dv > 0.0) {
                    if (dv > scale_diff) {
                        double r = scale_diff / dv;
                        s_diff = s_diff * (r * r) + 1.0;
                        scale_diff = dv;
                    } else {
                        double r = dv / scale_diff;
                        s_diff += r * r;
                    }
                }
            }
        }
    }
    J->max_abs[tid] = mx;
    J->l2_out[tid] = s_out > 0.0 ? scale_out * sqrt(s_out) : 0.0;
    J->l2_diff[tid] = s_diff > 0.0 ? scale_diff * sqrt(s_diff) : 0.0;
    if (local_err != 0u) {
        atomic_fetch_or_explicit(&J->err, local_err, memory_order_relaxed);
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_lp_cone_range_f32(
    const bm_lp_cone_desc *desc, const uint32_t *cone_types,
    const uint32_t *cone_offsets, const float *z_in, const float *box_l,
    const float *box_u, float *x_out, uint32_t c_start, uint32_t c_end,
    uint32_t threads, int need_stats, double *max_abs_out, double *l2_out,
    double *l2_diff_out)
{
    if (c_start >= c_end) {
        if (max_abs_out != NULL) *max_abs_out = 0.0;
        if (l2_out != NULL) *l2_out = 0.0;
        if (l2_diff_out != NULL) *l2_diff_out = 0.0;
        return BM_OK;
    }
    cone_range_job J;
    memset(&J, 0, sizeof J);
    J.desc = desc;
    J.types = cone_types;
    J.offsets = cone_offsets;
    J.z = z_in;
    J.bl = box_l;
    J.bu = box_u;
    J.x = x_out;
    J.c_start = c_start;
    J.c_end = c_end;
    J.need_stats = need_stats;
    atomic_init(&J.err, 0u);

    uint32_t nth = resolve_threads(threads, (uint64_t)(c_end - c_start), 256u);
    if (nth <= 1u) {
        cone_range_worker(&J, 0u, 1u);
    } else {
        lp_pool_run(nth, cone_range_worker, &J);
    }
    uint32_t e = atomic_load_explicit(&J.err, memory_order_relaxed);
    if (e != 0u) return err_to_status(e);

    if (need_stats) {
        double mx = 0.0, l2 = 0.0, l2d = 0.0;
        for (uint32_t t = 0u; t < nth; t++) {
            if (J.max_abs[t] > mx) mx = J.max_abs[t];
            l2 = hypot(l2, J.l2_out[t]);
            l2d = hypot(l2d, J.l2_diff[t]);
        }
        if (max_abs_out != NULL) *max_abs_out = mx;
        if (l2_out != NULL) *l2_out = l2;
        if (l2_diff_out != NULL) *l2_diff_out = l2d;
    }
    return BM_OK;
}

bm_status bm_cpu_lp_cone_project_f32(const bm_lp_cone_desc *desc,
                                     const uint32_t *cone_types,
                                     const uint32_t *cone_offsets,
                                     const float *z_in, const float *box_l,
                                     const float *box_u, float *x_out,
                                     const bm_lp_params *params,
                                     bm_lp_cone_info *info)
{
    bm_status st = bm_lp_cone_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_lp_params_check(params);
    if (st != BM_OK) return st;
    if (z_in == NULL || x_out == NULL) return BM_ERR_ARG;
    if (desc->uniform_dim > 0u) {
        if (cone_types != NULL || cone_offsets != NULL) return BM_ERR_ARG;
    } else {
        if (cone_types == NULL || cone_offsets == NULL) return BM_ERR_ARG;
    }

    ptr_range outs[1] = {{x_out, (size_t)desc->n * sizeof(float)}};
    ptr_range ins[5] = {
        {cone_types,
         cone_types ? (size_t)desc->n_cones * sizeof(uint32_t) : 0u},
        {cone_offsets,
         cone_offsets ? (size_t)(desc->n_cones + 1u) * sizeof(uint32_t) : 0u},
        {z_in, (size_t)desc->n * sizeof(float)},
        {box_l, box_l ? (size_t)desc->n * sizeof(float) : 0u},
        {box_u, box_u ? (size_t)desc->n * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 1u, ins, 5u)) return BM_ERR_ARG;

    // Pre-validate with strict NONFINITE > RANGE priority when RANGE errors are
    // possible (general cones or BOX bounds). Uniform non-box cones validate
    // z_in finiteness inline inside the parallel NEON streaming pass.
    if (desc->uniform_dim == 0u || desc->uniform_type == BM_LP_CONE_BOX) {
        uint32_t pre_err = check_f32_finite_err(z_in, desc->n);
        if (desc->uniform_dim == 0u) {
            pre_err |= check_cones_err(desc->n, desc->n_cones, cone_types,
                                       cone_offsets, 1);
            // Check box_l / box_u finiteness on valid BOX slices even if
            // another slice has a range error.
            if ((pre_err & LP_ERR_NF) == 0u &&
                (box_l != NULL || box_u != NULL)) {
                for (uint32_t c = 0u; c < desc->n_cones; c++) {
                    if (cone_types[c] != (uint32_t)BM_LP_CONE_BOX) continue;
                    uint32_t a = cone_offsets[c], b = cone_offsets[c + 1u];
                    if (b > a && b <= desc->n) {
                        pre_err |= check_bounds_err(box_l ? box_l + a : NULL,
                                                    box_u ? box_u + a : NULL,
                                                    b - a);
                        if ((pre_err & LP_ERR_NF) != 0u) break;
                    }
                }
            }
        } else {
            pre_err |= check_bounds_err(box_l, box_u, desc->n);
        }
        if (pre_err != 0u) return err_to_status(pre_err);
    }

    double mx = 0.0, l2 = 0.0, l2d = 0.0;
    st = bm_cpu_lp_cone_range_f32(
        desc, cone_types, cone_offsets, z_in, box_l, box_u, x_out, 0u,
        desc->n_cones, params ? params->threads : 0u, info != NULL, &mx, &l2,
        &l2d);
    if (st != BM_OK) return st;
    if (info != NULL) {
        if (!isfinite(mx) || !isfinite(l2) || !isfinite(l2d)) {
            return BM_ERR_NONFINITE;
        }
        info->max_abs_out = mx;
        info->l2_out = l2;
        info->l2_diff = l2d;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Parallel CSR SpMV & Power-Iteration Spectral Norm Helper (CPU NEON)
// ---------------------------------------------------------------------------

typedef struct spmv_job {
    const uint32_t *row_ptr;
    const uint32_t *col_idx;
    const float *val;
    const float *x;
    float *y;
    uint32_t rows;
} spmv_job;

static void spmv_worker(void *arg, uint32_t tid, uint32_t nth)
{
    spmv_job *J = (spmv_job *)arg;
    const uint32_t r0 = (uint32_t)(((uint64_t)J->rows * tid) / nth);
    const uint32_t r1 = (uint32_t)(((uint64_t)J->rows * (tid + 1u)) / nth);
    for (uint32_t i = r0; i < r1; i++) {
        uint32_t ps = J->row_ptr[i], pe = J->row_ptr[i + 1u];
        double acc = 0.0;
        for (uint32_t p = ps; p < pe; p++) {
            acc += (double)J->val[p] * (double)J->x[J->col_idx[p]];
        }
        J->y[i] = (float)acc;
    }
}

static void spmv_f32(uint32_t rows, const uint32_t *row_ptr,
                     const uint32_t *col_idx, const float *val, const float *x,
                     float *y, uint32_t threads)
{
    if (rows == 0u) return;
    spmv_job J = {row_ptr, col_idx, val, x, y, rows};
    uint32_t nth = resolve_threads(threads, (uint64_t)rows, 1024u);
    if (nth <= 1u) {
        spmv_worker(&J, 0u, 1u);
    } else {
        lp_pool_run(nth, spmv_worker, &J);
    }
}

static double estimate_spectral_norm_f32(uint32_t m, uint32_t n, uint32_t nnz,
                                         const uint32_t *a_rp,
                                         const uint32_t *a_ci,
                                         const float *a_v,
                                         const uint32_t *at_rp,
                                         const uint32_t *at_ci,
                                         const float *at_v, float *u_tmp,
                                         float *v_tmp, uint32_t threads)
{
    if (nnz == 0u) return 1.0;
    double vn = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        float vj = det_seed_val(j);
        v_tmp[j] = vj;
        vn += (double)vj * (double)vj;
    }
    vn = sqrt(vn);
    if (vn <= 0.0) return 1.0;
    float inv_vn = (float)(1.0 / vn);
    for (uint32_t j = 0u; j < n; j++) v_tmp[j] *= inv_vn;

    double est = 1.0;
    for (uint32_t k = 0u; k < 8u; k++) {
        spmv_f32(m, a_rp, a_ci, a_v, v_tmp, u_tmp, threads);
        uint32_t ue = 0u;
        double un = vec_norm_safe_f32(u_tmp, m, &ue);
        if (ue != 0u || un <= 1.0e-30) return 1.0;
        float inv_u = (float)(1.0 / un);
        for (uint32_t i = 0u; i < m; i++) u_tmp[i] *= inv_u;

        spmv_f32(n, at_rp, at_ci, at_v, u_tmp, v_tmp, threads);
        uint32_t ve = 0u;
        double sn = vec_norm_safe_f32(v_tmp, n, &ve);
        if (ve != 0u || sn <= 1.0e-30) return un;
        est = sn;
        float inv_v = (float)(1.0 / sn);
        for (uint32_t j = 0u; j < n; j++) v_tmp[j] *= inv_v;
    }
    return est > 1.0e-8 ? est : 1.0;
}

// ---------------------------------------------------------------------------
// 2. Restarted Adaptive PDLP Sparse Linear Programming Solver (CPU NEON)
// ---------------------------------------------------------------------------

typedef struct pdlp_kkt_metrics {
    double primal_obj;
    double dual_obj;
    double rel_p;
    double rel_d;
    double rel_gap;
    double score;
} pdlp_kkt_metrics;

static void eval_pdlp_kkt(uint32_t m, uint32_t n, const uint32_t *at_rp,
                          const uint32_t *at_ci, const float *at_v,
                          const float *c, const float *l_c, const float *u_c,
                          const float *l_x, const float *u_x, const float *x,
                          const float *y, const float *ax, float *aty_tmp,
                          double b_inf, double c_inf, uint32_t threads,
                          pdlp_kkt_metrics *out)
{
    spmv_f32(n, at_rp, at_ci, at_v, y, aty_tmp, threads);

    double rp_inf = 0.0;
    double hc = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        double axi = (double)ax[i];
        double li = l_c != NULL ? (double)l_c[i] : -INFINITY;
        double ui = u_c != NULL ? (double)u_c[i] : INFINITY;
        double viol = 0.0;
        if (isfinite(li) && axi < li) viol = li - axi;
        if (isfinite(ui) && axi > ui && (axi - ui) > viol) viol = axi - ui;
        if (viol > rp_inf) rp_inf = viol;

        double yi = (double)y[i];
        if (yi > 0.0 && isfinite(li)) hc += li * yi;
        if (yi < 0.0 && isfinite(ui)) hc += ui * yi;
    }

    double rd_inf = 0.0;
    double p_obj = 0.0;
    double hx = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        double xj = (double)x[j];
        double cj = (double)c[j];
        p_obj += cj * xj;
        double r = cj - (double)aty_tmp[j];
        double lxj = l_x != NULL ? (double)l_x[j] : -INFINITY;
        double uxj = u_x != NULL ? (double)u_x[j] : INFINITY;
        double lam = 0.0;
        if (isfinite(lxj) && isfinite(uxj)) {
            lam = r;
        } else if (isfinite(lxj)) {
            lam = r > 0.0 ? r : 0.0;
        } else if (isfinite(uxj)) {
            lam = r < 0.0 ? r : 0.0;
        }
        double rd = fabs(r - lam);
        if (rd > rd_inf) rd_inf = rd;
        if (lam > 0.0 && isfinite(lxj)) hx += lxj * lam;
        if (lam < 0.0 && isfinite(uxj)) hx += uxj * lam;
    }

    double d_obj = hc + hx;
    double rel_p = rp_inf / (1.0 + b_inf);
    double rel_d = rd_inf / (1.0 + c_inf);
    double rel_gap = fabs(p_obj - d_obj) / (1.0 + fabs(p_obj) + fabs(d_obj));
    double sc = rel_p;
    if (rel_d > sc) sc = rel_d;
    if (rel_gap > sc) sc = rel_gap;

    out->primal_obj = p_obj;
    out->dual_obj = d_obj;
    out->rel_p = rel_p;
    out->rel_d = rel_d;
    out->rel_gap = rel_gap;
    out->score = sc;
}

static int check_pdlp_primal_infeas(uint32_t m, uint32_t n,
                                    const uint32_t *at_rp,
                                    const uint32_t *at_ci, const float *at_v,
                                    const float *l_c, const float *u_c,
                                    const float *l_x, const float *u_x,
                                    const float *y_ray, float *v_tmp,
                                    float *atv_tmp, uint32_t threads)
{
    double yinf = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        double yi = (double)y_ray[i];
        double li = l_c != NULL ? (double)l_c[i] : -INFINITY;
        double ui = u_c != NULL ? (double)u_c[i] : INFINITY;
        // Project ray onto dual cone Y.
        if (!isfinite(li) && yi > 0.0) yi = 0.0;
        if (!isfinite(ui) && yi < 0.0) yi = 0.0;
        v_tmp[i] = (float)yi;
        if (fabs(yi) > yinf) yinf = fabs(yi);
    }
    if (yinf <= 1.0e-8) return 0;
    float inv_y = (float)(1.0 / yinf);
    double hc = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        float vi = v_tmp[i] * inv_y;
        v_tmp[i] = vi;
        double li = l_c != NULL ? (double)l_c[i] : -INFINITY;
        double ui = u_c != NULL ? (double)u_c[i] : INFINITY;
        if (vi > 0.0f && isfinite(li)) hc += li * (double)vi;
        if (vi < 0.0f && isfinite(ui)) hc += ui * (double)vi;
    }
    spmv_f32(n, at_rp, at_ci, at_v, v_tmp, atv_tmp, threads);
    double hx = 0.0, rd_inf = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        double r = -(double)atv_tmp[j];
        double lxj = l_x != NULL ? (double)l_x[j] : -INFINITY;
        double uxj = u_x != NULL ? (double)u_x[j] : INFINITY;
        double lam = 0.0;
        if (isfinite(lxj) && isfinite(uxj)) {
            lam = r;
        } else if (isfinite(lxj)) {
            lam = r > 0.0 ? r : 0.0;
        } else if (isfinite(uxj)) {
            lam = r < 0.0 ? r : 0.0;
        }
        double rd = fabs(r - lam);
        if (rd > rd_inf) rd_inf = rd;
        if (lam > 0.0 && isfinite(lxj)) hx += lxj * lam;
        if (lam < 0.0 && isfinite(uxj)) hx += uxj * lam;
    }
    double d_hom = hc + hx;
    return (d_hom > 1.0e-5 && rd_inf <= 1.0e-4 * d_hom) ? 1 : 0;
}

static int check_pdlp_dual_infeas(uint32_t m, uint32_t n, const uint32_t *a_rp,
                                  const uint32_t *a_ci, const float *a_v,
                                  const float *c, const float *l_c,
                                  const float *u_c, const float *l_x,
                                  const float *u_x, const float *x_ray,
                                  float *u_tmp, float *au_tmp, uint32_t threads)
{
    double xinf = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        double ax = fabs((double)x_ray[j]);
        if (ax > xinf) xinf = ax;
    }
    if (xinf <= 1.0e-8) return 0;
    float inv_x = (float)(1.0 / xinf);
    double cu = 0.0, vbox = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        float uj = x_ray[j] * inv_x;
        u_tmp[j] = uj;
        cu += (double)c[j] * (double)uj;
        double lxj = l_x != NULL ? (double)l_x[j] : -INFINITY;
        double uxj = u_x != NULL ? (double)u_x[j] : INFINITY;
        if (isfinite(lxj) && uj < 0.0f && -(double)uj > vbox) {
            vbox = -(double)uj;
        }
        if (isfinite(uxj) && uj > 0.0f && (double)uj > vbox) {
            vbox = (double)uj;
        }
    }
    if (cu >= -1.0e-5) return 0;
    spmv_f32(m, a_rp, a_ci, a_v, u_tmp, au_tmp, threads);
    double vcon = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        double aui = (double)au_tmp[i];
        double li = l_c != NULL ? (double)l_c[i] : -INFINITY;
        double ui = u_c != NULL ? (double)u_c[i] : INFINITY;
        if (isfinite(li) && aui < 0.0 && -aui > vcon) vcon = -aui;
        if (isfinite(ui) && aui > 0.0 && aui > vcon) vcon = aui;
    }
    double viol = vbox > vcon ? vbox : vcon;
    return (viol <= 1.0e-4 * (-cu)) ? 1 : 0;
}

typedef struct pdlp_primal_job {
    const uint32_t *at_rp;
    const uint32_t *at_ci;
    const float *at_v;
    const float *c;
    const float *l_x;
    const float *u_x;
    const float *x_cur;
    const float *y_cur;
    float *x_new;
    uint32_t n;
    float tau;
    _Atomic uint32_t err;
    double dx2[BM_SME_MAX_THREADS];
} pdlp_primal_job;

static void pdlp_primal_worker(void *arg, uint32_t tid, uint32_t nth)
{
    pdlp_primal_job *J = (pdlp_primal_job *)arg;
    const uint32_t j0 = (uint32_t)(((uint64_t)J->n * tid) / nth);
    const uint32_t j1 = (uint32_t)(((uint64_t)J->n * (tid + 1u)) / nth);
    double dx2 = 0.0;
    uint32_t le = 0u;
    for (uint32_t j = j0; j < j1; j++) {
        double aty = 0.0;
        for (uint32_t p = J->at_rp[j], pe = J->at_rp[j + 1u]; p < pe; p++) {
            aty += (double)J->at_v[p] * (double)J->y_cur[J->at_ci[p]];
        }
        float xj = J->x_cur[j];
        float xn = xj - J->tau * (J->c[j] - (float)aty);
        if (J->l_x != NULL && xn < J->l_x[j]) xn = J->l_x[j];
        if (J->u_x != NULL && xn > J->u_x[j]) xn = J->u_x[j];
        if (!isfinite(xn)) {
            le |= LP_ERR_NF;
            break;
        }
        J->x_new[j] = xn;
        double d = (double)xn - (double)xj;
        dx2 += d * d;
    }
    J->dx2[tid] = dx2;
    if (le != 0u) atomic_fetch_or_explicit(&J->err, le, memory_order_relaxed);
}

typedef struct pdlp_dual_job {
    const uint32_t *a_rp;
    const uint32_t *a_ci;
    const float *a_v;
    const float *l_c;
    const float *u_c;
    const float *x_new;
    const float *y_cur;
    const float *ax_cur;
    float *y_new;
    float *ax_new;
    uint32_t m;
    float sigma;
    _Atomic uint32_t err;
    double dy2[BM_SME_MAX_THREADS];
    double inter[BM_SME_MAX_THREADS];
} pdlp_dual_job;

static void pdlp_dual_worker(void *arg, uint32_t tid, uint32_t nth)
{
    pdlp_dual_job *J = (pdlp_dual_job *)arg;
    const uint32_t i0 = (uint32_t)(((uint64_t)J->m * tid) / nth);
    const uint32_t i1 = (uint32_t)(((uint64_t)J->m * (tid + 1u)) / nth);
    double dy2 = 0.0, inter = 0.0;
    uint32_t le = 0u;
    for (uint32_t i = i0; i < i1; i++) {
        double axn = 0.0;
        for (uint32_t p = J->a_rp[i], pe = J->a_rp[i + 1u]; p < pe; p++) {
            axn += (double)J->a_v[p] * (double)J->x_new[J->a_ci[p]];
        }
        float axnf = (float)axn;
        float axc = J->ax_cur[i];
        float ax_bar = 2.0f * axnf - axc;
        float yi = J->y_cur[i];
        float w = yi - J->sigma * ax_bar;
        float yn = 0.0f;
        float li = J->l_c != NULL ? J->l_c[i] : -INFINITY;
        float ui = J->u_c != NULL ? J->u_c[i] : INFINITY;
        if (isfinite(li) && w + J->sigma * li > 0.0f) {
            yn = w + J->sigma * li;
        } else if (isfinite(ui) && w + J->sigma * ui < 0.0f) {
            yn = w + J->sigma * ui;
        }
        if (!isfinite(axnf) || !isfinite(yn)) {
            le |= LP_ERR_NF;
            break;
        }
        J->ax_new[i] = axnf;
        J->y_new[i] = yn;
        double dy = (double)yn - (double)yi;
        double dax = (double)axnf - (double)axc;
        dy2 += dy * dy;
        inter += dy * dax;
    }
    J->dy2[tid] = dy2;
    J->inter[tid] = inter;
    if (le != 0u) atomic_fetch_or_explicit(&J->err, le, memory_order_relaxed);
}

static bm_status solve_one_pdlp_cpu(
    const bm_lp_pdlp_desc *desc, const uint32_t *a_rp, const uint32_t *a_ci,
    const float *a_v, const uint32_t *at_rp, const uint32_t *at_ci,
    const float *at_v, const float *c, const float *l_c, const float *u_c,
    const float *l_x, const float *u_x, float *x_io, float *y_io,
    double spec_norm, uint32_t inner_threads, bm_lp_pdlp_info *out_info)
{
    const uint32_t m = desc->m, n = desc->n;
    const uint32_t max_iters = desc->max_iters > 0u ? desc->max_iters : 500u;
    const uint32_t check_iv =
        desc->check_interval > 0u ? desc->check_interval : 32u;
    const double tol_p =
        desc->tol_primal > 0.0f ? (double)desc->tol_primal : 1.0e-4;
    const double tol_d =
        desc->tol_dual > 0.0f ? (double)desc->tol_dual : 1.0e-4;
    const double tol_g = desc->tol_gap > 0.0f ? (double)desc->tol_gap : 1.0e-4;
    const int fixed_iters = (desc->flags & BM_LP_PDLP_FIXED_ITERS) != 0u;
    const int no_restart = (desc->flags & BM_LP_PDLP_NO_RESTART) != 0u;
    const int no_adapt = (desc->flags & BM_LP_PDLP_NO_ADAPT_STEP) != 0u;
    const int no_infeas = (desc->flags & BM_LP_PDLP_NO_INFEAS_CHECK) != 0u;

    // Workspace: 6*n + 6*m floats.
    const size_t ws_n = (size_t)6u * n + (size_t)6u * m;
    float *ws = (float *)calloc(ws_n, sizeof(float));
    if (ws == NULL) return BM_ERR_MEMORY;

    float *x_cur = ws;
    float *x_new = x_cur + n;
    float *x_avg = x_new + n;
    float *x_rst = x_avg + n;
    float *x_tmp = x_rst + n;
    float *aty_tmp = x_tmp + n;

    float *y_cur = aty_tmp + n;
    float *y_new = y_cur + m;
    float *y_avg = y_new + m;
    float *y_rst = y_avg + m;
    float *ax_cur = y_rst + m;
    float *ax_new = ax_cur + m;

    // Allocate ax_avg separately (length m) and y_tmp (length m).
    float *ws2 = (float *)calloc((size_t)2u * m, sizeof(float));
    if (ws2 == NULL) {
        free(ws);
        return BM_ERR_MEMORY;
    }
    float *ax_avg = ws2;
    float *y_tmp = ax_avg + m;

    double c_inf = 0.0, c_l2_sq = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        float xj = x_io[j];
        if (l_x != NULL && xj < l_x[j]) xj = l_x[j];
        if (u_x != NULL && xj > u_x[j]) xj = u_x[j];
        x_cur[j] = xj;
        x_rst[j] = xj;
        double ac = fabs((double)c[j]);
        if (ac > c_inf) c_inf = ac;
        c_l2_sq += (double)c[j] * (double)c[j];
    }
    double b_inf = 0.0, b_l2_sq = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        float yi = y_io != NULL ? y_io[i] : 0.0f;
        float li = l_c != NULL ? l_c[i] : -INFINITY;
        float ui = u_c != NULL ? u_c[i] : INFINITY;
        if (!isfinite(li) && yi > 0.0f) yi = 0.0f;
        if (!isfinite(ui) && yi < 0.0f) yi = 0.0f;
        y_cur[i] = yi;
        y_rst[i] = yi;
        double bref = 0.0;
        if (isfinite(li) && isfinite(ui)) {
            bref = fabs((double)li) > fabs((double)ui) ? (double)li
                                                       : (double)ui;
        } else if (isfinite(li)) {
            bref = (double)li;
        } else if (isfinite(ui)) {
            bref = (double)ui;
        }
        double ab = fabs(bref);
        if (ab > b_inf) b_inf = ab;
        b_l2_sq += bref * bref;
    }

    spmv_f32(m, a_rp, a_ci, a_v, x_cur, ax_cur, inner_threads);
    if (check_f32_finite_err(ax_cur, m) != 0u) {
        free(ws);
        return BM_ERR_NONFINITE;
    }

    double eta = desc->init_step > 0.0f
                     ? (double)desc->init_step
                     : clamp_f64(0.9 / spec_norm, 1.0e-6, 1.0e6);
    double omega = 1.0;
    if (desc->init_weight > 0.0f) {
        omega = (double)desc->init_weight;
    } else if (c_l2_sq > 1.0e-16 && b_l2_sq > 1.0e-16) {
        omega = clamp_f64(sqrt(c_l2_sq / b_l2_sq), 1.0e-2, 1.0e2);
    }

    double avg_w = 0.0;
    double kkt_at_rst = DBL_MAX;
    double kkt_prev = DBL_MAX;
    uint32_t steps_since_rst = 0u;
    uint32_t restarts = 0u;
    uint32_t iters_used = 0u;
    bm_lp_solve_status solve_st = BM_LP_STATUS_MAX_ITERS;
    pdlp_kkt_metrics best_m = {0};
    int have_best = 0;
    bm_status api_st = BM_OK;

    const uint32_t nth_n = resolve_threads(inner_threads, (uint64_t)n, 1024u);
    const uint32_t nth_m = resolve_threads(inner_threads, (uint64_t)m, 1024u);

    for (uint32_t it = 1u; it <= max_iters; it++) {
        iters_used = it;
        float tau = (float)(eta / omega);
        float sigma = (float)(eta * omega);

        // Primal step.
        pdlp_primal_job PJ;
        memset(&PJ, 0, sizeof PJ);
        PJ.at_rp = at_rp;
        PJ.at_ci = at_ci;
        PJ.at_v = at_v;
        PJ.c = c;
        PJ.l_x = l_x;
        PJ.u_x = u_x;
        PJ.x_cur = x_cur;
        PJ.y_cur = y_cur;
        PJ.x_new = x_new;
        PJ.n = n;
        PJ.tau = tau;
        atomic_init(&PJ.err, 0u);
        if (nth_n <= 1u) {
            pdlp_primal_worker(&PJ, 0u, 1u);
        } else {
            lp_pool_run(nth_n, pdlp_primal_worker, &PJ);
        }
        if (atomic_load_explicit(&PJ.err, memory_order_relaxed) != 0u) {
            api_st = BM_ERR_NONFINITE;
            break;
        }
        double dx2 = 0.0;
        for (uint32_t t = 0u; t < nth_n; t++) dx2 += PJ.dx2[t];

        // Dual step.
        pdlp_dual_job DJ;
        memset(&DJ, 0, sizeof DJ);
        DJ.a_rp = a_rp;
        DJ.a_ci = a_ci;
        DJ.a_v = a_v;
        DJ.l_c = l_c;
        DJ.u_c = u_c;
        DJ.x_new = x_new;
        DJ.y_cur = y_cur;
        DJ.ax_cur = ax_cur;
        DJ.y_new = y_new;
        DJ.ax_new = ax_new;
        DJ.m = m;
        DJ.sigma = sigma;
        atomic_init(&DJ.err, 0u);
        if (nth_m <= 1u) {
            pdlp_dual_worker(&DJ, 0u, 1u);
        } else {
            lp_pool_run(nth_m, pdlp_dual_worker, &DJ);
        }
        if (atomic_load_explicit(&DJ.err, memory_order_relaxed) != 0u) {
            api_st = BM_ERR_NONFINITE;
            break;
        }
        double dy2 = 0.0, inter = 0.0;
        for (uint32_t t = 0u; t < nth_m; t++) {
            dy2 += DJ.dy2[t];
            inter += DJ.inter[t];
        }

        double movement = 0.5 * omega * dx2 + (0.5 / omega) * dy2;
        double abs_inter = fabs(inter);
        double eta_bar =
            abs_inter > 1.0e-30 ? (movement / abs_inter) : 1.0e12;

        int accepted = 1;
        if (!no_adapt && eta > 0.99 * eta_bar && abs_inter > 1.0e-30) {
            accepted = 0;
            eta = clamp_f64(fmin(0.8 * eta_bar, 0.5 * eta), 1.0e-7, 1.0e6);
        }

        if (accepted) {
            // Swap cur <-> new.
            float *tx = x_cur;
            x_cur = x_new;
            x_new = tx;
            float *ty = y_cur;
            y_cur = y_new;
            y_new = ty;
            float *ta = ax_cur;
            ax_cur = ax_new;
            ax_new = ta;

            // Weighted running average (NEON FMA).
            float wf = (float)eta;
            float32x4_t vwf = vdupq_n_f32(wf);
            avg_w += eta;
            steps_since_rst++;
            uint32_t j = 0u;
            for (; j + 4u <= n; j += 4u) {
                vst1q_f32(x_avg + j,
                          vfmaq_f32(vld1q_f32(x_avg + j), vwf,
                                    vld1q_f32(x_cur + j)));
            }
            for (; j < n; j++) x_avg[j] += wf * x_cur[j];
            uint32_t i = 0u;
            for (; i + 4u <= m; i += 4u) {
                vst1q_f32(y_avg + i,
                          vfmaq_f32(vld1q_f32(y_avg + i), vwf,
                                    vld1q_f32(y_cur + i)));
                vst1q_f32(ax_avg + i,
                          vfmaq_f32(vld1q_f32(ax_avg + i), vwf,
                                    vld1q_f32(ax_cur + i)));
            }
            for (; i < m; i++) {
                y_avg[i] += wf * y_cur[i];
                ax_avg[i] += wf * ax_cur[i];
            }

            if (!no_adapt) {
                double grow = eta * (1.0 + 0.35 / sqrt((double)it));
                double next_eta = fmin(0.95 * eta_bar, grow);
                eta = clamp_f64(next_eta, 1.0e-7, 1.0e6);
            }
        }

        const int is_check = (it % check_iv == 0u) || (it == max_iters);
        if (!is_check) continue;

        pdlp_kkt_metrics m_cur, m_avg;
        eval_pdlp_kkt(m, n, at_rp, at_ci, at_v, c, l_c, u_c, l_x, u_x, x_cur,
                      y_cur, ax_cur, aty_tmp, b_inf, c_inf, inner_threads,
                      &m_cur);
        int use_avg = 0;
        if (avg_w > 0.0) {
            float inv_w = (float)(1.0 / avg_w);
            for (uint32_t j = 0u; j < n; j++) x_tmp[j] = x_avg[j] * inv_w;
            for (uint32_t i = 0u; i < m; i++) {
                y_tmp[i] = y_avg[i] * inv_w;
                ax_new[i] = ax_avg[i] * inv_w;
            }
            eval_pdlp_kkt(m, n, at_rp, at_ci, at_v, c, l_c, u_c, l_x, u_x,
                          x_tmp, y_tmp, ax_new, aty_tmp, b_inf, c_inf,
                          inner_threads, &m_avg);
            if (m_avg.score < m_cur.score) use_avg = 1;
        }
        pdlp_kkt_metrics cand = use_avg ? m_avg : m_cur;
        best_m = cand;
        have_best = 1;

        if (!isfinite(cand.score) || !isfinite(cand.primal_obj) ||
            !isfinite(cand.dual_obj)) {
            solve_st = BM_LP_STATUS_NUMERICAL;
            api_st = BM_ERR_NONFINITE;
            break;
        }

        if (cand.rel_p <= tol_p && cand.rel_d <= tol_d &&
            cand.rel_gap <= tol_g) {
            if (use_avg) {
                memcpy(x_cur, x_tmp, (size_t)n * sizeof(float));
                memcpy(y_cur, y_tmp, (size_t)m * sizeof(float));
                memcpy(ax_cur, ax_new, (size_t)m * sizeof(float));
            }
            solve_st = BM_LP_STATUS_OPTIMAL;
            if (!fixed_iters) break;
        }

        if (!no_infeas && solve_st != BM_LP_STATUS_OPTIMAL &&
            it >= 2u * check_iv) {
            for (uint32_t i = 0u; i < m; i++) y_tmp[i] = y_cur[i] - y_rst[i];
            if (check_pdlp_primal_infeas(m, n, at_rp, at_ci, at_v, l_c, u_c,
                                         l_x, u_x, y_tmp, ax_new, aty_tmp,
                                         inner_threads) ||
                check_pdlp_primal_infeas(m, n, at_rp, at_ci, at_v, l_c, u_c,
                                         l_x, u_x, y_cur, ax_new, aty_tmp,
                                         inner_threads)) {
                solve_st = BM_LP_STATUS_PRIMAL_INFEASIBLE;
                if (!fixed_iters) break;
            }
            for (uint32_t j = 0u; j < n; j++) x_tmp[j] = x_cur[j] - x_rst[j];
            if (check_pdlp_dual_infeas(m, n, a_rp, a_ci, a_v, c, l_c, u_c, l_x,
                                       u_x, x_tmp, aty_tmp, ax_new,
                                       inner_threads) ||
                check_pdlp_dual_infeas(m, n, a_rp, a_ci, a_v, c, l_c, u_c, l_x,
                                       u_x, x_cur, aty_tmp, ax_new,
                                       inner_threads)) {
                solve_st = BM_LP_STATUS_DUAL_INFEASIBLE;
                if (!fixed_iters) break;
            }
        }

        if (!no_restart && it < max_iters &&
            solve_st == BM_LP_STATUS_MAX_ITERS) {
            if (kkt_at_rst == DBL_MAX) {
                kkt_at_rst = cand.score;
                kkt_prev = cand.score;
            } else {
                uint32_t art = (uint32_t)(0.36 * (double)it);
                if (art < 64u) art = 64u;
                int do_rst = (cand.score <= 0.2 * kkt_at_rst) ||
                             (cand.score <= 0.8 * kkt_at_rst &&
                              cand.score > kkt_prev) ||
                             (steps_since_rst >= art);
                if (do_rst) {
                    if (use_avg && avg_w > 0.0) {
                        float inv_w = (float)(1.0 / avg_w);
                        for (uint32_t j = 0u; j < n; j++) {
                            x_cur[j] = x_avg[j] * inv_w;
                        }
                        for (uint32_t i = 0u; i < m; i++) {
                            y_cur[i] = y_avg[i] * inv_w;
                            ax_cur[i] = ax_avg[i] * inv_w;
                        }
                    }
                    double dx_r2 = 0.0, dy_r2 = 0.0;
                    for (uint32_t j = 0u; j < n; j++) {
                        double d = (double)x_cur[j] - (double)x_rst[j];
                        dx_r2 += d * d;
                        x_rst[j] = x_cur[j];
                        x_avg[j] = 0.0f;
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        double d = (double)y_cur[i] - (double)y_rst[i];
                        dy_r2 += d * d;
                        y_rst[i] = y_cur[i];
                        y_avg[i] = 0.0f;
                        ax_avg[i] = 0.0f;
                    }
                    double dx_r = sqrt(dx_r2), dy_r = sqrt(dy_r2);
                    if (dx_r > 1.0e-10 && dy_r > 1.0e-10) {
                        double lw = 0.8 * log(omega) + 0.2 * log(dy_r / dx_r);
                        omega = clamp_f64(exp(lw), 1.0e-4, 1.0e4);
                    }
                    avg_w = 0.0;
                    steps_since_rst = 0u;
                    kkt_at_rst = cand.score;
                    restarts++;
                }
                kkt_prev = cand.score;
            }
        }
    }

    if (api_st == BM_OK) {
        memcpy(x_io, x_cur, (size_t)n * sizeof(float));
        if (y_io != NULL) memcpy(y_io, y_cur, (size_t)m * sizeof(float));
        if (out_info != NULL) {
            out_info->status = solve_st;
            out_info->iterations = iters_used;
            out_info->converged_count =
                (solve_st == BM_LP_STATUS_OPTIMAL) ? 1u : 0u;
            out_info->restarts = restarts;
            out_info->primal_obj = have_best ? best_m.primal_obj : 0.0;
            out_info->dual_obj = have_best ? best_m.dual_obj : 0.0;
            out_info->primal_res = have_best ? best_m.rel_p : 0.0;
            out_info->dual_res = have_best ? best_m.rel_d : 0.0;
            out_info->rel_gap = have_best ? best_m.rel_gap : 0.0;
            out_info->gpu_ns = 0.0;
        }
    }
    free(ws2);
    free(ws);
    return api_st;
}

typedef struct pdlp_batch_job {
    const bm_lp_pdlp_desc *desc;
    const uint32_t *a_rp, *a_ci, *at_rp, *at_ci;
    const float *a_v, *at_v, *c, *l_c, *u_c, *l_x, *u_x;
    float *x_io, *y_io;
    uint32_t b_start, b_end;
    double spec_norm;
    _Atomic uint32_t err;
    _Atomic int oom;
    bm_lp_pdlp_info infos[BM_SME_MAX_THREADS];
    int has_info[BM_SME_MAX_THREADS];
} pdlp_batch_job;

static void merge_pdlp_info(bm_lp_pdlp_info *dst, const bm_lp_pdlp_info *src,
                            int is_first)
{
    if (is_first) {
        *dst = *src;
        return;
    }
    if (src->iterations > dst->iterations) dst->iterations = src->iterations;
    dst->converged_count += src->converged_count;
    dst->restarts += src->restarts;
    if (src->primal_res > dst->primal_res) dst->primal_res = src->primal_res;
    if (src->dual_res > dst->dual_res) dst->dual_res = src->dual_res;
    if (src->rel_gap > dst->rel_gap) dst->rel_gap = src->rel_gap;
    if (src->status != BM_LP_STATUS_OPTIMAL &&
        dst->status == BM_LP_STATUS_OPTIMAL) {
        dst->status = src->status;
    }
}

static void pdlp_batch_worker(void *arg, uint32_t tid, uint32_t nth)
{
    pdlp_batch_job *J = (pdlp_batch_job *)arg;
    const uint32_t total = J->b_end - J->b_start;
    const uint32_t b0 =
        J->b_start + (uint32_t)(((uint64_t)total * tid) / nth);
    const uint32_t b1 =
        J->b_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / nth);
    const size_t n = J->desc->n, m = J->desc->m;
    bm_lp_pdlp_info acc;
    memset(&acc, 0, sizeof acc);
    int first = 1;

    for (uint32_t b = b0; b < b1; b++) {
        const float *cb = J->c + (size_t)b * n;
        const float *lcb = J->l_c ? J->l_c + (size_t)b * m : NULL;
        const float *ucb = J->u_c ? J->u_c + (size_t)b * m : NULL;
        const float *lxb = J->l_x ? J->l_x + (size_t)b * n : NULL;
        const float *uxb = J->u_x ? J->u_x + (size_t)b * n : NULL;
        float *xb = J->x_io + (size_t)b * n;
        float *yb = J->y_io ? J->y_io + (size_t)b * m : NULL;

        uint32_t be = check_f32_finite_err(cb, n) |
                      check_f32_finite_err(xb, n) |
                      (yb ? check_f32_finite_err(yb, m) : 0u) |
                      check_bounds_err(lcb, ucb, m) |
                      check_bounds_err(lxb, uxb, n);
        if (be != 0u) {
            atomic_fetch_or_explicit(&J->err, be, memory_order_relaxed);
            if ((be & LP_ERR_NF) != 0u) return;
            continue;
        }
        bm_lp_pdlp_info bi;
        bm_status st = solve_one_pdlp_cpu(
            J->desc, J->a_rp, J->a_ci, J->a_v, J->at_rp, J->at_ci, J->at_v, cb,
            lcb, ucb, lxb, uxb, xb, yb, J->spec_norm, 1u, &bi);
        if (st == BM_ERR_MEMORY) {
            atomic_store_explicit(&J->oom, 1, memory_order_relaxed);
            return;
        }
        if (st != BM_OK) {
            atomic_fetch_or_explicit(
                &J->err, st == BM_ERR_NONFINITE ? LP_ERR_NF : LP_ERR_RANGE,
                memory_order_relaxed);
            if (st == BM_ERR_NONFINITE) return;
            continue;
        }
        merge_pdlp_info(&acc, &bi, first);
        first = 0;
    }
    J->infos[tid] = acc;
    J->has_info[tid] = !first;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_lp_pdlp_batch_range_f32(
    const bm_lp_pdlp_desc *desc, const uint32_t *a_row_ptr,
    const uint32_t *a_col_idx, const float *a_val, const uint32_t *at_row_ptr,
    const uint32_t *at_col_idx, const float *at_val, const float *c,
    const float *l_c, const float *u_c, const float *l_x, const float *u_x,
    float *x_io, float *y_io, uint32_t b_start, uint32_t b_end,
    uint32_t threads, int validate_shared, bm_lp_pdlp_info *info_out)
{
    if (b_start >= b_end) {
        if (info_out != NULL) memset(info_out, 0, sizeof *info_out);
        return BM_OK;
    }
    uint32_t pre_err = 0u;
    if (validate_shared) {
        pre_err |= check_csr_err(desc->m, desc->n, desc->nnz, a_row_ptr,
                                 a_col_idx, a_val);
        if (at_row_ptr != NULL) {
            pre_err |= check_csr_err(desc->n, desc->m, desc->nnz, at_row_ptr,
                                     at_col_idx, at_val);
        }
    }
    // Validate per-slice buffers up front with strict NONFINITE > RANGE.
    const size_t n = desc->n, m = desc->m;
    const size_t slice_n = (size_t)(b_end - b_start) * n;
    const size_t slice_m = (size_t)(b_end - b_start) * m;
    const size_t off_n = (size_t)b_start * n;
    const size_t off_m = (size_t)b_start * m;
    pre_err |= check_f32_finite_err(c + off_n, slice_n);
    pre_err |= check_f32_finite_err(x_io + off_n, slice_n);
    if (y_io != NULL) pre_err |= check_f32_finite_err(y_io + off_m, slice_m);
    pre_err |= check_bounds_err(l_c ? l_c + off_m : NULL,
                                u_c ? u_c + off_m : NULL, slice_m);
    pre_err |= check_bounds_err(l_x ? l_x + off_n : NULL,
                                u_x ? u_x + off_n : NULL, slice_n);
    if (pre_err != 0u) return err_to_status(pre_err);

    // Build internal CSC transpose if caller did not provide at_*.
    uint32_t *own_rp = NULL, *own_ci = NULL;
    float *own_v = NULL;
    const uint32_t *arp = at_row_ptr, *aci = at_col_idx;
    const float *av = at_val;
    if (arp == NULL) {
        own_rp = (uint32_t *)malloc((size_t)(desc->n + 1u) * sizeof(uint32_t));
        own_ci = (uint32_t *)malloc((desc->nnz > 0u ? (size_t)desc->nnz : 1u) *
                                    sizeof(uint32_t));
        own_v = (float *)malloc((desc->nnz > 0u ? (size_t)desc->nnz : 1u) *
                                sizeof(float));
        if (own_rp == NULL || own_ci == NULL || own_v == NULL) {
            free(own_rp);
            free(own_ci);
            free(own_v);
            return BM_ERR_MEMORY;
        }
        bm_status tst = bm_lp_csr_transpose_f32(
            desc->m, desc->n, desc->nnz, a_row_ptr, a_col_idx, a_val, own_rp,
            own_ci, own_v);
        if (tst != BM_OK) {
            free(own_rp);
            free(own_ci);
            free(own_v);
            return tst;
        }
        arp = own_rp;
        aci = own_ci;
        av = own_v;
    }

    float *u_tmp = (float *)malloc((size_t)desc->m * sizeof(float));
    float *v_tmp = (float *)malloc((size_t)desc->n * sizeof(float));
    if (u_tmp == NULL || v_tmp == NULL) {
        free(u_tmp);
        free(v_tmp);
        free(own_rp);
        free(own_ci);
        free(own_v);
        return BM_ERR_MEMORY;
    }
    double spec = estimate_spectral_norm_f32(
        desc->m, desc->n, desc->nnz, a_row_ptr, a_col_idx, a_val, arp, aci, av,
        u_tmp, v_tmp, threads);
    free(u_tmp);
    free(v_tmp);

    bm_status st = BM_OK;
    if (b_end - b_start == 1u) {
        st = solve_one_pdlp_cpu(
            desc, a_row_ptr, a_col_idx, a_val, arp, aci, av, c + off_n,
            l_c ? l_c + off_m : NULL, u_c ? u_c + off_m : NULL,
            l_x ? l_x + off_n : NULL, u_x ? u_x + off_n : NULL, x_io + off_n,
            y_io ? y_io + off_m : NULL, spec, threads, info_out);
    } else {
        pdlp_batch_job J;
        memset(&J, 0, sizeof J);
        J.desc = desc;
        J.a_rp = a_row_ptr;
        J.a_ci = a_col_idx;
        J.a_v = a_val;
        J.at_rp = arp;
        J.at_ci = aci;
        J.at_v = av;
        J.c = c;
        J.l_c = l_c;
        J.u_c = u_c;
        J.l_x = l_x;
        J.u_x = u_x;
        J.x_io = x_io;
        J.y_io = y_io;
        J.b_start = b_start;
        J.b_end = b_end;
        J.spec_norm = spec;
        atomic_init(&J.err, 0u);
        atomic_init(&J.oom, 0);
        uint32_t nth =
            resolve_threads(threads, (uint64_t)(b_end - b_start), 1u);
        if (nth <= 1u) {
            pdlp_batch_worker(&J, 0u, 1u);
        } else {
            lp_pool_run(nth, pdlp_batch_worker, &J);
        }
        uint32_t je = atomic_load_explicit(&J.err, memory_order_relaxed);
        if (je != 0u) {
            st = err_to_status(je);
        } else if (atomic_load_explicit(&J.oom, memory_order_relaxed) != 0) {
            st = BM_ERR_MEMORY;
        } else if (info_out != NULL) {
            bm_lp_pdlp_info acc;
            memset(&acc, 0, sizeof acc);
            int first = 1;
            for (uint32_t t = 0u; t < nth; t++) {
                if (J.has_info[t]) {
                    merge_pdlp_info(&acc, &J.infos[t], first);
                    first = 0;
                }
            }
            *info_out = acc;
        }
    }

    free(own_rp);
    free(own_ci);
    free(own_v);
    return st;
}

bm_status bm_cpu_lp_pdlp_f32(const bm_lp_pdlp_desc *desc,
                             const uint32_t *a_row_ptr,
                             const uint32_t *a_col_idx, const float *a_val,
                             const uint32_t *at_row_ptr,
                             const uint32_t *at_col_idx, const float *at_val,
                             const float *c, const float *l_c, const float *u_c,
                             const float *l_x, const float *u_x, float *x_io,
                             float *y_io, const bm_lp_params *params,
                             bm_lp_pdlp_info *info)
{
    bm_status st = bm_lp_pdlp_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_lp_params_check(params);
    if (st != BM_OK) return st;
    if (a_row_ptr == NULL || c == NULL || x_io == NULL) return BM_ERR_ARG;
    if (desc->nnz > 0u && (a_col_idx == NULL || a_val == NULL)) {
        return BM_ERR_ARG;
    }
    int has_at = (at_row_ptr != NULL);
    if (desc->nnz > 0u) {
        if ((at_row_ptr != NULL) != (at_col_idx != NULL) ||
            (at_row_ptr != NULL) != (at_val != NULL)) {
            return BM_ERR_ARG;
        }
    } else if (!has_at && (at_col_idx != NULL || at_val != NULL)) {
        return BM_ERR_ARG;
    }

    const size_t bn = (size_t)desc->n_batch * desc->n;
    const size_t bm = (size_t)desc->n_batch * desc->m;
    ptr_range outs[2] = {
        {x_io, bn * sizeof(float)},
        {y_io, y_io ? bm * sizeof(float) : 0u},
    };
    ptr_range ins[11] = {
        {a_row_ptr, (size_t)(desc->m + 1u) * sizeof(uint32_t)},
        {a_col_idx, (size_t)desc->nnz * sizeof(uint32_t)},
        {a_val, (size_t)desc->nnz * sizeof(float)},
        {at_row_ptr,
         at_row_ptr ? (size_t)(desc->n + 1u) * sizeof(uint32_t) : 0u},
        {at_col_idx, at_col_idx ? (size_t)desc->nnz * sizeof(uint32_t) : 0u},
        {at_val, at_val ? (size_t)desc->nnz * sizeof(float) : 0u},
        {c, bn * sizeof(float)},
        {l_c, l_c ? bm * sizeof(float) : 0u},
        {u_c, u_c ? bm * sizeof(float) : 0u},
        {l_x, l_x ? bn * sizeof(float) : 0u},
        {u_x, u_x ? bn * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 2u, ins, 11u)) return BM_ERR_ARG;

    return bm_cpu_lp_pdlp_batch_range_f32(
        desc, a_row_ptr, a_col_idx, a_val, at_row_ptr, at_col_idx, at_val, c,
        l_c, u_c, l_x, u_x, x_io, y_io, 0u, desc->n_batch,
        params ? params->threads : 0u, 1, info);
}

// ---------------------------------------------------------------------------
// 3. Matrix-Free Sparse Convex QP ADMM Solver (CPU NEON)
// ---------------------------------------------------------------------------

typedef struct qp_mv_job {
    const uint32_t *p_rp, *p_ci, *at_rp, *at_ci;
    const float *p_v, *at_v, *p_vec, *ap_vec;
    float *w_out;
    uint32_t n;
    int has_a;
    float sigma, rho;
    _Atomic uint32_t err;
    double pq[BM_SME_MAX_THREADS];
} qp_mv_job;

static void qp_mv_worker(void *arg, uint32_t tid, uint32_t nth)
{
    qp_mv_job *J = (qp_mv_job *)arg;
    const uint32_t j0 = (uint32_t)(((uint64_t)J->n * tid) / nth);
    const uint32_t j1 = (uint32_t)(((uint64_t)J->n * (tid + 1u)) / nth);
    double pq = 0.0;
    uint32_t le = 0u;
    for (uint32_t j = j0; j < j1; j++) {
        double pp = 0.0;
        for (uint32_t p = J->p_rp[j], pe = J->p_rp[j + 1u]; p < pe; p++) {
            pp += (double)J->p_v[p] * (double)J->p_vec[J->p_ci[p]];
        }
        double atap = 0.0;
        if (J->has_a) {
            for (uint32_t p = J->at_rp[j], pe = J->at_rp[j + 1u]; p < pe;
                 p++) {
                atap += (double)J->at_v[p] * (double)J->ap_vec[J->at_ci[p]];
            }
        }
        float pj = J->p_vec[j];
        float wj = (float)(pp + (double)J->sigma * (double)pj +
                           (double)J->rho * atap);
        if (!isfinite(wj)) {
            le |= LP_ERR_NF;
            break;
        }
        J->w_out[j] = wj;
        pq += (double)pj * (double)wj;
    }
    J->pq[tid] = pq;
    if (le != 0u) atomic_fetch_or_explicit(&J->err, le, memory_order_relaxed);
}

static bm_status solve_one_qp_cpu(
    const bm_lp_qp_desc *desc, const uint32_t *p_rp, const uint32_t *p_ci,
    const float *p_v, const uint32_t *a_rp, const uint32_t *a_ci,
    const float *a_v, const uint32_t *at_rp, const uint32_t *at_ci,
    const float *at_v, const float *diag_p, const float *diag_aa,
    const float *q, const float *l, const float *u, float *x_io, float *z_io,
    float *y_io, uint32_t inner_threads, bm_lp_qp_info *out_info)
{
    const uint32_t n = desc->n, m = desc->m;
    const uint32_t max_iters = desc->max_iters > 0u ? desc->max_iters : 200u;
    const uint32_t cg_max = desc->cg_max_iters > 0u ? desc->cg_max_iters : 20u;
    const uint32_t check_iv =
        desc->check_interval > 0u ? desc->check_interval : 20u;
    const int fixed_iters = (desc->flags & BM_LP_QP_FIXED_ITERS) != 0u;
    const int no_adapt_rho = (desc->flags & BM_LP_QP_NO_ADAPT_RHO) != 0u;
    double rho = desc->rho > 0.0f ? (double)desc->rho : 0.1;
    const float sigma = desc->sigma > 0.0f ? desc->sigma : 1.0e-6f;
    const float alpha = desc->alpha > 0.0f ? desc->alpha : 1.6f;
    const double eps_abs = desc->eps_abs > 0.0f ? (double)desc->eps_abs : 1.0e-4;
    const double eps_rel = desc->eps_rel > 0.0f ? (double)desc->eps_rel : 1.0e-4;

    const size_t ws_n = (size_t)8u * n + (size_t)6u * (m > 0u ? m : 1u);
    float *ws = (float *)calloc(ws_n, sizeof(float));
    if (ws == NULL) return BM_ERR_MEMORY;

    float *x = ws;
    float *xt = x + n;
    float *r = xt + n;
    float *zcg = r + n;
    float *pcg = zcg + n;
    float *wcg = pcg + n;
    float *minv = wcg + n;
    float *px = minv + n;

    float *z = px + n;
    float *y = z + (m > 0u ? m : 1u);
    float *ax = y + (m > 0u ? m : 1u);
    float *az = ax + (m > 0u ? m : 1u);
    float *ap = az + (m > 0u ? m : 1u);
    float *rhs_m = ap + (m > 0u ? m : 1u);

    memcpy(x, x_io, (size_t)n * sizeof(float));
    if (m > 0u) {
        if (z_io != NULL) {
            memcpy(z, z_io, (size_t)m * sizeof(float));
        } else {
            spmv_f32(m, a_rp, a_ci, a_v, x, z, inner_threads);
            for (uint32_t i = 0u; i < m; i++) {
                if (!isfinite(z[i])) {
                    free(ws);
                    return BM_ERR_NONFINITE;
                }
                float li = l != NULL ? l[i] : -INFINITY;
                float ui = u != NULL ? u[i] : INFINITY;
                if (z[i] < li) z[i] = li;
                if (z[i] > ui) z[i] = ui;
            }
        }
        if (y_io != NULL) memcpy(y, y_io, (size_t)m * sizeof(float));
    }

    double q_inf = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        double aq = fabs((double)q[j]);
        if (aq > q_inf) q_inf = aq;
    }

    const uint32_t nth_n = resolve_threads(inner_threads, (uint64_t)n, 1024u);
    uint32_t total_cg = 0u;
    uint32_t iters_used = 0u;
    bm_lp_solve_status solve_st = BM_LP_STATUS_MAX_ITERS;
    double last_obj = 0.0, last_rp = 0.0, last_rd = 0.0, last_cs = 0.0;
    double cur_kkt = 1.0;
    bm_status api_st = BM_OK;

    for (uint32_t it = 1u; it <= max_iters; it++) {
        iters_used = it;
        const float rhof = (float)rho;
        const float inv_rho = (float)(1.0 / rho);

        // Update exact Jacobi preconditioner for P + sigma*I + rho*A^T A.
        for (uint32_t j = 0u; j < n; j++) {
            float dj = diag_p[j] + sigma + (m > 0u ? rhof * diag_aa[j] : 0.0f);
            if (dj < 1.0e-8f) dj = 1.0e-8f;
            minv[j] = 1.0f / dj;
        }

        // Warm-started inner Jacobi-PCG starting at xt = x:
        // r0 = -(P*x + q + A^T(y + rho*(A*x - z)))
        spmv_f32(n, p_rp, p_ci, p_v, x, px, inner_threads);
        if (m > 0u) {
            spmv_f32(m, a_rp, a_ci, a_v, x, ax, inner_threads);
            for (uint32_t i = 0u; i < m; i++) {
                rhs_m[i] = y[i] + rhof * (ax[i] - z[i]);
            }
            spmv_f32(n, at_rp, at_ci, at_v, rhs_m, wcg, inner_threads);
        }

        double rz = 0.0, r_inf = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            xt[j] = x[j];
            float rj = -(px[j] + q[j] + (m > 0u ? wcg[j] : 0.0f));
            if (!isfinite(rj)) {
                api_st = BM_ERR_NONFINITE;
                break;
            }
            r[j] = rj;
            float zj = minv[j] * rj;
            zcg[j] = zj;
            pcg[j] = zj;
            rz += (double)rj * (double)zj;
            double ar = fabs((double)rj);
            if (ar > r_inf) r_inf = ar;
        }
        if (api_st != BM_OK) break;

        double cg_tol = desc->cg_tol > 0.0f
                            ? (double)desc->cg_tol
                            : clamp_f64(0.15 * cur_kkt, 1.0e-6, 1.0e-2);
        double cg_thresh = cg_tol * (1.0 + q_inf);
        if (r_inf > cg_thresh && rz > 1.0e-30) {
            for (uint32_t k = 0u; k < cg_max; k++) {
                total_cg++;
                if (m > 0u) {
                    spmv_f32(m, a_rp, a_ci, a_v, pcg, ap, inner_threads);
                }
                qp_mv_job MJ;
                memset(&MJ, 0, sizeof MJ);
                MJ.p_rp = p_rp;
                MJ.p_ci = p_ci;
                MJ.p_v = p_v;
                MJ.at_rp = at_rp;
                MJ.at_ci = at_ci;
                MJ.at_v = at_v;
                MJ.p_vec = pcg;
                MJ.ap_vec = ap;
                MJ.w_out = wcg;
                MJ.n = n;
                MJ.has_a = m > 0u;
                MJ.sigma = sigma;
                MJ.rho = rhof;
                atomic_init(&MJ.err, 0u);
                if (nth_n <= 1u) {
                    qp_mv_worker(&MJ, 0u, 1u);
                } else {
                    lp_pool_run(nth_n, qp_mv_worker, &MJ);
                }
                if (atomic_load_explicit(&MJ.err, memory_order_relaxed) != 0u) {
                    api_st = BM_ERR_NONFINITE;
                    break;
                }
                double pq = 0.0;
                for (uint32_t t = 0u; t < nth_n; t++) pq += MJ.pq[t];
                if (!isfinite(pq) || pq <= 1.0e-30) {
                    if (!isfinite(pq)) api_st = BM_ERR_NONFINITE;
                    break;
                }
                float acg = (float)(rz / pq);
                double rz_new = 0.0, rn_inf = 0.0;
                for (uint32_t j = 0u; j < n; j++) {
                    float xj = xt[j] + acg * pcg[j];
                    float rj = r[j] - acg * wcg[j];
                    if (!isfinite(xj) || !isfinite(rj)) {
                        api_st = BM_ERR_NONFINITE;
                        break;
                    }
                    xt[j] = xj;
                    r[j] = rj;
                    float zj = minv[j] * rj;
                    zcg[j] = zj;
                    rz_new += (double)rj * (double)zj;
                    double ar = fabs((double)rj);
                    if (ar > rn_inf) rn_inf = ar;
                }
                if (api_st != BM_OK) break;
                if (rn_inf <= cg_thresh || rz_new <= 1.0e-30) break;
                float bcg = (float)(rz_new / rz);
                for (uint32_t j = 0u; j < n; j++) {
                    pcg[j] = zcg[j] + bcg * pcg[j];
                }
                rz = rz_new;
            }
        }
        if (api_st != BM_OK) break;

        // Over-relaxed ADMM updates.
        if (m == 0u) {
            memcpy(x, xt, (size_t)n * sizeof(float));
        } else {
            spmv_f32(m, a_rp, a_ci, a_v, xt, az, inner_threads);
            const float oma = 1.0f - alpha;
            for (uint32_t j = 0u; j < n; j++) {
                float xn = alpha * xt[j] + oma * x[j];
                if (!isfinite(xn)) {
                    api_st = BM_ERR_NONFINITE;
                    break;
                }
                x[j] = xn;
            }
            if (api_st != BM_OK) break;
            for (uint32_t i = 0u; i < m; i++) {
                float zhat = alpha * az[i] + oma * z[i];
                float zn = zhat + inv_rho * y[i];
                float li = l != NULL ? l[i] : -INFINITY;
                float ui = u != NULL ? u[i] : INFINITY;
                if (zn < li) zn = li;
                if (zn > ui) zn = ui;
                float yn = y[i] + rhof * (zhat - zn);
                if (!isfinite(zn) || !isfinite(yn)) {
                    api_st = BM_ERR_NONFINITE;
                    break;
                }
                z[i] = zn;
                y[i] = yn;
            }
            if (api_st != BM_OK) break;
        }

        const int is_check = (it % check_iv == 0u) || (it == max_iters) ||
                             (m == 0u && !fixed_iters);
        if (!is_check) continue;

        // Exact KKT stationarity & primal residual evaluation.
        spmv_f32(n, p_rp, p_ci, p_v, x, px, inner_threads);
        double rp_inf = 0.0, ax_inf = 0.0, z_inf = 0.0;
        double y_ax = 0.0, y_z = 0.0;
        if (m > 0u) {
            spmv_f32(m, a_rp, a_ci, a_v, x, ax, inner_threads);
            spmv_f32(n, at_rp, at_ci, at_v, y, wcg, inner_threads);
            for (uint32_t i = 0u; i < m; i++) {
                double axi = (double)ax[i], zi = (double)z[i], yi = (double)y[i];
                double rpi = fabs(axi - zi);
                if (rpi > rp_inf) rp_inf = rpi;
                if (fabs(axi) > ax_inf) ax_inf = fabs(axi);
                if (fabs(zi) > z_inf) z_inf = fabs(zi);
                y_ax += yi * axi;
                y_z += yi * zi;
            }
        }
        double rd_inf = 0.0, px_inf = 0.0, aty_inf = 0.0, obj = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            double pxj = (double)px[j];
            double atyj = m > 0u ? (double)wcg[j] : 0.0;
            double rdj = fabs(pxj + (double)q[j] + atyj);
            if (rdj > rd_inf) rd_inf = rdj;
            if (fabs(pxj) > px_inf) px_inf = fabs(pxj);
            if (fabs(atyj) > aty_inf) aty_inf = fabs(atyj);
            obj += 0.5 * (double)x[j] * pxj + (double)q[j] * (double)x[j];
        }

        double p_scale = ax_inf > z_inf ? ax_inf : z_inf;
        double d_scale = px_inf > aty_inf ? px_inf : aty_inf;
        if (q_inf > d_scale) d_scale = q_inf;
        double eps_p = eps_abs + eps_rel * p_scale;
        double eps_d = eps_abs + eps_rel * d_scale;

        last_obj = obj;
        last_rp = rp_inf;
        last_rd = rd_inf;
        last_cs = fabs(y_ax - y_z) / (1.0 + fabs(y_ax) + fabs(y_z));
        double rel_p_n = rp_inf / (p_scale > 1.0e-8 ? p_scale : 1.0);
        double rel_d_n = rd_inf / (d_scale > 1.0e-8 ? d_scale : 1.0);
        cur_kkt = rel_p_n > rel_d_n ? rel_p_n : rel_d_n;

        if (!isfinite(rp_inf) || !isfinite(rd_inf) || !isfinite(obj)) {
            solve_st = BM_LP_STATUS_NUMERICAL;
            api_st = BM_ERR_NONFINITE;
            break;
        }
        if (rp_inf <= eps_p && rd_inf <= eps_d) {
            solve_st = BM_LP_STATUS_OPTIMAL;
            if (!fixed_iters) break;
        }

        // OSQP adaptive rho update.
        if (m > 0u && !no_adapt_rho && it < max_iters && rel_d_n > 1.0e-12 &&
            rel_p_n > 1.0e-12) {
            double rho_new =
                clamp_f64(rho * sqrt(rel_p_n / rel_d_n), 1.0e-6, 1.0e6);
            if (rho_new > 2.0 * rho || rho_new < 0.5 * rho) {
                rho = rho_new;
            }
        }
    }

    if (api_st == BM_OK) {
        memcpy(x_io, x, (size_t)n * sizeof(float));
        if (m > 0u) {
            if (z_io != NULL) memcpy(z_io, z, (size_t)m * sizeof(float));
            if (y_io != NULL) memcpy(y_io, y, (size_t)m * sizeof(float));
        }
        if (out_info != NULL) {
            out_info->status = solve_st;
            out_info->iterations = iters_used;
            out_info->cg_iters_total = total_cg;
            out_info->converged_count =
                (solve_st == BM_LP_STATUS_OPTIMAL) ? 1u : 0u;
            out_info->objective = last_obj;
            out_info->primal_res = last_rp;
            out_info->dual_res = last_rd;
            out_info->comp_slack = last_cs;
            out_info->gpu_ns = 0.0;
        }
    }
    free(ws);
    return api_st;
}

typedef struct qp_batch_job {
    const bm_lp_qp_desc *desc;
    const uint32_t *p_rp, *p_ci, *a_rp, *a_ci, *at_rp, *at_ci;
    const float *p_v, *a_v, *at_v, *diag_p, *diag_aa, *q, *l, *u;
    float *x_io, *z_io, *y_io;
    uint32_t b_start, b_end;
    _Atomic uint32_t err;
    _Atomic int oom;
    bm_lp_qp_info infos[BM_SME_MAX_THREADS];
    int has_info[BM_SME_MAX_THREADS];
} qp_batch_job;

static void merge_qp_info(bm_lp_qp_info *dst, const bm_lp_qp_info *src,
                          int is_first)
{
    if (is_first) {
        *dst = *src;
        return;
    }
    if (src->iterations > dst->iterations) dst->iterations = src->iterations;
    dst->cg_iters_total += src->cg_iters_total;
    dst->converged_count += src->converged_count;
    if (src->primal_res > dst->primal_res) dst->primal_res = src->primal_res;
    if (src->dual_res > dst->dual_res) dst->dual_res = src->dual_res;
    if (src->comp_slack > dst->comp_slack) dst->comp_slack = src->comp_slack;
    if (src->status != BM_LP_STATUS_OPTIMAL &&
        dst->status == BM_LP_STATUS_OPTIMAL) {
        dst->status = src->status;
    }
}

static void qp_batch_worker(void *arg, uint32_t tid, uint32_t nth)
{
    qp_batch_job *J = (qp_batch_job *)arg;
    const uint32_t total = J->b_end - J->b_start;
    const uint32_t b0 =
        J->b_start + (uint32_t)(((uint64_t)total * tid) / nth);
    const uint32_t b1 =
        J->b_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / nth);
    const size_t n = J->desc->n, m = J->desc->m;
    bm_lp_qp_info acc;
    memset(&acc, 0, sizeof acc);
    int first = 1;

    for (uint32_t b = b0; b < b1; b++) {
        const float *qb = J->q + (size_t)b * n;
        const float *lb = (m > 0u && J->l) ? J->l + (size_t)b * m : NULL;
        const float *ub = (m > 0u && J->u) ? J->u + (size_t)b * m : NULL;
        float *xb = J->x_io + (size_t)b * n;
        float *zb = (m > 0u && J->z_io) ? J->z_io + (size_t)b * m : NULL;
        float *yb = (m > 0u && J->y_io) ? J->y_io + (size_t)b * m : NULL;

        bm_lp_qp_info bi;
        bm_status st = solve_one_qp_cpu(
            J->desc, J->p_rp, J->p_ci, J->p_v, J->a_rp, J->a_ci, J->a_v,
            J->at_rp, J->at_ci, J->at_v, J->diag_p, J->diag_aa, qb, lb, ub, xb,
            zb, yb, 1u, &bi);
        if (st == BM_ERR_MEMORY) {
            atomic_store_explicit(&J->oom, 1, memory_order_relaxed);
            return;
        }
        if (st != BM_OK) {
            atomic_fetch_or_explicit(
                &J->err, st == BM_ERR_NONFINITE ? LP_ERR_NF : LP_ERR_RANGE,
                memory_order_relaxed);
            if (st == BM_ERR_NONFINITE) return;
            continue;
        }
        merge_qp_info(&acc, &bi, first);
        first = 0;
    }
    J->infos[tid] = acc;
    J->has_info[tid] = !first;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_lp_qp_batch_range_f32(
    const bm_lp_qp_desc *desc, const uint32_t *p_row_ptr,
    const uint32_t *p_col_idx, const float *p_val, const uint32_t *a_row_ptr,
    const uint32_t *a_col_idx, const float *a_val, const uint32_t *at_row_ptr,
    const uint32_t *at_col_idx, const float *at_val, const float *q,
    const float *l, const float *u, float *x_io, float *z_io, float *y_io,
    uint32_t b_start, uint32_t b_end, uint32_t threads, int validate_shared,
    bm_lp_qp_info *info_out)
{
    if (b_start >= b_end) {
        if (info_out != NULL) memset(info_out, 0, sizeof *info_out);
        return BM_OK;
    }
    uint32_t pre_err = 0u;
    if (validate_shared) {
        pre_err |= check_csr_err(desc->n, desc->n, desc->p_nnz, p_row_ptr,
                                 p_col_idx, p_val);
        if (desc->m > 0u) {
            pre_err |= check_csr_err(desc->m, desc->n, desc->a_nnz, a_row_ptr,
                                     a_col_idx, a_val);
            if (at_row_ptr != NULL) {
                pre_err |= check_csr_err(desc->n, desc->m, desc->a_nnz,
                                         at_row_ptr, at_col_idx, at_val);
            }
        }
    }
    const size_t n = desc->n, m = desc->m;
    const size_t sn = (size_t)(b_end - b_start) * n;
    const size_t sm = (size_t)(b_end - b_start) * m;
    const size_t on = (size_t)b_start * n;
    const size_t om = (size_t)b_start * m;
    pre_err |= check_f32_finite_err(q + on, sn);
    pre_err |= check_f32_finite_err(x_io + on, sn);
    if (m > 0u) {
        if (z_io != NULL) pre_err |= check_f32_finite_err(z_io + om, sm);
        if (y_io != NULL) pre_err |= check_f32_finite_err(y_io + om, sm);
        pre_err |= check_bounds_err(l ? l + om : NULL, u ? u + om : NULL, sm);
    }
    if (pre_err != 0u) return err_to_status(pre_err);

    // Extract diag(P) and check P_jj >= -1e-6 (convexity guard).
    float *diag_p = (float *)calloc(n, sizeof(float));
    float *diag_aa = (float *)calloc(n, sizeof(float));
    if (diag_p == NULL || diag_aa == NULL) {
        free(diag_p);
        free(diag_aa);
        return BM_ERR_MEMORY;
    }
    uint32_t diag_err = 0u;
    for (uint32_t j = 0u; j < desc->n; j++) {
        double dj = 0.0;
        for (uint32_t p = p_row_ptr[j], pe = p_row_ptr[j + 1u]; p < pe; p++) {
            if (p_col_idx[p] == j) dj += (double)p_val[p];
        }
        if (dj < -1.0e-6) {
            diag_err |= LP_ERR_RANGE;
        } else {
            diag_p[j] = dj > 0.0 ? (float)dj : 0.0f;
        }
    }
    if (diag_err != 0u) {
        free(diag_p);
        free(diag_aa);
        return err_to_status(diag_err);
    }

    uint32_t *own_rp = NULL, *own_ci = NULL;
    float *own_v = NULL;
    const uint32_t *arp = at_row_ptr, *aci = at_col_idx;
    const float *av = at_val;
    if (m > 0u) {
        if (arp == NULL) {
            own_rp =
                (uint32_t *)malloc((size_t)(desc->n + 1u) * sizeof(uint32_t));
            own_ci = (uint32_t *)malloc(
                (desc->a_nnz > 0u ? (size_t)desc->a_nnz : 1u) *
                sizeof(uint32_t));
            own_v = (float *)malloc(
                (desc->a_nnz > 0u ? (size_t)desc->a_nnz : 1u) * sizeof(float));
            if (own_rp == NULL || own_ci == NULL || own_v == NULL) {
                free(diag_p);
                free(diag_aa);
                free(own_rp);
                free(own_ci);
                free(own_v);
                return BM_ERR_MEMORY;
            }
            bm_status tst = bm_lp_csr_transpose_f32(
                desc->m, desc->n, desc->a_nnz, a_row_ptr, a_col_idx, a_val,
                own_rp, own_ci, own_v);
            if (tst != BM_OK) {
                free(diag_p);
                free(diag_aa);
                free(own_rp);
                free(own_ci);
                free(own_v);
                return tst;
            }
            arp = own_rp;
            aci = own_ci;
            av = own_v;
        }
        for (uint32_t j = 0u; j < desc->n; j++) {
            double s2 = 0.0;
            for (uint32_t p = arp[j], pe = arp[j + 1u]; p < pe; p++) {
                double v = (double)av[p];
                s2 += v * v;
            }
            if (!isfinite((float)s2)) {
                free(diag_p);
                free(diag_aa);
                free(own_rp);
                free(own_ci);
                free(own_v);
                return BM_ERR_NONFINITE;
            }
            diag_aa[j] = (float)s2;
        }
    }

    bm_status st = BM_OK;
    if (b_end - b_start == 1u) {
        st = solve_one_qp_cpu(desc, p_row_ptr, p_col_idx, p_val, a_row_ptr,
                              a_col_idx, a_val, arp, aci, av, diag_p, diag_aa,
                              q + on, (m > 0u && l) ? l + om : NULL,
                              (m > 0u && u) ? u + om : NULL, x_io + on,
                              (m > 0u && z_io) ? z_io + om : NULL,
                              (m > 0u && y_io) ? y_io + om : NULL, threads,
                              info_out);
    } else {
        qp_batch_job J;
        memset(&J, 0, sizeof J);
        J.desc = desc;
        J.p_rp = p_row_ptr;
        J.p_ci = p_col_idx;
        J.p_v = p_val;
        J.a_rp = a_row_ptr;
        J.a_ci = a_col_idx;
        J.a_v = a_val;
        J.at_rp = arp;
        J.at_ci = aci;
        J.at_v = av;
        J.diag_p = diag_p;
        J.diag_aa = diag_aa;
        J.q = q;
        J.l = l;
        J.u = u;
        J.x_io = x_io;
        J.z_io = z_io;
        J.y_io = y_io;
        J.b_start = b_start;
        J.b_end = b_end;
        atomic_init(&J.err, 0u);
        atomic_init(&J.oom, 0);
        uint32_t nth =
            resolve_threads(threads, (uint64_t)(b_end - b_start), 1u);
        if (nth <= 1u) {
            qp_batch_worker(&J, 0u, 1u);
        } else {
            lp_pool_run(nth, qp_batch_worker, &J);
        }
        uint32_t je = atomic_load_explicit(&J.err, memory_order_relaxed);
        if (je != 0u) {
            st = err_to_status(je);
        } else if (atomic_load_explicit(&J.oom, memory_order_relaxed) != 0) {
            st = BM_ERR_MEMORY;
        } else if (info_out != NULL) {
            bm_lp_qp_info acc;
            memset(&acc, 0, sizeof acc);
            int first = 1;
            for (uint32_t t = 0u; t < nth; t++) {
                if (J.has_info[t]) {
                    merge_qp_info(&acc, &J.infos[t], first);
                    first = 0;
                }
            }
            *info_out = acc;
        }
    }

    free(diag_p);
    free(diag_aa);
    free(own_rp);
    free(own_ci);
    free(own_v);
    return st;
}

bm_status bm_cpu_lp_qp_admm_f32(const bm_lp_qp_desc *desc,
                                const uint32_t *p_row_ptr,
                                const uint32_t *p_col_idx, const float *p_val,
                                const uint32_t *a_row_ptr,
                                const uint32_t *a_col_idx, const float *a_val,
                                const uint32_t *at_row_ptr,
                                const uint32_t *at_col_idx, const float *at_val,
                                const float *q, const float *l, const float *u,
                                float *x_io, float *z_io, float *y_io,
                                const bm_lp_params *params,
                                bm_lp_qp_info *info)
{
    bm_status st = bm_lp_qp_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_lp_params_check(params);
    if (st != BM_OK) return st;
    if (p_row_ptr == NULL || q == NULL || x_io == NULL) return BM_ERR_ARG;
    if (desc->p_nnz > 0u && (p_col_idx == NULL || p_val == NULL)) {
        return BM_ERR_ARG;
    }
    if (desc->m == 0u) {
        if (a_row_ptr != NULL || a_col_idx != NULL || a_val != NULL ||
            at_row_ptr != NULL || at_col_idx != NULL || at_val != NULL ||
            l != NULL || u != NULL || z_io != NULL || y_io != NULL) {
            return BM_ERR_ARG;
        }
    } else {
        if (a_row_ptr == NULL) return BM_ERR_ARG;
        if (desc->a_nnz > 0u && (a_col_idx == NULL || a_val == NULL)) {
            return BM_ERR_ARG;
        }
        int has_at = (at_row_ptr != NULL);
        if (desc->a_nnz > 0u) {
            if ((at_row_ptr != NULL) != (at_col_idx != NULL) ||
                (at_row_ptr != NULL) != (at_val != NULL)) {
                return BM_ERR_ARG;
            }
        } else if (!has_at && (at_col_idx != NULL || at_val != NULL)) {
            return BM_ERR_ARG;
        }
    }

    const size_t bn = (size_t)desc->n_batch * desc->n;
    const size_t bm = (size_t)desc->n_batch * desc->m;
    ptr_range outs[3] = {
        {x_io, bn * sizeof(float)},
        {z_io, z_io ? bm * sizeof(float) : 0u},
        {y_io, y_io ? bm * sizeof(float) : 0u},
    };
    ptr_range ins[12] = {
        {p_row_ptr, (size_t)(desc->n + 1u) * sizeof(uint32_t)},
        {p_col_idx, (size_t)desc->p_nnz * sizeof(uint32_t)},
        {p_val, (size_t)desc->p_nnz * sizeof(float)},
        {a_row_ptr, a_row_ptr ? (size_t)(desc->m + 1u) * sizeof(uint32_t) : 0u},
        {a_col_idx, a_col_idx ? (size_t)desc->a_nnz * sizeof(uint32_t) : 0u},
        {a_val, a_val ? (size_t)desc->a_nnz * sizeof(float) : 0u},
        {at_row_ptr,
         at_row_ptr ? (size_t)(desc->n + 1u) * sizeof(uint32_t) : 0u},
        {at_col_idx, at_col_idx ? (size_t)desc->a_nnz * sizeof(uint32_t) : 0u},
        {at_val, at_val ? (size_t)desc->a_nnz * sizeof(float) : 0u},
        {q, bn * sizeof(float)},
        {l, l ? bm * sizeof(float) : 0u},
        {u, u ? bm * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 12u)) return BM_ERR_ARG;

    return bm_cpu_lp_qp_batch_range_f32(
        desc, p_row_ptr, p_col_idx, p_val, a_row_ptr, a_col_idx, a_val,
        at_row_ptr, at_col_idx, at_val, q, l, u, x_io, z_io, y_io, 0u,
        desc->n_batch, params ? params->threads : 0u, 1, info);
}

// ---------------------------------------------------------------------------
// 5. Matrix-Free Sparse Second-Order Cone Programming Solver (CPU NEON)
// ---------------------------------------------------------------------------

static uint32_t project_product_cone_cpu(uint32_t n_cones,
                                         const uint32_t *types,
                                         const uint32_t *offsets,
                                         const float *in, float *out,
                                         int dual_cone)
{
    uint32_t err = 0u;
    for (uint32_t c = 0u; c < n_cones; c++) {
        uint32_t a = offsets[c], b = offsets[c + 1u];
        err |= project_one_cone_f32(types[c], in + a, NULL, NULL, out + a,
                                    b - a, dual_cone);
        if ((err & LP_ERR_NF) != 0u) return err;
    }
    return err;
}

typedef struct socp_kkt_metrics {
    double primal_obj;
    double dual_obj;
    double rel_p;
    double rel_d;
    double rel_gap;
    double comp_slack;
    double score;
} socp_kkt_metrics;

static uint32_t eval_socp_kkt(uint32_t m, uint32_t n, uint32_t n_cones,
                              const uint32_t *types, const uint32_t *offsets,
                              const uint32_t *at_rp, const uint32_t *at_ci,
                              const float *at_v, const float *c, const float *b,
                              const float *x, const float *y, const float *ax,
                              float *s_out, float *aty_tmp, double b_inf,
                              double c_inf, uint32_t threads,
                              socp_kkt_metrics *out)
{
    // Exact primal slack s = Proj_K(b - A*x).
    for (uint32_t i = 0u; i < m; i++) s_out[i] = b[i] - ax[i];
    uint32_t pe =
        project_product_cone_cpu(n_cones, types, offsets, s_out, s_out, 0);
    if (pe != 0u) return pe;

    spmv_f32(n, at_rp, at_ci, at_v, y, aty_tmp, threads);

    double rp_inf = 0.0, d_obj = 0.0, sy = 0.0, s_norm = 0.0, y_norm = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        double rpi = fabs((double)ax[i] + (double)s_out[i] - (double)b[i]);
        if (rpi > rp_inf) rp_inf = rpi;
        d_obj -= (double)b[i] * (double)y[i];
        sy += (double)s_out[i] * (double)y[i];
        s_norm += (double)s_out[i] * (double)s_out[i];
        y_norm += (double)y[i] * (double)y[i];
    }
    double rd_inf = 0.0, p_obj = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        double rdj = fabs((double)aty_tmp[j] + (double)c[j]);
        if (rdj > rd_inf) rd_inf = rdj;
        p_obj += (double)c[j] * (double)x[j];
    }
    double rel_p = rp_inf / (1.0 + b_inf);
    double rel_d = rd_inf / (1.0 + c_inf);
    double rel_gap = fabs(p_obj - d_obj) / (1.0 + fabs(p_obj) + fabs(d_obj));
    double cs = fabs(sy) / (1.0 + sqrt(s_norm) * sqrt(y_norm));
    double sc = rel_p;
    if (rel_d > sc) sc = rel_d;
    if (rel_gap > sc) sc = rel_gap;

    out->primal_obj = p_obj;
    out->dual_obj = d_obj;
    out->rel_p = rel_p;
    out->rel_d = rel_d;
    out->rel_gap = rel_gap;
    out->comp_slack = cs;
    out->score = sc;
    return 0u;
}

static int check_socp_primal_infeas(uint32_t m, uint32_t n, uint32_t n_cones,
                                    const uint32_t *types,
                                    const uint32_t *offsets,
                                    const uint32_t *at_rp,
                                    const uint32_t *at_ci, const float *at_v,
                                    const float *b, const float *y_ray,
                                    float *v_tmp, float *atv_tmp,
                                    uint32_t threads)
{
    if (project_product_cone_cpu(n_cones, types, offsets, y_ray, v_tmp, 1) !=
        0u) {
        return 0;
    }
    double vinf = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        double av = fabs((double)v_tmp[i]);
        if (av > vinf) vinf = av;
    }
    if (vinf <= 1.0e-8) return 0;
    float inv_v = (float)(1.0 / vinf);
    double mby = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        v_tmp[i] *= inv_v;
        mby -= (double)b[i] * (double)v_tmp[i];
    }
    if (mby <= 1.0e-5) return 0;
    spmv_f32(n, at_rp, at_ci, at_v, v_tmp, atv_tmp, threads);
    double rinf = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        double ar = fabs((double)atv_tmp[j]);
        if (ar > rinf) rinf = ar;
    }
    return (rinf <= 1.0e-4 * mby) ? 1 : 0;
}

static int check_socp_dual_infeas(uint32_t m, uint32_t n, uint32_t n_cones,
                                  const uint32_t *types,
                                  const uint32_t *offsets, const uint32_t *a_rp,
                                  const uint32_t *a_ci, const float *a_v,
                                  const float *c, const float *x_ray,
                                  float *u_tmp, float *au_tmp, float *proj_tmp,
                                  uint32_t threads)
{
    double xinf = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        double ax = fabs((double)x_ray[j]);
        if (ax > xinf) xinf = ax;
    }
    if (xinf <= 1.0e-8) return 0;
    float inv_x = (float)(1.0 / xinf);
    double cu = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        u_tmp[j] = x_ray[j] * inv_x;
        cu += (double)c[j] * (double)u_tmp[j];
    }
    if (cu >= -1.0e-5) return 0;
    spmv_f32(m, a_rp, a_ci, a_v, u_tmp, au_tmp, threads);
    for (uint32_t i = 0u; i < m; i++) au_tmp[i] = -au_tmp[i];
    if (project_product_cone_cpu(n_cones, types, offsets, au_tmp, proj_tmp,
                                 0) != 0u) {
        return 0;
    }
    double viol = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        double d = fabs((double)au_tmp[i] - (double)proj_tmp[i]);
        if (d > viol) viol = d;
    }
    return (viol <= 1.0e-4 * (-cu)) ? 1 : 0;
}

typedef struct socp_primal_job {
    const uint32_t *at_rp, *at_ci;
    const float *at_v, *c, *x_cur, *y_cur;
    float *x_new;
    uint32_t n;
    float tau;
    _Atomic uint32_t err;
    double dx2[BM_SME_MAX_THREADS];
} socp_primal_job;

static void socp_primal_worker(void *arg, uint32_t tid, uint32_t nth)
{
    socp_primal_job *J = (socp_primal_job *)arg;
    const uint32_t j0 = (uint32_t)(((uint64_t)J->n * tid) / nth);
    const uint32_t j1 = (uint32_t)(((uint64_t)J->n * (tid + 1u)) / nth);
    double dx2 = 0.0;
    uint32_t le = 0u;
    for (uint32_t j = j0; j < j1; j++) {
        double aty = 0.0;
        for (uint32_t p = J->at_rp[j], pe = J->at_rp[j + 1u]; p < pe; p++) {
            aty += (double)J->at_v[p] * (double)J->y_cur[J->at_ci[p]];
        }
        float xj = J->x_cur[j];
        float xn = xj - J->tau * (J->c[j] + (float)aty);
        if (!isfinite(xn)) {
            le |= LP_ERR_NF;
            break;
        }
        J->x_new[j] = xn;
        double d = (double)xn - (double)xj;
        dx2 += d * d;
    }
    J->dx2[tid] = dx2;
    if (le != 0u) atomic_fetch_or_explicit(&J->err, le, memory_order_relaxed);
}

typedef struct socp_dual_proj_job {
    const uint32_t *types, *offsets;
    const float *v_in, *y_cur, *ax_cur, *ax_new;
    float *y_new;
    uint32_t n_cones;
    _Atomic uint32_t err;
    double dy2[BM_SME_MAX_THREADS];
    double inter[BM_SME_MAX_THREADS];
} socp_dual_proj_job;

static void socp_dual_proj_worker(void *arg, uint32_t tid, uint32_t nth)
{
    socp_dual_proj_job *J = (socp_dual_proj_job *)arg;
    const uint32_t c0 = (uint32_t)(((uint64_t)J->n_cones * tid) / nth);
    const uint32_t c1 = (uint32_t)(((uint64_t)J->n_cones * (tid + 1u)) / nth);
    double dy2 = 0.0, inter = 0.0;
    uint32_t le = 0u;
    for (uint32_t c = c0; c < c1; c++) {
        uint32_t a = J->offsets[c], b = J->offsets[c + 1u];
        le |= project_one_cone_f32(J->types[c], J->v_in + a, NULL, NULL,
                                   J->y_new + a, b - a, 1);
        if (le != 0u) break;
        for (uint32_t i = a; i < b; i++) {
            double dy = (double)J->y_new[i] - (double)J->y_cur[i];
            double dax = (double)J->ax_new[i] - (double)J->ax_cur[i];
            dy2 += dy * dy;
            inter += dy * dax;
        }
    }
    J->dy2[tid] = dy2;
    J->inter[tid] = inter;
    if (le != 0u) atomic_fetch_or_explicit(&J->err, le, memory_order_relaxed);
}

bm_status bm_cpu_lp_socp_f32(const bm_lp_socp_desc *desc,
                             const uint32_t *a_row_ptr,
                             const uint32_t *a_col_idx, const float *a_val,
                             const uint32_t *at_row_ptr,
                             const uint32_t *at_col_idx, const float *at_val,
                             const float *c, const float *b,
                             const uint32_t *cone_types,
                             const uint32_t *cone_offsets, float *x_io,
                             float *s_io, float *y_io,
                             const bm_lp_params *params, bm_lp_socp_info *info)
{
    bm_status st = bm_lp_socp_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_lp_params_check(params);
    if (st != BM_OK) return st;
    if (a_row_ptr == NULL || c == NULL || b == NULL || cone_types == NULL ||
        cone_offsets == NULL || x_io == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->nnz > 0u && (a_col_idx == NULL || a_val == NULL)) {
        return BM_ERR_ARG;
    }
    int has_at = (at_row_ptr != NULL);
    if (desc->nnz > 0u) {
        if ((at_row_ptr != NULL) != (at_col_idx != NULL) ||
            (at_row_ptr != NULL) != (at_val != NULL)) {
            return BM_ERR_ARG;
        }
    } else if (!has_at && (at_col_idx != NULL || at_val != NULL)) {
        return BM_ERR_ARG;
    }

    const uint32_t m = desc->m, n = desc->n;
    ptr_range outs[3] = {
        {x_io, (size_t)n * sizeof(float)},
        {s_io, s_io ? (size_t)m * sizeof(float) : 0u},
        {y_io, y_io ? (size_t)m * sizeof(float) : 0u},
    };
    ptr_range ins[10] = {
        {a_row_ptr, (size_t)(m + 1u) * sizeof(uint32_t)},
        {a_col_idx, (size_t)desc->nnz * sizeof(uint32_t)},
        {a_val, (size_t)desc->nnz * sizeof(float)},
        {at_row_ptr, at_row_ptr ? (size_t)(n + 1u) * sizeof(uint32_t) : 0u},
        {at_col_idx, at_col_idx ? (size_t)desc->nnz * sizeof(uint32_t) : 0u},
        {at_val, at_val ? (size_t)desc->nnz * sizeof(float) : 0u},
        {c, (size_t)n * sizeof(float)},
        {b, (size_t)m * sizeof(float)},
        {cone_types, (size_t)desc->n_cones * sizeof(uint32_t)},
        {cone_offsets, (size_t)(desc->n_cones + 1u) * sizeof(uint32_t)},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 10u)) return BM_ERR_ARG;

    uint32_t pre_err = check_csr_err(m, n, desc->nnz, a_row_ptr, a_col_idx,
                                     a_val);
    if (at_row_ptr != NULL) {
        pre_err |=
            check_csr_err(n, m, desc->nnz, at_row_ptr, at_col_idx, at_val);
    }
    pre_err |= check_f32_finite_err(c, n) | check_f32_finite_err(b, m) |
               check_f32_finite_err(x_io, n) |
               (s_io ? check_f32_finite_err(s_io, m) : 0u) |
               (y_io ? check_f32_finite_err(y_io, m) : 0u) |
               check_cones_err(m, desc->n_cones, cone_types, cone_offsets, 0);
    if (pre_err != 0u) return err_to_status(pre_err);

    uint32_t *own_rp = NULL, *own_ci = NULL;
    float *own_v = NULL;
    const uint32_t *arp = at_row_ptr, *aci = at_col_idx;
    const float *av = at_val;
    if (arp == NULL) {
        own_rp = (uint32_t *)malloc((size_t)(n + 1u) * sizeof(uint32_t));
        own_ci = (uint32_t *)malloc((desc->nnz > 0u ? (size_t)desc->nnz : 1u) *
                                    sizeof(uint32_t));
        own_v = (float *)malloc((desc->nnz > 0u ? (size_t)desc->nnz : 1u) *
                                sizeof(float));
        if (own_rp == NULL || own_ci == NULL || own_v == NULL) {
            free(own_rp);
            free(own_ci);
            free(own_v);
            return BM_ERR_MEMORY;
        }
        st = bm_lp_csr_transpose_f32(m, n, desc->nnz, a_row_ptr, a_col_idx,
                                     a_val, own_rp, own_ci, own_v);
        if (st != BM_OK) {
            free(own_rp);
            free(own_ci);
            free(own_v);
            return st;
        }
        arp = own_rp;
        aci = own_ci;
        av = own_v;
    }

    const size_t ws_n = (size_t)6u * n + (size_t)9u * m;
    float *ws = (float *)calloc(ws_n, sizeof(float));
    if (ws == NULL) {
        free(own_rp);
        free(own_ci);
        free(own_v);
        return BM_ERR_MEMORY;
    }

    float *x_cur = ws;
    float *x_new = x_cur + n;
    float *x_avg = x_new + n;
    float *x_rst = x_avg + n;
    float *x_tmp = x_rst + n;
    float *aty_tmp = x_tmp + n;

    float *y_cur = aty_tmp + n;
    float *y_new = y_cur + m;
    float *y_avg = y_new + m;
    float *y_rst = y_avg + m;
    float *ax_cur = y_rst + m;
    float *ax_new = ax_cur + m;
    float *ax_avg = ax_new + m;
    float *v_dual = ax_avg + m;
    float *s_tmp = v_dual + m;

    const uint32_t threads = params ? params->threads : 0u;
    const uint32_t max_iters = desc->max_iters > 0u ? desc->max_iters : 500u;
    const uint32_t check_iv =
        desc->check_interval > 0u ? desc->check_interval : 32u;
    const double tol_p =
        desc->tol_primal > 0.0f ? (double)desc->tol_primal : 1.0e-4;
    const double tol_d =
        desc->tol_dual > 0.0f ? (double)desc->tol_dual : 1.0e-4;
    const double tol_g = desc->tol_gap > 0.0f ? (double)desc->tol_gap : 1.0e-4;
    const int fixed_iters = (desc->flags & BM_LP_SOCP_FIXED_ITERS) != 0u;
    const int no_restart = (desc->flags & BM_LP_SOCP_NO_RESTART) != 0u;
    const int no_adapt = (desc->flags & BM_LP_SOCP_NO_ADAPT_STEP) != 0u;
    const int no_infeas = (desc->flags & BM_LP_SOCP_NO_INFEAS_CHECK) != 0u;

    double spec = estimate_spectral_norm_f32(m, n, desc->nnz, a_row_ptr,
                                             a_col_idx, a_val, arp, aci, av,
                                             v_dual, x_tmp, threads);

    double c_inf = 0.0, c_l2_sq = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        x_cur[j] = x_io[j];
        x_rst[j] = x_io[j];
        double ac = fabs((double)c[j]);
        if (ac > c_inf) c_inf = ac;
        c_l2_sq += (double)c[j] * (double)c[j];
    }
    double b_inf = 0.0, b_l2_sq = 0.0;
    if (y_io != NULL) {
        project_product_cone_cpu(desc->n_cones, cone_types, cone_offsets, y_io,
                                 y_cur, 1);
    }
    for (uint32_t i = 0u; i < m; i++) {
        y_rst[i] = y_cur[i];
        double ab = fabs((double)b[i]);
        if (ab > b_inf) b_inf = ab;
        b_l2_sq += (double)b[i] * (double)b[i];
    }
    spmv_f32(m, a_row_ptr, a_col_idx, a_val, x_cur, ax_cur, threads);
    if (check_f32_finite_err(ax_cur, m) != 0u) {
        free(ws);
        free(own_rp);
        free(own_ci);
        free(own_v);
        return BM_ERR_NONFINITE;
    }

    double eta = desc->init_step > 0.0f
                     ? (double)desc->init_step
                     : clamp_f64(0.9 / spec, 1.0e-6, 1.0e6);
    double omega = 1.0;
    if (desc->init_weight > 0.0f) {
        omega = (double)desc->init_weight;
    } else if (c_l2_sq > 1.0e-16 && b_l2_sq > 1.0e-16) {
        omega = clamp_f64(sqrt(c_l2_sq / b_l2_sq), 1.0e-2, 1.0e2);
    }

    double avg_w = 0.0, kkt_at_rst = DBL_MAX, kkt_prev = DBL_MAX;
    uint32_t steps_since_rst = 0u, restarts = 0u, iters_used = 0u;
    bm_lp_solve_status solve_st = BM_LP_STATUS_MAX_ITERS;
    socp_kkt_metrics best_m = {0};
    int have_best = 0;
    bm_status api_st = BM_OK;

    const uint32_t nth_n = resolve_threads(threads, (uint64_t)n, 1024u);
    const uint32_t nth_c = resolve_threads(threads, (uint64_t)desc->n_cones,
                                           64u);

    for (uint32_t it = 1u; it <= max_iters; it++) {
        iters_used = it;
        float tau = (float)(eta / omega);
        float sigma = (float)(eta * omega);

        // Primal step: x_new = x_cur - tau * (c + A^T y_cur).
        socp_primal_job PJ;
        memset(&PJ, 0, sizeof PJ);
        PJ.at_rp = arp;
        PJ.at_ci = aci;
        PJ.at_v = av;
        PJ.c = c;
        PJ.x_cur = x_cur;
        PJ.y_cur = y_cur;
        PJ.x_new = x_new;
        PJ.n = n;
        PJ.tau = tau;
        atomic_init(&PJ.err, 0u);
        if (nth_n <= 1u) {
            socp_primal_worker(&PJ, 0u, 1u);
        } else {
            lp_pool_run(nth_n, socp_primal_worker, &PJ);
        }
        if (atomic_load_explicit(&PJ.err, memory_order_relaxed) != 0u) {
            api_st = BM_ERR_NONFINITE;
            break;
        }
        double dx2 = 0.0;
        for (uint32_t t = 0u; t < nth_n; t++) dx2 += PJ.dx2[t];

        // Dual Ax + reflected v_dual = y_cur + sigma * (2*ax_new - ax_cur - b).
        spmv_f32(m, a_row_ptr, a_col_idx, a_val, x_new, ax_new, threads);
        for (uint32_t i = 0u; i < m; i++) {
            float v = y_cur[i] + sigma * (2.0f * ax_new[i] - ax_cur[i] - b[i]);
            if (!isfinite(v) || !isfinite(ax_new[i])) {
                api_st = BM_ERR_NONFINITE;
                break;
            }
            v_dual[i] = v;
        }
        if (api_st != BM_OK) break;

        // Dual cone projection y_new = Proj_{K*}(v_dual) + dy2 & inter.
        socp_dual_proj_job DJ;
        memset(&DJ, 0, sizeof DJ);
        DJ.types = cone_types;
        DJ.offsets = cone_offsets;
        DJ.v_in = v_dual;
        DJ.y_cur = y_cur;
        DJ.ax_cur = ax_cur;
        DJ.ax_new = ax_new;
        DJ.y_new = y_new;
        DJ.n_cones = desc->n_cones;
        atomic_init(&DJ.err, 0u);
        if (nth_c <= 1u) {
            socp_dual_proj_worker(&DJ, 0u, 1u);
        } else {
            lp_pool_run(nth_c, socp_dual_proj_worker, &DJ);
        }
        if (atomic_load_explicit(&DJ.err, memory_order_relaxed) != 0u) {
            api_st = BM_ERR_NONFINITE;
            break;
        }
        double dy2 = 0.0, inter = 0.0;
        for (uint32_t t = 0u; t < nth_c; t++) {
            dy2 += DJ.dy2[t];
            inter += DJ.inter[t];
        }

        double movement = 0.5 * omega * dx2 + (0.5 / omega) * dy2;
        double abs_inter = fabs(inter);
        double eta_bar =
            abs_inter > 1.0e-30 ? (movement / abs_inter) : 1.0e12;

        int accepted = 1;
        if (!no_adapt && eta > 0.99 * eta_bar && abs_inter > 1.0e-30) {
            accepted = 0;
            eta = clamp_f64(fmin(0.8 * eta_bar, 0.5 * eta), 1.0e-7, 1.0e6);
        }
        if (accepted) {
            float *tx = x_cur;
            x_cur = x_new;
            x_new = tx;
            float *ty = y_cur;
            y_cur = y_new;
            y_new = ty;
            float *ta = ax_cur;
            ax_cur = ax_new;
            ax_new = ta;

            float wf = (float)eta;
            avg_w += eta;
            steps_since_rst++;
            for (uint32_t j = 0u; j < n; j++) x_avg[j] += wf * x_cur[j];
            for (uint32_t i = 0u; i < m; i++) {
                y_avg[i] += wf * y_cur[i];
                ax_avg[i] += wf * ax_cur[i];
            }
            if (!no_adapt) {
                double grow = eta * (1.0 + 0.35 / sqrt((double)it));
                eta = clamp_f64(fmin(0.95 * eta_bar, grow), 1.0e-7, 1.0e6);
            }
        }

        const int is_check = (it % check_iv == 0u) || (it == max_iters);
        if (!is_check) continue;

        socp_kkt_metrics m_cur, m_avg;
        if (eval_socp_kkt(m, n, desc->n_cones, cone_types, cone_offsets, arp,
                          aci, av, c, b, x_cur, y_cur, ax_cur, s_tmp, aty_tmp,
                          b_inf, c_inf, threads, &m_cur) != 0u) {
            api_st = BM_ERR_NONFINITE;
            break;
        }
        int use_avg = 0;
        if (avg_w > 0.0) {
            float inv_w = (float)(1.0 / avg_w);
            for (uint32_t j = 0u; j < n; j++) x_tmp[j] = x_avg[j] * inv_w;
            for (uint32_t i = 0u; i < m; i++) {
                v_dual[i] = y_avg[i] * inv_w;
                ax_new[i] = ax_avg[i] * inv_w;
            }
            if (eval_socp_kkt(m, n, desc->n_cones, cone_types, cone_offsets,
                              arp, aci, av, c, b, x_tmp, v_dual, ax_new, y_new,
                              aty_tmp, b_inf, c_inf, threads, &m_avg) != 0u) {
                api_st = BM_ERR_NONFINITE;
                break;
            }
            if (m_avg.score < m_cur.score) use_avg = 1;
        }
        socp_kkt_metrics cand = use_avg ? m_avg : m_cur;
        best_m = cand;
        have_best = 1;

        if (!isfinite(cand.score) || !isfinite(cand.primal_obj) ||
            !isfinite(cand.dual_obj)) {
            solve_st = BM_LP_STATUS_NUMERICAL;
            api_st = BM_ERR_NONFINITE;
            break;
        }
        if (cand.rel_p <= tol_p && cand.rel_d <= tol_d &&
            cand.rel_gap <= tol_g) {
            if (use_avg) {
                memcpy(x_cur, x_tmp, (size_t)n * sizeof(float));
                memcpy(y_cur, v_dual, (size_t)m * sizeof(float));
                memcpy(ax_cur, ax_new, (size_t)m * sizeof(float));
                memcpy(s_tmp, y_new, (size_t)m * sizeof(float));
            }
            solve_st = BM_LP_STATUS_OPTIMAL;
            if (!fixed_iters) break;
        }

        if (!no_infeas && solve_st != BM_LP_STATUS_OPTIMAL &&
            it >= 2u * check_iv) {
            for (uint32_t i = 0u; i < m; i++) v_dual[i] = y_cur[i] - y_rst[i];
            if (check_socp_primal_infeas(m, n, desc->n_cones, cone_types,
                                         cone_offsets, arp, aci, av, b, v_dual,
                                         ax_new, aty_tmp, threads) ||
                check_socp_primal_infeas(m, n, desc->n_cones, cone_types,
                                         cone_offsets, arp, aci, av, b, y_cur,
                                         ax_new, aty_tmp, threads)) {
                solve_st = BM_LP_STATUS_PRIMAL_INFEASIBLE;
                if (!fixed_iters) break;
            }
            for (uint32_t j = 0u; j < n; j++) x_tmp[j] = x_cur[j] - x_rst[j];
            if (check_socp_dual_infeas(m, n, desc->n_cones, cone_types,
                                       cone_offsets, a_row_ptr, a_col_idx,
                                       a_val, c, x_tmp, aty_tmp, ax_new, y_new,
                                       threads) ||
                check_socp_dual_infeas(m, n, desc->n_cones, cone_types,
                                       cone_offsets, a_row_ptr, a_col_idx,
                                       a_val, c, x_cur, aty_tmp, ax_new, y_new,
                                       threads)) {
                solve_st = BM_LP_STATUS_DUAL_INFEASIBLE;
                if (!fixed_iters) break;
            }
        }

        if (!no_restart && it < max_iters &&
            solve_st == BM_LP_STATUS_MAX_ITERS) {
            if (kkt_at_rst == DBL_MAX) {
                kkt_at_rst = cand.score;
                kkt_prev = cand.score;
            } else {
                uint32_t art = (uint32_t)(0.36 * (double)it);
                if (art < 64u) art = 64u;
                int do_rst = (cand.score <= 0.2 * kkt_at_rst) ||
                             (cand.score <= 0.8 * kkt_at_rst &&
                              cand.score > kkt_prev) ||
                             (steps_since_rst >= art);
                if (do_rst) {
                    if (use_avg && avg_w > 0.0) {
                        float inv_w = (float)(1.0 / avg_w);
                        for (uint32_t j = 0u; j < n; j++) {
                            x_cur[j] = x_avg[j] * inv_w;
                        }
                        for (uint32_t i = 0u; i < m; i++) {
                            y_cur[i] = y_avg[i] * inv_w;
                            ax_cur[i] = ax_avg[i] * inv_w;
                        }
                    }
                    double dx_r2 = 0.0, dy_r2 = 0.0;
                    for (uint32_t j = 0u; j < n; j++) {
                        double d = (double)x_cur[j] - (double)x_rst[j];
                        dx_r2 += d * d;
                        x_rst[j] = x_cur[j];
                        x_avg[j] = 0.0f;
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        double d = (double)y_cur[i] - (double)y_rst[i];
                        dy_r2 += d * d;
                        y_rst[i] = y_cur[i];
                        y_avg[i] = 0.0f;
                        ax_avg[i] = 0.0f;
                    }
                    double dx_r = sqrt(dx_r2), dy_r = sqrt(dy_r2);
                    if (dx_r > 1.0e-10 && dy_r > 1.0e-10) {
                        double lw = 0.8 * log(omega) + 0.2 * log(dy_r / dx_r);
                        omega = clamp_f64(exp(lw), 1.0e-4, 1.0e4);
                    }
                    avg_w = 0.0;
                    steps_since_rst = 0u;
                    kkt_at_rst = cand.score;
                    restarts++;
                }
                kkt_prev = cand.score;
            }
        }
    }

    if (api_st == BM_OK) {
        // Ensure s_tmp holds exact Proj_K(b - A * x_cur) for output.
        for (uint32_t i = 0u; i < m; i++) s_tmp[i] = b[i] - ax_cur[i];
        project_product_cone_cpu(desc->n_cones, cone_types, cone_offsets, s_tmp,
                                 s_tmp, 0);
        memcpy(x_io, x_cur, (size_t)n * sizeof(float));
        if (s_io != NULL) memcpy(s_io, s_tmp, (size_t)m * sizeof(float));
        if (y_io != NULL) memcpy(y_io, y_cur, (size_t)m * sizeof(float));
        if (info != NULL) {
            info->status = solve_st;
            info->iterations = iters_used;
            info->converged = (solve_st == BM_LP_STATUS_OPTIMAL) ? 1u : 0u;
            info->restarts = restarts;
            info->primal_obj = have_best ? best_m.primal_obj : 0.0;
            info->dual_obj = have_best ? best_m.dual_obj : 0.0;
            info->primal_res = have_best ? best_m.rel_p : 0.0;
            info->dual_res = have_best ? best_m.rel_d : 0.0;
            info->rel_gap = have_best ? best_m.rel_gap : 0.0;
            info->comp_slack = have_best ? best_m.comp_slack : 0.0;
            info->gpu_ns = 0.0;
        }
    }

    free(ws);
    free(own_rp);
    free(own_ci);
    free(own_v);
    return api_st;
}
