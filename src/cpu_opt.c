// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <arm_sme.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/lapack.h>
#include <baremetal/opt.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define OPT_PI 3.14159265358979323846264338327950288
#define OPT_LN_2PI 1.83787706640934548356065947281123528
#define OPT_MAX_BYTES ((size_t)4u << 30)

// Aggregate retained CPU scratch pool capped strictly at <= 32 MiB.
#define OPT_SCRATCH_SLOTS 4u
#define OPT_SCRATCH_TOTAL_CAP (32u * 1024u * 1024u)

// Dual-SME2 tile geometry:
//   FP64: 8 ZA64 tiles (8x8) in 2x4 grid -> MR64 = 16, NR64 = 32
//   FP32: 4 ZA32 tiles (16x16) in 2x2 grid -> MR32 = 32, NR32 = 32
#define OPT_T64 8u
#define OPT_MR64 16u
#define OPT_NR64 32u
#define OPT_KC64 512u

#define OPT_T32 16u
#define OPT_MR32 32u
#define OPT_NR32 32u
#define OPT_KC32 512u

static pthread_once_t g_opt_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_opt_pcores = 1u;

static void detect_p_cores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_OPT_MAX_THREADS) {
        cores = BM_OPT_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_opt_pcores = cores;
}

static uint32_t get_p_cores(void)
{
    pthread_once(&g_opt_pcores_once, detect_p_cores);
    return g_opt_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? get_p_cores() : requested;
    if (n > BM_SME_MAX_THREADS) {
        n = BM_SME_MAX_THREADS;
    }
    if (min_per_thread > 0u) {
        uint64_t cap = work_items / min_per_thread;
        if (cap < 1u) {
            cap = 1u;
        }
        if ((uint64_t)n > cap) {
            n = (uint32_t)cap;
        }
    }
    if ((uint64_t)n > work_items) {
        n = work_items > 0u ? (uint32_t)work_items : 1u;
    }
    return n < 1u ? 1u : n;
}

static uint32_t sme_span_threads(uint32_t requested)
{
    uint32_t pc = get_p_cores();
    uint32_t span = pc >= 4u ? (pc / 2u + 1u) : pc;
    if (requested == 0u || requested > span) {
        return span;
    }
    return requested;
}

static inline size_t align128(size_t v)
{
    return (v + 127u) & ~(size_t)127u;
}

static inline size_t align64(size_t v)
{
    return (v + 63u) & ~(size_t)63u;
}

static inline int mul_overflow_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int check_bytes(size_t elems, size_t elem_sz, size_t *bytes_out)
{
    size_t b = 0u;
    if (mul_overflow_sz(elems, elem_sz, &b) || b > OPT_MAX_BYTES) {
        return 0;
    }
    if (bytes_out != NULL) {
        *bytes_out = b;
    }
    return 1;
}

static inline int ptrs_overlap(const void *a, size_t alen, const void *b,
                               size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) {
        return 0;
    }
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    return ua < ub + blen && ub < ua + alen;
}

static inline int ptrs_partial_overlap(const void *a, size_t alen,
                                       const void *b, size_t blen)
{
    if (a == b) {
        return 0;
    }
    return ptrs_overlap(a, alen, b, blen);
}

// ---------------------------------------------------------------------------
// 4-Slot Mutex-Protected CPU Scratch Pool (Aggregate <= 32 MiB, Destructor)
// ---------------------------------------------------------------------------

typedef struct opt_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} opt_scratch_slot;

static pthread_mutex_t g_opt_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static opt_scratch_slot g_opt_scratch[OPT_SCRATCH_SLOTS];
static size_t g_opt_scratch_total = 0u;

static void *opt_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 128u;
    }
    bytes = align128(bytes);
    *slot_out = -1;
    if (bytes <= OPT_SCRATCH_TOTAL_CAP) {
        pthread_mutex_lock(&g_opt_scratch_lock);
        // First look for an idle slot already large enough.
        int best = -1;
        for (uint32_t i = 0u; i < OPT_SCRATCH_SLOTS; i++) {
            if (!g_opt_scratch[i].in_use && g_opt_scratch[i].ptr != NULL &&
                g_opt_scratch[i].cap >= bytes) {
                if (best < 0 ||
                    g_opt_scratch[i].cap < g_opt_scratch[best].cap) {
                    best = (int)i;
                }
            }
        }
        if (best >= 0) {
            g_opt_scratch[best].in_use = 1;
            *slot_out = best;
            void *p = g_opt_scratch[best].ptr;
            pthread_mutex_unlock(&g_opt_scratch_lock);
            return p;
        }
        // Otherwise pick an idle slot to grow while respecting total <= 32 MiB.
        int target = -1;
        for (uint32_t i = 0u; i < OPT_SCRATCH_SLOTS; i++) {
            if (!g_opt_scratch[i].in_use) {
                target = (int)i;
                break;
            }
        }
        if (target >= 0) {
            size_t want = bytes < 262144u ? 262144u : bytes;
            if (want > OPT_SCRATCH_TOTAL_CAP) {
                want = bytes;
            }
            size_t others = g_opt_scratch_total - g_opt_scratch[target].cap;
            // Evict other idle slots if needed to stay strictly <= 32 MiB.
            for (uint32_t i = 0u;
                 i < OPT_SCRATCH_SLOTS && others + want > OPT_SCRATCH_TOTAL_CAP;
                 i++) {
                if ((int)i != target && !g_opt_scratch[i].in_use &&
                    g_opt_scratch[i].ptr != NULL) {
                    others -= g_opt_scratch[i].cap;
                    g_opt_scratch_total -= g_opt_scratch[i].cap;
                    free(g_opt_scratch[i].ptr);
                    g_opt_scratch[i].ptr = NULL;
                    g_opt_scratch[i].cap = 0u;
                }
            }
            if (others + want <= OPT_SCRATCH_TOTAL_CAP) {
                void *np = NULL;
                if (posix_memalign(&np, 128u, want) == 0 && np != NULL) {
                    g_opt_scratch_total -= g_opt_scratch[target].cap;
                    free(g_opt_scratch[target].ptr);
                    g_opt_scratch[target].ptr = np;
                    g_opt_scratch[target].cap = want;
                    g_opt_scratch[target].in_use = 1;
                    g_opt_scratch_total += want;
                    *slot_out = target;
                    pthread_mutex_unlock(&g_opt_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_opt_scratch_lock);
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 128u, bytes) != 0) {
        return NULL;
    }
    return raw;
}

static void opt_scratch_release(int slot, void *ptr)
{
    if (slot >= 0 && (uint32_t)slot < OPT_SCRATCH_SLOTS) {
        pthread_mutex_lock(&g_opt_scratch_lock);
        g_opt_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_opt_scratch_lock);
        return;
    }
    free(ptr);
}

__attribute__((destructor)) static void opt_cpu_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_opt_scratch_lock);
    for (uint32_t i = 0u; i < OPT_SCRATCH_SLOTS; i++) {
        free(g_opt_scratch[i].ptr);
        g_opt_scratch[i].ptr = NULL;
        g_opt_scratch[i].cap = 0u;
        g_opt_scratch[i].in_use = 0;
    }
    g_opt_scratch_total = 0u;
    pthread_mutex_unlock(&g_opt_scratch_lock);
}

// ---------------------------------------------------------------------------
// Public Descriptor Validation
// ---------------------------------------------------------------------------

bm_status bm_opt_qp_desc_check(const bm_opt_qp_desc *d)
{
    if (d == NULL) {
        return BM_ERR_ARG;
    }
    if (d->batch == 0u || d->n == 0u || d->n > BM_OPT_QP_MAX_DIM) {
        return BM_ERR_ARG;
    }
    if (d->shared_pa > 1u || d->adaptive_rho > 1u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->rho) || d->rho < 0.0) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->sigma) || d->sigma < 0.0) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->alpha) || d->alpha < 0.0 || d->alpha >= 2.0) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->eps_abs) || d->eps_abs < 0.0 || !isfinite(d->eps_rel) ||
        d->eps_rel < 0.0) {
        return BM_ERR_ARG;
    }
    size_t nn = 0u, mn = 0u, pb = 0u, ab = 0u, xb = 0u, yb = 0u;
    size_t pa_batch = d->shared_pa ? 1u : (size_t)d->batch;
    if (mul_overflow_sz((size_t)d->n, (size_t)d->n, &nn) ||
        mul_overflow_sz(pa_batch, nn, &pb) ||
        !check_bytes(pb, sizeof(double), NULL)) {
        return BM_ERR_RANGE;
    }
    if (d->m > 0u) {
        if (mul_overflow_sz((size_t)d->m, (size_t)d->n, &mn) ||
            mul_overflow_sz(pa_batch, mn, &ab) ||
            !check_bytes(ab, sizeof(double), NULL) ||
            mul_overflow_sz((size_t)d->batch, (size_t)d->m, &yb) ||
            !check_bytes(yb, sizeof(double), NULL)) {
            return BM_ERR_RANGE;
        }
    }
    if (mul_overflow_sz((size_t)d->batch, (size_t)d->n, &xb) ||
        !check_bytes(xb, sizeof(double), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_opt_kalman_desc_check(const bm_opt_kalman_desc *d)
{
    if (d == NULL) {
        return BM_ERR_ARG;
    }
    if (d->batch == 0u || d->steps == 0u || d->state_dim == 0u ||
        d->state_dim > BM_OPT_KALMAN_MAX_STATE || d->meas_dim == 0u ||
        d->meas_dim > BM_OPT_KALMAN_MAX_MEAS ||
        d->ctrl_dim > BM_OPT_KALMAN_MAX_CTRL) {
        return BM_ERR_ARG;
    }
    if (d->shared_model > 1u || d->joseph_form > 1u || d->store_all_P > 1u) {
        return BM_ERR_ARG;
    }
    size_t bt = 0u, btm = 0u, btn = 0u, bnn = 0u;
    if (mul_overflow_sz((size_t)d->batch, (size_t)d->steps, &bt) ||
        mul_overflow_sz(bt, (size_t)d->meas_dim, &btm) ||
        !check_bytes(btm, sizeof(double), NULL) ||
        mul_overflow_sz(bt, (size_t)d->state_dim, &btn) ||
        !check_bytes(btn, sizeof(double), NULL)) {
        return BM_ERR_RANGE;
    }
    size_t nn = (size_t)d->state_dim * (size_t)d->state_dim;
    size_t p_cnt = d->store_all_P ? bt : (size_t)d->batch;
    if (mul_overflow_sz(p_cnt, nn, &bnn) ||
        !check_bytes(bnn, sizeof(double), NULL)) {
        return BM_ERR_RANGE;
    }
    if (d->ctrl_dim > 0u) {
        size_t btp = 0u;
        if (mul_overflow_sz(bt, (size_t)d->ctrl_dim, &btp) ||
            !check_bytes(btp, sizeof(double), NULL)) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_opt_nnls_desc_check(const bm_opt_nnls_desc *d)
{
    if (d == NULL) {
        return BM_ERR_ARG;
    }
    if (d->m == 0u || d->n == 0u || d->k_rhs == 0u) {
        return BM_ERR_ARG;
    }
    if (d->algo < BM_OPT_NNLS_AUTO || d->algo > BM_OPT_NNLS_BPP) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->tol) || d->tol < 0.0) {
        return BM_ERR_ARG;
    }
    size_t mn = 0u, mk = 0u, nk = 0u;
    if (mul_overflow_sz((size_t)d->m, (size_t)d->n, &mn) ||
        !check_bytes(mn, sizeof(double), NULL) ||
        mul_overflow_sz((size_t)d->m, (size_t)d->k_rhs, &mk) ||
        !check_bytes(mk, sizeof(double), NULL) ||
        mul_overflow_sz((size_t)d->n, (size_t)d->k_rhs, &nk) ||
        !check_bytes(nk, sizeof(double), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_opt_lbfgsb_desc_check(const bm_opt_lbfgsb_desc *d)
{
    if (d == NULL) {
        return BM_ERR_ARG;
    }
    if (d->objective < BM_OPT_OBJ_LOGISTIC ||
        d->objective > BM_OPT_OBJ_ROSENBROCK) {
        return BM_ERR_ARG;
    }
    if (d->dim == 0u || d->history > BM_OPT_LBFGSB_MAX_HISTORY) {
        return BM_ERR_ARG;
    }
    if (d->objective == BM_OPT_OBJ_ROSENBROCK) {
        if (d->dim < 2u) {
            return BM_ERR_ARG;
        }
    } else if (d->objective == BM_OPT_OBJ_QUADRATIC) {
        if (d->n_samples != 0u && d->n_samples != d->dim) {
            return BM_ERR_ARG;
        }
        size_t dd = 0u;
        if (mul_overflow_sz((size_t)d->dim, (size_t)d->dim, &dd) ||
            !check_bytes(dd, sizeof(double), NULL)) {
            return BM_ERR_RANGE;
        }
    } else {
        if (d->n_samples == 0u) {
            return BM_ERR_ARG;
        }
        size_t nd = 0u;
        if (mul_overflow_sz((size_t)d->n_samples, (size_t)d->dim, &nd) ||
            !check_bytes(nd, sizeof(double), NULL)) {
            return BM_ERR_RANGE;
        }
    }
    if (!isfinite(d->l2_reg) || d->l2_reg < 0.0 || !isfinite(d->delta) ||
        d->delta < 0.0 || !isfinite(d->gtol) || d->gtol < 0.0 ||
        !isfinite(d->ftol) || d->ftol < 0.0) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Dual-SME2 Shared-Pack Fused SYRK + ATB: G = A^T A (lower) and C = A^T B
// Only inner workers enter streaming mode; zero SVE exists in normal mode.
// ---------------------------------------------------------------------------

#define OPT_FMOPA64_2B_STEP(a0, a1, b0, b1, b2, b3)                            \
    do {                                                                       \
        svmopa_za64_f64_m(0, all, all, a0, b0);                                \
        svmopa_za64_f64_m(1, all, all, a0, b1);                                \
        svmopa_za64_f64_m(2, all, all, a0, b2);                                \
        svmopa_za64_f64_m(3, all, all, a0, b3);                                \
        svmopa_za64_f64_m(4, all, all, a1, b0);                                \
        svmopa_za64_f64_m(5, all, all, a1, b1);                                \
        svmopa_za64_f64_m(6, all, all, a1, b2);                                \
        svmopa_za64_f64_m(7, all, all, a1, b3);                                \
    } while (0)

static inline __attribute__((always_inline)) void
syrk_add_f64_tile(const double *ap, const double *bp0, const double *bp1,
                  double *c, size_t ldc, uint32_t rows, size_t cols, size_t kc,
                  int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const svbool_t c0 = svwhilelt_b64_u64(0u, cols);
    const svbool_t c1 = svwhilelt_b64_u64(OPT_T64, cols);
    const svbool_t c2 = svwhilelt_b64_u64(2u * OPT_T64, cols);
    const svbool_t c3 = svwhilelt_b64_u64(3u * OPT_T64, cols);
    const size_t o1 = cols > OPT_T64 ? OPT_T64 : 0u;
    const size_t o2 = cols > 2u * OPT_T64 ? 2u * OPT_T64 : 0u;
    const size_t o3 = cols > 3u * OPT_T64 ? 3u * OPT_T64 : 0u;
    const uint32_t top = rows < OPT_T64 ? rows : OPT_T64;

    if (!accumulate) {
        svzero_za();
    } else {
        if (rows < OPT_MR64) {
            svzero_za();
        }
        const double *rp = c;
        for (uint32_t r = 0u; r < top; r++) {
            svld1_hor_za64(0, r, c0, rp);
            svld1_hor_za64(1, r, c1, rp + o1);
            svld1_hor_za64(2, r, c2, rp + o2);
            svld1_hor_za64(3, r, c3, rp + o3);
            rp += ldc;
        }
        for (uint32_t r = 0u; r + OPT_T64 < rows; r++) {
            svld1_hor_za64(4, r, c0, rp);
            svld1_hor_za64(5, r, c1, rp + o1);
            svld1_hor_za64(6, r, c2, rp + o2);
            svld1_hor_za64(7, r, c3, rp + o3);
            rp += ldc;
        }
    }

    const svcount_t full = svptrue_c64();
    size_t p = 0u;
    if (bp1 != NULL) {
        for (; p + 2u <= kc; p += 2u) {
            const svfloat64x4_t za = svld1_f64_x4(full, ap + p * OPT_MR64);
            const svfloat64x4_t zb0 = svld1_f64_x4(full, bp0 + p * OPT_MR64);
            const svfloat64x4_t zb1 = svld1_f64_x4(full, bp1 + p * OPT_MR64);
            OPT_FMOPA64_2B_STEP(svget4(za, 0), svget4(za, 1), svget4(zb0, 0),
                                svget4(zb0, 1), svget4(zb1, 0), svget4(zb1, 1));
            OPT_FMOPA64_2B_STEP(svget4(za, 2), svget4(za, 3), svget4(zb0, 2),
                                svget4(zb0, 3), svget4(zb1, 2), svget4(zb1, 3));
        }
        for (; p < kc; p++) {
            const svfloat64x2_t za = svld1_f64_x2(full, ap + p * OPT_MR64);
            const svfloat64x2_t zb0 = svld1_f64_x2(full, bp0 + p * OPT_MR64);
            const svfloat64x2_t zb1 = svld1_f64_x2(full, bp1 + p * OPT_MR64);
            OPT_FMOPA64_2B_STEP(svget2(za, 0), svget2(za, 1), svget2(zb0, 0),
                                svget2(zb0, 1), svget2(zb1, 0), svget2(zb1, 1));
        }
    } else {
        const svfloat64_t z0 = svdup_f64(0.0);
        for (; p + 2u <= kc; p += 2u) {
            const svfloat64x4_t za = svld1_f64_x4(full, ap + p * OPT_MR64);
            const svfloat64x4_t zb0 = svld1_f64_x4(full, bp0 + p * OPT_MR64);
            OPT_FMOPA64_2B_STEP(svget4(za, 0), svget4(za, 1), svget4(zb0, 0),
                                svget4(zb0, 1), z0, z0);
            OPT_FMOPA64_2B_STEP(svget4(za, 2), svget4(za, 3), svget4(zb0, 2),
                                svget4(zb0, 3), z0, z0);
        }
        for (; p < kc; p++) {
            const svfloat64x2_t za = svld1_f64_x2(full, ap + p * OPT_MR64);
            const svfloat64x2_t zb0 = svld1_f64_x2(full, bp0 + p * OPT_MR64);
            OPT_FMOPA64_2B_STEP(svget2(za, 0), svget2(za, 1), svget2(zb0, 0),
                                svget2(zb0, 1), z0, z0);
        }
    }

    double *wp = c;
    for (uint32_t r = 0u; r < top; r++) {
        svst1_hor_za64(0, r, c0, wp);
        svst1_hor_za64(1, r, c1, wp + o1);
        if (cols > 2u * OPT_T64) {
            svst1_hor_za64(2, r, c2, wp + o2);
        }
        if (cols > 3u * OPT_T64) {
            svst1_hor_za64(3, r, c3, wp + o3);
        }
        wp += ldc;
    }
    for (uint32_t r = 0u; r + OPT_T64 < rows; r++) {
        svst1_hor_za64(4, r, c0, wp);
        svst1_hor_za64(5, r, c1, wp + o1);
        if (cols > 2u * OPT_T64) {
            svst1_hor_za64(6, r, c2, wp + o2);
        }
        if (cols > 3u * OPT_T64) {
            svst1_hor_za64(7, r, c3, wp + o3);
        }
        wp += ldc;
    }
}

// Single-thread streaming SME2 trailing lower-triangle SYRK subtraction:
// A22 -= L21 * L21^T (all lower 16x32 blocks in 1 streaming transition!).
__arm_locally_streaming __arm_new("za") __attribute__((noinline)) static void
chol_syrk_sub_f64_sme(const double *ap, size_t nb_r, size_t rows, size_t kb,
                      double *A22, size_t lda)
{
    const svbool_t all = svptrue_b64();
    const size_t panel_sz = kb * OPT_MR64;
    const size_t o1 = OPT_T64;
    const size_t o2 = 2u * OPT_T64;
    const size_t o3 = 3u * OPT_T64;

    for (size_t bi = 0u; bi < nb_r; bi++) {
        const size_t i0 = bi * OPT_MR64;
        const uint32_t r_cnt =
            (uint32_t)(rows - i0 < OPT_MR64 ? rows - i0 : OPT_MR64);
        const uint32_t top = r_cnt < OPT_T64 ? r_cnt : OPT_T64;
        const double *pa_base = ap + bi * panel_sz;

        for (size_t bj = 0u; bj <= bi; bj += 2u) {
            const size_t j0 = bj * OPT_MR64;
            const double *pb0_base = ap + bj * panel_sz;
            const int has_b1 = (bj + 1u <= bi);
            const double *pb1_base =
                has_b1 ? (ap + (bj + 1u) * panel_sz) : NULL;
            const size_t c_avail = rows - j0;
            const size_t c_max = has_b1 ? OPT_NR64 : OPT_MR64;
            const size_t cols = c_avail < c_max ? c_avail : c_max;

            const svbool_t c0 = svwhilelt_b64((uint64_t)0u, (uint64_t)cols);
            const svbool_t c1 = svwhilelt_b64((uint64_t)o1, (uint64_t)cols);
            const svbool_t c2 = svwhilelt_b64((uint64_t)o2, (uint64_t)cols);
            const svbool_t c3 = svwhilelt_b64((uint64_t)o3, (uint64_t)cols);

            double *tile = A22 + i0 * lda + j0;
            const double *rp = tile;
            for (uint32_t r = 0u; r < top; r++) {
                svld1_hor_za64(0, r, c0, rp);
                if (cols > o1) svld1_hor_za64(1, r, c1, rp + o1);
                if (cols > o2) svld1_hor_za64(2, r, c2, rp + o2);
                if (cols > o3) svld1_hor_za64(3, r, c3, rp + o3);
                rp += lda;
            }
            for (uint32_t r = 0u; r + OPT_T64 < r_cnt; r++) {
                svld1_hor_za64(4, r, c0, rp);
                if (cols > o1) svld1_hor_za64(5, r, c1, rp + o1);
                if (cols > o2) svld1_hor_za64(6, r, c2, rp + o2);
                if (cols > o3) svld1_hor_za64(7, r, c3, rp + o3);
                rp += lda;
            }

            const double *pa = pa_base;
            const double *pb0 = pb0_base;
            const double *pb1 = pb1_base;
            if (pb1 != NULL) {
                for (size_t p = 0u; p < kb; p++) {
                    svfloat64_t a0 = svld1_f64(all, pa);
                    svfloat64_t a1 = svld1_f64(all, pa + OPT_T64);
                    svfloat64_t b0 = svld1_f64(all, pb0);
                    svfloat64_t b1 = svld1_f64(all, pb0 + OPT_T64);
                    svfloat64_t b2 = svld1_f64(all, pb1);
                    svfloat64_t b3 = svld1_f64(all, pb1 + OPT_T64);
                    svmops_za64_f64_m(0, all, all, a0, b0);
                    svmops_za64_f64_m(1, all, all, a0, b1);
                    svmops_za64_f64_m(2, all, all, a0, b2);
                    svmops_za64_f64_m(3, all, all, a0, b3);
                    svmops_za64_f64_m(4, all, all, a1, b0);
                    svmops_za64_f64_m(5, all, all, a1, b1);
                    svmops_za64_f64_m(6, all, all, a1, b2);
                    svmops_za64_f64_m(7, all, all, a1, b3);
                    pa += OPT_MR64;
                    pb0 += OPT_MR64;
                    pb1 += OPT_MR64;
                }
            } else {
                for (size_t p = 0u; p < kb; p++) {
                    svfloat64_t a0 = svld1_f64(all, pa);
                    svfloat64_t a1 = svld1_f64(all, pa + OPT_T64);
                    svfloat64_t b0 = svld1_f64(all, pb0);
                    svfloat64_t b1 = svld1_f64(all, pb0 + OPT_T64);
                    svmops_za64_f64_m(0, all, all, a0, b0);
                    svmops_za64_f64_m(1, all, all, a0, b1);
                    svmops_za64_f64_m(4, all, all, a1, b0);
                    svmops_za64_f64_m(5, all, all, a1, b1);
                    pa += OPT_MR64;
                    pb0 += OPT_MR64;
                }
            }

            double *wp = tile;
            for (uint32_t r = 0u; r < top; r++) {
                svst1_hor_za64(0, r, c0, wp);
                if (cols > o1) svst1_hor_za64(1, r, c1, wp + o1);
                if (cols > o2) svst1_hor_za64(2, r, c2, wp + o2);
                if (cols > o3) svst1_hor_za64(3, r, c3, wp + o3);
                wp += lda;
            }
            for (uint32_t r = 0u; r + OPT_T64 < r_cnt; r++) {
                svst1_hor_za64(4, r, c0, wp);
                if (cols > o1) svst1_hor_za64(5, r, c1, wp + o1);
                if (cols > o2) svst1_hor_za64(6, r, c2, wp + o2);
                if (cols > o3) svst1_hor_za64(7, r, c3, wp + o3);
                wp += lda;
            }
        }
    }
}

typedef struct syrk_task_pair {
    uint16_t bi;
    uint16_t bj;
    uint8_t is_atb;
} syrk_task_pair;

typedef struct syrk_f64_ctx {
    const double *ap;
    const double *bp;
    double *G;
    double *C;
    size_t n;
    size_t k_rhs;
    size_t nb;
    size_t kb;
    size_t kc;
    int accumulate;
    const syrk_task_pair *tasks;
    size_t n_tasks;
    _Atomic size_t next_task;
} syrk_f64_ctx;

__arm_locally_streaming __arm_new("za") __attribute__((noinline)) static void
syrk_atb_f64_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    syrk_f64_ctx *ctx = (syrk_f64_ctx *)vctx;
    const size_t panel_sz = ctx->kc * OPT_MR64;
    for (;;) {
        size_t t = atomic_fetch_add_explicit(&ctx->next_task, 1u,
                                             memory_order_relaxed);
        if (t >= ctx->n_tasks) {
            break;
        }
        const syrk_task_pair tp = ctx->tasks[t];
        const size_t i0 = (size_t)tp.bi * OPT_MR64;
        const uint32_t rows =
            (uint32_t)(ctx->n - i0 < OPT_MR64 ? ctx->n - i0 : OPT_MR64);
        const double *ap = ctx->ap + (size_t)tp.bi * panel_sz;
        if (!tp.is_atb) {
            const size_t j0 = (size_t)tp.bj * OPT_MR64;
            const size_t avail = ctx->n - j0;
            const size_t cols = avail < OPT_NR64 ? avail : OPT_NR64;
            const double *bp0 = ctx->ap + (size_t)tp.bj * panel_sz;
            const double *bp1 = ((size_t)tp.bj + 1u < ctx->nb &&
                                 (size_t)tp.bj + 1u <= (size_t)tp.bi)
                                    ? (ctx->ap + ((size_t)tp.bj + 1u) * panel_sz)
                                    : NULL;
            const size_t eff_cols =
                bp1 != NULL ? cols
                            : (cols < OPT_MR64 ? cols : OPT_MR64);
            syrk_add_f64_tile(ap, bp0, bp1, ctx->G + i0 * ctx->n + j0, ctx->n,
                              rows, eff_cols, ctx->kc, ctx->accumulate);
        } else {
            const size_t j0 = (size_t)tp.bj * OPT_MR64;
            const size_t avail = ctx->k_rhs - j0;
            const size_t cols = avail < OPT_NR64 ? avail : OPT_NR64;
            const double *bp0 = ctx->bp + (size_t)tp.bj * panel_sz;
            const double *bp1 = ((size_t)tp.bj + 1u < ctx->kb)
                                    ? (ctx->bp + ((size_t)tp.bj + 1u) * panel_sz)
                                    : NULL;
            syrk_add_f64_tile(ap, bp0, bp1, ctx->C + i0 * ctx->k_rhs + j0,
                              ctx->k_rhs, rows, cols, ctx->kc, ctx->accumulate);
        }
    }
}

typedef struct pack_f64_ctx {
    const double *A;
    const double *B;
    double *ap;
    double *bp;
    size_t n;
    size_t k_rhs;
    size_t nb;
    size_t kb;
    size_t q0;
    size_t kc;
    uint32_t parts;
} pack_f64_ctx;

static void pack_ab_f64_part(void *vctx, uint32_t idx)
{
    pack_f64_ctx *c = (pack_f64_ctx *)vctx;
    const size_t q_beg = (c->kc * (size_t)idx) / (size_t)c->parts;
    const size_t q_end = (c->kc * (size_t)(idx + 1u)) / (size_t)c->parts;
    const size_t panel_sz = c->kc * OPT_MR64;
    for (size_t q = q_beg; q < q_end; q++) {
        const double *ar = c->A + (c->q0 + q) * c->n;
        for (size_t b = 0u; b < c->nb; b++) {
            double *dst = c->ap + b * panel_sz + q * OPT_MR64;
            const size_t j0 = b * OPT_MR64;
            if (j0 + OPT_MR64 <= c->n) {
                for (size_t u = 0u; u < OPT_MR64; u += 2u) {
                    vst1q_f64(dst + u, vld1q_f64(ar + j0 + u));
                }
            } else {
                const size_t rem = c->n - j0;
                for (size_t u = 0u; u < rem; u++) {
                    dst[u] = ar[j0 + u];
                }
                for (size_t u = rem; u < OPT_MR64; u++) {
                    dst[u] = 0.0;
                }
            }
        }
        if (c->B != NULL) {
            const double *br = c->B + (c->q0 + q) * c->k_rhs;
            for (size_t r = 0u; r < c->kb; r++) {
                double *dst = c->bp + r * panel_sz + q * OPT_MR64;
                const size_t j0 = r * OPT_MR64;
                if (j0 + OPT_MR64 <= c->k_rhs) {
                    for (size_t u = 0u; u < OPT_MR64; u += 2u) {
                        vst1q_f64(dst + u, vld1q_f64(br + j0 + u));
                    }
                } else {
                    const size_t rem = c->k_rhs - j0;
                    for (size_t u = 0u; u < rem; u++) {
                        dst[u] = br[j0 + u];
                    }
                    for (size_t u = rem; u < OPT_MR64; u++) {
                        dst[u] = 0.0;
                    }
                }
            }
        }
    }
}

static bm_status compute_gram_atb_f64(size_t m, size_t n, size_t k_rhs,
                                      const double *A, const double *B,
                                      double *G, double *C, uint32_t threads)
{
    // Dual-SME2 fused SYRK + ATB path (A^T A lower triangle + A^T B in 1 pass).
    if (bm_sme_f64_present() && m >= 16u && n >= 16u && n <= 4096u) {
        const size_t nb = (n + OPT_MR64 - 1u) / OPT_MR64;
        const size_t kb =
            (B != NULL && k_rhs > 0u) ? ((k_rhs + OPT_MR64 - 1u) / OPT_MR64) : 0u;
        const size_t kc_cap = m < OPT_KC64 ? m : OPT_KC64;
        const size_t max_tasks =
            nb * ((nb + 1u) / 2u + 1u) + nb * ((kb + 1u) / 2u + 1u);
        size_t sz_ap = align128(nb * kc_cap * OPT_MR64 * sizeof(double));
        size_t sz_bp = align128(kb * kc_cap * OPT_MR64 * sizeof(double));
        size_t sz_tk = align128(max_tasks * sizeof(syrk_task_pair));
        int slot = -1;
        uint8_t *buf = (uint8_t *)opt_scratch_borrow(sz_ap + sz_bp + sz_tk, &slot);
        if (buf == NULL) {
            return BM_ERR_MEMORY;
        }
        double *ap = (double *)buf;
        double *bp = kb > 0u ? (double *)(buf + sz_ap) : NULL;
        syrk_task_pair *tasks = (syrk_task_pair *)(buf + sz_ap + sz_bp);

        // Build task list once (lower-triangle SYRK + ATB).
        size_t nt = 0u;
        for (size_t bi = 0u; bi < nb; bi++) {
            for (size_t bj = 0u; bj <= bi; bj += 2u) {
                tasks[nt++] = (syrk_task_pair){(uint16_t)bi, (uint16_t)bj, 0u};
            }
        }
        for (size_t bi = 0u; bi < nb; bi++) {
            for (size_t r = 0u; r < kb; r += 2u) {
                tasks[nt++] = (syrk_task_pair){(uint16_t)bi, (uint16_t)r, 1u};
            }
        }

        const uint32_t pack_t = resolve_threads(threads, kc_cap, 32u);
        const uint32_t sme_t =
            nt >= 4u ? sme_span_threads(threads) : 1u;

        for (size_t q0 = 0u; q0 < m; q0 += kc_cap) {
            const size_t kc = m - q0 < kc_cap ? m - q0 : kc_cap;
            pack_f64_ctx pctx = {A,  B,  ap, bp, n, k_rhs, nb,
                                 kb, q0, kc, pack_t};
            if (pack_t > 1u && kc >= 64u) {
                bm_sme_pool_run(pack_ab_f64_part, &pctx, pack_t);
            } else {
                pctx.parts = 1u;
                pack_ab_f64_part(&pctx, 0u);
            }
            syrk_f64_ctx sctx = {ap,  bp, G,  C,          n,
                                 k_rhs, nb, kb, kc,       q0 > 0u,
                                 tasks, nt, 0u};
            if (sme_t > 1u) {
                bm_sme_pool_run(syrk_atb_f64_worker, &sctx, sme_t);
            } else {
                syrk_atb_f64_worker(&sctx, 0u);
            }
        }
        opt_scratch_release(slot, buf);

        // Mirror lower triangle of G to upper triangle.
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = i + 1u; j < n; j++) {
                G[i * n + j] = G[j * n + i];
            }
        }
        return BM_OK;
    }

    // Normal-mode NEON fallback for small or non-SME shapes.
    memset(G, 0, n * n * sizeof(double));
    if (B != NULL && C != NULL) {
        memset(C, 0, n * k_rhs * sizeof(double));
    }
    for (size_t q = 0u; q < m; q++) {
        const double *ar = A + q * n;
        for (size_t i = 0u; i < n; i++) {
            const double ai = ar[i];
            float64x2_t vai = vdupq_n_f64(ai);
            double *gi = G + i * n;
            size_t j = 0u;
            for (; j + 2u <= i + 1u; j += 2u) {
                vst1q_f64(gi + j,
                          vfmaq_f64(vld1q_f64(gi + j), vai, vld1q_f64(ar + j)));
            }
            for (; j <= i; j++) {
                gi[j] = fma(ai, ar[j], gi[j]);
            }
            if (B != NULL && C != NULL) {
                const double *br = B + q * k_rhs;
                double *ci = C + i * k_rhs;
                size_t r = 0u;
                for (; r + 2u <= k_rhs; r += 2u) {
                    vst1q_f64(ci + r, vfmaq_f64(vld1q_f64(ci + r), vai,
                                                vld1q_f64(br + r)));
                }
                for (; r < k_rhs; r++) {
                    ci[r] = fma(ai, br[r], ci[r]);
                }
            }
        }
    }
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = i + 1u; j < n; j++) {
            G[i * n + j] = G[j * n + i];
        }
    }
    return BM_OK;
}

// Dual-SME2 FP32 shared-pack fused SYRK + ATB (2x2 ZA32 = 32x32 floats).
#define OPT_FMOPA32_STEP(a0, a1, b0, b1)                                       \
    do {                                                                       \
        svmopa_za32_f32_m(0, all, all, a0, b0);                                \
        svmopa_za32_f32_m(1, all, all, a0, b1);                                \
        svmopa_za32_f32_m(2, all, all, a1, b0);                                \
        svmopa_za32_f32_m(3, all, all, a1, b1);                                \
    } while (0)

static inline __attribute__((always_inline)) void
syrk_add_f32_tile(const float *ap, const float *bp, float *c, size_t ldc,
                  uint32_t rows, size_t cols, size_t kc, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svbool_t c0 = svwhilelt_b32_u64(0u, cols);
    const svbool_t c1 = svwhilelt_b32_u64(OPT_T32, cols);
    const size_t o1 = cols > OPT_T32 ? OPT_T32 : 0u;
    const uint32_t top = rows < OPT_T32 ? rows : OPT_T32;

    if (!accumulate) {
        svzero_za();
    } else {
        if (rows < OPT_MR32) {
            svzero_za();
        }
        const float *rp = c;
        for (uint32_t r = 0u; r < top; r++) {
            svld1_hor_za32(0, r, c0, rp);
            svld1_hor_za32(1, r, c1, rp + o1);
            rp += ldc;
        }
        for (uint32_t r = 0u; r + OPT_T32 < rows; r++) {
            svld1_hor_za32(2, r, c0, rp);
            svld1_hor_za32(3, r, c1, rp + o1);
            rp += ldc;
        }
    }

    const svcount_t full = svptrue_c32();
    size_t p = 0u;
    for (; p + 2u <= kc; p += 2u) {
        const svfloat32x4_t za = svld1_f32_x4(full, ap + p * OPT_MR32);
        const svfloat32x4_t zb = svld1_f32_x4(full, bp + p * OPT_NR32);
        OPT_FMOPA32_STEP(svget4(za, 0), svget4(za, 1), svget4(zb, 0),
                         svget4(zb, 1));
        OPT_FMOPA32_STEP(svget4(za, 2), svget4(za, 3), svget4(zb, 2),
                         svget4(zb, 3));
    }
    for (; p < kc; p++) {
        const svfloat32x2_t za = svld1_f32_x2(full, ap + p * OPT_MR32);
        const svfloat32x2_t zb = svld1_f32_x2(full, bp + p * OPT_NR32);
        OPT_FMOPA32_STEP(svget2(za, 0), svget2(za, 1), svget2(zb, 0),
                         svget2(zb, 1));
    }

    float *wp = c;
    for (uint32_t r = 0u; r < top; r++) {
        svst1_hor_za32(0, r, c0, wp);
        if (cols > OPT_T32) {
            svst1_hor_za32(1, r, c1, wp + o1);
        }
        wp += ldc;
    }
    for (uint32_t r = 0u; r + OPT_T32 < rows; r++) {
        svst1_hor_za32(2, r, c0, wp);
        if (cols > OPT_T32) {
            svst1_hor_za32(3, r, c1, wp + o1);
        }
        wp += ldc;
    }
}

typedef struct syrk_f32_ctx {
    const float *ap;
    const float *bp;
    float *G;
    float *C;
    size_t n;
    size_t k_rhs;
    size_t nb;
    size_t kb;
    size_t kc;
    int accumulate;
    const syrk_task_pair *tasks;
    size_t n_tasks;
    _Atomic size_t next_task;
} syrk_f32_ctx;

__arm_locally_streaming __arm_new("za") __attribute__((noinline)) static void
syrk_atb_f32_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    syrk_f32_ctx *ctx = (syrk_f32_ctx *)vctx;
    const size_t panel_sz = ctx->kc * OPT_MR32;
    for (;;) {
        size_t t = atomic_fetch_add_explicit(&ctx->next_task, 1u,
                                             memory_order_relaxed);
        if (t >= ctx->n_tasks) {
            break;
        }
        const syrk_task_pair tp = ctx->tasks[t];
        const size_t i0 = (size_t)tp.bi * OPT_MR32;
        const uint32_t rows =
            (uint32_t)(ctx->n - i0 < OPT_MR32 ? ctx->n - i0 : OPT_MR32);
        const float *ap = ctx->ap + (size_t)tp.bi * panel_sz;
        if (!tp.is_atb) {
            const size_t j0 = (size_t)tp.bj * OPT_NR32;
            const size_t cols =
                ctx->n - j0 < OPT_NR32 ? ctx->n - j0 : OPT_NR32;
            const float *bp = ctx->ap + (size_t)tp.bj * panel_sz;
            syrk_add_f32_tile(ap, bp, ctx->G + i0 * ctx->n + j0, ctx->n, rows,
                              cols, ctx->kc, ctx->accumulate);
        } else {
            const size_t j0 = (size_t)tp.bj * OPT_NR32;
            const size_t cols =
                ctx->k_rhs - j0 < OPT_NR32 ? ctx->k_rhs - j0 : OPT_NR32;
            const float *bp = ctx->bp + (size_t)tp.bj * panel_sz;
            syrk_add_f32_tile(ap, bp, ctx->C + i0 * ctx->k_rhs + j0, ctx->k_rhs,
                              rows, cols, ctx->kc, ctx->accumulate);
        }
    }
}

typedef struct pack_f32_ctx {
    const float *A;
    const float *B;
    float *ap;
    float *bp;
    size_t n;
    size_t k_rhs;
    size_t nb;
    size_t kb;
    size_t q0;
    size_t kc;
    uint32_t parts;
} pack_f32_ctx;

static void pack_ab_f32_part(void *vctx, uint32_t idx)
{
    pack_f32_ctx *c = (pack_f32_ctx *)vctx;
    const size_t q_beg = (c->kc * (size_t)idx) / (size_t)c->parts;
    const size_t q_end = (c->kc * (size_t)(idx + 1u)) / (size_t)c->parts;
    const size_t panel_sz = c->kc * OPT_MR32;
    for (size_t q = q_beg; q < q_end; q++) {
        const float *ar = c->A + (c->q0 + q) * c->n;
        for (size_t b = 0u; b < c->nb; b++) {
            float *dst = c->ap + b * panel_sz + q * OPT_MR32;
            const size_t j0 = b * OPT_MR32;
            if (j0 + OPT_MR32 <= c->n) {
                for (size_t u = 0u; u < OPT_MR32; u += 4u) {
                    vst1q_f32(dst + u, vld1q_f32(ar + j0 + u));
                }
            } else {
                const size_t rem = c->n - j0;
                for (size_t u = 0u; u < rem; u++) {
                    dst[u] = ar[j0 + u];
                }
                for (size_t u = rem; u < OPT_MR32; u++) {
                    dst[u] = 0.0f;
                }
            }
        }
        if (c->B != NULL) {
            const float *br = c->B + (c->q0 + q) * c->k_rhs;
            for (size_t r = 0u; r < c->kb; r++) {
                float *dst = c->bp + r * panel_sz + q * OPT_NR32;
                const size_t j0 = r * OPT_NR32;
                if (j0 + OPT_NR32 <= c->k_rhs) {
                    for (size_t u = 0u; u < OPT_NR32; u += 4u) {
                        vst1q_f32(dst + u, vld1q_f32(br + j0 + u));
                    }
                } else {
                    const size_t rem = c->k_rhs - j0;
                    for (size_t u = 0u; u < rem; u++) {
                        dst[u] = br[j0 + u];
                    }
                    for (size_t u = rem; u < OPT_NR32; u++) {
                        dst[u] = 0.0f;
                    }
                }
            }
        }
    }
}

static bm_status compute_gram_atb_f32(size_t m, size_t n, size_t k_rhs,
                                      const float *A, const float *B, float *G,
                                      float *C, uint32_t threads)
{
    if (bm_sme_present() && m >= 32u && n >= 32u && n <= 4096u) {
        const size_t nb = (n + OPT_MR32 - 1u) / OPT_MR32;
        const size_t kb = (B != NULL && k_rhs > 0u)
                              ? ((k_rhs + OPT_NR32 - 1u) / OPT_NR32)
                              : 0u;
        const size_t kc_cap = m < OPT_KC32 ? m : OPT_KC32;
        const size_t max_tasks = nb * (nb + 1u) / 2u + nb * kb;
        size_t sz_ap = align128(nb * kc_cap * OPT_MR32 * sizeof(float));
        size_t sz_bp = align128(kb * kc_cap * OPT_NR32 * sizeof(float));
        size_t sz_tk = align128(max_tasks * sizeof(syrk_task_pair));
        int slot = -1;
        uint8_t *buf =
            (uint8_t *)opt_scratch_borrow(sz_ap + sz_bp + sz_tk, &slot);
        if (buf == NULL) {
            return BM_ERR_MEMORY;
        }
        float *ap = (float *)buf;
        float *bp = kb > 0u ? (float *)(buf + sz_ap) : NULL;
        syrk_task_pair *tasks = (syrk_task_pair *)(buf + sz_ap + sz_bp);
        size_t nt = 0u;
        for (size_t bi = 0u; bi < nb; bi++) {
            for (size_t bj = 0u; bj <= bi; bj++) {
                tasks[nt++] = (syrk_task_pair){(uint16_t)bi, (uint16_t)bj, 0u};
            }
        }
        for (size_t bi = 0u; bi < nb; bi++) {
            for (size_t r = 0u; r < kb; r++) {
                tasks[nt++] = (syrk_task_pair){(uint16_t)bi, (uint16_t)r, 1u};
            }
        }
        const uint32_t pack_t = resolve_threads(threads, kc_cap, 32u);
        const uint32_t sme_t = nt >= 4u ? sme_span_threads(threads) : 1u;
        for (size_t q0 = 0u; q0 < m; q0 += kc_cap) {
            const size_t kc = m - q0 < kc_cap ? m - q0 : kc_cap;
            pack_f32_ctx pctx = {A,  B,  ap, bp, n, k_rhs, nb,
                                 kb, q0, kc, pack_t};
            if (pack_t > 1u && kc >= 64u) {
                bm_sme_pool_run(pack_ab_f32_part, &pctx, pack_t);
            } else {
                pctx.parts = 1u;
                pack_ab_f32_part(&pctx, 0u);
            }
            syrk_f32_ctx sctx = {ap,  bp, G,  C,          n,
                                 k_rhs, nb, kb, kc,       q0 > 0u,
                                 tasks, nt, 0u};
            if (sme_t > 1u) {
                bm_sme_pool_run(syrk_atb_f32_worker, &sctx, sme_t);
            } else {
                syrk_atb_f32_worker(&sctx, 0u);
            }
        }
        opt_scratch_release(slot, buf);
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = i + 1u; j < n; j++) {
                G[i * n + j] = G[j * n + i];
            }
        }
        return BM_OK;
    }

    memset(G, 0, n * n * sizeof(float));
    if (B != NULL && C != NULL) {
        memset(C, 0, n * k_rhs * sizeof(float));
    }
    for (size_t q = 0u; q < m; q++) {
        const float *ar = A + q * n;
        for (size_t i = 0u; i < n; i++) {
            const float ai = ar[i];
            float32x4_t vai = vdupq_n_f32(ai);
            float *gi = G + i * n;
            size_t j = 0u;
            for (; j + 4u <= i + 1u; j += 4u) {
                vst1q_f32(gi + j,
                          vfmaq_f32(vld1q_f32(gi + j), vai, vld1q_f32(ar + j)));
            }
            for (; j <= i; j++) {
                gi[j] = fmaf(ai, ar[j], gi[j]);
            }
            if (B != NULL && C != NULL) {
                const float *br = B + q * k_rhs;
                float *ci = C + i * k_rhs;
                size_t r = 0u;
                for (; r + 4u <= k_rhs; r += 4u) {
                    vst1q_f32(ci + r, vfmaq_f32(vld1q_f32(ci + r), vai,
                                                vld1q_f32(br + r)));
                }
                for (; r < k_rhs; r++) {
                    ci[r] = fmaf(ai, br[r], ci[r]);
                }
            }
        }
    }
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = i + 1u; j < n; j++) {
            G[i * n + j] = G[j * n + i];
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Normal-Mode NEON Small Dense Linear Algebra Helpers (FP32 & FP64)
// ---------------------------------------------------------------------------

static inline float neon_dot_f32(const float *a, const float *b, size_t n)
{
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
    }
    s0 = vaddq_f32(s0, s1);
    for (; i + 4u <= n; i += 4u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float acc = vaddvq_f32(s0);
    for (; i < n; i++) {
        acc = fmaf(a[i], b[i], acc);
    }
    return acc;
}

static inline double neon_dot_f64(const double *a, const double *b, size_t n)
{
    float64x2_t s0 = vdupq_n_f64(0.0);
    float64x2_t s1 = vdupq_n_f64(0.0);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        s0 = vfmaq_f64(s0, vld1q_f64(a + i), vld1q_f64(b + i));
        s1 = vfmaq_f64(s1, vld1q_f64(a + i + 2u), vld1q_f64(b + i + 2u));
    }
    s0 = vaddq_f64(s0, s1);
    for (; i + 2u <= n; i += 2u) {
        s0 = vfmaq_f64(s0, vld1q_f64(a + i), vld1q_f64(b + i));
    }
    double acc = vaddvq_f64(s0);
    for (; i < n; i++) {
        acc = fma(a[i], b[i], acc);
    }
    return acc;
}

static inline void neon_axpy_f32(float alpha, const float *x, float *y,
                                 size_t n)
{
    float32x4_t va = vdupq_n_f32(alpha);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
        vst1q_f32(y + i + 4u, vfmaq_f32(vld1q_f32(y + i + 4u), va,
                                        vld1q_f32(x + i + 4u)));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
    }
    for (; i < n; i++) {
        y[i] = fmaf(alpha, x[i], y[i]);
    }
}

static inline void neon_axpy_f64(double alpha, const double *x, double *y,
                                 size_t n)
{
    float64x2_t va = vdupq_n_f64(alpha);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        vst1q_f64(y + i, vfmaq_f64(vld1q_f64(y + i), va, vld1q_f64(x + i)));
        vst1q_f64(y + i + 2u, vfmaq_f64(vld1q_f64(y + i + 2u), va,
                                        vld1q_f64(x + i + 2u)));
    }
    for (; i + 2u <= n; i += 2u) {
        vst1q_f64(y + i, vfmaq_f64(vld1q_f64(y + i), va, vld1q_f64(x + i)));
    }
    for (; i < n; i++) {
        y[i] = fma(alpha, x[i], y[i]);
    }
}

// In-place lower-triangular Cholesky L * L^T = A (row-major n x n).
// Returns 0 on success, >0 (1-based index) on non-SPD or non-finite pivot.
static int small_chol_f32(float *A, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        float *ai = A + i * n;
        for (size_t j = 0u; j < i; j++) {
            float *aj = A + j * n;
            float s = ai[j] - neon_dot_f32(ai, aj, j);
            ai[j] = s / aj[j];
        }
        float d = ai[i] - neon_dot_f32(ai, ai, i);
        if (!(d > 0.0f) || !isfinite(d)) {
            return (int)(i + 1u);
        }
        ai[i] = sqrtf(d);
    }
    return 0;
}

static int small_chol_f64(double *A, size_t n)
{
    // Blocked right-looking Cholesky for n >= 32 (4x faster on 128..512 BPP).
    const size_t nb = 16u;
    for (size_t k = 0u; k < n; k += nb) {
        const size_t jb = n - k < nb ? n - k : nb;
        // Factor diagonal block A[k..k+jb, k..k+jb]
        for (size_t i = 0u; i < jb; i++) {
            double *ai = A + (k + i) * n + k;
            for (size_t j = 0u; j < i; j++) {
                double *aj = A + (k + j) * n + k;
                ai[j] = (ai[j] - neon_dot_f64(ai, aj, j)) / aj[j];
            }
            double d = ai[i] - neon_dot_f64(ai, ai, i);
            if (!(d > 0.0) || !isfinite(d)) {
                return (int)(k + i + 1u);
            }
            ai[i] = sqrt(d);
        }
        const size_t r0 = k + jb;
        if (r0 >= n) {
            break;
        }
        // Solve panel A[r0..n, k..k+jb] = A_panel * L_kk^{-T}
        for (size_t i = r0; i < n; i++) {
            double *ai = A + i * n + k;
            for (size_t j = 0u; j < jb; j++) {
                const double *lj = A + (k + j) * n + k;
                ai[j] = (ai[j] - neon_dot_f64(ai, lj, j)) / lj[j];
            }
        }
        // Trailing symmetric rank-jb update: A[i, j] -= L[i, k..k+jb] . L[j, k..k+jb]
        for (size_t i = r0; i < n; i++) {
            const double *li = A + i * n + k;
            double *ai = A + i * n;
            size_t j = r0;
            for (; j + 4u <= i + 1u; j += 4u) {
                const double *lj0 = A + (j + 0u) * n + k;
                const double *lj1 = A + (j + 1u) * n + k;
                const double *lj2 = A + (j + 2u) * n + k;
                const double *lj3 = A + (j + 3u) * n + k;
                float64x2_t d0 = vdupq_n_f64(0.0);
                float64x2_t d1 = vdupq_n_f64(0.0);
                float64x2_t d2 = vdupq_n_f64(0.0);
                float64x2_t d3 = vdupq_n_f64(0.0);
                size_t p = 0u;
                for (; p + 2u <= jb; p += 2u) {
                    float64x2_t vi = vld1q_f64(li + p);
                    d0 = vfmaq_f64(d0, vi, vld1q_f64(lj0 + p));
                    d1 = vfmaq_f64(d1, vi, vld1q_f64(lj1 + p));
                    d2 = vfmaq_f64(d2, vi, vld1q_f64(lj2 + p));
                    d3 = vfmaq_f64(d3, vi, vld1q_f64(lj3 + p));
                }
                double s0 = vaddvq_f64(d0), s1 = vaddvq_f64(d1);
                double s2 = vaddvq_f64(d2), s3 = vaddvq_f64(d3);
                for (; p < jb; p++) {
                    double vp = li[p];
                    s0 = fma(vp, lj0[p], s0);
                    s1 = fma(vp, lj1[p], s1);
                    s2 = fma(vp, lj2[p], s2);
                    s3 = fma(vp, lj3[p], s3);
                }
                ai[j + 0u] -= s0;
                ai[j + 1u] -= s1;
                ai[j + 2u] -= s2;
                ai[j + 3u] -= s3;
            }
            for (; j <= i; j++) {
                ai[j] -= neon_dot_f64(li, A + j * n + k, jb);
            }
        }
    }
    return 0;
}

// Blocked FP64 Cholesky with SME2 FMOPA trailing SYRK update (pack_buf >= align16(n)*32 doubles)
static int small_chol_sme_f64(double *A, size_t n, double *pack_buf)
{
    if (!bm_sme_f64_present() || n < 48u || pack_buf == NULL) {
        return small_chol_f64(A, n);
    }
    const size_t nb = 32u;
    double inv_d[32];
    for (size_t k = 0u; k < n; k += nb) {
        const size_t jb = (n - k < nb) ? (n - k) : nb;
        for (size_t i = 0u; i < jb; i++) {
            double *ai = A + (k + i) * n + k;
            for (size_t j = 0u; j < i; j++) {
                double *aj = A + (k + j) * n + k;
                ai[j] = (ai[j] - neon_dot_f64(ai, aj, j)) * inv_d[j];
            }
            double d = ai[i] - neon_dot_f64(ai, ai, i);
            if (!(d > 0.0) || !isfinite(d)) {
                return (int)(k + i + 1u);
            }
            double lii = sqrt(d);
            ai[i] = lii;
            inv_d[i] = 1.0 / lii;
        }
        const size_t r0 = k + jb;
        if (r0 >= n) break;
        const size_t rows = n - r0;

        // 4-row-unrolled NEON panel TRSM: L21 = A21 * L11^{-T}
        size_t i = r0;
        for (; i + 4u <= n; i += 4u) {
            double *a0 = A + (i + 0u) * n + k;
            double *a1 = A + (i + 1u) * n + k;
            double *a2 = A + (i + 2u) * n + k;
            double *a3 = A + (i + 3u) * n + k;
            for (size_t j = 0u; j < jb; j++) {
                const double *lj = A + (k + j) * n + k;
                float64x2_t d0 = vdupq_n_f64(0.0), d1 = vdupq_n_f64(0.0);
                float64x2_t d2 = vdupq_n_f64(0.0), d3 = vdupq_n_f64(0.0);
                size_t p = 0u;
                for (; p + 2u <= j; p += 2u) {
                    float64x2_t vl = vld1q_f64(lj + p);
                    d0 = vfmaq_f64(d0, vld1q_f64(a0 + p), vl);
                    d1 = vfmaq_f64(d1, vld1q_f64(a1 + p), vl);
                    d2 = vfmaq_f64(d2, vld1q_f64(a2 + p), vl);
                    d3 = vfmaq_f64(d3, vld1q_f64(a3 + p), vl);
                }
                double s0 = vaddvq_f64(d0), s1 = vaddvq_f64(d1);
                double s2 = vaddvq_f64(d2), s3 = vaddvq_f64(d3);
                if (p < j) {
                    double ljp = lj[p];
                    s0 = fma(a0[p], ljp, s0);
                    s1 = fma(a1[p], ljp, s1);
                    s2 = fma(a2[p], ljp, s2);
                    s3 = fma(a3[p], ljp, s3);
                }
                double id = inv_d[j];
                a0[j] = (a0[j] - s0) * id;
                a1[j] = (a1[j] - s1) * id;
                a2[j] = (a2[j] - s2) * id;
                a3[j] = (a3[j] - s3) * id;
            }
        }
        for (; i < n; i++) {
            double *ai = A + i * n + k;
            for (size_t j = 0u; j < jb; j++) {
                const double *lj = A + (k + j) * n + k;
                ai[j] = (ai[j] - neon_dot_f64(ai, lj, j)) * inv_d[j];
            }
        }

        if (rows >= 32u) {
            // Pack L21[rows x jb] into transposed [nb_r][jb][16] panels
            const size_t nb_r = (rows + OPT_MR64 - 1u) / OPT_MR64;
            const size_t panel_sz = jb * OPT_MR64;
            for (size_t bi = 0u; bi < nb_r; bi++) {
                double *dst = pack_buf + bi * panel_sz;
                const size_t row_base = r0 + bi * OPT_MR64;
                const size_t r_cnt =
                    (n - row_base < OPT_MR64) ? (n - row_base) : OPT_MR64;
                for (size_t p = 0u; p < jb; p++) {
                    double *dp = dst + p * OPT_MR64;
                    size_t r = 0u;
                    for (; r < r_cnt; r++) {
                        dp[r] = A[(row_base + r) * n + (k + p)];
                    }
                    for (; r < OPT_MR64; r++) dp[r] = 0.0;
                }
            }
            chol_syrk_sub_f64_sme(pack_buf, nb_r, rows, jb,
                                  A + r0 * n + r0, n);
        } else {
            for (size_t ii = r0; ii < n; ii++) {
                const double *li = A + ii * n + k;
                double *ai = A + ii * n;
                for (size_t jj = r0; jj <= ii; jj++) {
                    ai[jj] -= neon_dot_f64(li, A + jj * n + k, jb);
                }
            }
        }
    }
    return 0;
}

static inline void chol_solve_vec_f32(const float *L, const float *LT,
                                      size_t n, float *x)
{
    for (size_t i = 0u; i < n; i++) {
        const float *li = L + i * n;
        x[i] = (x[i] - neon_dot_f32(li, x, i)) / li[i];
    }
    if (LT != NULL) {
        for (size_t ii = n; ii > 0u; ii--) {
            const size_t i = ii - 1u;
            const float *lti = LT + i * n;
            float s = (i + 1u < n) ? neon_dot_f32(lti + i + 1u, x + i + 1u,
                                                  n - i - 1u)
                                   : 0.0f;
            x[i] = (x[i] - s) / lti[i];
        }
    } else {
        for (size_t ii = n; ii > 0u; ii--) {
            const size_t i = ii - 1u;
            float xi = x[i] / L[i * n + i];
            x[i] = xi;
            neon_axpy_f32(-xi, L + i * n, x, i);
        }
    }
}

static inline void chol_solve_vec_f64(const double *L, const double *LT,
                                      size_t n, double *x)
{
    for (size_t i = 0u; i < n; i++) {
        const double *li = L + i * n;
        x[i] = (x[i] - neon_dot_f64(li, x, i)) / li[i];
    }
    if (LT != NULL) {
        for (size_t ii = n; ii > 0u; ii--) {
            const size_t i = ii - 1u;
            const double *lti = LT + i * n;
            double s = (i + 1u < n) ? neon_dot_f64(lti + i + 1u, x + i + 1u,
                                                   n - i - 1u)
                                    : 0.0;
            x[i] = (x[i] - s) / lti[i];
        }
    } else {
        for (size_t ii = n; ii > 0u; ii--) {
            const size_t i = ii - 1u;
            double xi = x[i] / L[i * n + i];
            x[i] = xi;
            neon_axpy_f64(-xi, L + i * n, x, i);
        }
    }
}

// Small matrix C[M, N] = A[M, K] * B[K, N] (NEON 4-row-blocked FP32/FP64)
static void small_gemm_nn_f32(size_t M, size_t N, size_t K, const float *A,
                              const float *B, float *C)
{
    memset(C, 0, M * N * sizeof(float));
    size_t i = 0u;
    for (; i + 4u <= M; i += 4u) {
        const float *a0 = A + (i + 0u) * K;
        const float *a1 = A + (i + 1u) * K;
        const float *a2 = A + (i + 2u) * K;
        const float *a3 = A + (i + 3u) * K;
        float *c0 = C + (i + 0u) * N;
        float *c1 = C + (i + 1u) * N;
        float *c2 = C + (i + 2u) * N;
        float *c3 = C + (i + 3u) * N;
        for (size_t k = 0u; k < K; k++) {
            const float *bk = B + k * N;
            float32x4_t v0 = vdupq_n_f32(a0[k]);
            float32x4_t v1 = vdupq_n_f32(a1[k]);
            float32x4_t v2 = vdupq_n_f32(a2[k]);
            float32x4_t v3 = vdupq_n_f32(a3[k]);
            size_t j = 0u;
            for (; j + 4u <= N; j += 4u) {
                float32x4_t b = vld1q_f32(bk + j);
                vst1q_f32(c0 + j, vfmaq_f32(vld1q_f32(c0 + j), v0, b));
                vst1q_f32(c1 + j, vfmaq_f32(vld1q_f32(c1 + j), v1, b));
                vst1q_f32(c2 + j, vfmaq_f32(vld1q_f32(c2 + j), v2, b));
                vst1q_f32(c3 + j, vfmaq_f32(vld1q_f32(c3 + j), v3, b));
            }
            for (; j < N; j++) {
                float b = bk[j];
                c0[j] = fmaf(a0[k], b, c0[j]);
                c1[j] = fmaf(a1[k], b, c1[j]);
                c2[j] = fmaf(a2[k], b, c2[j]);
                c3[j] = fmaf(a3[k], b, c3[j]);
            }
        }
    }
    for (; i < M; i++) {
        const float *ai = A + i * K;
        float *ci = C + i * N;
        for (size_t k = 0u; k < K; k++) {
            neon_axpy_f32(ai[k], B + k * N, ci, N);
        }
    }
}

// Small matrix C[M, N] = A[M, K] * B[N, K]^T (optional + D[M, N])
static void small_gemm_nt_f32(size_t M, size_t N, size_t K, const float *A,
                              const float *B, const float *D, float *C)
{
    for (size_t i = 0u; i < M; i++) {
        const float *ai = A + i * K;
        float *ci = C + i * N;
        const float *di = D != NULL ? D + i * N : NULL;
        size_t j = 0u;
        for (; j + 4u <= N; j += 4u) {
            const float *b0 = B + (j + 0u) * K;
            const float *b1 = B + (j + 1u) * K;
            const float *b2 = B + (j + 2u) * K;
            const float *b3 = B + (j + 3u) * K;
            float32x4_t s0 = vdupq_n_f32(0.0f);
            float32x4_t s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f);
            float32x4_t s3 = vdupq_n_f32(0.0f);
            size_t k = 0u;
            for (; k + 4u <= K; k += 4u) {
                float32x4_t va = vld1q_f32(ai + k);
                s0 = vfmaq_f32(s0, va, vld1q_f32(b0 + k));
                s1 = vfmaq_f32(s1, va, vld1q_f32(b1 + k));
                s2 = vfmaq_f32(s2, va, vld1q_f32(b2 + k));
                s3 = vfmaq_f32(s3, va, vld1q_f32(b3 + k));
            }
            float r0 = vaddvq_f32(s0), r1 = vaddvq_f32(s1);
            float r2 = vaddvq_f32(s2), r3 = vaddvq_f32(s3);
            for (; k < K; k++) {
                float ak = ai[k];
                r0 = fmaf(ak, b0[k], r0);
                r1 = fmaf(ak, b1[k], r1);
                r2 = fmaf(ak, b2[k], r2);
                r3 = fmaf(ak, b3[k], r3);
            }
            if (di != NULL) {
                ci[j + 0u] = r0 + di[j + 0u];
                ci[j + 1u] = r1 + di[j + 1u];
                ci[j + 2u] = r2 + di[j + 2u];
                ci[j + 3u] = r3 + di[j + 3u];
            } else {
                ci[j + 0u] = r0;
                ci[j + 1u] = r1;
                ci[j + 2u] = r2;
                ci[j + 3u] = r3;
            }
        }
        for (; j < N; j++) {
            float r = neon_dot_f32(ai, B + j * K, K);
            ci[j] = di != NULL ? (r + di[j]) : r;
        }
    }
}

static void small_gemm_nn_f64(size_t M, size_t N, size_t K, const double *A,
                              const double *B, double *C)
{
    memset(C, 0, M * N * sizeof(double));
    size_t i = 0u;
    for (; i + 2u <= M; i += 2u) {
        const double *a0 = A + (i + 0u) * K;
        const double *a1 = A + (i + 1u) * K;
        double *c0 = C + (i + 0u) * N;
        double *c1 = C + (i + 1u) * N;
        for (size_t k = 0u; k < K; k++) {
            const double *bk = B + k * N;
            float64x2_t v0 = vdupq_n_f64(a0[k]);
            float64x2_t v1 = vdupq_n_f64(a1[k]);
            size_t j = 0u;
            for (; j + 2u <= N; j += 2u) {
                float64x2_t b = vld1q_f64(bk + j);
                vst1q_f64(c0 + j, vfmaq_f64(vld1q_f64(c0 + j), v0, b));
                vst1q_f64(c1 + j, vfmaq_f64(vld1q_f64(c1 + j), v1, b));
            }
            for (; j < N; j++) {
                double b = bk[j];
                c0[j] = fma(a0[k], b, c0[j]);
                c1[j] = fma(a1[k], b, c1[j]);
            }
        }
    }
    for (; i < M; i++) {
        const double *ai = A + i * K;
        double *ci = C + i * N;
        for (size_t k = 0u; k < K; k++) {
            neon_axpy_f64(ai[k], B + k * N, ci, N);
        }
    }
}

static void small_gemm_nt_f64(size_t M, size_t N, size_t K, const double *A,
                              const double *B, const double *D, double *C)
{
    for (size_t i = 0u; i < M; i++) {
        const double *ai = A + i * K;
        double *ci = C + i * N;
        const double *di = D != NULL ? D + i * N : NULL;
        size_t j = 0u;
        for (; j + 2u <= N; j += 2u) {
            const double *b0 = B + (j + 0u) * K;
            const double *b1 = B + (j + 1u) * K;
            float64x2_t s0 = vdupq_n_f64(0.0);
            float64x2_t s1 = vdupq_n_f64(0.0);
            size_t k = 0u;
            for (; k + 2u <= K; k += 2u) {
                float64x2_t va = vld1q_f64(ai + k);
                s0 = vfmaq_f64(s0, va, vld1q_f64(b0 + k));
                s1 = vfmaq_f64(s1, va, vld1q_f64(b1 + k));
            }
            double r0 = vaddvq_f64(s0), r1 = vaddvq_f64(s1);
            for (; k < K; k++) {
                double ak = ai[k];
                r0 = fma(ak, b0[k], r0);
                r1 = fma(ak, b1[k], r1);
            }
            if (di != NULL) {
                ci[j + 0u] = r0 + di[j + 0u];
                ci[j + 1u] = r1 + di[j + 1u];
            } else {
                ci[j + 0u] = r0;
                ci[j + 1u] = r1;
            }
        }
        for (; j < N; j++) {
            double r = neon_dot_f64(ai, B + j * K, K);
            ci[j] = di != NULL ? (r + di[j]) : r;
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Batched & Large Convex QP via Operator-Splitting ADMM (FP32 & FP64)
// ---------------------------------------------------------------------------

static inline double clamp_d(double v, double lo, double hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline float clamp_f(float v, float lo, float hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline double qp_default_rho_f32(const float *P, const float *A,
                                        uint32_t n, uint32_t m, double req_rho)
{
    if (req_rho > 0.0) {
        return req_rho;
    }
    double tr = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        tr += (double)P[(size_t)i * n + i];
    }
    double mean_p = tr / (double)n;
    double mean_a = 1.0;
    if (m > 0u && A != NULL) {
        double a2 = 0.0;
        const size_t mn = (size_t)m * n;
        for (size_t k = 0u; k < mn; k++) {
            double v = (double)A[k];
            a2 += v * v;
        }
        mean_a = a2 / (double)m;
        if (!(mean_a > 0.05) || !isfinite(mean_a)) {
            mean_a = 0.05;
        }
    }
    if (!(mean_p > 0.0) || !isfinite(mean_p)) {
        return clamp_d(1.0 / mean_a, 0.1, 1000.0);
    }
    return clamp_d(mean_p / mean_a, 0.1, 1000.0);
}

static inline double qp_default_rho_f64(const double *P, const double *A,
                                        uint32_t n, uint32_t m, double req_rho)
{
    if (req_rho > 0.0) {
        return req_rho;
    }
    double tr = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        tr += P[(size_t)i * n + i];
    }
    double mean_p = tr / (double)n;
    double mean_a = 1.0;
    if (m > 0u && A != NULL) {
        double a2 = 0.0;
        const size_t mn = (size_t)m * n;
        for (size_t k = 0u; k < mn; k++) {
            a2 += A[k] * A[k];
        }
        mean_a = a2 / (double)m;
        if (!(mean_a > 0.05) || !isfinite(mean_a)) {
            mean_a = 0.05;
        }
    }
    if (!(mean_p > 0.0) || !isfinite(mean_p)) {
        return clamp_d(1.0 / mean_a, 0.1, 1000.0);
    }
    return clamp_d(mean_p / mean_a, 0.1, 1000.0);
}

static void form_kkt_small_f32(uint32_t n, uint32_t m, const float *P,
                               const float *A, float sigma_diag, float rho,
                               float *L, float *LT)
{
    for (uint32_t i = 0u; i < n; i++) {
        float *li = L + (size_t)i * n;
        for (uint32_t j = 0u; j <= i; j++) {
            li[j] = 0.5f * (P[(size_t)i * n + j] + P[(size_t)j * n + i]);
        }
        li[i] += sigma_diag;
    }
    if (m > 0u && rho > 0.0f) {
        for (uint32_t row = 0u; row < m; row++) {
            const float *ar = A + (size_t)row * n;
            for (uint32_t i = 0u; i < n; i++) {
                float rai = rho * ar[i];
                if (rai == 0.0f) {
                    continue;
                }
                float32x4_t v = vdupq_n_f32(rai);
                float *li = L + (size_t)i * n;
                uint32_t j = 0u;
                for (; j + 4u <= i + 1u; j += 4u) {
                    vst1q_f32(li + j,
                              vfmaq_f32(vld1q_f32(li + j), v, vld1q_f32(ar + j)));
                }
                for (; j <= i; j++) {
                    li[j] = fmaf(rai, ar[j], li[j]);
                }
            }
        }
    }
    (void)LT;
}

static void transpose_lower_f32(const float *L, float *LT, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = i; j < n; j++) {
            LT[(size_t)i * n + j] = L[(size_t)j * n + i];
        }
    }
}

static void transpose_lower_f64(const double *L, double *LT, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = i; j < n; j++) {
            LT[(size_t)i * n + j] = L[(size_t)j * n + i];
        }
    }
}

typedef struct qp_batch_f32_ctx {
    const bm_opt_qp_desc *d;
    const float *P;
    const float *q;
    const float *A;
    const float *l;
    const float *u;
    const float *lb;
    const float *ub;
    float *x_out;
    float *y_out;
    uint32_t b_start;
    uint32_t b_end;
    uint8_t *ws_base;
    size_t ws_stride;
    _Atomic uint32_t next_b;
    _Atomic int first_err;
    uint32_t *t_iters;
    uint32_t *t_conv;
    double *t_rp;
    double *t_rd;
} qp_batch_f32_ctx;

static bm_status solve_one_qp_f32(const bm_opt_qp_desc *d, const float *P,
                                  const float *q, const float *A,
                                  const float *l, const float *u,
                                  const float *lb, const float *ub,
                                  float *x_out, float *y_out, uint8_t *ws,
                                  uint32_t *iters_out, uint32_t *conv_out,
                                  double *rp_out, double *rd_out)
{
    const uint32_t n = d->n;
    const uint32_t m = d->m;
    const int has_box = (lb != NULL || ub != NULL);
    const uint32_t max_iters = d->max_iters > 0u ? d->max_iters : 250u;
    const uint32_t chk_iv = d->check_interval > 0u ? d->check_interval : 25u;
    const float sigma = d->sigma > 0.0 ? (float)d->sigma : 1e-6f;
    const float alpha = d->alpha > 0.0 ? (float)d->alpha : 1.6f;
    const double eps_abs = d->eps_abs > 0.0 ? d->eps_abs : 1e-4;
    const double eps_rel = d->eps_rel > 0.0 ? d->eps_rel : 1e-4;

    // Validate bounds on this problem.
    for (uint32_t i = 0u; i < m; i++) {
        if (isnan(l[i]) || isnan(u[i]) || l[i] > u[i]) {
            return BM_ERR_ARG;
        }
    }
    if (has_box) {
        for (uint32_t j = 0u; j < n; j++) {
            float lo = lb != NULL ? lb[j] : -INFINITY;
            float hi = ub != NULL ? ub[j] : INFINITY;
            if (isnan(lo) || isnan(hi) || lo > hi) {
                return BM_ERR_ARG;
            }
        }
    }

    size_t off = 0u;
    float *L = (float *)(ws + off);
    off += align64((size_t)n * n * sizeof(float));
    float *LT = (float *)(ws + off);
    off += align64((size_t)n * n * sizeof(float));
    float *x = (float *)(ws + off);
    off += align64((size_t)n * sizeof(float));
    float *xt = (float *)(ws + off);
    off += align64((size_t)n * sizeof(float));
    float *g_next = (float *)(ws + off);
    off += align64((size_t)n * sizeof(float));
    float *zb = (float *)(ws + off);
    off += align64((size_t)n * sizeof(float));
    float *yb = (float *)(ws + off);
    off += align64((size_t)n * sizeof(float));
    float *zc = (float *)(ws + off);
    off += align64((size_t)(m > 0u ? m : 1u) * sizeof(float));
    float *yc = (float *)(ws + off);

    // Unconstrained fast path: direct SPD Cholesky solve P x = -q.
    if (m == 0u && !has_box) {
        form_kkt_small_f32(n, 0u, P, NULL, 0.0f, 0.0f, L, LT);
        if (small_chol_f32(L, n) == 0) {
            transpose_lower_f32(L, LT, n);
            for (uint32_t j = 0u; j < n; j++) {
                x[j] = -q[j];
            }
            chol_solve_vec_f32(L, LT, n, x);
            memcpy(x_out, x, (size_t)n * sizeof(float));
            double rd = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double px = 0.0;
                for (uint32_t j = 0u; j < n; j++) {
                    px += 0.5 * ((double)P[(size_t)i * n + j] +
                                 (double)P[(size_t)j * n + i]) *
                          (double)x[j];
                }
                double r = fabs(px + (double)q[i]);
                if (r > rd) rd = r;
            }
            *iters_out = 1u;
            *conv_out = 1u;
            *rp_out = 0.0;
            *rd_out = rd;
            return BM_OK;
        }
    }

    float rho = (float)qp_default_rho_f32(P, A, n, m, d->rho);
    float inv_rho = 1.0f / rho;
    float sigma_diag = sigma + (has_box ? rho : 0.0f);
    form_kkt_small_f32(n, m, P, A, sigma_diag, rho, L, LT);
    if (small_chol_f32(L, n) != 0) {
        return BM_ERR_ARG;
    }
    transpose_lower_f32(L, LT, n);

    memset(x, 0, (size_t)n * sizeof(float));
    memset(zb, 0, (size_t)n * sizeof(float));
    memset(yb, 0, (size_t)n * sizeof(float));
    memset(g_next, 0, (size_t)n * sizeof(float));
    if (m > 0u) {
        for (uint32_t i = 0u; i < m; i++) {
            zc[i] = clamp_f(0.0f, l[i], u[i]);
            yc[i] = 0.0f;
            if (zc[i] != 0.0f) {
                neon_axpy_f32(rho * zc[i], A + (size_t)i * n, g_next, n);
            }
        }
    }
    if (has_box) {
        for (uint32_t j = 0u; j < n; j++) {
            float lo = lb != NULL ? lb[j] : -INFINITY;
            float hi = ub != NULL ? ub[j] : INFINITY;
            zb[j] = clamp_f(0.0f, lo, hi);
        }
    }

    uint32_t iter_used = 0u;
    uint32_t converged = 0u;
    uint32_t refactors = 0u;
    double last_rp = 0.0, last_rd = 0.0;
    const float oma = 1.0f - alpha;

    for (uint32_t it = 0u; it < max_iters; it++) {
        iter_used = it + 1u;
        // 1. Assemble RHS r = sigma*x - q + g_next (+ rho*zb - yb)
        for (uint32_t j = 0u; j < n; j++) {
            float rhs = fmaf(sigma, x[j], -q[j]) + g_next[j];
            if (has_box) {
                rhs += fmaf(rho, zb[j], -yb[j]);
            }
            xt[j] = rhs;
        }
        chol_solve_vec_f32(L, LT, n, xt);

        // 2. Over-relax x and box constraints
        for (uint32_t j = 0u; j < n; j++) {
            x[j] = fmaf(alpha, xt[j], oma * x[j]);
        }
        if (has_box) {
            for (uint32_t j = 0u; j < n; j++) {
                float lo = lb != NULL ? lb[j] : -INFINITY;
                float hi = ub != NULL ? ub[j] : INFINITY;
                float vb = fmaf(alpha, xt[j], oma * zb[j]);
                float znew = clamp_f(vb + inv_rho * yb[j], lo, hi);
                yb[j] += rho * (vb - znew);
                zb[j] = znew;
            }
        }

        // 3. Single-pass row-fused Ax + projection + dual update + A^T w
        memset(g_next, 0, (size_t)n * sizeof(float));
        for (uint32_t i = 0u; i < m; i++) {
            const float *ar = A + (size_t)i * n;
            float ax = neon_dot_f32(ar, xt, n);
            float vc = fmaf(alpha, ax, oma * zc[i]);
            float znew = clamp_f(vc + inv_rho * yc[i], l[i], u[i]);
            float ynew = yc[i] + rho * (vc - znew);
            zc[i] = znew;
            yc[i] = ynew;
            float w = fmaf(rho, znew, -ynew);
            neon_axpy_f32(w, ar, g_next, n);
        }

        // 4. Exact KKT check at check_interval or final iteration
        if ((it + 1u) % chk_iv == 0u || it + 1u == max_iters) {
            double rp = 0.0, norm_ax = 0.0, norm_z = 0.0;
            // Compute exact A x and A^T y_c using x (use xt temporarily as A^T yc)
            memset(xt, 0, (size_t)n * sizeof(float));
            for (uint32_t i = 0u; i < m; i++) {
                const float *ar = A + (size_t)i * n;
                float ax = neon_dot_f32(ar, x, n);
                double v_lo = (double)l[i] - (double)ax;
                double v_hi = (double)ax - (double)u[i];
                double viol = v_lo > 0.0 ? v_lo : (v_hi > 0.0 ? v_hi : 0.0);
                double gap = fabs((double)ax - (double)zc[i]);
                if (viol > rp) rp = viol;
                if (gap > rp) rp = gap;
                if (fabs((double)ax) > norm_ax) norm_ax = fabs((double)ax);
                if (fabs((double)zc[i]) > norm_z) norm_z = fabs((double)zc[i]);
                neon_axpy_f32(yc[i], ar, xt, n);
            }
            if (has_box) {
                for (uint32_t j = 0u; j < n; j++) {
                    double lo = lb != NULL ? (double)lb[j] : -INFINITY;
                    double hi = ub != NULL ? (double)ub[j] : INFINITY;
                    double xj = (double)x[j];
                    double viol = lo - xj > 0.0 ? lo - xj
                                                : (xj - hi > 0.0 ? xj - hi : 0.0);
                    double gap = fabs(xj - (double)zb[j]);
                    if (viol > rp) rp = viol;
                    if (gap > rp) rp = gap;
                    if (fabs(xj) > norm_ax) norm_ax = fabs(xj);
                    if (fabs((double)zb[j]) > norm_z) norm_z = fabs((double)zb[j]);
                }
            }
            double rd = 0.0, norm_px = 0.0, norm_aty = 0.0, norm_q = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                float px = neon_dot_f32(P + (size_t)i * n, x, n);
                double aty = (double)xt[i] + (has_box ? (double)yb[i] : 0.0);
                double qi = (double)q[i];
                double r = fabs((double)px + qi + aty);
                if (r > rd) rd = r;
                if (fabs((double)px) > norm_px) norm_px = fabs((double)px);
                if (fabs(aty) > norm_aty) norm_aty = fabs(aty);
                if (fabs(qi) > norm_q) norm_q = fabs(qi);
            }
            double p_scale = norm_ax > norm_z ? norm_ax : norm_z;
            double d_scale = norm_px > norm_aty ? norm_px : norm_aty;
            if (norm_q > d_scale) d_scale = norm_q;
            last_rp = rp;
            last_rd = rd;
            if (rp <= eps_abs + eps_rel * p_scale &&
                rd <= eps_abs + eps_rel * d_scale) {
                converged = 1u;
                break;
            }
            if (d->adaptive_rho && refactors < 4u && it + 1u < max_iters &&
                rp > 1e-12 && rd > 1e-12) {
                double ep = rp / (p_scale > 1.0 ? p_scale : 1.0);
                double ed = rd / (d_scale > 1.0 ? d_scale : 1.0);
                double ratio = sqrt(ep / ed);
                if (ratio > 5.0 || ratio < 0.2) {
                    float rho_new =
                        (float)clamp_d((double)rho * ratio, 1e-4, 1e4);
                    if (fabsf(rho_new - rho) > 0.05f * rho) {
                        rho = rho_new;
                        inv_rho = 1.0f / rho;
                        sigma_diag = sigma + (has_box ? rho : 0.0f);
                        form_kkt_small_f32(n, m, P, A, sigma_diag, rho, L, LT);
                        if (small_chol_f32(L, n) != 0) {
                            return BM_ERR_NONFINITE;
                        }
                        transpose_lower_f32(L, LT, n);
                        memset(g_next, 0, (size_t)n * sizeof(float));
                        for (uint32_t i = 0u; i < m; i++) {
                            float w = fmaf(rho, zc[i], -yc[i]);
                            neon_axpy_f32(w, A + (size_t)i * n, g_next, n);
                        }
                        refactors++;
                    }
                }
            }
        }
    }

    memcpy(x_out, x, (size_t)n * sizeof(float));
    if (y_out != NULL && m > 0u) {
        memcpy(y_out, yc, (size_t)m * sizeof(float));
    }
    *iters_out = iter_used;
    *conv_out = converged;
    *rp_out = last_rp;
    *rd_out = last_rd;
    return BM_OK;
}

static void qp_batch_f32_worker(void *vctx, uint32_t tid)
{
    qp_batch_f32_ctx *c = (qp_batch_f32_ctx *)vctx;
    uint8_t *ws = c->ws_base + (size_t)tid * c->ws_stride;
    const uint32_t n = c->d->n;
    const uint32_t m = c->d->m;
    const size_t p_stride = c->d->shared_pa ? 0u : (size_t)n * n;
    const size_t a_stride = c->d->shared_pa ? 0u : (size_t)m * n;

    uint32_t max_it = 0u, conv = 0u;
    double max_rp = 0.0, max_rd = 0.0;
    for (;;) {
        if (atomic_load_explicit(&c->first_err, memory_order_relaxed) != 0) {
            break;
        }
        uint32_t b =
            atomic_fetch_add_explicit(&c->next_b, 1u, memory_order_relaxed);
        if (b >= c->b_end) {
            break;
        }
        uint32_t it = 0u, cv = 0u;
        double rp = 0.0, rd = 0.0;
        bm_status st = solve_one_qp_f32(
            c->d, c->P + (size_t)b * p_stride, c->q + (size_t)b * n,
            m > 0u ? (c->A + (size_t)b * a_stride) : NULL,
            m > 0u ? (c->l + (size_t)b * m) : NULL,
            m > 0u ? (c->u + (size_t)b * m) : NULL,
            c->lb != NULL ? (c->lb + (size_t)b * n) : NULL,
            c->ub != NULL ? (c->ub + (size_t)b * n) : NULL,
            c->x_out + (size_t)b * n,
            (c->y_out != NULL && m > 0u) ? (c->y_out + (size_t)b * m) : NULL,
            ws, &it, &cv, &rp, &rd);
        if (st != BM_OK) {
            int expected = 0;
            atomic_compare_exchange_strong(&c->first_err, &expected, (int)st);
            break;
        }
        if (it > max_it) max_it = it;
        conv += cv;
        if (rp > max_rp) max_rp = rp;
        if (rd > max_rd) max_rd = rd;
    }
    c->t_iters[tid] = max_it;
    c->t_conv[tid] = conv;
    c->t_rp[tid] = max_rp;
    c->t_rd[tid] = max_rd;
}

// Large single dense QP (batch == 1, n > 256) using Dual-SME2 SYRK + LAPACK POTRF/POTRS.
static bm_status solve_large_qp_f32(const bm_opt_qp_desc *d, const float *P,
                                    const float *q, const float *A,
                                    const float *l, const float *u,
                                    const float *lb, const float *ub,
                                    float *x_out, float *y_out,
                                    bm_opt_qp_info *info_out, uint32_t threads)
{
    const uint32_t n = d->n;
    const uint32_t m = d->m;
    const int has_box = (lb != NULL || ub != NULL);
    for (uint32_t i = 0u; i < m; i++) {
        if (isnan(l[i]) || isnan(u[i]) || l[i] > u[i]) {
            return BM_ERR_ARG;
        }
    }
    if (has_box) {
        for (uint32_t j = 0u; j < n; j++) {
            float lo = lb != NULL ? lb[j] : -INFINITY;
            float hi = ub != NULL ? ub[j] : INFINITY;
            if (isnan(lo) || isnan(hi) || lo > hi) {
                return BM_ERR_ARG;
            }
        }
    }

    const uint32_t max_iters = d->max_iters > 0u ? d->max_iters : 250u;
    const uint32_t chk_iv = d->check_interval > 0u ? d->check_interval : 25u;
    const float sigma = d->sigma > 0.0 ? (float)d->sigma : 1e-6f;
    const float alpha = d->alpha > 0.0 ? (float)d->alpha : 1.6f;
    const double eps_abs = d->eps_abs > 0.0 ? d->eps_abs : 1e-4;
    const double eps_rel = d->eps_rel > 0.0 ? d->eps_rel : 1e-4;
    float rho = (float)qp_default_rho_f32(P, A, n, m, d->rho);
    float inv_rho = 1.0f / rho;
    float sigma_diag = sigma + (has_box ? rho : 0.0f);

    size_t sz_M = align128((size_t)n * n * sizeof(float));
    size_t sz_G = m > 0u ? align128((size_t)n * n * sizeof(float)) : 0u;
    size_t sz_vec = align128((size_t)n * sizeof(float));
    size_t sz_mvec = align128((size_t)(m > 0u ? m : 1u) * sizeof(float));
    size_t total = sz_M + sz_G + 5u * sz_vec + 2u * sz_mvec;
    int slot = -1;
    uint8_t *ws = (uint8_t *)opt_scratch_borrow(total, &slot);
    if (ws == NULL) {
        return BM_ERR_MEMORY;
    }
    size_t off = 0u;
    float *M = (float *)(ws + off);
    off += sz_M;
    float *G = m > 0u ? (float *)(ws + off) : NULL;
    off += sz_G;
    float *x = (float *)(ws + off);
    off += sz_vec;
    float *xt = (float *)(ws + off);
    off += sz_vec;
    float *g_next = (float *)(ws + off);
    off += sz_vec;
    float *zb = (float *)(ws + off);
    off += sz_vec;
    float *yb = (float *)(ws + off);
    off += sz_vec;
    float *zc = (float *)(ws + off);
    off += sz_mvec;
    float *yc = (float *)(ws + off);

    if (m > 0u) {
        bm_status st = compute_gram_atb_f32(m, n, 0u, A, NULL, G, NULL, threads);
        if (st != BM_OK) {
            opt_scratch_release(slot, ws);
            return st;
        }
    }
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j <= i; j++) {
            float pij = 0.5f * (P[i * n + j] + P[j * n + i]);
            float v = m > 0u ? fmaf(rho, G[i * n + j], pij) : pij;
            if (i == j) v += sigma_diag;
            M[i * n + j] = v;
        }
    }
    int32_t info = 0;
    bm_status st = bm_cpu_spotrf(BM_LAPACK_LOWER, n, M, n, &info, threads);
    if (st != BM_OK || info != 0) {
        opt_scratch_release(slot, ws);
        return info != 0 ? BM_ERR_ARG : st;
    }

    memset(x, 0, (size_t)n * sizeof(float));
    memset(zb, 0, (size_t)n * sizeof(float));
    memset(yb, 0, (size_t)n * sizeof(float));
    memset(g_next, 0, (size_t)n * sizeof(float));
    for (uint32_t i = 0u; i < m; i++) {
        zc[i] = clamp_f(0.0f, l[i], u[i]);
        yc[i] = 0.0f;
        if (zc[i] != 0.0f) {
            neon_axpy_f32(rho * zc[i], A + (size_t)i * n, g_next, n);
        }
    }
    if (has_box) {
        for (uint32_t j = 0u; j < n; j++) {
            zb[j] = clamp_f(0.0f, lb != NULL ? lb[j] : -INFINITY,
                            ub != NULL ? ub[j] : INFINITY);
        }
    }

    uint32_t iter_used = 0u, converged = 0u;
    double last_rp = 0.0, last_rd = 0.0;
    const float oma = 1.0f - alpha;
    for (uint32_t it = 0u; it < max_iters; it++) {
        iter_used = it + 1u;
        for (uint32_t j = 0u; j < n; j++) {
            float rhs = fmaf(sigma, x[j], -q[j]) + g_next[j];
            if (has_box) rhs += fmaf(rho, zb[j], -yb[j]);
            xt[j] = rhs;
        }
        st = bm_cpu_spotrs(BM_LAPACK_LOWER, n, 1u, M, n, xt, 1u, threads);
        if (st != BM_OK) {
            opt_scratch_release(slot, ws);
            return st;
        }
        for (uint32_t j = 0u; j < n; j++) {
            x[j] = fmaf(alpha, xt[j], oma * x[j]);
        }
        if (has_box) {
            for (uint32_t j = 0u; j < n; j++) {
                float lo = lb != NULL ? lb[j] : -INFINITY;
                float hi = ub != NULL ? ub[j] : INFINITY;
                float vb = fmaf(alpha, xt[j], oma * zb[j]);
                float znew = clamp_f(vb + inv_rho * yb[j], lo, hi);
                yb[j] += rho * (vb - znew);
                zb[j] = znew;
            }
        }
        memset(g_next, 0, (size_t)n * sizeof(float));
        for (uint32_t i = 0u; i < m; i++) {
            const float *ar = A + (size_t)i * n;
            float ax = neon_dot_f32(ar, xt, n);
            float vc = fmaf(alpha, ax, oma * zc[i]);
            float znew = clamp_f(vc + inv_rho * yc[i], l[i], u[i]);
            float ynew = yc[i] + rho * (vc - znew);
            zc[i] = znew;
            yc[i] = ynew;
            neon_axpy_f32(fmaf(rho, znew, -ynew), ar, g_next, n);
        }
        if ((it + 1u) % chk_iv == 0u || it + 1u == max_iters) {
            double rp = 0.0, norm_ax = 0.0, norm_z = 0.0;
            memset(xt, 0, (size_t)n * sizeof(float));
            for (uint32_t i = 0u; i < m; i++) {
                const float *ar = A + (size_t)i * n;
                float ax = neon_dot_f32(ar, x, n);
                double gap = fabs((double)ax - (double)zc[i]);
                if (gap > rp) rp = gap;
                if (fabs((double)ax) > norm_ax) norm_ax = fabs((double)ax);
                if (fabs((double)zc[i]) > norm_z) norm_z = fabs((double)zc[i]);
                neon_axpy_f32(yc[i], ar, xt, n);
            }
            if (has_box) {
                for (uint32_t j = 0u; j < n; j++) {
                    double gap = fabs((double)x[j] - (double)zb[j]);
                    if (gap > rp) rp = gap;
                    if (fabs((double)x[j]) > norm_ax)
                        norm_ax = fabs((double)x[j]);
                    if (fabs((double)zb[j]) > norm_z)
                        norm_z = fabs((double)zb[j]);
                }
            }
            double rd = 0.0, norm_px = 0.0, norm_aty = 0.0, norm_q = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                float px = neon_dot_f32(P + (size_t)i * n, x, n);
                double aty = (double)xt[i] + (has_box ? (double)yb[i] : 0.0);
                double qi = (double)q[i];
                double r = fabs((double)px + qi + aty);
                if (r > rd) rd = r;
                if (fabs((double)px) > norm_px) norm_px = fabs((double)px);
                if (fabs(aty) > norm_aty) norm_aty = fabs(aty);
                if (fabs(qi) > norm_q) norm_q = fabs(qi);
            }
            double ps = norm_ax > norm_z ? norm_ax : norm_z;
            double ds = norm_px > norm_aty ? norm_px : norm_aty;
            if (norm_q > ds) ds = norm_q;
            last_rp = rp;
            last_rd = rd;
            if (rp <= eps_abs + eps_rel * ps && rd <= eps_abs + eps_rel * ds) {
                converged = 1u;
                break;
            }
        }
    }
    memcpy(x_out, x, (size_t)n * sizeof(float));
    if (y_out != NULL && m > 0u) {
        memcpy(y_out, yc, (size_t)m * sizeof(float));
    }
    if (info_out != NULL) {
        info_out->max_iters_used = iter_used;
        info_out->converged_count = converged;
        info_out->max_primal_res = last_rp;
        info_out->max_dual_res = last_rd;
    }
    opt_scratch_release(slot, ws);
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_opt_qp_admm_range(
    const bm_opt_qp_desc *desc, const float *P, const float *q, const float *A,
    const float *l, const float *u, const float *lb, const float *ub,
    float *x_out, float *y_out, bm_opt_qp_info *info_out, uint32_t b_start,
    uint32_t b_end, uint32_t threads)
{
    bm_status st = bm_opt_qp_desc_check(desc);
    if (st != BM_OK) return st;
    if (threads > BM_OPT_MAX_THREADS) return BM_ERR_RANGE;
    if (b_start > b_end || b_end > desc->batch) return BM_ERR_ARG;
    if (P == NULL || q == NULL || x_out == NULL) return BM_ERR_ARG;
    if (desc->m > 0u && (A == NULL || l == NULL || u == NULL)) {
        return BM_ERR_ARG;
    }
    if (b_start == b_end) {
        if (info_out != NULL) {
            memset(info_out, 0, sizeof *info_out);
        }
        return BM_OK;
    }
    const size_t x_bytes = (size_t)desc->batch * desc->n * sizeof(float);
    const size_t y_bytes = (size_t)desc->batch * desc->m * sizeof(float);
    const size_t pa_cnt = desc->shared_pa ? 1u : (size_t)desc->batch;
    const size_t p_bytes = pa_cnt * desc->n * desc->n * sizeof(float);
    const size_t a_bytes = pa_cnt * desc->m * desc->n * sizeof(float);
    if (ptrs_overlap(x_out, x_bytes, P, p_bytes) ||
        ptrs_overlap(x_out, x_bytes, q, x_bytes) ||
        ptrs_overlap(x_out, x_bytes, A, a_bytes) ||
        ptrs_overlap(x_out, x_bytes, l, y_bytes) ||
        ptrs_overlap(x_out, x_bytes, u, y_bytes) ||
        ptrs_overlap(x_out, x_bytes, lb, x_bytes) ||
        ptrs_overlap(x_out, x_bytes, ub, x_bytes) ||
        ptrs_overlap(x_out, x_bytes, y_out, y_bytes)) {
        return BM_ERR_ARG;
    }
    if (y_out != NULL && desc->m > 0u &&
        (ptrs_overlap(y_out, y_bytes, P, p_bytes) ||
         ptrs_overlap(y_out, y_bytes, q, x_bytes) ||
         ptrs_overlap(y_out, y_bytes, A, a_bytes) ||
         ptrs_overlap(y_out, y_bytes, l, y_bytes) ||
         ptrs_overlap(y_out, y_bytes, u, y_bytes) ||
         ptrs_overlap(y_out, y_bytes, lb, x_bytes) ||
         ptrs_overlap(y_out, y_bytes, ub, x_bytes))) {
        return BM_ERR_ARG;
    }

    const uint32_t count = b_end - b_start;
    if (count == 1u && desc->n > 256u) {
        const size_t p_off =
            desc->shared_pa ? 0u : (size_t)b_start * desc->n * desc->n;
        const size_t a_off =
            desc->shared_pa ? 0u : (size_t)b_start * desc->m * desc->n;
        return solve_large_qp_f32(
            desc, P + p_off, q + (size_t)b_start * desc->n,
            desc->m > 0u ? (A + a_off) : NULL,
            desc->m > 0u ? (l + (size_t)b_start * desc->m) : NULL,
            desc->m > 0u ? (u + (size_t)b_start * desc->m) : NULL,
            lb != NULL ? (lb + (size_t)b_start * desc->n) : NULL,
            ub != NULL ? (ub + (size_t)b_start * desc->n) : NULL,
            x_out + (size_t)b_start * desc->n,
            (y_out != NULL && desc->m > 0u) ? (y_out + (size_t)b_start * desc->m)
                                            : NULL,
            info_out, threads);
    }

    const uint32_t nt = resolve_threads(threads, count, 1u);
    const size_t n = desc->n;
    const size_t m = desc->m > 0u ? desc->m : 1u;
    const size_t ws_stride =
        align128(2u * align64(n * n * sizeof(float)) +
                 5u * align64(n * sizeof(float)) +
                 2u * align64(m * sizeof(float)));
    int slot = -1;
    uint8_t *ws = (uint8_t *)opt_scratch_borrow((size_t)nt * ws_stride, &slot);
    if (ws == NULL) {
        return BM_ERR_MEMORY;
    }

    uint32_t t_iters[BM_OPT_MAX_THREADS] = {0};
    uint32_t t_conv[BM_OPT_MAX_THREADS] = {0};
    double t_rp[BM_OPT_MAX_THREADS] = {0};
    double t_rd[BM_OPT_MAX_THREADS] = {0};

    qp_batch_f32_ctx ctx = {desc,  P,       q,         A,      l,
                            u,     lb,      ub,        x_out,  y_out,
                            b_start, b_end, ws,        ws_stride, b_start,
                            0,     t_iters, t_conv,    t_rp,   t_rd};
    if (nt > 1u) {
        bm_sme_pool_run(qp_batch_f32_worker, &ctx, nt);
    } else {
        qp_batch_f32_worker(&ctx, 0u);
    }
    opt_scratch_release(slot, ws);

    int err = atomic_load(&ctx.first_err);
    if (err != 0) {
        return (bm_status)err;
    }
    if (info_out != NULL) {
        uint32_t max_it = 0u, tot_cv = 0u;
        double max_rp = 0.0, max_rd = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            if (t_iters[t] > max_it) max_it = t_iters[t];
            tot_cv += t_conv[t];
            if (t_rp[t] > max_rp) max_rp = t_rp[t];
            if (t_rd[t] > max_rd) max_rd = t_rd[t];
        }
        info_out->max_iters_used = max_it;
        info_out->converged_count = tot_cv;
        info_out->max_primal_res = max_rp;
        info_out->max_dual_res = max_rd;
    }
    return BM_OK;
}

bm_status bm_cpu_opt_qp_admm(const bm_opt_qp_desc *desc, const float *P,
                             const float *q, const float *A, const float *l,
                             const float *u, const float *lb, const float *ub,
                             float *x_out, float *y_out,
                             bm_opt_qp_info *info_out, uint32_t threads)
{
    if (desc == NULL) return BM_ERR_ARG;
    return bm_cpu_opt_qp_admm_range(desc, P, q, A, l, u, lb, ub, x_out, y_out,
                                    info_out, 0u, desc->batch, threads);
}

// --- FP64 CPU Batched & Large Convex QP ADMM ---

static void form_kkt_small_f64(uint32_t n, uint32_t m, const double *P,
                               const double *A, double sigma_diag, double rho,
                               double *L)
{
    for (uint32_t i = 0u; i < n; i++) {
        double *li = L + (size_t)i * n;
        for (uint32_t j = 0u; j <= i; j++) {
            li[j] = 0.5 * (P[(size_t)i * n + j] + P[(size_t)j * n + i]);
        }
        li[i] += sigma_diag;
    }
    if (m > 0u && rho > 0.0) {
        for (uint32_t row = 0u; row < m; row++) {
            const double *ar = A + (size_t)row * n;
            for (uint32_t i = 0u; i < n; i++) {
                double rai = rho * ar[i];
                if (rai == 0.0) continue;
                float64x2_t v = vdupq_n_f64(rai);
                double *li = L + (size_t)i * n;
                uint32_t j = 0u;
                for (; j + 2u <= i + 1u; j += 2u) {
                    vst1q_f64(li + j,
                              vfmaq_f64(vld1q_f64(li + j), v, vld1q_f64(ar + j)));
                }
                for (; j <= i; j++) {
                    li[j] = fma(rai, ar[j], li[j]);
                }
            }
        }
    }
}

typedef struct qp_batch_f64_ctx {
    const bm_opt_qp_desc *d;
    const double *P;
    const double *q;
    const double *A;
    const double *l;
    const double *u;
    const double *lb;
    const double *ub;
    double *x_out;
    double *y_out;
    uint8_t *ws_base;
    size_t ws_stride;
    _Atomic uint32_t next_b;
    _Atomic int first_err;
    uint32_t *t_iters;
    uint32_t *t_conv;
    double *t_rp;
    double *t_rd;
} qp_batch_f64_ctx;

static bm_status solve_one_qp_f64(const bm_opt_qp_desc *d, const double *P,
                                  const double *q, const double *A,
                                  const double *l, const double *u,
                                  const double *lb, const double *ub,
                                  double *x_out, double *y_out, uint8_t *ws,
                                  uint32_t *iters_out, uint32_t *conv_out,
                                  double *rp_out, double *rd_out)
{
    const uint32_t n = d->n;
    const uint32_t m = d->m;
    const int has_box = (lb != NULL || ub != NULL);
    const uint32_t max_iters = d->max_iters > 0u ? d->max_iters : 400u;
    const uint32_t chk_iv = d->check_interval > 0u ? d->check_interval : 25u;
    const double sigma = d->sigma > 0.0 ? d->sigma : 1e-6;
    const double alpha = d->alpha > 0.0 ? d->alpha : 1.6;
    const double eps_abs = d->eps_abs > 0.0 ? d->eps_abs : 1e-8;
    const double eps_rel = d->eps_rel > 0.0 ? d->eps_rel : 1e-8;

    for (uint32_t i = 0u; i < m; i++) {
        if (isnan(l[i]) || isnan(u[i]) || l[i] > u[i]) return BM_ERR_ARG;
    }
    if (has_box) {
        for (uint32_t j = 0u; j < n; j++) {
            double lo = lb != NULL ? lb[j] : -INFINITY;
            double hi = ub != NULL ? ub[j] : INFINITY;
            if (isnan(lo) || isnan(hi) || lo > hi) return BM_ERR_ARG;
        }
    }

    size_t off = 0u;
    double *L = (double *)(ws + off);
    off += align64((size_t)n * n * sizeof(double));
    double *LT = (double *)(ws + off);
    off += align64((size_t)n * n * sizeof(double));
    double *x = (double *)(ws + off);
    off += align64((size_t)n * sizeof(double));
    double *xt = (double *)(ws + off);
    off += align64((size_t)n * sizeof(double));
    double *g_next = (double *)(ws + off);
    off += align64((size_t)n * sizeof(double));
    double *zb = (double *)(ws + off);
    off += align64((size_t)n * sizeof(double));
    double *yb = (double *)(ws + off);
    off += align64((size_t)n * sizeof(double));
    double *zc = (double *)(ws + off);
    off += align64((size_t)(m > 0u ? m : 1u) * sizeof(double));
    double *yc = (double *)(ws + off);

    if (m == 0u && !has_box) {
        form_kkt_small_f64(n, 0u, P, NULL, 0.0, 0.0, L);
        if (small_chol_f64(L, n) == 0) {
            transpose_lower_f64(L, LT, n);
            for (uint32_t j = 0u; j < n; j++) x[j] = -q[j];
            chol_solve_vec_f64(L, LT, n, x);
            memcpy(x_out, x, (size_t)n * sizeof(double));
            double rd = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double px = 0.0;
                for (uint32_t j = 0u; j < n; j++) {
                    px += 0.5 * (P[(size_t)i * n + j] + P[(size_t)j * n + i]) *
                          x[j];
                }
                double r = fabs(px + q[i]);
                if (r > rd) rd = r;
            }
            *iters_out = 1u;
            *conv_out = 1u;
            *rp_out = 0.0;
            *rd_out = rd;
            return BM_OK;
        }
    }

    double rho = qp_default_rho_f64(P, A, n, m, d->rho);
    double inv_rho = 1.0 / rho;
    double sigma_diag = sigma + (has_box ? rho : 0.0);
    form_kkt_small_f64(n, m, P, A, sigma_diag, rho, L);
    if (small_chol_f64(L, n) != 0) return BM_ERR_ARG;
    transpose_lower_f64(L, LT, n);

    memset(x, 0, (size_t)n * sizeof(double));
    memset(zb, 0, (size_t)n * sizeof(double));
    memset(yb, 0, (size_t)n * sizeof(double));
    memset(g_next, 0, (size_t)n * sizeof(double));
    for (uint32_t i = 0u; i < m; i++) {
        zc[i] = clamp_d(0.0, l[i], u[i]);
        yc[i] = 0.0;
        if (zc[i] != 0.0) {
            neon_axpy_f64(rho * zc[i], A + (size_t)i * n, g_next, n);
        }
    }
    if (has_box) {
        for (uint32_t j = 0u; j < n; j++) {
            zb[j] = clamp_d(0.0, lb != NULL ? lb[j] : -INFINITY,
                            ub != NULL ? ub[j] : INFINITY);
        }
    }

    uint32_t iter_used = 0u, converged = 0u, refactors = 0u;
    double last_rp = 0.0, last_rd = 0.0;
    const double oma = 1.0 - alpha;

    for (uint32_t it = 0u; it < max_iters; it++) {
        iter_used = it + 1u;
        for (uint32_t j = 0u; j < n; j++) {
            double rhs = fma(sigma, x[j], -q[j]) + g_next[j];
            if (has_box) rhs += fma(rho, zb[j], -yb[j]);
            xt[j] = rhs;
        }
        chol_solve_vec_f64(L, LT, n, xt);
        for (uint32_t j = 0u; j < n; j++) {
            x[j] = fma(alpha, xt[j], oma * x[j]);
        }
        if (has_box) {
            for (uint32_t j = 0u; j < n; j++) {
                double lo = lb != NULL ? lb[j] : -INFINITY;
                double hi = ub != NULL ? ub[j] : INFINITY;
                double vb = fma(alpha, xt[j], oma * zb[j]);
                double znew = clamp_d(vb + inv_rho * yb[j], lo, hi);
                yb[j] += rho * (vb - znew);
                zb[j] = znew;
            }
        }
        memset(g_next, 0, (size_t)n * sizeof(double));
        for (uint32_t i = 0u; i < m; i++) {
            const double *ar = A + (size_t)i * n;
            double ax = neon_dot_f64(ar, xt, n);
            double vc = fma(alpha, ax, oma * zc[i]);
            double znew = clamp_d(vc + inv_rho * yc[i], l[i], u[i]);
            double ynew = yc[i] + rho * (vc - znew);
            zc[i] = znew;
            yc[i] = ynew;
            neon_axpy_f64(fma(rho, znew, -ynew), ar, g_next, n);
        }
        if ((it + 1u) % chk_iv == 0u || it + 1u == max_iters) {
            double rp = 0.0, norm_ax = 0.0, norm_z = 0.0;
            memset(xt, 0, (size_t)n * sizeof(double));
            for (uint32_t i = 0u; i < m; i++) {
                const double *ar = A + (size_t)i * n;
                double ax = neon_dot_f64(ar, x, n);
                double viol = l[i] - ax > 0.0 ? l[i] - ax
                                              : (ax - u[i] > 0.0 ? ax - u[i] : 0.0);
                double gap = fabs(ax - zc[i]);
                if (viol > rp) rp = viol;
                if (gap > rp) rp = gap;
                if (fabs(ax) > norm_ax) norm_ax = fabs(ax);
                if (fabs(zc[i]) > norm_z) norm_z = fabs(zc[i]);
                neon_axpy_f64(yc[i], ar, xt, n);
            }
            if (has_box) {
                for (uint32_t j = 0u; j < n; j++) {
                    double lo = lb != NULL ? lb[j] : -INFINITY;
                    double hi = ub != NULL ? ub[j] : INFINITY;
                    double viol = lo - x[j] > 0.0 ? lo - x[j]
                                                  : (x[j] - hi > 0.0 ? x[j] - hi : 0.0);
                    double gap = fabs(x[j] - zb[j]);
                    if (viol > rp) rp = viol;
                    if (gap > rp) rp = gap;
                    if (fabs(x[j]) > norm_ax) norm_ax = fabs(x[j]);
                    if (fabs(zb[j]) > norm_z) norm_z = fabs(zb[j]);
                }
            }
            double rd = 0.0, norm_px = 0.0, norm_aty = 0.0, norm_q = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double px = neon_dot_f64(P + (size_t)i * n, x, n);
                double aty = xt[i] + (has_box ? yb[i] : 0.0);
                double r = fabs(px + q[i] + aty);
                if (r > rd) rd = r;
                if (fabs(px) > norm_px) norm_px = fabs(px);
                if (fabs(aty) > norm_aty) norm_aty = fabs(aty);
                if (fabs(q[i]) > norm_q) norm_q = fabs(q[i]);
            }
            double ps = norm_ax > norm_z ? norm_ax : norm_z;
            double ds = norm_px > norm_aty ? norm_px : norm_aty;
            if (norm_q > ds) ds = norm_q;
            last_rp = rp;
            last_rd = rd;
            if (rp <= eps_abs + eps_rel * ps && rd <= eps_abs + eps_rel * ds) {
                converged = 1u;
                break;
            }
            if (d->adaptive_rho && refactors < 4u && it + 1u < max_iters &&
                rp > 1e-15 && rd > 1e-15) {
                double ep = rp / (ps > 1.0 ? ps : 1.0);
                double ed = rd / (ds > 1.0 ? ds : 1.0);
                double ratio = sqrt(ep / ed);
                if (ratio > 5.0 || ratio < 0.2) {
                    double rho_new = clamp_d(rho * ratio, 1e-6, 1e6);
                    if (fabs(rho_new - rho) > 0.05 * rho) {
                        rho = rho_new;
                        inv_rho = 1.0 / rho;
                        sigma_diag = sigma + (has_box ? rho : 0.0);
                        form_kkt_small_f64(n, m, P, A, sigma_diag, rho, L);
                        if (small_chol_f64(L, n) != 0) return BM_ERR_NONFINITE;
                        transpose_lower_f64(L, LT, n);
                        memset(g_next, 0, (size_t)n * sizeof(double));
                        for (uint32_t i = 0u; i < m; i++) {
                            neon_axpy_f64(fma(rho, zc[i], -yc[i]),
                                          A + (size_t)i * n, g_next, n);
                        }
                        refactors++;
                    }
                }
            }
        }
    }

    memcpy(x_out, x, (size_t)n * sizeof(double));
    if (y_out != NULL && m > 0u) memcpy(y_out, yc, (size_t)m * sizeof(double));
    *iters_out = iter_used;
    *conv_out = converged;
    *rp_out = last_rp;
    *rd_out = last_rd;
    return BM_OK;
}

static void qp_batch_f64_worker(void *vctx, uint32_t tid)
{
    qp_batch_f64_ctx *c = (qp_batch_f64_ctx *)vctx;
    uint8_t *ws = c->ws_base + (size_t)tid * c->ws_stride;
    const uint32_t n = c->d->n;
    const uint32_t m = c->d->m;
    const size_t p_stride = c->d->shared_pa ? 0u : (size_t)n * n;
    const size_t a_stride = c->d->shared_pa ? 0u : (size_t)m * n;

    uint32_t max_it = 0u, conv = 0u;
    double max_rp = 0.0, max_rd = 0.0;
    for (;;) {
        if (atomic_load_explicit(&c->first_err, memory_order_relaxed) != 0) {
            break;
        }
        uint32_t b =
            atomic_fetch_add_explicit(&c->next_b, 1u, memory_order_relaxed);
        if (b >= c->d->batch) break;
        uint32_t it = 0u, cv = 0u;
        double rp = 0.0, rd = 0.0;
        bm_status st = solve_one_qp_f64(
            c->d, c->P + (size_t)b * p_stride, c->q + (size_t)b * n,
            m > 0u ? (c->A + (size_t)b * a_stride) : NULL,
            m > 0u ? (c->l + (size_t)b * m) : NULL,
            m > 0u ? (c->u + (size_t)b * m) : NULL,
            c->lb != NULL ? (c->lb + (size_t)b * n) : NULL,
            c->ub != NULL ? (c->ub + (size_t)b * n) : NULL,
            c->x_out + (size_t)b * n,
            (c->y_out != NULL && m > 0u) ? (c->y_out + (size_t)b * m) : NULL,
            ws, &it, &cv, &rp, &rd);
        if (st != BM_OK) {
            int expected = 0;
            atomic_compare_exchange_strong(&c->first_err, &expected, (int)st);
            break;
        }
        if (it > max_it) max_it = it;
        conv += cv;
        if (rp > max_rp) max_rp = rp;
        if (rd > max_rd) max_rd = rd;
    }
    c->t_iters[tid] = max_it;
    c->t_conv[tid] = conv;
    c->t_rp[tid] = max_rp;
    c->t_rd[tid] = max_rd;
}

static bm_status solve_large_qp_f64(const bm_opt_qp_desc *d, const double *P,
                                    const double *q, const double *A,
                                    const double *l, const double *u,
                                    const double *lb, const double *ub,
                                    double *x_out, double *y_out,
                                    bm_opt_qp_info *info_out, uint32_t threads)
{
    const uint32_t n = d->n;
    const uint32_t m = d->m;
    const int has_box = (lb != NULL || ub != NULL);
    for (uint32_t i = 0u; i < m; i++) {
        if (isnan(l[i]) || isnan(u[i]) || l[i] > u[i]) return BM_ERR_ARG;
    }
    if (has_box) {
        for (uint32_t j = 0u; j < n; j++) {
            double lo = lb != NULL ? lb[j] : -INFINITY;
            double hi = ub != NULL ? ub[j] : INFINITY;
            if (isnan(lo) || isnan(hi) || lo > hi) return BM_ERR_ARG;
        }
    }
    const uint32_t max_iters = d->max_iters > 0u ? d->max_iters : 400u;
    const uint32_t chk_iv = d->check_interval > 0u ? d->check_interval : 25u;
    const double sigma = d->sigma > 0.0 ? d->sigma : 1e-6;
    const double alpha = d->alpha > 0.0 ? d->alpha : 1.6;
    const double eps_abs = d->eps_abs > 0.0 ? d->eps_abs : 1e-8;
    const double eps_rel = d->eps_rel > 0.0 ? d->eps_rel : 1e-8;
    double rho = qp_default_rho_f64(P, A, n, m, d->rho);
    double inv_rho = 1.0 / rho;
    double sigma_diag = sigma + (has_box ? rho : 0.0);

    size_t sz_M = align128((size_t)n * n * sizeof(double));
    size_t sz_G = m > 0u ? align128((size_t)n * n * sizeof(double)) : 0u;
    size_t sz_v = align128((size_t)n * sizeof(double));
    size_t sz_mv = align128((size_t)(m > 0u ? m : 1u) * sizeof(double));
    int slot = -1;
    uint8_t *ws = (uint8_t *)opt_scratch_borrow(
        sz_M + sz_G + 5u * sz_v + 2u * sz_mv, &slot);
    if (ws == NULL) return BM_ERR_MEMORY;
    size_t off = 0u;
    double *M = (double *)(ws + off);
    off += sz_M;
    double *G = m > 0u ? (double *)(ws + off) : NULL;
    off += sz_G;
    double *x = (double *)(ws + off);
    off += sz_v;
    double *xt = (double *)(ws + off);
    off += sz_v;
    double *g_next = (double *)(ws + off);
    off += sz_v;
    double *zb = (double *)(ws + off);
    off += sz_v;
    double *yb = (double *)(ws + off);
    off += sz_v;
    double *zc = (double *)(ws + off);
    off += sz_mv;
    double *yc = (double *)(ws + off);

    if (m > 0u) {
        bm_status st = compute_gram_atb_f64(m, n, 0u, A, NULL, G, NULL, threads);
        if (st != BM_OK) {
            opt_scratch_release(slot, ws);
            return st;
        }
    }
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j <= i; j++) {
            double pij = 0.5 * (P[i * n + j] + P[j * n + i]);
            double v = m > 0u ? fma(rho, G[i * n + j], pij) : pij;
            if (i == j) v += sigma_diag;
            M[i * n + j] = v;
        }
    }
    int32_t info = 0;
    bm_status st = bm_cpu_dpotrf(BM_LAPACK_LOWER, n, M, n, &info, threads);
    if (st != BM_OK || info != 0) {
        opt_scratch_release(slot, ws);
        return info != 0 ? BM_ERR_ARG : st;
    }

    memset(x, 0, (size_t)n * sizeof(double));
    memset(zb, 0, (size_t)n * sizeof(double));
    memset(yb, 0, (size_t)n * sizeof(double));
    memset(g_next, 0, (size_t)n * sizeof(double));
    for (uint32_t i = 0u; i < m; i++) {
        zc[i] = clamp_d(0.0, l[i], u[i]);
        yc[i] = 0.0;
        if (zc[i] != 0.0) {
            neon_axpy_f64(rho * zc[i], A + (size_t)i * n, g_next, n);
        }
    }
    if (has_box) {
        for (uint32_t j = 0u; j < n; j++) {
            zb[j] = clamp_d(0.0, lb != NULL ? lb[j] : -INFINITY,
                            ub != NULL ? ub[j] : INFINITY);
        }
    }

    uint32_t iter_used = 0u, converged = 0u;
    double last_rp = 0.0, last_rd = 0.0;
    const double oma = 1.0 - alpha;
    for (uint32_t it = 0u; it < max_iters; it++) {
        iter_used = it + 1u;
        for (uint32_t j = 0u; j < n; j++) {
            double rhs = fma(sigma, x[j], -q[j]) + g_next[j];
            if (has_box) rhs += fma(rho, zb[j], -yb[j]);
            xt[j] = rhs;
        }
        st = bm_cpu_dpotrs(BM_LAPACK_LOWER, n, 1u, M, n, xt, 1u, threads);
        if (st != BM_OK) {
            opt_scratch_release(slot, ws);
            return st;
        }
        for (uint32_t j = 0u; j < n; j++) x[j] = fma(alpha, xt[j], oma * x[j]);
        if (has_box) {
            for (uint32_t j = 0u; j < n; j++) {
                double lo = lb != NULL ? lb[j] : -INFINITY;
                double hi = ub != NULL ? ub[j] : INFINITY;
                double vb = fma(alpha, xt[j], oma * zb[j]);
                double znew = clamp_d(vb + inv_rho * yb[j], lo, hi);
                yb[j] += rho * (vb - znew);
                zb[j] = znew;
            }
        }
        memset(g_next, 0, (size_t)n * sizeof(double));
        for (uint32_t i = 0u; i < m; i++) {
            const double *ar = A + (size_t)i * n;
            double ax = neon_dot_f64(ar, xt, n);
            double vc = fma(alpha, ax, oma * zc[i]);
            double znew = clamp_d(vc + inv_rho * yc[i], l[i], u[i]);
            double ynew = yc[i] + rho * (vc - znew);
            zc[i] = znew;
            yc[i] = ynew;
            neon_axpy_f64(fma(rho, znew, -ynew), ar, g_next, n);
        }
        if ((it + 1u) % chk_iv == 0u || it + 1u == max_iters) {
            double rp = 0.0, norm_ax = 0.0, norm_z = 0.0;
            memset(xt, 0, (size_t)n * sizeof(double));
            for (uint32_t i = 0u; i < m; i++) {
                const double *ar = A + (size_t)i * n;
                double ax = neon_dot_f64(ar, x, n);
                double gap = fabs(ax - zc[i]);
                if (gap > rp) rp = gap;
                if (fabs(ax) > norm_ax) norm_ax = fabs(ax);
                if (fabs(zc[i]) > norm_z) norm_z = fabs(zc[i]);
                neon_axpy_f64(yc[i], ar, xt, n);
            }
            if (has_box) {
                for (uint32_t j = 0u; j < n; j++) {
                    double gap = fabs(x[j] - zb[j]);
                    if (gap > rp) rp = gap;
                    if (fabs(x[j]) > norm_ax) norm_ax = fabs(x[j]);
                    if (fabs(zb[j]) > norm_z) norm_z = fabs(zb[j]);
                }
            }
            double rd = 0.0, norm_px = 0.0, norm_aty = 0.0, norm_q = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double px = neon_dot_f64(P + (size_t)i * n, x, n);
                double aty = xt[i] + (has_box ? yb[i] : 0.0);
                double r = fabs(px + q[i] + aty);
                if (r > rd) rd = r;
                if (fabs(px) > norm_px) norm_px = fabs(px);
                if (fabs(aty) > norm_aty) norm_aty = fabs(aty);
                if (fabs(q[i]) > norm_q) norm_q = fabs(q[i]);
            }
            double ps = norm_ax > norm_z ? norm_ax : norm_z;
            double ds = norm_px > norm_aty ? norm_px : norm_aty;
            if (norm_q > ds) ds = norm_q;
            last_rp = rp;
            last_rd = rd;
            if (rp <= eps_abs + eps_rel * ps && rd <= eps_abs + eps_rel * ds) {
                converged = 1u;
                break;
            }
        }
    }
    memcpy(x_out, x, (size_t)n * sizeof(double));
    if (y_out != NULL && m > 0u) memcpy(y_out, yc, (size_t)m * sizeof(double));
    if (info_out != NULL) {
        info_out->max_iters_used = iter_used;
        info_out->converged_count = converged;
        info_out->max_primal_res = last_rp;
        info_out->max_dual_res = last_rd;
    }
    opt_scratch_release(slot, ws);
    return BM_OK;
}

bm_status bm_cpu_opt_qp_admm_f64(const bm_opt_qp_desc *desc, const double *P,
                                 const double *q, const double *A,
                                 const double *l, const double *u,
                                 const double *lb, const double *ub,
                                 double *x_out, double *y_out,
                                 bm_opt_qp_info *info_out, uint32_t threads)
{
    bm_status st = bm_opt_qp_desc_check(desc);
    if (st != BM_OK) return st;
    if (threads > BM_OPT_MAX_THREADS) return BM_ERR_RANGE;
    if (P == NULL || q == NULL || x_out == NULL) return BM_ERR_ARG;
    if (desc->m > 0u && (A == NULL || l == NULL || u == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t x_bytes = (size_t)desc->batch * desc->n * sizeof(double);
    const size_t y_bytes = (size_t)desc->batch * desc->m * sizeof(double);
    const size_t pa_cnt = desc->shared_pa ? 1u : (size_t)desc->batch;
    const size_t p_bytes = pa_cnt * desc->n * desc->n * sizeof(double);
    const size_t a_bytes = pa_cnt * desc->m * desc->n * sizeof(double);
    if (ptrs_overlap(x_out, x_bytes, P, p_bytes) ||
        ptrs_overlap(x_out, x_bytes, q, x_bytes) ||
        ptrs_overlap(x_out, x_bytes, A, a_bytes) ||
        ptrs_overlap(x_out, x_bytes, l, y_bytes) ||
        ptrs_overlap(x_out, x_bytes, u, y_bytes) ||
        ptrs_overlap(x_out, x_bytes, lb, x_bytes) ||
        ptrs_overlap(x_out, x_bytes, ub, x_bytes) ||
        ptrs_overlap(x_out, x_bytes, y_out, y_bytes)) {
        return BM_ERR_ARG;
    }
    if (y_out != NULL && desc->m > 0u &&
        (ptrs_overlap(y_out, y_bytes, P, p_bytes) ||
         ptrs_overlap(y_out, y_bytes, q, x_bytes) ||
         ptrs_overlap(y_out, y_bytes, A, a_bytes) ||
         ptrs_overlap(y_out, y_bytes, l, y_bytes) ||
         ptrs_overlap(y_out, y_bytes, u, y_bytes) ||
         ptrs_overlap(y_out, y_bytes, lb, x_bytes) ||
         ptrs_overlap(y_out, y_bytes, ub, x_bytes))) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 1u && desc->n > 256u) {
        return solve_large_qp_f64(desc, P, q, A, l, u, lb, ub, x_out, y_out,
                                  info_out, threads);
    }

    const uint32_t nt = resolve_threads(threads, desc->batch, 1u);
    const size_t n = desc->n;
    const size_t m = desc->m > 0u ? desc->m : 1u;
    const size_t ws_stride =
        align128(2u * align64(n * n * sizeof(double)) +
                 5u * align64(n * sizeof(double)) +
                 2u * align64(m * sizeof(double)));
    int slot = -1;
    uint8_t *ws = (uint8_t *)opt_scratch_borrow((size_t)nt * ws_stride, &slot);
    if (ws == NULL) return BM_ERR_MEMORY;

    uint32_t t_iters[BM_OPT_MAX_THREADS] = {0};
    uint32_t t_conv[BM_OPT_MAX_THREADS] = {0};
    double t_rp[BM_OPT_MAX_THREADS] = {0};
    double t_rd[BM_OPT_MAX_THREADS] = {0};
    qp_batch_f64_ctx ctx = {desc, P,      q,     A,       l,         u,
                            lb,   ub,     x_out, y_out,   ws,        ws_stride,
                            0u,   0,      t_iters, t_conv, t_rp,     t_rd};
    if (nt > 1u) {
        bm_sme_pool_run(qp_batch_f64_worker, &ctx, nt);
    } else {
        qp_batch_f64_worker(&ctx, 0u);
    }
    opt_scratch_release(slot, ws);
    int err = atomic_load(&ctx.first_err);
    if (err != 0) return (bm_status)err;
    if (info_out != NULL) {
        uint32_t max_it = 0u, tot_cv = 0u;
        double max_rp = 0.0, max_rd = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            if (t_iters[t] > max_it) max_it = t_iters[t];
            tot_cv += t_conv[t];
            if (t_rp[t] > max_rp) max_rp = t_rp[t];
            if (t_rd[t] > max_rd) max_rd = t_rd[t];
        }
        info_out->max_iters_used = max_it;
        info_out->converged_count = tot_cv;
        info_out->max_primal_res = max_rp;
        info_out->max_dual_res = max_rd;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. Batched Discrete-Time Kalman Filter & RTS Smoother (FP32 & FP64)
// ---------------------------------------------------------------------------

typedef struct kalman_f32_ctx {
    const bm_opt_kalman_desc *d;
    const float *F;
    const float *G;
    const float *H;
    const float *Q;
    const float *R;
    const float *x0;
    const float *P0;
    const float *Y;
    const float *U;
    float *x_out;
    float *P_out;
    float *loglik_out;
    int do_smooth;
    uint32_t b_start;
    uint32_t b_end;
    uint8_t *ws_base;
    size_t ws_stride;
    _Atomic uint32_t next_b;
    _Atomic int first_err;
} kalman_f32_ctx;

static bm_status kalman_one_f32(const bm_opt_kalman_desc *d, const float *F,
                                const float *G, const float *H, const float *Q,
                                const float *R, const float *x0,
                                const float *P0, const float *Y, const float *U,
                                float *x_out, float *P_out, float *loglik_out,
                                int do_smooth, uint8_t *ws)
{
    const size_t n = d->state_dim;
    const size_t m = d->meas_dim;
    const size_t p = d->ctrl_dim;
    const size_t T = d->steps;
    const size_t nn = n * n;
    const size_t nm = n * m;
    const size_t mm = m * m;

    size_t off = 0u;
    float *P = (float *)(ws + off);
    off += align64(nn * sizeof(float));
    float *T1 = (float *)(ws + off);
    off += align64(nn * sizeof(float));
    float *T2 = (float *)(ws + off);
    off += align64(nn * sizeof(float));
    float *A = (float *)(ws + off);
    off += align64(nn * sizeof(float));
    float *PHt = (float *)(ws + off);
    off += align64(nm * sizeof(float));
    float *K = (float *)(ws + off);
    off += align64(nm * sizeof(float));
    float *KR = (float *)(ws + off);
    off += align64(nm * sizeof(float));
    float *S = (float *)(ws + off);
    off += align64(mm * sizeof(float));
    float *x = (float *)(ws + off);
    off += align64(n * sizeof(float));
    float *xp = (float *)(ws + off);
    off += align64(n * sizeof(float));
    float *nu = (float *)(ws + off);
    off += align64(m * sizeof(float));
    float *P_hist =
        (do_smooth && (!d->store_all_P || P_out == NULL)) ? (float *)(ws + off)
                                                          : NULL;

    memcpy(x, x0, n * sizeof(float));
    memcpy(P, P0, nn * sizeof(float));
    double ll = 0.0;
    const double ll_const = (double)m * OPT_LN_2PI;

    for (size_t t = 0u; t < T; t++) {
        // Predict state: xp = F * x + (G * u_t if p > 0)
        for (size_t i = 0u; i < n; i++) {
            float v = neon_dot_f32(F + i * n, x, n);
            if (p > 0u) {
                v += neon_dot_f32(G + i * p, U + t * p, p);
            }
            xp[i] = v;
        }
        // Predict covariance: P = F * P * F^T + Q
        small_gemm_nn_f32(n, n, n, F, P, T1);
        small_gemm_nt_f32(n, n, n, T1, F, Q, P);
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = i + 1u; j < n; j++) {
                float s = 0.5f * (P[i * n + j] + P[j * n + i]);
                P[i * n + j] = s;
                P[j * n + i] = s;
            }
        }

        // Innovation: nu = y_t - H * xp
        const float *yt = Y + t * m;
        for (size_t i = 0u; i < m; i++) {
            nu[i] = yt[i] - neon_dot_f32(H + i * n, xp, n);
        }

        // PHt = P * H^T [n, m]; S = H * PHt + R [m, m]
        small_gemm_nt_f32(n, m, n, P, H, NULL, PHt);
        small_gemm_nn_f32(m, m, n, H, PHt, S);
        for (size_t i = 0u; i < m; i++) {
            for (size_t j = 0u; j <= i; j++) {
                float v = 0.5f * (S[i * m + j] + S[j * m + i]) +
                          0.5f * (R[i * m + j] + R[j * m + i]);
                S[i * m + j] = v;
                S[j * m + i] = v;
            }
        }

        // Cholesky S = L_S * L_S^T
        if (small_chol_f32(S, m) != 0) {
            return BM_ERR_NONFINITE;
        }

        // Log-likelihood increment in double: L_S^{-1} * nu
        double log_det = 0.0;
        double maha = 0.0;
        for (size_t i = 0u; i < m; i++) {
            double acc = (double)nu[i];
            for (size_t j = 0u; j < i; j++) {
                acc -= (double)S[i * m + j] * (double)KR[j];
            }
            double d_ii = (double)S[i * m + i];
            double wi = acc / d_ii;
            KR[i] = (float)wi;
            log_det += log(d_ii);
            maha += wi * wi;
        }
        ll += -0.5 * (ll_const + 2.0 * log_det + maha);

        // Kalman gain K = PHt * S^{-1}: for each row i of PHt, solve S * k_i = PHt[i,:]
        memcpy(K, PHt, nm * sizeof(float));
        for (size_t i = 0u; i < n; i++) {
            chol_solve_vec_f32(S, NULL, m, K + i * m);
        }

        // Filtered state: x = xp + K * nu
        for (size_t i = 0u; i < n; i++) {
            x[i] = xp[i] + neon_dot_f32(K + i * m, nu, m);
        }

        // Filtered covariance
        if (d->joseph_form) {
            // A = I - K * H
            small_gemm_nn_f32(n, n, m, K, H, A);
            for (size_t i = 0u; i < nn; i++) {
                A[i] = -A[i];
            }
            for (size_t i = 0u; i < n; i++) {
                A[i * n + i] += 1.0f;
            }
            // T1 = A * P; T2 = T1 * A^T
            small_gemm_nn_f32(n, n, n, A, P, T1);
            small_gemm_nt_f32(n, n, n, T1, A, NULL, T2);
            // KR = K * R; P = T2 + KR * K^T
            small_gemm_nn_f32(n, m, m, K, R, KR);
            small_gemm_nt_f32(n, n, m, KR, K, T2, P);
        } else {
            // Standard form: P = (I - K * H) * P, symmetrized
            small_gemm_nn_f32(n, n, m, K, H, A);
            for (size_t i = 0u; i < nn; i++) {
                A[i] = -A[i];
            }
            for (size_t i = 0u; i < n; i++) {
                A[i * n + i] += 1.0f;
            }
            small_gemm_nn_f32(n, n, n, A, P, T1);
            memcpy(P, T1, nn * sizeof(float));
        }
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = i + 1u; j < n; j++) {
                float s = 0.5f * (P[i * n + j] + P[j * n + i]);
                P[i * n + j] = s;
                P[j * n + i] = s;
            }
        }

        memcpy(x_out + t * n, x, n * sizeof(float));
        if (do_smooth) {
            if (d->store_all_P && P_out != NULL) {
                memcpy(P_out + t * nn, P, nn * sizeof(float));
            } else if (P_hist != NULL) {
                memcpy(P_hist + t * nn, P, nn * sizeof(float));
            }
        } else if (P_out != NULL && d->store_all_P) {
            memcpy(P_out + t * nn, P, nn * sizeof(float));
        }
    }

    if (loglik_out != NULL) {
        *loglik_out = (float)ll;
    }

    if (!do_smooth) {
        if (P_out != NULL && !d->store_all_P) {
            memcpy(P_out, P, nn * sizeof(float));
        }
        return BM_OK;
    }

    // RTS backward pass: t = T-2 down to 0
    // Current smoothed state is in x (t+1), current smoothed cov is in P (t+1).
    float *P_src_base = (d->store_all_P && P_out != NULL) ? P_out : P_hist;
    for (size_t step = T - 1u; step > 0u; step--) {
        const size_t t = step - 1u;
        const float *xf = x_out + t * n;
        const float *Pf = P_src_base + t * nn;

        // Predicted state and covariance from filtered t
        for (size_t i = 0u; i < n; i++) {
            float v = neon_dot_f32(F + i * n, xf, n);
            if (p > 0u) {
                v += neon_dot_f32(G + i * p, U + (t + 1u) * p, p);
            }
            xp[i] = v;
        }
        // T1 = F * Pf; T2 = T1 * F^T + Q = P_pred
        small_gemm_nn_f32(n, n, n, F, Pf, T1);
        small_gemm_nt_f32(n, n, n, T1, F, Q, T2);
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = i + 1u; j < n; j++) {
                float s = 0.5f * (T2[i * n + j] + T2[j * n + i]);
                T2[i * n + j] = s;
                T2[j * n + i] = s;
            }
        }

        // Factor P_pred into A (keeping P_pred in T2 for D = P_smooth - P_pred)
        memcpy(A, T2, nn * sizeof(float));
        if (small_chol_f32(A, n) != 0) {
            double tr = 0.0;
            for (size_t i = 0u; i < n; i++) tr += (double)T2[i * n + i];
            float jit = (float)(1e-6 * fmax(tr / (double)n, 1.0));
            memcpy(A, T2, nn * sizeof(float));
            for (size_t i = 0u; i < n; i++) A[i * n + i] += jit;
            if (small_chol_f32(A, n) != 0) {
                return BM_ERR_NONFINITE;
            }
        }

        // Solve P_pred * C_t^T = F * Pf = T1 => rows of C_t are (Pf * F^T) * P_pred^{-1}.
        // Since Pf is symmetric, Pf * F^T = T1^T; solve P_pred * row_i(C_t) = col_i(T1) = row_i(Pf * F^T).
        // Store C_t in T1_ct (reuse PHt? No, PHt is n*m; compute D first? Use small_gemm_nt into A_ct?
        // We need A (Cholesky factor), T2 (P_pred), P (P_smooth_{t+1}), Pf!
        // Compute D = P - T2 in place in P (since P_{t+1|T} is already saved in P_out if store_all_P!).
        for (size_t i = 0u; i < nn; i++) {
            P[i] -= T2[i];
        }
        // Now T2 is free! Fill T2 = Pf * F^T = T1^T, then solve A*A^T * row_i(T2) = row_i(T2) => T2 becomes C_t!
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = 0u; j < n; j++) {
                T2[i * n + j] = T1[j * n + i];
            }
            chol_solve_vec_f32(A, NULL, n, T2 + i * n);
        }
        // x_diff = x_{t+1|T} - x_{t+1|t} into xp
        for (size_t i = 0u; i < n; i++) {
            xp[i] = x[i] - xp[i];
        }
        // x_{t|T} = xf + C_t * x_diff
        for (size_t i = 0u; i < n; i++) {
            x[i] = xf[i] + neon_dot_f32(T2 + i * n, xp, n);
        }
        memcpy(x_out + t * n, x, n * sizeof(float));

        // P_{t|T} = Pf + C_t * D * C_t^T (D is in P, C_t is in T2)
        small_gemm_nn_f32(n, n, n, T2, P, T1);
        small_gemm_nt_f32(n, n, n, T1, T2, Pf, P);
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = i + 1u; j < n; j++) {
                float s = 0.5f * (P[i * n + j] + P[j * n + i]);
                P[i * n + j] = s;
                P[j * n + i] = s;
            }
        }
        if (d->store_all_P && P_out != NULL) {
            memcpy(P_out + t * nn, P, nn * sizeof(float));
        }
    }

    if (P_out != NULL && !d->store_all_P) {
        memcpy(P_out, P, nn * sizeof(float));
    }
    return BM_OK;
}

static void kalman_f32_worker(void *vctx, uint32_t tid)
{
    kalman_f32_ctx *c = (kalman_f32_ctx *)vctx;
    uint8_t *ws = c->ws_base + (size_t)tid * c->ws_stride;
    const size_t n = c->d->state_dim;
    const size_t m = c->d->meas_dim;
    const size_t p = c->d->ctrl_dim;
    const size_t T = c->d->steps;
    const size_t ms = c->d->shared_model ? 0u : 1u;
    const size_t p_out_stride = c->d->store_all_P ? (T * n * n) : (n * n);

    for (;;) {
        if (atomic_load_explicit(&c->first_err, memory_order_relaxed) != 0) {
            break;
        }
        uint32_t b =
            atomic_fetch_add_explicit(&c->next_b, 1u, memory_order_relaxed);
        if (b >= c->b_end) break;
        bm_status st = kalman_one_f32(
            c->d, c->F + (size_t)b * ms * n * n,
            p > 0u ? (c->G + (size_t)b * ms * n * p) : NULL,
            c->H + (size_t)b * ms * m * n, c->Q + (size_t)b * ms * n * n,
            c->R + (size_t)b * ms * m * m, c->x0 + (size_t)b * n,
            c->P0 + (size_t)b * n * n, c->Y + (size_t)b * T * m,
            p > 0u ? (c->U + (size_t)b * T * p) : NULL,
            c->x_out + (size_t)b * T * n,
            c->P_out != NULL ? (c->P_out + (size_t)b * p_out_stride) : NULL,
            c->loglik_out != NULL ? (c->loglik_out + b) : NULL, c->do_smooth,
            ws);
        if (st != BM_OK) {
            int expected = 0;
            atomic_compare_exchange_strong(&c->first_err, &expected, (int)st);
            break;
        }
    }
}

static bm_status kalman_run_f32_range(
    const bm_opt_kalman_desc *desc, const float *F, const float *G,
    const float *H, const float *Q, const float *R, const float *x0,
    const float *P0, const float *Y, const float *U, float *x_out, float *P_out,
    float *loglik_out, int do_smooth, uint32_t b_start, uint32_t b_end,
    uint32_t threads)
{
    bm_status st = bm_opt_kalman_desc_check(desc);
    if (st != BM_OK) return st;
    if (threads > BM_OPT_MAX_THREADS) return BM_ERR_RANGE;
    if (b_start > b_end || b_end > desc->batch) return BM_ERR_ARG;
    if (F == NULL || H == NULL || Q == NULL || R == NULL || x0 == NULL ||
        P0 == NULL || Y == NULL || x_out == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->ctrl_dim > 0u && (G == NULL || U == NULL)) {
        return BM_ERR_ARG;
    }
    if (b_start == b_end) return BM_OK;

    const size_t n = desc->state_dim;
    const size_t m = desc->meas_dim;
    const size_t T = desc->steps;
    const size_t x_bytes = (size_t)desc->batch * T * n * sizeof(float);
    const size_t p_bytes =
        (size_t)desc->batch * (desc->store_all_P ? T : 1u) * n * n * sizeof(float);
    const size_t ll_bytes = (size_t)desc->batch * sizeof(float);
    if (ptrs_overlap(x_out, x_bytes, P_out, p_bytes) ||
        ptrs_overlap(x_out, x_bytes, loglik_out, ll_bytes) ||
        ptrs_overlap(P_out, p_bytes, loglik_out, ll_bytes)) {
        return BM_ERR_ARG;
    }

    const uint32_t count = b_end - b_start;
    const uint32_t nt = resolve_threads(threads, count, 1u);
    const size_t nn = n * n;
    const size_t nm = n * m;
    const size_t mm = m * m;
    size_t ws_stride = 4u * align64(nn * sizeof(float)) +
                       3u * align64(nm * sizeof(float)) +
                       align64(mm * sizeof(float)) +
                       2u * align64(n * sizeof(float)) +
                       align64(m * sizeof(float));
    if (do_smooth && (!desc->store_all_P || P_out == NULL)) {
        ws_stride += align64(T * nn * sizeof(float));
    }
    ws_stride = align128(ws_stride);

    int slot = -1;
    uint8_t *ws = (uint8_t *)opt_scratch_borrow((size_t)nt * ws_stride, &slot);
    if (ws == NULL) return BM_ERR_MEMORY;

    kalman_f32_ctx ctx = {desc,       F,         G,       H,        Q,
                          R,          x0,        P0,      Y,        U,
                          x_out,      P_out,     loglik_out, do_smooth,
                          b_start,    b_end,     ws,      ws_stride, b_start, 0};
    if (nt > 1u) {
        bm_sme_pool_run(kalman_f32_worker, &ctx, nt);
    } else {
        kalman_f32_worker(&ctx, 0u);
    }
    opt_scratch_release(slot, ws);
    int err = atomic_load(&ctx.first_err);
    return err != 0 ? (bm_status)err : BM_OK;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_opt_kalman_filter_range(
    const bm_opt_kalman_desc *desc, const float *F, const float *G,
    const float *H, const float *Q, const float *R, const float *x0,
    const float *P0, const float *Y, const float *U, float *x_filt,
    float *P_out, float *loglik_out, uint32_t b_start, uint32_t b_end,
    uint32_t threads)
{
    return kalman_run_f32_range(desc, F, G, H, Q, R, x0, P0, Y, U, x_filt,
                                P_out, loglik_out, 0, b_start, b_end, threads);
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_opt_kalman_smooth_range(
    const bm_opt_kalman_desc *desc, const float *F, const float *G,
    const float *H, const float *Q, const float *R, const float *x0,
    const float *P0, const float *Y, const float *U, float *x_smooth,
    float *P_out, float *loglik_out, uint32_t b_start, uint32_t b_end,
    uint32_t threads)
{
    return kalman_run_f32_range(desc, F, G, H, Q, R, x0, P0, Y, U, x_smooth,
                                P_out, loglik_out, 1, b_start, b_end, threads);
}

bm_status bm_cpu_opt_kalman_filter(const bm_opt_kalman_desc *desc,
                                   const float *F, const float *G,
                                   const float *H, const float *Q,
                                   const float *R, const float *x0,
                                   const float *P0, const float *Y,
                                   const float *U, float *x_filt, float *P_out,
                                   float *loglik_out, uint32_t threads)
{
    if (desc == NULL) return BM_ERR_ARG;
    return kalman_run_f32_range(desc, F, G, H, Q, R, x0, P0, Y, U, x_filt,
                                P_out, loglik_out, 0, 0u, desc->batch, threads);
}

bm_status bm_cpu_opt_kalman_smooth(const bm_opt_kalman_desc *desc,
                                   const float *F, const float *G,
                                   const float *H, const float *Q,
                                   const float *R, const float *x0,
                                   const float *P0, const float *Y,
                                   const float *U, float *x_smooth,
                                   float *P_out, float *loglik_out,
                                   uint32_t threads)
{
    if (desc == NULL) return BM_ERR_ARG;
    return kalman_run_f32_range(desc, F, G, H, Q, R, x0, P0, Y, U, x_smooth,
                                P_out, loglik_out, 1, 0u, desc->batch, threads);
}

// --- FP64 Batched Kalman Filter & RTS Smoother ---

typedef struct kalman_f64_ctx {
    const bm_opt_kalman_desc *d;
    const double *F;
    const double *G;
    const double *H;
    const double *Q;
    const double *R;
    const double *x0;
    const double *P0;
    const double *Y;
    const double *U;
    double *x_out;
    double *P_out;
    double *loglik_out;
    int do_smooth;
    uint8_t *ws_base;
    size_t ws_stride;
    _Atomic uint32_t next_b;
    _Atomic int first_err;
} kalman_f64_ctx;

static bm_status kalman_one_f64(const bm_opt_kalman_desc *d, const double *F,
                                const double *G, const double *H,
                                const double *Q, const double *R,
                                const double *x0, const double *P0,
                                const double *Y, const double *U, double *x_out,
                                double *P_out, double *loglik_out,
                                int do_smooth, uint8_t *ws)
{
    const size_t n = d->state_dim;
    const size_t m = d->meas_dim;
    const size_t p = d->ctrl_dim;
    const size_t T = d->steps;
    const size_t nn = n * n;
    const size_t nm = n * m;
    const size_t mm = m * m;

    size_t off = 0u;
    double *P = (double *)(ws + off);
    off += align64(nn * sizeof(double));
    double *T1 = (double *)(ws + off);
    off += align64(nn * sizeof(double));
    double *T2 = (double *)(ws + off);
    off += align64(nn * sizeof(double));
    double *A = (double *)(ws + off);
    off += align64(nn * sizeof(double));
    double *PHt = (double *)(ws + off);
    off += align64(nm * sizeof(double));
    double *K = (double *)(ws + off);
    off += align64(nm * sizeof(double));
    double *KR = (double *)(ws + off);
    off += align64(nm * sizeof(double));
    double *S = (double *)(ws + off);
    off += align64(mm * sizeof(double));
    double *x = (double *)(ws + off);
    off += align64(n * sizeof(double));
    double *xp = (double *)(ws + off);
    off += align64(n * sizeof(double));
    double *nu = (double *)(ws + off);
    off += align64(m * sizeof(double));
    double *P_hist =
        (do_smooth && (!d->store_all_P || P_out == NULL)) ? (double *)(ws + off)
                                                          : NULL;

    memcpy(x, x0, n * sizeof(double));
    memcpy(P, P0, nn * sizeof(double));
    double ll = 0.0;
    const double ll_const = (double)m * OPT_LN_2PI;

    for (size_t t = 0u; t < T; t++) {
        for (size_t i = 0u; i < n; i++) {
            double v = neon_dot_f64(F + i * n, x, n);
            if (p > 0u) v += neon_dot_f64(G + i * p, U + t * p, p);
            xp[i] = v;
        }
        small_gemm_nn_f64(n, n, n, F, P, T1);
        small_gemm_nt_f64(n, n, n, T1, F, Q, P);
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = i + 1u; j < n; j++) {
                double s = 0.5 * (P[i * n + j] + P[j * n + i]);
                P[i * n + j] = s;
                P[j * n + i] = s;
            }
        }
        const double *yt = Y + t * m;
        for (size_t i = 0u; i < m; i++) {
            nu[i] = yt[i] - neon_dot_f64(H + i * n, xp, n);
        }
        small_gemm_nt_f64(n, m, n, P, H, NULL, PHt);
        small_gemm_nn_f64(m, m, n, H, PHt, S);
        for (size_t i = 0u; i < m; i++) {
            for (size_t j = 0u; j <= i; j++) {
                double v = 0.5 * (S[i * m + j] + S[j * m + i]) +
                           0.5 * (R[i * m + j] + R[j * m + i]);
                S[i * m + j] = v;
                S[j * m + i] = v;
            }
        }
        if (small_chol_f64(S, m) != 0) return BM_ERR_NONFINITE;

        double log_det = 0.0, maha = 0.0;
        for (size_t i = 0u; i < m; i++) {
            double acc = nu[i];
            for (size_t j = 0u; j < i; j++) acc -= S[i * m + j] * KR[j];
            double d_ii = S[i * m + i];
            double wi = acc / d_ii;
            KR[i] = wi;
            log_det += log(d_ii);
            maha += wi * wi;
        }
        ll += -0.5 * (ll_const + 2.0 * log_det + maha);

        memcpy(K, PHt, nm * sizeof(double));
        for (size_t i = 0u; i < n; i++) {
            chol_solve_vec_f64(S, NULL, m, K + i * m);
        }
        for (size_t i = 0u; i < n; i++) {
            x[i] = xp[i] + neon_dot_f64(K + i * m, nu, m);
        }
        if (d->joseph_form) {
            small_gemm_nn_f64(n, n, m, K, H, A);
            for (size_t i = 0u; i < nn; i++) A[i] = -A[i];
            for (size_t i = 0u; i < n; i++) A[i * n + i] += 1.0;
            small_gemm_nn_f64(n, n, n, A, P, T1);
            small_gemm_nt_f64(n, n, n, T1, A, NULL, T2);
            small_gemm_nn_f64(n, m, m, K, R, KR);
            small_gemm_nt_f64(n, n, m, KR, K, T2, P);
        } else {
            small_gemm_nn_f64(n, n, m, K, H, A);
            for (size_t i = 0u; i < nn; i++) A[i] = -A[i];
            for (size_t i = 0u; i < n; i++) A[i * n + i] += 1.0;
            small_gemm_nn_f64(n, n, n, A, P, T1);
            memcpy(P, T1, nn * sizeof(double));
        }
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = i + 1u; j < n; j++) {
                double s = 0.5 * (P[i * n + j] + P[j * n + i]);
                P[i * n + j] = s;
                P[j * n + i] = s;
            }
        }
        memcpy(x_out + t * n, x, n * sizeof(double));
        if (do_smooth) {
            if (d->store_all_P && P_out != NULL) {
                memcpy(P_out + t * nn, P, nn * sizeof(double));
            } else if (P_hist != NULL) {
                memcpy(P_hist + t * nn, P, nn * sizeof(double));
            }
        } else if (P_out != NULL && d->store_all_P) {
            memcpy(P_out + t * nn, P, nn * sizeof(double));
        }
    }

    if (loglik_out != NULL) *loglik_out = ll;
    if (!do_smooth) {
        if (P_out != NULL && !d->store_all_P) memcpy(P_out, P, nn * sizeof(double));
        return BM_OK;
    }

    double *P_src_base = (d->store_all_P && P_out != NULL) ? P_out : P_hist;
    for (size_t step = T - 1u; step > 0u; step--) {
        const size_t t = step - 1u;
        const double *xf = x_out + t * n;
        const double *Pf = P_src_base + t * nn;
        for (size_t i = 0u; i < n; i++) {
            double v = neon_dot_f64(F + i * n, xf, n);
            if (p > 0u) v += neon_dot_f64(G + i * p, U + (t + 1u) * p, p);
            xp[i] = v;
        }
        small_gemm_nn_f64(n, n, n, F, Pf, T1);
        small_gemm_nt_f64(n, n, n, T1, F, Q, T2);
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = i + 1u; j < n; j++) {
                double s = 0.5 * (T2[i * n + j] + T2[j * n + i]);
                T2[i * n + j] = s;
                T2[j * n + i] = s;
            }
        }
        memcpy(A, T2, nn * sizeof(double));
        if (small_chol_f64(A, n) != 0) {
            double tr = 0.0;
            for (size_t i = 0u; i < n; i++) tr += T2[i * n + i];
            double jit = 1e-12 * fmax(tr / (double)n, 1.0);
            memcpy(A, T2, nn * sizeof(double));
            for (size_t i = 0u; i < n; i++) A[i * n + i] += jit;
            if (small_chol_f64(A, n) != 0) return BM_ERR_NONFINITE;
        }
        for (size_t i = 0u; i < nn; i++) P[i] -= T2[i];
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = 0u; j < n; j++) T2[i * n + j] = T1[j * n + i];
            chol_solve_vec_f64(A, NULL, n, T2 + i * n);
        }
        for (size_t i = 0u; i < n; i++) xp[i] = x[i] - xp[i];
        for (size_t i = 0u; i < n; i++) {
            x[i] = xf[i] + neon_dot_f64(T2 + i * n, xp, n);
        }
        memcpy(x_out + t * n, x, n * sizeof(double));
        small_gemm_nn_f64(n, n, n, T2, P, T1);
        small_gemm_nt_f64(n, n, n, T1, T2, Pf, P);
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = i + 1u; j < n; j++) {
                double s = 0.5 * (P[i * n + j] + P[j * n + i]);
                P[i * n + j] = s;
                P[j * n + i] = s;
            }
        }
        if (d->store_all_P && P_out != NULL) {
            memcpy(P_out + t * nn, P, nn * sizeof(double));
        }
    }
    if (P_out != NULL && !d->store_all_P) memcpy(P_out, P, nn * sizeof(double));
    return BM_OK;
}

static void kalman_f64_worker(void *vctx, uint32_t tid)
{
    kalman_f64_ctx *c = (kalman_f64_ctx *)vctx;
    uint8_t *ws = c->ws_base + (size_t)tid * c->ws_stride;
    const size_t n = c->d->state_dim;
    const size_t m = c->d->meas_dim;
    const size_t p = c->d->ctrl_dim;
    const size_t T = c->d->steps;
    const size_t ms = c->d->shared_model ? 0u : 1u;
    const size_t p_out_stride = c->d->store_all_P ? (T * n * n) : (n * n);

    for (;;) {
        if (atomic_load_explicit(&c->first_err, memory_order_relaxed) != 0) {
            break;
        }
        uint32_t b =
            atomic_fetch_add_explicit(&c->next_b, 1u, memory_order_relaxed);
        if (b >= c->d->batch) break;
        bm_status st = kalman_one_f64(
            c->d, c->F + (size_t)b * ms * n * n,
            p > 0u ? (c->G + (size_t)b * ms * n * p) : NULL,
            c->H + (size_t)b * ms * m * n, c->Q + (size_t)b * ms * n * n,
            c->R + (size_t)b * ms * m * m, c->x0 + (size_t)b * n,
            c->P0 + (size_t)b * n * n, c->Y + (size_t)b * T * m,
            p > 0u ? (c->U + (size_t)b * T * p) : NULL,
            c->x_out + (size_t)b * T * n,
            c->P_out != NULL ? (c->P_out + (size_t)b * p_out_stride) : NULL,
            c->loglik_out != NULL ? (c->loglik_out + b) : NULL, c->do_smooth,
            ws);
        if (st != BM_OK) {
            int expected = 0;
            atomic_compare_exchange_strong(&c->first_err, &expected, (int)st);
            break;
        }
    }
}

static bm_status kalman_run_f64(const bm_opt_kalman_desc *desc, const double *F,
                                const double *G, const double *H,
                                const double *Q, const double *R,
                                const double *x0, const double *P0,
                                const double *Y, const double *U, double *x_out,
                                double *P_out, double *loglik_out,
                                int do_smooth, uint32_t threads)
{
    bm_status st = bm_opt_kalman_desc_check(desc);
    if (st != BM_OK) return st;
    if (threads > BM_OPT_MAX_THREADS) return BM_ERR_RANGE;
    if (F == NULL || H == NULL || Q == NULL || R == NULL || x0 == NULL ||
        P0 == NULL || Y == NULL || x_out == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->ctrl_dim > 0u && (G == NULL || U == NULL)) return BM_ERR_ARG;

    const size_t n = desc->state_dim;
    const size_t m = desc->meas_dim;
    const size_t T = desc->steps;
    const size_t x_bytes = (size_t)desc->batch * T * n * sizeof(double);
    const size_t p_bytes = (size_t)desc->batch *
                           (desc->store_all_P ? T : 1u) * n * n * sizeof(double);
    const size_t ll_bytes = (size_t)desc->batch * sizeof(double);
    if (ptrs_overlap(x_out, x_bytes, P_out, p_bytes) ||
        ptrs_overlap(x_out, x_bytes, loglik_out, ll_bytes) ||
        ptrs_overlap(P_out, p_bytes, loglik_out, ll_bytes)) {
        return BM_ERR_ARG;
    }

    const uint32_t nt = resolve_threads(threads, desc->batch, 1u);
    const size_t nn = n * n, nm = n * m, mm = m * m;
    size_t ws_stride = 4u * align64(nn * sizeof(double)) +
                       3u * align64(nm * sizeof(double)) +
                       align64(mm * sizeof(double)) +
                       2u * align64(n * sizeof(double)) +
                       align64(m * sizeof(double));
    if (do_smooth && (!desc->store_all_P || P_out == NULL)) {
        ws_stride += align64(T * nn * sizeof(double));
    }
    ws_stride = align128(ws_stride);

    int slot = -1;
    uint8_t *ws = (uint8_t *)opt_scratch_borrow((size_t)nt * ws_stride, &slot);
    if (ws == NULL) return BM_ERR_MEMORY;

    kalman_f64_ctx ctx = {desc,  F,     G,          H,         Q,  R,
                          x0,    P0,    Y,          U,         x_out, P_out,
                          loglik_out, do_smooth, ws, ws_stride, 0u, 0};
    if (nt > 1u) {
        bm_sme_pool_run(kalman_f64_worker, &ctx, nt);
    } else {
        kalman_f64_worker(&ctx, 0u);
    }
    opt_scratch_release(slot, ws);
    int err = atomic_load(&ctx.first_err);
    return err != 0 ? (bm_status)err : BM_OK;
}

bm_status bm_cpu_opt_kalman_filter_f64(const bm_opt_kalman_desc *desc,
                                       const double *F, const double *G,
                                       const double *H, const double *Q,
                                       const double *R, const double *x0,
                                       const double *P0, const double *Y,
                                       const double *U, double *x_filt,
                                       double *P_out, double *loglik_out,
                                       uint32_t threads)
{
    return kalman_run_f64(desc, F, G, H, Q, R, x0, P0, Y, U, x_filt, P_out,
                          loglik_out, 0, threads);
}

bm_status bm_cpu_opt_kalman_smooth_f64(const bm_opt_kalman_desc *desc,
                                       const double *F, const double *G,
                                       const double *H, const double *Q,
                                       const double *R, const double *x0,
                                       const double *P0, const double *Y,
                                       const double *U, double *x_smooth,
                                       double *P_out, double *loglik_out,
                                       uint32_t threads)
{
    return kalman_run_f64(desc, F, G, H, Q, R, x0, P0, Y, U, x_smooth, P_out,
                          loglik_out, 1, threads);
}

// ---------------------------------------------------------------------------
// 3. Multi-RHS Non-Negative Least Squares (NNLS: Dual-SME2 Gram + BPP / FISTA)
// ---------------------------------------------------------------------------

static double power_lipschitz_f64(const double *G, size_t n)
{
    double v[512];
    double w_stk[512];
    double *vec = n <= 512u ? v : (double *)malloc(n * sizeof(double));
    double *w = n <= 512u ? w_stk : (double *)malloc(n * sizeof(double));
    if (vec == NULL || w == NULL) {
        if (vec != NULL && vec != v) free(vec);
        if (w != NULL && w != w_stk) free(w);
        double trace = 0.0;
        for (size_t i = 0u; i < n; i++) trace += fabs(G[i * n + i]);
        return trace > 0.0 ? trace : 1.0;
    }
    double inv_sq = 1.0 / sqrt((double)n);
    for (size_t i = 0u; i < n; i++) vec[i] = inv_sq;
    double lam = 0.0;
    for (int it = 0; it < 24; it++) {
        double norm2 = 0.0;
        for (size_t i = 0u; i < n; i++) {
            double s = neon_dot_f64(G + i * n, vec, n);
            w[i] = s;
            norm2 += s * s;
        }
        double nm = sqrt(norm2);
        if (!(nm > 0.0) || !isfinite(nm)) {
            lam = 0.0;
            break;
        }
        lam = nm;
        double inv = 1.0 / nm;
        for (size_t i = 0u; i < n; i++) vec[i] = w[i] * inv;
    }
    if (vec != v) free(vec);
    if (w != w_stk) free(w);
    return lam > 0.0 ? lam : 1.0;
}

static float power_lipschitz_f32(const float *G, size_t n)
{
    double *vec = (double *)malloc(n * sizeof(double));
    double *w = (double *)malloc(n * sizeof(double));
    if (vec == NULL || w == NULL) {
        free(vec);
        free(w);
        double tr = 0.0;
        for (size_t i = 0u; i < n; i++) tr += fabs((double)G[i * n + i]);
        return tr > 0.0 ? (float)tr : 1.0f;
    }
    double inv_sq = 1.0 / sqrt((double)n);
    for (size_t i = 0u; i < n; i++) vec[i] = inv_sq;
    double lam = 0.0;
    for (int it = 0; it < 24; it++) {
        double norm2 = 0.0;
        for (size_t i = 0u; i < n; i++) {
            const float *gi = G + i * n;
            double s = 0.0;
            for (size_t j = 0u; j < n; j++) s += (double)gi[j] * vec[j];
            w[i] = s;
            norm2 += s * s;
        }
        double nm = sqrt(norm2);
        if (!(nm > 0.0) || !isfinite(nm)) {
            lam = 0.0;
            break;
        }
        lam = nm;
        double inv = 1.0 / nm;
        for (size_t i = 0u; i < n; i++) vec[i] = w[i] * inv;
    }
    free(vec);
    free(w);
    return lam > 0.0 ? (float)lam : 1.0f;
}

static double nnls_kkt_res_f64(const double *G, const double *c,
                               const double *x, size_t n, double *g_buf)
{
    double c_inf = 1.0, x_inf = 1.0;
    for (size_t i = 0u; i < n; i++) {
        double ac = fabs(c[i]);
        if (ac > c_inf) c_inf = ac;
        double ax = fabs(x[i]);
        if (ax > x_inf) x_inf = ax;
    }
    double res = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double gi = neon_dot_f64(G + i * n, x, n) - c[i];
        if (g_buf != NULL) g_buf[i] = gi;
        double pv = x[i] < 0.0 ? -x[i] : 0.0;
        double dv = gi < 0.0 ? (-gi / c_inf) : 0.0;
        double cv = fabs(x[i] * gi) / (c_inf * x_inf);
        if (pv > res) res = pv;
        if (dv > res) res = dv;
        if (cv > res) res = cv;
    }
    return res;
}

static double nnls_kkt_res_f32(const float *G, const float *c, const float *x,
                               size_t n, float *g_buf)
{
    double c_inf = 1.0, x_inf = 1.0;
    for (size_t i = 0u; i < n; i++) {
        double ac = fabs((double)c[i]);
        if (ac > c_inf) c_inf = ac;
        double ax = fabs((double)x[i]);
        if (ax > x_inf) x_inf = ax;
    }
    double res = 0.0;
    for (size_t i = 0u; i < n; i++) {
        float gi = neon_dot_f32(G + i * n, x, n) - c[i];
        if (g_buf != NULL) g_buf[i] = gi;
        double pv = x[i] < 0.0f ? -(double)x[i] : 0.0;
        double dv = gi < 0.0f ? (-(double)gi / c_inf) : 0.0;
        double cv = fabs((double)x[i] * (double)gi) / (c_inf * x_inf);
        if (pv > res) res = pv;
        if (dv > res) res = dv;
        if (cv > res) res = cv;
    }
    return res;
}

static void nnls_fista_one_f64(const double *G, const double *c, size_t n,
                               double L, uint32_t max_iters, double tol,
                               double *x, double *y, double *x_prev, double *g,
                               uint32_t *iters_out, uint32_t *conv_out,
                               double *kkt_out)
{
    const double step = 1.0 / (1.001 * L);
    memset(x, 0, n * sizeof(double));
    memset(y, 0, n * sizeof(double));
    double t = 1.0;
    uint32_t used = 0u, conv = 0u;
    double last_kkt = 0.0;

    for (uint32_t it = 0u; it < max_iters; it++) {
        used = it + 1u;
        memcpy(x_prev, x, n * sizeof(double));
        double restart_dot = 0.0;
        for (size_t i = 0u; i < n; i++) {
            double gi = neon_dot_f64(G + i * n, y, n) - c[i];
            double xn = y[i] - step * gi;
            if (xn < 0.0) xn = 0.0;
            x[i] = xn;
            restart_dot += (y[i] - xn) * (xn - x_prev[i]);
        }
        if (restart_dot > 0.0) {
            t = 1.0;
            memcpy(y, x, n * sizeof(double));
        } else {
            double t_next = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t * t));
            double beta = (t - 1.0) / t_next;
            for (size_t i = 0u; i < n; i++) {
                y[i] = x[i] + beta * (x[i] - x_prev[i]);
            }
            t = t_next;
        }
        if ((it + 1u) % 16u == 0u || it + 1u == max_iters) {
            last_kkt = nnls_kkt_res_f64(G, c, x, n, g);
            if (last_kkt <= tol) {
                conv = 1u;
                break;
            }
        }
    }
    *iters_out = used;
    *conv_out = conv;
    *kkt_out = last_kkt;
}

static void nnls_bpp_one_f64(const double *G, const double *c, size_t n,
                             double L, uint32_t max_iters, double tol,
                             double *x, double *subG, double *subX, double *g,
                             double *chol_pack, uint8_t *passive,
                             uint32_t *f_idx, uint32_t *a_idx,
                             uint32_t *iters_out, uint32_t *conv_out,
                             double *kkt_out)
{
    double c_inf = 1.0;
    for (size_t i = 0u; i < n; i++) {
        double ac = fabs(c[i]);
        if (ac > c_inf) c_inf = ac;
        passive[i] = (c[i] > 0.0) ? 1u : 0u;
    }
    const double feas_eps = tol > 1e-13 ? 1e-13 : tol * 0.1;
    const double dual_eps = (tol > 1e-13 ? 1e-13 : tol * 0.1) * c_inf;

    size_t best_infeas = n + 1u;
    int murty_budget = 3;
    uint32_t used = 0u;
    uint32_t conv = 0u;
    int singular = 0;

    for (uint32_t it = 0u; it < max_iters; it++) {
        used = it + 1u;
        size_t nf = 0u, na = 0u;
        for (size_t i = 0u; i < n; i++) {
            if (passive[i]) {
                f_idx[nf++] = (uint32_t)i;
            } else {
                a_idx[na++] = (uint32_t)i;
            }
        }
        memset(x, 0, n * sizeof(double));
        if (nf > 0u) {
            if (nf >= 48u && bm_sme_f64_present()) {
                // Zero upper triangle so SME2 16x32 diagonal tiles never touch uninit bytes
                for (size_t ii = 0u; ii < nf; ii++) {
                    const double *grow = G + (size_t)f_idx[ii] * n;
                    double *srow = subG + ii * nf;
                    for (size_t jj = 0u; jj <= ii; jj++) {
                        srow[jj] = grow[f_idx[jj]];
                    }
                    if (ii + 1u < nf) {
                        memset(srow + ii + 1u, 0,
                               (nf - ii - 1u) * sizeof(double));
                    }
                    subX[ii] = c[f_idx[ii]];
                }
            } else {
                for (size_t ii = 0u; ii < nf; ii++) {
                    const double *grow = G + (size_t)f_idx[ii] * n;
                    double *srow = subG + ii * nf;
                    for (size_t jj = 0u; jj <= ii; jj++) {
                        srow[jj] = grow[f_idx[jj]];
                    }
                    subX[ii] = c[f_idx[ii]];
                }
            }
            if (small_chol_sme_f64(subG, nf, chol_pack) != 0) {
                singular = 1;
                break;
            }
            chol_solve_vec_f64(subG, NULL, nf, subX);
            for (size_t ii = 0u; ii < nf; ii++) {
                x[f_idx[ii]] = subX[ii];
            }
        }
        // Contiguous NEON column-AXPY for g = G * x - c (zero random gather!)
        for (size_t j = 0u; j < n; j++) {
            g[j] = -c[j];
        }
        for (size_t ii = 0u; ii < nf; ii++) {
            double xi = subX[ii];
            if (xi != 0.0) {
                neon_axpy_f64(xi, G + (size_t)f_idx[ii] * n, g, n);
            }
        }
        size_t n_v1 = 0u, n_v2 = 0u;
        size_t max_bad = 0u;
        int has_bad = 0;
        for (size_t ii = 0u; ii < nf; ii++) {
            uint32_t idx = f_idx[ii];
            if (x[idx] < -feas_eps) {
                n_v1++;
                if (!has_bad || idx > max_bad) {
                    max_bad = idx;
                    has_bad = 1;
                }
            }
        }
        for (size_t jj = 0u; jj < na; jj++) {
            uint32_t idx = a_idx[jj];
            if (g[idx] < -dual_eps) {
                n_v2++;
                if (!has_bad || idx > max_bad) {
                    max_bad = idx;
                    has_bad = 1;
                }
            }
        }
        size_t infeas = n_v1 + n_v2;
        if (infeas == 0u) {
            double x_inf = 1.0;
            for (size_t i = 0u; i < n; i++) {
                if (x[i] < 0.0) x[i] = 0.0;
                if (x[i] > x_inf) x_inf = x[i];
            }
            double kkt_res = 0.0;
            for (size_t i = 0u; i < n; i++) {
                double gi = g[i];
                double dv = gi < 0.0 ? (-gi / c_inf) : 0.0;
                double cv = fabs(x[i] * gi) / (c_inf * x_inf);
                if (dv > kkt_res) kkt_res = dv;
                if (cv > kkt_res) kkt_res = cv;
            }
            *iters_out = used;
            *conv_out = 1u;
            *kkt_out = kkt_res;
            return;
        }
        if (infeas < best_infeas) {
            best_infeas = infeas;
            murty_budget = 3;
            for (size_t ii = 0u; ii < nf; ii++) {
                if (x[f_idx[ii]] < -feas_eps) passive[f_idx[ii]] = 0u;
            }
            for (size_t jj = 0u; jj < na; jj++) {
                if (g[a_idx[jj]] < -dual_eps) passive[a_idx[jj]] = 1u;
            }
        } else if (murty_budget > 0) {
            murty_budget--;
            for (size_t ii = 0u; ii < nf; ii++) {
                if (x[f_idx[ii]] < -feas_eps) passive[f_idx[ii]] = 0u;
            }
            for (size_t jj = 0u; jj < na; jj++) {
                if (g[a_idx[jj]] < -dual_eps) passive[a_idx[jj]] = 1u;
            }
        } else {
            passive[max_bad] = passive[max_bad] ? 0u : 1u;
        }
    }

    if (singular || !conv) {
        // Fallback to FISTA with adaptive restart on rank-deficient / stalled RHS.
        double *y_tmp = subG;
        double *xp_tmp = subX;
        uint32_t f_iters = max_iters < 1000u ? 1000u : max_iters;
        nnls_fista_one_f64(G, c, n, L, f_iters, tol, x, y_tmp, xp_tmp, g,
                           iters_out, conv_out, kkt_out);
        return;
    }
    *iters_out = used;
    *conv_out = 1u;
    *kkt_out = nnls_kkt_res_f64(G, c, x, n, g);
}

typedef struct nnls_f64_ctx {
    const double *G;
    const double *C;
    double *X_out;
    size_t n;
    size_t k_rhs;
    double L;
    uint32_t max_iters;
    double tol;
    bm_opt_nnls_algo algo;
    uint8_t *ws_base;
    size_t ws_stride;
    _Atomic size_t next_r;
    uint32_t *t_iters;
    uint32_t *t_conv;
    double *t_kkt;
} nnls_f64_ctx;

static void nnls_f64_worker(void *vctx, uint32_t tid)
{
    nnls_f64_ctx *ctx = (nnls_f64_ctx *)vctx;
    const size_t n = ctx->n;
    uint8_t *ws = ctx->ws_base + (size_t)tid * ctx->ws_stride;
    size_t off = 0u;
    double *subG = (double *)(ws + off);
    off += align64(n * n * sizeof(double));
    double *c_col = (double *)(ws + off);
    off += align64(n * sizeof(double));
    double *x_col = (double *)(ws + off);
    off += align64(n * sizeof(double));
    double *subX = (double *)(ws + off);
    off += align64(n * sizeof(double));
    double *g = (double *)(ws + off);
    off += align64(n * sizeof(double));
    uint8_t *passive = ws + off;
    off += align64(n * sizeof(uint8_t));
    uint32_t *f_idx = (uint32_t *)(ws + off);
    off += align64(n * sizeof(uint32_t));
    uint32_t *a_idx = (uint32_t *)(ws + off);
    off += align64(n * sizeof(uint32_t));
    double *chol_pack = (double *)(ws + off);

    uint32_t max_it = 0u, conv = 0u;
    double max_kkt = 0.0;
    for (;;) {
        size_t r =
            atomic_fetch_add_explicit(&ctx->next_r, 1u, memory_order_relaxed);
        if (r >= ctx->k_rhs) break;
        for (size_t i = 0u; i < n; i++) {
            c_col[i] = ctx->C[i * ctx->k_rhs + r];
        }
        uint32_t it = 0u, cv = 0u;
        double kkt = 0.0;
        if (ctx->algo == BM_OPT_NNLS_FISTA) {
            nnls_fista_one_f64(ctx->G, c_col, n, ctx->L, ctx->max_iters,
                               ctx->tol, x_col, subG, subX, g, &it, &cv, &kkt);
        } else {
            nnls_bpp_one_f64(ctx->G, c_col, n, ctx->L, ctx->max_iters, ctx->tol,
                             x_col, subG, subX, g, chol_pack, passive, f_idx,
                             a_idx, &it, &cv, &kkt);
        }
        for (size_t i = 0u; i < n; i++) {
            ctx->X_out[i * ctx->k_rhs + r] = x_col[i];
        }
        if (it > max_it) max_it = it;
        conv += cv;
        if (kkt > max_kkt) max_kkt = kkt;
    }
    ctx->t_iters[tid] = max_it;
    ctx->t_conv[tid] = conv;
    ctx->t_kkt[tid] = max_kkt;
}

bm_status bm_cpu_opt_nnls_f64(const bm_opt_nnls_desc *desc, const double *A,
                              const double *B, double *X_out,
                              bm_opt_nnls_info *info_out, uint32_t threads)
{
    bm_status st = bm_opt_nnls_desc_check(desc);
    if (st != BM_OK) return st;
    if (threads > BM_OPT_MAX_THREADS) return BM_ERR_RANGE;
    if (A == NULL || B == NULL || X_out == NULL) return BM_ERR_ARG;

    const size_t m = desc->m, n = desc->n, k_rhs = desc->k_rhs;
    const size_t a_bytes = m * n * sizeof(double);
    const size_t b_bytes = m * k_rhs * sizeof(double);
    const size_t x_bytes = n * k_rhs * sizeof(double);
    if (ptrs_overlap(X_out, x_bytes, A, a_bytes) ||
        ptrs_overlap(X_out, x_bytes, B, b_bytes)) {
        return BM_ERR_ARG;
    }

    const double tol = desc->tol > 0.0 ? desc->tol : 1e-10;
    const bm_opt_nnls_algo algo =
        (desc->algo == BM_OPT_NNLS_AUTO)
            ? (n <= 1024u ? BM_OPT_NNLS_BPP : BM_OPT_NNLS_FISTA)
            : desc->algo;
    const uint32_t max_iters =
        desc->max_iters > 0u ? desc->max_iters
                             : (algo == BM_OPT_NNLS_FISTA
                                    ? 1000u
                                    : (uint32_t)(n * 5u > 64u ? n * 5u : 64u));

    size_t sz_G = align128(n * n * sizeof(double));
    size_t sz_C = align128(n * k_rhs * sizeof(double));
    int gc_slot = -1;
    uint8_t *gc_buf = (uint8_t *)opt_scratch_borrow(sz_G + sz_C, &gc_slot);
    if (gc_buf == NULL) return BM_ERR_MEMORY;
    double *G = (double *)gc_buf;
    double *C = (double *)(gc_buf + sz_G);

    st = compute_gram_atb_f64(m, n, k_rhs, A, B, G, C, threads);
    if (st != BM_OK) {
        opt_scratch_release(gc_slot, gc_buf);
        return st;
    }

    // Compute Lipschitz only if needed (FISTA or singular fallback).
    double L = 1.0;
    if (algo == BM_OPT_NNLS_FISTA || m < n) {
        L = power_lipschitz_f64(G, n);
    } else {
        double diag_max = 0.0;
        for (size_t i = 0u; i < n; i++) {
            if (G[i * n + i] > diag_max) diag_max = G[i * n + i];
        }
        L = diag_max > 0.0 ? diag_max * (double)n : 1.0;
    }

    const uint32_t nt = resolve_threads(threads, k_rhs, 1u);
    const size_t pack_n = ((n + OPT_MR64 - 1u) / OPT_MR64) * OPT_MR64;
    const size_t ws_stride =
        align128(align64(n * n * sizeof(double)) +
                 4u * align64(n * sizeof(double)) +
                 align64(n * sizeof(uint8_t)) +
                 2u * align64(n * sizeof(uint32_t)) +
                 align64(pack_n * 32u * sizeof(double)));
    int ws_slot = -1;
    uint8_t *ws = (uint8_t *)opt_scratch_borrow((size_t)nt * ws_stride, &ws_slot);
    if (ws == NULL) {
        opt_scratch_release(gc_slot, gc_buf);
        return BM_ERR_MEMORY;
    }

    uint32_t t_iters[BM_OPT_MAX_THREADS] = {0};
    uint32_t t_conv[BM_OPT_MAX_THREADS] = {0};
    double t_kkt[BM_OPT_MAX_THREADS] = {0};
    nnls_f64_ctx ctx = {G,        C,         X_out,   n,        k_rhs,
                        L,        max_iters, tol,     algo,     ws,
                        ws_stride, 0u,       t_iters, t_conv,   t_kkt};
    if (nt > 1u) {
        bm_sme_pool_run(nnls_f64_worker, &ctx, nt);
    } else {
        nnls_f64_worker(&ctx, 0u);
    }
    opt_scratch_release(ws_slot, ws);
    opt_scratch_release(gc_slot, gc_buf);

    if (info_out != NULL) {
        uint32_t max_it = 0u, tot_cv = 0u;
        double max_kkt = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            if (t_iters[t] > max_it) max_it = t_iters[t];
            tot_cv += t_conv[t];
            if (t_kkt[t] > max_kkt) max_kkt = t_kkt[t];
        }
        info_out->max_iters_used = max_it;
        info_out->converged_rhs = tot_cv;
        info_out->max_kkt_res = max_kkt;
    }
    return BM_OK;
}

// --- FP32 CPU NNLS (BPP + FISTA with adaptive restart) ---

static void nnls_fista_one_f32(const float *G, const float *c, size_t n,
                               float L, uint32_t max_iters, double tol,
                               float *x, float *y, float *x_prev, float *g,
                               uint32_t *iters_out, uint32_t *conv_out,
                               double *kkt_out)
{
    const float step = 1.0f / (1.001f * L);
    memset(x, 0, n * sizeof(float));
    memset(y, 0, n * sizeof(float));
    float t = 1.0f;
    uint32_t used = 0u, conv = 0u;
    double last_kkt = 0.0;
    for (uint32_t it = 0u; it < max_iters; it++) {
        used = it + 1u;
        memcpy(x_prev, x, n * sizeof(float));
        double restart_dot = 0.0;
        for (size_t i = 0u; i < n; i++) {
            float gi = neon_dot_f32(G + i * n, y, n) - c[i];
            float xn = y[i] - step * gi;
            if (xn < 0.0f) xn = 0.0f;
            x[i] = xn;
            restart_dot += (double)(y[i] - xn) * (double)(xn - x_prev[i]);
        }
        if (restart_dot > 0.0) {
            t = 1.0f;
            memcpy(y, x, n * sizeof(float));
        } else {
            float t_next = 0.5f * (1.0f + sqrtf(1.0f + 4.0f * t * t));
            float beta = (t - 1.0f) / t_next;
            for (size_t i = 0u; i < n; i++) {
                y[i] = x[i] + beta * (x[i] - x_prev[i]);
            }
            t = t_next;
        }
        if ((it + 1u) % 16u == 0u || it + 1u == max_iters) {
            last_kkt = nnls_kkt_res_f32(G, c, x, n, g);
            if (last_kkt <= tol) {
                conv = 1u;
                break;
            }
        }
    }
    *iters_out = used;
    *conv_out = conv;
    *kkt_out = last_kkt;
}

static void nnls_bpp_one_f32(const float *G, const float *c, size_t n, float L,
                             uint32_t max_iters, double tol, float *x,
                             float *subG, float *subX, float *g,
                             uint8_t *passive, uint32_t *f_idx, uint32_t *a_idx,
                             uint32_t *iters_out, uint32_t *conv_out,
                             double *kkt_out)
{
    double c_inf = 1.0;
    for (size_t i = 0u; i < n; i++) {
        double ac = fabs((double)c[i]);
        if (ac > c_inf) c_inf = ac;
        passive[i] = (c[i] > 0.0f) ? 1u : 0u;
    }
    const float feas_eps = (float)(tol > 1e-6 ? 1e-6 : tol * 0.25);
    const float dual_eps = (float)((tol > 1e-6 ? 1e-6 : tol * 0.25) * c_inf);

    size_t best_infeas = n + 1u;
    int murty_budget = 3;
    uint32_t used = 0u, conv = 0u;
    int singular = 0;

    for (uint32_t it = 0u; it < max_iters; it++) {
        used = it + 1u;
        size_t nf = 0u, na = 0u;
        for (size_t i = 0u; i < n; i++) {
            if (passive[i]) f_idx[nf++] = (uint32_t)i;
            else a_idx[na++] = (uint32_t)i;
        }
        memset(x, 0, n * sizeof(float));
        if (nf > 0u) {
            for (size_t ii = 0u; ii < nf; ii++) {
                const float *grow = G + (size_t)f_idx[ii] * n;
                float *srow = subG + ii * nf;
                for (size_t jj = 0u; jj <= ii; jj++) srow[jj] = grow[f_idx[jj]];
                subX[ii] = c[f_idx[ii]];
            }
            if (small_chol_f32(subG, nf) != 0) {
                singular = 1;
                break;
            }
            chol_solve_vec_f32(subG, NULL, nf, subX);
            for (size_t ii = 0u; ii < nf; ii++) x[f_idx[ii]] = subX[ii];
        }
        size_t n_v1 = 0u, n_v2 = 0u, max_bad = 0u;
        int has_bad = 0;
        for (size_t ii = 0u; ii < nf; ii++) {
            uint32_t idx = f_idx[ii];
            if (x[idx] < -feas_eps) {
                n_v1++;
                if (!has_bad || idx > max_bad) {
                    max_bad = idx;
                    has_bad = 1;
                }
            }
        }
        for (size_t jj = 0u; jj < na; jj++) {
            uint32_t idx = a_idx[jj];
            const float *grow = G + (size_t)idx * n;
            float acc = -c[idx];
            for (size_t ii = 0u; ii < nf; ii++) {
                acc = fmaf(grow[f_idx[ii]], subX[ii], acc);
            }
            g[idx] = acc;
            if (acc < -dual_eps) {
                n_v2++;
                if (!has_bad || idx > max_bad) {
                    max_bad = idx;
                    has_bad = 1;
                }
            }
        }
        size_t infeas = n_v1 + n_v2;
        if (infeas == 0u) {
            for (size_t i = 0u; i < n; i++) {
                if (x[i] < 0.0f) x[i] = 0.0f;
            }
            conv = 1u;
            break;
        }
        if (infeas < best_infeas) {
            best_infeas = infeas;
            murty_budget = 3;
            for (size_t ii = 0u; ii < nf; ii++) {
                if (x[f_idx[ii]] < -feas_eps) passive[f_idx[ii]] = 0u;
            }
            for (size_t jj = 0u; jj < na; jj++) {
                if (g[a_idx[jj]] < -dual_eps) passive[a_idx[jj]] = 1u;
            }
        } else if (murty_budget > 0) {
            murty_budget--;
            for (size_t ii = 0u; ii < nf; ii++) {
                if (x[f_idx[ii]] < -feas_eps) passive[f_idx[ii]] = 0u;
            }
            for (size_t jj = 0u; jj < na; jj++) {
                if (g[a_idx[jj]] < -dual_eps) passive[a_idx[jj]] = 1u;
            }
        } else {
            passive[max_bad] = passive[max_bad] ? 0u : 1u;
        }
    }
    if (singular || !conv) {
        uint32_t f_iters = max_iters < 600u ? 600u : max_iters;
        nnls_fista_one_f32(G, c, n, L, f_iters, tol, x, subG, subX, g,
                           iters_out, conv_out, kkt_out);
        return;
    }
    *iters_out = used;
    *conv_out = 1u;
    *kkt_out = nnls_kkt_res_f32(G, c, x, n, g);
}

typedef struct nnls_f32_ctx {
    const float *G;
    const float *C;
    float *X_out;
    size_t n;
    size_t k_rhs;
    size_t c_start;
    size_t c_end;
    size_t out_ld;
    size_t out_col_base;
    float L;
    uint32_t max_iters;
    double tol;
    bm_opt_nnls_algo algo;
    uint8_t *ws_base;
    size_t ws_stride;
    _Atomic size_t next_r;
    uint32_t *t_iters;
    uint32_t *t_conv;
    double *t_kkt;
} nnls_f32_ctx;

static void nnls_f32_worker(void *vctx, uint32_t tid)
{
    nnls_f32_ctx *ctx = (nnls_f32_ctx *)vctx;
    const size_t n = ctx->n;
    uint8_t *ws = ctx->ws_base + (size_t)tid * ctx->ws_stride;
    size_t off = 0u;
    float *subG = (float *)(ws + off);
    off += align64(n * n * sizeof(float));
    float *c_col = (float *)(ws + off);
    off += align64(n * sizeof(float));
    float *x_col = (float *)(ws + off);
    off += align64(n * sizeof(float));
    float *subX = (float *)(ws + off);
    off += align64(n * sizeof(float));
    float *g = (float *)(ws + off);
    off += align64(n * sizeof(float));
    uint8_t *passive = ws + off;
    off += align64(n * sizeof(uint8_t));
    uint32_t *f_idx = (uint32_t *)(ws + off);
    off += align64(n * sizeof(uint32_t));
    uint32_t *a_idx = (uint32_t *)(ws + off);

    uint32_t max_it = 0u, conv = 0u;
    double max_kkt = 0.0;
    for (;;) {
        size_t r =
            atomic_fetch_add_explicit(&ctx->next_r, 1u, memory_order_relaxed);
        if (r >= ctx->c_end) break;
        for (size_t i = 0u; i < n; i++) c_col[i] = ctx->C[i * ctx->k_rhs + r];
        uint32_t it = 0u, cv = 0u;
        double kkt = 0.0;
        if (ctx->algo == BM_OPT_NNLS_FISTA) {
            nnls_fista_one_f32(ctx->G, c_col, n, ctx->L, ctx->max_iters,
                               ctx->tol, x_col, subG, subX, g, &it, &cv, &kkt);
        } else {
            nnls_bpp_one_f32(ctx->G, c_col, n, ctx->L, ctx->max_iters, ctx->tol,
                             x_col, subG, subX, g, passive, f_idx, a_idx, &it,
                             &cv, &kkt);
        }
        size_t out_c = r - ctx->out_col_base;
        for (size_t i = 0u; i < n; i++) {
            ctx->X_out[i * ctx->out_ld + out_c] = x_col[i];
        }
        if (it > max_it) max_it = it;
        conv += cv;
        if (kkt > max_kkt) max_kkt = kkt;
    }
    ctx->t_iters[tid] = max_it;
    ctx->t_conv[tid] = conv;
    ctx->t_kkt[tid] = max_kkt;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_opt_nnls_f32_cols(
    const bm_opt_nnls_desc *desc, const float *A, const float *B, float *X_out,
    size_t out_ld, uint32_t c_start, uint32_t c_end, bm_opt_nnls_info *info_out,
    uint32_t threads)
{
    bm_status st = bm_opt_nnls_desc_check(desc);
    if (st != BM_OK) return st;
    if (threads > BM_OPT_MAX_THREADS) return BM_ERR_RANGE;
    if (A == NULL || B == NULL || X_out == NULL) return BM_ERR_ARG;
    if (c_start > c_end || c_end > desc->k_rhs) return BM_ERR_ARG;
    if (c_start == c_end) return BM_OK;
    if (out_ld < (size_t)(c_end - c_start)) return BM_ERR_ARG;

    const size_t m = desc->m, n = desc->n, k_rhs = desc->k_rhs;
    const double tol = desc->tol > 0.0 ? desc->tol : 1e-5;
    const bm_opt_nnls_algo algo =
        (desc->algo == BM_OPT_NNLS_AUTO)
            ? (n <= 1024u ? BM_OPT_NNLS_BPP : BM_OPT_NNLS_FISTA)
            : desc->algo;
    const uint32_t max_iters =
        desc->max_iters > 0u ? desc->max_iters
                             : (algo == BM_OPT_NNLS_FISTA
                                    ? 600u
                                    : (uint32_t)(n * 5u > 64u ? n * 5u : 64u));

    size_t sz_G = align128(n * n * sizeof(float));
    size_t sz_C = align128(n * k_rhs * sizeof(float));
    int gc_slot = -1;
    uint8_t *gc_buf = (uint8_t *)opt_scratch_borrow(sz_G + sz_C, &gc_slot);
    if (gc_buf == NULL) return BM_ERR_MEMORY;
    float *G = (float *)gc_buf;
    float *C = (float *)(gc_buf + sz_G);

    st = compute_gram_atb_f32(m, n, k_rhs, A, B, G, C, threads);
    if (st != BM_OK) {
        opt_scratch_release(gc_slot, gc_buf);
        return st;
    }

    float L = 1.0f;
    if (algo == BM_OPT_NNLS_FISTA || m < n) {
        L = power_lipschitz_f32(G, n);
    } else {
        float dm = 0.0f;
        for (size_t i = 0u; i < n; i++) {
            if (G[i * n + i] > dm) dm = G[i * n + i];
        }
        L = dm > 0.0f ? dm * (float)n : 1.0f;
    }

    const uint32_t count = c_end - c_start;
    const uint32_t nt = resolve_threads(threads, count, 1u);
    const size_t ws_stride =
        align128(align64(n * n * sizeof(float)) +
                 4u * align64(n * sizeof(float)) +
                 align64(n * sizeof(uint8_t)) +
                 2u * align64(n * sizeof(uint32_t)));
    int ws_slot = -1;
    uint8_t *ws = (uint8_t *)opt_scratch_borrow((size_t)nt * ws_stride, &ws_slot);
    if (ws == NULL) {
        opt_scratch_release(gc_slot, gc_buf);
        return BM_ERR_MEMORY;
    }

    uint32_t t_iters[BM_OPT_MAX_THREADS] = {0};
    uint32_t t_conv[BM_OPT_MAX_THREADS] = {0};
    double t_kkt[BM_OPT_MAX_THREADS] = {0};
    nnls_f32_ctx ctx = {G,        C,         X_out,   n,        k_rhs,
                        c_start,  c_end,     out_ld,  c_start,  L,
                        max_iters, tol,      algo,    ws,       ws_stride,
                        c_start,  t_iters,   t_conv,  t_kkt};
    if (nt > 1u) {
        bm_sme_pool_run(nnls_f32_worker, &ctx, nt);
    } else {
        nnls_f32_worker(&ctx, 0u);
    }
    opt_scratch_release(ws_slot, ws);
    opt_scratch_release(gc_slot, gc_buf);

    if (info_out != NULL) {
        uint32_t max_it = 0u, tot_cv = 0u;
        double max_kkt = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            if (t_iters[t] > max_it) max_it = t_iters[t];
            tot_cv += t_conv[t];
            if (t_kkt[t] > max_kkt) max_kkt = t_kkt[t];
        }
        info_out->max_iters_used = max_it;
        info_out->converged_rhs = tot_cv;
        info_out->max_kkt_res = max_kkt;
    }
    return BM_OK;
}

bm_status bm_cpu_opt_nnls(const bm_opt_nnls_desc *desc, const float *A,
                          const float *B, float *X_out,
                          bm_opt_nnls_info *info_out, uint32_t threads)
{
    if (desc == NULL || A == NULL || B == NULL || X_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_opt_nnls_desc_check(desc);
    if (st != BM_OK) return st;
    const size_t a_bytes = (size_t)desc->m * desc->n * sizeof(float);
    const size_t b_bytes = (size_t)desc->m * desc->k_rhs * sizeof(float);
    const size_t x_bytes = (size_t)desc->n * desc->k_rhs * sizeof(float);
    if (ptrs_overlap(X_out, x_bytes, A, a_bytes) ||
        ptrs_overlap(X_out, x_bytes, B, b_bytes)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_opt_nnls_f32_cols(desc, A, B, X_out, desc->k_rhs, 0u,
                                    desc->k_rhs, info_out, threads);
}

// ---------------------------------------------------------------------------
// 4. Box-Constrained L-BFGS-B (Fused Single-Pass 10-Core NEON Objectives)
// ---------------------------------------------------------------------------

static inline double stable_log1pexp(double z)
{
    if (z > 0.0) {
        return z + log1p(exp(-z));
    }
    return log1p(exp(z));
}

static inline double stable_sigmoid(double z)
{
    if (z >= 0.0) {
        double ez = exp(-z);
        return 1.0 / (1.0 + ez);
    }
    double ez = exp(z);
    return ez / (1.0 + ez);
}

typedef struct lbfgs_og_f32_ctx {
    const bm_opt_lbfgsb_desc *d;
    const float *X;
    const float *y;
    const float *x;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t parts;
    double *t_loss;
    double *t_grad; // [parts, dim] in double for exact reduction
} lbfgs_og_f32_ctx;

static void lbfgs_og_f32_part(void *vctx, uint32_t tid)
{
    lbfgs_og_f32_ctx *c = (lbfgs_og_f32_ctx *)vctx;
    const uint32_t D = c->d->dim;
    const uint32_t count = c->i_end - c->i_start;
    const uint32_t r0 =
        c->i_start + (uint32_t)(((uint64_t)count * tid) / c->parts);
    const uint32_t r1 =
        c->i_start + (uint32_t)(((uint64_t)count * (tid + 1u)) / c->parts);
    const double delta = c->d->delta > 0.0 ? c->d->delta : 1.0;
    const bm_opt_objective obj = c->d->objective;

    double *gt = c->t_grad + (size_t)tid * D;
    memset(gt, 0, (size_t)D * sizeof(double));
    // Accumulate gradient in float locally per 256 rows then flush to double
    // for maximum NEON FMA throughput with zero precision drift.
    float g_local_stack[512];
    float *gl = D <= 512u ? g_local_stack : (float *)calloc(D, sizeof(float));
    if (gl == NULL) {
        c->t_loss[tid] = NAN;
        return;
    }
    if (D <= 512u) memset(gl, 0, (size_t)D * sizeof(float));

    double fsum = 0.0;
    uint32_t flush_cnt = 0u;
    for (uint32_t i = r0; i < r1; i++) {
        const float *xi = c->X + (size_t)i * D;
        double z = (double)neon_dot_f32(xi, c->x, D);
        double yi = (double)c->y[i];
        double w = 0.0;
        if (obj == BM_OPT_OBJ_LOGISTIC) {
            double margin = yi * z;
            fsum += stable_log1pexp(-margin);
            w = -yi * stable_sigmoid(-margin);
        } else if (obj == BM_OPT_OBJ_HUBER) {
            double r = z - yi;
            double ar = fabs(r);
            if (ar <= delta) {
                fsum += 0.5 * r * r;
                w = r;
            } else {
                fsum += delta * (ar - 0.5 * delta);
                w = r > 0.0 ? delta : -delta;
            }
        } else if (obj == BM_OPT_OBJ_RIDGE) {
            double r = z - yi;
            fsum += 0.5 * r * r;
            w = r;
        } else { // BM_OPT_OBJ_SOFTPLUS
            double m = 1.0 - yi * z;
            double bm = delta * m;
            fsum += stable_log1pexp(bm) / delta;
            w = -yi * stable_sigmoid(bm);
        }
        neon_axpy_f32((float)w, xi, gl, D);
        if (++flush_cnt == 256u) {
            for (uint32_t j = 0u; j < D; j++) {
                gt[j] += (double)gl[j];
                gl[j] = 0.0f;
            }
            flush_cnt = 0u;
        }
    }
    if (flush_cnt > 0u) {
        for (uint32_t j = 0u; j < D; j++) {
            gt[j] += (double)gl[j];
        }
    }
    if (gl != g_local_stack) free(gl);
    c->t_loss[tid] = fsum;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_opt_lbfgsb_objgrad_range_f32(const bm_opt_lbfgsb_desc *desc,
                                    const float *X, const float *y,
                                    const float *x, uint32_t i_start,
                                    uint32_t i_end, double *f_sum_out,
                                    double *g_sum_out, uint32_t threads)
{
    const uint32_t D = desc->dim;
    const uint32_t count = i_end > i_start ? (i_end - i_start) : 0u;
    if (count == 0u) {
        *f_sum_out = 0.0;
        memset(g_sum_out, 0, (size_t)D * sizeof(double));
        return BM_OK;
    }
    const uint32_t nt = resolve_threads(threads, count, 128u);
    double t_loss[BM_OPT_MAX_THREADS] = {0};
    int slot = -1;
    double *t_grad = (double *)opt_scratch_borrow(
        (size_t)nt * D * sizeof(double), &slot);
    if (t_grad == NULL) return BM_ERR_MEMORY;

    lbfgs_og_f32_ctx ctx = {desc, X, y, x, i_start, i_end, nt, t_loss, t_grad};
    if (nt > 1u) {
        bm_sme_pool_run(lbfgs_og_f32_part, &ctx, nt);
    } else {
        lbfgs_og_f32_part(&ctx, 0u);
    }
    double f = 0.0;
    memset(g_sum_out, 0, (size_t)D * sizeof(double));
    for (uint32_t t = 0u; t < nt; t++) {
        f += t_loss[t];
        const double *gt = t_grad + (size_t)t * D;
        for (uint32_t j = 0u; j < D; j++) g_sum_out[j] += gt[j];
    }
    opt_scratch_release(slot, t_grad);
    if (!isfinite(f)) return BM_ERR_NONFINITE;
    *f_sum_out = f;
    return BM_OK;
}

static bm_status lbfgs_eval_f32(const bm_opt_lbfgsb_desc *d, const float *X,
                                const float *y, const float *x, double *f_out,
                                double *g_out, uint32_t threads)
{
    const uint32_t D = d->dim;
    const double l2 = d->l2_reg;
    if (d->objective == BM_OPT_OBJ_ROSENBROCK) {
        double f = 0.0;
        memset(g_out, 0, (size_t)D * sizeof(double));
        for (uint32_t j = 0u; j + 1u < D; j++) {
            double xj = (double)x[j];
            double xj1 = (double)x[j + 1u];
            double t1 = xj1 - xj * xj;
            double t2 = 1.0 - xj;
            f += 100.0 * t1 * t1 + t2 * t2;
            g_out[j] += -400.0 * xj * t1 - 2.0 * t2;
            g_out[j + 1u] += 200.0 * t1;
        }
        *f_out = f;
        return BM_OK;
    }
    if (d->objective == BM_OPT_OBJ_QUADRATIC) {
        double f = 0.0;
        for (uint32_t i = 0u; i < D; i++) {
            double qx = (double)neon_dot_f32(X + (size_t)i * D, x, D);
            double xi = (double)x[i];
            double bi = (double)y[i];
            f += 0.5 * xi * qx + bi * xi + 0.5 * l2 * xi * xi;
            g_out[i] = qx + bi + l2 * xi;
        }
        *f_out = f;
        return BM_OK;
    }
    double fsum = 0.0;
    bm_status st = bm_cpu_opt_lbfgsb_objgrad_range_f32(
        d, X, y, x, 0u, d->n_samples, &fsum, g_out, threads);
    if (st != BM_OK) return st;
    double inv_n = 1.0 / (double)d->n_samples;
    double f = fsum * inv_n;
    double l2_sum = 0.0;
    for (uint32_t j = 0u; j < D; j++) {
        double xj = (double)x[j];
        l2_sum += xj * xj;
        g_out[j] = g_out[j] * inv_n + l2 * xj;
    }
    *f_out = f + 0.5 * l2 * l2_sum;
    return BM_OK;
}

typedef struct lbfgs_og_f64_ctx {
    const bm_opt_lbfgsb_desc *d;
    const double *X;
    const double *y;
    const double *x;
    uint32_t parts;
    double *t_loss;
    double *t_grad;
} lbfgs_og_f64_ctx;

static void lbfgs_og_f64_part(void *vctx, uint32_t tid)
{
    lbfgs_og_f64_ctx *c = (lbfgs_og_f64_ctx *)vctx;
    const uint32_t D = c->d->dim;
    const uint32_t N = c->d->n_samples;
    const uint32_t r0 = (uint32_t)(((uint64_t)N * tid) / c->parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)N * (tid + 1u)) / c->parts);
    const double delta = c->d->delta > 0.0 ? c->d->delta : 1.0;
    const bm_opt_objective obj = c->d->objective;

    double *gt = c->t_grad + (size_t)tid * D;
    memset(gt, 0, (size_t)D * sizeof(double));
    double fsum = 0.0;
    for (uint32_t i = r0; i < r1; i++) {
        const double *xi = c->X + (size_t)i * D;
        double z = neon_dot_f64(xi, c->x, D);
        double yi = c->y[i];
        double w = 0.0;
        if (obj == BM_OPT_OBJ_LOGISTIC) {
            double margin = yi * z;
            fsum += stable_log1pexp(-margin);
            w = -yi * stable_sigmoid(-margin);
        } else if (obj == BM_OPT_OBJ_HUBER) {
            double r = z - yi;
            double ar = fabs(r);
            if (ar <= delta) {
                fsum += 0.5 * r * r;
                w = r;
            } else {
                fsum += delta * (ar - 0.5 * delta);
                w = r > 0.0 ? delta : -delta;
            }
        } else if (obj == BM_OPT_OBJ_RIDGE) {
            double r = z - yi;
            fsum += 0.5 * r * r;
            w = r;
        } else {
            double m = 1.0 - yi * z;
            double bm = delta * m;
            fsum += stable_log1pexp(bm) / delta;
            w = -yi * stable_sigmoid(bm);
        }
        neon_axpy_f64(w, xi, gt, D);
    }
    c->t_loss[tid] = fsum;
}

static bm_status lbfgs_eval_f64(const bm_opt_lbfgsb_desc *d, const double *X,
                                const double *y, const double *x, double *f_out,
                                double *g_out, uint32_t threads)
{
    const uint32_t D = d->dim;
    const double l2 = d->l2_reg;
    if (d->objective == BM_OPT_OBJ_ROSENBROCK) {
        double f = 0.0;
        memset(g_out, 0, (size_t)D * sizeof(double));
        for (uint32_t j = 0u; j + 1u < D; j++) {
            double t1 = x[j + 1u] - x[j] * x[j];
            double t2 = 1.0 - x[j];
            f += 100.0 * t1 * t1 + t2 * t2;
            g_out[j] += -400.0 * x[j] * t1 - 2.0 * t2;
            g_out[j + 1u] += 200.0 * t1;
        }
        *f_out = f;
        return BM_OK;
    }
    if (d->objective == BM_OPT_OBJ_QUADRATIC) {
        double f = 0.0;
        for (uint32_t i = 0u; i < D; i++) {
            double qx = neon_dot_f64(X + (size_t)i * D, x, D);
            double xi = x[i], bi = y[i];
            f += 0.5 * xi * qx + bi * xi + 0.5 * l2 * xi * xi;
            g_out[i] = qx + bi + l2 * xi;
        }
        *f_out = f;
        return BM_OK;
    }
    const uint32_t nt = resolve_threads(threads, d->n_samples, 128u);
    double t_loss[BM_OPT_MAX_THREADS] = {0};
    int slot = -1;
    double *t_grad = (double *)opt_scratch_borrow(
        (size_t)nt * D * sizeof(double), &slot);
    if (t_grad == NULL) return BM_ERR_MEMORY;
    lbfgs_og_f64_ctx ctx = {d, X, y, x, nt, t_loss, t_grad};
    if (nt > 1u) {
        bm_sme_pool_run(lbfgs_og_f64_part, &ctx, nt);
    } else {
        lbfgs_og_f64_part(&ctx, 0u);
    }
    double fsum = 0.0;
    memset(g_out, 0, (size_t)D * sizeof(double));
    for (uint32_t t = 0u; t < nt; t++) {
        fsum += t_loss[t];
        const double *gt = t_grad + (size_t)t * D;
        for (uint32_t j = 0u; j < D; j++) g_out[j] += gt[j];
    }
    opt_scratch_release(slot, t_grad);
    double inv_n = 1.0 / (double)d->n_samples;
    double l2_sum = 0.0;
    for (uint32_t j = 0u; j < D; j++) {
        l2_sum += x[j] * x[j];
        g_out[j] = g_out[j] * inv_n + l2 * x[j];
    }
    *f_out = fsum * inv_n + 0.5 * l2 * l2_sum;
    return BM_OK;
}

// Compute active-set reduced two-loop L-BFGS-B search direction d_out.
static void lbfgsb_compute_dir(uint32_t D, uint32_t m_hist, uint32_t hist_cnt,
                               uint32_t hist_head, const double *S,
                               const double *Y, const double *x,
                               const double *g, const double *lb,
                               const double *ub, double *q_tmp,
                               uint8_t *active, double *d_out)
{
    const double beps = 1e-12;
    for (uint32_t j = 0u; j < D; j++) {
        double lo = lb != NULL ? lb[j] : -INFINITY;
        double hi = ub != NULL ? ub[j] : INFINITY;
        int bind_lo = isfinite(lo) && x[j] <= lo + beps && g[j] > 0.0;
        int bind_hi = isfinite(hi) && x[j] >= hi - beps && g[j] < 0.0;
        active[j] = (uint8_t)(bind_lo || bind_hi);
        q_tmp[j] = active[j] ? 0.0 : g[j];
    }

    double alpha_h[BM_OPT_LBFGSB_MAX_HISTORY];
    double rho_h[BM_OPT_LBFGSB_MAX_HISTORY];
    uint8_t valid_h[BM_OPT_LBFGSB_MAX_HISTORY];
    double gamma = 1.0;
    int got_gamma = 0;

    // Backward loop over newest -> oldest history pairs restricted to free set.
    for (uint32_t k = 0u; k < hist_cnt; k++) {
        uint32_t slot = (hist_head + m_hist - 1u - k) % m_hist;
        const double *sk = S + (size_t)slot * D;
        const double *yk = Y + (size_t)slot * D;
        double sy = 0.0, yy = 0.0, ss = 0.0, sq = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            if (active[j]) continue;
            sy += sk[j] * yk[j];
            yy += yk[j] * yk[j];
            ss += sk[j] * sk[j];
            sq += sk[j] * q_tmp[j];
        }
        if (sy > 1e-12 * sqrt(ss * yy) && sy > 1e-24 && yy > 1e-24) {
            valid_h[k] = 1u;
            rho_h[k] = 1.0 / sy;
            alpha_h[k] = rho_h[k] * sq;
            if (!got_gamma) {
                gamma = sy / yy;
                got_gamma = 1;
            }
            for (uint32_t j = 0u; j < D; j++) {
                if (!active[j]) q_tmp[j] -= alpha_h[k] * yk[j];
            }
        } else {
            valid_h[k] = 0u;
            rho_h[k] = 0.0;
            alpha_h[k] = 0.0;
        }
    }

    // Initial inverse Hessian scaling
    if (!got_gamma) {
        double gn = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            if (!active[j]) gn += g[j] * g[j];
        }
        gn = sqrt(gn);
        gamma = gn > 1.0 ? (1.0 / gn) : 1.0;
    }
    for (uint32_t j = 0u; j < D; j++) {
        d_out[j] = active[j] ? 0.0 : (gamma * q_tmp[j]);
    }

    // Forward loop oldest -> newest
    for (uint32_t rk = hist_cnt; rk > 0u; rk--) {
        uint32_t k = rk - 1u;
        if (!valid_h[k]) continue;
        uint32_t slot = (hist_head + m_hist - 1u - k) % m_hist;
        const double *sk = S + (size_t)slot * D;
        const double *yk = Y + (size_t)slot * D;
        double yr = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            if (!active[j]) yr += yk[j] * d_out[j];
        }
        double beta = rho_h[k] * yr;
        double diff = alpha_h[k] - beta;
        for (uint32_t j = 0u; j < D; j++) {
            if (!active[j]) d_out[j] += diff * sk[j];
        }
    }

    // Negate for descent and safeguard inward bound steps.
    double dg = 0.0, g2 = 0.0, d2 = 0.0;
    for (uint32_t j = 0u; j < D; j++) {
        if (active[j]) {
            d_out[j] = 0.0;
            continue;
        }
        double dj = -d_out[j];
        double lo = lb != NULL ? lb[j] : -INFINITY;
        double hi = ub != NULL ? ub[j] : INFINITY;
        if ((isfinite(lo) && x[j] <= lo + beps && dj < 0.0) ||
            (isfinite(hi) && x[j] >= hi - beps && dj > 0.0)) {
            dj = -gamma * g[j];
        }
        d_out[j] = dj;
        dg += dj * g[j];
        g2 += g[j] * g[j];
        d2 += dj * dj;
    }
    if (!(dg < -1e-14 * sqrt(g2 * d2))) {
        double gn = sqrt(g2);
        double sc = gn > 1.0 ? (1.0 / gn) : 1.0;
        for (uint32_t j = 0u; j < D; j++) {
            d_out[j] = active[j] ? 0.0 : (-sc * g[j]);
        }
    }
}

static double proj_grad_inf_d(uint32_t D, const double *x, const double *g,
                              const double *lb, const double *ub)
{
    double pg = 0.0;
    for (uint32_t j = 0u; j < D; j++) {
        double lo = lb != NULL ? lb[j] : -INFINITY;
        double hi = ub != NULL ? ub[j] : INFINITY;
        double v = fabs(x[j] - clamp_d(x[j] - g[j], lo, hi));
        if (v > pg) pg = v;
    }
    return pg;
}

bm_status bm_cpu_opt_lbfgsb(const bm_opt_lbfgsb_desc *desc, const float *X,
                            const float *y, const float *lb, const float *ub,
                            const float *x_init, float *x_out,
                            bm_opt_lbfgsb_info *info_out, uint32_t threads)
{
    bm_status st = bm_opt_lbfgsb_desc_check(desc);
    if (st != BM_OK) return st;
    if (threads > BM_OPT_MAX_THREADS) return BM_ERR_RANGE;
    if (x_out == NULL) return BM_ERR_ARG;
    if (desc->objective != BM_OPT_OBJ_ROSENBROCK && (X == NULL || y == NULL)) {
        return BM_ERR_ARG;
    }
    const uint32_t D = desc->dim;
    const size_t x_bytes = (size_t)D * sizeof(float);
    if (ptrs_partial_overlap(x_out, x_bytes, x_init, x_bytes) ||
        ptrs_overlap(x_out, x_bytes, lb, x_bytes) ||
        ptrs_overlap(x_out, x_bytes, ub, x_bytes)) {
        return BM_ERR_ARG;
    }

    const uint32_t m_hist = desc->history > 0u ? desc->history : 10u;
    const uint32_t max_iters = desc->max_iters > 0u ? desc->max_iters : 100u;
    const double gtol = desc->gtol > 0.0 ? desc->gtol : 1e-5;
    const double ftol = desc->ftol;

    size_t sz_d = align64((size_t)D * sizeof(double));
    size_t sz_f = align64((size_t)D * sizeof(float));
    size_t sz_hist = align64((size_t)m_hist * D * sizeof(double));
    size_t sz_act = align64((size_t)D * sizeof(uint8_t));
    size_t total =
        8u * sz_d + 2u * sz_f + 2u * sz_hist + sz_act;
    int slot = -1;
    uint8_t *ws = (uint8_t *)opt_scratch_borrow(total, &slot);
    if (ws == NULL) return BM_ERR_MEMORY;

    size_t off = 0u;
    double *x = (double *)(ws + off);
    off += sz_d;
    double *xt = (double *)(ws + off);
    off += sz_d;
    double *g = (double *)(ws + off);
    off += sz_d;
    double *gt = (double *)(ws + off);
    off += sz_d;
    double *dir = (double *)(ws + off);
    off += sz_d;
    double *q_tmp = (double *)(ws + off);
    off += sz_d;
    double *lb_d = (double *)(ws + off);
    off += sz_d;
    double *ub_d = (double *)(ws + off);
    off += sz_d;
    float *xf = (float *)(ws + off);
    off += sz_f;
    float *xtf = (float *)(ws + off);
    off += sz_f;
    double *S = (double *)(ws + off);
    off += sz_hist;
    double *Y = (double *)(ws + off);
    off += sz_hist;
    uint8_t *active = ws + off;

    for (uint32_t j = 0u; j < D; j++) {
        double lo = lb != NULL ? (double)lb[j] : -INFINITY;
        double hi = ub != NULL ? (double)ub[j] : INFINITY;
        if (isnan(lo) || isnan(hi) || lo > hi) {
            opt_scratch_release(slot, ws);
            return BM_ERR_ARG;
        }
        lb_d[j] = lo;
        ub_d[j] = hi;
        double x0 = x_init != NULL ? (double)x_init[j] : 0.0;
        if (!isfinite(x0)) {
            opt_scratch_release(slot, ws);
            return BM_ERR_NONFINITE;
        }
        x[j] = clamp_d(x0, lo, hi);
        xf[j] = (float)x[j];
    }

    double f = 0.0;
    st = lbfgs_eval_f32(desc, X, y, xf, &f, g, threads);
    if (st != BM_OK) {
        opt_scratch_release(slot, ws);
        return st;
    }
    uint32_t evals = 1u, iters = 0u, converged = 0u;
    uint32_t hist_cnt = 0u, hist_head = 0u;
    double pg = proj_grad_inf_d(D, x, g, lb_d, ub_d);
    if (pg <= gtol) {
        converged = 1u;
    }

    for (uint32_t it = 0u; it < max_iters && !converged; it++) {
        iters = it + 1u;
        lbfgsb_compute_dir(D, m_hist, hist_cnt, hist_head, S, Y, x, g, lb_d,
                           ub_d, q_tmp, active, dir);
        double step = 1.0;
        double ft = f;
        int accepted = 0;
        for (int ls = 0; ls < 24; ls++) {
            double gd_proj = 0.0;
            for (uint32_t j = 0u; j < D; j++) {
                xt[j] = clamp_d(x[j] + step * dir[j], lb_d[j], ub_d[j]);
                xtf[j] = (float)xt[j];
                gd_proj += g[j] * (xt[j] - x[j]);
            }
            st = lbfgs_eval_f32(desc, X, y, xtf, &ft, gt, threads);
            evals++;
            if (st != BM_OK) {
                opt_scratch_release(slot, ws);
                return st;
            }
            if (isfinite(ft) && ft <= f + 1e-4 * gd_proj) {
                accepted = 1;
                break;
            }
            step *= 0.5;
        }
        if (!accepted) {
            // Try tiny projected steepest descent step before stopping.
            break;
        }
        double sy = 0.0, ss = 0.0, yy = 0.0;
        double *s_slot = S + (size_t)hist_head * D;
        double *y_slot = Y + (size_t)hist_head * D;
        for (uint32_t j = 0u; j < D; j++) {
            double sj = xt[j] - x[j];
            double yj = gt[j] - g[j];
            s_slot[j] = sj;
            y_slot[j] = yj;
            sy += sj * yj;
            ss += sj * sj;
            yy += yj * yj;
        }
        if (sy > 1e-12 * sqrt(ss * yy) && sy > 1e-24) {
            hist_head = (hist_head + 1u) % m_hist;
            if (hist_cnt < m_hist) hist_cnt++;
        }
        double f_old = f;
        f = ft;
        memcpy(x, xt, (size_t)D * sizeof(double));
        memcpy(xf, xtf, (size_t)D * sizeof(float));
        memcpy(g, gt, (size_t)D * sizeof(double));
        pg = proj_grad_inf_d(D, x, g, lb_d, ub_d);
        if (pg <= gtol ||
            (ftol > 0.0 &&
             fabs(f_old - f) <= ftol * fmax(1.0, fmax(fabs(f_old), fabs(f))))) {
            converged = 1u;
            break;
        }
    }

    for (uint32_t j = 0u; j < D; j++) x_out[j] = (float)x[j];
    if (info_out != NULL) {
        info_out->iters_used = iters;
        info_out->evals_used = evals;
        info_out->converged = converged;
        info_out->final_obj = f;
        info_out->proj_grad_inf = pg;
    }
    opt_scratch_release(slot, ws);
    return BM_OK;
}

bm_status bm_cpu_opt_lbfgsb_f64(const bm_opt_lbfgsb_desc *desc, const double *X,
                                const double *y, const double *lb,
                                const double *ub, const double *x_init,
                                double *x_out, bm_opt_lbfgsb_info *info_out,
                                uint32_t threads)
{
    bm_status st = bm_opt_lbfgsb_desc_check(desc);
    if (st != BM_OK) return st;
    if (threads > BM_OPT_MAX_THREADS) return BM_ERR_RANGE;
    if (x_out == NULL) return BM_ERR_ARG;
    if (desc->objective != BM_OPT_OBJ_ROSENBROCK && (X == NULL || y == NULL)) {
        return BM_ERR_ARG;
    }
    const uint32_t D = desc->dim;
    const size_t x_bytes = (size_t)D * sizeof(double);
    if (ptrs_partial_overlap(x_out, x_bytes, x_init, x_bytes) ||
        ptrs_overlap(x_out, x_bytes, lb, x_bytes) ||
        ptrs_overlap(x_out, x_bytes, ub, x_bytes)) {
        return BM_ERR_ARG;
    }

    const uint32_t m_hist = desc->history > 0u ? desc->history : 10u;
    const uint32_t max_iters = desc->max_iters > 0u ? desc->max_iters : 100u;
    const double gtol = desc->gtol > 0.0 ? desc->gtol : 1e-9;
    const double ftol = desc->ftol;

    size_t sz_d = align64((size_t)D * sizeof(double));
    size_t sz_hist = align64((size_t)m_hist * D * sizeof(double));
    size_t sz_act = align64((size_t)D * sizeof(uint8_t));
    int slot = -1;
    uint8_t *ws = (uint8_t *)opt_scratch_borrow(
        8u * sz_d + 2u * sz_hist + sz_act, &slot);
    if (ws == NULL) return BM_ERR_MEMORY;

    size_t off = 0u;
    double *x = (double *)(ws + off);
    off += sz_d;
    double *xt = (double *)(ws + off);
    off += sz_d;
    double *g = (double *)(ws + off);
    off += sz_d;
    double *gt = (double *)(ws + off);
    off += sz_d;
    double *dir = (double *)(ws + off);
    off += sz_d;
    double *q_tmp = (double *)(ws + off);
    off += sz_d;
    double *lb_d = (double *)(ws + off);
    off += sz_d;
    double *ub_d = (double *)(ws + off);
    off += sz_d;
    double *S = (double *)(ws + off);
    off += sz_hist;
    double *Y = (double *)(ws + off);
    off += sz_hist;
    uint8_t *active = ws + off;

    for (uint32_t j = 0u; j < D; j++) {
        double lo = lb != NULL ? lb[j] : -INFINITY;
        double hi = ub != NULL ? ub[j] : INFINITY;
        if (isnan(lo) || isnan(hi) || lo > hi) {
            opt_scratch_release(slot, ws);
            return BM_ERR_ARG;
        }
        lb_d[j] = lo;
        ub_d[j] = hi;
        double x0 = x_init != NULL ? x_init[j] : 0.0;
        if (!isfinite(x0)) {
            opt_scratch_release(slot, ws);
            return BM_ERR_NONFINITE;
        }
        x[j] = clamp_d(x0, lo, hi);
    }

    double f = 0.0;
    st = lbfgs_eval_f64(desc, X, y, x, &f, g, threads);
    if (st != BM_OK) {
        opt_scratch_release(slot, ws);
        return st;
    }
    uint32_t evals = 1u, iters = 0u, converged = 0u;
    uint32_t hist_cnt = 0u, hist_head = 0u;
    double pg = proj_grad_inf_d(D, x, g, lb_d, ub_d);
    if (pg <= gtol) converged = 1u;

    for (uint32_t it = 0u; it < max_iters && !converged; it++) {
        iters = it + 1u;
        lbfgsb_compute_dir(D, m_hist, hist_cnt, hist_head, S, Y, x, g, lb_d,
                           ub_d, q_tmp, active, dir);
        double step = 1.0, ft = f;
        int accepted = 0;
        for (int ls = 0; ls < 32; ls++) {
            double gd_proj = 0.0;
            for (uint32_t j = 0u; j < D; j++) {
                xt[j] = clamp_d(x[j] + step * dir[j], lb_d[j], ub_d[j]);
                gd_proj += g[j] * (xt[j] - x[j]);
            }
            st = lbfgs_eval_f64(desc, X, y, xt, &ft, gt, threads);
            evals++;
            if (st != BM_OK) {
                opt_scratch_release(slot, ws);
                return st;
            }
            if (isfinite(ft) && ft <= f + 1e-4 * gd_proj) {
                accepted = 1;
                break;
            }
            step *= 0.5;
        }
        if (!accepted) break;

        double sy = 0.0, ss = 0.0, yy = 0.0;
        double *s_slot = S + (size_t)hist_head * D;
        double *y_slot = Y + (size_t)hist_head * D;
        for (uint32_t j = 0u; j < D; j++) {
            double sj = xt[j] - x[j];
            double yj = gt[j] - g[j];
            s_slot[j] = sj;
            y_slot[j] = yj;
            sy += sj * yj;
            ss += sj * sj;
            yy += yj * yj;
        }
        if (sy > 1e-14 * sqrt(ss * yy) && sy > 1e-30) {
            hist_head = (hist_head + 1u) % m_hist;
            if (hist_cnt < m_hist) hist_cnt++;
        }
        double f_old = f;
        f = ft;
        memcpy(x, xt, (size_t)D * sizeof(double));
        memcpy(g, gt, (size_t)D * sizeof(double));
        pg = proj_grad_inf_d(D, x, g, lb_d, ub_d);
        if (pg <= gtol ||
            (ftol > 0.0 &&
             fabs(f_old - f) <= ftol * fmax(1.0, fmax(fabs(f_old), fabs(f))))) {
            converged = 1u;
            break;
        }
    }

    memcpy(x_out, x, (size_t)D * sizeof(double));
    if (info_out != NULL) {
        info_out->iters_used = iters;
        info_out->evals_used = evals;
        info_out->converged = converged;
        info_out->final_obj = f;
        info_out->proj_grad_inf = pg;
    }
    opt_scratch_release(slot, ws);
    return BM_OK;
}
