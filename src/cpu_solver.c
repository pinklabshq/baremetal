// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>
#include <baremetal/solver.h>

#include "sme_pool.h"

#define SOLVER_DIAG_EPS 1e-30
#define SOLVER_BREAKDOWN_EPS 1e-300
#define SOLVER_CPU_SCRATCH_SLOTS 4u
#define SOLVER_CPU_SCRATCH_CAP ((size_t)32u << 20)
#define SOLVER_MIN_PARALLEL_NNZ 8192u

// ---------------------------------------------------------------------------
// Hardware Core Detection & Alignment Helpers
// ---------------------------------------------------------------------------

static pthread_once_t g_solver_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_solver_pcores = 1u;

static void detect_solver_pcores(void)
{
    uint32_t c = 0u;
    size_t sz = sizeof c;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &c, &sz, NULL, 0) != 0 ||
        c == 0u) {
        c = 1u;
    }
    if (c > BM_SME_MAX_THREADS) {
        c = BM_SME_MAX_THREADS;
    }
    g_solver_pcores = c;
}

static uint32_t solver_pcores(void)
{
    pthread_once(&g_solver_pcores_once, detect_solver_pcores);
    return g_solver_pcores;
}

// Parts for a plan created with threads == 0: one part per
// SOLVER_MIN_PARALLEL_NNZ of work, never more than there are performance
// cores. A Krylov iteration pays 3 to 7 rounds of the solver barrier, and a
// round only costs microseconds while each part has enough rows to outlast it;
// below that the round dominates, which is why the same constant that already
// decides whether a matrix is worth splitting at all also bounds how many ways
// it is worth splitting into.
// Depends on full_nnz and the core count alone, so the part count - and with it
// the summation order, the residual bits and the iteration count - is the same
// on every run of the same problem, whatever else the machine is doing.
// An explicit thread count is taken as given and capped by nothing.
static uint32_t solver_auto_threads(uint32_t pcores, uint32_t full_nnz)
{
    const uint32_t by_work = full_nnz / SOLVER_MIN_PARALLEL_NNZ;
    if (by_work < pcores) {
        return by_work == 0u ? 1u : by_work;
    }
    return pcores;
}

static int mul_size_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static void *alloc_aligned_128(size_t bytes)
{
    size_t n = bytes > 0u ? bytes : 128u;
    n = (n + 127u) & ~(size_t)127u;
    void *p = NULL;
    if (posix_memalign(&p, 128u, n) != 0) {
        return NULL;
    }
    return p;
}

static inline size_t solver_elem_bytes(bm_solver_dtype dt)
{
    return dt == BM_SOLVER_F64 ? sizeof(double) : sizeof(float);
}

// Skew vector strides by 640 B (5 cache lines, 128 B aligned) whenever the
// stride is a multiple of 2 KiB so r, z, p, q, v, s, s_hat, t and GMRES basis
// vectors V[k] never collide in the same L1D/L2 cache set (e.g. 64^3 FP64).
#define SOLVER_SKEW_LEAD 640u
static inline size_t solver_skew_stride(size_t raw_bytes)
{
    size_t s = (raw_bytes + 127u) & ~(size_t)127u;
    if ((s & 2047u) == 0u) {
        s += SOLVER_SKEW_LEAD;
    }
    return s;
}

static int ptrs_overlap(const void *a, size_t a_len, const void *b,
                        size_t b_len)
{
    if (a == NULL || b == NULL || a_len == 0u || b_len == 0u) {
        return 0;
    }
    uintptr_t aa = (uintptr_t)a;
    uintptr_t bb = (uintptr_t)b;
    if (aa < bb) {
        return (bb - aa) < a_len;
    }
    return (aa - bb) < b_len;
}

// ---------------------------------------------------------------------------
// Global CPU Scratch Pool (<= 32 MiB per slot, cleaned up at unload)
// ---------------------------------------------------------------------------

typedef struct solver_cpu_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} solver_cpu_scratch_slot;

static pthread_mutex_t g_solver_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static solver_cpu_scratch_slot g_solver_scratch[SOLVER_CPU_SCRATCH_SLOTS];

static void *cpu_scratch_acquire(size_t bytes, int *slot_out)
{
    *slot_out = -1;
    size_t need = bytes > 0u ? ((bytes + 127u) & ~(size_t)127u) : 128u;
    if (need <= SOLVER_CPU_SCRATCH_CAP) {
        pthread_mutex_lock(&g_solver_scratch_lock);
        int free_idx = -1;
        for (uint32_t i = 0u; i < SOLVER_CPU_SCRATCH_SLOTS; i++) {
            if (!g_solver_scratch[i].in_use) {
                if (g_solver_scratch[i].cap >= need) {
                    g_solver_scratch[i].in_use = 1;
                    void *p = g_solver_scratch[i].ptr;
                    pthread_mutex_unlock(&g_solver_scratch_lock);
                    *slot_out = (int)i;
                    return p;
                }
                if (free_idx < 0) {
                    free_idx = (int)i;
                }
            }
        }
        if (free_idx >= 0) {
            void *p = alloc_aligned_128(need);
            if (p != NULL) {
                free(g_solver_scratch[free_idx].ptr);
                g_solver_scratch[free_idx].ptr = p;
                g_solver_scratch[free_idx].cap = need;
                g_solver_scratch[free_idx].in_use = 1;
                pthread_mutex_unlock(&g_solver_scratch_lock);
                *slot_out = free_idx;
                return p;
            }
        }
        pthread_mutex_unlock(&g_solver_scratch_lock);
    }
    return alloc_aligned_128(need);
}

static void cpu_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_solver_scratch_lock);
        g_solver_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_solver_scratch_lock);
    } else {
        free(ptr);
    }
}

__attribute__((destructor)) static void cpu_solver_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_solver_scratch_lock);
    for (uint32_t i = 0u; i < SOLVER_CPU_SCRATCH_SLOTS; i++) {
        free(g_solver_scratch[i].ptr);
        g_solver_scratch[i].ptr = NULL;
        g_solver_scratch[i].cap = 0u;
        g_solver_scratch[i].in_use = 0;
    }
    pthread_mutex_unlock(&g_solver_scratch_lock);
}

// ---------------------------------------------------------------------------
// Lock-Free Combining Spin-Barrier
// ---------------------------------------------------------------------------

typedef struct solver_barrier {
    _Alignas(128) _Atomic uint64_t state;
    uint32_t parts;
} solver_barrier;

typedef struct solver_partial {
    _Alignas(128) double s[4];
} solver_partial;

static inline void solver_barrier_init(solver_barrier *b, uint32_t parts)
{
    atomic_store_explicit(&b->state, 0ull, memory_order_relaxed);
    b->parts = parts;
}

static inline void solver_barrier_sync(solver_barrier *b,
                                       void (*combine)(void *), void *ctx)
{
    if (b->parts <= 1u) {
        if (combine != NULL) {
            combine(ctx);
        }
        return;
    }
    const uint64_t prev =
        atomic_fetch_add_explicit(&b->state, 1ull, memory_order_acq_rel);
    const uint64_t gen = prev >> 32;
    const uint32_t arrived = (uint32_t)(prev & 0xffffffffull) + 1u;
    if (arrived == b->parts) {
        if (combine != NULL) {
            combine(ctx);
        }
        atomic_store_explicit(&b->state, (gen + 1ull) << 32,
                              memory_order_release);
    } else {
        while ((atomic_load_explicit(&b->state, memory_order_acquire) >> 32) ==
               gen) {
            __asm__ volatile("yield");
        }
    }
}

// ---------------------------------------------------------------------------
// Public Validation Functions
// ---------------------------------------------------------------------------

bm_status bm_solver_desc_check(const bm_solver_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->dtype != BM_SOLVER_F32 && desc->dtype != BM_SOLVER_F64) {
        return BM_ERR_ARG;
    }
    if (desc->storage != BM_SOLVER_STORAGE_FULL &&
        desc->storage != BM_SOLVER_STORAGE_SYMMETRIC_LOWER &&
        desc->storage != BM_SOLVER_STORAGE_SYMMETRIC_UPPER) {
        return BM_ERR_ARG;
    }
    if (desc->precond != BM_SOLVER_PRECOND_NONE &&
        desc->precond != BM_SOLVER_PRECOND_JACOBI &&
        desc->precond != BM_SOLVER_PRECOND_BLOCK_JACOBI) {
        return BM_ERR_ARG;
    }
    if (desc->n == 0u) {
        return BM_ERR_ARG;
    }
    if (desc->precond == BM_SOLVER_PRECOND_BLOCK_JACOBI) {
        if (desc->block_size != 0u && desc->block_size != 1u &&
            desc->block_size != 2u && desc->block_size != 4u) {
            return BM_ERR_ARG;
        }
    } else {
        if (desc->block_size != 0u && desc->block_size != 1u) {
            return BM_ERR_ARG;
        }
    }

    size_t eb = solver_elem_bytes(desc->dtype);
    size_t tmp = 0u;
    if ((size_t)desc->n > SIZE_MAX - 1u ||
        mul_size_ovf((size_t)desc->n + 1u, sizeof(uint32_t), &tmp)) {
        return BM_ERR_RANGE;
    }
    if (mul_size_ovf((size_t)desc->n, eb, &tmp)) {
        return BM_ERR_RANGE;
    }
    // Symmetric expansion can double nnz; guard expanded arrays too.
    size_t max_nnz = (desc->storage == BM_SOLVER_STORAGE_FULL)
                         ? (size_t)desc->nnz
                         : (size_t)desc->nnz * 2u;
    if (max_nnz > UINT32_MAX ||
        mul_size_ovf(max_nnz, sizeof(uint32_t), &tmp) ||
        mul_size_ovf(max_nnz, eb, &tmp)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_solver_structure_check(const bm_solver_desc *desc,
                                    const uint32_t *row_ptr,
                                    const uint32_t *col_idx)
{
    bm_status st = bm_solver_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (row_ptr == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->nnz > 0u && col_idx == NULL) {
        return BM_ERR_ARG;
    }
    if (row_ptr[0] != 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t n = desc->n;
    for (uint32_t r = 0u; r < n; r++) {
        if (row_ptr[r] > row_ptr[r + 1u]) {
            return BM_ERR_ARG;
        }
    }
    if (row_ptr[n] != desc->nnz) {
        return BM_ERR_ARG;
    }
    if (desc->storage == BM_SOLVER_STORAGE_FULL) {
        for (uint32_t p = 0u; p < desc->nnz; p++) {
            if (col_idx[p] >= n) {
                return BM_ERR_ARG;
            }
        }
    } else if (desc->storage == BM_SOLVER_STORAGE_SYMMETRIC_LOWER) {
        for (uint32_t r = 0u; r < n; r++) {
            for (uint32_t p = row_ptr[r]; p < row_ptr[r + 1u]; p++) {
                if (col_idx[p] > r) {
                    return BM_ERR_ARG;
                }
            }
        }
    } else {
        for (uint32_t r = 0u; r < n; r++) {
            for (uint32_t p = row_ptr[r]; p < row_ptr[r + 1u]; p++) {
                if (col_idx[p] < r || col_idx[p] >= n) {
                    return BM_ERR_ARG;
                }
            }
        }
    }
    return BM_OK;
}

bm_status bm_solver_params_check(const bm_solver_params *params)
{
    if (params == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->rtol) || params->rtol < 0.0 ||
        !isfinite(params->atol) || params->atol < 0.0) {
        return BM_ERR_ARG;
    }
    if (params->restart_m > BM_SOLVER_MAX_RESTART ||
        params->batch_k > BM_SOLVER_MAX_BATCH_K || params->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

typedef struct resolved_params {
    double rtol;
    double atol;
    uint32_t max_iters;
    uint32_t restart_m;
} resolved_params;

static bm_status resolve_params(const bm_solver_desc *desc,
                                const bm_solver_params *params,
                                resolved_params *out)
{
    if (params != NULL) {
        bm_status st = bm_solver_params_check(params);
        if (st != BM_OK) {
            return st;
        }
    }
    const double def_rtol = (desc->dtype == BM_SOLVER_F64) ? 1e-10 : 1e-5;
    out->rtol = (params != NULL && params->rtol > 0.0) ? params->rtol : def_rtol;
    out->atol = (params != NULL) ? params->atol : 0.0;

    uint32_t def_max = desc->n;
    if (def_max < 200u) {
        def_max = 200u;
    }
    if (def_max > 2000u) {
        def_max = 2000u;
    }
    out->max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : def_max;

    uint32_t rm =
        (params != NULL && params->restart_m > 0u) ? params->restart_m : 30u;
    if (rm > desc->n) {
        rm = desc->n;
    }
    if (rm == 0u) {
        rm = 1u;
    }
    out->restart_m = rm;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// CPU Solver Plan Structure & Preconditioner Builders
// ---------------------------------------------------------------------------

struct bm_cpu_solver {
    bm_solver_desc desc;
    uint32_t n;
    uint32_t full_nnz;
    uint32_t threads;
    int auto_threads;
    uint32_t eff_block_size;
    uint32_t n_blocks;
    int use_same_part;

    uint32_t *row_ptr;
    uint32_t *col_idx;
    double *val_f64;
    float *val_f32;

    double *m_inv_f64;
    float *m_inv_f32;
    double *blk_inv_f64;
    float *blk_inv_f32;

    uint32_t part_nnz[BM_SME_MAX_THREADS + 1u];
    uint32_t part_vec[BM_SME_MAX_THREADS + 1u];
};

// Invert small dense bs x bs matrix (bs in {2, 4}) with partial pivoting in
// double precision. Returns 1 on success, 0 if singular or ill-conditioned.
static int invert_small_block(const double *a, double *inv, uint32_t bs)
{
    double aug[4][8];
    double max_abs = 0.0;
    for (uint32_t i = 0u; i < bs; i++) {
        for (uint32_t j = 0u; j < bs; j++) {
            double v = a[i * bs + j];
            if (!isfinite(v)) {
                return 0;
            }
            double av = fabs(v);
            if (av > max_abs) {
                max_abs = av;
            }
            aug[i][j] = v;
            aug[i][bs + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    if (max_abs <= SOLVER_DIAG_EPS) {
        return 0;
    }
    const double piv_thresh = 1e-14 * max_abs;
    for (uint32_t col = 0u; col < bs; col++) {
        uint32_t piv = col;
        double best = fabs(aug[col][col]);
        for (uint32_t row = col + 1u; row < bs; row++) {
            double av = fabs(aug[row][col]);
            if (av > best) {
                best = av;
                piv = row;
            }
        }
        if (best <= piv_thresh) {
            return 0;
        }
        if (piv != col) {
            for (uint32_t j = 0u; j < 2u * bs; j++) {
                double t = aug[col][j];
                aug[col][j] = aug[piv][j];
                aug[piv][j] = t;
            }
        }
        double inv_d = 1.0 / aug[col][col];
        for (uint32_t j = 0u; j < 2u * bs; j++) {
            aug[col][j] *= inv_d;
        }
        for (uint32_t row = 0u; row < bs; row++) {
            if (row == col) {
                continue;
            }
            double f = aug[row][col];
            if (f != 0.0) {
                for (uint32_t j = 0u; j < 2u * bs; j++) {
                    aug[row][j] -= f * aug[col][j];
                }
            }
        }
    }
    for (uint32_t i = 0u; i < bs; i++) {
        for (uint32_t j = 0u; j < bs; j++) {
            double v = aug[i][bs + j];
            if (!isfinite(v)) {
                return 0;
            }
            inv[i * bs + j] = v;
        }
    }
    return 1;
}

static void build_partitions(bm_cpu_solver *plan)
{
    const uint32_t n = plan->n;
    const uint32_t T = plan->threads;
    const uint32_t bs = plan->eff_block_size > 1u ? plan->eff_block_size : 1u;

    plan->part_vec[0] = 0u;
    plan->part_nnz[0] = 0u;
    for (uint32_t t = 1u; t < T; t++) {
        uint32_t r = (uint32_t)(((uint64_t)n * t) / T);
        if (bs > 1u) {
            r = (r / bs) * bs;
        }
        plan->part_vec[t] = r;
    }
    plan->part_vec[T] = n;

    const uint64_t total_w = (uint64_t)plan->full_nnz + 2ull * (uint64_t)n;
    uint32_t max_rows = 0u;
    for (uint32_t t = 1u; t < T; t++) {
        const uint64_t target = (total_w * (uint64_t)t) / (uint64_t)T;
        uint32_t lo = plan->part_nnz[t - 1u];
        uint32_t hi = n;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            uint64_t w = (uint64_t)plan->row_ptr[mid] + 2ull * (uint64_t)mid;
            if (w < target) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (bs > 1u && lo < n) {
            lo = (lo / bs) * bs;
            if (lo < plan->part_nnz[t - 1u]) {
                lo = plan->part_nnz[t - 1u];
            }
        }
        plan->part_nnz[t] = lo;
    }
    plan->part_nnz[T] = n;

    for (uint32_t t = 0u; t < T; t++) {
        uint32_t span = plan->part_nnz[t + 1u] - plan->part_nnz[t];
        if (span > max_rows) {
            max_rows = span;
        }
    }
    const uint32_t avg_rows = (n + T - 1u) / T;
    plan->use_same_part = (max_rows <= 2u * avg_rows + 64u);
}

bm_status bm_cpu_solver_create(const bm_solver_desc *desc,
                               const uint32_t *row_ptr,
                               const uint32_t *col_idx, const void *values,
                               uint32_t threads, bm_cpu_solver **out)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_solver_structure_check(desc, row_ptr, col_idx);
    if (st != BM_OK) {
        return st;
    }
    if (desc->nnz > 0u && values == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }

    const uint32_t n = desc->n;
    const uint32_t in_nnz = desc->nnz;
    const int is_f64 = (desc->dtype == BM_SOLVER_F64);

    // Check input values finiteness upfront.
    if (is_f64) {
        const double *v = (const double *)values;
        for (uint32_t p = 0u; p < in_nnz; p++) {
            if (!isfinite(v[p])) {
                return BM_ERR_NONFINITE;
            }
        }
    } else {
        const float *v = (const float *)values;
        for (uint32_t p = 0u; p < in_nnz; p++) {
            if (!isfinite(v[p])) {
                return BM_ERR_NONFINITE;
            }
        }
    }

    bm_cpu_solver *plan = calloc(1u, sizeof *plan);
    if (plan == NULL) {
        return BM_ERR_MEMORY;
    }
    plan->desc = *desc;
    plan->n = n;
    plan->auto_threads = (threads == 0u);
    plan->threads = (threads == 0u) ? solver_pcores() : threads;
    if (plan->threads == 0u) {
        plan->threads = 1u;
    }

    // Expand symmetric triangle into full CSR once at creation time so every
    // SpMV executes row-parallel without atomics.
    uint32_t full_nnz = in_nnz;
    uint32_t *rp = alloc_aligned_128(((size_t)n + 1u) * sizeof(uint32_t));
    if (rp == NULL) {
        bm_cpu_solver_free(plan);
        return BM_ERR_MEMORY;
    }
    plan->row_ptr = rp;

    if (desc->storage == BM_SOLVER_STORAGE_FULL) {
        memcpy(rp, row_ptr, ((size_t)n + 1u) * sizeof(uint32_t));
        plan->full_nnz = in_nnz;
        if (in_nnz > 0u) {
            plan->col_idx = alloc_aligned_128((size_t)in_nnz * sizeof(uint32_t));
            if (is_f64) {
                plan->val_f64 =
                    alloc_aligned_128((size_t)in_nnz * sizeof(double));
            } else {
                plan->val_f32 =
                    alloc_aligned_128((size_t)in_nnz * sizeof(float));
            }
            if (plan->col_idx == NULL ||
                (is_f64 ? (plan->val_f64 == NULL) : (plan->val_f32 == NULL))) {
                bm_cpu_solver_free(plan);
                return BM_ERR_MEMORY;
            }
            memcpy(plan->col_idx, col_idx, (size_t)in_nnz * sizeof(uint32_t));
            if (is_f64) {
                memcpy(plan->val_f64, values, (size_t)in_nnz * sizeof(double));
            } else {
                memcpy(plan->val_f32, values, (size_t)in_nnz * sizeof(float));
            }
        }
    } else {
        uint32_t *counts = calloc((size_t)n, sizeof(uint32_t));
        if (counts == NULL) {
            bm_cpu_solver_free(plan);
            return BM_ERR_MEMORY;
        }
        uint64_t tot = 0ull;
        for (uint32_t r = 0u; r < n; r++) {
            for (uint32_t p = row_ptr[r]; p < row_ptr[r + 1u]; p++) {
                uint32_t c = col_idx[p];
                counts[r]++;
                tot++;
                if (c != r) {
                    counts[c]++;
                    tot++;
                }
            }
        }
        if (tot > UINT32_MAX) {
            free(counts);
            bm_cpu_solver_free(plan);
            return BM_ERR_RANGE;
        }
        full_nnz = (uint32_t)tot;
        plan->full_nnz = full_nnz;
        rp[0] = 0u;
        for (uint32_t r = 0u; r < n; r++) {
            rp[r + 1u] = rp[r] + counts[r];
            counts[r] = rp[r];
        }
        if (full_nnz > 0u) {
            plan->col_idx =
                alloc_aligned_128((size_t)full_nnz * sizeof(uint32_t));
            if (is_f64) {
                plan->val_f64 =
                    alloc_aligned_128((size_t)full_nnz * sizeof(double));
            } else {
                plan->val_f32 =
                    alloc_aligned_128((size_t)full_nnz * sizeof(float));
            }
            if (plan->col_idx == NULL ||
                (is_f64 ? (plan->val_f64 == NULL) : (plan->val_f32 == NULL))) {
                free(counts);
                bm_cpu_solver_free(plan);
                return BM_ERR_MEMORY;
            }
            if (is_f64) {
                const double *v = (const double *)values;
                for (uint32_t r = 0u; r < n; r++) {
                    for (uint32_t p = row_ptr[r]; p < row_ptr[r + 1u]; p++) {
                        uint32_t c = col_idx[p];
                        uint32_t dst = counts[r]++;
                        plan->col_idx[dst] = c;
                        plan->val_f64[dst] = v[p];
                        if (c != r) {
                            uint32_t dst2 = counts[c]++;
                            plan->col_idx[dst2] = r;
                            plan->val_f64[dst2] = v[p];
                        }
                    }
                }
            } else {
                const float *v = (const float *)values;
                for (uint32_t r = 0u; r < n; r++) {
                    for (uint32_t p = row_ptr[r]; p < row_ptr[r + 1u]; p++) {
                        uint32_t c = col_idx[p];
                        uint32_t dst = counts[r]++;
                        plan->col_idx[dst] = c;
                        plan->val_f32[dst] = v[p];
                        if (c != r) {
                            uint32_t dst2 = counts[c]++;
                            plan->col_idx[dst2] = r;
                            plan->val_f32[dst2] = v[p];
                        }
                    }
                }
            }
        }
        free(counts);
    }

    // Resolve effective preconditioner block size.
    uint32_t bs = 1u;
    if (desc->precond == BM_SOLVER_PRECOND_BLOCK_JACOBI) {
        if (desc->block_size == 4u || desc->block_size == 2u) {
            bs = (n >= desc->block_size) ? desc->block_size : 1u;
        } else if (desc->block_size == 0u) {
            if (n >= 4u && (n % 4u) == 0u) {
                bs = 4u;
            } else if (n >= 2u && (n % 2u) == 0u) {
                bs = 2u;
            } else {
                bs = 1u;
            }
        }
    }
    plan->eff_block_size = bs;
    plan->n_blocks = (bs > 1u) ? (n / bs) : 0u;

    // Build scalar diagonal inverse M_inv (always built for JACOBI and as
    // fallback/tail for BLOCK_JACOBI).
    if (desc->precond != BM_SOLVER_PRECOND_NONE) {
        double *diag = calloc((size_t)n, sizeof(double));
        if (diag == NULL) {
            bm_cpu_solver_free(plan);
            return BM_ERR_MEMORY;
        }
        for (uint32_t r = 0u; r < n; r++) {
            for (uint32_t p = rp[r]; p < rp[r + 1u]; p++) {
                if (plan->col_idx[p] == r) {
                    diag[r] += is_f64 ? plan->val_f64[p]
                                      : (double)plan->val_f32[p];
                }
            }
        }
        if (is_f64) {
            plan->m_inv_f64 = alloc_aligned_128((size_t)n * sizeof(double));
            if (plan->m_inv_f64 == NULL) {
                free(diag);
                bm_cpu_solver_free(plan);
                return BM_ERR_MEMORY;
            }
            for (uint32_t r = 0u; r < n; r++) {
                plan->m_inv_f64[r] =
                    (fabs(diag[r]) > SOLVER_DIAG_EPS) ? (1.0 / diag[r]) : 1.0;
            }
        } else {
            plan->m_inv_f32 = alloc_aligned_128((size_t)n * sizeof(float));
            if (plan->m_inv_f32 == NULL) {
                free(diag);
                bm_cpu_solver_free(plan);
                return BM_ERR_MEMORY;
            }
            for (uint32_t r = 0u; r < n; r++) {
                double inv =
                    (fabs(diag[r]) > SOLVER_DIAG_EPS) ? (1.0 / diag[r]) : 1.0;
                plan->m_inv_f32[r] = (float)inv;
            }
        }

        if (bs > 1u && plan->n_blocks > 0u) {
            const size_t blk_elems = (size_t)plan->n_blocks * bs * bs;
            if (is_f64) {
                plan->blk_inv_f64 =
                    alloc_aligned_128(blk_elems * sizeof(double));
            } else {
                plan->blk_inv_f32 =
                    alloc_aligned_128(blk_elems * sizeof(float));
            }
            if ((is_f64 ? (plan->blk_inv_f64 == NULL)
                        : (plan->blk_inv_f32 == NULL))) {
                free(diag);
                bm_cpu_solver_free(plan);
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < plan->n_blocks; b++) {
                const uint32_t base = b * bs;
                double blk[16];
                double inv[16];
                memset(blk, 0, sizeof blk);
                for (uint32_t lr = 0u; lr < bs; lr++) {
                    const uint32_t r = base + lr;
                    for (uint32_t p = rp[r]; p < rp[r + 1u]; p++) {
                        uint32_t c = plan->col_idx[p];
                        if (c >= base && c < base + bs) {
                            blk[lr * bs + (c - base)] +=
                                is_f64 ? plan->val_f64[p]
                                       : (double)plan->val_f32[p];
                        }
                    }
                }
                if (!invert_small_block(blk, inv, bs)) {
                    memset(inv, 0, sizeof inv);
                    for (uint32_t lr = 0u; lr < bs; lr++) {
                        double d = diag[base + lr];
                        inv[lr * bs + lr] =
                            (fabs(d) > SOLVER_DIAG_EPS) ? (1.0 / d) : 1.0;
                    }
                }
                if (is_f64) {
                    memcpy(plan->blk_inv_f64 + (size_t)b * bs * bs, inv,
                           (size_t)bs * bs * sizeof(double));
                } else {
                    float *dst = plan->blk_inv_f32 + (size_t)b * bs * bs;
                    for (uint32_t k = 0u; k < bs * bs; k++) {
                        dst[k] = (float)inv[k];
                    }
                }
            }
        }
        free(diag);
    }

    if (plan->auto_threads) {
        plan->threads = solver_auto_threads(plan->threads, plan->full_nnz);
    }

    build_partitions(plan);
    *out = plan;
    return BM_OK;
}

void bm_cpu_solver_free(bm_cpu_solver *plan)
{
    if (plan == NULL) {
        return;
    }
    free(plan->row_ptr);
    free(plan->col_idx);
    free(plan->val_f64);
    free(plan->val_f32);
    free(plan->m_inv_f64);
    free(plan->m_inv_f32);
    free(plan->blk_inv_f64);
    free(plan->blk_inv_f32);
    free(plan);
}

// ---------------------------------------------------------------------------
// Fused NEON Micro-Kernels (FP64 & FP32 with FP64 Dot Accumulation)
// ---------------------------------------------------------------------------

static inline double spmv_row_f64(const uint32_t *col, const double *val,
                                  const double *x, uint32_t ks, uint32_t ke)
{
    uint32_t k = ks;
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    for (; k + 4u <= ke; k += 4u) {
        float64x2_t v0 = vld1q_f64(val + k);
        float64x2_t v1 = vld1q_f64(val + k + 2u);
        float64x2_t x0 = vcombine_f64(vld1_f64(x + col[k]),
                                      vld1_f64(x + col[k + 1u]));
        float64x2_t x1 = vcombine_f64(vld1_f64(x + col[k + 2u]),
                                      vld1_f64(x + col[k + 3u]));
        acc0 = vfmaq_f64(acc0, v0, x0);
        acc1 = vfmaq_f64(acc1, v1, x1);
    }
    if (k + 2u <= ke) {
        float64x2_t v0 = vld1q_f64(val + k);
        float64x2_t x0 = vcombine_f64(vld1_f64(x + col[k]),
                                      vld1_f64(x + col[k + 1u]));
        acc0 = vfmaq_f64(acc0, v0, x0);
        k += 2u;
    }
    double sum = vaddvq_f64(vaddq_f64(acc0, acc1));
    if (k < ke) {
        sum = fma(val[k], x[col[k]], sum);
    }
    return sum;
}

static inline double spmv_row_f32_acc64(const uint32_t *col, const float *val,
                                        const float *x, uint32_t ks,
                                        uint32_t ke)
{
    uint32_t k = ks;
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    for (; k + 4u <= ke; k += 4u) {
        float32x4_t vf = vld1q_f32(val + k);
        float64x2_t v0 = vcvt_f64_f32(vget_low_f32(vf));
        float64x2_t v1 = vcvt_high_f64_f32(vf);
        float64x2_t x0 =
            (float64x2_t){(double)x[col[k]], (double)x[col[k + 1u]]};
        float64x2_t x1 =
            (float64x2_t){(double)x[col[k + 2u]], (double)x[col[k + 3u]]};
        acc0 = vfmaq_f64(acc0, v0, x0);
        acc1 = vfmaq_f64(acc1, v1, x1);
    }
    double sum = vaddvq_f64(vaddq_f64(acc0, acc1));
    for (; k < ke; k++) {
        sum = fma((double)val[k], (double)x[col[k]], sum);
    }
    return sum;
}

static void apply_precond_range_f64(const bm_cpu_solver *plan, const double *r,
                                    double *z, uint32_t r0, uint32_t r1,
                                    double *rz_out)
{
    double rz = 0.0;
    if (plan->desc.precond == BM_SOLVER_PRECOND_NONE) {
        uint32_t i = r0;
        float64x2_t a0 = vdupq_n_f64(0.0);
        float64x2_t a1 = vdupq_n_f64(0.0);
        for (; i + 4u <= r1; i += 4u) {
            float64x2_t rv0 = vld1q_f64(r + i);
            float64x2_t rv1 = vld1q_f64(r + i + 2u);
            vst1q_f64(z + i, rv0);
            vst1q_f64(z + i + 2u, rv1);
            a0 = vfmaq_f64(a0, rv0, rv0);
            a1 = vfmaq_f64(a1, rv1, rv1);
        }
        rz = vaddvq_f64(vaddq_f64(a0, a1));
        for (; i < r1; i++) {
            double ri = r[i];
            z[i] = ri;
            rz = fma(ri, ri, rz);
        }
    } else if (plan->eff_block_size == 1u) {
        const double *m = plan->m_inv_f64;
        uint32_t i = r0;
        float64x2_t a0 = vdupq_n_f64(0.0);
        float64x2_t a1 = vdupq_n_f64(0.0);
        for (; i + 4u <= r1; i += 4u) {
            float64x2_t rv0 = vld1q_f64(r + i);
            float64x2_t rv1 = vld1q_f64(r + i + 2u);
            float64x2_t mv0 = vld1q_f64(m + i);
            float64x2_t mv1 = vld1q_f64(m + i + 2u);
            float64x2_t zv0 = vmulq_f64(mv0, rv0);
            float64x2_t zv1 = vmulq_f64(mv1, rv1);
            vst1q_f64(z + i, zv0);
            vst1q_f64(z + i + 2u, zv1);
            a0 = vfmaq_f64(a0, rv0, zv0);
            a1 = vfmaq_f64(a1, rv1, zv1);
        }
        rz = vaddvq_f64(vaddq_f64(a0, a1));
        for (; i < r1; i++) {
            double ri = r[i];
            double zi = m[i] * ri;
            z[i] = zi;
            rz = fma(ri, zi, rz);
        }
    } else {
        const uint32_t bs = plan->eff_block_size;
        const uint32_t blk_end = (r1 / bs) * bs;
        const double *bi = plan->blk_inv_f64;
        uint32_t i = r0;
        for (; i < blk_end; i += bs) {
            const double *bp = bi + (size_t)(i / bs) * bs * bs;
            for (uint32_t lr = 0u; lr < bs; lr++) {
                double s = 0.0;
                for (uint32_t lc = 0u; lc < bs; lc++) {
                    s = fma(bp[lr * bs + lc], r[i + lc], s);
                }
                z[i + lr] = s;
                rz = fma(r[i + lr], s, rz);
            }
        }
        for (; i < r1; i++) {
            double ri = r[i];
            double zi = plan->m_inv_f64[i] * ri;
            z[i] = zi;
            rz = fma(ri, zi, rz);
        }
    }
    if (rz_out != NULL) {
        *rz_out = rz;
    }
}

static void apply_precond_range_f32(const bm_cpu_solver *plan, const float *r,
                                    float *z, uint32_t r0, uint32_t r1,
                                    double *rz_out)
{
    double rz = 0.0;
    if (plan->desc.precond == BM_SOLVER_PRECOND_NONE) {
        uint32_t i = r0;
        float64x2_t a0 = vdupq_n_f64(0.0);
        float64x2_t a1 = vdupq_n_f64(0.0);
        for (; i + 4u <= r1; i += 4u) {
            float32x4_t rv = vld1q_f32(r + i);
            vst1q_f32(z + i, rv);
            float64x2_t d0 = vcvt_f64_f32(vget_low_f32(rv));
            float64x2_t d1 = vcvt_high_f64_f32(rv);
            a0 = vfmaq_f64(a0, d0, d0);
            a1 = vfmaq_f64(a1, d1, d1);
        }
        rz = vaddvq_f64(vaddq_f64(a0, a1));
        for (; i < r1; i++) {
            float ri = r[i];
            z[i] = ri;
            rz = fma((double)ri, (double)ri, rz);
        }
    } else if (plan->eff_block_size == 1u) {
        const float *m = plan->m_inv_f32;
        uint32_t i = r0;
        float64x2_t a0 = vdupq_n_f64(0.0);
        float64x2_t a1 = vdupq_n_f64(0.0);
        for (; i + 4u <= r1; i += 4u) {
            float32x4_t rv = vld1q_f32(r + i);
            float32x4_t zv = vmulq_f32(vld1q_f32(m + i), rv);
            vst1q_f32(z + i, zv);
            a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(rv)),
                           vcvt_f64_f32(vget_low_f32(zv)));
            a1 = vfmaq_f64(a1, vcvt_high_f64_f32(rv), vcvt_high_f64_f32(zv));
        }
        rz = vaddvq_f64(vaddq_f64(a0, a1));
        for (; i < r1; i++) {
            float ri = r[i];
            float zi = m[i] * ri;
            z[i] = zi;
            rz = fma((double)ri, (double)zi, rz);
        }
    } else {
        const uint32_t bs = plan->eff_block_size;
        const uint32_t blk_end = (r1 / bs) * bs;
        const float *bi = plan->blk_inv_f32;
        uint32_t i = r0;
        for (; i < blk_end; i += bs) {
            const float *bp = bi + (size_t)(i / bs) * bs * bs;
            for (uint32_t lr = 0u; lr < bs; lr++) {
                double s = 0.0;
                for (uint32_t lc = 0u; lc < bs; lc++) {
                    s = fma((double)bp[lr * bs + lc], (double)r[i + lc], s);
                }
                float sf = (float)s;
                z[i + lr] = sf;
                rz = fma((double)r[i + lr], (double)sf, rz);
            }
        }
        for (; i < r1; i++) {
            float ri = r[i];
            float zi = plan->m_inv_f32[i] * ri;
            z[i] = zi;
            rz = fma((double)ri, (double)zi, rz);
        }
    }
    if (rz_out != NULL) {
        *rz_out = rz;
    }
}

// 4-way fused PCG Pass 2: x += alpha*p, r -= alpha*q, z = M_inv*r,
// rz_new = dot(r, z), rnorm2 = dot(r, r) in ONE DRAM sweep.
static void pcg_fused_pass2_f64(const bm_cpu_solver *plan, double alpha,
                                double *x, const double *p, double *r,
                                const double *q, double *z, uint32_t r0,
                                uint32_t r1, double *rz_out, double *rn_out)
{
    const float64x2_t va = vdupq_n_f64(alpha);
    float64x2_t arz0 = vdupq_n_f64(0.0);
    float64x2_t arz1 = vdupq_n_f64(0.0);
    float64x2_t arn0 = vdupq_n_f64(0.0);
    float64x2_t arn1 = vdupq_n_f64(0.0);
    double rz = 0.0;
    double rn = 0.0;

    if (plan->desc.precond == BM_SOLVER_PRECOND_NONE) {
        uint32_t i = r0;
        for (; i + 4u <= r1; i += 4u) {
            float64x2_t x0 = vld1q_f64(x + i);
            float64x2_t x1 = vld1q_f64(x + i + 2u);
            float64x2_t p0 = vld1q_f64(p + i);
            float64x2_t p1 = vld1q_f64(p + i + 2u);
            float64x2_t rv0 = vld1q_f64(r + i);
            float64x2_t rv1 = vld1q_f64(r + i + 2u);
            float64x2_t q0 = vld1q_f64(q + i);
            float64x2_t q1 = vld1q_f64(q + i + 2u);
            x0 = vfmaq_f64(x0, va, p0);
            x1 = vfmaq_f64(x1, va, p1);
            rv0 = vfmsq_f64(rv0, va, q0);
            rv1 = vfmsq_f64(rv1, va, q1);
            vst1q_f64(x + i, x0);
            vst1q_f64(x + i + 2u, x1);
            vst1q_f64(r + i, rv0);
            vst1q_f64(r + i + 2u, rv1);
            vst1q_f64(z + i, rv0);
            vst1q_f64(z + i + 2u, rv1);
            arn0 = vfmaq_f64(arn0, rv0, rv0);
            arn1 = vfmaq_f64(arn1, rv1, rv1);
        }
        rn = vaddvq_f64(vaddq_f64(arn0, arn1));
        for (; i < r1; i++) {
            x[i] = fma(alpha, p[i], x[i]);
            double ri = fma(-alpha, q[i], r[i]);
            r[i] = ri;
            z[i] = ri;
            rn = fma(ri, ri, rn);
        }
        rz = rn;
    } else if (plan->eff_block_size == 1u) {
        const double *m = plan->m_inv_f64;
        uint32_t i = r0;
        for (; i + 4u <= r1; i += 4u) {
            float64x2_t x0 = vld1q_f64(x + i);
            float64x2_t x1 = vld1q_f64(x + i + 2u);
            float64x2_t p0 = vld1q_f64(p + i);
            float64x2_t p1 = vld1q_f64(p + i + 2u);
            float64x2_t rv0 = vld1q_f64(r + i);
            float64x2_t rv1 = vld1q_f64(r + i + 2u);
            float64x2_t q0 = vld1q_f64(q + i);
            float64x2_t q1 = vld1q_f64(q + i + 2u);
            float64x2_t m0 = vld1q_f64(m + i);
            float64x2_t m1 = vld1q_f64(m + i + 2u);
            x0 = vfmaq_f64(x0, va, p0);
            x1 = vfmaq_f64(x1, va, p1);
            rv0 = vfmsq_f64(rv0, va, q0);
            rv1 = vfmsq_f64(rv1, va, q1);
            float64x2_t z0 = vmulq_f64(m0, rv0);
            float64x2_t z1 = vmulq_f64(m1, rv1);
            vst1q_f64(x + i, x0);
            vst1q_f64(x + i + 2u, x1);
            vst1q_f64(r + i, rv0);
            vst1q_f64(r + i + 2u, rv1);
            vst1q_f64(z + i, z0);
            vst1q_f64(z + i + 2u, z1);
            arz0 = vfmaq_f64(arz0, rv0, z0);
            arz1 = vfmaq_f64(arz1, rv1, z1);
            arn0 = vfmaq_f64(arn0, rv0, rv0);
            arn1 = vfmaq_f64(arn1, rv1, rv1);
        }
        rz = vaddvq_f64(vaddq_f64(arz0, arz1));
        rn = vaddvq_f64(vaddq_f64(arn0, arn1));
        for (; i < r1; i++) {
            x[i] = fma(alpha, p[i], x[i]);
            double ri = fma(-alpha, q[i], r[i]);
            double zi = m[i] * ri;
            r[i] = ri;
            z[i] = zi;
            rz = fma(ri, zi, rz);
            rn = fma(ri, ri, rn);
        }
    } else {
        const uint32_t bs = plan->eff_block_size;
        const uint32_t blk_end = (r1 / bs) * bs;
        const double *bi = plan->blk_inv_f64;
        uint32_t i = r0;
        for (; i < blk_end; i += bs) {
            double rb[4];
            for (uint32_t lr = 0u; lr < bs; lr++) {
                x[i + lr] = fma(alpha, p[i + lr], x[i + lr]);
                double ri = fma(-alpha, q[i + lr], r[i + lr]);
                r[i + lr] = ri;
                rb[lr] = ri;
                rn = fma(ri, ri, rn);
            }
            const double *bp = bi + (size_t)(i / bs) * bs * bs;
            for (uint32_t lr = 0u; lr < bs; lr++) {
                double s = 0.0;
                for (uint32_t lc = 0u; lc < bs; lc++) {
                    s = fma(bp[lr * bs + lc], rb[lc], s);
                }
                z[i + lr] = s;
                rz = fma(rb[lr], s, rz);
            }
        }
        for (; i < r1; i++) {
            x[i] = fma(alpha, p[i], x[i]);
            double ri = fma(-alpha, q[i], r[i]);
            double zi = plan->m_inv_f64[i] * ri;
            r[i] = ri;
            z[i] = zi;
            rz = fma(ri, zi, rz);
            rn = fma(ri, ri, rn);
        }
    }
    *rz_out = rz;
    *rn_out = rn;
}

static void pcg_fused_pass2_f32(const bm_cpu_solver *plan, float alpha,
                                float *x, const float *p, float *r,
                                const float *q, float *z, uint32_t r0,
                                uint32_t r1, double *rz_out, double *rn_out)
{
    const float32x4_t va = vdupq_n_f32(alpha);
    float64x2_t arz0 = vdupq_n_f64(0.0);
    float64x2_t arz1 = vdupq_n_f64(0.0);
    float64x2_t arn0 = vdupq_n_f64(0.0);
    float64x2_t arn1 = vdupq_n_f64(0.0);
    double rz = 0.0;
    double rn = 0.0;

    if (plan->desc.precond == BM_SOLVER_PRECOND_NONE) {
        uint32_t i = r0;
        for (; i + 4u <= r1; i += 4u) {
            float32x4_t xv = vfmaq_f32(vld1q_f32(x + i), va, vld1q_f32(p + i));
            float32x4_t rv = vfmsq_f32(vld1q_f32(r + i), va, vld1q_f32(q + i));
            vst1q_f32(x + i, xv);
            vst1q_f32(r + i, rv);
            vst1q_f32(z + i, rv);
            float64x2_t d0 = vcvt_f64_f32(vget_low_f32(rv));
            float64x2_t d1 = vcvt_high_f64_f32(rv);
            arn0 = vfmaq_f64(arn0, d0, d0);
            arn1 = vfmaq_f64(arn1, d1, d1);
        }
        rn = vaddvq_f64(vaddq_f64(arn0, arn1));
        for (; i < r1; i++) {
            x[i] = fmaf(alpha, p[i], x[i]);
            float ri = fmaf(-alpha, q[i], r[i]);
            r[i] = ri;
            z[i] = ri;
            rn = fma((double)ri, (double)ri, rn);
        }
        rz = rn;
    } else if (plan->eff_block_size == 1u) {
        const float *m = plan->m_inv_f32;
        uint32_t i = r0;
        for (; i + 4u <= r1; i += 4u) {
            float32x4_t xv = vfmaq_f32(vld1q_f32(x + i), va, vld1q_f32(p + i));
            float32x4_t rv = vfmsq_f32(vld1q_f32(r + i), va, vld1q_f32(q + i));
            float32x4_t zv = vmulq_f32(vld1q_f32(m + i), rv);
            vst1q_f32(x + i, xv);
            vst1q_f32(r + i, rv);
            vst1q_f32(z + i, zv);
            float64x2_t rlo = vcvt_f64_f32(vget_low_f32(rv));
            float64x2_t rhi = vcvt_high_f64_f32(rv);
            float64x2_t zlo = vcvt_f64_f32(vget_low_f32(zv));
            float64x2_t zhi = vcvt_high_f64_f32(zv);
            arz0 = vfmaq_f64(arz0, rlo, zlo);
            arz1 = vfmaq_f64(arz1, rhi, zhi);
            arn0 = vfmaq_f64(arn0, rlo, rlo);
            arn1 = vfmaq_f64(arn1, rhi, rhi);
        }
        rz = vaddvq_f64(vaddq_f64(arz0, arz1));
        rn = vaddvq_f64(vaddq_f64(arn0, arn1));
        for (; i < r1; i++) {
            x[i] = fmaf(alpha, p[i], x[i]);
            float ri = fmaf(-alpha, q[i], r[i]);
            float zi = m[i] * ri;
            r[i] = ri;
            z[i] = zi;
            rz = fma((double)ri, (double)zi, rz);
            rn = fma((double)ri, (double)ri, rn);
        }
    } else {
        const uint32_t bs = plan->eff_block_size;
        const uint32_t blk_end = (r1 / bs) * bs;
        const float *bi = plan->blk_inv_f32;
        uint32_t i = r0;
        for (; i < blk_end; i += bs) {
            float rb[4];
            for (uint32_t lr = 0u; lr < bs; lr++) {
                x[i + lr] = fmaf(alpha, p[i + lr], x[i + lr]);
                float ri = fmaf(-alpha, q[i + lr], r[i + lr]);
                r[i + lr] = ri;
                rb[lr] = ri;
                rn = fma((double)ri, (double)ri, rn);
            }
            const float *bp = bi + (size_t)(i / bs) * bs * bs;
            for (uint32_t lr = 0u; lr < bs; lr++) {
                double s = 0.0;
                for (uint32_t lc = 0u; lc < bs; lc++) {
                    s = fma((double)bp[lr * bs + lc], (double)rb[lc], s);
                }
                float sf = (float)s;
                z[i + lr] = sf;
                rz = fma((double)rb[lr], (double)sf, rz);
            }
        }
        for (; i < r1; i++) {
            x[i] = fmaf(alpha, p[i], x[i]);
            float ri = fmaf(-alpha, q[i], r[i]);
            float zi = plan->m_inv_f32[i] * ri;
            r[i] = ri;
            z[i] = zi;
            rz = fma((double)ri, (double)zi, rz);
            rn = fma((double)ri, (double)ri, rn);
        }
    }
    *rz_out = rz;
    *rn_out = rn;
}

// ---------------------------------------------------------------------------
// Single-Epoch Lock-Free Barrier PCG (FP64 & FP32)
// ---------------------------------------------------------------------------

typedef struct pcg_epoch_ctx {
    const bm_cpu_solver *plan;
    const void *b;
    void *x;
    void *r;
    void *z;
    void *p;
    void *q;
    double rtol;
    double atol;
    uint32_t max_iters;
    uint32_t req_threads;
    uint32_t at_once;

    solver_barrier bar;
    solver_partial part[BM_SME_MAX_THREADS];

    double bnorm;
    double denom;
    double tol;
    double rz_old;
    double alpha;
    double beta;
    double rel_res;
    uint32_t iters;
    int converged;
    int stop;
    int need_true_check;
    int resets;
} pcg_epoch_ctx;

static void pcg_combine_init(void *vctx)
{
    pcg_epoch_ctx *c = (pcg_epoch_ctx *)vctx;
    double rn2 = 0.0, bn2 = 0.0, rz = 0.0;
    for (uint32_t t = 0u; t < c->bar.parts; t++) {
        rn2 += c->part[t].s[0];
        bn2 += c->part[t].s[1];
        rz += c->part[t].s[2];
    }
    double rn = sqrt(rn2);
    double bn = sqrt(bn2);
    c->bnorm = bn;
    c->denom = (bn > 0.0) ? bn : ((rn > 0.0) ? rn : 1.0);
    c->tol = c->rtol * c->denom + c->atol;
    c->rz_old = rz;
    c->rel_res = (bn > 0.0 || rn > 0.0) ? (rn / c->denom) : 0.0;
    if (rn <= c->tol) {
        c->converged = 1;
        c->stop = 1;
    } else if (c->plan->full_nnz == 0u || !isfinite(rz) ||
               fabs(rz) <= SOLVER_BREAKDOWN_EPS) {
        c->converged = 0;
        c->stop = 1;
    }
}

static void pcg_combine_alpha(void *vctx)
{
    pcg_epoch_ctx *c = (pcg_epoch_ctx *)vctx;
    double pq = 0.0;
    for (uint32_t t = 0u; t < c->bar.parts; t++) {
        pq += c->part[t].s[0];
    }
    if (!isfinite(pq) || pq <= SOLVER_BREAKDOWN_EPS) {
        c->stop = 1;
        c->alpha = 0.0;
        return;
    }
    double a = c->rz_old / pq;
    if (!isfinite(a)) {
        c->stop = 1;
        c->alpha = 0.0;
        return;
    }
    c->alpha = a;
}

static void pcg_combine_beta(void *vctx)
{
    pcg_epoch_ctx *c = (pcg_epoch_ctx *)vctx;
    double rz_new = 0.0, rn2 = 0.0;
    for (uint32_t t = 0u; t < c->bar.parts; t++) {
        rz_new += c->part[t].s[0];
        rn2 += c->part[t].s[1];
    }
    c->iters++;
    double rn = sqrt(rn2);
    c->rel_res = rn / c->denom;
    if (!isfinite(rn) || !isfinite(rz_new)) {
        c->stop = 1;
        c->need_true_check = 1;
        return;
    }
    // Check true residual when recursive residual reaches target.
    if (rn <= c->tol) {
        c->need_true_check = 1;
        return;
    }
    if (c->iters >= c->max_iters || fabs(c->rz_old) <= SOLVER_BREAKDOWN_EPS ||
        fabs(rz_new) <= SOLVER_BREAKDOWN_EPS) {
        c->stop = 1;
        c->need_true_check = 1;
        return;
    }
    c->beta = rz_new / c->rz_old;
    c->rz_old = rz_new;
    c->need_true_check = 0;
}

static void pcg_combine_true(void *vctx)
{
    pcg_epoch_ctx *c = (pcg_epoch_ctx *)vctx;
    double rn2 = 0.0, rz = 0.0;
    for (uint32_t t = 0u; t < c->bar.parts; t++) {
        rn2 += c->part[t].s[0];
        rz += c->part[t].s[1];
    }
    double rn = sqrt(rn2);
    c->rel_res = rn / c->denom;
    if (isfinite(rn) && rn <= c->tol) {
        c->converged = 1;
        c->stop = 1;
    } else if (c->stop || c->iters >= c->max_iters || c->resets >= 2 ||
               !isfinite(rz) || fabs(rz) <= SOLVER_BREAKDOWN_EPS) {
        c->converged = 0;
        c->stop = 1;
    } else {
        // Recursive residual drifted slightly: restart from exact true residual.
        c->resets++;
        c->rz_old = rz;
        c->need_true_check = 0;
    }
}

static void pcg_worker_range(pcg_epoch_ctx *c, uint32_t tid, uint32_t T)
{
    const bm_cpu_solver *plan = c->plan;
    const uint32_t n = plan->n;
    const uint32_t *rp = plan->row_ptr;
    const uint32_t *ci = plan->col_idx;
    const int is_f64 = (plan->desc.dtype == BM_SOLVER_F64);

    uint32_t r0, r1, v0, v1;
    if (T == 1u) {
        r0 = v0 = 0u;
        r1 = v1 = n;
    } else {
        r0 = plan->part_nnz[tid];
        r1 = plan->part_nnz[tid + 1u];
        if (plan->use_same_part) {
            v0 = r0;
            v1 = r1;
        } else {
            v0 = plan->part_vec[tid];
            v1 = plan->part_vec[tid + 1u];
        }
    }

    // Initial true residual r = b - A*x, bnorm2, rnorm2.
    double rn2_loc = 0.0, bn2_loc = 0.0, rz_loc = 0.0;
    if (is_f64) {
        const double *bv = (const double *)c->b;
        const double *xv = (const double *)c->x;
        double *rv = (double *)c->r;
        double *zv = (double *)c->z;
        double *pv = (double *)c->p;
        for (uint32_t r = r0; r < r1; r++) {
            double ax = spmv_row_f64(ci, plan->val_f64, xv, rp[r], rp[r + 1u]);
            double bi = bv[r];
            double ri = bi - ax;
            rv[r] = ri;
            rn2_loc = fma(ri, ri, rn2_loc);
            bn2_loc = fma(bi, bi, bn2_loc);
        }
        if (!plan->use_same_part && T > 1u) {
            solver_barrier_sync(&c->bar, NULL, NULL);
        }
        apply_precond_range_f64(plan, rv, zv, v0, v1, &rz_loc);
        if (v1 > v0) {
            memcpy(pv + v0, zv + v0, (size_t)(v1 - v0) * sizeof(double));
        }
    } else {
        const float *bv = (const float *)c->b;
        const float *xv = (const float *)c->x;
        float *rv = (float *)c->r;
        float *zv = (float *)c->z;
        float *pv = (float *)c->p;
        for (uint32_t r = r0; r < r1; r++) {
            double ax =
                spmv_row_f32_acc64(ci, plan->val_f32, xv, rp[r], rp[r + 1u]);
            double bi = (double)bv[r];
            double ri = bi - ax;
            rv[r] = (float)ri;
            rn2_loc = fma(ri, ri, rn2_loc);
            bn2_loc = fma(bi, bi, bn2_loc);
        }
        if (!plan->use_same_part && T > 1u) {
            solver_barrier_sync(&c->bar, NULL, NULL);
        }
        apply_precond_range_f32(plan, rv, zv, v0, v1, &rz_loc);
        if (v1 > v0) {
            memcpy(pv + v0, zv + v0, (size_t)(v1 - v0) * sizeof(float));
        }
    }

    c->part[tid].s[0] = rn2_loc;
    c->part[tid].s[1] = bn2_loc;
    c->part[tid].s[2] = rz_loc;
    solver_barrier_sync(&c->bar, pcg_combine_init, c);

    while (!c->stop) {
        // Pass 1: Fused CSR SpMV q = A * p and pq = dot(p, q).
        double pq_loc = 0.0;
        if (is_f64) {
            const double *pv = (const double *)c->p;
            double *qv = (double *)c->q;
            for (uint32_t r = r0; r < r1; r++) {
                double qr =
                    spmv_row_f64(ci, plan->val_f64, pv, rp[r], rp[r + 1u]);
                qv[r] = qr;
                pq_loc = fma(pv[r], qr, pq_loc);
            }
        } else {
            const float *pv = (const float *)c->p;
            float *qv = (float *)c->q;
            for (uint32_t r = r0; r < r1; r++) {
                double qr = spmv_row_f32_acc64(ci, plan->val_f32, pv, rp[r],
                                               rp[r + 1u]);
                qv[r] = (float)qr;
                pq_loc = fma((double)pv[r], qr, pq_loc);
            }
        }
        c->part[tid].s[0] = pq_loc;
        solver_barrier_sync(&c->bar, pcg_combine_alpha, c);
        if (c->stop) {
            // Compute exact true residual before exiting on breakdown.
            double tr2 = 0.0;
            if (is_f64) {
                const double *bv = (const double *)c->b;
                const double *xv = (const double *)c->x;
                for (uint32_t r = r0; r < r1; r++) {
                    double ri = bv[r] - spmv_row_f64(ci, plan->val_f64, xv,
                                                     rp[r], rp[r + 1u]);
                    tr2 = fma(ri, ri, tr2);
                }
            } else {
                const float *bv = (const float *)c->b;
                const float *xv = (const float *)c->x;
                for (uint32_t r = r0; r < r1; r++) {
                    double ri = (double)bv[r] -
                                spmv_row_f32_acc64(ci, plan->val_f32, xv, rp[r],
                                                   rp[r + 1u]);
                    tr2 = fma(ri, ri, tr2);
                }
            }
            c->part[tid].s[0] = tr2;
            c->part[tid].s[1] = 0.0;
            solver_barrier_sync(&c->bar, pcg_combine_true, c);
            break;
        }

        // Pass 2: 4-way fused (x, r, z, rz_new, rnorm2).
        double rz_new_loc = 0.0, rn_new_loc = 0.0;
        if (is_f64) {
            pcg_fused_pass2_f64(plan, c->alpha, (double *)c->x,
                                (const double *)c->p, (double *)c->r,
                                (const double *)c->q, (double *)c->z, v0, v1,
                                &rz_new_loc, &rn_new_loc);
        } else {
            pcg_fused_pass2_f32(plan, (float)c->alpha, (float *)c->x,
                                (const float *)c->p, (float *)c->r,
                                (const float *)c->q, (float *)c->z, v0, v1,
                                &rz_new_loc, &rn_new_loc);
        }
        c->part[tid].s[0] = rz_new_loc;
        c->part[tid].s[1] = rn_new_loc;
        solver_barrier_sync(&c->bar, pcg_combine_beta, c);

        if (c->need_true_check) {
            double tr2 = 0.0, trz = 0.0;
            if (is_f64) {
                const double *bv = (const double *)c->b;
                const double *xv = (const double *)c->x;
                double *rv = (double *)c->r;
                double *zv = (double *)c->z;
                double *pv = (double *)c->p;
                for (uint32_t r = r0; r < r1; r++) {
                    double ri = bv[r] - spmv_row_f64(ci, plan->val_f64, xv,
                                                     rp[r], rp[r + 1u]);
                    rv[r] = ri;
                    tr2 = fma(ri, ri, tr2);
                }
                if (!plan->use_same_part && T > 1u) {
                    solver_barrier_sync(&c->bar, NULL, NULL);
                }
                apply_precond_range_f64(plan, rv, zv, v0, v1, &trz);
                if (v1 > v0) {
                    memcpy(pv + v0, zv + v0,
                           (size_t)(v1 - v0) * sizeof(double));
                }
            } else {
                const float *bv = (const float *)c->b;
                const float *xv = (const float *)c->x;
                float *rv = (float *)c->r;
                float *zv = (float *)c->z;
                float *pv = (float *)c->p;
                for (uint32_t r = r0; r < r1; r++) {
                    double ri = (double)bv[r] -
                                spmv_row_f32_acc64(ci, plan->val_f32, xv, rp[r],
                                                   rp[r + 1u]);
                    rv[r] = (float)ri;
                    tr2 = fma(ri, ri, tr2);
                }
                if (!plan->use_same_part && T > 1u) {
                    solver_barrier_sync(&c->bar, NULL, NULL);
                }
                apply_precond_range_f32(plan, rv, zv, v0, v1, &trz);
                if (v1 > v0) {
                    memcpy(pv + v0, zv + v0, (size_t)(v1 - v0) * sizeof(float));
                }
            }
            c->part[tid].s[0] = tr2;
            c->part[tid].s[1] = trz;
            solver_barrier_sync(&c->bar, pcg_combine_true, c);
            continue;
        }

        // Pass 3: p = z + beta * p.
        if (is_f64) {
            const double beta = c->beta;
            const float64x2_t vb = vdupq_n_f64(beta);
            const double *zv = (const double *)c->z;
            double *pv = (double *)c->p;
            uint32_t i = v0;
            for (; i + 4u <= v1; i += 4u) {
                float64x2_t p0 =
                    vfmaq_f64(vld1q_f64(zv + i), vb, vld1q_f64(pv + i));
                float64x2_t p1 = vfmaq_f64(vld1q_f64(zv + i + 2u), vb,
                                           vld1q_f64(pv + i + 2u));
                vst1q_f64(pv + i, p0);
                vst1q_f64(pv + i + 2u, p1);
            }
            for (; i < v1; i++) {
                pv[i] = fma(beta, pv[i], zv[i]);
            }
        } else {
            const float beta = (float)c->beta;
            const float32x4_t vb = vdupq_n_f32(beta);
            const float *zv = (const float *)c->z;
            float *pv = (float *)c->p;
            uint32_t i = v0;
            for (; i + 4u <= v1; i += 4u) {
                vst1q_f32(pv + i,
                          vfmaq_f32(vld1q_f32(zv + i), vb, vld1q_f32(pv + i)));
            }
            for (; i < v1; i++) {
                pv[i] = fmaf(beta, pv[i], zv[i]);
            }
        }
        solver_barrier_sync(&c->bar, NULL, NULL);
    }
}

static void pcg_pool_entry(void *vctx, uint32_t tid)
{
    pcg_epoch_ctx *c = (pcg_epoch_ctx *)vctx;
    if (c->at_once < c->req_threads) {
        if (tid == 0u) {
            solver_barrier_init(&c->bar, 1u);
            pcg_worker_range(c, 0u, 1u);
        }
        return;
    }
    pcg_worker_range(c, tid, c->at_once);
}

static bm_status check_bx_valid(const bm_cpu_solver *plan, const void *b,
                                const void *x)
{
    if (plan == NULL || b == NULL || x == NULL) {
        return BM_ERR_ARG;
    }
    const size_t bytes = (size_t)plan->n * solver_elem_bytes(plan->desc.dtype);
    if (ptrs_overlap(b, bytes, x, bytes)) {
        return BM_ERR_ARG;
    }
    const uint32_t n = plan->n;
    if (plan->desc.dtype == BM_SOLVER_F64) {
        const uint64_t *bu = (const uint64_t *)b;
        const uint64_t *xu = (const uint64_t *)x;
        const uint64x2_t emask = vdupq_n_u64(0x7ff0000000000000ull);
        uint64x2_t bad = vdupq_n_u64(0ull);
        uint32_t i = 0u;
        for (; i + 4u <= n; i += 4u) {
            uint64x2_t b0 = vld1q_u64(bu + i);
            uint64x2_t b1 = vld1q_u64(bu + i + 2u);
            uint64x2_t x0 = vld1q_u64(xu + i);
            uint64x2_t x1 = vld1q_u64(xu + i + 2u);
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(b0, emask), emask));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(b1, emask), emask));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(x0, emask), emask));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(x1, emask), emask));
        }
        if (vmaxvq_u32(vreinterpretq_u32_u64(bad)) != 0u) {
            return BM_ERR_NONFINITE;
        }
        const double *bv = (const double *)b;
        const double *xv = (const double *)x;
        for (; i < n; i++) {
            if (!isfinite(bv[i]) || !isfinite(xv[i])) {
                return BM_ERR_NONFINITE;
            }
        }
    } else {
        const uint32_t *bu = (const uint32_t *)b;
        const uint32_t *xu = (const uint32_t *)x;
        const uint32x4_t emask = vdupq_n_u32(0x7f800000u);
        uint32x4_t bad = vdupq_n_u32(0u);
        uint32_t i = 0u;
        for (; i + 8u <= n; i += 8u) {
            uint32x4_t b0 = vld1q_u32(bu + i);
            uint32x4_t b1 = vld1q_u32(bu + i + 4u);
            uint32x4_t x0 = vld1q_u32(xu + i);
            uint32x4_t x1 = vld1q_u32(xu + i + 4u);
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(b0, emask), emask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(b1, emask), emask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(x0, emask), emask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(x1, emask), emask));
        }
        if (vmaxvq_u32(bad) != 0u) {
            return BM_ERR_NONFINITE;
        }
        const float *bv = (const float *)b;
        const float *xv = (const float *)x;
        for (; i < n; i++) {
            if (!isfinite(bv[i]) || !isfinite(xv[i])) {
                return BM_ERR_NONFINITE;
            }
        }
    }
    return BM_OK;
}

bm_status bm_cpu_solver_pcg(bm_cpu_solver *plan, const void *b, void *x,
                            const bm_solver_params *params,
                            bm_solver_info *info)
{
    bm_status st = check_bx_valid(plan, b, x);
    if (st != BM_OK) {
        return st;
    }
    resolved_params rp;
    st = resolve_params(&plan->desc, params, &rp);
    if (st != BM_OK) {
        return st;
    }

    const size_t eb = solver_elem_bytes(plan->desc.dtype);
    const size_t vec_bytes = solver_skew_stride((size_t)plan->n * eb);
    int slot = -1;
    uint8_t *scratch =
        (uint8_t *)cpu_scratch_acquire(4u * vec_bytes + SOLVER_SKEW_LEAD, &slot);
    if (scratch == NULL) {
        return BM_ERR_MEMORY;
    }
    uint8_t *base = scratch + SOLVER_SKEW_LEAD;

    pcg_epoch_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.plan = plan;
    ctx.b = b;
    ctx.x = x;
    ctx.r = base;
    ctx.z = base + vec_bytes;
    ctx.p = base + 2u * vec_bytes;
    ctx.q = base + 3u * vec_bytes;
    ctx.rtol = rp.rtol;
    ctx.atol = rp.atol;
    ctx.max_iters = rp.max_iters;

    const uint32_t T =
        (plan->threads > 1u && plan->full_nnz >= SOLVER_MIN_PARALLEL_NNZ)
            ? plan->threads
            : 1u;
    ctx.req_threads = T;
    solver_barrier_init(&ctx.bar, T);
    if (T == 1u) {
        ctx.at_once = 1u;
        pcg_worker_range(&ctx, 0u, 1u);
    } else {
        bm_sme_pool_run_report(pcg_pool_entry, &ctx, T, &ctx.at_once);
    }

    cpu_scratch_release(slot, scratch);
    if (info != NULL) {
        info->iters = ctx.iters;
        info->rel_residual = ctx.rel_res;
        info->converged = ctx.converged;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Single-Epoch Lock-Free Barrier BiCGSTAB (FP64 & FP32)
// ---------------------------------------------------------------------------

typedef struct bicg_epoch_ctx {
    const bm_cpu_solver *plan;
    const void *b;
    void *x;
    void *r;
    void *r_hat;
    void *p;
    void *p_hat;
    void *v;
    void *s;
    void *s_hat;
    void *t;
    double rtol;
    double atol;
    uint32_t max_iters;
    uint32_t req_threads;
    uint32_t at_once;

    solver_barrier bar;
    solver_partial part[BM_SME_MAX_THREADS];

    double denom;
    double tol;
    double rho_old;
    double alpha;
    double omega;
    double beta;
    double rel_res;
    uint32_t iters;
    int converged;
    int stop;
    int half_conv;
    int need_true_check;
    int resets;
} bicg_epoch_ctx;

static void bicg_combine_init(void *vctx)
{
    bicg_epoch_ctx *c = (bicg_epoch_ctx *)vctx;
    double rn2 = 0.0, bn2 = 0.0;
    for (uint32_t t = 0u; t < c->bar.parts; t++) {
        rn2 += c->part[t].s[0];
        bn2 += c->part[t].s[1];
    }
    double rn = sqrt(rn2);
    double bn = sqrt(bn2);
    c->denom = (bn > 0.0) ? bn : ((rn > 0.0) ? rn : 1.0);
    c->tol = c->rtol * c->denom + c->atol;
    c->rho_old = rn2;
    c->rel_res = (bn > 0.0 || rn > 0.0) ? (rn / c->denom) : 0.0;
    if (rn <= c->tol) {
        c->converged = 1;
        c->stop = 1;
    } else if (c->plan->full_nnz == 0u || !isfinite(rn2) ||
               rn2 <= SOLVER_BREAKDOWN_EPS) {
        c->converged = 0;
        c->stop = 1;
    }
}

static void bicg_combine_alpha(void *vctx)
{
    bicg_epoch_ctx *c = (bicg_epoch_ctx *)vctx;
    double rv = 0.0;
    for (uint32_t t = 0u; t < c->bar.parts; t++) {
        rv += c->part[t].s[0];
    }
    if (!isfinite(rv) || fabs(rv) <= SOLVER_BREAKDOWN_EPS) {
        c->stop = 1;
        c->alpha = 0.0;
        return;
    }
    double a = c->rho_old / rv;
    if (!isfinite(a)) {
        c->stop = 1;
        c->alpha = 0.0;
        return;
    }
    c->alpha = a;
}

static void bicg_combine_half(void *vctx)
{
    bicg_epoch_ctx *c = (bicg_epoch_ctx *)vctx;
    double sn2 = 0.0;
    for (uint32_t t = 0u; t < c->bar.parts; t++) {
        sn2 += c->part[t].s[0];
    }
    double sn = sqrt(sn2);
    if (!isfinite(sn)) {
        c->stop = 1;
        c->half_conv = 0;
        return;
    }
    if (sn <= c->tol) {
        c->half_conv = 1;
        c->iters++;
    } else {
        c->half_conv = 0;
    }
}

static void bicg_combine_omega(void *vctx)
{
    bicg_epoch_ctx *c = (bicg_epoch_ctx *)vctx;
    double ts = 0.0, tt = 0.0;
    for (uint32_t t = 0u; t < c->bar.parts; t++) {
        ts += c->part[t].s[0];
        tt += c->part[t].s[1];
    }
    if (!isfinite(tt) || tt <= SOLVER_BREAKDOWN_EPS) {
        c->omega = 0.0;
        c->stop = 1;
        return;
    }
    double w = ts / tt;
    if (!isfinite(w)) {
        c->omega = 0.0;
        c->stop = 1;
        return;
    }
    c->omega = w;
}

static void bicg_combine_beta(void *vctx)
{
    bicg_epoch_ctx *c = (bicg_epoch_ctx *)vctx;
    double rho_new = 0.0, rn2 = 0.0;
    for (uint32_t t = 0u; t < c->bar.parts; t++) {
        rho_new += c->part[t].s[0];
        rn2 += c->part[t].s[1];
    }
    c->iters++;
    double rn = sqrt(rn2);
    c->rel_res = rn / c->denom;
    if (!isfinite(rn) || !isfinite(rho_new)) {
        c->stop = 1;
        c->need_true_check = 1;
        return;
    }
    if (rn <= c->tol) {
        c->need_true_check = 1;
        return;
    }
    if (c->iters >= c->max_iters || fabs(c->omega) <= SOLVER_BREAKDOWN_EPS ||
        fabs(c->rho_old) <= SOLVER_BREAKDOWN_EPS ||
        fabs(rho_new) <= SOLVER_BREAKDOWN_EPS) {
        c->stop = 1;
        c->need_true_check = 1;
        return;
    }
    double b = (rho_new / c->rho_old) * (c->alpha / c->omega);
    if (!isfinite(b)) {
        c->stop = 1;
        c->need_true_check = 1;
        return;
    }
    c->beta = b;
    c->rho_old = rho_new;
    c->need_true_check = 0;
}

static void bicg_combine_true(void *vctx)
{
    bicg_epoch_ctx *c = (bicg_epoch_ctx *)vctx;
    double rn2 = 0.0;
    for (uint32_t t = 0u; t < c->bar.parts; t++) {
        rn2 += c->part[t].s[0];
    }
    double rn = sqrt(rn2);
    c->rel_res = rn / c->denom;
    if (isfinite(rn) && rn <= c->tol) {
        c->converged = 1;
        c->stop = 1;
    } else if (c->stop || c->iters >= c->max_iters || c->resets >= 2 ||
               !isfinite(rn2) || rn2 <= SOLVER_BREAKDOWN_EPS) {
        c->converged = 0;
        c->stop = 1;
    } else {
        c->resets++;
        c->rho_old = rn2;
        c->half_conv = 0;
        c->need_true_check = 0;
    }
}

static void bicg_worker_range(bicg_epoch_ctx *c, uint32_t tid, uint32_t T)
{
    const bm_cpu_solver *plan = c->plan;
    const uint32_t n = plan->n;
    const uint32_t *rp = plan->row_ptr;
    const uint32_t *ci = plan->col_idx;
    const int is_f64 = (plan->desc.dtype == BM_SOLVER_F64);

    uint32_t r0, r1, v0, v1;
    if (T == 1u) {
        r0 = v0 = 0u;
        r1 = v1 = n;
    } else {
        r0 = plan->part_nnz[tid];
        r1 = plan->part_nnz[tid + 1u];
        if (plan->use_same_part) {
            v0 = r0;
            v1 = r1;
        } else {
            v0 = plan->part_vec[tid];
            v1 = plan->part_vec[tid + 1u];
        }
    }

    // Initialize r = b - A*x, r_hat = r, p = r, p_hat = M_inv * p.
    double rn2_loc = 0.0, bn2_loc = 0.0;
    if (is_f64) {
        const double *bv = (const double *)c->b;
        const double *xv = (const double *)c->x;
        double *rv = (double *)c->r;
        double *rh = (double *)c->r_hat;
        double *pv = (double *)c->p;
        double *ph = (double *)c->p_hat;
        for (uint32_t r = r0; r < r1; r++) {
            double bi = bv[r];
            double ri = bi - spmv_row_f64(ci, plan->val_f64, xv, rp[r], rp[r + 1u]);
            rv[r] = ri;
            rh[r] = ri;
            pv[r] = ri;
            rn2_loc = fma(ri, ri, rn2_loc);
            bn2_loc = fma(bi, bi, bn2_loc);
        }
        if (!plan->use_same_part && T > 1u) {
            solver_barrier_sync(&c->bar, NULL, NULL);
        }
        apply_precond_range_f64(plan, pv, ph, v0, v1, NULL);
    } else {
        const float *bv = (const float *)c->b;
        const float *xv = (const float *)c->x;
        float *rv = (float *)c->r;
        float *rh = (float *)c->r_hat;
        float *pv = (float *)c->p;
        float *ph = (float *)c->p_hat;
        for (uint32_t r = r0; r < r1; r++) {
            double bi = (double)bv[r];
            double ri = bi - spmv_row_f32_acc64(ci, plan->val_f32, xv, rp[r],
                                                rp[r + 1u]);
            float rf = (float)ri;
            rv[r] = rf;
            rh[r] = rf;
            pv[r] = rf;
            rn2_loc = fma(ri, ri, rn2_loc);
            bn2_loc = fma(bi, bi, bn2_loc);
        }
        if (!plan->use_same_part && T > 1u) {
            solver_barrier_sync(&c->bar, NULL, NULL);
        }
        apply_precond_range_f32(plan, pv, ph, v0, v1, NULL);
    }
    c->part[tid].s[0] = rn2_loc;
    c->part[tid].s[1] = bn2_loc;
    solver_barrier_sync(&c->bar, bicg_combine_init, c);

    while (!c->stop) {
        // Pass 1: v = A * p_hat fused with rhat_v = dot(r_hat, v).
        double rv_loc = 0.0;
        if (is_f64) {
            const double *ph = (const double *)c->p_hat;
            const double *rh = (const double *)c->r_hat;
            double *vv = (double *)c->v;
            for (uint32_t r = r0; r < r1; r++) {
                double vr =
                    spmv_row_f64(ci, plan->val_f64, ph, rp[r], rp[r + 1u]);
                vv[r] = vr;
                rv_loc = fma(rh[r], vr, rv_loc);
            }
        } else {
            const float *ph = (const float *)c->p_hat;
            const float *rh = (const float *)c->r_hat;
            float *vv = (float *)c->v;
            for (uint32_t r = r0; r < r1; r++) {
                double vr = spmv_row_f32_acc64(ci, plan->val_f32, ph, rp[r],
                                               rp[r + 1u]);
                vv[r] = (float)vr;
                rv_loc = fma((double)rh[r], vr, rv_loc);
            }
        }
        c->part[tid].s[0] = rv_loc;
        solver_barrier_sync(&c->bar, bicg_combine_alpha, c);
        if (c->stop) {
            goto bicg_true_verify;
        }

        // Pass 2: Fused s = r - alpha * v, s_hat = M_inv * s, snorm2 = dot(s,s).
        double sn2_loc = 0.0;
        if (is_f64) {
            const double alpha = c->alpha;
            const float64x2_t va = vdupq_n_f64(alpha);
            const double *rv = (const double *)c->r;
            const double *vv = (const double *)c->v;
            double *sv = (double *)c->s;
            double *sh = (double *)c->s_hat;
            float64x2_t a0 = vdupq_n_f64(0.0);
            float64x2_t a1 = vdupq_n_f64(0.0);
            if (plan->desc.precond == BM_SOLVER_PRECOND_NONE) {
                uint32_t i = v0;
                for (; i + 4u <= v1; i += 4u) {
                    float64x2_t s0 =
                        vfmsq_f64(vld1q_f64(rv + i), va, vld1q_f64(vv + i));
                    float64x2_t s1 = vfmsq_f64(vld1q_f64(rv + i + 2u), va,
                                               vld1q_f64(vv + i + 2u));
                    vst1q_f64(sv + i, s0);
                    vst1q_f64(sv + i + 2u, s1);
                    vst1q_f64(sh + i, s0);
                    vst1q_f64(sh + i + 2u, s1);
                    a0 = vfmaq_f64(a0, s0, s0);
                    a1 = vfmaq_f64(a1, s1, s1);
                }
                sn2_loc = vaddvq_f64(vaddq_f64(a0, a1));
                for (; i < v1; i++) {
                    double si = fma(-alpha, vv[i], rv[i]);
                    sv[i] = si;
                    sh[i] = si;
                    sn2_loc = fma(si, si, sn2_loc);
                }
            } else if (plan->eff_block_size == 1u) {
                const double *m = plan->m_inv_f64;
                uint32_t i = v0;
                for (; i + 4u <= v1; i += 4u) {
                    float64x2_t s0 =
                        vfmsq_f64(vld1q_f64(rv + i), va, vld1q_f64(vv + i));
                    float64x2_t s1 = vfmsq_f64(vld1q_f64(rv + i + 2u), va,
                                               vld1q_f64(vv + i + 2u));
                    vst1q_f64(sv + i, s0);
                    vst1q_f64(sv + i + 2u, s1);
                    vst1q_f64(sh + i, vmulq_f64(vld1q_f64(m + i), s0));
                    vst1q_f64(sh + i + 2u,
                              vmulq_f64(vld1q_f64(m + i + 2u), s1));
                    a0 = vfmaq_f64(a0, s0, s0);
                    a1 = vfmaq_f64(a1, s1, s1);
                }
                sn2_loc = vaddvq_f64(vaddq_f64(a0, a1));
                for (; i < v1; i++) {
                    double si = fma(-alpha, vv[i], rv[i]);
                    sv[i] = si;
                    sh[i] = m[i] * si;
                    sn2_loc = fma(si, si, sn2_loc);
                }
            } else {
                for (uint32_t i = v0; i < v1; i++) {
                    double si = fma(-alpha, vv[i], rv[i]);
                    sv[i] = si;
                    sn2_loc = fma(si, si, sn2_loc);
                }
                apply_precond_range_f64(plan, sv, sh, v0, v1, NULL);
            }
        } else {
            const float alpha = (float)c->alpha;
            const float32x4_t va = vdupq_n_f32(alpha);
            const float *rv = (const float *)c->r;
            const float *vv = (const float *)c->v;
            float *sv = (float *)c->s;
            float *sh = (float *)c->s_hat;
            float64x2_t a0 = vdupq_n_f64(0.0);
            float64x2_t a1 = vdupq_n_f64(0.0);
            if (plan->desc.precond == BM_SOLVER_PRECOND_NONE) {
                uint32_t i = v0;
                for (; i + 4u <= v1; i += 4u) {
                    float32x4_t sv4 =
                        vfmsq_f32(vld1q_f32(rv + i), va, vld1q_f32(vv + i));
                    vst1q_f32(sv + i, sv4);
                    vst1q_f32(sh + i, sv4);
                    float64x2_t d0 = vcvt_f64_f32(vget_low_f32(sv4));
                    float64x2_t d1 = vcvt_high_f64_f32(sv4);
                    a0 = vfmaq_f64(a0, d0, d0);
                    a1 = vfmaq_f64(a1, d1, d1);
                }
                sn2_loc = vaddvq_f64(vaddq_f64(a0, a1));
                for (; i < v1; i++) {
                    float si = fmaf(-alpha, vv[i], rv[i]);
                    sv[i] = si;
                    sh[i] = si;
                    sn2_loc = fma((double)si, (double)si, sn2_loc);
                }
            } else if (plan->eff_block_size == 1u) {
                const float *m = plan->m_inv_f32;
                uint32_t i = v0;
                for (; i + 4u <= v1; i += 4u) {
                    float32x4_t sv4 =
                        vfmsq_f32(vld1q_f32(rv + i), va, vld1q_f32(vv + i));
                    vst1q_f32(sv + i, sv4);
                    vst1q_f32(sh + i, vmulq_f32(vld1q_f32(m + i), sv4));
                    float64x2_t d0 = vcvt_f64_f32(vget_low_f32(sv4));
                    float64x2_t d1 = vcvt_high_f64_f32(sv4);
                    a0 = vfmaq_f64(a0, d0, d0);
                    a1 = vfmaq_f64(a1, d1, d1);
                }
                sn2_loc = vaddvq_f64(vaddq_f64(a0, a1));
                for (; i < v1; i++) {
                    float si = fmaf(-alpha, vv[i], rv[i]);
                    sv[i] = si;
                    sh[i] = m[i] * si;
                    sn2_loc = fma((double)si, (double)si, sn2_loc);
                }
            } else {
                for (uint32_t i = v0; i < v1; i++) {
                    float si = fmaf(-alpha, vv[i], rv[i]);
                    sv[i] = si;
                    sn2_loc = fma((double)si, (double)si, sn2_loc);
                }
                apply_precond_range_f32(plan, sv, sh, v0, v1, NULL);
            }
        }
        c->part[tid].s[0] = sn2_loc;
        solver_barrier_sync(&c->bar, bicg_combine_half, c);
        if (c->stop) {
            goto bicg_true_verify;
        }
        if (c->half_conv) {
            if (is_f64) {
                const double alpha = c->alpha;
                double *xv = (double *)c->x;
                const double *ph = (const double *)c->p_hat;
                for (uint32_t i = v0; i < v1; i++) {
                    xv[i] = fma(alpha, ph[i], xv[i]);
                }
            } else {
                const float alpha = (float)c->alpha;
                float *xv = (float *)c->x;
                const float *ph = (const float *)c->p_hat;
                for (uint32_t i = v0; i < v1; i++) {
                    xv[i] = fmaf(alpha, ph[i], xv[i]);
                }
            }
            solver_barrier_sync(&c->bar, NULL, NULL);
            goto bicg_true_verify;
        }

        // Pass 3: Fused SpMV t = A * s_hat + ts = dot(t, s), tt = dot(t, t).
        double ts_loc = 0.0, tt_loc = 0.0;
        if (is_f64) {
            const double *sh = (const double *)c->s_hat;
            const double *sv = (const double *)c->s;
            double *tv = (double *)c->t;
            for (uint32_t r = r0; r < r1; r++) {
                double tr =
                    spmv_row_f64(ci, plan->val_f64, sh, rp[r], rp[r + 1u]);
                tv[r] = tr;
                ts_loc = fma(tr, sv[r], ts_loc);
                tt_loc = fma(tr, tr, tt_loc);
            }
        } else {
            const float *sh = (const float *)c->s_hat;
            const float *sv = (const float *)c->s;
            float *tv = (float *)c->t;
            for (uint32_t r = r0; r < r1; r++) {
                double tr = spmv_row_f32_acc64(ci, plan->val_f32, sh, rp[r],
                                               rp[r + 1u]);
                tv[r] = (float)tr;
                ts_loc = fma(tr, (double)sv[r], ts_loc);
                tt_loc = fma(tr, tr, tt_loc);
            }
        }
        c->part[tid].s[0] = ts_loc;
        c->part[tid].s[1] = tt_loc;
        solver_barrier_sync(&c->bar, bicg_combine_omega, c);
        if (c->stop) {
            goto bicg_true_verify;
        }

        // Pass 4: Fused x += alpha*p_hat + omega*s_hat, r = s - omega*t,
        // rho_new = dot(r_hat, r), rnorm2 = dot(r, r).
        double rho_loc = 0.0, rn_loc = 0.0;
        if (is_f64) {
            const double alpha = c->alpha;
            const double omega = c->omega;
            const float64x2_t va = vdupq_n_f64(alpha);
            const float64x2_t vw = vdupq_n_f64(omega);
            double *xv = (double *)c->x;
            double *rv = (double *)c->r;
            const double *ph = (const double *)c->p_hat;
            const double *sh = (const double *)c->s_hat;
            const double *sv = (const double *)c->s;
            const double *tv = (const double *)c->t;
            const double *rh = (const double *)c->r_hat;
            float64x2_t ar0 = vdupq_n_f64(0.0), ar1 = vdupq_n_f64(0.0);
            float64x2_t an0 = vdupq_n_f64(0.0), an1 = vdupq_n_f64(0.0);
            uint32_t i = v0;
            for (; i + 4u <= v1; i += 4u) {
                float64x2_t x0 = vfmaq_f64(vld1q_f64(xv + i), va,
                                           vld1q_f64(ph + i));
                float64x2_t x1 = vfmaq_f64(vld1q_f64(xv + i + 2u), va,
                                           vld1q_f64(ph + i + 2u));
                x0 = vfmaq_f64(x0, vw, vld1q_f64(sh + i));
                x1 = vfmaq_f64(x1, vw, vld1q_f64(sh + i + 2u));
                float64x2_t r0v =
                    vfmsq_f64(vld1q_f64(sv + i), vw, vld1q_f64(tv + i));
                float64x2_t r1v = vfmsq_f64(vld1q_f64(sv + i + 2u), vw,
                                            vld1q_f64(tv + i + 2u));
                vst1q_f64(xv + i, x0);
                vst1q_f64(xv + i + 2u, x1);
                vst1q_f64(rv + i, r0v);
                vst1q_f64(rv + i + 2u, r1v);
                ar0 = vfmaq_f64(ar0, vld1q_f64(rh + i), r0v);
                ar1 = vfmaq_f64(ar1, vld1q_f64(rh + i + 2u), r1v);
                an0 = vfmaq_f64(an0, r0v, r0v);
                an1 = vfmaq_f64(an1, r1v, r1v);
            }
            rho_loc = vaddvq_f64(vaddq_f64(ar0, ar1));
            rn_loc = vaddvq_f64(vaddq_f64(an0, an1));
            for (; i < v1; i++) {
                xv[i] = fma(omega, sh[i], fma(alpha, ph[i], xv[i]));
                double ri = fma(-omega, tv[i], sv[i]);
                rv[i] = ri;
                rho_loc = fma(rh[i], ri, rho_loc);
                rn_loc = fma(ri, ri, rn_loc);
            }
        } else {
            const float alpha = (float)c->alpha;
            const float omega = (float)c->omega;
            const float32x4_t va = vdupq_n_f32(alpha);
            const float32x4_t vw = vdupq_n_f32(omega);
            float *xv = (float *)c->x;
            float *rv = (float *)c->r;
            const float *ph = (const float *)c->p_hat;
            const float *sh = (const float *)c->s_hat;
            const float *sv = (const float *)c->s;
            const float *tv = (const float *)c->t;
            const float *rh = (const float *)c->r_hat;
            float64x2_t ar0 = vdupq_n_f64(0.0), ar1 = vdupq_n_f64(0.0);
            float64x2_t an0 = vdupq_n_f64(0.0), an1 = vdupq_n_f64(0.0);
            uint32_t i = v0;
            for (; i + 4u <= v1; i += 4u) {
                float32x4_t xv4 = vfmaq_f32(
                    vfmaq_f32(vld1q_f32(xv + i), va, vld1q_f32(ph + i)), vw,
                    vld1q_f32(sh + i));
                float32x4_t rv4 =
                    vfmsq_f32(vld1q_f32(sv + i), vw, vld1q_f32(tv + i));
                vst1q_f32(xv + i, xv4);
                vst1q_f32(rv + i, rv4);
                float32x4_t rh4 = vld1q_f32(rh + i);
                float64x2_t rlo = vcvt_f64_f32(vget_low_f32(rv4));
                float64x2_t rhi = vcvt_high_f64_f32(rv4);
                ar0 = vfmaq_f64(ar0, vcvt_f64_f32(vget_low_f32(rh4)), rlo);
                ar1 = vfmaq_f64(ar1, vcvt_high_f64_f32(rh4), rhi);
                an0 = vfmaq_f64(an0, rlo, rlo);
                an1 = vfmaq_f64(an1, rhi, rhi);
            }
            rho_loc = vaddvq_f64(vaddq_f64(ar0, ar1));
            rn_loc = vaddvq_f64(vaddq_f64(an0, an1));
            for (; i < v1; i++) {
                xv[i] = fmaf(omega, sh[i], fmaf(alpha, ph[i], xv[i]));
                float ri = fmaf(-omega, tv[i], sv[i]);
                rv[i] = ri;
                rho_loc = fma((double)rh[i], (double)ri, rho_loc);
                rn_loc = fma((double)ri, (double)ri, rn_loc);
            }
        }
        c->part[tid].s[0] = rho_loc;
        c->part[tid].s[1] = rn_loc;
        solver_barrier_sync(&c->bar, bicg_combine_beta, c);

        if (c->need_true_check) {
        bicg_true_verify:;
            double tr2 = 0.0;
            if (is_f64) {
                const double *bv = (const double *)c->b;
                const double *xv = (const double *)c->x;
                double *rv = (double *)c->r;
                double *rh = (double *)c->r_hat;
                double *pv = (double *)c->p;
                double *ph = (double *)c->p_hat;
                for (uint32_t r = r0; r < r1; r++) {
                    double ri = bv[r] - spmv_row_f64(ci, plan->val_f64, xv,
                                                     rp[r], rp[r + 1u]);
                    rv[r] = ri;
                    rh[r] = ri;
                    pv[r] = ri;
                    tr2 = fma(ri, ri, tr2);
                }
                if (!plan->use_same_part && T > 1u) {
                    solver_barrier_sync(&c->bar, NULL, NULL);
                }
                apply_precond_range_f64(plan, pv, ph, v0, v1, NULL);
            } else {
                const float *bv = (const float *)c->b;
                const float *xv = (const float *)c->x;
                float *rv = (float *)c->r;
                float *rh = (float *)c->r_hat;
                float *pv = (float *)c->p;
                float *ph = (float *)c->p_hat;
                for (uint32_t r = r0; r < r1; r++) {
                    double ri = (double)bv[r] -
                                spmv_row_f32_acc64(ci, plan->val_f32, xv, rp[r],
                                                   rp[r + 1u]);
                    float rf = (float)ri;
                    rv[r] = rf;
                    rh[r] = rf;
                    pv[r] = rf;
                    tr2 = fma(ri, ri, tr2);
                }
                if (!plan->use_same_part && T > 1u) {
                    solver_barrier_sync(&c->bar, NULL, NULL);
                }
                apply_precond_range_f32(plan, pv, ph, v0, v1, NULL);
            }
            c->part[tid].s[0] = tr2;
            solver_barrier_sync(&c->bar, bicg_combine_true, c);
            continue;
        }

        // Pass 5: Fused p = r + beta * (p - omega * v), p_hat = M_inv * p.
        if (is_f64) {
            const double beta = c->beta;
            const double omega = c->omega;
            const float64x2_t vb = vdupq_n_f64(beta);
            const float64x2_t vw = vdupq_n_f64(omega);
            const double *rv = (const double *)c->r;
            const double *vv = (const double *)c->v;
            double *pv = (double *)c->p;
            double *ph = (double *)c->p_hat;
            if (plan->desc.precond == BM_SOLVER_PRECOND_NONE) {
                uint32_t i = v0;
                for (; i + 4u <= v1; i += 4u) {
                    float64x2_t p0 = vfmaq_f64(
                        vld1q_f64(rv + i), vb,
                        vfmsq_f64(vld1q_f64(pv + i), vw, vld1q_f64(vv + i)));
                    float64x2_t p1 = vfmaq_f64(
                        vld1q_f64(rv + i + 2u), vb,
                        vfmsq_f64(vld1q_f64(pv + i + 2u), vw,
                                  vld1q_f64(vv + i + 2u)));
                    vst1q_f64(pv + i, p0);
                    vst1q_f64(pv + i + 2u, p1);
                    vst1q_f64(ph + i, p0);
                    vst1q_f64(ph + i + 2u, p1);
                }
                for (; i < v1; i++) {
                    double pi = fma(beta, fma(-omega, vv[i], pv[i]), rv[i]);
                    pv[i] = pi;
                    ph[i] = pi;
                }
            } else if (plan->eff_block_size == 1u) {
                const double *m = plan->m_inv_f64;
                uint32_t i = v0;
                for (; i + 4u <= v1; i += 4u) {
                    float64x2_t p0 = vfmaq_f64(
                        vld1q_f64(rv + i), vb,
                        vfmsq_f64(vld1q_f64(pv + i), vw, vld1q_f64(vv + i)));
                    float64x2_t p1 = vfmaq_f64(
                        vld1q_f64(rv + i + 2u), vb,
                        vfmsq_f64(vld1q_f64(pv + i + 2u), vw,
                                  vld1q_f64(vv + i + 2u)));
                    vst1q_f64(pv + i, p0);
                    vst1q_f64(pv + i + 2u, p1);
                    vst1q_f64(ph + i, vmulq_f64(vld1q_f64(m + i), p0));
                    vst1q_f64(ph + i + 2u,
                              vmulq_f64(vld1q_f64(m + i + 2u), p1));
                }
                for (; i < v1; i++) {
                    double pi = fma(beta, fma(-omega, vv[i], pv[i]), rv[i]);
                    pv[i] = pi;
                    ph[i] = m[i] * pi;
                }
            } else {
                for (uint32_t i = v0; i < v1; i++) {
                    pv[i] = fma(beta, fma(-omega, vv[i], pv[i]), rv[i]);
                }
                apply_precond_range_f64(plan, pv, ph, v0, v1, NULL);
            }
        } else {
            const float beta = (float)c->beta;
            const float omega = (float)c->omega;
            const float32x4_t vb = vdupq_n_f32(beta);
            const float32x4_t vw = vdupq_n_f32(omega);
            const float *rv = (const float *)c->r;
            const float *vv = (const float *)c->v;
            float *pv = (float *)c->p;
            float *ph = (float *)c->p_hat;
            if (plan->desc.precond == BM_SOLVER_PRECOND_NONE) {
                uint32_t i = v0;
                for (; i + 4u <= v1; i += 4u) {
                    float32x4_t pv4 = vfmaq_f32(
                        vld1q_f32(rv + i), vb,
                        vfmsq_f32(vld1q_f32(pv + i), vw, vld1q_f32(vv + i)));
                    vst1q_f32(pv + i, pv4);
                    vst1q_f32(ph + i, pv4);
                }
                for (; i < v1; i++) {
                    float pi = fmaf(beta, fmaf(-omega, vv[i], pv[i]), rv[i]);
                    pv[i] = pi;
                    ph[i] = pi;
                }
            } else if (plan->eff_block_size == 1u) {
                const float *m = plan->m_inv_f32;
                uint32_t i = v0;
                for (; i + 4u <= v1; i += 4u) {
                    float32x4_t pv4 = vfmaq_f32(
                        vld1q_f32(rv + i), vb,
                        vfmsq_f32(vld1q_f32(pv + i), vw, vld1q_f32(vv + i)));
                    vst1q_f32(pv + i, pv4);
                    vst1q_f32(ph + i, vmulq_f32(vld1q_f32(m + i), pv4));
                }
                for (; i < v1; i++) {
                    float pi = fmaf(beta, fmaf(-omega, vv[i], pv[i]), rv[i]);
                    pv[i] = pi;
                    ph[i] = m[i] * pi;
                }
            } else {
                for (uint32_t i = v0; i < v1; i++) {
                    pv[i] = fmaf(beta, fmaf(-omega, vv[i], pv[i]), rv[i]);
                }
                apply_precond_range_f32(plan, pv, ph, v0, v1, NULL);
            }
        }
        solver_barrier_sync(&c->bar, NULL, NULL);
    }
}

static void bicg_pool_entry(void *vctx, uint32_t tid)
{
    bicg_epoch_ctx *c = (bicg_epoch_ctx *)vctx;
    if (c->at_once < c->req_threads) {
        if (tid == 0u) {
            solver_barrier_init(&c->bar, 1u);
            bicg_worker_range(c, 0u, 1u);
        }
        return;
    }
    bicg_worker_range(c, tid, c->at_once);
}

bm_status bm_cpu_solver_bicgstab(bm_cpu_solver *plan, const void *b, void *x,
                                 const bm_solver_params *params,
                                 bm_solver_info *info)
{
    bm_status st = check_bx_valid(plan, b, x);
    if (st != BM_OK) {
        return st;
    }
    resolved_params rp;
    st = resolve_params(&plan->desc, params, &rp);
    if (st != BM_OK) {
        return st;
    }

    const size_t eb = solver_elem_bytes(plan->desc.dtype);
    const size_t vec_bytes = solver_skew_stride((size_t)plan->n * eb);
    int slot = -1;
    uint8_t *scratch =
        (uint8_t *)cpu_scratch_acquire(8u * vec_bytes + SOLVER_SKEW_LEAD, &slot);
    if (scratch == NULL) {
        return BM_ERR_MEMORY;
    }
    uint8_t *base = scratch + SOLVER_SKEW_LEAD;

    bicg_epoch_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.plan = plan;
    ctx.b = b;
    ctx.x = x;
    ctx.r = base;
    ctx.r_hat = base + vec_bytes;
    ctx.p = base + 2u * vec_bytes;
    ctx.p_hat = base + 3u * vec_bytes;
    ctx.v = base + 4u * vec_bytes;
    ctx.s = base + 5u * vec_bytes;
    ctx.s_hat = base + 6u * vec_bytes;
    ctx.t = base + 7u * vec_bytes;
    ctx.rtol = rp.rtol;
    ctx.atol = rp.atol;
    ctx.max_iters = rp.max_iters;

    const uint32_t T =
        (plan->threads > 1u && plan->full_nnz >= SOLVER_MIN_PARALLEL_NNZ)
            ? plan->threads
            : 1u;
    ctx.req_threads = T;
    solver_barrier_init(&ctx.bar, T);
    if (T == 1u) {
        ctx.at_once = 1u;
        bicg_worker_range(&ctx, 0u, 1u);
    } else {
        bm_sme_pool_run_report(bicg_pool_entry, &ctx, T, &ctx.at_once);
    }

    cpu_scratch_release(slot, scratch);
    if (info != NULL) {
        info->iters = ctx.iters;
        info->rel_residual = ctx.rel_res;
        info->converged = ctx.converged;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Single-Epoch Lock-Free Barrier Restarted GMRES(m) with CGS2 Reorth
// ---------------------------------------------------------------------------

typedef struct gmres_epoch_ctx {
    const bm_cpu_solver *plan;
    const void *b;
    void *x;
    void *V; // [m + 1, n_stride]
    void *w;
    void *z;
    void *u;
    size_t v_stride; // elements per basis vector (128B aligned)

    double rtol;
    double atol;
    uint32_t max_iters;
    uint32_t m;
    uint32_t req_threads;
    uint32_t at_once;

    solver_barrier bar;
    // Per-thread partial dot buffer: [T, m + 1]
    double *part_dots;
    solver_partial part_s[BM_SME_MAX_THREADS];

    // Small Hessenberg / Givens workspace in exact double (m <= 256).
    double H[(BM_SOLVER_MAX_RESTART + 1u) * BM_SOLVER_MAX_RESTART];
    double cs[BM_SOLVER_MAX_RESTART];
    double sn[BM_SOLVER_MAX_RESTART];
    double g[BM_SOLVER_MAX_RESTART + 1u];
    double y[BM_SOLVER_MAX_RESTART];
    double h_tmp[BM_SOLVER_MAX_RESTART + 1u];

    double denom;
    double tol;
    double beta0;
    double inv_h_next;
    double rel_res;
    uint32_t iters;
    uint32_t cur_j;
    uint32_t cycle_k;
    int first_cycle;
    int cycle_done;
    int converged;
    int stop;
} gmres_epoch_ctx;

static void gmres_combine_cycle_init(void *vctx)
{
    gmres_epoch_ctx *c = (gmres_epoch_ctx *)vctx;
    double rn2 = 0.0, bn2 = 0.0;
    for (uint32_t t = 0u; t < c->bar.parts; t++) {
        rn2 += c->part_s[t].s[0];
        bn2 += c->part_s[t].s[1];
    }
    double rn = sqrt(rn2);
    if (c->first_cycle) {
        double bn = sqrt(bn2);
        c->denom = (bn > 0.0) ? bn : ((rn > 0.0) ? rn : 1.0);
        c->tol = c->rtol * c->denom + c->atol;
        c->first_cycle = 0;
    }
    c->beta0 = rn;
    c->rel_res = (c->denom > 0.0) ? (rn / c->denom) : 0.0;
    c->cycle_k = 0u;
    c->cycle_done = 0;
    if (!isfinite(rn) || rn <= c->tol) {
        c->converged = isfinite(rn) && (rn <= c->tol);
        c->stop = 1;
        return;
    }
    if (c->iters >= c->max_iters || c->plan->full_nnz == 0u ||
        rn <= SOLVER_BREAKDOWN_EPS) {
        c->converged = 0;
        c->stop = 1;
        return;
    }
    c->inv_h_next = 1.0 / rn;
    c->g[0] = rn;
    for (uint32_t i = 1u; i <= c->m; i++) {
        c->g[i] = 0.0;
    }
}

static void gmres_combine_cgs1(void *vctx)
{
    gmres_epoch_ctx *c = (gmres_epoch_ctx *)vctx;
    const uint32_t j = c->cur_j;
    const uint32_t stride = c->m + 1u;
    for (uint32_t k = 0u; k <= j; k++) {
        double sum = 0.0;
        for (uint32_t t = 0u; t < c->bar.parts; t++) {
            sum += c->part_dots[(size_t)t * stride + k];
        }
        c->h_tmp[k] = sum;
        c->H[k * c->m + j] = sum;
    }
}

static void gmres_combine_cgs2(void *vctx)
{
    gmres_epoch_ctx *c = (gmres_epoch_ctx *)vctx;
    const uint32_t j = c->cur_j;
    const uint32_t stride = c->m + 1u;
    for (uint32_t k = 0u; k <= j; k++) {
        double sum = 0.0;
        for (uint32_t t = 0u; t < c->bar.parts; t++) {
            sum += c->part_dots[(size_t)t * stride + k];
        }
        c->h_tmp[k] = sum;
        c->H[k * c->m + j] += sum;
    }
}

static void gmres_combine_givens(void *vctx)
{
    gmres_epoch_ctx *c = (gmres_epoch_ctx *)vctx;
    const uint32_t j = c->cur_j;
    double wn2 = 0.0;
    for (uint32_t t = 0u; t < c->bar.parts; t++) {
        wn2 += c->part_s[t].s[0];
    }
    double hj1 = sqrt(wn2);
    c->H[(j + 1u) * c->m + j] = hj1;
    c->inv_h_next = (hj1 > SOLVER_BREAKDOWN_EPS) ? (1.0 / hj1) : 0.0;

    // Apply prior Givens rotations 0 .. j-1 to column j of H.
    for (uint32_t k = 0u; k < j; k++) {
        double h0 = c->H[k * c->m + j];
        double h1 = c->H[(k + 1u) * c->m + j];
        c->H[k * c->m + j] = c->cs[k] * h0 + c->sn[k] * h1;
        c->H[(k + 1u) * c->m + j] = -c->sn[k] * h0 + c->cs[k] * h1;
    }

    // Compute new Givens rotation eliminating H[j+1, j].
    double a = c->H[j * c->m + j];
    double b = c->H[(j + 1u) * c->m + j];
    double r = hypot(a, b);
    double cs = 1.0, sn = 0.0;
    if (r > SOLVER_BREAKDOWN_EPS) {
        cs = a / r;
        sn = b / r;
    }
    c->cs[j] = cs;
    c->sn[j] = sn;
    c->H[j * c->m + j] = r;
    c->H[(j + 1u) * c->m + j] = 0.0;

    double gj = c->g[j];
    c->g[j] = cs * gj;
    c->g[j + 1u] = -sn * gj;

    c->iters++;
    c->cycle_k = j + 1u;

    double est_res = fabs(c->g[j + 1u]);
    if (!isfinite(est_res) || est_res <= c->tol ||
        hj1 <= SOLVER_BREAKDOWN_EPS || c->iters >= c->max_iters ||
        c->cycle_k >= c->m) {
        c->cycle_done = 1;
        // Back-substitute upper triangular H[0..k-1, 0..k-1] * y = g[0..k-1].
        uint32_t k = c->cycle_k;
        for (int row = (int)k - 1; row >= 0; row--) {
            double rhs = c->g[row];
            for (uint32_t col = (uint32_t)row + 1u; col < k; col++) {
                rhs -= c->H[(size_t)row * c->m + col] * c->y[col];
            }
            double d = c->H[(size_t)row * c->m + (uint32_t)row];
            c->y[row] = (fabs(d) > SOLVER_BREAKDOWN_EPS) ? (rhs / d) : 0.0;
        }
    }
}

static void gmres_dots_range_f64(const double *V, size_t v_stride,
                                 const double *w, uint32_t j, uint32_t v0,
                                 uint32_t v1, double *dst)
{
    uint32_t k = 0u;
    for (; k + 4u <= j + 1u; k += 4u) {
        const double *V0 = V + (size_t)(k + 0u) * v_stride;
        const double *V1 = V + (size_t)(k + 1u) * v_stride;
        const double *V2 = V + (size_t)(k + 2u) * v_stride;
        const double *V3 = V + (size_t)(k + 3u) * v_stride;
        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
        uint32_t i = v0;
        for (; i + 2u <= v1; i += 2u) {
            float64x2_t wi = vld1q_f64(w + i);
            a0 = vfmaq_f64(a0, vld1q_f64(V0 + i), wi);
            a1 = vfmaq_f64(a1, vld1q_f64(V1 + i), wi);
            a2 = vfmaq_f64(a2, vld1q_f64(V2 + i), wi);
            a3 = vfmaq_f64(a3, vld1q_f64(V3 + i), wi);
        }
        double s0 = vaddvq_f64(a0), s1 = vaddvq_f64(a1);
        double s2 = vaddvq_f64(a2), s3 = vaddvq_f64(a3);
        for (; i < v1; i++) {
            double wi = w[i];
            s0 = fma(V0[i], wi, s0);
            s1 = fma(V1[i], wi, s1);
            s2 = fma(V2[i], wi, s2);
            s3 = fma(V3[i], wi, s3);
        }
        dst[k + 0u] = s0;
        dst[k + 1u] = s1;
        dst[k + 2u] = s2;
        dst[k + 3u] = s3;
    }
    for (; k <= j; k++) {
        const double *Vk = V + (size_t)k * v_stride;
        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        uint32_t i = v0;
        for (; i + 4u <= v1; i += 4u) {
            a0 = vfmaq_f64(a0, vld1q_f64(Vk + i), vld1q_f64(w + i));
            a1 = vfmaq_f64(a1, vld1q_f64(Vk + i + 2u), vld1q_f64(w + i + 2u));
        }
        double s = vaddvq_f64(vaddq_f64(a0, a1));
        for (; i < v1; i++) {
            s = fma(Vk[i], w[i], s);
        }
        dst[k] = s;
    }
}

static void gmres_dots_range_f32(const float *V, size_t v_stride,
                                 const float *w, uint32_t j, uint32_t v0,
                                 uint32_t v1, double *dst)
{
    uint32_t k = 0u;
    for (; k + 4u <= j + 1u; k += 4u) {
        const float *V0 = V + (size_t)(k + 0u) * v_stride;
        const float *V1 = V + (size_t)(k + 1u) * v_stride;
        const float *V2 = V + (size_t)(k + 2u) * v_stride;
        const float *V3 = V + (size_t)(k + 3u) * v_stride;
        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
        uint32_t i = v0;
        for (; i + 4u <= v1; i += 4u) {
            float32x4_t wi = vld1q_f32(w + i);
            float64x2_t wlo = vcvt_f64_f32(vget_low_f32(wi));
            float64x2_t whi = vcvt_high_f64_f32(wi);
            float32x4_t u0 = vld1q_f32(V0 + i);
            float32x4_t u1 = vld1q_f32(V1 + i);
            float32x4_t u2 = vld1q_f32(V2 + i);
            float32x4_t u3 = vld1q_f32(V3 + i);
            a0 = vfmaq_f64(vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(u0)), wlo),
                           vcvt_high_f64_f32(u0), whi);
            a1 = vfmaq_f64(vfmaq_f64(a1, vcvt_f64_f32(vget_low_f32(u1)), wlo),
                           vcvt_high_f64_f32(u1), whi);
            a2 = vfmaq_f64(vfmaq_f64(a2, vcvt_f64_f32(vget_low_f32(u2)), wlo),
                           vcvt_high_f64_f32(u2), whi);
            a3 = vfmaq_f64(vfmaq_f64(a3, vcvt_f64_f32(vget_low_f32(u3)), wlo),
                           vcvt_high_f64_f32(u3), whi);
        }
        double s0 = vaddvq_f64(a0), s1 = vaddvq_f64(a1);
        double s2 = vaddvq_f64(a2), s3 = vaddvq_f64(a3);
        for (; i < v1; i++) {
            double wi = (double)w[i];
            s0 = fma((double)V0[i], wi, s0);
            s1 = fma((double)V1[i], wi, s1);
            s2 = fma((double)V2[i], wi, s2);
            s3 = fma((double)V3[i], wi, s3);
        }
        dst[k + 0u] = s0;
        dst[k + 1u] = s1;
        dst[k + 2u] = s2;
        dst[k + 3u] = s3;
    }
    for (; k <= j; k++) {
        const float *Vk = V + (size_t)k * v_stride;
        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        uint32_t i = v0;
        for (; i + 4u <= v1; i += 4u) {
            float32x4_t wi = vld1q_f32(w + i);
            float32x4_t vk = vld1q_f32(Vk + i);
            a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(vk)),
                           vcvt_f64_f32(vget_low_f32(wi)));
            a1 = vfmaq_f64(a1, vcvt_high_f64_f32(vk), vcvt_high_f64_f32(wi));
        }
        double s = vaddvq_f64(vaddq_f64(a0, a1));
        for (; i < v1; i++) {
            s = fma((double)Vk[i], (double)w[i], s);
        }
        dst[k] = s;
    }
}

static double gmres_axpy_norm_f64(const double *V, size_t v_stride,
                                  const double *h, double *w, uint32_t j,
                                  uint32_t v0, uint32_t v1, int want_norm)
{
    uint32_t k = 0u;
    for (; k + 4u <= j + 1u; k += 4u) {
        const double *V0 = V + (size_t)(k + 0u) * v_stride;
        const double *V1 = V + (size_t)(k + 1u) * v_stride;
        const double *V2 = V + (size_t)(k + 2u) * v_stride;
        const double *V3 = V + (size_t)(k + 3u) * v_stride;
        const float64x2_t h0 = vdupq_n_f64(h[k + 0u]);
        const float64x2_t h1 = vdupq_n_f64(h[k + 1u]);
        const float64x2_t h2 = vdupq_n_f64(h[k + 2u]);
        const float64x2_t h3 = vdupq_n_f64(h[k + 3u]);
        uint32_t i = v0;
        for (; i + 2u <= v1; i += 2u) {
            float64x2_t wi = vld1q_f64(w + i);
            wi = vfmsq_f64(wi, h0, vld1q_f64(V0 + i));
            wi = vfmsq_f64(wi, h1, vld1q_f64(V1 + i));
            wi = vfmsq_f64(wi, h2, vld1q_f64(V2 + i));
            wi = vfmsq_f64(wi, h3, vld1q_f64(V3 + i));
            vst1q_f64(w + i, wi);
        }
        for (; i < v1; i++) {
            double wi = w[i];
            wi = fma(-h[k + 0u], V0[i], wi);
            wi = fma(-h[k + 1u], V1[i], wi);
            wi = fma(-h[k + 2u], V2[i], wi);
            wi = fma(-h[k + 3u], V3[i], wi);
            w[i] = wi;
        }
    }
    for (; k <= j; k++) {
        const double *Vk = V + (size_t)k * v_stride;
        const double hk = h[k];
        const float64x2_t vhk = vdupq_n_f64(hk);
        uint32_t i = v0;
        for (; i + 2u <= v1; i += 2u) {
            vst1q_f64(w + i,
                      vfmsq_f64(vld1q_f64(w + i), vhk, vld1q_f64(Vk + i)));
        }
        for (; i < v1; i++) {
            w[i] = fma(-hk, Vk[i], w[i]);
        }
    }
    if (!want_norm) {
        return 0.0;
    }
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
    uint32_t i = v0;
    for (; i + 4u <= v1; i += 4u) {
        float64x2_t w0 = vld1q_f64(w + i);
        float64x2_t w1 = vld1q_f64(w + i + 2u);
        a0 = vfmaq_f64(a0, w0, w0);
        a1 = vfmaq_f64(a1, w1, w1);
    }
    double wn2 = vaddvq_f64(vaddq_f64(a0, a1));
    for (; i < v1; i++) {
        wn2 = fma(w[i], w[i], wn2);
    }
    return wn2;
}

static double gmres_axpy_norm_f32(const float *V, size_t v_stride,
                                  const double *h, float *w, uint32_t j,
                                  uint32_t v0, uint32_t v1, int want_norm)
{
    uint32_t k = 0u;
    for (; k + 4u <= j + 1u; k += 4u) {
        const float *V0 = V + (size_t)(k + 0u) * v_stride;
        const float *V1 = V + (size_t)(k + 1u) * v_stride;
        const float *V2 = V + (size_t)(k + 2u) * v_stride;
        const float *V3 = V + (size_t)(k + 3u) * v_stride;
        const float32x4_t h0 = vdupq_n_f32((float)h[k + 0u]);
        const float32x4_t h1 = vdupq_n_f32((float)h[k + 1u]);
        const float32x4_t h2 = vdupq_n_f32((float)h[k + 2u]);
        const float32x4_t h3 = vdupq_n_f32((float)h[k + 3u]);
        uint32_t i = v0;
        for (; i + 4u <= v1; i += 4u) {
            float32x4_t wi = vld1q_f32(w + i);
            wi = vfmsq_f32(wi, h0, vld1q_f32(V0 + i));
            wi = vfmsq_f32(wi, h1, vld1q_f32(V1 + i));
            wi = vfmsq_f32(wi, h2, vld1q_f32(V2 + i));
            wi = vfmsq_f32(wi, h3, vld1q_f32(V3 + i));
            vst1q_f32(w + i, wi);
        }
        for (; i < v1; i++) {
            float wi = w[i];
            wi = fmaf(-(float)h[k + 0u], V0[i], wi);
            wi = fmaf(-(float)h[k + 1u], V1[i], wi);
            wi = fmaf(-(float)h[k + 2u], V2[i], wi);
            wi = fmaf(-(float)h[k + 3u], V3[i], wi);
            w[i] = wi;
        }
    }
    for (; k <= j; k++) {
        const float *Vk = V + (size_t)k * v_stride;
        const float hk = (float)h[k];
        const float32x4_t vhk = vdupq_n_f32(hk);
        uint32_t i = v0;
        for (; i + 4u <= v1; i += 4u) {
            vst1q_f32(w + i,
                      vfmsq_f32(vld1q_f32(w + i), vhk, vld1q_f32(Vk + i)));
        }
        for (; i < v1; i++) {
            w[i] = fmaf(-hk, Vk[i], w[i]);
        }
    }
    if (!want_norm) {
        return 0.0;
    }
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
    uint32_t i = v0;
    for (; i + 4u <= v1; i += 4u) {
        float32x4_t wv = vld1q_f32(w + i);
        float64x2_t d0 = vcvt_f64_f32(vget_low_f32(wv));
        float64x2_t d1 = vcvt_high_f64_f32(wv);
        a0 = vfmaq_f64(a0, d0, d0);
        a1 = vfmaq_f64(a1, d1, d1);
    }
    double wn2 = vaddvq_f64(vaddq_f64(a0, a1));
    for (; i < v1; i++) {
        wn2 = fma((double)w[i], (double)w[i], wn2);
    }
    return wn2;
}

static void gmres_worker_range(gmres_epoch_ctx *c, uint32_t tid, uint32_t T)
{
    const bm_cpu_solver *plan = c->plan;
    const uint32_t n = plan->n;
    const uint32_t *rp = plan->row_ptr;
    const uint32_t *ci = plan->col_idx;
    const int is_f64 = (plan->desc.dtype == BM_SOLVER_F64);
    const size_t vs = c->v_stride;
    double *my_dots = c->part_dots + (size_t)tid * (c->m + 1u);

    uint32_t r0, r1, v0, v1;
    if (T == 1u) {
        r0 = v0 = 0u;
        r1 = v1 = n;
    } else {
        r0 = plan->part_nnz[tid];
        r1 = plan->part_nnz[tid + 1u];
        if (plan->use_same_part) {
            v0 = r0;
            v1 = r1;
        } else {
            v0 = plan->part_vec[tid];
            v1 = plan->part_vec[tid + 1u];
        }
    }

    while (!c->stop) {
        // Outer restart cycle: compute true residual w = b - A*x.
        double rn2_loc = 0.0, bn2_loc = 0.0;
        if (is_f64) {
            const double *bv = (const double *)c->b;
            const double *xv = (const double *)c->x;
            double *wv = (double *)c->w;
            for (uint32_t r = r0; r < r1; r++) {
                double bi = bv[r];
                double ri =
                    bi - spmv_row_f64(ci, plan->val_f64, xv, rp[r], rp[r + 1u]);
                wv[r] = ri;
                rn2_loc = fma(ri, ri, rn2_loc);
                if (c->first_cycle) {
                    bn2_loc = fma(bi, bi, bn2_loc);
                }
            }
        } else {
            const float *bv = (const float *)c->b;
            const float *xv = (const float *)c->x;
            float *wv = (float *)c->w;
            for (uint32_t r = r0; r < r1; r++) {
                double bi = (double)bv[r];
                double ri = bi - spmv_row_f32_acc64(ci, plan->val_f32, xv,
                                                    rp[r], rp[r + 1u]);
                wv[r] = (float)ri;
                rn2_loc = fma(ri, ri, rn2_loc);
                if (c->first_cycle) {
                    bn2_loc = fma(bi, bi, bn2_loc);
                }
            }
        }
        c->part_s[tid].s[0] = rn2_loc;
        c->part_s[tid].s[1] = bn2_loc;
        solver_barrier_sync(&c->bar, gmres_combine_cycle_init, c);
        if (c->stop) {
            break;
        }

        // Normalize V[0] = w * inv_h_next and fuse z = M_inv * V[0].
        if (is_f64) {
            const double inv = c->inv_h_next;
            const double *wv = (const double *)c->w;
            double *V0 = (double *)c->V;
            for (uint32_t i = v0; i < v1; i++) {
                V0[i] = wv[i] * inv;
            }
            apply_precond_range_f64(plan, V0, (double *)c->z, v0, v1, NULL);
        } else {
            const float inv = (float)c->inv_h_next;
            const float *wv = (const float *)c->w;
            float *V0 = (float *)c->V;
            for (uint32_t i = v0; i < v1; i++) {
                V0[i] = wv[i] * inv;
            }
            apply_precond_range_f32(plan, V0, (float *)c->z, v0, v1, NULL);
        }
        solver_barrier_sync(&c->bar, NULL, NULL);

        // Inner Arnoldi loop j = 0 .. m - 1.
        for (uint32_t j = 0u; j < c->m && !c->cycle_done; j++) {
            if (tid == 0u) {
                c->cur_j = j;
            }
            // w = A * z
            if (is_f64) {
                const double *zv = (const double *)c->z;
                double *wv = (double *)c->w;
                for (uint32_t r = r0; r < r1; r++) {
                    wv[r] =
                        spmv_row_f64(ci, plan->val_f64, zv, rp[r], rp[r + 1u]);
                }
            } else {
                const float *zv = (const float *)c->z;
                float *wv = (float *)c->w;
                for (uint32_t r = r0; r < r1; r++) {
                    wv[r] = (float)spmv_row_f32_acc64(ci, plan->val_f32, zv,
                                                      rp[r], rp[r + 1u]);
                }
            }
            if (!plan->use_same_part && T > 1u) {
                solver_barrier_sync(&c->bar, NULL, NULL);
            }

            // CGS Pass 1: h1 = V[0..j]^T * w
            if (is_f64) {
                gmres_dots_range_f64((const double *)c->V, vs,
                                     (const double *)c->w, j, v0, v1, my_dots);
            } else {
                gmres_dots_range_f32((const float *)c->V, vs,
                                     (const float *)c->w, j, v0, v1, my_dots);
            }
            solver_barrier_sync(&c->bar, gmres_combine_cgs1, c);

            // w -= V[0..j] * h1, then CGS Pass 2 reorth: h2 = V[0..j]^T * w
            if (is_f64) {
                gmres_axpy_norm_f64((const double *)c->V, vs, c->h_tmp,
                                    (double *)c->w, j, v0, v1, 0);
                gmres_dots_range_f64((const double *)c->V, vs,
                                     (const double *)c->w, j, v0, v1, my_dots);
            } else {
                gmres_axpy_norm_f32((const float *)c->V, vs, c->h_tmp,
                                    (float *)c->w, j, v0, v1, 0);
                gmres_dots_range_f32((const float *)c->V, vs,
                                     (const float *)c->w, j, v0, v1, my_dots);
            }
            solver_barrier_sync(&c->bar, gmres_combine_cgs2, c);

            // w -= V[0..j] * h2 and compute ||w||_2^2
            double wn2_loc = 0.0;
            if (is_f64) {
                wn2_loc = gmres_axpy_norm_f64((const double *)c->V, vs,
                                              c->h_tmp, (double *)c->w, j, v0,
                                              v1, 1);
            } else {
                wn2_loc = gmres_axpy_norm_f32((const float *)c->V, vs, c->h_tmp,
                                              (float *)c->w, j, v0, v1, 1);
            }
            c->part_s[tid].s[0] = wn2_loc;
            solver_barrier_sync(&c->bar, gmres_combine_givens, c);

            if (!c->cycle_done) {
                // Normalize V[j+1] = w * inv_h_next and fuse z = M_inv * V[j+1].
                if (is_f64) {
                    const double inv = c->inv_h_next;
                    const double *wv = (const double *)c->w;
                    double *Vj1 = (double *)c->V + (size_t)(j + 1u) * vs;
                    for (uint32_t i = v0; i < v1; i++) {
                        Vj1[i] = wv[i] * inv;
                    }
                    apply_precond_range_f64(plan, Vj1, (double *)c->z, v0, v1,
                                            NULL);
                } else {
                    const float inv = (float)c->inv_h_next;
                    const float *wv = (const float *)c->w;
                    float *Vj1 = (float *)c->V + (size_t)(j + 1u) * vs;
                    for (uint32_t i = v0; i < v1; i++) {
                        Vj1[i] = wv[i] * inv;
                    }
                    apply_precond_range_f32(plan, Vj1, (float *)c->z, v0, v1,
                                            NULL);
                }
                solver_barrier_sync(&c->bar, NULL, NULL);
            }
        }

        // Apply right-preconditioned cycle update: u = V[0..k-1] * y,
        // x += M_inv * u.
        const uint32_t k_cnt = c->cycle_k;
        if (k_cnt > 0u) {
            if (is_f64) {
                double *uv = (double *)c->u;
                double *zv = (double *)c->z;
                double *xv = (double *)c->x;
                const double *Vb = (const double *)c->V;
                for (uint32_t i = v0; i < v1; i++) {
                    uv[i] = 0.0;
                }
                for (uint32_t q = 0u; q < k_cnt; q++) {
                    const double yq = c->y[q];
                    const double *Vq = Vb + (size_t)q * vs;
                    const float64x2_t vy = vdupq_n_f64(yq);
                    uint32_t i = v0;
                    for (; i + 2u <= v1; i += 2u) {
                        vst1q_f64(uv + i,
                                  vfmaq_f64(vld1q_f64(uv + i), vy,
                                            vld1q_f64(Vq + i)));
                    }
                    for (; i < v1; i++) {
                        uv[i] = fma(yq, Vq[i], uv[i]);
                    }
                }
                apply_precond_range_f64(plan, uv, zv, v0, v1, NULL);
                for (uint32_t i = v0; i < v1; i++) {
                    xv[i] += zv[i];
                }
            } else {
                float *uv = (float *)c->u;
                float *zv = (float *)c->z;
                float *xv = (float *)c->x;
                const float *Vb = (const float *)c->V;
                for (uint32_t i = v0; i < v1; i++) {
                    uv[i] = 0.0f;
                }
                for (uint32_t q = 0u; q < k_cnt; q++) {
                    const float yq = (float)c->y[q];
                    const float *Vq = Vb + (size_t)q * vs;
                    const float32x4_t vy = vdupq_n_f32(yq);
                    uint32_t i = v0;
                    for (; i + 4u <= v1; i += 4u) {
                        vst1q_f32(uv + i,
                                  vfmaq_f32(vld1q_f32(uv + i), vy,
                                            vld1q_f32(Vq + i)));
                    }
                    for (; i < v1; i++) {
                        uv[i] = fmaf(yq, Vq[i], uv[i]);
                    }
                }
                apply_precond_range_f32(plan, uv, zv, v0, v1, NULL);
                for (uint32_t i = v0; i < v1; i++) {
                    xv[i] += zv[i];
                }
            }
            solver_barrier_sync(&c->bar, NULL, NULL);
        }
    }
}

static void gmres_pool_entry(void *vctx, uint32_t tid)
{
    gmres_epoch_ctx *c = (gmres_epoch_ctx *)vctx;
    if (c->at_once < c->req_threads) {
        if (tid == 0u) {
            solver_barrier_init(&c->bar, 1u);
            gmres_worker_range(c, 0u, 1u);
        }
        return;
    }
    gmres_worker_range(c, tid, c->at_once);
}

bm_status bm_cpu_solver_gmres(bm_cpu_solver *plan, const void *b, void *x,
                              const bm_solver_params *params,
                              bm_solver_info *info)
{
    bm_status st = check_bx_valid(plan, b, x);
    if (st != BM_OK) {
        return st;
    }
    resolved_params rp;
    st = resolve_params(&plan->desc, params, &rp);
    if (st != BM_OK) {
        return st;
    }

    const size_t eb = solver_elem_bytes(plan->desc.dtype);
    const size_t vec_bytes = solver_skew_stride((size_t)plan->n * eb);
    const size_t v_stride = vec_bytes / eb;
    const size_t m = rp.restart_m;
    const size_t dots_bytes =
        (((size_t)BM_SME_MAX_THREADS * (m + 1u) * sizeof(double)) + 127u) &
        ~(size_t)127u;

    size_t v_total = 0u;
    if (mul_size_ovf(m + 4u, vec_bytes, &v_total) ||
        v_total > SIZE_MAX - dots_bytes - SOLVER_SKEW_LEAD) {
        return BM_ERR_RANGE;
    }
    const size_t total_bytes = v_total + dots_bytes + SOLVER_SKEW_LEAD;

    int slot = -1;
    uint8_t *scratch = (uint8_t *)cpu_scratch_acquire(total_bytes, &slot);
    if (scratch == NULL) {
        return BM_ERR_MEMORY;
    }
    uint8_t *base = scratch + SOLVER_SKEW_LEAD;

    gmres_epoch_ctx *ctx = calloc(1u, sizeof *ctx);
    if (ctx == NULL) {
        cpu_scratch_release(slot, scratch);
        return BM_ERR_MEMORY;
    }
    ctx->plan = plan;
    ctx->b = b;
    ctx->x = x;
    ctx->V = base;
    ctx->w = base + (m + 1u) * vec_bytes;
    ctx->z = base + (m + 2u) * vec_bytes;
    ctx->u = base + (m + 3u) * vec_bytes;
    ctx->part_dots = (double *)(base + (m + 4u) * vec_bytes);
    ctx->v_stride = v_stride;
    ctx->rtol = rp.rtol;
    ctx->atol = rp.atol;
    ctx->max_iters = rp.max_iters;
    ctx->m = (uint32_t)m;
    ctx->first_cycle = 1;

    const uint32_t T =
        (plan->threads > 1u && plan->full_nnz >= SOLVER_MIN_PARALLEL_NNZ)
            ? plan->threads
            : 1u;
    ctx->req_threads = T;
    solver_barrier_init(&ctx->bar, T);
    if (T == 1u) {
        ctx->at_once = 1u;
        gmres_worker_range(ctx, 0u, 1u);
    } else {
        bm_sme_pool_run_report(gmres_pool_entry, ctx, T, &ctx->at_once);
    }

    if (info != NULL) {
        info->iters = ctx->iters;
        info->rel_residual = ctx->rel_res;
        info->converged = ctx->converged;
        info->gpu_ns = 0.0;
    }
    free(ctx);
    cpu_scratch_release(slot, scratch);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Hidden Internal Helpers Shared with src/gpu_solver.m (Hetero FP64 Refinement)
// ---------------------------------------------------------------------------

typedef struct bm_cpu_solver_view {
    uint32_t n;
    uint32_t full_nnz;
    uint32_t eff_block_size;
    uint32_t n_blocks;
    const uint32_t *row_ptr;
    const uint32_t *col_idx;
    const double *val_f64;
    const float *val_f32;
    const double *m_inv_f64;
    const float *m_inv_f32;
    const double *blk_inv_f64;
    const float *blk_inv_f32;
} bm_cpu_solver_view;

__attribute__((visibility("hidden"))) void
bm_cpu_solver_get_view(const bm_cpu_solver *plan, bm_cpu_solver_view *out)
{
    out->n = plan->n;
    out->full_nnz = plan->full_nnz;
    out->eff_block_size = plan->eff_block_size;
    out->n_blocks = plan->n_blocks;
    out->row_ptr = plan->row_ptr;
    out->col_idx = plan->col_idx;
    out->val_f64 = plan->val_f64;
    out->val_f32 = plan->val_f32;
    out->m_inv_f64 = plan->m_inv_f64;
    out->m_inv_f32 = plan->m_inv_f32;
    out->blk_inv_f64 = plan->blk_inv_f64;
    out->blk_inv_f32 = plan->blk_inv_f32;
}

#define SOLVER_HETERO_CHUNKS 32u

typedef struct hetero_res_ctx {
    const bm_cpu_solver *plan;
    const double *b;
    double *x;
    double *r;
    const float *dx_32;
    float *rhs_32;
    double scale;
    double inv_scale;
    int x_is_zero;
    uint32_t n_chunks;
    uint32_t c_row[SOLVER_HETERO_CHUNKS + 1u];
    double rn2[SOLVER_HETERO_CHUNKS];
    double bn2[SOLVER_HETERO_CHUNKS];
} hetero_res_ctx;

static void hetero_upd_chunk(void *vctx, size_t cid)
{
    hetero_res_ctx *c = (hetero_res_ctx *)vctx;
    const uint32_t r0 = c->c_row[cid];
    const uint32_t r1 = c->c_row[cid + 1u];
    const double sc = c->scale;
    const float64x2_t vs = vdupq_n_f64(sc);
    double *xv = c->x;
    const float *dx = c->dx_32;
    uint32_t i = r0;
    for (; i + 4u <= r1; i += 4u) {
        float32x4_t d = vld1q_f32(dx + i);
        vst1q_f64(xv + i, vfmaq_f64(vld1q_f64(xv + i), vs,
                                    vcvt_f64_f32(vget_low_f32(d))));
        vst1q_f64(xv + i + 2u, vfmaq_f64(vld1q_f64(xv + i + 2u), vs,
                                         vcvt_high_f64_f32(d)));
    }
    for (; i < r1; i++) {
        xv[i] = fma(sc, (double)dx[i], xv[i]);
    }
}

static void hetero_res_chunk(void *vctx, size_t cid)
{
    hetero_res_ctx *c = (hetero_res_ctx *)vctx;
    const bm_cpu_solver *plan = c->plan;
    const uint32_t *rp = plan->row_ptr;
    const uint32_t *ci = plan->col_idx;
    const uint32_t r0 = c->c_row[cid];
    const uint32_t r1 = c->c_row[cid + 1u];
    const double *bv = c->b;
    const double *xv = c->x;
    double *rv = c->r;
    double rn2 = 0.0, bn2 = 0.0;
    if (c->x_is_zero) {
        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        uint32_t i = r0;
        for (; i + 4u <= r1; i += 4u) {
            float64x2_t b0 = vld1q_f64(bv + i);
            float64x2_t b1 = vld1q_f64(bv + i + 2u);
            a0 = vfmaq_f64(a0, b0, b0);
            a1 = vfmaq_f64(a1, b1, b1);
        }
        bn2 = vaddvq_f64(vaddq_f64(a0, a1));
        for (; i < r1; i++) {
            bn2 = fma(bv[i], bv[i], bn2);
        }
        rn2 = bn2;
    } else {
        for (uint32_t r = r0; r < r1; r++) {
            double bi = bv[r];
            double ri =
                bi - spmv_row_f64(ci, plan->val_f64, xv, rp[r], rp[r + 1u]);
            rv[r] = ri;
            rn2 = fma(ri, ri, rn2);
            bn2 = fma(bi, bi, bn2);
        }
    }
    c->rn2[cid] = rn2;
    c->bn2[cid] = bn2;
}

static void hetero_cast_chunk(void *vctx, size_t cid)
{
    hetero_res_ctx *c = (hetero_res_ctx *)vctx;
    const uint32_t r0 = c->c_row[cid];
    const uint32_t r1 = c->c_row[cid + 1u];
    const double inv = c->inv_scale;
    const float64x2_t vi = vdupq_n_f64(inv);
    const double *src = c->x_is_zero ? c->b : c->r;
    float *dst = c->rhs_32;
    uint32_t i = r0;
    for (; i + 4u <= r1; i += 4u) {
        float32x2_t lo = vcvt_f32_f64(vmulq_f64(vld1q_f64(src + i), vi));
        float32x2_t hi = vcvt_f32_f64(vmulq_f64(vld1q_f64(src + i + 2u), vi));
        vst1q_f32(dst + i, vcombine_f32(lo, hi));
    }
    for (; i < r1; i++) {
        dst[i] = (float)(src[i] * inv);
    }
}

// Barrier-free work-stealing 10-core NEON helper for Mixed-Precision FP64
// Iterative Refinement: avoids spin-barrier wakeup stalls between multi-ms
// Metal command buffers, optionally applies x += scale * (double)dx_32,
// computes exact FP64 true residual r = b - A*x (or r = b when x == 0), and
// downcasts rhs_32 = (float)(r / ||r||_2) only when ||r||_2 > stop_tol.
__attribute__((visibility("hidden"))) void bm_cpu_solver_hetero_step_f64(
    const bm_cpu_solver *plan, const double *b, double *x, double *r_buf,
    const float *dx_32, double scale, int do_update, int x_is_zero,
    double stop_tol, float *rhs_32, double *rnorm_out, double *bnorm_out)
{
    hetero_res_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.plan = plan;
    ctx.b = b;
    ctx.x = x;
    ctx.r = r_buf;
    ctx.dx_32 = dx_32;
    ctx.rhs_32 = rhs_32;
    ctx.scale = scale;
    ctx.x_is_zero = (!do_update && x_is_zero) ? 1 : 0;

    const int use_par =
        (plan->threads > 1u && plan->full_nnz >= SOLVER_MIN_PARALLEL_NNZ);
    const uint32_t P = use_par ? SOLVER_HETERO_CHUNKS : 1u;
    ctx.n_chunks = P;
    ctx.c_row[0] = 0u;
    for (uint32_t k = 1u; k < P; k++) {
        ctx.c_row[k] = (uint32_t)(((uint64_t)k * plan->n) / P);
    }
    ctx.c_row[P] = plan->n;

    dispatch_queue_t dq =
        use_par ? dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0)
                : NULL;

    if (do_update) {
        if (use_par) {
            dispatch_apply_f(P, dq, &ctx, hetero_upd_chunk);
        } else {
            hetero_upd_chunk(&ctx, 0u);
        }
    }

    if (use_par) {
        dispatch_apply_f(P, dq, &ctx, hetero_res_chunk);
    } else {
        hetero_res_chunk(&ctx, 0u);
    }

    double rn2 = 0.0, bn2 = 0.0;
    for (uint32_t k = 0u; k < P; k++) {
        rn2 += ctx.rn2[k];
        bn2 += ctx.bn2[k];
    }
    const double rn = sqrt(rn2);
    const double bn = sqrt(bn2);

    if (rhs_32 != NULL && rn > 0.0 && isfinite(rn) &&
        !(stop_tol > 0.0 && rn <= stop_tol)) {
        ctx.inv_scale = 1.0 / rn;
        if (use_par) {
            dispatch_apply_f(P, dq, &ctx, hetero_cast_chunk);
        } else {
            hetero_cast_chunk(&ctx, 0u);
        }
    }
    if (rnorm_out != NULL) {
        *rnorm_out = rn;
    }
    if (bnorm_out != NULL) {
        *bnorm_out = bn;
    }
}

// Single-pass exact pure-double true residual for FP32 shared buffers.
__attribute__((visibility("hidden"))) void
bm_cpu_solver_true_res_f32(const bm_cpu_solver *plan, const float *b,
                           const float *x, double *rnorm_out, double *bnorm_out)
{
    const uint32_t n = plan->n;
    const uint32_t *rp = plan->row_ptr;
    const uint32_t *ci = plan->col_idx;
    const float *val = plan->val_f32;
    double rn2 = 0.0, bn2 = 0.0;
    for (uint32_t r = 0u; r < n; r++) {
        double bi = (double)b[r];
        double ri = bi - spmv_row_f32_acc64(ci, val, x, rp[r], rp[r + 1u]);
        rn2 = fma(ri, ri, rn2);
        bn2 = fma(bi, bi, bn2);
    }
    if (rnorm_out != NULL) {
        *rnorm_out = sqrt(rn2);
    }
    if (bnorm_out != NULL) {
        *bnorm_out = sqrt(bn2);
    }
}
