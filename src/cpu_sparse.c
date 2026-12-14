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

#include <baremetal/sme.h>
#include <baremetal/sparse.h>

#include "linalg_pool.h"
#include "sme_pool.h"

#define SPARSE_SME_TILE 16u
#define SPARSE_SME_SQ 32u
#define SPARSE_SME_TILE_F64 8u
#define SPARSE_MAX_THREADS 16u

// Target <= 4 MiB per B-pack ring slot so both 16 MiB P-cluster L2 caches stay
// warm across repeated block-row scans.
#define SPARSE_B_SLOT_MAX_BYTES (4u << 20)

typedef struct {
    _Alignas(128) _Atomic uint32_t v;
} padded_atomic_u32;

static pthread_once_t g_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_pcores = 1u;

static void detect_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > SPARSE_MAX_THREADS) {
        cores = SPARSE_MAX_THREADS;
    }
    g_pcores = cores;
}

static uint32_t get_pcores(void)
{
    pthread_once(&g_pcores_once, detect_pcores);
    return g_pcores;
}

static int mul_size_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static void *alloc_aligned(size_t bytes)
{
    size_t n = bytes > 0u ? bytes : 128u;
    n = (n + 127u) & ~(size_t)127u;
    void *p = NULL;
    if (posix_memalign(&p, 128u, n) != 0) {
        return NULL;
    }
    return p;
}

static inline size_t dtype_bytes(bm_sparse_dtype dt)
{
    if (dt == BM_SPARSE_F32) {
        return 4u;
    }
    if (dt == BM_SPARSE_F16) {
        return 2u;
    }
    return 8u;
}

static inline float f16_u16_to_f32(uint16_t bits)
{
    float16_t h;
    memcpy(&h, &bits, sizeof h);
    return (float)h;
}

static inline uint16_t f32_to_f16_u16(float v)
{
    float16_t h = (float16_t)v;
    uint16_t bits;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}

// ---------------------------------------------------------------------------
// Public descriptor & structure validation
// ---------------------------------------------------------------------------

bm_status bm_sparse_desc_check(const bm_sparse_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->format != BM_SPARSE_CSR && desc->format != BM_SPARSE_BSR) {
        return BM_ERR_ARG;
    }
    if (desc->dtype != BM_SPARSE_F32 && desc->dtype != BM_SPARSE_F16 &&
        desc->dtype != BM_SPARSE_F64) {
        return BM_ERR_ARG;
    }
    if (desc->m == 0u || desc->k == 0u || desc->n == 0u) {
        return BM_ERR_ARG;
    }
    if (desc->format == BM_SPARSE_CSR) {
        if (desc->block_size != 1u) {
            return BM_ERR_ARG;
        }
    } else {
        if (desc->block_size != 8u && desc->block_size != 16u &&
            desc->block_size != 32u) {
            return BM_ERR_ARG;
        }
        if ((desc->m % desc->block_size) != 0u ||
            (desc->k % desc->block_size) != 0u) {
            return BM_ERR_ARG;
        }
    }

    size_t eb = dtype_bytes(desc->dtype);
    size_t row_blocks = (size_t)desc->m / (size_t)desc->block_size;
    size_t tmp = 0u;
    if (row_blocks > SIZE_MAX - 1u ||
        mul_size_ovf(row_blocks + 1u, sizeof(uint32_t), &tmp)) {
        return BM_ERR_RANGE;
    }
    if (mul_size_ovf(desc->nnz, sizeof(uint32_t), &tmp)) {
        return BM_ERR_RANGE;
    }
    size_t blk_el = (size_t)desc->block_size * (size_t)desc->block_size;
    if (mul_size_ovf(desc->nnz, blk_el, &tmp) || mul_size_ovf(tmp, eb, &tmp)) {
        return BM_ERR_RANGE;
    }
    if (mul_size_ovf(desc->k, desc->n, &tmp) || mul_size_ovf(tmp, eb, &tmp)) {
        return BM_ERR_RANGE;
    }
    if (mul_size_ovf(desc->m, desc->n, &tmp) || mul_size_ovf(tmp, eb, &tmp)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_sparse_structure_check(const bm_sparse_desc *desc,
                                    const uint32_t *row_ptr,
                                    const uint32_t *col_idx)
{
    bm_status st = bm_sparse_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (row_ptr == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->nnz > 0u && col_idx == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t row_blocks = desc->m / desc->block_size;
    uint32_t col_blocks = desc->k / desc->block_size;
    if (row_ptr[0] != 0u) {
        return BM_ERR_ARG;
    }
    for (uint32_t r = 0u; r < row_blocks; r++) {
        if (row_ptr[r] > row_ptr[r + 1u]) {
            return BM_ERR_ARG;
        }
    }
    if (row_ptr[row_blocks] != desc->nnz) {
        return BM_ERR_ARG;
    }
    for (uint32_t p = 0u; p < desc->nnz; p++) {
        if (col_idx[p] >= col_blocks) {
            return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

size_t bm_sparse_values_bytes(const bm_sparse_desc *desc)
{
    if (bm_sparse_desc_check(desc) != BM_OK || desc->nnz == 0u) {
        return 0u;
    }
    size_t blk_el = (size_t)desc->block_size * (size_t)desc->block_size;
    return (size_t)desc->nnz * blk_el * dtype_bytes(desc->dtype);
}

// ---------------------------------------------------------------------------
// CPU plan layout
// ---------------------------------------------------------------------------

struct bm_cpu_sparse {
    bm_sparse_desc desc;
    uint32_t row_blocks;
    uint32_t col_blocks;
    uint32_t threads_req;
    uint32_t *row_ptr;
    uint32_t *col_idx;
    void *values;

    // Pre-packed SME2 BSR state (used when format == BM_SPARSE_BSR and the
    // matching SME2 outer-product instruction is present).
    int has_sme_pack;
    void *a_pack;
    uint32_t active_kb;
    uint32_t *active_cols;     // [active_kb] -> original block-column index
    uint32_t *col_idx_compact; // [nnz] -> compact index in [0, active_kb)

    // Reusable scratch buffers protected by lock.
    pthread_mutex_t lock;
    void *b_ring[2];
    size_t b_ring_cap;
    void *hub_buf;
    size_t hub_cap;
};

static bm_status ensure_b_ring(bm_cpu_sparse *plan, size_t slot_bytes)
{
    if (slot_bytes <= plan->b_ring_cap) {
        return BM_OK;
    }
    void *p0 = alloc_aligned(slot_bytes);
    void *p1 = alloc_aligned(slot_bytes);
    if (p0 == NULL || p1 == NULL) {
        free(p0);
        free(p1);
        return BM_ERR_MEMORY;
    }
    free(plan->b_ring[0]);
    free(plan->b_ring[1]);
    plan->b_ring[0] = p0;
    plan->b_ring[1] = p1;
    plan->b_ring_cap = slot_bytes;
    return BM_OK;
}

static bm_status ensure_hub_buf(bm_cpu_sparse *plan, size_t bytes)
{
    if (bytes <= plan->hub_cap) {
        return BM_OK;
    }
    void *p = alloc_aligned(bytes);
    if (p == NULL) {
        return BM_ERR_MEMORY;
    }
    free(plan->hub_buf);
    plan->hub_buf = p;
    plan->hub_cap = bytes;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// BSR A-block pre-packing for SME2 FMOPA (F32, F16->F32, F64)
// ---------------------------------------------------------------------------

static void pack_bsr_a_f32(const float *src, float *dst, uint32_t nnz,
                           uint32_t bs)
{
    if (bs == 32u) {
        for (uint32_t b = 0u; b < nnz; b++) {
            const float *s = src + (size_t)b * 1024u;
            float *d = dst + (size_t)b * 1024u;
            for (uint32_t r = 0u; r < 32u; r++) {
                for (uint32_t k = 0u; k < 32u; k++) {
                    d[(size_t)k * 32u + r] = s[(size_t)r * 32u + k];
                }
            }
        }
    } else if (bs == 16u) {
        for (uint32_t b = 0u; b < nnz; b++) {
            const float *s = src + (size_t)b * 256u;
            float *d = dst + (size_t)b * 256u;
            for (uint32_t r = 0u; r < 16u; r++) {
                for (uint32_t k = 0u; k < 16u; k++) {
                    d[(size_t)k * 16u + r] = s[(size_t)r * 16u + k];
                }
            }
        }
    } else {
        // bs == 8: pad rows 8..15 with zeros into [8][16] for 16-wide ZA32.
        for (uint32_t b = 0u; b < nnz; b++) {
            const float *s = src + (size_t)b * 64u;
            float *d = dst + (size_t)b * 128u;
            memset(d, 0, 128u * sizeof(float));
            for (uint32_t r = 0u; r < 8u; r++) {
                for (uint32_t k = 0u; k < 8u; k++) {
                    d[(size_t)k * 16u + r] = s[(size_t)r * 8u + k];
                }
            }
        }
    }
}

static void pack_bsr_a_f16(const uint16_t *src, uint16_t *dst, uint32_t nnz,
                           uint32_t bs)
{
    if (bs == 32u) {
        // Layout: [16 k-pairs][32 rows][2] = 1024 halfs/block.
        for (uint32_t b = 0u; b < nnz; b++) {
            const uint16_t *s = src + (size_t)b * 1024u;
            uint16_t *d = dst + (size_t)b * 1024u;
            for (uint32_t r = 0u; r < 32u; r++) {
                for (uint32_t kp = 0u; kp < 16u; kp++) {
                    d[(size_t)kp * 64u + 2u * r] = s[(size_t)r * 32u + 2u * kp];
                    d[(size_t)kp * 64u + 2u * r + 1u] =
                        s[(size_t)r * 32u + 2u * kp + 1u];
                }
            }
        }
    } else if (bs == 16u) {
        // Layout: [8 k-pairs][16 rows][2] = 256 halfs/block.
        for (uint32_t b = 0u; b < nnz; b++) {
            const uint16_t *s = src + (size_t)b * 256u;
            uint16_t *d = dst + (size_t)b * 256u;
            for (uint32_t r = 0u; r < 16u; r++) {
                for (uint32_t kp = 0u; kp < 8u; kp++) {
                    d[(size_t)kp * 32u + 2u * r] = s[(size_t)r * 16u + 2u * kp];
                    d[(size_t)kp * 32u + 2u * r + 1u] =
                        s[(size_t)r * 16u + 2u * kp + 1u];
                }
            }
        }
    } else {
        // bs == 8: pad rows 8..15 with zeros into [4 k-pairs][16 rows][2].
        for (uint32_t b = 0u; b < nnz; b++) {
            const uint16_t *s = src + (size_t)b * 64u;
            uint16_t *d = dst + (size_t)b * 128u;
            memset(d, 0, 128u * sizeof(uint16_t));
            for (uint32_t r = 0u; r < 8u; r++) {
                for (uint32_t kp = 0u; kp < 4u; kp++) {
                    d[(size_t)kp * 32u + 2u * r] = s[(size_t)r * 8u + 2u * kp];
                    d[(size_t)kp * 32u + 2u * r + 1u] =
                        s[(size_t)r * 8u + 2u * kp + 1u];
                }
            }
        }
    }
}

static void pack_bsr_a_f64(const double *src, double *dst, uint32_t nnz,
                           uint32_t bs)
{
    if (bs == 32u) {
        // Two 16-row halves, each [32 k][16 rows] for 2x4 ZA64 FMOPA.D.
        for (uint32_t b = 0u; b < nnz; b++) {
            const double *s = src + (size_t)b * 1024u;
            double *d0 = dst + (size_t)b * 1024u;
            double *d1 = d0 + 512u;
            for (uint32_t r = 0u; r < 16u; r++) {
                for (uint32_t k = 0u; k < 32u; k++) {
                    d0[(size_t)k * 16u + r] = s[(size_t)r * 32u + k];
                    d1[(size_t)k * 16u + r] = s[(size_t)(r + 16u) * 32u + k];
                }
            }
        }
    } else if (bs == 16u) {
        // [16 k][16 rows] for 2x4 ZA64 FMOPA.D.
        for (uint32_t b = 0u; b < nnz; b++) {
            const double *s = src + (size_t)b * 256u;
            double *d = dst + (size_t)b * 256u;
            for (uint32_t r = 0u; r < 16u; r++) {
                for (uint32_t k = 0u; k < 16u; k++) {
                    d[(size_t)k * 16u + r] = s[(size_t)r * 16u + k];
                }
            }
        }
    } else {
        // bs == 8: [8 k][8 rows] for 1x4 ZA64 FMOPA.D.
        for (uint32_t b = 0u; b < nnz; b++) {
            const double *s = src + (size_t)b * 64u;
            double *d = dst + (size_t)b * 64u;
            for (uint32_t r = 0u; r < 8u; r++) {
                for (uint32_t k = 0u; k < 8u; k++) {
                    d[(size_t)k * 8u + r] = s[(size_t)r * 8u + k];
                }
            }
        }
    }
}

bm_status bm_cpu_sparse_create(const bm_sparse_desc *desc,
                               const uint32_t *row_ptr,
                               const uint32_t *col_idx, const void *values,
                               uint32_t threads, bm_cpu_sparse **out)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    bm_status st = bm_sparse_structure_check(desc, row_ptr, col_idx);
    if (st != BM_OK) {
        return st;
    }
    if (desc->nnz > 0u && values == NULL) {
        return BM_ERR_ARG;
    }

    bm_cpu_sparse *plan = calloc(1u, sizeof *plan);
    if (plan == NULL) {
        return BM_ERR_MEMORY;
    }
    plan->desc = *desc;
    plan->row_blocks = desc->m / desc->block_size;
    plan->col_blocks = desc->k / desc->block_size;
    plan->threads_req = threads;
    if (pthread_mutex_init(&plan->lock, NULL) != 0) {
        free(plan);
        return BM_ERR_MEMORY;
    }

    plan->row_ptr = alloc_aligned(((size_t)plan->row_blocks + 1u) * 4u);
    if (plan->row_ptr == NULL) {
        bm_cpu_sparse_free(plan);
        return BM_ERR_MEMORY;
    }
    memcpy(plan->row_ptr, row_ptr, ((size_t)plan->row_blocks + 1u) * 4u);

    if (desc->nnz > 0u) {
        plan->col_idx = alloc_aligned((size_t)desc->nnz * 4u);
        size_t val_bytes = bm_sparse_values_bytes(desc);
        plan->values = alloc_aligned(val_bytes);
        if (plan->col_idx == NULL || plan->values == NULL) {
            bm_cpu_sparse_free(plan);
            return BM_ERR_MEMORY;
        }
        memcpy(plan->col_idx, col_idx, (size_t)desc->nnz * 4u);
        memcpy(plan->values, values, val_bytes);
    }

    if (desc->format == BM_SPARSE_BSR && desc->nnz > 0u) {
        int sme_ok = 0;
        if (desc->dtype == BM_SPARSE_F32 && bm_sme_present()) {
            sme_ok = 1;
        } else if (desc->dtype == BM_SPARSE_F16 && bm_sme_f16_present()) {
            sme_ok = 1;
        } else if (desc->dtype == BM_SPARSE_F64 && bm_sme_f64_present()) {
            sme_ok = 1;
        }
        if (sme_ok) {
            uint32_t bs = desc->block_size;
            size_t pack_el_per_blk =
                (bs == 8u && desc->dtype != BM_SPARSE_F64)
                    ? 128u
                    : (size_t)bs * (size_t)bs;
            size_t pack_bytes = 0u;
            if (mul_size_ovf(desc->nnz, pack_el_per_blk, &pack_bytes) ||
                mul_size_ovf(pack_bytes, dtype_bytes(desc->dtype),
                             &pack_bytes)) {
                bm_cpu_sparse_free(plan);
                return BM_ERR_RANGE;
            }
            plan->a_pack = alloc_aligned(pack_bytes);
            uint32_t *col_map = malloc((size_t)plan->col_blocks * 4u);
            plan->col_idx_compact = alloc_aligned((size_t)desc->nnz * 4u);
            if (plan->a_pack == NULL || col_map == NULL ||
                plan->col_idx_compact == NULL) {
                free(col_map);
                bm_cpu_sparse_free(plan);
                return BM_ERR_MEMORY;
            }
            for (uint32_t c = 0u; c < plan->col_blocks; c++) {
                col_map[c] = UINT32_MAX;
            }
            uint32_t act = 0u;
            for (uint32_t p = 0u; p < desc->nnz; p++) {
                uint32_t cb = plan->col_idx[p];
                if (col_map[cb] == UINT32_MAX) {
                    col_map[cb] = act++;
                }
            }
            // Keep active_cols in ascending column-block order for sequential B
            // prefetching during pack_b.
            plan->active_cols = alloc_aligned((size_t)act * 4u);
            if (plan->active_cols == NULL) {
                free(col_map);
                bm_cpu_sparse_free(plan);
                return BM_ERR_MEMORY;
            }
            act = 0u;
            for (uint32_t c = 0u; c < plan->col_blocks; c++) {
                if (col_map[c] != UINT32_MAX) {
                    col_map[c] = act;
                    plan->active_cols[act++] = c;
                }
            }
            plan->active_kb = act;
            for (uint32_t p = 0u; p < desc->nnz; p++) {
                plan->col_idx_compact[p] = col_map[plan->col_idx[p]];
            }
            free(col_map);

            if (desc->dtype == BM_SPARSE_F32) {
                pack_bsr_a_f32(plan->values, plan->a_pack, desc->nnz, bs);
            } else if (desc->dtype == BM_SPARSE_F16) {
                pack_bsr_a_f16(plan->values, plan->a_pack, desc->nnz, bs);
            } else {
                pack_bsr_a_f64(plan->values, plan->a_pack, desc->nnz, bs);
            }
            plan->has_sme_pack = 1;
        }
    }

    *out = plan;
    return BM_OK;
}

void bm_cpu_sparse_free(bm_cpu_sparse *plan)
{
    if (plan == NULL) {
        return;
    }
    pthread_mutex_destroy(&plan->lock);
    free(plan->row_ptr);
    free(plan->col_idx);
    free(plan->values);
    free(plan->a_pack);
    free(plan->active_cols);
    free(plan->col_idx_compact);
    free(plan->b_ring[0]);
    free(plan->b_ring[1]);
    free(plan->hub_buf);
    free(plan);
}

// ---------------------------------------------------------------------------
// Scale-only helper (alpha == 0 or empty slice) — ignores NaN when beta == 0
// ---------------------------------------------------------------------------

typedef struct {
    void *c;
    bm_sparse_dtype dtype;
    uint32_t row_start, row_count, n, parts;
    double beta;
} scale_ctx;

static void scale_worker(void *vctx, uint32_t t)
{
    scale_ctx *s = vctx;
    uint32_t r0 = s->row_start + (uint32_t)(((uint64_t)s->row_count * t) / s->parts);
    uint32_t r1 =
        s->row_start + (uint32_t)(((uint64_t)s->row_count * (t + 1u)) / s->parts);
    size_t off = (size_t)r0 * s->n;
    size_t cnt = (size_t)(r1 - r0) * s->n;
    if (cnt == 0u) {
        return;
    }
    if (s->beta == 0.0) {
        memset((uint8_t *)s->c + off * dtype_bytes(s->dtype), 0,
               cnt * dtype_bytes(s->dtype));
        return;
    }
    if (s->beta == 1.0) {
        return;
    }
    if (s->dtype == BM_SPARSE_F64) {
        double *p = (double *)s->c + off;
        float64x2_t bv = vdupq_n_f64(s->beta);
        size_t i = 0u;
        for (; i + 2u <= cnt; i += 2u) {
            vst1q_f64(p + i, vmulq_f64(vld1q_f64(p + i), bv));
        }
        for (; i < cnt; i++) {
            p[i] *= s->beta;
        }
    } else if (s->dtype == BM_SPARSE_F32) {
        float *p = (float *)s->c + off;
        float bf = (float)s->beta;
        float32x4_t bv = vdupq_n_f32(bf);
        size_t i = 0u;
        for (; i + 4u <= cnt; i += 4u) {
            vst1q_f32(p + i, vmulq_f32(vld1q_f32(p + i), bv));
        }
        for (; i < cnt; i++) {
            p[i] *= bf;
        }
    } else {
        uint16_t *p = (uint16_t *)s->c + off;
        float bf = (float)s->beta;
        float32x4_t bv = vdupq_n_f32(bf);
        size_t i = 0u;
        for (; i + 4u <= cnt; i += 4u) {
            float32x4_t v = vcvt_f32_f16(vld1_f16((const float16_t *)(p + i)));
            vst1_f16((float16_t *)(p + i), vcvt_f16_f32(vmulq_f32(v, bv)));
        }
        for (; i < cnt; i++) {
            p[i] = f32_to_f16_u16(f16_u16_to_f32(p[i]) * bf);
        }
    }
}

static void scale_rows(bm_sparse_dtype dtype, void *c, uint32_t row_start,
                       uint32_t row_count, uint32_t n, double beta,
                       uint32_t max_threads)
{
    if (beta == 1.0 || row_count == 0u) {
        return;
    }
    size_t elems = (size_t)row_count * n;
    uint32_t parts = elems >= 32768u ? max_threads : 1u;
    if (parts > row_count) {
        parts = row_count;
    }
    scale_ctx sc = {c, dtype, row_start, row_count, n, parts, beta};
    if (parts <= 1u) {
        scale_worker(&sc, 0u);
    } else {
        bm_sme_pool_run(scale_worker, &sc, parts);
    }
}

// ---------------------------------------------------------------------------
// Exact NNZ binary search helpers (handles empty rows & power-law hub rows)
// ---------------------------------------------------------------------------

// First row r in [r_start, r_end) with row_ptr[r + 1] > nz, or r_end if none.
static uint32_t find_row_for_nz(const uint32_t *rp, uint32_t r_start,
                                uint32_t r_end, uint32_t nz)
{
    uint32_t lo = r_start;
    uint32_t hi = r_end;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (rp[mid + 1u] <= nz) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// ---------------------------------------------------------------------------
// 10-Core NEON CSR SpMV (FP64, FP32, FP16 strict acc_f32)
// ---------------------------------------------------------------------------

static inline double csr_dot_f64(const double *__restrict val,
                                 const uint32_t *__restrict ci,
                                 const double *__restrict x, uint32_t s,
                                 uint32_t e)
{
    float64x2_t a0 = vdupq_n_f64(0.0);
    float64x2_t a1 = vdupq_n_f64(0.0);
    float64x2_t a2 = vdupq_n_f64(0.0);
    float64x2_t a3 = vdupq_n_f64(0.0);
    uint32_t j = s;
    for (; j + 8u <= e; j += 8u) {
        if (j + 24u < e) {
            __builtin_prefetch(val + j + 24u, 0, 0);
            __builtin_prefetch(ci + j + 24u, 0, 0);
            __builtin_prefetch(x + ci[j + 16u], 0, 3);
            __builtin_prefetch(x + ci[j + 18u], 0, 3);
            __builtin_prefetch(x + ci[j + 20u], 0, 3);
            __builtin_prefetch(x + ci[j + 22u], 0, 3);
        }
        float64x2_t v0 = vld1q_f64(val + j);
        float64x2_t v1 = vld1q_f64(val + j + 2u);
        float64x2_t v2 = vld1q_f64(val + j + 4u);
        float64x2_t v3 = vld1q_f64(val + j + 6u);
        float64x2_t x0 = vcombine_f64(vld1_f64(x + ci[j]),
                                      vld1_f64(x + ci[j + 1u]));
        float64x2_t x1 = vcombine_f64(vld1_f64(x + ci[j + 2u]),
                                      vld1_f64(x + ci[j + 3u]));
        float64x2_t x2 = vcombine_f64(vld1_f64(x + ci[j + 4u]),
                                      vld1_f64(x + ci[j + 5u]));
        float64x2_t x3 = vcombine_f64(vld1_f64(x + ci[j + 6u]),
                                      vld1_f64(x + ci[j + 7u]));
        a0 = vfmaq_f64(a0, v0, x0);
        a1 = vfmaq_f64(a1, v1, x1);
        a2 = vfmaq_f64(a2, v2, x2);
        a3 = vfmaq_f64(a3, v3, x3);
    }
    a0 = vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3));
    double sum = vgetq_lane_f64(a0, 0) + vgetq_lane_f64(a0, 1);
    for (; j < e; j++) {
        sum = fma(val[j], x[ci[j]], sum);
    }
    return sum;
}

static inline float csr_dot_f32(const float *__restrict val,
                                const uint32_t *__restrict ci,
                                const float *__restrict x, uint32_t s,
                                uint32_t e)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    uint32_t j = s;
    for (; j + 16u <= e; j += 16u) {
        if (j + 48u < e) {
            __builtin_prefetch(val + j + 48u, 0, 0);
            __builtin_prefetch(ci + j + 48u, 0, 0);
            __builtin_prefetch(x + ci[j + 32u], 0, 3);
            __builtin_prefetch(x + ci[j + 36u], 0, 3);
            __builtin_prefetch(x + ci[j + 40u], 0, 3);
            __builtin_prefetch(x + ci[j + 44u], 0, 3);
        }
        float32x4_t v0 = vld1q_f32(val + j);
        float32x4_t v1 = vld1q_f32(val + j + 4u);
        float32x4_t v2 = vld1q_f32(val + j + 8u);
        float32x4_t v3 = vld1q_f32(val + j + 12u);
        float x0a[4] = {x[ci[j]], x[ci[j + 1u]], x[ci[j + 2u]], x[ci[j + 3u]]};
        float x1a[4] = {x[ci[j + 4u]], x[ci[j + 5u]], x[ci[j + 6u]],
                        x[ci[j + 7u]]};
        float x2a[4] = {x[ci[j + 8u]], x[ci[j + 9u]], x[ci[j + 10u]],
                        x[ci[j + 11u]]};
        float x3a[4] = {x[ci[j + 12u]], x[ci[j + 13u]], x[ci[j + 14u]],
                        x[ci[j + 15u]]};
        a0 = vfmaq_f32(a0, v0, vld1q_f32(x0a));
        a1 = vfmaq_f32(a1, v1, vld1q_f32(x1a));
        a2 = vfmaq_f32(a2, v2, vld1q_f32(x2a));
        a3 = vfmaq_f32(a3, v3, vld1q_f32(x3a));
    }
    a0 = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
    float sum = vaddvq_f32(a0);
    for (; j < e; j++) {
        sum = fmaf(val[j], x[ci[j]], sum);
    }
    return sum;
}

static inline float csr_dot_f16(const uint16_t *__restrict val,
                                const uint32_t *__restrict ci,
                                const uint16_t *__restrict x, uint32_t s,
                                uint32_t e)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    uint32_t j = s;
    for (; j + 8u <= e; j += 8u) {
        float32x4_t v0 = vcvt_f32_f16(vld1_f16((const float16_t *)(val + j)));
        float32x4_t v1 =
            vcvt_f32_f16(vld1_f16((const float16_t *)(val + j + 4u)));
        uint16_t x0h[4] = {x[ci[j]], x[ci[j + 1u]], x[ci[j + 2u]],
                           x[ci[j + 3u]]};
        uint16_t x1h[4] = {x[ci[j + 4u]], x[ci[j + 5u]], x[ci[j + 6u]],
                           x[ci[j + 7u]]};
        float32x4_t x0 = vcvt_f32_f16(vld1_f16((const float16_t *)x0h));
        float32x4_t x1 = vcvt_f32_f16(vld1_f16((const float16_t *)x1h));
        a0 = vfmaq_f32(a0, v0, x0);
        a1 = vfmaq_f32(a1, v1, x1);
    }
    float sum = vaddvq_f32(vaddq_f32(a0, a1));
    for (; j < e; j++) {
        sum = fmaf(f16_u16_to_f32(val[j]), f16_u16_to_f32(x[ci[j]]), sum);
    }
    return sum;
}

typedef struct {
    uint32_t row;
    double val_f64;
    float val_f32;
} spmv_seg;

typedef struct {
    bm_sparse_dtype dtype;
    uint32_t r_end, chunks;
    const uint32_t *rp, *ci;
    const void *val, *x;
    void *y;
    double alpha, beta;
    uint32_t nz_lo[BM_POOL_MAX_CHUNKS], nz_hi[BM_POOL_MAX_CHUNKS];
    uint32_t r_lo[BM_POOL_MAX_CHUNKS], r_hi[BM_POOL_MAX_CHUNKS];
    spmv_seg seg[2u * BM_POOL_MAX_CHUNKS];
} spmv_ctx;

static inline void spmv_store_row(bm_sparse_dtype dt, void *y, uint32_t row,
                                  double alpha, double beta, double s64,
                                  float s32)
{
    if (dt == BM_SPARSE_F64) {
        double *yp = y;
        yp[row] = (beta == 0.0) ? (alpha * s64) : fma(beta, yp[row], alpha * s64);
    } else if (dt == BM_SPARSE_F32) {
        float *yp = y;
        float af = (float)alpha;
        float bf = (float)beta;
        yp[row] =
            (bf == 0.0f) ? (af * s32) : fmaf(bf, yp[row], af * s32);
    } else {
        uint16_t *yp = y;
        float af = (float)alpha;
        float bf = (float)beta;
        float v = (bf == 0.0f)
                      ? (af * s32)
                      : fmaf(bf, f16_u16_to_f32(yp[row]), af * s32);
        yp[row] = f32_to_f16_u16(v);
    }
}

static void spmv_worker(void *vctx, uint32_t t, uint32_t total_chunks)
{
    (void)total_chunks;
    spmv_ctx *c = vctx;
    c->seg[2u * t].row = UINT32_MAX;
    c->seg[2u * t + 1u].row = UINT32_MAX;

    uint32_t n0 = c->nz_lo[t];
    uint32_t n1 = c->nz_hi[t];
    uint32_t r0 = c->r_lo[t];
    uint32_t r1 = c->r_hi[t];
    if (r0 >= r1 && n0 >= n1) {
        return;
    }

    if (r0 == r1) {
        // Entire chunk range lies inside one hub row r0.
        if (r0 < c->r_end && n0 < n1) {
            c->seg[2u * t].row = r0;
            if (c->dtype == BM_SPARSE_F64) {
                c->seg[2u * t].val_f64 =
                    csr_dot_f64(c->val, c->ci, c->x, n0, n1);
            } else if (c->dtype == BM_SPARSE_F32) {
                c->seg[2u * t].val_f32 =
                    csr_dot_f32(c->val, c->ci, c->x, n0, n1);
            } else {
                c->seg[2u * t].val_f32 =
                    csr_dot_f16(c->val, c->ci, c->x, n0, n1);
            }
        }
        return;
    }

    uint32_t r = r0;
    if (n0 > c->rp[r0]) {
        uint32_t e = c->rp[r0 + 1u];
        c->seg[2u * t].row = r0;
        if (c->dtype == BM_SPARSE_F64) {
            c->seg[2u * t].val_f64 = csr_dot_f64(c->val, c->ci, c->x, n0, e);
        } else if (c->dtype == BM_SPARSE_F32) {
            c->seg[2u * t].val_f32 = csr_dot_f32(c->val, c->ci, c->x, n0, e);
        } else {
            c->seg[2u * t].val_f32 = csr_dot_f16(c->val, c->ci, c->x, n0, e);
        }
        r++;
    }

    if (c->dtype == BM_SPARSE_F64) {
        const double *val = c->val;
        const double *x = c->x;
        double *y = c->y;
        double alpha = c->alpha;
        double beta = c->beta;
        for (; r < r1; r++) {
            double s = csr_dot_f64(val, c->ci, x, c->rp[r], c->rp[r + 1u]);
            y[r] = (beta == 0.0) ? (alpha * s) : fma(beta, y[r], alpha * s);
        }
    } else if (c->dtype == BM_SPARSE_F32) {
        const float *val = c->val;
        const float *x = c->x;
        float *y = c->y;
        float alpha = (float)c->alpha;
        float beta = (float)c->beta;
        for (; r < r1; r++) {
            float s = csr_dot_f32(val, c->ci, x, c->rp[r], c->rp[r + 1u]);
            y[r] = (beta == 0.0f) ? (alpha * s) : fmaf(beta, y[r], alpha * s);
        }
    } else {
        const uint16_t *val = c->val;
        const uint16_t *x = c->x;
        uint16_t *y = c->y;
        float alpha = (float)c->alpha;
        float beta = (float)c->beta;
        for (; r < r1; r++) {
            float s = csr_dot_f16(val, c->ci, x, c->rp[r], c->rp[r + 1u]);
            float v = (beta == 0.0f)
                          ? (alpha * s)
                          : fmaf(beta, f16_u16_to_f32(y[r]), alpha * s);
            y[r] = f32_to_f16_u16(v);
        }
    }

    if (r1 < c->r_end && n1 > c->rp[r1]) {
        c->seg[2u * t + 1u].row = r1;
        if (c->dtype == BM_SPARSE_F64) {
            c->seg[2u * t + 1u].val_f64 =
                csr_dot_f64(c->val, c->ci, c->x, c->rp[r1], n1);
        } else if (c->dtype == BM_SPARSE_F32) {
            c->seg[2u * t + 1u].val_f32 =
                csr_dot_f32(c->val, c->ci, c->x, c->rp[r1], n1);
        } else {
            c->seg[2u * t + 1u].val_f32 =
                csr_dot_f16(c->val, c->ci, c->x, c->rp[r1], n1);
        }
    }
}

static void run_csr_spmv(bm_cpu_sparse *plan, double alpha, double beta,
                         const void *x, void *y, uint32_t r_start,
                         uint32_t r_count, uint32_t max_threads)
{
    uint32_t r_end = r_start + r_count;
    uint32_t nz_start = plan->row_ptr[r_start];
    uint32_t nz_end = plan->row_ptr[r_end];
    uint32_t nz_slice = nz_end - nz_start;

    uint32_t threads =
        (nz_slice >= 8192u && max_threads > 1u) ? max_threads : 1u;
    if (threads == 1u) {
        spmv_ctx ctx = {
            .dtype = plan->desc.dtype,
            .r_end = r_end,
            .chunks = 1u,
            .rp = plan->row_ptr,
            .ci = plan->col_idx,
            .val = plan->values,
            .x = x,
            .y = y,
            .alpha = alpha,
            .beta = beta,
        };
        ctx.nz_lo[0] = nz_start;
        ctx.nz_hi[0] = nz_end;
        ctx.r_lo[0] = r_start;
        ctx.r_hi[0] = r_end;
        spmv_worker(&ctx, 0u, 1u);
        return;
    }

    // Use work-stealing chunks (4x threads on large matrices, capped at
    // BM_POOL_MAX_CHUNKS) so any preempted or late-waking worker never stalls
    // the call while keeping chunk-order boundary reduction bit-deterministic.
    uint32_t chunks =
        (nz_slice >= 131072u) ? (threads * 4u)
                              : (nz_slice >= 32768u ? (threads * 2u) : threads);
    if (chunks > BM_POOL_MAX_CHUNKS) {
        chunks = BM_POOL_MAX_CHUNKS;
    }

    spmv_ctx ctx = {
        .dtype = plan->desc.dtype,
        .r_end = r_end,
        .chunks = chunks,
        .rp = plan->row_ptr,
        .ci = plan->col_idx,
        .val = plan->values,
        .x = x,
        .y = y,
        .alpha = alpha,
        .beta = beta,
    };
    for (uint32_t c = 0u; c < chunks; c++) {
        ctx.nz_lo[c] =
            nz_start + (uint32_t)(((uint64_t)nz_slice * c) / (uint64_t)chunks);
        ctx.nz_hi[c] =
            nz_start +
            (uint32_t)(((uint64_t)nz_slice * (c + 1u)) / (uint64_t)chunks);
        ctx.r_lo[c] =
            (c == 0u) ? r_start
                      : find_row_for_nz(plan->row_ptr, r_start, r_end,
                                        ctx.nz_lo[c]);
    }
    for (uint32_t c = 0u; c < chunks; c++) {
        ctx.r_hi[c] = (c + 1u == chunks) ? r_end : ctx.r_lo[c + 1u];
    }

    bm_pool_run(spmv_worker, &ctx, threads, chunks);

    // Deterministic left-to-right merge of split boundary rows by chunk order.
    uint32_t cur = UINT32_MAX;
    double acc64 = 0.0;
    float acc32 = 0.0f;
    for (uint32_t i = 0u; i < 2u * chunks; i++) {
        uint32_t row = ctx.seg[i].row;
        if (row == UINT32_MAX) {
            continue;
        }
        if (row == cur) {
            acc64 += ctx.seg[i].val_f64;
            acc32 += ctx.seg[i].val_f32;
        } else {
            if (cur != UINT32_MAX) {
                spmv_store_row(plan->desc.dtype, y, cur, alpha, beta, acc64,
                               acc32);
            }
            cur = row;
            acc64 = ctx.seg[i].val_f64;
            acc32 = ctx.seg[i].val_f32;
        }
    }
    if (cur != UINT32_MAX) {
        spmv_store_row(plan->desc.dtype, y, cur, alpha, beta, acc64, acc32);
    }
}

// ---------------------------------------------------------------------------
// 10-Core NEON CSR SpMM (n > 1; FP64, FP32, FP16 strict acc_f32)
// ---------------------------------------------------------------------------

static void csr_spmm_row_f32(const float *val, const uint32_t *ci, uint32_t s,
                             uint32_t e, const float *b, float *crow,
                             uint32_t n, float alpha, float beta)
{
    uint32_t j = 0u;
    float32x4_t av_alpha = vdupq_n_f32(alpha);
    float32x4_t bv_beta = vdupq_n_f32(beta);
    for (; j + 32u <= n; j += 32u) {
        float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
        float32x4_t c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
        float32x4_t c4 = vdupq_n_f32(0.0f), c5 = vdupq_n_f32(0.0f);
        float32x4_t c6 = vdupq_n_f32(0.0f), c7 = vdupq_n_f32(0.0f);
        for (uint32_t p = s; p < e; p++) {
            float32x4_t av = vdupq_n_f32(val[p]);
            const float *br = b + (size_t)ci[p] * n + j;
            c0 = vfmaq_f32(c0, av, vld1q_f32(br + 0u));
            c1 = vfmaq_f32(c1, av, vld1q_f32(br + 4u));
            c2 = vfmaq_f32(c2, av, vld1q_f32(br + 8u));
            c3 = vfmaq_f32(c3, av, vld1q_f32(br + 12u));
            c4 = vfmaq_f32(c4, av, vld1q_f32(br + 16u));
            c5 = vfmaq_f32(c5, av, vld1q_f32(br + 20u));
            c6 = vfmaq_f32(c6, av, vld1q_f32(br + 24u));
            c7 = vfmaq_f32(c7, av, vld1q_f32(br + 28u));
        }
        c0 = vmulq_f32(c0, av_alpha);
        c1 = vmulq_f32(c1, av_alpha);
        c2 = vmulq_f32(c2, av_alpha);
        c3 = vmulq_f32(c3, av_alpha);
        c4 = vmulq_f32(c4, av_alpha);
        c5 = vmulq_f32(c5, av_alpha);
        c6 = vmulq_f32(c6, av_alpha);
        c7 = vmulq_f32(c7, av_alpha);
        if (beta != 0.0f) {
            c0 = vfmaq_f32(c0, bv_beta, vld1q_f32(crow + j + 0u));
            c1 = vfmaq_f32(c1, bv_beta, vld1q_f32(crow + j + 4u));
            c2 = vfmaq_f32(c2, bv_beta, vld1q_f32(crow + j + 8u));
            c3 = vfmaq_f32(c3, bv_beta, vld1q_f32(crow + j + 12u));
            c4 = vfmaq_f32(c4, bv_beta, vld1q_f32(crow + j + 16u));
            c5 = vfmaq_f32(c5, bv_beta, vld1q_f32(crow + j + 20u));
            c6 = vfmaq_f32(c6, bv_beta, vld1q_f32(crow + j + 24u));
            c7 = vfmaq_f32(c7, bv_beta, vld1q_f32(crow + j + 28u));
        }
        vst1q_f32(crow + j + 0u, c0);
        vst1q_f32(crow + j + 4u, c1);
        vst1q_f32(crow + j + 8u, c2);
        vst1q_f32(crow + j + 12u, c3);
        vst1q_f32(crow + j + 16u, c4);
        vst1q_f32(crow + j + 20u, c5);
        vst1q_f32(crow + j + 24u, c6);
        vst1q_f32(crow + j + 28u, c7);
    }
    for (; j + 4u <= n; j += 4u) {
        float32x4_t c0 = vdupq_n_f32(0.0f);
        for (uint32_t p = s; p < e; p++) {
            c0 = vfmaq_f32(c0, vdupq_n_f32(val[p]),
                           vld1q_f32(b + (size_t)ci[p] * n + j));
        }
        c0 = vmulq_f32(c0, av_alpha);
        if (beta != 0.0f) {
            c0 = vfmaq_f32(c0, bv_beta, vld1q_f32(crow + j));
        }
        vst1q_f32(crow + j, c0);
    }
    for (; j < n; j++) {
        float acc = 0.0f;
        for (uint32_t p = s; p < e; p++) {
            acc = fmaf(val[p], b[(size_t)ci[p] * n + j], acc);
        }
        crow[j] =
            (beta == 0.0f) ? (alpha * acc) : fmaf(beta, crow[j], alpha * acc);
    }
}

static void csr_spmm_row_f16(const uint16_t *val, const uint32_t *ci,
                             uint32_t s, uint32_t e, const uint16_t *b,
                             uint16_t *crow, uint32_t n, float alpha,
                             float beta)
{
    uint32_t j = 0u;
    float32x4_t av_alpha = vdupq_n_f32(alpha);
    float32x4_t bv_beta = vdupq_n_f32(beta);
    for (; j + 32u <= n; j += 32u) {
        float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
        float32x4_t c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
        float32x4_t c4 = vdupq_n_f32(0.0f), c5 = vdupq_n_f32(0.0f);
        float32x4_t c6 = vdupq_n_f32(0.0f), c7 = vdupq_n_f32(0.0f);
        for (uint32_t p = s; p < e; p++) {
            float32x4_t av = vdupq_n_f32(f16_u16_to_f32(val[p]));
            const float16_t *br = (const float16_t *)(b + (size_t)ci[p] * n + j);
            c0 = vfmaq_f32(c0, av, vcvt_f32_f16(vld1_f16(br + 0u)));
            c1 = vfmaq_f32(c1, av, vcvt_f32_f16(vld1_f16(br + 4u)));
            c2 = vfmaq_f32(c2, av, vcvt_f32_f16(vld1_f16(br + 8u)));
            c3 = vfmaq_f32(c3, av, vcvt_f32_f16(vld1_f16(br + 12u)));
            c4 = vfmaq_f32(c4, av, vcvt_f32_f16(vld1_f16(br + 16u)));
            c5 = vfmaq_f32(c5, av, vcvt_f32_f16(vld1_f16(br + 20u)));
            c6 = vfmaq_f32(c6, av, vcvt_f32_f16(vld1_f16(br + 24u)));
            c7 = vfmaq_f32(c7, av, vcvt_f32_f16(vld1_f16(br + 28u)));
        }
        c0 = vmulq_f32(c0, av_alpha);
        c1 = vmulq_f32(c1, av_alpha);
        c2 = vmulq_f32(c2, av_alpha);
        c3 = vmulq_f32(c3, av_alpha);
        c4 = vmulq_f32(c4, av_alpha);
        c5 = vmulq_f32(c5, av_alpha);
        c6 = vmulq_f32(c6, av_alpha);
        c7 = vmulq_f32(c7, av_alpha);
        float16_t *cd = (float16_t *)(crow + j);
        if (beta != 0.0f) {
            c0 = vfmaq_f32(c0, bv_beta, vcvt_f32_f16(vld1_f16(cd + 0u)));
            c1 = vfmaq_f32(c1, bv_beta, vcvt_f32_f16(vld1_f16(cd + 4u)));
            c2 = vfmaq_f32(c2, bv_beta, vcvt_f32_f16(vld1_f16(cd + 8u)));
            c3 = vfmaq_f32(c3, bv_beta, vcvt_f32_f16(vld1_f16(cd + 12u)));
            c4 = vfmaq_f32(c4, bv_beta, vcvt_f32_f16(vld1_f16(cd + 16u)));
            c5 = vfmaq_f32(c5, bv_beta, vcvt_f32_f16(vld1_f16(cd + 20u)));
            c6 = vfmaq_f32(c6, bv_beta, vcvt_f32_f16(vld1_f16(cd + 24u)));
            c7 = vfmaq_f32(c7, bv_beta, vcvt_f32_f16(vld1_f16(cd + 28u)));
        }
        vst1_f16(cd + 0u, vcvt_f16_f32(c0));
        vst1_f16(cd + 4u, vcvt_f16_f32(c1));
        vst1_f16(cd + 8u, vcvt_f16_f32(c2));
        vst1_f16(cd + 12u, vcvt_f16_f32(c3));
        vst1_f16(cd + 16u, vcvt_f16_f32(c4));
        vst1_f16(cd + 20u, vcvt_f16_f32(c5));
        vst1_f16(cd + 24u, vcvt_f16_f32(c6));
        vst1_f16(cd + 28u, vcvt_f16_f32(c7));
    }
    for (; j + 4u <= n; j += 4u) {
        float32x4_t c0 = vdupq_n_f32(0.0f);
        for (uint32_t p = s; p < e; p++) {
            const float16_t *br = (const float16_t *)(b + (size_t)ci[p] * n + j);
            c0 = vfmaq_f32(c0, vdupq_n_f32(f16_u16_to_f32(val[p])),
                           vcvt_f32_f16(vld1_f16(br)));
        }
        c0 = vmulq_f32(c0, av_alpha);
        float16_t *cd = (float16_t *)(crow + j);
        if (beta != 0.0f) {
            c0 = vfmaq_f32(c0, bv_beta, vcvt_f32_f16(vld1_f16(cd)));
        }
        vst1_f16(cd, vcvt_f16_f32(c0));
    }
    for (; j < n; j++) {
        float acc = 0.0f;
        for (uint32_t p = s; p < e; p++) {
            acc = fmaf(f16_u16_to_f32(val[p]),
                       f16_u16_to_f32(b[(size_t)ci[p] * n + j]), acc);
        }
        float v = (beta == 0.0f)
                      ? (alpha * acc)
                      : fmaf(beta, f16_u16_to_f32(crow[j]), alpha * acc);
        crow[j] = f32_to_f16_u16(v);
    }
}

static void csr_spmm_row_f64(const double *val, const uint32_t *ci, uint32_t s,
                             uint32_t e, const double *b, double *crow,
                             uint32_t n, double alpha, double beta)
{
    uint32_t j = 0u;
    float64x2_t av_alpha = vdupq_n_f64(alpha);
    float64x2_t bv_beta = vdupq_n_f64(beta);
    for (; j + 16u <= n; j += 16u) {
        float64x2_t c0 = vdupq_n_f64(0.0), c1 = vdupq_n_f64(0.0);
        float64x2_t c2 = vdupq_n_f64(0.0), c3 = vdupq_n_f64(0.0);
        float64x2_t c4 = vdupq_n_f64(0.0), c5 = vdupq_n_f64(0.0);
        float64x2_t c6 = vdupq_n_f64(0.0), c7 = vdupq_n_f64(0.0);
        for (uint32_t p = s; p < e; p++) {
            float64x2_t av = vdupq_n_f64(val[p]);
            const double *br = b + (size_t)ci[p] * n + j;
            c0 = vfmaq_f64(c0, av, vld1q_f64(br + 0u));
            c1 = vfmaq_f64(c1, av, vld1q_f64(br + 2u));
            c2 = vfmaq_f64(c2, av, vld1q_f64(br + 4u));
            c3 = vfmaq_f64(c3, av, vld1q_f64(br + 6u));
            c4 = vfmaq_f64(c4, av, vld1q_f64(br + 8u));
            c5 = vfmaq_f64(c5, av, vld1q_f64(br + 10u));
            c6 = vfmaq_f64(c6, av, vld1q_f64(br + 12u));
            c7 = vfmaq_f64(c7, av, vld1q_f64(br + 14u));
        }
        c0 = vmulq_f64(c0, av_alpha);
        c1 = vmulq_f64(c1, av_alpha);
        c2 = vmulq_f64(c2, av_alpha);
        c3 = vmulq_f64(c3, av_alpha);
        c4 = vmulq_f64(c4, av_alpha);
        c5 = vmulq_f64(c5, av_alpha);
        c6 = vmulq_f64(c6, av_alpha);
        c7 = vmulq_f64(c7, av_alpha);
        if (beta != 0.0) {
            c0 = vfmaq_f64(c0, bv_beta, vld1q_f64(crow + j + 0u));
            c1 = vfmaq_f64(c1, bv_beta, vld1q_f64(crow + j + 2u));
            c2 = vfmaq_f64(c2, bv_beta, vld1q_f64(crow + j + 4u));
            c3 = vfmaq_f64(c3, bv_beta, vld1q_f64(crow + j + 6u));
            c4 = vfmaq_f64(c4, bv_beta, vld1q_f64(crow + j + 8u));
            c5 = vfmaq_f64(c5, bv_beta, vld1q_f64(crow + j + 10u));
            c6 = vfmaq_f64(c6, bv_beta, vld1q_f64(crow + j + 12u));
            c7 = vfmaq_f64(c7, bv_beta, vld1q_f64(crow + j + 14u));
        }
        vst1q_f64(crow + j + 0u, c0);
        vst1q_f64(crow + j + 2u, c1);
        vst1q_f64(crow + j + 4u, c2);
        vst1q_f64(crow + j + 6u, c3);
        vst1q_f64(crow + j + 8u, c4);
        vst1q_f64(crow + j + 10u, c5);
        vst1q_f64(crow + j + 12u, c6);
        vst1q_f64(crow + j + 14u, c7);
    }
    for (; j < n; j++) {
        double acc = 0.0;
        for (uint32_t p = s; p < e; p++) {
            acc = fma(val[p], b[(size_t)ci[p] * n + j], acc);
        }
        crow[j] =
            (beta == 0.0) ? (alpha * acc) : fma(beta, crow[j], alpha * acc);
    }
}

typedef struct {
    bm_sparse_dtype dtype;
    uint32_t n, parts;
    const uint32_t *rp, *ci;
    const void *val, *b;
    void *c;
    double alpha, beta;
    uint32_t r_lo[SPARSE_MAX_THREADS], r_hi[SPARSE_MAX_THREADS];
    // Optional hub-row parallel split when one row dominates the slice.
    uint32_t hub_row;
    void *hub_partials;
} csr_spmm_ctx;

static void csr_spmm_worker(void *vctx, uint32_t t)
{
    csr_spmm_ctx *ctx = vctx;
    uint32_t r0 = ctx->r_lo[t];
    uint32_t r1 = ctx->r_hi[t];
    uint32_t n = ctx->n;
    for (uint32_t r = r0; r < r1; r++) {
        if (r == ctx->hub_row) {
            continue;
        }
        uint32_t s = ctx->rp[r];
        uint32_t e = ctx->rp[r + 1u];
        if (ctx->dtype == BM_SPARSE_F32) {
            csr_spmm_row_f32(ctx->val, ctx->ci, s, e, ctx->b,
                             (float *)ctx->c + (size_t)r * n, n,
                             (float)ctx->alpha, (float)ctx->beta);
        } else if (ctx->dtype == BM_SPARSE_F16) {
            csr_spmm_row_f16(ctx->val, ctx->ci, s, e, ctx->b,
                             (uint16_t *)ctx->c + (size_t)r * n, n,
                             (float)ctx->alpha, (float)ctx->beta);
        } else {
            csr_spmm_row_f64(ctx->val, ctx->ci, s, e, ctx->b,
                             (double *)ctx->c + (size_t)r * n, n, ctx->alpha,
                             ctx->beta);
        }
    }
}

static void csr_spmm_hub_worker(void *vctx, uint32_t t)
{
    csr_spmm_ctx *ctx = vctx;
    uint32_t s0 = ctx->rp[ctx->hub_row];
    uint32_t len = ctx->rp[ctx->hub_row + 1u] - s0;
    uint32_t s = s0 + (uint32_t)(((uint64_t)len * t) / ctx->parts);
    uint32_t e = s0 + (uint32_t)(((uint64_t)len * (t + 1u)) / ctx->parts);
    uint32_t n = ctx->n;
    if (ctx->dtype == BM_SPARSE_F64) {
        double *dst = (double *)ctx->hub_partials + (size_t)t * n;
        csr_spmm_row_f64(ctx->val, ctx->ci, s, e, ctx->b, dst, n, 1.0, 0.0);
    } else if (ctx->dtype == BM_SPARSE_F32) {
        float *dst = (float *)ctx->hub_partials + (size_t)t * n;
        csr_spmm_row_f32(ctx->val, ctx->ci, s, e, ctx->b, dst, n, 1.0f, 0.0f);
    } else {
        // Strict float32 partials for FP16 hub row!
        float *dst = (float *)ctx->hub_partials + (size_t)t * n;
        const uint16_t *val = ctx->val;
        const uint16_t *b = ctx->b;
        for (uint32_t j = 0u; j < n; j++) {
            dst[j] = 0.0f;
        }
        for (uint32_t p = s; p < e; p++) {
            float av = f16_u16_to_f32(val[p]);
            const uint16_t *br = b + (size_t)ctx->ci[p] * n;
            uint32_t j = 0u;
            float32x4_t av4 = vdupq_n_f32(av);
            for (; j + 4u <= n; j += 4u) {
                float32x4_t bv =
                    vcvt_f32_f16(vld1_f16((const float16_t *)(br + j)));
                vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), av4, bv));
            }
            for (; j < n; j++) {
                dst[j] = fmaf(av, f16_u16_to_f32(br[j]), dst[j]);
            }
        }
    }
}

static bm_status run_csr_spmm(bm_cpu_sparse *plan, double alpha, double beta,
                              const void *b, void *c, uint32_t r_start,
                              uint32_t r_count, uint32_t max_threads)
{
    uint32_t r_end = r_start + r_count;
    uint32_t n = plan->desc.n;
    uint32_t nz_start = plan->row_ptr[r_start];
    uint32_t nz_end = plan->row_ptr[r_end];
    uint32_t nz_slice = nz_end - nz_start;
    uint64_t work = (uint64_t)nz_slice * (uint64_t)n;

    uint32_t parts = (work >= 32768ull && max_threads > 1u) ? max_threads : 1u;

    // Detect any dominant power-law hub row (> 40% of slice work) so it can be
    // split across all cores along its nonzero list.
    uint32_t hub_row = UINT32_MAX;
    if (parts > 1u && nz_slice >= 4096u) {
        uint32_t max_d = 0u;
        uint32_t max_r = UINT32_MAX;
        for (uint32_t r = r_start; r < r_end; r++) {
            uint32_t d = plan->row_ptr[r + 1u] - plan->row_ptr[r];
            if (d > max_d) {
                max_d = d;
                max_r = r;
            }
        }
        if ((uint64_t)max_d * 5ull > (uint64_t)nz_slice * 2ull) {
            hub_row = max_r;
        }
    }

    csr_spmm_ctx ctx = {
        .dtype = plan->desc.dtype,
        .n = n,
        .parts = parts,
        .rp = plan->row_ptr,
        .ci = plan->col_idx,
        .val = plan->values,
        .b = b,
        .c = c,
        .alpha = alpha,
        .beta = beta,
        .hub_row = hub_row,
        .hub_partials = NULL,
    };

    if (parts == 1u) {
        ctx.r_lo[0] = r_start;
        ctx.r_hi[0] = r_end;
        ctx.hub_row = UINT32_MAX;
        csr_spmm_worker(&ctx, 0u);
        return BM_OK;
    }

    // Partition non-hub rows by NNZ balance.
    uint32_t rem_nz =
        nz_slice - (hub_row != UINT32_MAX
                        ? (plan->row_ptr[hub_row + 1u] - plan->row_ptr[hub_row])
                        : 0u);
    uint32_t cur_r = r_start;
    uint32_t acc = 0u;
    for (uint32_t t = 0u; t < parts; t++) {
        ctx.r_lo[t] = cur_r;
        if (t + 1u == parts) {
            cur_r = r_end;
        } else {
            uint32_t target =
                (uint32_t)(((uint64_t)rem_nz * (t + 1u)) / (uint64_t)parts);
            while (cur_r < r_end && acc < target) {
                if (cur_r != hub_row) {
                    acc += plan->row_ptr[cur_r + 1u] - plan->row_ptr[cur_r];
                }
                cur_r++;
            }
        }
        ctx.r_hi[t] = cur_r;
    }
    bm_sme_pool_run(csr_spmm_worker, &ctx, parts);

    if (hub_row != UINT32_MAX) {
        size_t part_eb =
            (plan->desc.dtype == BM_SPARSE_F64) ? sizeof(double) : sizeof(float);
        size_t need = 0u;
        if (mul_size_ovf(parts, n, &need) ||
            mul_size_ovf(need, part_eb, &need)) {
            return BM_ERR_RANGE;
        }
        bm_status st = ensure_hub_buf(plan, need);
        if (st != BM_OK) {
            return st;
        }
        ctx.hub_partials = plan->hub_buf;
        bm_sme_pool_run(csr_spmm_hub_worker, &ctx, parts);

        if (plan->desc.dtype == BM_SPARSE_F64) {
            double *crow = (double *)c + (size_t)hub_row * n;
            const double *hp = ctx.hub_partials;
            for (uint32_t j = 0u; j < n; j++) {
                double s = 0.0;
                for (uint32_t t = 0u; t < parts; t++) {
                    s += hp[(size_t)t * n + j];
                }
                crow[j] = (beta == 0.0) ? (alpha * s)
                                        : fma(beta, crow[j], alpha * s);
            }
        } else if (plan->desc.dtype == BM_SPARSE_F32) {
            float *crow = (float *)c + (size_t)hub_row * n;
            const float *hp = ctx.hub_partials;
            float af = (float)alpha;
            float bf = (float)beta;
            for (uint32_t j = 0u; j < n; j++) {
                float s = 0.0f;
                for (uint32_t t = 0u; t < parts; t++) {
                    s += hp[(size_t)t * n + j];
                }
                crow[j] =
                    (bf == 0.0f) ? (af * s) : fmaf(bf, crow[j], af * s);
            }
        } else {
            uint16_t *crow = (uint16_t *)c + (size_t)hub_row * n;
            const float *hp = ctx.hub_partials;
            float af = (float)alpha;
            float bf = (float)beta;
            for (uint32_t j = 0u; j < n; j++) {
                float s = 0.0f;
                for (uint32_t t = 0u; t < parts; t++) {
                    s += hp[(size_t)t * n + j];
                }
                float v = (bf == 0.0f)
                              ? (af * s)
                              : fmaf(bf, f16_u16_to_f32(crow[j]), af * s);
                crow[j] = f32_to_f16_u16(v);
            }
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Normal-mode NEON BSR fallback & small-N path (bs in {8, 16, 32})
// ---------------------------------------------------------------------------

typedef struct {
    bm_sparse_dtype dtype;
    uint32_t bs, n, parts;
    const uint32_t *rp, *ci;
    const void *val, *b;
    void *c;
    double alpha, beta;
    uint32_t br_lo[SPARSE_MAX_THREADS], br_hi[SPARSE_MAX_THREADS];
} bsr_neon_ctx;

static void bsr_neon_worker(void *vctx, uint32_t t)
{
    bsr_neon_ctx *ctx = vctx;
    uint32_t bs = ctx->bs;
    uint32_t n = ctx->n;
    size_t blk_el = (size_t)bs * bs;

    for (uint32_t br = ctx->br_lo[t]; br < ctx->br_hi[t]; br++) {
        uint32_t s = ctx->rp[br];
        uint32_t e = ctx->rp[br + 1u];
        uint32_t row0 = br * bs;

        if (ctx->dtype == BM_SPARSE_F32) {
            const float *av = ctx->val;
            const float *B = ctx->b;
            float *C = ctx->c;
            float af = (float)ctx->alpha;
            float bf = (float)ctx->beta;
            for (uint32_t lr = 0u; lr < bs; lr++) {
                float *crow = C + (size_t)(row0 + lr) * n;
                uint32_t j = 0u;
                for (; j + 4u <= n; j += 4u) {
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (uint32_t p = s; p < e; p++) {
                        const float *ar = av + (size_t)p * blk_el + (size_t)lr * bs;
                        const float *bb = B + (size_t)(ctx->ci[p] * bs) * n + j;
                        for (uint32_t lk = 0u; lk < bs; lk++) {
                            acc = vfmaq_f32(acc, vdupq_n_f32(ar[lk]),
                                            vld1q_f32(bb + (size_t)lk * n));
                        }
                    }
                    acc = vmulq_f32(acc, vdupq_n_f32(af));
                    if (bf != 0.0f) {
                        acc = vfmaq_f32(acc, vdupq_n_f32(bf),
                                        vld1q_f32(crow + j));
                    }
                    vst1q_f32(crow + j, acc);
                }
                for (; j < n; j++) {
                    float acc = 0.0f;
                    for (uint32_t p = s; p < e; p++) {
                        const float *ar =
                            av + (size_t)p * blk_el + (size_t)lr * bs;
                        const float *bb = B + (size_t)(ctx->ci[p] * bs) * n + j;
                        for (uint32_t lk = 0u; lk < bs; lk++) {
                            acc = fmaf(ar[lk], bb[(size_t)lk * n], acc);
                        }
                    }
                    crow[j] = (bf == 0.0f) ? (af * acc)
                                           : fmaf(bf, crow[j], af * acc);
                }
            }
        } else if (ctx->dtype == BM_SPARSE_F16) {
            const uint16_t *av = ctx->val;
            const uint16_t *B = ctx->b;
            uint16_t *C = ctx->c;
            float af = (float)ctx->alpha;
            float bf = (float)ctx->beta;
            for (uint32_t lr = 0u; lr < bs; lr++) {
                uint16_t *crow = C + (size_t)(row0 + lr) * n;
                uint32_t j = 0u;
                for (; j + 4u <= n; j += 4u) {
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (uint32_t p = s; p < e; p++) {
                        const uint16_t *ar =
                            av + (size_t)p * blk_el + (size_t)lr * bs;
                        const uint16_t *bb =
                            B + (size_t)(ctx->ci[p] * bs) * n + j;
                        for (uint32_t lk = 0u; lk < bs; lk++) {
                            float32x4_t a4 = vdupq_n_f32(f16_u16_to_f32(ar[lk]));
                            float32x4_t b4 = vcvt_f32_f16(vld1_f16(
                                (const float16_t *)(bb + (size_t)lk * n)));
                            acc = vfmaq_f32(acc, a4, b4);
                        }
                    }
                    acc = vmulq_f32(acc, vdupq_n_f32(af));
                    float16_t *cd = (float16_t *)(crow + j);
                    if (bf != 0.0f) {
                        acc = vfmaq_f32(acc, vdupq_n_f32(bf),
                                        vcvt_f32_f16(vld1_f16(cd)));
                    }
                    vst1_f16(cd, vcvt_f16_f32(acc));
                }
                for (; j < n; j++) {
                    float acc = 0.0f;
                    for (uint32_t p = s; p < e; p++) {
                        const uint16_t *ar =
                            av + (size_t)p * blk_el + (size_t)lr * bs;
                        const uint16_t *bb =
                            B + (size_t)(ctx->ci[p] * bs) * n + j;
                        for (uint32_t lk = 0u; lk < bs; lk++) {
                            acc = fmaf(f16_u16_to_f32(ar[lk]),
                                       f16_u16_to_f32(bb[(size_t)lk * n]), acc);
                        }
                    }
                    float v = (bf == 0.0f)
                                  ? (af * acc)
                                  : fmaf(bf, f16_u16_to_f32(crow[j]), af * acc);
                    crow[j] = f32_to_f16_u16(v);
                }
            }
        } else {
            const double *av = ctx->val;
            const double *B = ctx->b;
            double *C = ctx->c;
            double ad = ctx->alpha;
            double bd = ctx->beta;
            for (uint32_t lr = 0u; lr < bs; lr++) {
                double *crow = C + (size_t)(row0 + lr) * n;
                uint32_t j = 0u;
                for (; j + 2u <= n; j += 2u) {
                    float64x2_t acc = vdupq_n_f64(0.0);
                    for (uint32_t p = s; p < e; p++) {
                        const double *ar =
                            av + (size_t)p * blk_el + (size_t)lr * bs;
                        const double *bb =
                            B + (size_t)(ctx->ci[p] * bs) * n + j;
                        for (uint32_t lk = 0u; lk < bs; lk++) {
                            acc = vfmaq_f64(acc, vdupq_n_f64(ar[lk]),
                                            vld1q_f64(bb + (size_t)lk * n));
                        }
                    }
                    acc = vmulq_f64(acc, vdupq_n_f64(ad));
                    if (bd != 0.0) {
                        acc = vfmaq_f64(acc, vdupq_n_f64(bd),
                                        vld1q_f64(crow + j));
                    }
                    vst1q_f64(crow + j, acc);
                }
                for (; j < n; j++) {
                    double acc = 0.0;
                    for (uint32_t p = s; p < e; p++) {
                        const double *ar =
                            av + (size_t)p * blk_el + (size_t)lr * bs;
                        const double *bb =
                            B + (size_t)(ctx->ci[p] * bs) * n + j;
                        for (uint32_t lk = 0u; lk < bs; lk++) {
                            acc = fma(ar[lk], bb[(size_t)lk * n], acc);
                        }
                    }
                    crow[j] = (bd == 0.0) ? (ad * acc)
                                          : fma(bd, crow[j], ad * acc);
                }
            }
        }
    }
}

static void partition_block_rows_nnz(const uint32_t *rp, uint32_t br_start,
                                     uint32_t br_end, uint32_t parts,
                                     uint32_t *lo, uint32_t *hi)
{
    uint32_t nz0 = rp[br_start];
    uint32_t nz_tot = rp[br_end] - nz0;
    uint32_t cur = br_start;
    for (uint32_t t = 0u; t < parts; t++) {
        lo[t] = cur;
        if (t + 1u == parts) {
            cur = br_end;
        } else {
            uint32_t target =
                nz0 + (uint32_t)(((uint64_t)nz_tot * (t + 1u)) / parts);
            while (cur < br_end && rp[cur] < target) {
                cur++;
            }
        }
        hi[t] = cur;
    }
}

static void run_bsr_neon(bm_cpu_sparse *plan, double alpha, double beta,
                         const void *b, void *c, uint32_t br_start,
                         uint32_t br_end, uint32_t max_threads)
{
    uint32_t br_cnt = br_end - br_start;
    uint32_t nz_slice = plan->row_ptr[br_end] - plan->row_ptr[br_start];
    uint32_t bs = plan->desc.block_size;
    uint64_t flops =
        2ull * (uint64_t)nz_slice * (uint64_t)bs * bs * plan->desc.n;
    uint32_t parts = (flops >= 65536ull && br_cnt >= 2u && max_threads > 1u)
                         ? max_threads
                         : 1u;
    if (parts > br_cnt) {
        parts = br_cnt;
    }
    bsr_neon_ctx ctx = {
        .dtype = plan->desc.dtype,
        .bs = bs,
        .n = plan->desc.n,
        .parts = parts,
        .rp = plan->row_ptr,
        .ci = plan->col_idx,
        .val = plan->values,
        .b = b,
        .c = c,
        .alpha = alpha,
        .beta = beta,
    };
    partition_block_rows_nnz(plan->row_ptr, br_start, br_end, parts, ctx.br_lo,
                             ctx.br_hi);
    if (parts == 1u) {
        bsr_neon_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(bsr_neon_worker, &ctx, parts);
    }
}

// ---------------------------------------------------------------------------
// SME2 FMOPA BSR SpMM with 2-Slot Double-Buffered Async NEON B-Pack Ring
// ---------------------------------------------------------------------------

// Normal-mode NEON packers for B strips: pack only active block-columns
// active_cols[0..active_kb) for columns [j_strip, j_strip + strip_w).
// Zero-pads any trailing columns up to ncb * sub_n.
static void pack_b_strip_f32_range(const float *B, float *Bp, uint32_t n,
                                   uint32_t bs, uint32_t sub_n,
                                   const uint32_t *active_cols, uint32_t k0,
                                   uint32_t k1, uint32_t j_strip,
                                   uint32_t strip_w, uint32_t ncb)
{
    const size_t blk_stride = (size_t)bs * sub_n;
    uint32_t full_jb = strip_w / sub_n;
    uint32_t tail_valid = strip_w - full_jb * sub_n;
    for (uint32_t ac = k0; ac < k1; ac++) {
        uint32_t cb = active_cols[ac];
        const float *src_cb = B + (size_t)(cb * bs) * n + j_strip;
        float *dst_cb = Bp + (size_t)ac * ncb * blk_stride;
        for (uint32_t k = 0u; k < bs; k++) {
            const float *sr = src_cb + (size_t)k * n;
            size_t koff = (size_t)k * sub_n;
            for (uint32_t jb = 0u; jb < full_jb; jb++) {
                const float *s = sr + (size_t)jb * sub_n;
                float *dr = dst_cb + (size_t)jb * blk_stride + koff;
                for (uint32_t c = 0u; c < sub_n; c += 16u) {
                    vst1q_f32(dr + c + 0u, vld1q_f32(s + c + 0u));
                    vst1q_f32(dr + c + 4u, vld1q_f32(s + c + 4u));
                    vst1q_f32(dr + c + 8u, vld1q_f32(s + c + 8u));
                    vst1q_f32(dr + c + 12u, vld1q_f32(s + c + 12u));
                }
            }
            if (full_jb < ncb) {
                const float *s = sr + (size_t)full_jb * sub_n;
                float *dr = dst_cb + (size_t)full_jb * blk_stride + koff;
                if (tail_valid > 0u) {
                    memcpy(dr, s, (size_t)tail_valid * sizeof(float));
                }
                memset(dr + tail_valid, 0,
                       (size_t)(sub_n - tail_valid) * sizeof(float));
            }
        }
    }
}

static inline void pack_b_f16_pair_vec(uint16_t *dst, const uint16_t *r0,
                                       const uint16_t *r1, uint32_t sub_n)
{
    for (uint32_t c = 0u; c < sub_n; c += 8u) {
        uint16x8_t a = vld1q_u16(r0 + c);
        uint16x8_t b = vld1q_u16(r1 + c);
        vst1q_u16(dst + 2u * c, vzip1q_u16(a, b));
        vst1q_u16(dst + 2u * c + 8u, vzip2q_u16(a, b));
    }
}

static void pack_b_strip_f16_range(const uint16_t *B, uint16_t *Bp, uint32_t n,
                                   uint32_t bs, uint32_t sub_n,
                                   const uint32_t *active_cols, uint32_t k0,
                                   uint32_t k1, uint32_t j_strip,
                                   uint32_t strip_w, uint32_t ncb)
{
    const uint32_t k_pairs = bs / 2u;
    const size_t blk_stride = (size_t)bs * sub_n;
    uint32_t full_jb = strip_w / sub_n;
    uint32_t tail_valid = strip_w - full_jb * sub_n;
    for (uint32_t ac = k0; ac < k1; ac++) {
        uint32_t cb = active_cols[ac];
        const uint16_t *src_cb = B + (size_t)(cb * bs) * n + j_strip;
        uint16_t *dst_cb = Bp + (size_t)ac * ncb * blk_stride;
        for (uint32_t kp = 0u; kp < k_pairs; kp++) {
            const uint16_t *r0 = src_cb + (size_t)(2u * kp) * n;
            const uint16_t *r1 = src_cb + (size_t)(2u * kp + 1u) * n;
            size_t koff = (size_t)kp * (2u * sub_n);
            for (uint32_t jb = 0u; jb < full_jb; jb++) {
                size_t joff = (size_t)jb * sub_n;
                pack_b_f16_pair_vec(dst_cb + (size_t)jb * blk_stride + koff,
                                    r0 + joff, r1 + joff, sub_n);
            }
            if (full_jb < ncb) {
                size_t joff = (size_t)full_jb * sub_n;
                uint16_t *dr = dst_cb + (size_t)full_jb * blk_stride + koff;
                for (uint32_t c = 0u; c < tail_valid; c++) {
                    dr[2u * c] = r0[joff + c];
                    dr[2u * c + 1u] = r1[joff + c];
                }
                if (tail_valid < sub_n) {
                    memset(dr + 2u * tail_valid, 0,
                           (size_t)(sub_n - tail_valid) * 2u *
                               sizeof(uint16_t));
                }
            }
        }
    }
}

static void pack_b_strip_f64_range(const double *B, double *Bp, uint32_t n,
                                   uint32_t bs, uint32_t sub_n,
                                   const uint32_t *active_cols, uint32_t k0,
                                   uint32_t k1, uint32_t j_strip,
                                   uint32_t strip_w, uint32_t ncb)
{
    const size_t blk_stride = (size_t)bs * sub_n;
    uint32_t full_jb = strip_w / sub_n;
    uint32_t tail_valid = strip_w - full_jb * sub_n;
    for (uint32_t ac = k0; ac < k1; ac++) {
        uint32_t cb = active_cols[ac];
        const double *src_cb = B + (size_t)(cb * bs) * n + j_strip;
        double *dst_cb = Bp + (size_t)ac * ncb * blk_stride;
        for (uint32_t k = 0u; k < bs; k++) {
            const double *sr = src_cb + (size_t)k * n;
            size_t koff = (size_t)k * sub_n;
            for (uint32_t jb = 0u; jb < full_jb; jb++) {
                const double *s = sr + (size_t)jb * sub_n;
                double *dr = dst_cb + (size_t)jb * blk_stride + koff;
                for (uint32_t c = 0u; c < sub_n; c += 8u) {
                    vst1q_f64(dr + c + 0u, vld1q_f64(s + c + 0u));
                    vst1q_f64(dr + c + 2u, vld1q_f64(s + c + 2u));
                    vst1q_f64(dr + c + 4u, vld1q_f64(s + c + 4u));
                    vst1q_f64(dr + c + 6u, vld1q_f64(s + c + 6u));
                }
            }
            if (full_jb < ncb) {
                const double *s = sr + (size_t)full_jb * sub_n;
                double *dr = dst_cb + (size_t)full_jb * blk_stride + koff;
                if (tail_valid > 0u) {
                    memcpy(dr, s, (size_t)tail_valid * sizeof(double));
                }
                memset(dr + tail_valid, 0,
                       (size_t)(sub_n - tail_valid) * sizeof(double));
            }
        }
    }
}

// --- Streaming SME2 micro-kernels (inlined into __arm_locally_streaming) ---

#define STORE_ZA32_ROW_F32(tile, r, pred, dst, alpha, beta)                    \
    do {                                                                       \
        float *_dst = (dst);                                                   \
        svbool_t _p = (pred);                                                  \
        if ((alpha) == 1.0f && (beta) == 0.0f) {                               \
            svst1_hor_za32((tile), (r), _p, _dst);                             \
        } else {                                                               \
            svfloat32_t _v =                                                   \
                svread_hor_za32_f32_m(svundef_f32(), _p, (tile), (r));         \
            _v = svmul_n_f32_x(_p, _v, (alpha));                               \
            if ((beta) != 0.0f) {                                              \
                svfloat32_t _old = svld1_f32(_p, _dst);                        \
                _v = svmla_n_f32_x(_p, _v, _old, (beta));                      \
            }                                                                  \
            svst1_f32(_p, _dst, _v);                                           \
        }                                                                      \
    } while (0)

#define STORE_ZA32_PAIR_F16(t_lo, t_hi, r, cols, dst, alpha, beta)             \
    do {                                                                       \
        uint16_t *_dst = (dst);                                                \
        size_t _cols = (cols);                                                 \
        const svbool_t _p0 = svwhilelt_b32_u64(0u, _cols);                     \
        const svbool_t _p1 = svwhilelt_b32_u64(16u, _cols);                    \
        const svbool_t _ph = svwhilelt_b16_u64(0u, _cols);                     \
        const svfloat32_t _none = svundef_f32();                               \
        svfloat32_t _v0 = svread_hor_za32_f32_m(_none, _p0, (t_lo), (r));      \
        svfloat32_t _v1 = svread_hor_za32_f32_m(_none, _p1, (t_hi), (r));      \
        if ((alpha) != 1.0f) {                                                 \
            _v0 = svmul_n_f32_x(_p0, _v0, (alpha));                            \
            _v1 = svmul_n_f32_x(_p1, _v1, (alpha));                            \
        }                                                                      \
        if ((beta) != 0.0f) {                                                  \
            svfloat32_t _o0 = svcvt_f32_f16_x(                                 \
                _p0, svreinterpret_f16_u32(svld1uh_u32(_p0, _dst)));           \
            _v0 = svmla_n_f32_x(_p0, _v0, _o0, (beta));                        \
            if (_cols > 16u) {                                                 \
                svfloat32_t _o1 = svcvt_f32_f16_x(                             \
                    _p1, svreinterpret_f16_u32(svld1uh_u32(_p1, _dst + 16u))); \
                _v1 = svmla_n_f32_x(_p1, _v1, _o1, (beta));                    \
            }                                                                  \
        }                                                                      \
        svuint16_t _h =                                                        \
            svreinterpret_u16_f16(svcvt_f16_f32_x2(svcreate2(_v0, _v1)));      \
        svst1_u16(_ph, _dst, _h);                                              \
    } while (0)

#define STORE_ZA64_ROW_F64(tile, r, pred, dst, alpha, beta)                    \
    do {                                                                       \
        double *_dst = (dst);                                                  \
        svbool_t _p = (pred);                                                  \
        if ((alpha) == 1.0 && (beta) == 0.0) {                                 \
            svst1_hor_za64((tile), (r), _p, _dst);                             \
        } else {                                                               \
            svfloat64_t _v =                                                   \
                svread_hor_za64_f64_m(svundef_f64(), _p, (tile), (r));         \
            _v = svmul_n_f64_x(_p, _v, (alpha));                               \
            if ((beta) != 0.0) {                                               \
                svfloat64_t _old = svld1_f64(_p, _dst);                        \
                _v = svmla_n_f64_x(_p, _v, _old, (beta));                      \
            }                                                                  \
            svst1_f64(_p, _dst, _v);                                           \
        }                                                                      \
    } while (0)

#define BSR_SQ_F32_STEP(a0, a1, b0, b1)                                        \
    do {                                                                       \
        svmopa_za32_f32_m(0, all, all, a0, b0);                                \
        svmopa_za32_f32_m(1, all, all, a0, b1);                                \
        svmopa_za32_f32_m(2, all, all, a1, b0);                                \
        svmopa_za32_f32_m(3, all, all, a1, b1);                                \
    } while (0)

static inline __attribute__((always_inline)) void
sme_bsr32_strip_f32_body(uint32_t br_lo, uint32_t br_hi, uint32_t n,
                         uint32_t j_strip, uint32_t strip_w, uint32_t ncb,
                         const uint32_t *rp, const uint32_t *ci_c,
                         const float *a_pack, const float *Bp, float *C,
                         float alpha, float beta)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    uint32_t br = br_lo;
    do {
        uint32_t s = rp[br];
        uint32_t e = rp[br + 1u];
        uint32_t jb = 0u;
        do {
            uint32_t joff = jb * 32u;
            size_t cols = (strip_w - joff < 32u) ? (strip_w - joff) : 32u;
            svzero_za();
            for (uint32_t idx = s; idx < e; idx++) {
                const float *ap = a_pack + (size_t)idx * 1024u;
                const float *bp = Bp + ((size_t)ci_c[idx] * ncb + jb) * 1024u;
                svfloat32x4_t zn0 = svld1_f32_x4(full, ap);
                svfloat32x4_t zm0 = svld1_f32_x4(full, bp);
                for (uint32_t k = 0u; k < 28u; k += 4u) {
                    svfloat32x4_t zn1 =
                        svld1_f32_x4(full, ap + (k + 2u) * 32u);
                    svfloat32x4_t zm1 =
                        svld1_f32_x4(full, bp + (k + 2u) * 32u);
                    BSR_SQ_F32_STEP(svget4(zn0, 0), svget4(zn0, 1),
                                    svget4(zm0, 0), svget4(zm0, 1));
                    BSR_SQ_F32_STEP(svget4(zn0, 2), svget4(zn0, 3),
                                    svget4(zm0, 2), svget4(zm0, 3));
                    zn0 = svld1_f32_x4(full, ap + (k + 4u) * 32u);
                    zm0 = svld1_f32_x4(full, bp + (k + 4u) * 32u);
                    BSR_SQ_F32_STEP(svget4(zn1, 0), svget4(zn1, 1),
                                    svget4(zm1, 0), svget4(zm1, 1));
                    BSR_SQ_F32_STEP(svget4(zn1, 2), svget4(zn1, 3),
                                    svget4(zm1, 2), svget4(zm1, 3));
                }
                svfloat32x4_t zn1 = svld1_f32_x4(full, ap + 30u * 32u);
                svfloat32x4_t zm1 = svld1_f32_x4(full, bp + 30u * 32u);
                BSR_SQ_F32_STEP(svget4(zn0, 0), svget4(zn0, 1), svget4(zm0, 0),
                                svget4(zm0, 1));
                BSR_SQ_F32_STEP(svget4(zn0, 2), svget4(zn0, 3), svget4(zm0, 2),
                                svget4(zm0, 3));
                BSR_SQ_F32_STEP(svget4(zn1, 0), svget4(zn1, 1), svget4(zm1, 0),
                                svget4(zm1, 1));
                BSR_SQ_F32_STEP(svget4(zn1, 2), svget4(zn1, 3), svget4(zm1, 2),
                                svget4(zm1, 3));
            }
            const svbool_t p0 = svwhilelt_b32_u64(0u, cols);
            const svbool_t p1 = svwhilelt_b32_u64(16u, cols);
            float *cp = C + (size_t)(br * 32u) * n + j_strip + joff;
            for (uint32_t r = 0u; r < 16u; r++) {
                STORE_ZA32_ROW_F32(0u, r, p0, cp + (size_t)r * n, alpha, beta);
                if (cols > 16u) {
                    STORE_ZA32_ROW_F32(1u, r, p1, cp + (size_t)r * n + 16u,
                                       alpha, beta);
                }
            }
            for (uint32_t r = 0u; r < 16u; r++) {
                STORE_ZA32_ROW_F32(2u, r, p0, cp + (size_t)(r + 16u) * n, alpha,
                                   beta);
                if (cols > 16u) {
                    STORE_ZA32_ROW_F32(3u, r, p1,
                                       cp + (size_t)(r + 16u) * n + 16u, alpha,
                                       beta);
                }
            }
        } while (++jb < ncb);
    } while (++br < br_hi);
}

static inline __attribute__((always_inline)) void
sme_bsr_wide_strip_f32_body(uint32_t bs, uint32_t br_lo, uint32_t br_hi,
                            uint32_t n, uint32_t j_strip, uint32_t strip_w,
                            uint32_t ncb, const uint32_t *rp,
                            const uint32_t *ci_c, const float *a_pack,
                            const float *Bp, float *C, float alpha, float beta)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    const size_t b_stride = (size_t)bs * 64u;
    const size_t a_stride = (bs == 16u) ? 256u : 128u;
    uint32_t br = br_lo;
    do {
        uint32_t s = rp[br];
        uint32_t e = rp[br + 1u];
        uint32_t jb = 0u;
        do {
            uint32_t joff = jb * 64u;
            size_t cols = (strip_w - joff < 64u) ? (strip_w - joff) : 64u;
            svzero_za();
            for (uint32_t idx = s; idx < e; idx++) {
                const float *ap = a_pack + (size_t)idx * a_stride;
                const float *bp =
                    Bp + ((size_t)ci_c[idx] * ncb + jb) * b_stride;
                for (uint32_t k = 0u; k < bs; k++) {
                    svfloat32_t av = svld1_f32(all, ap + (size_t)k * 16u);
                    svfloat32x4_t bv =
                        svld1_f32_x4(full, bp + (size_t)k * 64u);
                    svmopa_za32_f32_m(0, all, all, av, svget4(bv, 0));
                    svmopa_za32_f32_m(1, all, all, av, svget4(bv, 1));
                    svmopa_za32_f32_m(2, all, all, av, svget4(bv, 2));
                    svmopa_za32_f32_m(3, all, all, av, svget4(bv, 3));
                }
            }
            const svbool_t p0 = svwhilelt_b32_u64(0u, cols);
            const svbool_t p1 = svwhilelt_b32_u64(16u, cols);
            const svbool_t p2 = svwhilelt_b32_u64(32u, cols);
            const svbool_t p3 = svwhilelt_b32_u64(48u, cols);
            float *cp = C + (size_t)(br * bs) * n + j_strip + joff;
            for (uint32_t r = 0u; r < bs; r++) {
                float *row = cp + (size_t)r * n;
                STORE_ZA32_ROW_F32(0u, r, p0, row + 0u, alpha, beta);
                if (cols > 16u) {
                    STORE_ZA32_ROW_F32(1u, r, p1, row + 16u, alpha, beta);
                }
                if (cols > 32u) {
                    STORE_ZA32_ROW_F32(2u, r, p2, row + 32u, alpha, beta);
                }
                if (cols > 48u) {
                    STORE_ZA32_ROW_F32(3u, r, p3, row + 48u, alpha, beta);
                }
            }
        } while (++jb < ncb);
    } while (++br < br_hi);
}

#define BSR_SQ_F16_STEP(a0, a1, b0, b1)                                        \
    do {                                                                       \
        svmopa_za32_f16_m(0, all16, all16, a0, b0);                            \
        svmopa_za32_f16_m(1, all16, all16, a0, b1);                            \
        svmopa_za32_f16_m(2, all16, all16, a1, b0);                            \
        svmopa_za32_f16_m(3, all16, all16, a1, b1);                            \
    } while (0)

#define BSR_SQ_F16_PAIR(zn, zm)                                                \
    do {                                                                       \
        BSR_SQ_F16_STEP(svreinterpret_f16_u16(svget4(zn, 0)),                  \
                        svreinterpret_f16_u16(svget4(zn, 1)),                  \
                        svreinterpret_f16_u16(svget4(zm, 0)),                  \
                        svreinterpret_f16_u16(svget4(zm, 1)));                 \
        BSR_SQ_F16_STEP(svreinterpret_f16_u16(svget4(zn, 2)),                  \
                        svreinterpret_f16_u16(svget4(zn, 3)),                  \
                        svreinterpret_f16_u16(svget4(zm, 2)),                  \
                        svreinterpret_f16_u16(svget4(zm, 3)));                 \
    } while (0)

static inline __attribute__((always_inline)) void
sme_bsr32_strip_f16_body(uint32_t br_lo, uint32_t br_hi, uint32_t n,
                         uint32_t j_strip, uint32_t strip_w, uint32_t ncb,
                         const uint32_t *rp, const uint32_t *ci_c,
                         const uint16_t *a_pack, const uint16_t *Bp,
                         uint16_t *C, float alpha, float beta)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svbool_t all32 = svptrue_b32();
    const svcount_t full16 = svptrue_c16();
    const int fast_ep = (alpha == 1.0f && beta == 0.0f);
    uint32_t br = br_lo;
    do {
        uint32_t s = rp[br];
        uint32_t e = rp[br + 1u];
        uint32_t jb = 0u;
        do {
            uint32_t joff = jb * 32u;
            size_t cols = (strip_w - joff < 32u) ? (strip_w - joff) : 32u;
            svzero_za();
            for (uint32_t idx = s; idx < e; idx++) {
                const uint16_t *ap = a_pack + (size_t)idx * 1024u;
                const uint16_t *bp =
                    Bp + ((size_t)ci_c[idx] * ncb + jb) * 1024u;
                svuint16x4_t zn0 = svld1_u16_x4(full16, ap);
                svuint16x4_t zm0 = svld1_u16_x4(full16, bp);
                for (uint32_t kp = 0u; kp < 12u; kp += 4u) {
                    svuint16x4_t zn1 =
                        svld1_u16_x4(full16, ap + (kp + 2u) * 64u);
                    svuint16x4_t zm1 =
                        svld1_u16_x4(full16, bp + (kp + 2u) * 64u);
                    BSR_SQ_F16_PAIR(zn0, zm0);
                    zn0 = svld1_u16_x4(full16, ap + (kp + 4u) * 64u);
                    zm0 = svld1_u16_x4(full16, bp + (kp + 4u) * 64u);
                    BSR_SQ_F16_PAIR(zn1, zm1);
                }
                svuint16x4_t zn1 = svld1_u16_x4(full16, ap + 14u * 64u);
                svuint16x4_t zm1 = svld1_u16_x4(full16, bp + 14u * 64u);
                BSR_SQ_F16_PAIR(zn0, zm0);
                BSR_SQ_F16_PAIR(zn1, zm1);
            }
            uint16_t *cp = C + (size_t)(br * 32u) * n + j_strip + joff;
            if (fast_ep && cols == 32u) {
                const svfloat32_t none = svundef_f32();
                for (uint32_t r = 0u; r < 16u; r += 4u) {
                    svuint16_t h0 = svreinterpret_u16_f16(svcvt_f16_f32_x2(
                        svcreate2(svread_hor_za32_f32_m(none, all32, 0, r),
                                  svread_hor_za32_f32_m(none, all32, 1, r))));
                    svuint16_t h1 = svreinterpret_u16_f16(svcvt_f16_f32_x2(
                        svcreate2(svread_hor_za32_f32_m(none, all32, 0, r + 1u),
                                  svread_hor_za32_f32_m(none, all32, 1, r + 1u))));
                    svuint16_t h2 = svreinterpret_u16_f16(svcvt_f16_f32_x2(
                        svcreate2(svread_hor_za32_f32_m(none, all32, 0, r + 2u),
                                  svread_hor_za32_f32_m(none, all32, 1, r + 2u))));
                    svuint16_t h3 = svreinterpret_u16_f16(svcvt_f16_f32_x2(
                        svcreate2(svread_hor_za32_f32_m(none, all32, 0, r + 3u),
                                  svread_hor_za32_f32_m(none, all32, 1, r + 3u))));
                    svst1_u16(all16, cp + (size_t)(r + 0u) * n, h0);
                    svst1_u16(all16, cp + (size_t)(r + 1u) * n, h1);
                    svst1_u16(all16, cp + (size_t)(r + 2u) * n, h2);
                    svst1_u16(all16, cp + (size_t)(r + 3u) * n, h3);
                }
                uint16_t *cp2 = cp + (size_t)16u * n;
                for (uint32_t r = 0u; r < 16u; r += 4u) {
                    svuint16_t h0 = svreinterpret_u16_f16(svcvt_f16_f32_x2(
                        svcreate2(svread_hor_za32_f32_m(none, all32, 2, r),
                                  svread_hor_za32_f32_m(none, all32, 3, r))));
                    svuint16_t h1 = svreinterpret_u16_f16(svcvt_f16_f32_x2(
                        svcreate2(svread_hor_za32_f32_m(none, all32, 2, r + 1u),
                                  svread_hor_za32_f32_m(none, all32, 3, r + 1u))));
                    svuint16_t h2 = svreinterpret_u16_f16(svcvt_f16_f32_x2(
                        svcreate2(svread_hor_za32_f32_m(none, all32, 2, r + 2u),
                                  svread_hor_za32_f32_m(none, all32, 3, r + 2u))));
                    svuint16_t h3 = svreinterpret_u16_f16(svcvt_f16_f32_x2(
                        svcreate2(svread_hor_za32_f32_m(none, all32, 2, r + 3u),
                                  svread_hor_za32_f32_m(none, all32, 3, r + 3u))));
                    svst1_u16(all16, cp2 + (size_t)(r + 0u) * n, h0);
                    svst1_u16(all16, cp2 + (size_t)(r + 1u) * n, h1);
                    svst1_u16(all16, cp2 + (size_t)(r + 2u) * n, h2);
                    svst1_u16(all16, cp2 + (size_t)(r + 3u) * n, h3);
                }
            } else {
                for (uint32_t r = 0u; r < 16u; r++) {
                    STORE_ZA32_PAIR_F16(0u, 1u, r, cols, cp + (size_t)r * n,
                                        alpha, beta);
                }
                for (uint32_t r = 0u; r < 16u; r++) {
                    STORE_ZA32_PAIR_F16(2u, 3u, r, cols,
                                        cp + (size_t)(r + 16u) * n, alpha, beta);
                }
            }
        } while (++jb < ncb);
    } while (++br < br_hi);
}

static inline __attribute__((always_inline)) void
sme_bsr_wide_strip_f16_body(uint32_t bs, uint32_t br_lo, uint32_t br_hi,
                            uint32_t n, uint32_t j_strip, uint32_t strip_w,
                            uint32_t ncb, const uint32_t *rp,
                            const uint32_t *ci_c, const uint16_t *a_pack,
                            const uint16_t *Bp, uint16_t *C, float alpha,
                            float beta) __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t full16 = svptrue_c16();
    const uint32_t k_pairs = bs / 2u;
    const size_t b_stride = (size_t)bs * 64u;
    const size_t a_stride = (bs == 16u) ? 256u : 128u;
    uint32_t br = br_lo;
    do {
        uint32_t s = rp[br];
        uint32_t e = rp[br + 1u];
        uint32_t jb = 0u;
        do {
            uint32_t joff = jb * 64u;
            size_t cols = (strip_w - joff < 64u) ? (strip_w - joff) : 64u;
            svzero_za();
            for (uint32_t idx = s; idx < e; idx++) {
                const uint16_t *ap = a_pack + (size_t)idx * a_stride;
                const uint16_t *bp =
                    Bp + ((size_t)ci_c[idx] * ncb + jb) * b_stride;
                for (uint32_t kp = 0u; kp < k_pairs; kp++) {
                    svfloat16_t av = svreinterpret_f16_u16(
                        svld1_u16(all16, ap + (size_t)kp * 32u));
                    svuint16x4_t bv =
                        svld1_u16_x4(full16, bp + (size_t)kp * 128u);
                    svmopa_za32_f16_m(0, all16, all16, av,
                                      svreinterpret_f16_u16(svget4(bv, 0)));
                    svmopa_za32_f16_m(1, all16, all16, av,
                                      svreinterpret_f16_u16(svget4(bv, 1)));
                    svmopa_za32_f16_m(2, all16, all16, av,
                                      svreinterpret_f16_u16(svget4(bv, 2)));
                    svmopa_za32_f16_m(3, all16, all16, av,
                                      svreinterpret_f16_u16(svget4(bv, 3)));
                }
            }
            uint16_t *cp = C + (size_t)(br * bs) * n + j_strip + joff;
            size_t c_lo = cols < 32u ? cols : 32u;
            size_t c_hi = cols > 32u ? (cols - 32u) : 0u;
            for (uint32_t r = 0u; r < bs; r++) {
                uint16_t *row = cp + (size_t)r * n;
                STORE_ZA32_PAIR_F16(0u, 1u, r, c_lo, row, alpha, beta);
                if (c_hi > 0u) {
                    STORE_ZA32_PAIR_F16(2u, 3u, r, c_hi, row + 32u, alpha, beta);
                }
            }
        } while (++jb < ncb);
    } while (++br < br_hi);
}

static inline __attribute__((always_inline)) void
sme_bsr_strip_f64_body(uint32_t bs, uint32_t br_lo, uint32_t br_hi, uint32_t n,
                       uint32_t j_strip, uint32_t strip_w, uint32_t ncb,
                       const uint32_t *rp, const uint32_t *ci_c,
                       const double *a_pack, const double *Bp, double *C,
                       double alpha, double beta)
    __arm_streaming __arm_inout("za")
{
    // sub_n = 32 doubles (4 x 8-wide ZA64 tiles).
    const svbool_t all = svptrue_b64();
    const svcount_t full = svptrue_c64();
    const size_t b_stride = (size_t)bs * 32u;
    uint32_t br = br_lo;
    do {
        uint32_t s = rp[br];
        uint32_t e = rp[br + 1u];
        uint32_t halves = (bs == 32u) ? 2u : 1u;
        uint32_t h_rows = (bs == 8u) ? 8u : 16u;
        uint32_t jb = 0u;
        do {
            uint32_t joff = jb * 32u;
            size_t cols = (strip_w - joff < 32u) ? (strip_w - joff) : 32u;
            const svbool_t p0 = svwhilelt_b64_u64(0u, cols);
            const svbool_t p1 = svwhilelt_b64_u64(8u, cols);
            const svbool_t p2 = svwhilelt_b64_u64(16u, cols);
            const svbool_t p3 = svwhilelt_b64_u64(24u, cols);
            for (uint32_t h = 0u; h < halves; h++) {
                svzero_za();
                for (uint32_t idx = s; idx < e; idx++) {
                    const double *ap = a_pack + (size_t)idx * bs * bs +
                                       (size_t)h * bs * 16u;
                    const double *bp =
                        Bp + ((size_t)ci_c[idx] * ncb + jb) * b_stride;
                    if (h_rows == 16u) {
                        for (uint32_t k = 0u; k < bs; k++) {
                            svfloat64x2_t av =
                                svld1_f64_x2(full, ap + (size_t)k * 16u);
                            svfloat64x4_t bv =
                                svld1_f64_x4(full, bp + (size_t)k * 32u);
                            svfloat64_t a0 = svget2(av, 0);
                            svfloat64_t a1 = svget2(av, 1);
                            svmopa_za64_f64_m(0, all, all, a0, svget4(bv, 0));
                            svmopa_za64_f64_m(1, all, all, a0, svget4(bv, 1));
                            svmopa_za64_f64_m(2, all, all, a0, svget4(bv, 2));
                            svmopa_za64_f64_m(3, all, all, a0, svget4(bv, 3));
                            svmopa_za64_f64_m(4, all, all, a1, svget4(bv, 0));
                            svmopa_za64_f64_m(5, all, all, a1, svget4(bv, 1));
                            svmopa_za64_f64_m(6, all, all, a1, svget4(bv, 2));
                            svmopa_za64_f64_m(7, all, all, a1, svget4(bv, 3));
                        }
                    } else {
                        for (uint32_t k = 0u; k < bs; k++) {
                            svfloat64_t a0 = svld1_f64(all, ap + (size_t)k * 8u);
                            svfloat64x4_t bv =
                                svld1_f64_x4(full, bp + (size_t)k * 32u);
                            svmopa_za64_f64_m(0, all, all, a0, svget4(bv, 0));
                            svmopa_za64_f64_m(1, all, all, a0, svget4(bv, 1));
                            svmopa_za64_f64_m(2, all, all, a0, svget4(bv, 2));
                            svmopa_za64_f64_m(3, all, all, a0, svget4(bv, 3));
                        }
                    }
                }
                double *cp = C + (size_t)(br * bs + h * 16u) * n + j_strip + joff;
                for (uint32_t r = 0u; r < 8u; r++) {
                    double *row = cp + (size_t)r * n;
                    STORE_ZA64_ROW_F64(0u, r, p0, row + 0u, alpha, beta);
                    if (cols > 8u) {
                        STORE_ZA64_ROW_F64(1u, r, p1, row + 8u, alpha, beta);
                    }
                    if (cols > 16u) {
                        STORE_ZA64_ROW_F64(2u, r, p2, row + 16u, alpha, beta);
                    }
                    if (cols > 24u) {
                        STORE_ZA64_ROW_F64(3u, r, p3, row + 24u, alpha, beta);
                    }
                }
                if (h_rows == 16u) {
                    for (uint32_t r = 0u; r < 8u; r++) {
                        double *row = cp + (size_t)(r + 8u) * n;
                        STORE_ZA64_ROW_F64(4u, r, p0, row + 0u, alpha, beta);
                        if (cols > 8u) {
                            STORE_ZA64_ROW_F64(5u, r, p1, row + 8u, alpha,
                                               beta);
                        }
                        if (cols > 16u) {
                            STORE_ZA64_ROW_F64(6u, r, p2, row + 16u, alpha,
                                               beta);
                        }
                        if (cols > 24u) {
                            STORE_ZA64_ROW_F64(7u, r, p3, row + 24u, alpha,
                                               beta);
                        }
                    }
                }
            }
        } while (++jb < ncb);
    } while (++br < br_hi);
}

typedef struct {
    bm_sparse_dtype dtype;
    uint32_t bs, sub_n, n, nc, n_strips;
    uint32_t active_kb;
    uint32_t engines, packers;
    uint32_t at_once;
    const uint32_t *rp, *ci_c, *active_cols;
    const void *a_pack, *B;
    void *C;
    void *b_ring[2];
    double alpha, beta;
    uint32_t br_lo[2], br_hi[2];
    // Lock-free 2-slot ring synchronization (used only when at_once == total).
    padded_atomic_u32 slot_ready[2];
    padded_atomic_u32 pack_cnt[2];
    padded_atomic_u32 eng_done[2];
} bsr_sme_job;

static void pack_b_strip_dispatch(const bsr_sme_job *j, uint32_t strip_idx,
                                  uint32_t slot, uint32_t packer_id,
                                  uint32_t n_packers)
{
    uint32_t j_strip = strip_idx * j->nc;
    uint32_t strip_w =
        (j->n - j_strip < j->nc) ? (j->n - j_strip) : j->nc;
    uint32_t ncb = (strip_w + j->sub_n - 1u) / j->sub_n;
    uint32_t k0 = (uint32_t)(((uint64_t)j->active_kb * packer_id) / n_packers);
    uint32_t k1 =
        (uint32_t)(((uint64_t)j->active_kb * (packer_id + 1u)) / n_packers);
    if (k0 >= k1) {
        return;
    }
    if (j->dtype == BM_SPARSE_F32) {
        pack_b_strip_f32_range(j->B, j->b_ring[slot], j->n, j->bs, j->sub_n,
                               j->active_cols, k0, k1, j_strip, strip_w, ncb);
    } else if (j->dtype == BM_SPARSE_F16) {
        pack_b_strip_f16_range(j->B, j->b_ring[slot], j->n, j->bs, j->sub_n,
                               j->active_cols, k0, k1, j_strip, strip_w, ncb);
    } else {
        pack_b_strip_f64_range(j->B, j->b_ring[slot], j->n, j->bs, j->sub_n,
                               j->active_cols, k0, k1, j_strip, strip_w, ncb);
    }
}

__arm_locally_streaming __arm_new("za")
static void sme_bsr32_single_strip_f32(const bsr_sme_job *j, uint32_t eng,
                                       uint32_t j_strip, uint32_t strip_w,
                                       uint32_t ncb, uint32_t slot)
{
    sme_bsr32_strip_f32_body(j->br_lo[eng], j->br_hi[eng], j->n, j_strip,
                             strip_w, ncb, j->rp, j->ci_c, j->a_pack,
                             j->b_ring[slot], j->C, (float)j->alpha,
                             (float)j->beta);
}

__arm_locally_streaming __arm_new("za")
static void sme_bsr_wide_single_strip_f32(const bsr_sme_job *j, uint32_t eng,
                                          uint32_t j_strip, uint32_t strip_w,
                                          uint32_t ncb, uint32_t slot)
{
    sme_bsr_wide_strip_f32_body(j->bs, j->br_lo[eng], j->br_hi[eng], j->n,
                                j_strip, strip_w, ncb, j->rp, j->ci_c,
                                j->a_pack, j->b_ring[slot], j->C,
                                (float)j->alpha, (float)j->beta);
}

__arm_locally_streaming __arm_new("za")
static void sme_bsr32_single_strip_f16(const bsr_sme_job *j, uint32_t eng,
                                       uint32_t j_strip, uint32_t strip_w,
                                       uint32_t ncb, uint32_t slot)
{
    sme_bsr32_strip_f16_body(j->br_lo[eng], j->br_hi[eng], j->n, j_strip,
                             strip_w, ncb, j->rp, j->ci_c, j->a_pack,
                             j->b_ring[slot], j->C, (float)j->alpha,
                             (float)j->beta);
}

__arm_locally_streaming __arm_new("za")
static void sme_bsr_wide_single_strip_f16(const bsr_sme_job *j, uint32_t eng,
                                          uint32_t j_strip, uint32_t strip_w,
                                          uint32_t ncb, uint32_t slot)
{
    sme_bsr_wide_strip_f16_body(j->bs, j->br_lo[eng], j->br_hi[eng], j->n,
                                j_strip, strip_w, ncb, j->rp, j->ci_c,
                                j->a_pack, j->b_ring[slot], j->C,
                                (float)j->alpha, (float)j->beta);
}

__arm_locally_streaming __arm_new("za")
static void sme_bsr_single_strip_f64(const bsr_sme_job *j, uint32_t eng,
                                     uint32_t j_strip, uint32_t strip_w,
                                     uint32_t ncb, uint32_t slot)
{
    sme_bsr_strip_f64_body(j->bs, j->br_lo[eng], j->br_hi[eng], j->n, j_strip,
                           strip_w, ncb, j->rp, j->ci_c, j->a_pack,
                           j->b_ring[slot], j->C, j->alpha, j->beta);
}

static void sme_bsr_single_strip(const bsr_sme_job *j, uint32_t eng,
                                 uint32_t strip_idx, uint32_t slot)
{
    if (j->br_lo[eng] >= j->br_hi[eng]) {
        return;
    }
    uint32_t j_strip = strip_idx * j->nc;
    uint32_t strip_w = (j->n - j_strip < j->nc) ? (j->n - j_strip) : j->nc;
    uint32_t ncb = (strip_w + j->sub_n - 1u) / j->sub_n;
    if (ncb == 0u) {
        return;
    }
    if (j->dtype == BM_SPARSE_F32) {
        if (j->bs == 32u) {
            sme_bsr32_single_strip_f32(j, eng, j_strip, strip_w, ncb, slot);
        } else {
            sme_bsr_wide_single_strip_f32(j, eng, j_strip, strip_w, ncb, slot);
        }
    } else if (j->dtype == BM_SPARSE_F16) {
        if (j->bs == 32u) {
            sme_bsr32_single_strip_f16(j, eng, j_strip, strip_w, ncb, slot);
        } else {
            sme_bsr_wide_single_strip_f16(j, eng, j_strip, strip_w, ncb, slot);
        }
    } else {
        sme_bsr_single_strip_f64(j, eng, j_strip, strip_w, ncb, slot);
    }
}

// Single-entry streaming loops consuming all N strips from the 2-slot B-pack
// ring without leaving streaming mode between strips.
__arm_locally_streaming __arm_new("za")
static void sme_bsr32_ring_engine_f32(bsr_sme_job *j, uint32_t eng)
{
    uint32_t br_lo = j->br_lo[eng];
    uint32_t br_hi = j->br_hi[eng];
    for (uint32_t s = 0u; s < j->n_strips; s++) {
        uint32_t slot = s & 1u;
        uint32_t want = s + 1u;
        while (atomic_load_explicit(&j->slot_ready[slot].v,
                                    memory_order_acquire) < want) {
            __asm__ volatile("yield");
        }
        if (br_lo < br_hi) {
            uint32_t j_strip = s * j->nc;
            uint32_t strip_w =
                (j->n - j_strip < j->nc) ? (j->n - j_strip) : j->nc;
            uint32_t ncb = (strip_w + j->sub_n - 1u) / j->sub_n;
            sme_bsr32_strip_f32_body(br_lo, br_hi, j->n, j_strip, strip_w, ncb,
                                     j->rp, j->ci_c, j->a_pack, j->b_ring[slot],
                                     j->C, (float)j->alpha, (float)j->beta);
        }
        atomic_store_explicit(&j->eng_done[eng].v, want, memory_order_release);
    }
}

__arm_locally_streaming __arm_new("za")
static void sme_bsr_wide_ring_engine_f32(bsr_sme_job *j, uint32_t eng)
{
    uint32_t br_lo = j->br_lo[eng];
    uint32_t br_hi = j->br_hi[eng];
    for (uint32_t s = 0u; s < j->n_strips; s++) {
        uint32_t slot = s & 1u;
        uint32_t want = s + 1u;
        while (atomic_load_explicit(&j->slot_ready[slot].v,
                                    memory_order_acquire) < want) {
            __asm__ volatile("yield");
        }
        if (br_lo < br_hi) {
            uint32_t j_strip = s * j->nc;
            uint32_t strip_w =
                (j->n - j_strip < j->nc) ? (j->n - j_strip) : j->nc;
            uint32_t ncb = (strip_w + j->sub_n - 1u) / j->sub_n;
            sme_bsr_wide_strip_f32_body(j->bs, br_lo, br_hi, j->n, j_strip,
                                        strip_w, ncb, j->rp, j->ci_c, j->a_pack,
                                        j->b_ring[slot], j->C, (float)j->alpha,
                                        (float)j->beta);
        }
        atomic_store_explicit(&j->eng_done[eng].v, want, memory_order_release);
    }
}

__arm_locally_streaming __arm_new("za")
static void sme_bsr32_ring_engine_f16(bsr_sme_job *j, uint32_t eng)
{
    uint32_t br_lo = j->br_lo[eng];
    uint32_t br_hi = j->br_hi[eng];
    for (uint32_t s = 0u; s < j->n_strips; s++) {
        uint32_t slot = s & 1u;
        uint32_t want = s + 1u;
        while (atomic_load_explicit(&j->slot_ready[slot].v,
                                    memory_order_acquire) < want) {
            __asm__ volatile("yield");
        }
        if (br_lo < br_hi) {
            uint32_t j_strip = s * j->nc;
            uint32_t strip_w =
                (j->n - j_strip < j->nc) ? (j->n - j_strip) : j->nc;
            uint32_t ncb = (strip_w + j->sub_n - 1u) / j->sub_n;
            sme_bsr32_strip_f16_body(br_lo, br_hi, j->n, j_strip, strip_w, ncb,
                                     j->rp, j->ci_c, j->a_pack, j->b_ring[slot],
                                     j->C, (float)j->alpha, (float)j->beta);
        }
        atomic_store_explicit(&j->eng_done[eng].v, want, memory_order_release);
    }
}

__arm_locally_streaming __arm_new("za")
static void sme_bsr_wide_ring_engine_f16(bsr_sme_job *j, uint32_t eng)
{
    uint32_t br_lo = j->br_lo[eng];
    uint32_t br_hi = j->br_hi[eng];
    for (uint32_t s = 0u; s < j->n_strips; s++) {
        uint32_t slot = s & 1u;
        uint32_t want = s + 1u;
        while (atomic_load_explicit(&j->slot_ready[slot].v,
                                    memory_order_acquire) < want) {
            __asm__ volatile("yield");
        }
        if (br_lo < br_hi) {
            uint32_t j_strip = s * j->nc;
            uint32_t strip_w =
                (j->n - j_strip < j->nc) ? (j->n - j_strip) : j->nc;
            uint32_t ncb = (strip_w + j->sub_n - 1u) / j->sub_n;
            sme_bsr_wide_strip_f16_body(j->bs, br_lo, br_hi, j->n, j_strip,
                                        strip_w, ncb, j->rp, j->ci_c, j->a_pack,
                                        j->b_ring[slot], j->C, (float)j->alpha,
                                        (float)j->beta);
        }
        atomic_store_explicit(&j->eng_done[eng].v, want, memory_order_release);
    }
}

__arm_locally_streaming __arm_new("za")
static void sme_bsr_ring_engine_f64(bsr_sme_job *j, uint32_t eng)
{
    uint32_t br_lo = j->br_lo[eng];
    uint32_t br_hi = j->br_hi[eng];
    for (uint32_t s = 0u; s < j->n_strips; s++) {
        uint32_t slot = s & 1u;
        uint32_t want = s + 1u;
        while (atomic_load_explicit(&j->slot_ready[slot].v,
                                    memory_order_acquire) < want) {
            __asm__ volatile("yield");
        }
        if (br_lo < br_hi) {
            uint32_t j_strip = s * j->nc;
            uint32_t strip_w =
                (j->n - j_strip < j->nc) ? (j->n - j_strip) : j->nc;
            uint32_t ncb = (strip_w + j->sub_n - 1u) / j->sub_n;
            sme_bsr_strip_f64_body(j->bs, br_lo, br_hi, j->n, j_strip, strip_w,
                                   ncb, j->rp, j->ci_c, j->a_pack,
                                   j->b_ring[slot], j->C, j->alpha, j->beta);
        }
        atomic_store_explicit(&j->eng_done[eng].v, want, memory_order_release);
    }
}

static void sme_bsr_ring_engine(bsr_sme_job *j, uint32_t eng)
{
    if (j->dtype == BM_SPARSE_F32) {
        if (j->bs == 32u) {
            sme_bsr32_ring_engine_f32(j, eng);
        } else {
            sme_bsr_wide_ring_engine_f32(j, eng);
        }
    } else if (j->dtype == BM_SPARSE_F16) {
        if (j->bs == 32u) {
            sme_bsr32_ring_engine_f16(j, eng);
        } else {
            sme_bsr_wide_ring_engine_f16(j, eng);
        }
    } else {
        sme_bsr_ring_engine_f64(j, eng);
    }
}

static void bsr_ring_part(void *vctx, uint32_t idx)
{
    bsr_sme_job *j = vctx;
    uint32_t total = j->engines + j->packers;
    if (j->at_once < total) {
        // Busy-pool fallback: thread 0 executes every strip synchronously with
        // zero ring waits so concurrent callers can never deadlock.
        if (idx == 0u) {
            for (uint32_t s = 0u; s < j->n_strips; s++) {
                pack_b_strip_dispatch(j, s, 0u, 0u, 1u);
                for (uint32_t e = 0u; e < j->engines; e++) {
                    sme_bsr_single_strip(j, e, s, 0u);
                }
            }
        }
        return;
    }

    if (idx < j->engines) {
        sme_bsr_ring_engine(j, idx);
        return;
    }

    uint32_t pid = idx - j->engines;
    for (uint32_t s = 0u; s < j->n_strips; s++) {
        uint32_t slot = s & 1u;
        if (s >= 2u) {
            uint32_t prev = s - 1u;
            for (uint32_t e = 0u; e < j->engines; e++) {
                while (atomic_load_explicit(&j->eng_done[e].v,
                                            memory_order_acquire) < prev) {
                    __asm__ volatile("yield");
                }
            }
        }
        pack_b_strip_dispatch(j, s, slot, pid, j->packers);
        uint32_t done = atomic_fetch_add_explicit(&j->pack_cnt[slot].v, 1u,
                                                  memory_order_acq_rel) +
                        1u;
        uint32_t expected = ((s / 2u) + 1u) * j->packers;
        if (done == expected) {
            atomic_store_explicit(&j->slot_ready[slot].v, s + 1u,
                                  memory_order_release);
        }
    }
}

typedef struct {
    const bsr_sme_job *job;
    uint32_t strip_idx;
    uint32_t n_packers;
} sync_pack_ctx;

static void sync_pack_worker(void *vctx, uint32_t t)
{
    sync_pack_ctx *sp = vctx;
    pack_b_strip_dispatch(sp->job, sp->strip_idx, 0u, t, sp->n_packers);
}

typedef struct {
    const bsr_sme_job *job;
    uint32_t strip_idx;
} sync_sme_ctx;

static void sync_sme_worker(void *vctx, uint32_t t)
{
    sync_sme_ctx *ss = vctx;
    sme_bsr_single_strip(ss->job, t, ss->strip_idx, 0u);
}

static bm_status run_bsr_sme(bm_cpu_sparse *plan, double alpha, double beta,
                             const void *b, void *c, uint32_t br_start,
                             uint32_t br_end, uint32_t max_threads)
{
    uint32_t bs = plan->desc.block_size;
    uint32_t n = plan->desc.n;
    bm_sparse_dtype dt = plan->desc.dtype;
    size_t eb = dtype_bytes(dt);

    uint32_t sub_n =
        (dt == BM_SPARSE_F64) ? 32u : ((bs == 32u) ? 32u : 64u);

    // Choose strip width nc (multiple of sub_n) so each B-pack ring slot stays
    // <= 4 MiB in L2, at least sub_n.
    size_t bytes_per_col = (size_t)plan->active_kb * (size_t)bs * eb;
    uint32_t nc = (uint32_t)(SPARSE_B_SLOT_MAX_BYTES /
                             (bytes_per_col > 0u ? bytes_per_col : 1u));
    nc = (nc / sub_n) * sub_n;
    if (nc < sub_n) {
        nc = sub_n;
    }
    uint32_t n_aligned = ((n + sub_n - 1u) / sub_n) * sub_n;
    if (nc > n_aligned) {
        nc = n_aligned;
    }
    uint32_t n_strips = (n + nc - 1u) / nc;
    uint32_t max_ncb = (nc + sub_n - 1u) / sub_n;
    size_t slot_bytes = 0u;
    if (mul_size_ovf(plan->active_kb, max_ncb, &slot_bytes) ||
        mul_size_ovf(slot_bytes, (size_t)bs * sub_n, &slot_bytes) ||
        mul_size_ovf(slot_bytes, eb, &slot_bytes)) {
        return BM_ERR_RANGE;
    }
    bm_status st = ensure_b_ring(plan, slot_bytes);
    if (st != BM_OK) {
        return st;
    }

    uint32_t br_cnt = br_end - br_start;
    uint32_t engines = (max_threads >= 2u && br_cnt >= 2u) ? 2u : 1u;

    bsr_sme_job job = {
        .dtype = dt,
        .bs = bs,
        .sub_n = sub_n,
        .n = n,
        .nc = nc,
        .n_strips = n_strips,
        .active_kb = plan->active_kb,
        .engines = engines,
        .packers = 0u,
        .at_once = 0u,
        .rp = plan->row_ptr,
        .ci_c = plan->col_idx_compact,
        .active_cols = plan->active_cols,
        .a_pack = plan->a_pack,
        .B = b,
        .C = c,
        .b_ring = {plan->b_ring[0], plan->b_ring[1]},
        .alpha = alpha,
        .beta = beta,
    };
    partition_block_rows_nnz(plan->row_ptr, br_start, br_end, engines,
                             job.br_lo, job.br_hi);

    // Multi-strip async double-buffered ring when we have enough threads and
    // multiple strips to overlap.
    if (n_strips >= 2u && engines == 2u && max_threads >= 4u) {
        uint32_t packers = max_threads - engines;
        if (packers > 4u) {
            packers = 4u;
        }
        if (packers > plan->active_kb) {
            packers = plan->active_kb;
        }
        if (packers < 1u) {
            packers = 1u;
        }
        job.packers = packers;
        for (uint32_t i = 0u; i < 2u; i++) {
            atomic_init(&job.slot_ready[i].v, 0u);
            atomic_init(&job.pack_cnt[i].v, 0u);
            atomic_init(&job.eng_done[i].v, 0u);
        }
        bm_sme_pool_run_report(bsr_ring_part, &job, engines + packers,
                               &job.at_once);
        return BM_OK;
    }

    // Synchronous path (single strip or limited threads): parallel NEON B-pack
    // followed by 1- or 2-engine SME2 FMOPA.
    uint32_t n_packers = max_threads;
    if (n_packers > plan->active_kb) {
        n_packers = plan->active_kb;
    }
    if (n_packers < 1u) {
        n_packers = 1u;
    }
    for (uint32_t s = 0u; s < n_strips; s++) {
        sync_pack_ctx sp = {&job, s, n_packers};
        if (n_packers > 1u &&
            (size_t)plan->active_kb * bs * nc * eb >= 65536u) {
            bm_sme_pool_run(sync_pack_worker, &sp, n_packers);
        } else {
            pack_b_strip_dispatch(&job, s, 0u, 0u, 1u);
        }
        sync_sme_ctx ss = {&job, s};
        if (engines > 1u) {
            bm_sme_pool_run(sync_sme_worker, &ss, engines);
        } else {
            sme_bsr_single_strip(&job, 0u, s, 0u);
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public CPU execution entry points
// ---------------------------------------------------------------------------

bm_status bm_cpu_sparse_run_rows(bm_cpu_sparse *plan, double alpha, double beta,
                                 const void *b, void *c, uint32_t row_start,
                                 uint32_t row_count)
{
    if (plan == NULL || b == NULL || c == NULL || b == c) {
        return BM_ERR_ARG;
    }
    if (!isfinite(alpha) || !isfinite(beta)) {
        return BM_ERR_ARG;
    }
    if (row_start > plan->desc.m || row_count > plan->desc.m - row_start) {
        return BM_ERR_ARG;
    }
    uint32_t bs = plan->desc.block_size;
    if (plan->desc.format == BM_SPARSE_BSR &&
        ((row_start % bs) != 0u || (row_count % bs) != 0u)) {
        return BM_ERR_ARG;
    }
    if (row_count == 0u) {
        return BM_OK;
    }

    uint32_t max_threads =
        plan->threads_req > 0u ? plan->threads_req : get_pcores();

    uint32_t br_start = row_start / bs;
    uint32_t br_end = (row_start + row_count) / bs;
    uint32_t slice_nnz = plan->row_ptr[br_end] - plan->row_ptr[br_start];

    if (alpha == 0.0 || slice_nnz == 0u) {
        scale_rows(plan->desc.dtype, c, row_start, row_count, plan->desc.n,
                   beta, max_threads);
        return BM_OK;
    }

    pthread_mutex_lock(&plan->lock);
    bm_status st = BM_OK;
    if (plan->desc.format == BM_SPARSE_CSR) {
        if (plan->desc.n == 1u) {
            run_csr_spmv(plan, alpha, beta, b, c, row_start, row_count,
                         max_threads);
        } else {
            st = run_csr_spmm(plan, alpha, beta, b, c, row_start, row_count,
                              max_threads);
        }
    } else {
        uint32_t min_sme_n =
            (plan->desc.dtype == BM_SPARSE_F64) ? 16u : 32u;
        if (plan->has_sme_pack && plan->desc.n >= min_sme_n) {
            st = run_bsr_sme(plan, alpha, beta, b, c, br_start, br_end,
                             max_threads);
        } else {
            run_bsr_neon(plan, alpha, beta, b, c, br_start, br_end,
                         max_threads);
        }
    }
    pthread_mutex_unlock(&plan->lock);
    return st;
}

bm_status bm_cpu_sparse_run(bm_cpu_sparse *plan, double alpha, double beta,
                            const void *b, void *c)
{
    if (plan == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_sparse_run_rows(plan, alpha, beta, b, c, 0u, plan->desc.m);
}
