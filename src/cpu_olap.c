// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/olap.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

_Static_assert(sizeof(bm_olap_agg_result) == BM_OLAP_AGG_RESULT_BYTES,
               "bm_olap_agg_result must be exactly 40 bytes");

#define OLAP_MAX_BYTES ((size_t)4u << 30)
#define OLAP_SCRATCH_SLOTS 4u
#define OLAP_SCRATCH_TOTAL_CAP (32u * 1024u * 1024u)
#define OLAP_EMPTY_KEY 0xFFFFFFFFu

// ---------------------------------------------------------------------------
// Core Count & Bounded <= 32 MiB CPU Scratch Pool with Destructor
// ---------------------------------------------------------------------------

static pthread_once_t g_olap_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_olap_pcores = 1u;

static void detect_p_cores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_OLAP_MAX_THREADS) {
        cores = BM_OLAP_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_olap_pcores = cores;
}

static uint32_t get_p_cores(void)
{
    pthread_once(&g_olap_pcores_once, detect_p_cores);
    return g_olap_pcores;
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

static inline size_t align128(size_t v)
{
    return (v + 127u) & ~(size_t)127u;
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
    if (mul_overflow_sz(elems, elem_sz, &b) || b > OLAP_MAX_BYTES) {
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

typedef struct olap_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} olap_scratch_slot;

static pthread_mutex_t g_olap_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static olap_scratch_slot g_olap_scratch[OLAP_SCRATCH_SLOTS];
static size_t g_olap_scratch_total = 0u;

static void *olap_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 128u;
    }
    bytes = align128(bytes);
    *slot_out = -1;
    if (bytes <= OLAP_SCRATCH_TOTAL_CAP) {
        pthread_mutex_lock(&g_olap_scratch_lock);
        int best = -1;
        for (uint32_t i = 0u; i < OLAP_SCRATCH_SLOTS; i++) {
            if (!g_olap_scratch[i].in_use && g_olap_scratch[i].ptr != NULL &&
                g_olap_scratch[i].cap >= bytes) {
                if (best < 0 ||
                    g_olap_scratch[i].cap < g_olap_scratch[best].cap) {
                    best = (int)i;
                }
            }
        }
        if (best >= 0) {
            g_olap_scratch[best].in_use = 1;
            *slot_out = best;
            void *p = g_olap_scratch[best].ptr;
            pthread_mutex_unlock(&g_olap_scratch_lock);
            return p;
        }
        int target = -1;
        for (uint32_t i = 0u; i < OLAP_SCRATCH_SLOTS; i++) {
            if (!g_olap_scratch[i].in_use) {
                target = (int)i;
                break;
            }
        }
        if (target >= 0) {
            size_t want = bytes < 262144u ? 262144u : bytes;
            if (want > OLAP_SCRATCH_TOTAL_CAP) {
                want = bytes;
            }
            if (g_olap_scratch[target].ptr != NULL) {
                g_olap_scratch_total -= g_olap_scratch[target].cap;
                free(g_olap_scratch[target].ptr);
                g_olap_scratch[target].ptr = NULL;
                g_olap_scratch[target].cap = 0u;
            }
            // Evict other idle slots if needed to keep aggregate <= 32 MiB.
            for (uint32_t i = 0u;
                 i < OLAP_SCRATCH_SLOTS &&
                 g_olap_scratch_total + want > OLAP_SCRATCH_TOTAL_CAP;
                 i++) {
                if ((int)i != target && !g_olap_scratch[i].in_use &&
                    g_olap_scratch[i].ptr != NULL) {
                    g_olap_scratch_total -= g_olap_scratch[i].cap;
                    free(g_olap_scratch[i].ptr);
                    g_olap_scratch[i].ptr = NULL;
                    g_olap_scratch[i].cap = 0u;
                }
            }
            if (g_olap_scratch_total + want <= OLAP_SCRATCH_TOTAL_CAP) {
                void *p = NULL;
                if (posix_memalign(&p, 128u, want) == 0 && p != NULL) {
                    g_olap_scratch[target].ptr = p;
                    g_olap_scratch[target].cap = want;
                    g_olap_scratch[target].in_use = 1;
                    g_olap_scratch_total += want;
                    *slot_out = target;
                    pthread_mutex_unlock(&g_olap_scratch_lock);
                    return p;
                }
            }
        }
        pthread_mutex_unlock(&g_olap_scratch_lock);
    }
    void *p = NULL;
    if (posix_memalign(&p, 128u, bytes) != 0) {
        return NULL;
    }
    return p;
}

static void olap_scratch_return(void *ptr, int slot)
{
    if (ptr == NULL) {
        return;
    }
    if (slot >= 0 && (uint32_t)slot < OLAP_SCRATCH_SLOTS) {
        pthread_mutex_lock(&g_olap_scratch_lock);
        g_olap_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_olap_scratch_lock);
        return;
    }
    free(ptr);
}

__attribute__((destructor)) static void olap_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_olap_scratch_lock);
    for (uint32_t i = 0u; i < OLAP_SCRATCH_SLOTS; i++) {
        if (g_olap_scratch[i].ptr != NULL) {
            free(g_olap_scratch[i].ptr);
            g_olap_scratch[i].ptr = NULL;
            g_olap_scratch[i].cap = 0u;
            g_olap_scratch[i].in_use = 0;
        }
    }
    g_olap_scratch_total = 0u;
    pthread_mutex_unlock(&g_olap_scratch_lock);
}

// ---------------------------------------------------------------------------
// Descriptor Validation
// ---------------------------------------------------------------------------

static inline int valid_cmp(bm_olap_cmp c)
{
    return c >= BM_OLAP_CMP_BETWEEN && c <= BM_OLAP_CMP_GE;
}

bm_status bm_olap_filter_u32_desc_check(const bm_olap_filter_u32_desc *desc)
{
    if (desc == NULL || desc->n == 0u || !valid_cmp(desc->cmp) ||
        desc->has_col2 > 1u || desc->has_mask > 1u) {
        return BM_ERR_ARG;
    }
    if (desc->has_col2 != 0u && !valid_cmp(desc->cmp2)) {
        return BM_ERR_ARG;
    }
    if (!check_bytes(desc->n, sizeof(uint32_t), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_olap_filter_f32_desc_check(const bm_olap_filter_f32_desc *desc)
{
    if (desc == NULL || desc->n == 0u || !valid_cmp(desc->cmp) ||
        desc->has_col2 > 1u || desc->has_mask > 1u) {
        return BM_ERR_ARG;
    }
    if (desc->has_col2 != 0u && !valid_cmp(desc->cmp2)) {
        return BM_ERR_ARG;
    }
    if (!check_bytes(desc->n, sizeof(float), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_olap_group_desc_check(const bm_olap_group_desc *desc)
{
    if (desc == NULL || desc->n == 0u || desc->num_groups == 0u) {
        return BM_ERR_ARG;
    }
    if (desc->mode != BM_OLAP_GROUP_DENSE && desc->mode != BM_OLAP_GROUP_HASH) {
        return BM_ERR_ARG;
    }
    if (desc->val_dtype != BM_OLAP_F32 && desc->val_dtype != BM_OLAP_I32) {
        return BM_ERR_ARG;
    }
    if (!check_bytes(desc->n, sizeof(uint32_t), NULL) ||
        !check_bytes(desc->num_groups, sizeof(uint64_t), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_olap_join_desc_check(const bm_olap_join_desc *desc)
{
    if (desc == NULL || desc->n_probe == 0u || desc->out_cap == 0u) {
        return BM_ERR_ARG;
    }
    if (desc->kind != BM_OLAP_JOIN_INNER && desc->kind != BM_OLAP_JOIN_SEMI &&
        desc->kind != BM_OLAP_JOIN_ANTI) {
        return BM_ERR_ARG;
    }
    if (!check_bytes(desc->n_build, sizeof(uint32_t), NULL) ||
        !check_bytes(desc->n_probe, sizeof(uint32_t), NULL) ||
        !check_bytes(desc->out_cap, sizeof(uint32_t), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_olap_filter_agg_desc_check(const bm_olap_filter_agg_desc *desc)
{
    if (desc == NULL || desc->n == 0u || desc->has_col_b > 1u ||
        !valid_cmp(desc->cmp_a)) {
        return BM_ERR_ARG;
    }
    if (desc->pred_dtype != BM_OLAP_F32 && desc->pred_dtype != BM_OLAP_U32) {
        return BM_ERR_ARG;
    }
    if (desc->val_dtype != BM_OLAP_F32 && desc->val_dtype != BM_OLAP_I32) {
        return BM_ERR_ARG;
    }
    if (desc->has_col_b != 0u && !valid_cmp(desc->cmp_b)) {
        return BM_ERR_ARG;
    }
    if (!check_bytes(desc->n, sizeof(uint32_t), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Hashing & NEON Predicate / Compress-Store Helpers
// ---------------------------------------------------------------------------

static inline uint32_t olap_hash_u32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x;
}

static inline uint32_t next_pow2_u32(uint32_t v)
{
    if (v <= 1u) {
        return 1u;
    }
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

// 4-element 32-bit NEON compress-store permutation table (256 B in L1D).
static const uint8_t k_perm4[16][16] = {
    {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
    {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
    {4, 5, 6, 7, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
    {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 0, 1, 2, 3},
    {8, 9, 10, 11, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
    {0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 0, 1, 2, 3},
    {4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 0, 1, 2, 3},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3},
    {12, 13, 14, 15, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
    {0, 1, 2, 3, 12, 13, 14, 15, 0, 1, 2, 3, 0, 1, 2, 3},
    {4, 5, 6, 7, 12, 13, 14, 15, 0, 1, 2, 3, 0, 1, 2, 3},
    {0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 0, 1, 2, 3},
    {8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 0, 1, 2, 3},
    {0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3},
    {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
};

static const uint8_t k_pop4[16] = {
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
};

static inline uint32_t neon_mask16(uint32x4_t m0, uint32x4_t m1, uint32x4_t m2,
                                   uint32x4_t m3)
{
    static const uint8_t k_bits[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                       1, 2, 4, 8, 16, 32, 64, 128};
    uint16x8_t p01 =
        vuzp1q_u16(vreinterpretq_u16_u32(m0), vreinterpretq_u16_u32(m1));
    uint16x8_t p23 =
        vuzp1q_u16(vreinterpretq_u16_u32(m2), vreinterpretq_u16_u32(m3));
    uint8x16_t b16 =
        vuzp1q_u8(vreinterpretq_u8_u16(p01), vreinterpretq_u8_u16(p23));
    uint8x16_t w = vandq_u8(b16, vld1q_u8(k_bits));
    return (uint32_t)vaddv_u8(vget_low_u8(w)) |
           ((uint32_t)vaddv_u8(vget_high_u8(w)) << 8);
}

static inline int eval_u32_scalar(uint32_t x, bm_olap_cmp cmp, uint32_t lo,
                                  uint32_t hi)
{
    switch (cmp) {
    case BM_OLAP_CMP_BETWEEN:
        return x >= lo && x <= hi;
    case BM_OLAP_CMP_EQ:
        return x == lo;
    case BM_OLAP_CMP_NE:
        return x != lo;
    case BM_OLAP_CMP_LT:
        return x < lo;
    case BM_OLAP_CMP_LE:
        return x <= lo;
    case BM_OLAP_CMP_GT:
        return x > lo;
    case BM_OLAP_CMP_GE:
        return x >= lo;
    }
    return 0;
}

static inline int eval_f32_scalar(float x, bm_olap_cmp cmp, float lo, float hi)
{
    switch (cmp) {
    case BM_OLAP_CMP_BETWEEN:
        return x >= lo && x <= hi;
    case BM_OLAP_CMP_EQ:
        return x == lo;
    case BM_OLAP_CMP_NE:
        return x != lo;
    case BM_OLAP_CMP_LT:
        return x < lo;
    case BM_OLAP_CMP_LE:
        return x <= lo;
    case BM_OLAP_CMP_GT:
        return x > lo;
    case BM_OLAP_CMP_GE:
        return x >= lo;
    }
    return 0;
}

static inline uint32x4_t eval_u32_vec(uint32x4_t x, bm_olap_cmp cmp,
                                      uint32x4_t vlo, uint32x4_t vhi)
{
    switch (cmp) {
    case BM_OLAP_CMP_BETWEEN:
        return vandq_u32(vcgeq_u32(x, vlo), vcleq_u32(x, vhi));
    case BM_OLAP_CMP_EQ:
        return vceqq_u32(x, vlo);
    case BM_OLAP_CMP_NE:
        return vmvnq_u32(vceqq_u32(x, vlo));
    case BM_OLAP_CMP_LT:
        return vcltq_u32(x, vlo);
    case BM_OLAP_CMP_LE:
        return vcleq_u32(x, vlo);
    case BM_OLAP_CMP_GT:
        return vcgtq_u32(x, vlo);
    case BM_OLAP_CMP_GE:
        return vcgeq_u32(x, vlo);
    }
    return vdupq_n_u32(0u);
}

static inline uint32x4_t eval_f32_vec(float32x4_t x, bm_olap_cmp cmp,
                                      float32x4_t vlo, float32x4_t vhi)
{
    switch (cmp) {
    case BM_OLAP_CMP_BETWEEN:
        return vandq_u32(vcgeq_f32(x, vlo), vcleq_f32(x, vhi));
    case BM_OLAP_CMP_EQ:
        return vceqq_f32(x, vlo);
    case BM_OLAP_CMP_NE:
        return vmvnq_u32(vceqq_f32(x, vlo));
    case BM_OLAP_CMP_LT:
        return vcltq_f32(x, vlo);
    case BM_OLAP_CMP_LE:
        return vcleq_f32(x, vlo);
    case BM_OLAP_CMP_GT:
        return vcgtq_f32(x, vlo);
    case BM_OLAP_CMP_GE:
        return vcgeq_f32(x, vlo);
    }
    return vdupq_n_u32(0u);
}

static inline void load_mask16_u32(const uint8_t *mask, uint32_t i,
                                   uint32x4_t *m0, uint32x4_t *m1,
                                   uint32x4_t *m2, uint32x4_t *m3)
{
    uint8x16_t raw = vld1q_u8(mask + i);
    uint8x16_t nz = vtstq_u8(raw, raw);
    uint16x8_t lo16 = vmovl_u8(vget_low_u8(nz));
    uint16x8_t hi16 = vmovl_u8(vget_high_u8(nz));
    // Widen 0x00FF -> 0xFFFFFFFF via signed arithmetic right shift.
    int16x8_t sl = vshrq_n_s16(vshlq_n_s16(vreinterpretq_s16_u16(lo16), 8), 8);
    int16x8_t sh = vshrq_n_s16(vshlq_n_s16(vreinterpretq_s16_u16(hi16), 8), 8);
    *m0 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(sl)));
    *m1 = vreinterpretq_u32_s32(vmovl_s16(vget_high_s16(sl)));
    *m2 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(sh)));
    *m3 = vreinterpretq_u32_s32(vmovl_s16(vget_high_s16(sh)));
}

static inline void emit_u32_4(uint32_t m4, uint32_t base_i, uint32x4_t vals,
                              uint32_t *out_idx, uint32_t *out_val,
                              uint32_t *pos_io, uint32_t safe_end)
{
    if (m4 == 0u) {
        return;
    }
    uint32_t pos = *pos_io;
    uint32_t cnt = k_pop4[m4];
    if (pos + 4u <= safe_end) {
        uint8x16_t perm = vld1q_u8(k_perm4[m4]);
        if (out_idx != NULL) {
            static const uint32_t k_off[4] = {0u, 1u, 2u, 3u};
            uint32x4_t idx = vaddq_u32(vdupq_n_u32(base_i), vld1q_u32(k_off));
            uint8x16_t c = vqtbl1q_u8(vreinterpretq_u8_u32(idx), perm);
            vst1q_u32(out_idx + pos, vreinterpretq_u32_u8(c));
        }
        if (out_val != NULL) {
            uint8x16_t c = vqtbl1q_u8(vreinterpretq_u8_u32(vals), perm);
            vst1q_u32(out_val + pos, vreinterpretq_u32_u8(c));
        }
        *pos_io = pos + cnt;
    } else {
        uint32_t vtmp[4];
        if (out_val != NULL) {
            vst1q_u32(vtmp, vals);
        }
        for (uint32_t k = 0u; k < 4u; k++) {
            if ((m4 >> k) & 1u) {
                if (out_idx != NULL) {
                    out_idx[pos] = base_i + k;
                }
                if (out_val != NULL) {
                    out_val[pos] = vtmp[k];
                }
                pos++;
            }
        }
        *pos_io = pos;
    }
}

// ---------------------------------------------------------------------------
// 1. Multi-Predicate Filter & Stream Compaction (U32 & F32)
// ---------------------------------------------------------------------------

typedef struct filter_u32_ctx {
    const bm_olap_filter_u32_desc *desc;
    const uint32_t *col;
    const uint32_t *col2;
    const uint8_t *mask;
    uint32_t *out_idx;
    uint32_t *out_val;
    uint32_t r_start;
    uint32_t r_end;
    uint32_t parts;
    uint32_t counts[BM_OLAP_MAX_THREADS];
    uint32_t offsets[BM_OLAP_MAX_THREADS];
} filter_u32_ctx;

static void filter_u32_count_part(void *vctx, uint32_t t)
{
    filter_u32_ctx *ctx = (filter_u32_ctx *)vctx;
    const bm_olap_filter_u32_desc *d = ctx->desc;
    uint32_t total = ctx->r_end - ctx->r_start;
    uint32_t i0 = ctx->r_start + (uint32_t)(((uint64_t)total * t) / ctx->parts);
    uint32_t i1 =
        ctx->r_start + (uint32_t)(((uint64_t)total * (t + 1u)) / ctx->parts);
    const uint32_t *col = ctx->col;
    const uint32_t *col2 = ctx->col2;
    const uint8_t *mask = ctx->mask;
    uint32x4_t vlo = vdupq_n_u32(d->lo);
    uint32x4_t vhi = vdupq_n_u32(d->hi);
    uint32x4_t vlo2 = vdupq_n_u32(d->lo2);
    uint32x4_t vhi2 = vdupq_n_u32(d->hi2);

    uint32_t cnt = 0u;
    uint32_t i = i0;
    if (d->has_col2 == 0u && d->has_mask == 0u &&
        d->cmp == BM_OLAP_CMP_BETWEEN) {
        uint32x4_t vacc = vdupq_n_u32(0u);
        for (; i + 16u <= i1; i += 16u) {
            uint32x4_t x0 = vld1q_u32(col + i);
            uint32x4_t x1 = vld1q_u32(col + i + 4u);
            uint32x4_t x2 = vld1q_u32(col + i + 8u);
            uint32x4_t x3 = vld1q_u32(col + i + 12u);
            uint32x4_t m0 = vandq_u32(vcgeq_u32(x0, vlo), vcleq_u32(x0, vhi));
            uint32x4_t m1 = vandq_u32(vcgeq_u32(x1, vlo), vcleq_u32(x1, vhi));
            uint32x4_t m2 = vandq_u32(vcgeq_u32(x2, vlo), vcleq_u32(x2, vhi));
            uint32x4_t m3 = vandq_u32(vcgeq_u32(x3, vlo), vcleq_u32(x3, vhi));
            vacc = vsubq_u32(vacc, vaddq_u32(vaddq_u32(m0, m1),
                                             vaddq_u32(m2, m3)));
        }
        cnt += vaddvq_u32(vacc);
    } else {
        uint32x4_t vacc = vdupq_n_u32(0u);
        for (; i + 16u <= i1; i += 16u) {
            uint32x4_t m0 = eval_u32_vec(vld1q_u32(col + i), d->cmp, vlo, vhi);
            uint32x4_t m1 =
                eval_u32_vec(vld1q_u32(col + i + 4u), d->cmp, vlo, vhi);
            uint32x4_t m2 =
                eval_u32_vec(vld1q_u32(col + i + 8u), d->cmp, vlo, vhi);
            uint32x4_t m3 =
                eval_u32_vec(vld1q_u32(col + i + 12u), d->cmp, vlo, vhi);
            if (d->has_col2 != 0u) {
                m0 = vandq_u32(
                    m0, eval_u32_vec(vld1q_u32(col2 + i), d->cmp2, vlo2, vhi2));
                m1 = vandq_u32(m1, eval_u32_vec(vld1q_u32(col2 + i + 4u),
                                                d->cmp2, vlo2, vhi2));
                m2 = vandq_u32(m2, eval_u32_vec(vld1q_u32(col2 + i + 8u),
                                                d->cmp2, vlo2, vhi2));
                m3 = vandq_u32(m3, eval_u32_vec(vld1q_u32(col2 + i + 12u),
                                                d->cmp2, vlo2, vhi2));
            }
            if (d->has_mask != 0u) {
                uint32x4_t k0, k1, k2, k3;
                load_mask16_u32(mask, i, &k0, &k1, &k2, &k3);
                m0 = vandq_u32(m0, k0);
                m1 = vandq_u32(m1, k1);
                m2 = vandq_u32(m2, k2);
                m3 = vandq_u32(m3, k3);
            }
            vacc = vsubq_u32(vacc, vaddq_u32(vaddq_u32(m0, m1),
                                             vaddq_u32(m2, m3)));
        }
        cnt += vaddvq_u32(vacc);
    }
    for (; i < i1; i++) {
        int ok = eval_u32_scalar(col[i], d->cmp, d->lo, d->hi);
        if (ok && d->has_col2 != 0u) {
            ok = eval_u32_scalar(col2[i], d->cmp2, d->lo2, d->hi2);
        }
        if (ok && d->has_mask != 0u) {
            ok = mask[i] != 0u;
        }
        cnt += (uint32_t)ok;
    }
    ctx->counts[t] = cnt;
}

static void filter_u32_scatter_part(void *vctx, uint32_t t)
{
    filter_u32_ctx *ctx = (filter_u32_ctx *)vctx;
    if (ctx->counts[t] == 0u) {
        return;
    }
    const bm_olap_filter_u32_desc *d = ctx->desc;
    uint32_t total = ctx->r_end - ctx->r_start;
    uint32_t i0 = ctx->r_start + (uint32_t)(((uint64_t)total * t) / ctx->parts);
    uint32_t i1 =
        ctx->r_start + (uint32_t)(((uint64_t)total * (t + 1u)) / ctx->parts);
    const uint32_t *col = ctx->col;
    const uint32_t *col2 = ctx->col2;
    const uint8_t *mask = ctx->mask;
    uint32_t *out_idx = ctx->out_idx;
    uint32_t *out_val = ctx->out_val;
    uint32_t pos = ctx->offsets[t];
    uint32_t safe_end = pos + ctx->counts[t];

    uint32x4_t vlo = vdupq_n_u32(d->lo);
    uint32x4_t vhi = vdupq_n_u32(d->hi);
    uint32x4_t vlo2 = vdupq_n_u32(d->lo2);
    uint32x4_t vhi2 = vdupq_n_u32(d->hi2);

    uint32_t i = i0;
    for (; i + 16u <= i1; i += 16u) {
        uint32x4_t x0 = vld1q_u32(col + i);
        uint32x4_t x1 = vld1q_u32(col + i + 4u);
        uint32x4_t x2 = vld1q_u32(col + i + 8u);
        uint32x4_t x3 = vld1q_u32(col + i + 12u);
        uint32x4_t m0 = eval_u32_vec(x0, d->cmp, vlo, vhi);
        uint32x4_t m1 = eval_u32_vec(x1, d->cmp, vlo, vhi);
        uint32x4_t m2 = eval_u32_vec(x2, d->cmp, vlo, vhi);
        uint32x4_t m3 = eval_u32_vec(x3, d->cmp, vlo, vhi);
        if (d->has_col2 != 0u) {
            m0 = vandq_u32(
                m0, eval_u32_vec(vld1q_u32(col2 + i), d->cmp2, vlo2, vhi2));
            m1 = vandq_u32(m1, eval_u32_vec(vld1q_u32(col2 + i + 4u), d->cmp2,
                                            vlo2, vhi2));
            m2 = vandq_u32(m2, eval_u32_vec(vld1q_u32(col2 + i + 8u), d->cmp2,
                                            vlo2, vhi2));
            m3 = vandq_u32(m3, eval_u32_vec(vld1q_u32(col2 + i + 12u), d->cmp2,
                                            vlo2, vhi2));
        }
        if (d->has_mask != 0u) {
            uint32x4_t k0, k1, k2, k3;
            load_mask16_u32(mask, i, &k0, &k1, &k2, &k3);
            m0 = vandq_u32(m0, k0);
            m1 = vandq_u32(m1, k1);
            m2 = vandq_u32(m2, k2);
            m3 = vandq_u32(m3, k3);
        }
        uint32_t bits = neon_mask16(m0, m1, m2, m3);
        if (bits != 0u) {
            emit_u32_4(bits & 15u, i, x0, out_idx, out_val, &pos, safe_end);
            emit_u32_4((bits >> 4) & 15u, i + 4u, x1, out_idx, out_val, &pos,
                       safe_end);
            emit_u32_4((bits >> 8) & 15u, i + 8u, x2, out_idx, out_val, &pos,
                       safe_end);
            emit_u32_4((bits >> 12) & 15u, i + 12u, x3, out_idx, out_val, &pos,
                       safe_end);
        }
    }
    for (; i < i1; i++) {
        int ok = eval_u32_scalar(col[i], d->cmp, d->lo, d->hi);
        if (ok && d->has_col2 != 0u) {
            ok = eval_u32_scalar(col2[i], d->cmp2, d->lo2, d->hi2);
        }
        if (ok && d->has_mask != 0u) {
            ok = mask[i] != 0u;
        }
        if (ok) {
            if (out_idx != NULL) {
                out_idx[pos] = i;
            }
            if (out_val != NULL) {
                out_val[pos] = col[i];
            }
            pos++;
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_olap_filter_u32_range(
    const bm_olap_filter_u32_desc *desc, const uint32_t *col,
    const uint32_t *col2, const uint8_t *mask, uint32_t *out_idx,
    uint32_t *out_val, uint32_t r_start, uint32_t r_end, uint32_t *count_out,
    uint32_t threads)
{
    if (r_end <= r_start) {
        if (count_out != NULL) {
            *count_out = 0u;
        }
        return BM_OK;
    }
    uint32_t len = r_end - r_start;
    uint32_t nt = resolve_threads(threads, len, 32768u);
    if (nt <= 1u) {
        uint32_t pos = 0u;
        uint32x4_t vlo = vdupq_n_u32(desc->lo);
        uint32x4_t vhi = vdupq_n_u32(desc->hi);
        uint32x4_t vlo2 = vdupq_n_u32(desc->lo2);
        uint32x4_t vhi2 = vdupq_n_u32(desc->hi2);
        uint32_t i = r_start;
        for (; i + 16u <= r_end; i += 16u) {
            uint32x4_t x0 = vld1q_u32(col + i);
            uint32x4_t x1 = vld1q_u32(col + i + 4u);
            uint32x4_t x2 = vld1q_u32(col + i + 8u);
            uint32x4_t x3 = vld1q_u32(col + i + 12u);
            uint32x4_t m0 = eval_u32_vec(x0, desc->cmp, vlo, vhi);
            uint32x4_t m1 = eval_u32_vec(x1, desc->cmp, vlo, vhi);
            uint32x4_t m2 = eval_u32_vec(x2, desc->cmp, vlo, vhi);
            uint32x4_t m3 = eval_u32_vec(x3, desc->cmp, vlo, vhi);
            if (desc->has_col2 != 0u) {
                m0 = vandq_u32(m0, eval_u32_vec(vld1q_u32(col2 + i), desc->cmp2,
                                                vlo2, vhi2));
                m1 = vandq_u32(m1, eval_u32_vec(vld1q_u32(col2 + i + 4u),
                                                desc->cmp2, vlo2, vhi2));
                m2 = vandq_u32(m2, eval_u32_vec(vld1q_u32(col2 + i + 8u),
                                                desc->cmp2, vlo2, vhi2));
                m3 = vandq_u32(m3, eval_u32_vec(vld1q_u32(col2 + i + 12u),
                                                desc->cmp2, vlo2, vhi2));
            }
            if (desc->has_mask != 0u) {
                uint32x4_t k0, k1, k2, k3;
                load_mask16_u32(mask, i, &k0, &k1, &k2, &k3);
                m0 = vandq_u32(m0, k0);
                m1 = vandq_u32(m1, k1);
                m2 = vandq_u32(m2, k2);
                m3 = vandq_u32(m3, k3);
            }
            uint32_t bits = neon_mask16(m0, m1, m2, m3);
            if (bits != 0u) {
                emit_u32_4(bits & 15u, i, x0, out_idx, out_val, &pos, len);
                emit_u32_4((bits >> 4) & 15u, i + 4u, x1, out_idx, out_val,
                           &pos, len);
                emit_u32_4((bits >> 8) & 15u, i + 8u, x2, out_idx, out_val,
                           &pos, len);
                emit_u32_4((bits >> 12) & 15u, i + 12u, x3, out_idx, out_val,
                           &pos, len);
            }
        }
        for (; i < r_end; i++) {
            int ok = eval_u32_scalar(col[i], desc->cmp, desc->lo, desc->hi);
            if (ok && desc->has_col2 != 0u) {
                ok = eval_u32_scalar(col2[i], desc->cmp2, desc->lo2, desc->hi2);
            }
            if (ok && desc->has_mask != 0u) {
                ok = mask[i] != 0u;
            }
            if (ok) {
                if (out_idx != NULL) {
                    out_idx[pos] = i;
                }
                if (out_val != NULL) {
                    out_val[pos] = col[i];
                }
                pos++;
            }
        }
        if (count_out != NULL) {
            *count_out = pos;
        }
        return BM_OK;
    }

    filter_u32_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.desc = desc;
    ctx.col = col;
    ctx.col2 = col2;
    ctx.mask = mask;
    ctx.out_idx = out_idx;
    ctx.out_val = out_val;
    ctx.r_start = r_start;
    ctx.r_end = r_end;
    ctx.parts = nt;

    bm_sme_pool_run(filter_u32_count_part, &ctx, nt);
    uint32_t total = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        ctx.offsets[t] = total;
        total += ctx.counts[t];
    }
    if (total > 0u) {
        bm_sme_pool_run(filter_u32_scatter_part, &ctx, nt);
    }
    if (count_out != NULL) {
        *count_out = total;
    }
    return BM_OK;
}

bm_status bm_cpu_olap_filter_u32(const bm_olap_filter_u32_desc *desc,
                                 const uint32_t *col, const uint32_t *col2,
                                 const uint8_t *mask, uint32_t *out_idx,
                                 uint32_t *out_val,
                                 bm_olap_filter_info *info_out,
                                 uint32_t threads)
{
    bm_status st = bm_olap_filter_u32_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_OLAP_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (col == NULL || (out_idx == NULL && out_val == NULL)) {
        return BM_ERR_ARG;
    }
    if (desc->has_col2 != 0u && col2 == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->has_mask != 0u && mask == NULL) {
        return BM_ERR_ARG;
    }
    size_t col_b = (size_t)desc->n * sizeof(uint32_t);
    size_t msk_b = (size_t)desc->n;
    if (ptrs_overlap(out_idx, col_b, col, col_b) ||
        ptrs_overlap(out_val, col_b, col, col_b) ||
        ptrs_overlap(out_idx, col_b, out_val, col_b) ||
        (desc->has_col2 != 0u &&
         (ptrs_overlap(out_idx, col_b, col2, col_b) ||
          ptrs_overlap(out_val, col_b, col2, col_b))) ||
        (desc->has_mask != 0u &&
         (ptrs_overlap(out_idx, col_b, mask, msk_b) ||
          ptrs_overlap(out_val, col_b, mask, msk_b)))) {
        return BM_ERR_ARG;
    }

    uint32_t cnt = 0u;
    st = bm_cpu_olap_filter_u32_range(desc, col, col2, mask, out_idx, out_val,
                                      0u, desc->n, &cnt, threads);
    if (st == BM_OK && info_out != NULL) {
        info_out->count = cnt;
        info_out->gpu_count = 0u;
        info_out->cpu_count = cnt;
    }
    return st;
}

typedef struct filter_f32_ctx {
    const bm_olap_filter_f32_desc *desc;
    const float *col;
    const float *col2;
    const uint8_t *mask;
    uint32_t *out_idx;
    float *out_val;
    uint32_t r_start;
    uint32_t r_end;
    uint32_t parts;
    uint32_t counts[BM_OLAP_MAX_THREADS];
    uint32_t offsets[BM_OLAP_MAX_THREADS];
} filter_f32_ctx;

static void filter_f32_count_part(void *vctx, uint32_t t)
{
    filter_f32_ctx *ctx = (filter_f32_ctx *)vctx;
    const bm_olap_filter_f32_desc *d = ctx->desc;
    uint32_t total = ctx->r_end - ctx->r_start;
    uint32_t i0 = ctx->r_start + (uint32_t)(((uint64_t)total * t) / ctx->parts);
    uint32_t i1 =
        ctx->r_start + (uint32_t)(((uint64_t)total * (t + 1u)) / ctx->parts);
    const float *col = ctx->col;
    const float *col2 = ctx->col2;
    const uint8_t *mask = ctx->mask;
    float32x4_t vlo = vdupq_n_f32(d->lo);
    float32x4_t vhi = vdupq_n_f32(d->hi);
    float32x4_t vlo2 = vdupq_n_f32(d->lo2);
    float32x4_t vhi2 = vdupq_n_f32(d->hi2);

    uint32_t cnt = 0u;
    uint32_t i = i0;
    if (d->has_col2 == 0u && d->has_mask == 0u &&
        d->cmp == BM_OLAP_CMP_BETWEEN) {
        uint32x4_t vacc = vdupq_n_u32(0u);
        for (; i + 16u <= i1; i += 16u) {
            float32x4_t x0 = vld1q_f32(col + i);
            float32x4_t x1 = vld1q_f32(col + i + 4u);
            float32x4_t x2 = vld1q_f32(col + i + 8u);
            float32x4_t x3 = vld1q_f32(col + i + 12u);
            uint32x4_t m0 = vandq_u32(vcgeq_f32(x0, vlo), vcleq_f32(x0, vhi));
            uint32x4_t m1 = vandq_u32(vcgeq_f32(x1, vlo), vcleq_f32(x1, vhi));
            uint32x4_t m2 = vandq_u32(vcgeq_f32(x2, vlo), vcleq_f32(x2, vhi));
            uint32x4_t m3 = vandq_u32(vcgeq_f32(x3, vlo), vcleq_f32(x3, vhi));
            vacc = vsubq_u32(vacc, vaddq_u32(vaddq_u32(m0, m1),
                                             vaddq_u32(m2, m3)));
        }
        cnt += vaddvq_u32(vacc);
    } else {
        uint32x4_t vacc = vdupq_n_u32(0u);
        for (; i + 16u <= i1; i += 16u) {
            uint32x4_t m0 = eval_f32_vec(vld1q_f32(col + i), d->cmp, vlo, vhi);
            uint32x4_t m1 =
                eval_f32_vec(vld1q_f32(col + i + 4u), d->cmp, vlo, vhi);
            uint32x4_t m2 =
                eval_f32_vec(vld1q_f32(col + i + 8u), d->cmp, vlo, vhi);
            uint32x4_t m3 =
                eval_f32_vec(vld1q_f32(col + i + 12u), d->cmp, vlo, vhi);
            if (d->has_col2 != 0u) {
                m0 = vandq_u32(
                    m0, eval_f32_vec(vld1q_f32(col2 + i), d->cmp2, vlo2, vhi2));
                m1 = vandq_u32(m1, eval_f32_vec(vld1q_f32(col2 + i + 4u),
                                                d->cmp2, vlo2, vhi2));
                m2 = vandq_u32(m2, eval_f32_vec(vld1q_f32(col2 + i + 8u),
                                                d->cmp2, vlo2, vhi2));
                m3 = vandq_u32(m3, eval_f32_vec(vld1q_f32(col2 + i + 12u),
                                                d->cmp2, vlo2, vhi2));
            }
            if (d->has_mask != 0u) {
                uint32x4_t k0, k1, k2, k3;
                load_mask16_u32(mask, i, &k0, &k1, &k2, &k3);
                m0 = vandq_u32(m0, k0);
                m1 = vandq_u32(m1, k1);
                m2 = vandq_u32(m2, k2);
                m3 = vandq_u32(m3, k3);
            }
            vacc = vsubq_u32(vacc, vaddq_u32(vaddq_u32(m0, m1),
                                             vaddq_u32(m2, m3)));
        }
        cnt += vaddvq_u32(vacc);
    }
    for (; i < i1; i++) {
        int ok = eval_f32_scalar(col[i], d->cmp, d->lo, d->hi);
        if (ok && d->has_col2 != 0u) {
            ok = eval_f32_scalar(col2[i], d->cmp2, d->lo2, d->hi2);
        }
        if (ok && d->has_mask != 0u) {
            ok = mask[i] != 0u;
        }
        cnt += (uint32_t)ok;
    }
    ctx->counts[t] = cnt;
}

static void filter_f32_scatter_part(void *vctx, uint32_t t)
{
    filter_f32_ctx *ctx = (filter_f32_ctx *)vctx;
    if (ctx->counts[t] == 0u) {
        return;
    }
    const bm_olap_filter_f32_desc *d = ctx->desc;
    uint32_t total = ctx->r_end - ctx->r_start;
    uint32_t i0 = ctx->r_start + (uint32_t)(((uint64_t)total * t) / ctx->parts);
    uint32_t i1 =
        ctx->r_start + (uint32_t)(((uint64_t)total * (t + 1u)) / ctx->parts);
    const float *col = ctx->col;
    const float *col2 = ctx->col2;
    const uint8_t *mask = ctx->mask;
    uint32_t *out_idx = ctx->out_idx;
    uint32_t *out_val_u = (uint32_t *)ctx->out_val;
    uint32_t pos = ctx->offsets[t];
    uint32_t safe_end = pos + ctx->counts[t];

    float32x4_t vlo = vdupq_n_f32(d->lo);
    float32x4_t vhi = vdupq_n_f32(d->hi);
    float32x4_t vlo2 = vdupq_n_f32(d->lo2);
    float32x4_t vhi2 = vdupq_n_f32(d->hi2);

    uint32_t i = i0;
    for (; i + 16u <= i1; i += 16u) {
        float32x4_t x0 = vld1q_f32(col + i);
        float32x4_t x1 = vld1q_f32(col + i + 4u);
        float32x4_t x2 = vld1q_f32(col + i + 8u);
        float32x4_t x3 = vld1q_f32(col + i + 12u);
        uint32x4_t m0 = eval_f32_vec(x0, d->cmp, vlo, vhi);
        uint32x4_t m1 = eval_f32_vec(x1, d->cmp, vlo, vhi);
        uint32x4_t m2 = eval_f32_vec(x2, d->cmp, vlo, vhi);
        uint32x4_t m3 = eval_f32_vec(x3, d->cmp, vlo, vhi);
        if (d->has_col2 != 0u) {
            m0 = vandq_u32(
                m0, eval_f32_vec(vld1q_f32(col2 + i), d->cmp2, vlo2, vhi2));
            m1 = vandq_u32(m1, eval_f32_vec(vld1q_f32(col2 + i + 4u), d->cmp2,
                                            vlo2, vhi2));
            m2 = vandq_u32(m2, eval_f32_vec(vld1q_f32(col2 + i + 8u), d->cmp2,
                                            vlo2, vhi2));
            m3 = vandq_u32(m3, eval_f32_vec(vld1q_f32(col2 + i + 12u), d->cmp2,
                                            vlo2, vhi2));
        }
        if (d->has_mask != 0u) {
            uint32x4_t k0, k1, k2, k3;
            load_mask16_u32(mask, i, &k0, &k1, &k2, &k3);
            m0 = vandq_u32(m0, k0);
            m1 = vandq_u32(m1, k1);
            m2 = vandq_u32(m2, k2);
            m3 = vandq_u32(m3, k3);
        }
        uint32_t bits = neon_mask16(m0, m1, m2, m3);
        if (bits != 0u) {
            emit_u32_4(bits & 15u, i, vreinterpretq_u32_f32(x0), out_idx,
                       out_val_u, &pos, safe_end);
            emit_u32_4((bits >> 4) & 15u, i + 4u, vreinterpretq_u32_f32(x1),
                       out_idx, out_val_u, &pos, safe_end);
            emit_u32_4((bits >> 8) & 15u, i + 8u, vreinterpretq_u32_f32(x2),
                       out_idx, out_val_u, &pos, safe_end);
            emit_u32_4((bits >> 12) & 15u, i + 12u, vreinterpretq_u32_f32(x3),
                       out_idx, out_val_u, &pos, safe_end);
        }
    }
    for (; i < i1; i++) {
        int ok = eval_f32_scalar(col[i], d->cmp, d->lo, d->hi);
        if (ok && d->has_col2 != 0u) {
            ok = eval_f32_scalar(col2[i], d->cmp2, d->lo2, d->hi2);
        }
        if (ok && d->has_mask != 0u) {
            ok = mask[i] != 0u;
        }
        if (ok) {
            if (out_idx != NULL) {
                out_idx[pos] = i;
            }
            if (ctx->out_val != NULL) {
                ctx->out_val[pos] = col[i];
            }
            pos++;
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_olap_filter_f32_range(
    const bm_olap_filter_f32_desc *desc, const float *col, const float *col2,
    const uint8_t *mask, uint32_t *out_idx, float *out_val, uint32_t r_start,
    uint32_t r_end, uint32_t *count_out, uint32_t threads)
{
    if (r_end <= r_start) {
        if (count_out != NULL) {
            *count_out = 0u;
        }
        return BM_OK;
    }
    uint32_t len = r_end - r_start;
    uint32_t nt = resolve_threads(threads, len, 32768u);
    if (nt <= 1u) {
        uint32_t pos = 0u;
        uint32_t *out_val_u = (uint32_t *)out_val;
        float32x4_t vlo = vdupq_n_f32(desc->lo);
        float32x4_t vhi = vdupq_n_f32(desc->hi);
        float32x4_t vlo2 = vdupq_n_f32(desc->lo2);
        float32x4_t vhi2 = vdupq_n_f32(desc->hi2);
        uint32_t i = r_start;
        for (; i + 16u <= r_end; i += 16u) {
            float32x4_t x0 = vld1q_f32(col + i);
            float32x4_t x1 = vld1q_f32(col + i + 4u);
            float32x4_t x2 = vld1q_f32(col + i + 8u);
            float32x4_t x3 = vld1q_f32(col + i + 12u);
            uint32x4_t m0 = eval_f32_vec(x0, desc->cmp, vlo, vhi);
            uint32x4_t m1 = eval_f32_vec(x1, desc->cmp, vlo, vhi);
            uint32x4_t m2 = eval_f32_vec(x2, desc->cmp, vlo, vhi);
            uint32x4_t m3 = eval_f32_vec(x3, desc->cmp, vlo, vhi);
            if (desc->has_col2 != 0u) {
                m0 = vandq_u32(m0, eval_f32_vec(vld1q_f32(col2 + i), desc->cmp2,
                                                vlo2, vhi2));
                m1 = vandq_u32(m1, eval_f32_vec(vld1q_f32(col2 + i + 4u),
                                                desc->cmp2, vlo2, vhi2));
                m2 = vandq_u32(m2, eval_f32_vec(vld1q_f32(col2 + i + 8u),
                                                desc->cmp2, vlo2, vhi2));
                m3 = vandq_u32(m3, eval_f32_vec(vld1q_f32(col2 + i + 12u),
                                                desc->cmp2, vlo2, vhi2));
            }
            if (desc->has_mask != 0u) {
                uint32x4_t k0, k1, k2, k3;
                load_mask16_u32(mask, i, &k0, &k1, &k2, &k3);
                m0 = vandq_u32(m0, k0);
                m1 = vandq_u32(m1, k1);
                m2 = vandq_u32(m2, k2);
                m3 = vandq_u32(m3, k3);
            }
            uint32_t bits = neon_mask16(m0, m1, m2, m3);
            if (bits != 0u) {
                emit_u32_4(bits & 15u, i, vreinterpretq_u32_f32(x0), out_idx,
                           out_val_u, &pos, len);
                emit_u32_4((bits >> 4) & 15u, i + 4u, vreinterpretq_u32_f32(x1),
                           out_idx, out_val_u, &pos, len);
                emit_u32_4((bits >> 8) & 15u, i + 8u, vreinterpretq_u32_f32(x2),
                           out_idx, out_val_u, &pos, len);
                emit_u32_4((bits >> 12) & 15u, i + 12u,
                           vreinterpretq_u32_f32(x3), out_idx, out_val_u, &pos,
                           len);
            }
        }
        for (; i < r_end; i++) {
            int ok = eval_f32_scalar(col[i], desc->cmp, desc->lo, desc->hi);
            if (ok && desc->has_col2 != 0u) {
                ok = eval_f32_scalar(col2[i], desc->cmp2, desc->lo2, desc->hi2);
            }
            if (ok && desc->has_mask != 0u) {
                ok = mask[i] != 0u;
            }
            if (ok) {
                if (out_idx != NULL) {
                    out_idx[pos] = i;
                }
                if (out_val != NULL) {
                    out_val[pos] = col[i];
                }
                pos++;
            }
        }
        if (count_out != NULL) {
            *count_out = pos;
        }
        return BM_OK;
    }

    filter_f32_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.desc = desc;
    ctx.col = col;
    ctx.col2 = col2;
    ctx.mask = mask;
    ctx.out_idx = out_idx;
    ctx.out_val = out_val;
    ctx.r_start = r_start;
    ctx.r_end = r_end;
    ctx.parts = nt;

    bm_sme_pool_run(filter_f32_count_part, &ctx, nt);
    uint32_t total = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        ctx.offsets[t] = total;
        total += ctx.counts[t];
    }
    if (total > 0u) {
        bm_sme_pool_run(filter_f32_scatter_part, &ctx, nt);
    }
    if (count_out != NULL) {
        *count_out = total;
    }
    return BM_OK;
}

bm_status bm_cpu_olap_filter_f32(const bm_olap_filter_f32_desc *desc,
                                 const float *col, const float *col2,
                                 const uint8_t *mask, uint32_t *out_idx,
                                 float *out_val, bm_olap_filter_info *info_out,
                                 uint32_t threads)
{
    bm_status st = bm_olap_filter_f32_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_OLAP_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (col == NULL || (out_idx == NULL && out_val == NULL)) {
        return BM_ERR_ARG;
    }
    if (desc->has_col2 != 0u && col2 == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->has_mask != 0u && mask == NULL) {
        return BM_ERR_ARG;
    }
    size_t col_b = (size_t)desc->n * sizeof(float);
    size_t msk_b = (size_t)desc->n;
    if (ptrs_overlap(out_idx, col_b, col, col_b) ||
        ptrs_overlap(out_val, col_b, col, col_b) ||
        ptrs_overlap(out_idx, col_b, out_val, col_b) ||
        (desc->has_col2 != 0u &&
         (ptrs_overlap(out_idx, col_b, col2, col_b) ||
          ptrs_overlap(out_val, col_b, col2, col_b))) ||
        (desc->has_mask != 0u &&
         (ptrs_overlap(out_idx, col_b, mask, msk_b) ||
          ptrs_overlap(out_val, col_b, mask, msk_b)))) {
        return BM_ERR_ARG;
    }

    uint32_t cnt = 0u;
    st = bm_cpu_olap_filter_f32_range(desc, col, col2, mask, out_idx, out_val,
                                      0u, desc->n, &cnt, threads);
    if (st == BM_OK && info_out != NULL) {
        info_out->count = cnt;
        info_out->gpu_count = 0u;
        info_out->cpu_count = cnt;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 2. Partitioned Thread-Private Hash-Aggregation (GROUP BY)
// ---------------------------------------------------------------------------

typedef struct agg_slot_f32 {
    uint64_t count;
    double sum;
    float mn;
    float mx;
} agg_slot_f32;

typedef struct agg_slot_i32 {
    uint64_t count;
    int64_t sum;
    int32_t mn;
    int32_t mx;
} agg_slot_i32;

typedef struct group_dense_ctx {
    const uint32_t *keys;
    const void *val;
    bm_olap_dtype val_dtype;
    uint32_t r_start;
    uint32_t r_end;
    uint32_t G;
    uint32_t parts;
    size_t stride_slots; // aligned to 128B per thread to avoid false sharing
    void *priv_tables;
    uint32_t *out_keys;
    uint64_t *out_count;
    void *out_sum;
    void *out_min;
    void *out_max;
} group_dense_ctx;

static void group_dense_acc_part(void *vctx, uint32_t t)
{
    group_dense_ctx *ctx = (group_dense_ctx *)vctx;
    uint32_t total = ctx->r_end - ctx->r_start;
    uint32_t i0 = ctx->r_start + (uint32_t)(((uint64_t)total * t) / ctx->parts);
    uint32_t i1 =
        ctx->r_start + (uint32_t)(((uint64_t)total * (t + 1u)) / ctx->parts);
    const uint32_t *keys = ctx->keys;
    uint32_t G = ctx->G;

    if (ctx->val_dtype == BM_OLAP_F32) {
        agg_slot_f32 *tab =
            (agg_slot_f32 *)ctx->priv_tables + (size_t)t * ctx->stride_slots;
        for (uint32_t g = 0u; g < G; g++) {
            tab[g].count = 0ull;
            tab[g].sum = 0.0;
            tab[g].mn = INFINITY;
            tab[g].mx = -INFINITY;
        }
        const float *vf = (const float *)ctx->val;
        uint32_t i = i0;
        for (; i + 4u <= i1; i += 4u) {
            uint32_t k0 = keys[i], k1 = keys[i + 1u], k2 = keys[i + 2u],
                     k3 = keys[i + 3u];
            float v0 = vf[i], v1 = vf[i + 1u], v2 = vf[i + 2u], v3 = vf[i + 3u];
            if (k0 < G) {
                agg_slot_f32 *s = &tab[k0];
                s->count++;
                s->sum += (double)v0;
                s->mn = fminf(s->mn, v0);
                s->mx = fmaxf(s->mx, v0);
            }
            if (k1 < G) {
                agg_slot_f32 *s = &tab[k1];
                s->count++;
                s->sum += (double)v1;
                s->mn = fminf(s->mn, v1);
                s->mx = fmaxf(s->mx, v1);
            }
            if (k2 < G) {
                agg_slot_f32 *s = &tab[k2];
                s->count++;
                s->sum += (double)v2;
                s->mn = fminf(s->mn, v2);
                s->mx = fmaxf(s->mx, v2);
            }
            if (k3 < G) {
                agg_slot_f32 *s = &tab[k3];
                s->count++;
                s->sum += (double)v3;
                s->mn = fminf(s->mn, v3);
                s->mx = fmaxf(s->mx, v3);
            }
        }
        for (; i < i1; i++) {
            uint32_t k = keys[i];
            if (k < G) {
                float v = vf[i];
                agg_slot_f32 *s = &tab[k];
                s->count++;
                s->sum += (double)v;
                s->mn = fminf(s->mn, v);
                s->mx = fmaxf(s->mx, v);
            }
        }
    } else {
        agg_slot_i32 *tab =
            (agg_slot_i32 *)ctx->priv_tables + (size_t)t * ctx->stride_slots;
        for (uint32_t g = 0u; g < G; g++) {
            tab[g].count = 0ull;
            tab[g].sum = 0ll;
            tab[g].mn = INT32_MAX;
            tab[g].mx = INT32_MIN;
        }
        const int32_t *vi = (const int32_t *)ctx->val;
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t k = keys[i];
            if (k < G) {
                int32_t v = vi[i];
                agg_slot_i32 *s = &tab[k];
                s->count++;
                s->sum += (int64_t)v;
                if (v < s->mn) {
                    s->mn = v;
                }
                if (v > s->mx) {
                    s->mx = v;
                }
            }
        }
    }
}

static void group_dense_merge_part(void *vctx, uint32_t t)
{
    group_dense_ctx *ctx = (group_dense_ctx *)vctx;
    uint32_t G = ctx->G;
    uint32_t g0 = (uint32_t)(((uint64_t)G * t) / ctx->parts);
    uint32_t g1 = (uint32_t)(((uint64_t)G * (t + 1u)) / ctx->parts);
    uint32_t P = ctx->parts;

    if (ctx->out_keys != NULL) {
        for (uint32_t g = g0; g < g1; g++) {
            ctx->out_keys[g] = g;
        }
    }
    if (ctx->val_dtype == BM_OLAP_F32) {
        double *os = (double *)ctx->out_sum;
        float *omn = (float *)ctx->out_min;
        float *omx = (float *)ctx->out_max;
        const agg_slot_f32 *base = (const agg_slot_f32 *)ctx->priv_tables;
        for (uint32_t g = g0; g < g1; g++) {
            uint64_t c = 0ull;
            double sm = 0.0;
            float mn = INFINITY;
            float mx = -INFINITY;
            for (uint32_t p = 0u; p < P; p++) {
                const agg_slot_f32 *s = &base[(size_t)p * ctx->stride_slots + g];
                c += s->count;
                sm += s->sum;
                mn = fminf(mn, s->mn);
                mx = fmaxf(mx, s->mx);
            }
            if (ctx->out_count != NULL) {
                ctx->out_count[g] = c;
            }
            if (os != NULL) {
                os[g] = sm;
            }
            if (omn != NULL) {
                omn[g] = mn;
            }
            if (omx != NULL) {
                omx[g] = mx;
            }
        }
    } else {
        int64_t *os = (int64_t *)ctx->out_sum;
        int32_t *omn = (int32_t *)ctx->out_min;
        int32_t *omx = (int32_t *)ctx->out_max;
        const agg_slot_i32 *base = (const agg_slot_i32 *)ctx->priv_tables;
        for (uint32_t g = g0; g < g1; g++) {
            uint64_t c = 0ull;
            int64_t sm = 0ll;
            int32_t mn = INT32_MAX;
            int32_t mx = INT32_MIN;
            for (uint32_t p = 0u; p < P; p++) {
                const agg_slot_i32 *s = &base[(size_t)p * ctx->stride_slots + g];
                if (s->count > 0ull) {
                    c += s->count;
                    sm += s->sum;
                    if (s->mn < mn) {
                        mn = s->mn;
                    }
                    if (s->mx > mx) {
                        mx = s->mx;
                    }
                }
            }
            if (ctx->out_count != NULL) {
                ctx->out_count[g] = c;
            }
            if (os != NULL) {
                os[g] = sm;
            }
            if (omn != NULL) {
                omn[g] = mn;
            }
            if (omx != NULL) {
                omx[g] = mx;
            }
        }
    }
}

// Dynamic open-addressing hash table supporting ALL 2^32 uint32_t keys
// (0xFFFFFFFFu stored in dedicated slot [cap] so zero sentinel collision!).
typedef struct cpu_ht_agg {
    uint32_t cap; // power of 2
    uint32_t used;
    uint32_t *keys;   // [cap], OLAP_EMPTY_KEY = empty
    uint64_t *counts; // [cap + 1], [cap] is for key == 0xFFFFFFFFu
    double *sums_f64;
    int64_t *sums_i64;
    float *mins_f32;
    float *maxs_f32;
    int32_t *mins_i32;
    int32_t *maxs_i32;
    bm_olap_dtype dtype;
    int oom;
} cpu_ht_agg;

static int cpu_ht_init(cpu_ht_agg *ht, uint32_t init_cap, bm_olap_dtype dtype)
{
    memset(ht, 0, sizeof *ht);
    uint32_t cap = next_pow2_u32(init_cap < 64u ? 64u : init_cap);
    ht->cap = cap;
    ht->dtype = dtype;
    size_t c1 = (size_t)cap + 1u;
    ht->keys = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    ht->counts = (uint64_t *)calloc(c1, sizeof(uint64_t));
    if (dtype == BM_OLAP_F32) {
        ht->sums_f64 = (double *)calloc(c1, sizeof(double));
        ht->mins_f32 = (float *)malloc(c1 * sizeof(float));
        ht->maxs_f32 = (float *)malloc(c1 * sizeof(float));
        if (ht->keys == NULL || ht->counts == NULL || ht->sums_f64 == NULL ||
            ht->mins_f32 == NULL || ht->maxs_f32 == NULL) {
            ht->oom = 1;
            return 0;
        }
        ht->mins_f32[cap] = INFINITY;
        ht->maxs_f32[cap] = -INFINITY;
    } else {
        ht->sums_i64 = (int64_t *)calloc(c1, sizeof(int64_t));
        ht->mins_i32 = (int32_t *)malloc(c1 * sizeof(int32_t));
        ht->maxs_i32 = (int32_t *)malloc(c1 * sizeof(int32_t));
        if (ht->keys == NULL || ht->counts == NULL || ht->sums_i64 == NULL ||
            ht->mins_i32 == NULL || ht->maxs_i32 == NULL) {
            ht->oom = 1;
            return 0;
        }
        ht->mins_i32[cap] = INT32_MAX;
        ht->maxs_i32[cap] = INT32_MIN;
    }
    memset(ht->keys, 0xFF, (size_t)cap * sizeof(uint32_t));
    return 1;
}

static void cpu_ht_free(cpu_ht_agg *ht)
{
    free(ht->keys);
    free(ht->counts);
    free(ht->sums_f64);
    free(ht->sums_i64);
    free(ht->mins_f32);
    free(ht->maxs_f32);
    free(ht->mins_i32);
    free(ht->maxs_i32);
    memset(ht, 0, sizeof *ht);
}

static int cpu_ht_grow(cpu_ht_agg *ht)
{
    if (ht->cap >= (1u << 28)) {
        ht->oom = 1;
        return 0;
    }
    cpu_ht_agg nw;
    if (!cpu_ht_init(&nw, ht->cap * 2u, ht->dtype)) {
        cpu_ht_free(&nw);
        ht->oom = 1;
        return 0;
    }
    uint32_t nmask = nw.cap - 1u;
    for (uint32_t s = 0u; s < ht->cap; s++) {
        uint32_t k = ht->keys[s];
        if (k == OLAP_EMPTY_KEY) {
            continue;
        }
        uint32_t ns = olap_hash_u32(k) & nmask;
        while (nw.keys[ns] != OLAP_EMPTY_KEY) {
            ns = (ns + 1u) & nmask;
        }
        nw.keys[ns] = k;
        nw.counts[ns] = ht->counts[s];
        if (ht->dtype == BM_OLAP_F32) {
            nw.sums_f64[ns] = ht->sums_f64[s];
            nw.mins_f32[ns] = ht->mins_f32[s];
            nw.maxs_f32[ns] = ht->maxs_f32[s];
        } else {
            nw.sums_i64[ns] = ht->sums_i64[s];
            nw.mins_i32[ns] = ht->mins_i32[s];
            nw.maxs_i32[ns] = ht->maxs_i32[s];
        }
        nw.used++;
    }
    // Preserve dedicated 0xFFFFFFFFu slot.
    nw.counts[nw.cap] = ht->counts[ht->cap];
    if (ht->dtype == BM_OLAP_F32) {
        nw.sums_f64[nw.cap] = ht->sums_f64[ht->cap];
        nw.mins_f32[nw.cap] = ht->mins_f32[ht->cap];
        nw.maxs_f32[nw.cap] = ht->maxs_f32[ht->cap];
    } else {
        nw.sums_i64[nw.cap] = ht->sums_i64[ht->cap];
        nw.mins_i32[nw.cap] = ht->mins_i32[ht->cap];
        nw.maxs_i32[nw.cap] = ht->maxs_i32[ht->cap];
    }
    cpu_ht_free(ht);
    *ht = nw;
    return 1;
}

static inline void cpu_ht_insert_f32(cpu_ht_agg *ht, uint32_t k, uint64_t cnt,
                                     double sm, float mn, float mx)
{
    if (k == OLAP_EMPTY_KEY) {
        uint32_t s = ht->cap;
        if (ht->counts[s] == 0ull) {
            ht->counts[s] = cnt;
            ht->sums_f64[s] = sm;
            ht->mins_f32[s] = mn;
            ht->maxs_f32[s] = mx;
        } else {
            ht->counts[s] += cnt;
            ht->sums_f64[s] += sm;
            ht->mins_f32[s] = fminf(ht->mins_f32[s], mn);
            ht->maxs_f32[s] = fmaxf(ht->maxs_f32[s], mx);
        }
        return;
    }
    if ((uint64_t)(ht->used + 1u) * 10ull >= (uint64_t)ht->cap * 7ull) {
        if (!cpu_ht_grow(ht)) {
            return;
        }
    }
    uint32_t mask = ht->cap - 1u;
    uint32_t s = olap_hash_u32(k) & mask;
    for (;;) {
        uint32_t cur = ht->keys[s];
        if (cur == k) {
            ht->counts[s] += cnt;
            ht->sums_f64[s] += sm;
            ht->mins_f32[s] = fminf(ht->mins_f32[s], mn);
            ht->maxs_f32[s] = fmaxf(ht->maxs_f32[s], mx);
            return;
        }
        if (cur == OLAP_EMPTY_KEY) {
            ht->keys[s] = k;
            ht->counts[s] = cnt;
            ht->sums_f64[s] = sm;
            ht->mins_f32[s] = mn;
            ht->maxs_f32[s] = mx;
            ht->used++;
            return;
        }
        s = (s + 1u) & mask;
    }
}

static inline void cpu_ht_insert_i32(cpu_ht_agg *ht, uint32_t k, uint64_t cnt,
                                     int64_t sm, int32_t mn, int32_t mx)
{
    if (k == OLAP_EMPTY_KEY) {
        uint32_t s = ht->cap;
        if (ht->counts[s] == 0ull) {
            ht->counts[s] = cnt;
            ht->sums_i64[s] = sm;
            ht->mins_i32[s] = mn;
            ht->maxs_i32[s] = mx;
        } else {
            ht->counts[s] += cnt;
            ht->sums_i64[s] += sm;
            if (mn < ht->mins_i32[s]) {
                ht->mins_i32[s] = mn;
            }
            if (mx > ht->maxs_i32[s]) {
                ht->maxs_i32[s] = mx;
            }
        }
        return;
    }
    if ((uint64_t)(ht->used + 1u) * 10ull >= (uint64_t)ht->cap * 7ull) {
        if (!cpu_ht_grow(ht)) {
            return;
        }
    }
    uint32_t mask = ht->cap - 1u;
    uint32_t s = olap_hash_u32(k) & mask;
    for (;;) {
        uint32_t cur = ht->keys[s];
        if (cur == k) {
            ht->counts[s] += cnt;
            ht->sums_i64[s] += sm;
            if (mn < ht->mins_i32[s]) {
                ht->mins_i32[s] = mn;
            }
            if (mx > ht->maxs_i32[s]) {
                ht->maxs_i32[s] = mx;
            }
            return;
        }
        if (cur == OLAP_EMPTY_KEY) {
            ht->keys[s] = k;
            ht->counts[s] = cnt;
            ht->sums_i64[s] = sm;
            ht->mins_i32[s] = mn;
            ht->maxs_i32[s] = mx;
            ht->used++;
            return;
        }
        s = (s + 1u) & mask;
    }
}

typedef struct group_hash_ctx {
    const uint32_t *keys;
    const void *val;
    bm_olap_dtype val_dtype;
    uint32_t r_start;
    uint32_t r_end;
    uint32_t init_cap;
    uint32_t parts;
    cpu_ht_agg tables[BM_OLAP_MAX_THREADS];
} group_hash_ctx;

static void group_hash_acc_part(void *vctx, uint32_t t)
{
    group_hash_ctx *ctx = (group_hash_ctx *)vctx;
    cpu_ht_agg *ht = &ctx->tables[t];
    if (!cpu_ht_init(ht, ctx->init_cap, ctx->val_dtype)) {
        return;
    }
    uint32_t total = ctx->r_end - ctx->r_start;
    uint32_t i0 = ctx->r_start + (uint32_t)(((uint64_t)total * t) / ctx->parts);
    uint32_t i1 =
        ctx->r_start + (uint32_t)(((uint64_t)total * (t + 1u)) / ctx->parts);
    const uint32_t *keys = ctx->keys;
    if (ctx->val_dtype == BM_OLAP_F32) {
        const float *vf = (const float *)ctx->val;
        for (uint32_t i = i0; i < i1 && !ht->oom; i++) {
            float v = vf[i];
            cpu_ht_insert_f32(ht, keys[i], 1ull, (double)v, v, v);
        }
    } else {
        const int32_t *vi = (const int32_t *)ctx->val;
        for (uint32_t i = i0; i < i1 && !ht->oom; i++) {
            int32_t v = vi[i];
            cpu_ht_insert_i32(ht, keys[i], 1ull, (int64_t)v, v, v);
        }
    }
}

typedef struct hash_entry_sort {
    uint32_t key;
    uint32_t slot;
} hash_entry_sort;

static int cmp_hash_entry(const void *a, const void *b)
{
    uint32_t ka = ((const hash_entry_sort *)a)->key;
    uint32_t kb = ((const hash_entry_sort *)b)->key;
    return (ka > kb) - (ka < kb);
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_olap_group_agg_range(
    const bm_olap_group_desc *desc, const uint32_t *keys, const void *val,
    uint32_t r_start, uint32_t r_end, uint32_t *out_keys, uint64_t *out_count,
    void *out_sum, void *out_min, void *out_max, uint32_t *out_num_groups,
    uint32_t threads)
{
    uint32_t len = r_end > r_start ? (r_end - r_start) : 0u;
    if (desc->mode == BM_OLAP_GROUP_DENSE) {
        uint32_t G = desc->num_groups;
        if (len == 0u) {
            for (uint32_t g = 0u; g < G; g++) {
                if (out_keys != NULL) {
                    out_keys[g] = g;
                }
                if (out_count != NULL) {
                    out_count[g] = 0ull;
                }
                if (desc->val_dtype == BM_OLAP_F32) {
                    if (out_sum != NULL) {
                        ((double *)out_sum)[g] = 0.0;
                    }
                    if (out_min != NULL) {
                        ((float *)out_min)[g] = INFINITY;
                    }
                    if (out_max != NULL) {
                        ((float *)out_max)[g] = -INFINITY;
                    }
                } else {
                    if (out_sum != NULL) {
                        ((int64_t *)out_sum)[g] = 0ll;
                    }
                    if (out_min != NULL) {
                        ((int32_t *)out_min)[g] = INT32_MAX;
                    }
                    if (out_max != NULL) {
                        ((int32_t *)out_max)[g] = INT32_MIN;
                    }
                }
            }
            if (out_num_groups != NULL) {
                *out_num_groups = G;
            }
            return BM_OK;
        }
        size_t slot_sz = desc->val_dtype == BM_OLAP_F32 ? sizeof(agg_slot_f32)
                                                        : sizeof(agg_slot_i32);
        size_t stride_b = align128((size_t)G * slot_sz);
        size_t stride_slots = stride_b / slot_sz;
        if (stride_slots * slot_sz < (size_t)G * slot_sz) {
            stride_slots = (size_t)G;
        }
        // Keep per-thread private table memory <= 64 MiB (cap threads on huge G).
        uint32_t max_t = get_p_cores();
        if (threads > 0u && threads < max_t) {
            max_t = threads;
        }
        while (max_t > 1u && (size_t)max_t * stride_b > (64u << 20)) {
            max_t--;
        }
        uint32_t nt = resolve_threads(max_t, len, 16384u);
        size_t priv_b = (size_t)nt * stride_slots * slot_sz;
        int sc_slot = -1;
        void *priv = olap_scratch_borrow(priv_b, &sc_slot);
        if (priv == NULL) {
            return BM_ERR_MEMORY;
        }
        group_dense_ctx ctx;
        memset(&ctx, 0, sizeof ctx);
        ctx.keys = keys;
        ctx.val = val;
        ctx.val_dtype = desc->val_dtype;
        ctx.r_start = r_start;
        ctx.r_end = r_end;
        ctx.G = G;
        ctx.parts = nt;
        ctx.stride_slots = stride_slots;
        ctx.priv_tables = priv;
        ctx.out_keys = out_keys;
        ctx.out_count = out_count;
        ctx.out_sum = out_sum;
        ctx.out_min = out_min;
        ctx.out_max = out_max;

        bm_sme_pool_run(group_dense_acc_part, &ctx, nt);
        uint32_t mnt = resolve_threads(nt, G, 256u);
        ctx.parts = nt;
        if (mnt == nt) {
            bm_sme_pool_run(group_dense_merge_part, &ctx, nt);
        } else {
            // Merge sequentially on small G to avoid extra barrier.
            uint32_t saved = ctx.parts;
            for (uint32_t g = 0u; g < G; g++) {
                if (out_keys != NULL) {
                    out_keys[g] = g;
                }
                if (desc->val_dtype == BM_OLAP_F32) {
                    uint64_t c = 0ull;
                    double sm = 0.0;
                    float mn = INFINITY, mx = -INFINITY;
                    const agg_slot_f32 *base = (const agg_slot_f32 *)priv;
                    for (uint32_t p = 0u; p < saved; p++) {
                        const agg_slot_f32 *s =
                            &base[(size_t)p * stride_slots + g];
                        c += s->count;
                        sm += s->sum;
                        mn = fminf(mn, s->mn);
                        mx = fmaxf(mx, s->mx);
                    }
                    if (out_count != NULL) {
                        out_count[g] = c;
                    }
                    if (out_sum != NULL) {
                        ((double *)out_sum)[g] = sm;
                    }
                    if (out_min != NULL) {
                        ((float *)out_min)[g] = mn;
                    }
                    if (out_max != NULL) {
                        ((float *)out_max)[g] = mx;
                    }
                } else {
                    uint64_t c = 0ull;
                    int64_t sm = 0ll;
                    int32_t mn = INT32_MAX, mx = INT32_MIN;
                    const agg_slot_i32 *base = (const agg_slot_i32 *)priv;
                    for (uint32_t p = 0u; p < saved; p++) {
                        const agg_slot_i32 *s =
                            &base[(size_t)p * stride_slots + g];
                        if (s->count > 0ull) {
                            c += s->count;
                            sm += s->sum;
                            if (s->mn < mn) {
                                mn = s->mn;
                            }
                            if (s->mx > mx) {
                                mx = s->mx;
                            }
                        }
                    }
                    if (out_count != NULL) {
                        out_count[g] = c;
                    }
                    if (out_sum != NULL) {
                        ((int64_t *)out_sum)[g] = sm;
                    }
                    if (out_min != NULL) {
                        ((int32_t *)out_min)[g] = mn;
                    }
                    if (out_max != NULL) {
                        ((int32_t *)out_max)[g] = mx;
                    }
                }
            }
        }
        olap_scratch_return(priv, sc_slot);
        if (out_num_groups != NULL) {
            *out_num_groups = G;
        }
        return BM_OK;
    }

    // BM_OLAP_GROUP_HASH
    if (len == 0u) {
        if (out_num_groups != NULL) {
            *out_num_groups = 0u;
        }
        return BM_OK;
    }
    uint32_t nt = resolve_threads(threads, len, 16384u);
    uint32_t init_cap = desc->num_groups < 32768u ? (desc->num_groups * 2u) : 65536u;
    if (init_cap > len * 2u && len < 32768u) {
        init_cap = len * 2u;
    }
    if (init_cap < 64u) {
        init_cap = 64u;
    }

    group_hash_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.keys = keys;
    ctx.val = val;
    ctx.val_dtype = desc->val_dtype;
    ctx.r_start = r_start;
    ctx.r_end = r_end;
    ctx.init_cap = init_cap;
    ctx.parts = nt;

    bm_sme_pool_run(group_hash_acc_part, &ctx, nt);
    int any_oom = 0;
    for (uint32_t t = 0u; t < nt; t++) {
        if (ctx.tables[t].oom) {
            any_oom = 1;
        }
    }
    if (any_oom) {
        for (uint32_t t = 0u; t < nt; t++) {
            cpu_ht_free(&ctx.tables[t]);
        }
        return BM_ERR_MEMORY;
    }

    // Merge tables[1..nt-1] into tables[0].
    cpu_ht_agg *dst = &ctx.tables[0];
    for (uint32_t t = 1u; t < nt && !dst->oom; t++) {
        const cpu_ht_agg *src = &ctx.tables[t];
        for (uint32_t s = 0u; s < src->cap && !dst->oom; s++) {
            uint32_t k = src->keys[s];
            if (k == OLAP_EMPTY_KEY) {
                continue;
            }
            if (desc->val_dtype == BM_OLAP_F32) {
                cpu_ht_insert_f32(dst, k, src->counts[s], src->sums_f64[s],
                                  src->mins_f32[s], src->maxs_f32[s]);
            } else {
                cpu_ht_insert_i32(dst, k, src->counts[s], src->sums_i64[s],
                                  src->mins_i32[s], src->maxs_i32[s]);
            }
        }
        if (src->counts[src->cap] > 0ull && !dst->oom) {
            if (desc->val_dtype == BM_OLAP_F32) {
                cpu_ht_insert_f32(dst, OLAP_EMPTY_KEY, src->counts[src->cap],
                                  src->sums_f64[src->cap],
                                  src->mins_f32[src->cap],
                                  src->maxs_f32[src->cap]);
            } else {
                cpu_ht_insert_i32(dst, OLAP_EMPTY_KEY, src->counts[src->cap],
                                  src->sums_i64[src->cap],
                                  src->mins_i32[src->cap],
                                  src->maxs_i32[src->cap]);
            }
        }
        cpu_ht_free(&ctx.tables[t]);
    }
    if (dst->oom) {
        for (uint32_t t = 0u; t < nt; t++) {
            cpu_ht_free(&ctx.tables[t]);
        }
        return BM_ERR_MEMORY;
    }

    uint32_t distinct = dst->used + (dst->counts[dst->cap] > 0ull ? 1u : 0u);
    hash_entry_sort *ord = NULL;
    if (distinct > 0u) {
        ord = (hash_entry_sort *)malloc((size_t)distinct * sizeof *ord);
        if (ord == NULL) {
            cpu_ht_free(dst);
            return BM_ERR_MEMORY;
        }
        uint32_t p = 0u;
        for (uint32_t s = 0u; s < dst->cap; s++) {
            if (dst->keys[s] != OLAP_EMPTY_KEY) {
                ord[p].key = dst->keys[s];
                ord[p].slot = s;
                p++;
            }
        }
        if (dst->counts[dst->cap] > 0ull) {
            ord[p].key = OLAP_EMPTY_KEY;
            ord[p].slot = dst->cap;
            p++;
        }
        qsort(ord, (size_t)distinct, sizeof *ord, cmp_hash_entry);
    }

    uint32_t write_n = distinct < desc->num_groups ? distinct : desc->num_groups;
    for (uint32_t i = 0u; i < write_n; i++) {
        uint32_t s = ord[i].slot;
        if (out_keys != NULL) {
            out_keys[i] = ord[i].key;
        }
        if (out_count != NULL) {
            out_count[i] = dst->counts[s];
        }
        if (desc->val_dtype == BM_OLAP_F32) {
            if (out_sum != NULL) {
                ((double *)out_sum)[i] = dst->sums_f64[s];
            }
            if (out_min != NULL) {
                ((float *)out_min)[i] = dst->mins_f32[s];
            }
            if (out_max != NULL) {
                ((float *)out_max)[i] = dst->maxs_f32[s];
            }
        } else {
            if (out_sum != NULL) {
                ((int64_t *)out_sum)[i] = dst->sums_i64[s];
            }
            if (out_min != NULL) {
                ((int32_t *)out_min)[i] = dst->mins_i32[s];
            }
            if (out_max != NULL) {
                ((int32_t *)out_max)[i] = dst->maxs_i32[s];
            }
        }
    }
    free(ord);
    cpu_ht_free(dst);
    if (out_num_groups != NULL) {
        *out_num_groups = distinct;
    }
    return distinct > desc->num_groups ? BM_ERR_RANGE : BM_OK;
}

bm_status bm_cpu_olap_group_agg(const bm_olap_group_desc *desc,
                                const uint32_t *keys, const void *val,
                                uint32_t *out_keys, uint64_t *out_count,
                                void *out_sum, void *out_min, void *out_max,
                                uint32_t *out_num_groups, uint32_t threads)
{
    bm_status st = bm_olap_group_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_OLAP_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (keys == NULL || val == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->mode == BM_OLAP_GROUP_HASH && out_keys == NULL) {
        return BM_ERR_ARG;
    }
    if (out_count == NULL && out_sum == NULL && out_min == NULL &&
        out_max == NULL) {
        return BM_ERR_ARG;
    }
    size_t in_b = (size_t)desc->n * sizeof(uint32_t);
    size_t g4 = (size_t)desc->num_groups * 4u;
    size_t g8 = (size_t)desc->num_groups * 8u;
    const void *outs[5] = {out_keys, out_count, out_sum, out_min, out_max};
    size_t out_b[5] = {g4, g8, g8, g4, g4};
    for (int a = 0; a < 5; a++) {
        if (outs[a] == NULL) {
            continue;
        }
        if (ptrs_overlap(outs[a], out_b[a], keys, in_b) ||
            ptrs_overlap(outs[a], out_b[a], val, in_b)) {
            return BM_ERR_ARG;
        }
        for (int b = a + 1; b < 5; b++) {
            if (outs[b] != NULL &&
                ptrs_overlap(outs[a], out_b[a], outs[b], out_b[b])) {
                return BM_ERR_ARG;
            }
        }
    }
    return bm_cpu_olap_group_agg_range(desc, keys, val, 0u, desc->n, out_keys,
                                       out_count, out_sum, out_min, out_max,
                                       out_num_groups, threads);
}

// ---------------------------------------------------------------------------
// 3. Exact Equi-Join (INNER / SEMI / ANTI) with Shared Immutable Build Table
// ---------------------------------------------------------------------------
// Supports both unique-key flat open-addressing (interleaved uint32_t[2*cap]
// for 1-cacheline probes) AND CSR bucketed table (for duplicate build keys so
// worst-case build is strictly O(n_build) with ascending build_idx order).

typedef struct olap_join_build {
    uint32_t mode; // 0 = flat open-addressing (unique keys), 1 = CSR buckets
    uint32_t cap;  // power-of-2 slots (flat) or buckets (CSR)
    uint32_t n_build;
    uint32_t has_special_u32max; // flat mode: 1 if key == 0xFFFFFFFFu exists
    uint32_t special_build_idx;  // flat mode: row index for key == 0xFFFFFFFFu
    uint32_t *flat_ht;           // [2 * cap]: {key, build_idx}
    uint32_t *csr_off;           // [cap + 1]
    uint32_t *csr_kv;            // [2 * n_build]: {key, build_idx}
} olap_join_build;

static void olap_join_build_free(olap_join_build *jb)
{
    free(jb->flat_ht);
    free(jb->csr_off);
    free(jb->csr_kv);
    memset(jb, 0, sizeof *jb);
}

typedef struct flat_build_ctx {
    const uint32_t *build_keys;
    uint32_t n_build;
    uint32_t cap;
    uint32_t parts;
    _Atomic uint32_t *ht; // [2 * cap]
    _Atomic uint32_t has_dup;
    _Atomic uint32_t has_spec;
    _Atomic uint32_t spec_idx;
} flat_build_ctx;

static void flat_build_part(void *vctx, uint32_t t)
{
    flat_build_ctx *ctx = (flat_build_ctx *)vctx;
    uint32_t i0 = (uint32_t)(((uint64_t)ctx->n_build * t) / ctx->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)ctx->n_build * (t + 1u)) / ctx->parts);
    uint32_t mask = ctx->cap - 1u;
    const uint32_t *bk = ctx->build_keys;
    _Atomic uint32_t *ht = ctx->ht;

    for (uint32_t r = i0; r < i1; r++) {
        if (atomic_load_explicit(&ctx->has_dup, memory_order_relaxed) != 0u) {
            return;
        }
        uint32_t k = bk[r];
        if (k == OLAP_EMPTY_KEY) {
            if (atomic_exchange_explicit(&ctx->has_spec, 1u,
                                         memory_order_relaxed) != 0u) {
                atomic_store_explicit(&ctx->has_dup, 1u, memory_order_relaxed);
                return;
            }
            atomic_store_explicit(&ctx->spec_idx, r, memory_order_relaxed);
            continue;
        }
        uint32_t s = olap_hash_u32(k) & mask;
        for (;;) {
            uint32_t expected = OLAP_EMPTY_KEY;
            if (atomic_compare_exchange_strong_explicit(
                    &ht[(size_t)s * 2u], &expected, k, memory_order_relaxed,
                    memory_order_relaxed)) {
                atomic_store_explicit(&ht[(size_t)s * 2u + 1u], r,
                                      memory_order_relaxed);
                break;
            }
            if (expected == k) {
                atomic_store_explicit(&ctx->has_dup, 1u, memory_order_relaxed);
                return;
            }
            s = (s + 1u) & mask;
        }
    }
}

// Build flat unique open-addressing table across threads; if any duplicate key
// is observed, automatically fall back to exact O(n_build) CSR bucket table
// preserving ascending build_idx order per bucket.
static bm_status olap_join_build_create(const uint32_t *build_keys,
                                        uint32_t n_build, uint32_t threads,
                                        olap_join_build *out)
{
    memset(out, 0, sizeof *out);
    out->n_build = n_build;
    if (n_build == 0u) {
        return BM_OK;
    }
    uint32_t cap = next_pow2_u32(n_build < 32u ? 64u : n_build * 2u);
    if (cap < n_build * 2u) {
        return BM_ERR_RANGE;
    }
    uint32_t *ht = NULL;
    if (posix_memalign((void **)&ht, 128u, (size_t)cap * 2u * sizeof(uint32_t)) !=
            0 ||
        ht == NULL) {
        return BM_ERR_MEMORY;
    }
    memset(ht, 0xFF, (size_t)cap * 2u * sizeof(uint32_t));

    uint32_t nt = resolve_threads(threads, n_build, 32768u);
    flat_build_ctx bctx;
    bctx.build_keys = build_keys;
    bctx.n_build = n_build;
    bctx.cap = cap;
    bctx.parts = nt;
    bctx.ht = (_Atomic uint32_t *)ht;
    atomic_init(&bctx.has_dup, 0u);
    atomic_init(&bctx.has_spec, 0u);
    atomic_init(&bctx.spec_idx, 0u);

    bm_sme_pool_run(flat_build_part, &bctx, nt);
    if (atomic_load_explicit(&bctx.has_dup, memory_order_acquire) == 0u) {
        out->mode = 0u;
        out->cap = cap;
        out->has_special_u32max =
            atomic_load_explicit(&bctx.has_spec, memory_order_relaxed);
        out->special_build_idx =
            atomic_load_explicit(&bctx.spec_idx, memory_order_relaxed);
        out->flat_ht = ht;
        return BM_OK;
    }
    free(ht);

    // Duplicate-key fallback: exact O(n_build) CSR bucket table preserving
    // strictly ascending build_idx within every bucket.
    uint32_t bcap = next_pow2_u32(n_build < 32u ? 64u : n_build);
    uint32_t *off = (uint32_t *)calloc((size_t)bcap + 1u, sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)malloc((size_t)bcap * sizeof(uint32_t));
    uint32_t *kv = (uint32_t *)malloc((size_t)n_build * 2u * sizeof(uint32_t));
    if (off == NULL || cur == NULL || kv == NULL) {
        free(off);
        free(cur);
        free(kv);
        return BM_ERR_MEMORY;
    }
    uint32_t bmask = bcap - 1u;
    for (uint32_t r = 0u; r < n_build; r++) {
        uint32_t h = olap_hash_u32(build_keys[r]) & bmask;
        off[h + 1u]++;
    }
    for (uint32_t b = 0u; b < bcap; b++) {
        off[b + 1u] += off[b];
        cur[b] = off[b];
    }
    for (uint32_t r = 0u; r < n_build; r++) {
        uint32_t k = build_keys[r];
        uint32_t h = olap_hash_u32(k) & bmask;
        uint32_t pos = cur[h]++;
        kv[(size_t)pos * 2u] = k;
        kv[(size_t)pos * 2u + 1u] = r;
    }
    free(cur);
    out->mode = 1u;
    out->cap = bcap;
    out->csr_off = off;
    out->csr_kv = kv;
    return BM_OK;
}

static inline int flat_probe_u32(const uint32_t *ht, uint32_t mask,
                                 uint32_t has_spec, uint32_t spec_idx,
                                 uint32_t k, uint32_t *bidx_out)
{
    if (k == OLAP_EMPTY_KEY) {
        if (has_spec != 0u) {
            *bidx_out = spec_idx;
            return 1;
        }
        return 0;
    }
    uint32_t s = olap_hash_u32(k) & mask;
    for (;;) {
        uint32_t cur = ht[(size_t)s * 2u];
        if (cur == k) {
            *bidx_out = ht[(size_t)s * 2u + 1u];
            return 1;
        }
        if (cur == OLAP_EMPTY_KEY) {
            return 0;
        }
        s = (s + 1u) & mask;
    }
}

typedef struct join_probe_ctx {
    const uint32_t *flat_ht;
    const uint32_t *csr_off;
    const uint32_t *csr_kv;
    uint32_t mode;
    uint32_t cap;
    uint32_t has_spec;
    uint32_t spec_idx;
    bm_olap_join_kind kind;
    const uint32_t *probe_keys;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t out_cap;
    uint32_t *out_build;
    uint32_t *out_probe;
    uint32_t *tmp_match; // optional [s_end - s_start] (build_idx + 1, 0 = miss)
    uint32_t parts;
    uint64_t counts[BM_OLAP_MAX_THREADS];
    uint64_t offsets[BM_OLAP_MAX_THREADS];
} join_probe_ctx;

static void join_probe_count_part(void *vctx, uint32_t t)
{
    join_probe_ctx *ctx = (join_probe_ctx *)vctx;
    uint32_t total = ctx->s_end - ctx->s_start;
    uint32_t i0 = ctx->s_start + (uint32_t)(((uint64_t)total * t) / ctx->parts);
    uint32_t i1 =
        ctx->s_start + (uint32_t)(((uint64_t)total * (t + 1u)) / ctx->parts);
    const uint32_t *pk = ctx->probe_keys;
    uint32_t mask = ctx->cap - 1u;
    uint64_t cnt = 0ull;

    if (ctx->mode == 0u) {
        const uint32_t *ht = ctx->flat_ht;
        uint32_t has_spec = ctx->has_spec;
        uint32_t spec_idx = ctx->spec_idx;
        uint32_t *tmp = ctx->tmp_match;
        if (ctx->kind == BM_OLAP_JOIN_ANTI) {
            for (uint32_t i = i0; i < i1; i++) {
                if (i + 16u < i1) {
                    uint32_t pfh = olap_hash_u32(pk[i + 16u]) & mask;
                    __builtin_prefetch(&ht[(size_t)pfh * 2u], 0, 0);
                }
                uint32_t bidx = 0u;
                int hit =
                    flat_probe_u32(ht, mask, has_spec, spec_idx, pk[i], &bidx);
                if (tmp != NULL) {
                    tmp[i - ctx->s_start] = hit ? 0u : 1u;
                }
                cnt += (uint64_t)(!hit);
            }
        } else {
            for (uint32_t i = i0; i < i1; i++) {
                if (i + 16u < i1) {
                    uint32_t pfh = olap_hash_u32(pk[i + 16u]) & mask;
                    __builtin_prefetch(&ht[(size_t)pfh * 2u], 0, 0);
                }
                uint32_t bidx = 0u;
                int hit =
                    flat_probe_u32(ht, mask, has_spec, spec_idx, pk[i], &bidx);
                if (tmp != NULL) {
                    tmp[i - ctx->s_start] = hit ? (bidx + 1u) : 0u;
                }
                cnt += (uint64_t)hit;
            }
        }
    } else {
        const uint32_t *off = ctx->csr_off;
        const uint32_t *kv = ctx->csr_kv;
        for (uint32_t i = i0; i < i1; i++) {
            if (i + 16u < i1) {
                uint32_t pfh = olap_hash_u32(pk[i + 16u]) & mask;
                __builtin_prefetch(&off[pfh], 0, 0);
            }
            uint32_t k = pk[i];
            uint32_t h = olap_hash_u32(k) & mask;
            uint32_t lo = off[h];
            uint32_t hi = off[h + 1u];
            uint32_t hits = 0u;
            for (uint32_t p = lo; p < hi; p++) {
                if (kv[(size_t)p * 2u] == k) {
                    hits++;
                    if (ctx->kind != BM_OLAP_JOIN_INNER) {
                        break;
                    }
                }
            }
            if (ctx->kind == BM_OLAP_JOIN_INNER) {
                cnt += hits;
            } else if (ctx->kind == BM_OLAP_JOIN_SEMI) {
                cnt += (hits > 0u) ? 1ull : 0ull;
            } else {
                cnt += (hits == 0u) ? 1ull : 0ull;
            }
        }
    }
    ctx->counts[t] = cnt;
}

static void join_probe_scatter_part(void *vctx, uint32_t t)
{
    join_probe_ctx *ctx = (join_probe_ctx *)vctx;
    if (ctx->counts[t] == 0ull || ctx->offsets[t] >= (uint64_t)ctx->out_cap) {
        return;
    }
    uint32_t total = ctx->s_end - ctx->s_start;
    uint32_t i0 = ctx->s_start + (uint32_t)(((uint64_t)total * t) / ctx->parts);
    uint32_t i1 =
        ctx->s_start + (uint32_t)(((uint64_t)total * (t + 1u)) / ctx->parts);
    uint64_t pos = ctx->offsets[t];
    uint64_t cap = (uint64_t)ctx->out_cap;
    uint32_t *ob = ctx->out_build;
    uint32_t *op = ctx->out_probe;

    if (ctx->mode == 0u && ctx->tmp_match != NULL) {
        const uint32_t *tmp = ctx->tmp_match;
        if (ctx->kind == BM_OLAP_JOIN_INNER) {
            for (uint32_t i = i0; i < i1 && pos < cap; i++) {
                uint32_t v = tmp[i - ctx->s_start];
                if (v != 0u) {
                    ob[pos] = v - 1u;
                    op[pos] = i;
                    pos++;
                }
            }
        } else {
            for (uint32_t i = i0; i < i1 && pos < cap; i++) {
                if (tmp[i - ctx->s_start] != 0u) {
                    op[pos] = i;
                    pos++;
                }
            }
        }
        return;
    }

    const uint32_t *pk = ctx->probe_keys;
    uint32_t mask = ctx->cap - 1u;
    if (ctx->mode == 0u) {
        const uint32_t *ht = ctx->flat_ht;
        uint32_t has_spec = ctx->has_spec;
        uint32_t spec_idx = ctx->spec_idx;
        for (uint32_t i = i0; i < i1 && pos < cap; i++) {
            if (i + 16u < i1) {
                uint32_t pfh = olap_hash_u32(pk[i + 16u]) & mask;
                __builtin_prefetch(&ht[(size_t)pfh * 2u], 0, 0);
            }
            uint32_t bidx = 0u;
            int hit =
                flat_probe_u32(ht, mask, has_spec, spec_idx, pk[i], &bidx);
            if (ctx->kind == BM_OLAP_JOIN_INNER) {
                if (hit) {
                    ob[pos] = bidx;
                    op[pos] = i;
                    pos++;
                }
            } else if (ctx->kind == BM_OLAP_JOIN_SEMI) {
                if (hit) {
                    op[pos] = i;
                    pos++;
                }
            } else {
                if (!hit) {
                    op[pos] = i;
                    pos++;
                }
            }
        }
    } else {
        const uint32_t *off = ctx->csr_off;
        const uint32_t *kv = ctx->csr_kv;
        for (uint32_t i = i0; i < i1 && pos < cap; i++) {
            if (i + 16u < i1) {
                uint32_t pfh = olap_hash_u32(pk[i + 16u]) & mask;
                __builtin_prefetch(&off[pfh], 0, 0);
            }
            uint32_t k = pk[i];
            uint32_t h = olap_hash_u32(k) & mask;
            uint32_t lo = off[h];
            uint32_t hi = off[h + 1u];
            if (ctx->kind == BM_OLAP_JOIN_INNER) {
                for (uint32_t p = lo; p < hi && pos < cap; p++) {
                    if (kv[(size_t)p * 2u] == k) {
                        ob[pos] = kv[(size_t)p * 2u + 1u];
                        op[pos] = i;
                        pos++;
                    }
                }
            } else {
                int hit = 0;
                for (uint32_t p = lo; p < hi; p++) {
                    if (kv[(size_t)p * 2u] == k) {
                        hit = 1;
                        break;
                    }
                }
                if ((ctx->kind == BM_OLAP_JOIN_SEMI && hit) ||
                    (ctx->kind == BM_OLAP_JOIN_ANTI && !hit)) {
                    op[pos] = i;
                    pos++;
                }
            }
        }
    }
}

typedef struct copy_u32_ctx {
    uint32_t *dst;
    const uint32_t *src;
    size_t n;
    uint32_t parts;
} copy_u32_ctx;

static void copy_u32_part(void *vctx, uint32_t t)
{
    copy_u32_ctx *ctx = (copy_u32_ctx *)vctx;
    size_t i0 = (ctx->n * t) / ctx->parts;
    size_t i1 = (ctx->n * (t + 1u)) / ctx->parts;
    if (i1 > i0) {
        memcpy(ctx->dst + i0, ctx->src + i0, (i1 - i0) * sizeof(uint32_t));
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_olap_copy_u32(uint32_t *dst, const uint32_t *src, size_t n)
{
    if (n == 0u) return;
    if (n < 65536u) {
        memcpy(dst, src, n * sizeof(uint32_t));
        return;
    }
    uint32_t nt = resolve_threads(0u, (uint32_t)(n > UINT32_MAX ? UINT32_MAX : n),
                                  32768u);
    if (nt <= 1u) {
        memcpy(dst, src, n * sizeof(uint32_t));
        return;
    }
    copy_u32_ctx ctx = {dst, src, n, nt};
    bm_sme_pool_run(copy_u32_part, &ctx, nt);
}

// Hidden helper called by src/gpu_olap.m in BM_OLAP_HETERO to probe a shared
// immutable flat/CSR hash table over [s_start, s_end) with ZERO shared writes.
__attribute__((visibility("hidden"))) bm_status bm_cpu_olap_hash_join_probe_raw(
    uint32_t mode, uint32_t cap, uint32_t has_spec, uint32_t spec_idx,
    const uint32_t *flat_ht, const uint32_t *csr_off, const uint32_t *csr_kv,
    bm_olap_join_kind kind, const uint32_t *probe_keys, uint32_t s_start,
    uint32_t s_end, uint32_t out_cap, uint32_t *out_build, uint32_t *out_probe,
    uint32_t *ext_tmp, uint64_t *count_out, uint32_t threads)
{
    if (s_end <= s_start) {
        if (count_out != NULL) {
            *count_out = 0ull;
        }
        return BM_OK;
    }
    uint32_t len = s_end - s_start;
    uint32_t nt = resolve_threads(threads, len, 16384u);

    // For flat unique table, cache match results in Pass 1 so Pass 2 is pure
    // sequential compaction (avoids a second random DRAM probe!).
    int sc_slot = -1;
    uint32_t *tmp = ext_tmp;
    int borrowed = 0;
    if (tmp == NULL && mode == 0u &&
        (size_t)len * sizeof(uint32_t) <= (64u << 20)) {
        tmp = (uint32_t *)olap_scratch_borrow((size_t)len * sizeof(uint32_t),
                                              &sc_slot);
        borrowed = 1;
    }

    join_probe_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.flat_ht = flat_ht;
    ctx.csr_off = csr_off;
    ctx.csr_kv = csr_kv;
    ctx.mode = mode;
    ctx.cap = cap;
    ctx.has_spec = has_spec;
    ctx.spec_idx = spec_idx;
    ctx.kind = kind;
    ctx.probe_keys = probe_keys;
    ctx.s_start = s_start;
    ctx.s_end = s_end;
    ctx.out_cap = out_cap;
    ctx.out_build = out_build;
    ctx.out_probe = out_probe;
    ctx.tmp_match = tmp;
    ctx.parts = nt;

    bm_sme_pool_run(join_probe_count_part, &ctx, nt);
    uint64_t total = 0ull;
    for (uint32_t t = 0u; t < nt; t++) {
        ctx.offsets[t] = total;
        total += ctx.counts[t];
    }
    if (total > 0ull) {
        bm_sme_pool_run(join_probe_scatter_part, &ctx, nt);
    }
    if (borrowed) {
        olap_scratch_return(tmp, sc_slot);
    }
    if (count_out != NULL) {
        *count_out = total;
    }
    return total > (uint64_t)out_cap ? BM_ERR_RANGE : BM_OK;
}

typedef struct join_part_probe_ctx {
    uint32_t P;
    uint32_t shift;
    const uint32_t *p_ht_off;
    const uint32_t *p_cap;
    const uint32_t *part_ht;
    uint32_t has_spec;
    uint32_t spec_idx;
    const uint32_t *probe_keys;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t out_cap;
    uint32_t *out_build;
    uint32_t *out_probe;
    uint32_t *s_part;
    uint32_t parts;
    uint32_t hist[BM_OLAP_MAX_THREADS][256];
    uint32_t cur[BM_OLAP_MAX_THREADS][256];
    uint32_t *p_off;
    uint32_t *p_hits;
    uint64_t out_off[256];
    _Atomic uint32_t next_p;
} join_part_probe_ctx;

static void join_part_hist_fn(void *vctx, uint32_t t)
{
    join_part_probe_ctx *ctx = (join_part_probe_ctx *)vctx;
    uint32_t len = ctx->s_end - ctx->s_start;
    uint32_t i0 = ctx->s_start + (uint32_t)(((uint64_t)len * t) / ctx->parts);
    uint32_t i1 =
        ctx->s_start + (uint32_t)(((uint64_t)len * (t + 1u)) / ctx->parts);
    uint32_t *h = ctx->hist[t];
    memset(h, 0, (size_t)ctx->P * sizeof(uint32_t));
    const uint32_t *pk = ctx->probe_keys;
    uint32_t shift = ctx->shift;
    for (uint32_t i = i0; i < i1; i++) {
        uint32_t p = olap_hash_u32(pk[i]) >> shift;
        h[p]++;
    }
}

static void join_part_scatter_fn(void *vctx, uint32_t t)
{
    join_part_probe_ctx *ctx = (join_part_probe_ctx *)vctx;
    uint32_t len = ctx->s_end - ctx->s_start;
    uint32_t i0 = ctx->s_start + (uint32_t)(((uint64_t)len * t) / ctx->parts);
    uint32_t i1 =
        ctx->s_start + (uint32_t)(((uint64_t)len * (t + 1u)) / ctx->parts);
    uint32_t *c = ctx->cur[t];
    uint32_t *sp = ctx->s_part;
    const uint32_t *pk = ctx->probe_keys;
    uint32_t shift = ctx->shift;
    for (uint32_t i = i0; i < i1; i++) {
        uint32_t k = pk[i];
        uint32_t p = olap_hash_u32(k) >> shift;
        uint32_t pos = c[p]++;
        sp[(size_t)pos * 2u] = k;
        sp[(size_t)pos * 2u + 1u] = i;
    }
}

static void join_part_probe_fn(void *vctx, uint32_t t)
{
    (void)t;
    join_part_probe_ctx *ctx = (join_part_probe_ctx *)vctx;
    uint32_t P = ctx->P;
    uint32_t *sp = ctx->s_part;
    for (;;) {
        uint32_t p =
            atomic_fetch_add_explicit(&ctx->next_p, 1u, memory_order_relaxed);
        if (p >= P) {
            break;
        }
        uint32_t lo = ctx->p_off[p];
        uint32_t hi = ctx->p_off[p + 1u];
        uint32_t cap = ctx->p_cap[p];
        if (lo == hi || cap == 0u) {
            ctx->p_hits[p] = 0u;
            continue;
        }
        const uint32_t *ht = ctx->part_ht + (size_t)ctx->p_ht_off[p] * 2u;
        uint32_t mask = cap - 1u;
        uint32_t has_spec = ctx->has_spec;
        uint32_t spec_idx = ctx->spec_idx;
        uint32_t dst = lo;
        for (uint32_t j = lo; j < hi; j++) {
            if (j + 12u < hi) {
                uint32_t pfh = olap_hash_u32(sp[(size_t)(j + 12u) * 2u]) & mask;
                __builtin_prefetch(&ht[(size_t)pfh * 2u], 0, 0);
            }
            uint32_t k = sp[(size_t)j * 2u];
            uint32_t pidx = sp[(size_t)j * 2u + 1u];
            uint32_t bidx = 0u;
            if (flat_probe_u32(ht, mask, has_spec, spec_idx, k, &bidx)) {
                sp[(size_t)dst * 2u] = bidx;
                sp[(size_t)dst * 2u + 1u] = pidx;
                dst++;
            }
        }
        ctx->p_hits[p] = dst - lo;
    }
}

static void join_part_copy_fn(void *vctx, uint32_t t)
{
    join_part_probe_ctx *ctx = (join_part_probe_ctx *)vctx;
    uint32_t P = ctx->P;
    uint32_t p0 = (uint32_t)(((uint64_t)P * t) / ctx->parts);
    uint32_t p1 = (uint32_t)(((uint64_t)P * (t + 1u)) / ctx->parts);
    const uint32_t *sp = ctx->s_part;
    uint32_t *ob = ctx->out_build;
    uint32_t *op = ctx->out_probe;
    uint64_t cap = (uint64_t)ctx->out_cap;
    for (uint32_t p = p0; p < p1; p++) {
        uint32_t hits = ctx->p_hits[p];
        uint64_t dst = ctx->out_off[p];
        if (hits == 0u || dst >= cap) {
            continue;
        }
        uint64_t wn = (dst + (uint64_t)hits <= cap) ? (uint64_t)hits : (cap - dst);
        uint32_t lo = ctx->p_off[p];
        for (uint64_t k = 0ull; k < wn; k++) {
            ob[dst + k] = sp[(size_t)(lo + (uint32_t)k) * 2u];
            op[dst + k] = sp[(size_t)(lo + (uint32_t)k) * 2u + 1u];
        }
    }
}

// Stage 1: L2-resident partitioned probe in-place into s_part (runs
// concurrently with GPU probe over the shared immutable build table).
__attribute__((visibility("hidden"))) bm_status
bm_cpu_olap_hash_join_probe_part_stage1(
    uint32_t p_bits, const uint32_t *p_ht_off, const uint32_t *p_cap,
    const uint32_t *part_ht, uint32_t has_spec, uint32_t spec_idx,
    const uint32_t *probe_keys, uint32_t s_start, uint32_t s_end,
    uint32_t *s_part, uint32_t *p_off_out, uint32_t *p_hits_out,
    uint32_t *nt_out, uint64_t *count_out, uint32_t threads)
{
    if (s_end <= s_start) {
        if (nt_out != NULL) *nt_out = 0u;
        if (count_out != NULL) *count_out = 0ull;
        return BM_OK;
    }
    uint32_t P = 1u << p_bits;
    if (P > 256u || s_part == NULL || p_off_out == NULL || p_hits_out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t len = s_end - s_start;
    uint32_t nt = resolve_threads(threads, len, 16384u);

    join_part_probe_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.P = P;
    ctx.shift = 32u - p_bits;
    ctx.p_ht_off = p_ht_off;
    ctx.p_cap = p_cap;
    ctx.part_ht = part_ht;
    ctx.has_spec = has_spec;
    ctx.spec_idx = spec_idx;
    ctx.probe_keys = probe_keys;
    ctx.s_start = s_start;
    ctx.s_end = s_end;
    ctx.s_part = s_part;
    ctx.p_off = p_off_out;
    ctx.p_hits = p_hits_out;
    ctx.parts = nt;
    atomic_init(&ctx.next_p, 0u);

    bm_sme_pool_run(join_part_hist_fn, &ctx, nt);
    uint32_t acc = 0u;
    for (uint32_t p = 0u; p < P; p++) {
        p_off_out[p] = acc;
        for (uint32_t t = 0u; t < nt; t++) {
            ctx.cur[t][p] = acc;
            acc += ctx.hist[t][p];
        }
    }
    p_off_out[P] = acc;

    bm_sme_pool_run(join_part_scatter_fn, &ctx, nt);
    bm_sme_pool_run(join_part_probe_fn, &ctx, nt);

    uint64_t total = 0ull;
    for (uint32_t p = 0u; p < P; p++) {
        total += (uint64_t)p_hits_out[p];
    }
    if (nt_out != NULL) *nt_out = nt;
    if (count_out != NULL) *count_out = total;
    return BM_OK;
}

// Stage 2: Zero-copy 10-core flush directly from s_part into
// (out_build + base_dst, out_probe + base_dst) right after GPU probe ends!
__attribute__((visibility("hidden"))) void
bm_cpu_olap_hash_join_probe_part_stage2(
    uint32_t P, const uint32_t *s_part, const uint32_t *p_off,
    const uint32_t *p_hits, uint32_t nt, uint64_t base_dst, uint32_t out_cap,
    uint32_t *out_build, uint32_t *out_probe)
{
    if (P == 0u || P > 256u || nt == 0u || base_dst >= (uint64_t)out_cap) {
        return;
    }
    join_part_probe_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.P = P;
    ctx.s_part = (uint32_t *)s_part;
    ctx.p_off = (uint32_t *)p_off;
    ctx.p_hits = (uint32_t *)p_hits;
    ctx.out_cap = out_cap;
    ctx.out_build = out_build;
    ctx.out_probe = out_probe;
    ctx.parts = nt;

    uint64_t run = base_dst;
    for (uint32_t p = 0u; p < P; p++) {
        ctx.out_off[p] = run;
        run += (uint64_t)p_hits[p];
    }
    bm_sme_pool_run(join_part_copy_fn, &ctx, nt);
}

bm_status bm_cpu_olap_hash_join(const bm_olap_join_desc *desc,
                                const uint32_t *build_keys,
                                const uint32_t *probe_keys,
                                uint32_t *out_build_idx,
                                uint32_t *out_probe_idx, uint64_t *out_count,
                                uint32_t threads)
{
    bm_status st = bm_olap_join_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_OLAP_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (probe_keys == NULL || out_probe_idx == NULL || out_count == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->n_build > 0u && build_keys == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->kind == BM_OLAP_JOIN_INNER && out_build_idx == NULL) {
        return BM_ERR_ARG;
    }
    size_t rb = (size_t)desc->n_build * sizeof(uint32_t);
    size_t sb = (size_t)desc->n_probe * sizeof(uint32_t);
    size_t ob = (size_t)desc->out_cap * sizeof(uint32_t);
    if (ptrs_overlap(out_probe_idx, ob, probe_keys, sb) ||
        (desc->n_build > 0u && ptrs_overlap(out_probe_idx, ob, build_keys, rb))) {
        return BM_ERR_ARG;
    }
    if (desc->kind == BM_OLAP_JOIN_INNER) {
        if (ptrs_overlap(out_build_idx, ob, probe_keys, sb) ||
            ptrs_overlap(out_build_idx, ob, out_probe_idx, ob) ||
            (desc->n_build > 0u &&
             ptrs_overlap(out_build_idx, ob, build_keys, rb))) {
            return BM_ERR_ARG;
        }
    }

    if (desc->n_build == 0u) {
        if (desc->kind == BM_OLAP_JOIN_ANTI) {
            uint32_t wn =
                desc->n_probe < desc->out_cap ? desc->n_probe : desc->out_cap;
            for (uint32_t i = 0u; i < wn; i++) {
                out_probe_idx[i] = i;
            }
            *out_count = (uint64_t)desc->n_probe;
            return desc->n_probe > desc->out_cap ? BM_ERR_RANGE : BM_OK;
        }
        *out_count = 0ull;
        return BM_OK;
    }

    olap_join_build jb;
    st = olap_join_build_create(build_keys, desc->n_build, threads, &jb);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cpu_olap_hash_join_probe_raw(
        jb.mode, jb.cap, jb.has_special_u32max, jb.special_build_idx,
        jb.flat_ht, jb.csr_off, jb.csr_kv, desc->kind, probe_keys, 0u,
        desc->n_probe, desc->out_cap, out_build_idx, out_probe_idx, NULL,
        out_count, threads);
    olap_join_build_free(&jb);
    return st;
}

// ---------------------------------------------------------------------------
// 4. Single-Pass Zero-Materialization Fused Filtered Aggregation
// ---------------------------------------------------------------------------

typedef struct filter_agg_ctx {
    const bm_olap_filter_agg_desc *desc;
    const void *col_a;
    const void *col_b;
    const void *val;
    uint32_t r_start;
    uint32_t r_end;
    uint32_t parts;
    bm_olap_agg_result partials[BM_OLAP_MAX_THREADS];
} filter_agg_ctx;

static inline bm_olap_agg_result agg_result_empty(void)
{
    bm_olap_agg_result r;
    r.count = 0ull;
    r.sum_f64 = 0.0;
    r.sum_i64 = 0ll;
    r.min_f32 = INFINITY;
    r.max_f32 = -INFINITY;
    r.min_i32 = INT32_MAX;
    r.max_i32 = INT32_MIN;
    return r;
}

static void filter_agg_part(void *vctx, uint32_t t)
{
    filter_agg_ctx *ctx = (filter_agg_ctx *)vctx;
    const bm_olap_filter_agg_desc *d = ctx->desc;
    uint32_t total = ctx->r_end - ctx->r_start;
    uint32_t i0 = ctx->r_start + (uint32_t)(((uint64_t)total * t) / ctx->parts);
    uint32_t i1 =
        ctx->r_start + (uint32_t)(((uint64_t)total * (t + 1u)) / ctx->parts);
    const void *val_ptr = ctx->val != NULL ? ctx->val : ctx->col_a;

    uint64_t cnt = 0ull;
    double sum_f64 = 0.0;
    int64_t sum_i64 = 0ll;
    float mn_f32 = INFINITY;
    float mx_f32 = -INFINITY;
    int32_t mn_i32 = INT32_MAX;
    int32_t mx_i32 = INT32_MIN;

    float32x4_t vlo_af = vdupq_n_f32(d->lo_a_f32);
    float32x4_t vhi_af = vdupq_n_f32(d->hi_a_f32);
    float32x4_t vlo_bf = vdupq_n_f32(d->lo_b_f32);
    float32x4_t vhi_bf = vdupq_n_f32(d->hi_b_f32);
    uint32x4_t vlo_au = vdupq_n_u32(d->lo_a_u32);
    uint32x4_t vhi_au = vdupq_n_u32(d->hi_a_u32);
    uint32x4_t vlo_bu = vdupq_n_u32(d->lo_b_u32);
    uint32x4_t vhi_bu = vdupq_n_u32(d->hi_b_u32);

    uint32_t i = i0;
    if (d->val_dtype == BM_OLAP_F32) {
        const float *vf = (const float *)val_ptr;
        float64x2_t vs0 = vdupq_n_f64(0.0);
        float64x2_t vs1 = vdupq_n_f64(0.0);
        float64x2_t vs2 = vdupq_n_f64(0.0);
        float64x2_t vs3 = vdupq_n_f64(0.0);
        float32x4_t vmn0 = vdupq_n_f32(INFINITY);
        float32x4_t vmn1 = vdupq_n_f32(INFINITY);
        float32x4_t vmx0 = vdupq_n_f32(-INFINITY);
        float32x4_t vmx1 = vdupq_n_f32(-INFINITY);
        float32x4_t vzero = vdupq_n_f32(0.0f);
        float32x4_t vpinf = vdupq_n_f32(INFINITY);
        float32x4_t vninf = vdupq_n_f32(-INFINITY);
        uint32x4_t vcnt = vdupq_n_u32(0u);

        if (d->pred_dtype == BM_OLAP_F32) {
            const float *ca = (const float *)ctx->col_a;
            const float *cb = (const float *)ctx->col_b;
            for (; i + 8u <= i1; i += 8u) {
                float32x4_t a0 = vld1q_f32(ca + i);
                float32x4_t a1 = vld1q_f32(ca + i + 4u);
                uint32x4_t m0 = eval_f32_vec(a0, d->cmp_a, vlo_af, vhi_af);
                uint32x4_t m1 = eval_f32_vec(a1, d->cmp_a, vlo_af, vhi_af);
                if (d->has_col_b != 0u) {
                    m0 = vandq_u32(m0, eval_f32_vec(vld1q_f32(cb + i), d->cmp_b,
                                                    vlo_bf, vhi_bf));
                    m1 = vandq_u32(m1, eval_f32_vec(vld1q_f32(cb + i + 4u),
                                                    d->cmp_b, vlo_bf, vhi_bf));
                }
                float32x4_t x0 = (vf == ca) ? a0 : vld1q_f32(vf + i);
                float32x4_t x1 = (vf == ca) ? a1 : vld1q_f32(vf + i + 4u);
                vcnt = vsubq_u32(vcnt, vaddq_u32(m0, m1));
                float32x4_t z0 = vbslq_f32(m0, x0, vzero);
                float32x4_t z1 = vbslq_f32(m1, x1, vzero);
                vs0 = vaddq_f64(vs0, vcvt_f64_f32(vget_low_f32(z0)));
                vs1 = vaddq_f64(vs1, vcvt_high_f64_f32(z0));
                vs2 = vaddq_f64(vs2, vcvt_f64_f32(vget_low_f32(z1)));
                vs3 = vaddq_f64(vs3, vcvt_high_f64_f32(z1));
                vmn0 = vminnmq_f32(vmn0, vbslq_f32(m0, x0, vpinf));
                vmn1 = vminnmq_f32(vmn1, vbslq_f32(m1, x1, vpinf));
                vmx0 = vmaxnmq_f32(vmx0, vbslq_f32(m0, x0, vninf));
                vmx1 = vmaxnmq_f32(vmx1, vbslq_f32(m1, x1, vninf));
            }
        } else {
            const uint32_t *ca = (const uint32_t *)ctx->col_a;
            const uint32_t *cb = (const uint32_t *)ctx->col_b;
            for (; i + 8u <= i1; i += 8u) {
                uint32x4_t m0 =
                    eval_u32_vec(vld1q_u32(ca + i), d->cmp_a, vlo_au, vhi_au);
                uint32x4_t m1 = eval_u32_vec(vld1q_u32(ca + i + 4u), d->cmp_a,
                                             vlo_au, vhi_au);
                if (d->has_col_b != 0u) {
                    m0 = vandq_u32(m0, eval_u32_vec(vld1q_u32(cb + i), d->cmp_b,
                                                    vlo_bu, vhi_bu));
                    m1 = vandq_u32(m1, eval_u32_vec(vld1q_u32(cb + i + 4u),
                                                    d->cmp_b, vlo_bu, vhi_bu));
                }
                float32x4_t x0 = vld1q_f32(vf + i);
                float32x4_t x1 = vld1q_f32(vf + i + 4u);
                vcnt = vsubq_u32(vcnt, vaddq_u32(m0, m1));
                float32x4_t z0 = vbslq_f32(m0, x0, vzero);
                float32x4_t z1 = vbslq_f32(m1, x1, vzero);
                vs0 = vaddq_f64(vs0, vcvt_f64_f32(vget_low_f32(z0)));
                vs1 = vaddq_f64(vs1, vcvt_high_f64_f32(z0));
                vs2 = vaddq_f64(vs2, vcvt_f64_f32(vget_low_f32(z1)));
                vs3 = vaddq_f64(vs3, vcvt_high_f64_f32(z1));
                vmn0 = vminnmq_f32(vmn0, vbslq_f32(m0, x0, vpinf));
                vmn1 = vminnmq_f32(vmn1, vbslq_f32(m1, x1, vpinf));
                vmx0 = vmaxnmq_f32(vmx0, vbslq_f32(m0, x0, vninf));
                vmx1 = vmaxnmq_f32(vmx1, vbslq_f32(m1, x1, vninf));
            }
        }
        cnt += (uint64_t)vaddvq_u32(vcnt);
        float64x2_t vs = vaddq_f64(vaddq_f64(vs0, vs1), vaddq_f64(vs2, vs3));
        sum_f64 += vaddvq_f64(vs);
        mn_f32 = vminnmvq_f32(vminnmq_f32(vmn0, vmn1));
        mx_f32 = vmaxnmvq_f32(vmaxnmq_f32(vmx0, vmx1));

        for (; i < i1; i++) {
            int ok;
            if (d->pred_dtype == BM_OLAP_F32) {
                const float *ca = (const float *)ctx->col_a;
                ok = eval_f32_scalar(ca[i], d->cmp_a, d->lo_a_f32, d->hi_a_f32);
                if (ok && d->has_col_b != 0u) {
                    const float *cb = (const float *)ctx->col_b;
                    ok = eval_f32_scalar(cb[i], d->cmp_b, d->lo_b_f32,
                                         d->hi_b_f32);
                }
            } else {
                const uint32_t *ca = (const uint32_t *)ctx->col_a;
                ok = eval_u32_scalar(ca[i], d->cmp_a, d->lo_a_u32, d->hi_a_u32);
                if (ok && d->has_col_b != 0u) {
                    const uint32_t *cb = (const uint32_t *)ctx->col_b;
                    ok = eval_u32_scalar(cb[i], d->cmp_b, d->lo_b_u32,
                                         d->hi_b_u32);
                }
            }
            if (ok) {
                float v = vf[i];
                cnt++;
                sum_f64 += (double)v;
                mn_f32 = fminf(mn_f32, v);
                mx_f32 = fmaxf(mx_f32, v);
            }
        }
    } else {
        const int32_t *vi = (const int32_t *)val_ptr;
        int64x2_t vs0 = vdupq_n_s64(0ll);
        int64x2_t vs1 = vdupq_n_s64(0ll);
        int64x2_t vs2 = vdupq_n_s64(0ll);
        int64x2_t vs3 = vdupq_n_s64(0ll);
        int32x4_t vmn0 = vdupq_n_s32(INT32_MAX);
        int32x4_t vmn1 = vdupq_n_s32(INT32_MAX);
        int32x4_t vmx0 = vdupq_n_s32(INT32_MIN);
        int32x4_t vmx1 = vdupq_n_s32(INT32_MIN);
        int32x4_t vimax = vdupq_n_s32(INT32_MAX);
        int32x4_t vimin = vdupq_n_s32(INT32_MIN);
        uint32x4_t vcnt = vdupq_n_u32(0u);

        for (; i + 8u <= i1; i += 8u) {
            uint32x4_t m0, m1;
            if (d->pred_dtype == BM_OLAP_F32) {
                const float *ca = (const float *)ctx->col_a;
                m0 = eval_f32_vec(vld1q_f32(ca + i), d->cmp_a, vlo_af, vhi_af);
                m1 = eval_f32_vec(vld1q_f32(ca + i + 4u), d->cmp_a, vlo_af,
                                  vhi_af);
                if (d->has_col_b != 0u) {
                    const float *cb = (const float *)ctx->col_b;
                    m0 = vandq_u32(m0, eval_f32_vec(vld1q_f32(cb + i), d->cmp_b,
                                                    vlo_bf, vhi_bf));
                    m1 = vandq_u32(m1, eval_f32_vec(vld1q_f32(cb + i + 4u),
                                                    d->cmp_b, vlo_bf, vhi_bf));
                }
            } else {
                const uint32_t *ca = (const uint32_t *)ctx->col_a;
                m0 = eval_u32_vec(vld1q_u32(ca + i), d->cmp_a, vlo_au, vhi_au);
                m1 = eval_u32_vec(vld1q_u32(ca + i + 4u), d->cmp_a, vlo_au,
                                  vhi_au);
                if (d->has_col_b != 0u) {
                    const uint32_t *cb = (const uint32_t *)ctx->col_b;
                    m0 = vandq_u32(m0, eval_u32_vec(vld1q_u32(cb + i), d->cmp_b,
                                                    vlo_bu, vhi_bu));
                    m1 = vandq_u32(m1, eval_u32_vec(vld1q_u32(cb + i + 4u),
                                                    d->cmp_b, vlo_bu, vhi_bu));
                }
            }
            int32x4_t x0 = vld1q_s32(vi + i);
            int32x4_t x1 = vld1q_s32(vi + i + 4u);
            vcnt = vsubq_u32(vcnt, vaddq_u32(m0, m1));
            int32x4_t z0 = vandq_s32(x0, vreinterpretq_s32_u32(m0));
            int32x4_t z1 = vandq_s32(x1, vreinterpretq_s32_u32(m1));
            vs0 = vaddw_s32(vs0, vget_low_s32(z0));
            vs1 = vaddw_high_s32(vs1, z0);
            vs2 = vaddw_s32(vs2, vget_low_s32(z1));
            vs3 = vaddw_high_s32(vs3, z1);
            vmn0 = vminq_s32(vmn0, vbslq_s32(m0, x0, vimax));
            vmn1 = vminq_s32(vmn1, vbslq_s32(m1, x1, vimax));
            vmx0 = vmaxq_s32(vmx0, vbslq_s32(m0, x0, vimin));
            vmx1 = vmaxq_s32(vmx1, vbslq_s32(m1, x1, vimin));
        }
        cnt += (uint64_t)vaddvq_u32(vcnt);
        int64x2_t vs = vaddq_s64(vaddq_s64(vs0, vs1), vaddq_s64(vs2, vs3));
        sum_i64 += vaddvq_s64(vs);
        mn_i32 = vminvq_s32(vminq_s32(vmn0, vmn1));
        mx_i32 = vmaxvq_s32(vmaxq_s32(vmx0, vmx1));

        for (; i < i1; i++) {
            int ok;
            if (d->pred_dtype == BM_OLAP_F32) {
                const float *ca = (const float *)ctx->col_a;
                ok = eval_f32_scalar(ca[i], d->cmp_a, d->lo_a_f32, d->hi_a_f32);
                if (ok && d->has_col_b != 0u) {
                    const float *cb = (const float *)ctx->col_b;
                    ok = eval_f32_scalar(cb[i], d->cmp_b, d->lo_b_f32,
                                         d->hi_b_f32);
                }
            } else {
                const uint32_t *ca = (const uint32_t *)ctx->col_a;
                ok = eval_u32_scalar(ca[i], d->cmp_a, d->lo_a_u32, d->hi_a_u32);
                if (ok && d->has_col_b != 0u) {
                    const uint32_t *cb = (const uint32_t *)ctx->col_b;
                    ok = eval_u32_scalar(cb[i], d->cmp_b, d->lo_b_u32,
                                         d->hi_b_u32);
                }
            }
            if (ok) {
                int32_t v = vi[i];
                cnt++;
                sum_i64 += (int64_t)v;
                if (v < mn_i32) {
                    mn_i32 = v;
                }
                if (v > mx_i32) {
                    mx_i32 = v;
                }
            }
        }
    }

    bm_olap_agg_result r = agg_result_empty();
    r.count = cnt;
    r.sum_f64 = sum_f64;
    r.sum_i64 = sum_i64;
    r.min_f32 = mn_f32;
    r.max_f32 = mx_f32;
    r.min_i32 = mn_i32;
    r.max_i32 = mx_i32;
    ctx->partials[t] = r;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_olap_filter_agg_range(
    const bm_olap_filter_agg_desc *desc, const void *col_a, const void *col_b,
    const void *val, uint32_t r_start, uint32_t r_end, bm_olap_agg_result *out,
    uint32_t threads)
{
    if (r_end <= r_start) {
        *out = agg_result_empty();
        return BM_OK;
    }
    uint32_t len = r_end - r_start;
    uint32_t nt = resolve_threads(threads, len, 32768u);

    filter_agg_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.desc = desc;
    ctx.col_a = col_a;
    ctx.col_b = col_b;
    ctx.val = val;
    ctx.r_start = r_start;
    ctx.r_end = r_end;
    ctx.parts = nt;

    bm_sme_pool_run(filter_agg_part, &ctx, nt);
    bm_olap_agg_result tot = agg_result_empty();
    for (uint32_t t = 0u; t < nt; t++) {
        const bm_olap_agg_result *p = &ctx.partials[t];
        tot.count += p->count;
        tot.sum_f64 += p->sum_f64;
        tot.sum_i64 += p->sum_i64;
        tot.min_f32 = fminf(tot.min_f32, p->min_f32);
        tot.max_f32 = fmaxf(tot.max_f32, p->max_f32);
        if (p->count > 0ull) {
            if (p->min_i32 < tot.min_i32) {
                tot.min_i32 = p->min_i32;
            }
            if (p->max_i32 > tot.max_i32) {
                tot.max_i32 = p->max_i32;
            }
        }
    }
    *out = tot;
    return BM_OK;
}

bm_status bm_cpu_olap_filter_agg(const bm_olap_filter_agg_desc *desc,
                                 const void *col_a, const void *col_b,
                                 const void *val, bm_olap_agg_result *out,
                                 uint32_t threads)
{
    bm_status st = bm_olap_filter_agg_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_OLAP_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (col_a == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->has_col_b != 0u && col_b == NULL) {
        return BM_ERR_ARG;
    }
    if (val == NULL &&
        (desc->pred_dtype != BM_OLAP_F32 || desc->val_dtype != BM_OLAP_F32)) {
        return BM_ERR_ARG;
    }
    size_t col_b_sz = (size_t)desc->n * 4u;
    if (ptrs_overlap(out, sizeof *out, col_a, col_b_sz) ||
        (desc->has_col_b != 0u &&
         ptrs_overlap(out, sizeof *out, col_b, col_b_sz)) ||
        (val != NULL && ptrs_overlap(out, sizeof *out, val, col_b_sz))) {
        return BM_ERR_ARG;
    }
    return bm_cpu_olap_filter_agg_range(desc, col_a, col_b, val, 0u, desc->n,
                                        out, threads);
}
