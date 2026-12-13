// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <arm_sme.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/bitnet.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define TILE 16u
#define SQUARE 32u

// Outer-pass limits and strip sizes.
#define A4_KC_WORDS 2048u // 65,536 k-steps per pass
#define A4_STRIP_COLS 64u
#define A4_STAGE_MAX_COLS 64u
#define A4_MB_BLOCKS 16u // 256 rows per macro-block
#define A4_MAX_W_PASS (16u << 20)
#define A4_MAX_A_PASS (32u << 20)
#define A4_RING_SLOTS 4u

#define A8_KC 4096u // 128 words per pass
#define A8_STRIP_COLS 256u
#define A8_MB_BLOCKS 8u // 256 rows per macro-block
#define A8_MAX_A_PASS (32u << 20)
#define A8_RING_SLOTS 4u

#define STREAM_C_BYTES (32u << 20)
#define C_ACC_MAX_ELEMS 16777216u
#define NEON_DECODE_MAX_M_A8 8u
#define NEON_DECODE_MAX_M_A4 4u
#define NEON_DECODE_MAX_M NEON_DECODE_MAX_M_A8
#define MAX_MACRO_BLOCKS 512u
#define MAX_STRIPS 1024u

// Two 128-byte-aligned scratch slots up to 48 MiB each, acquired via trylock
// so concurrent callers never block each other.
#define SCRATCH_SLOTS 2u
#define SCRATCH_MAX_BYTES (48u << 20)

typedef struct {
    _Alignas(128) _Atomic size_t v;
} padded_atomic_size;

typedef struct {
    _Alignas(128) _Atomic uint32_t v;
} padded_atomic_u32;

typedef struct scratch_slot {
    pthread_mutex_t lock;
    void *ptr;
    size_t cap;
} scratch_slot;

static scratch_slot g_scratch[SCRATCH_SLOTS] = {
    {.lock = PTHREAD_MUTEX_INITIALIZER},
    {.lock = PTHREAD_MUTEX_INITIALIZER},
};

typedef struct scratch_lease {
    void *ptr;
    int slot;
} scratch_lease;

static void *aligned_alloc_128(size_t bytes)
{
    void *ptr = NULL;
    const size_t sz = bytes > 0 ? ((bytes + 127u) & ~(size_t)127u) : 128u;
    if (posix_memalign(&ptr, 128u, sz) != 0) {
        return NULL;
    }
    return ptr;
}

static scratch_lease scratch_acquire(size_t bytes)
{
    scratch_lease lease = {.ptr = NULL, .slot = -1};
    const size_t need = bytes > 0 ? ((bytes + 127u) & ~(size_t)127u) : 128u;
    if (need <= SCRATCH_MAX_BYTES) {
        for (uint32_t s = 0; s < SCRATCH_SLOTS; s++) {
            if (pthread_mutex_trylock(&g_scratch[s].lock) == 0) {
                if (g_scratch[s].cap < need) {
                    void *fresh = aligned_alloc_128(need);
                    if (fresh == NULL) {
                        pthread_mutex_unlock(&g_scratch[s].lock);
                        return lease;
                    }
                    free(g_scratch[s].ptr);
                    g_scratch[s].ptr = fresh;
                    g_scratch[s].cap = need;
                }
                lease.ptr = g_scratch[s].ptr;
                lease.slot = (int)s;
                return lease;
            }
        }
    }
    lease.ptr = aligned_alloc_128(need);
    return lease;
}

static void scratch_release(scratch_lease *lease)
{
    if (lease->ptr == NULL) {
        return;
    }
    if (lease->slot >= 0) {
        pthread_mutex_unlock(&g_scratch[lease->slot].lock);
    } else {
        free(lease->ptr);
    }
    lease->ptr = NULL;
    lease->slot = -1;
}

__attribute__((destructor))
static void scratch_destroy_all(void)
{
    for (uint32_t s = 0; s < SCRATCH_SLOTS; s++) {
        if (pthread_mutex_trylock(&g_scratch[s].lock) == 0) {
            free(g_scratch[s].ptr);
            g_scratch[s].ptr = NULL;
            g_scratch[s].cap = 0;
            pthread_mutex_unlock(&g_scratch[s].lock);
        }
    }
}

static int mul_overflow_size(size_t a, size_t b, size_t *out)
{
    if (a != 0 && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static uint32_t perf_core_count(void)
{
    static _Atomic uint32_t cached;
    uint32_t cores = atomic_load_explicit(&cached, memory_order_relaxed);
    if (cores != 0) {
        return cores;
    }
    int raw = 0;
    size_t size = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &size, NULL, 0) != 0 ||
        raw < 1) {
        cores = 2u;
    } else {
        cores = raw < BM_SME_MAX_THREADS ? (uint32_t)raw : BM_SME_MAX_THREADS;
    }
    atomic_store_explicit(&cached, cores, memory_order_relaxed);
    return cores;
}

static inline uint32_t tail_mask_for_k(uint32_t k)
{
    const uint32_t rem = k & 31u;
    return rem == 0u ? 0xffffffffu : ((1u << rem) - 1u);
}

static inline size_t pad_up(size_t v, size_t align)
{
    return ((v + align - 1u) / align) * align;
}

// Normal-mode wait primitives (sched_yield under TSan, ldaxr+wfe otherwise).
static inline void wait_ge_size(_Atomic size_t *addr, size_t want)
{
    while (atomic_load_explicit(addr, memory_order_acquire) < want) {
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
        sched_yield();
        continue;
#endif
#endif
        uint64_t val;
        __asm__ volatile("ldaxr %0, [%1]\n\t"
                         "cmp %0, %2\n\t"
                         "b.hs 1f\n\t"
                         "wfe\n\t"
                         "1:\n\t"
                         "clrex"
                         : "=&r"(val)
                         : "r"(addr), "r"((uint64_t)want)
                         : "cc", "memory");
    }
}

static inline void wait_eq_u8(_Atomic uint8_t *addr, uint8_t want)
{
    while (atomic_load_explicit(addr, memory_order_acquire) != want) {
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
        sched_yield();
        continue;
#endif
#endif
        __asm__ volatile("yield");
    }
}

static inline int claim_lo(_Atomic uint64_t *range, size_t *idx)
{
    uint64_t cur = atomic_load_explicit(range, memory_order_relaxed);
    for (;;) {
        const uint32_t lo = (uint32_t)cur;
        const uint32_t hi = (uint32_t)(cur >> 32);
        if (lo >= hi) {
            return 0;
        }
        const uint64_t next = (uint64_t)(lo + 1u) | ((uint64_t)hi << 32);
        if (atomic_compare_exchange_weak_explicit(
                range, &cur, next, memory_order_relaxed,
                memory_order_relaxed)) {
            *idx = lo;
            return 1;
        }
    }
}

static inline int claim_hi(_Atomic uint64_t *range, size_t *idx)
{
    uint64_t cur = atomic_load_explicit(range, memory_order_relaxed);
    for (;;) {
        const uint32_t lo = (uint32_t)cur;
        const uint32_t hi = (uint32_t)(cur >> 32);
        if (lo >= hi) {
            return 0;
        }
        const uint64_t next = (uint64_t)lo | ((uint64_t)(hi - 1u) << 32);
        if (atomic_compare_exchange_weak_explicit(
                range, &cur, next, memory_order_relaxed,
                memory_order_relaxed)) {
            *idx = hi - 1u;
            return 1;
        }
    }
}

static inline int try_claim_u8(_Atomic uint8_t *state, size_t idx)
{
    uint8_t zero = 0;
    return atomic_load_explicit(&state[idx], memory_order_relaxed) == 0 &&
           atomic_compare_exchange_strong_explicit(
               &state[idx], &zero, 1, memory_order_relaxed,
               memory_order_relaxed);
}

// ============================================================================
// Public bit-plane packing & unpacking helpers
// ============================================================================

size_t bm_bitnet_k_words(uint32_t k)
{
    return k == 0u ? 0u : ((size_t)k + 31u) / 32u;
}

static inline uint32x4_t slice4_32bytes(const int8_t *src, uint8x16_t b0,
                                        uint8x16_t b1, uint8x16_t b2,
                                        uint8x16_t b3, uint8x16_t bitpos)
{
    const uint8x16_t v0 = vld1q_u8((const uint8_t *)src);
    const uint8x16_t v1 = vld1q_u8((const uint8_t *)(src + 16));
    const uint8x16_t p0_0 = vandq_u8(vtstq_u8(v0, b0), bitpos);
    const uint8x16_t p1_0 = vandq_u8(vtstq_u8(v1, b0), bitpos);
    const uint8x16_t p0_1 = vandq_u8(vtstq_u8(v0, b1), bitpos);
    const uint8x16_t p1_1 = vandq_u8(vtstq_u8(v1, b1), bitpos);
    const uint8x16_t p0_2 = vandq_u8(vtstq_u8(v0, b2), bitpos);
    const uint8x16_t p1_2 = vandq_u8(vtstq_u8(v1, b2), bitpos);
    const uint8x16_t p0_3 = vandq_u8(vtstq_u8(v0, b3), bitpos);
    const uint8x16_t p1_3 = vandq_u8(vtstq_u8(v1, b3), bitpos);
    const uint8x16_t t0 = vpaddq_u8(p0_0, p1_0);
    const uint8x16_t t1 = vpaddq_u8(p0_1, p1_1);
    const uint8x16_t t2 = vpaddq_u8(p0_2, p1_2);
    const uint8x16_t t3 = vpaddq_u8(p0_3, p1_3);
    const uint8x16_t u01 = vpaddq_u8(t0, t1);
    const uint8x16_t u23 = vpaddq_u8(t2, t3);
    return vreinterpretq_u32_u8(vpaddq_u8(u01, u23));
}

bm_status bm_bitnet_pack_ternary(uint32_t n, uint32_t k, const int8_t *w_i8,
                                 uint32_t ldw_i8, uint32_t *w_pos,
                                 uint32_t *w_neg, uint32_t ldw_words,
                                 int32_t *w_sum)
{
    const size_t kw = bm_bitnet_k_words(k);
    if (ldw_i8 < k || ldw_words < kw) {
        return BM_ERR_ARG;
    }
    if (n == 0u) {
        return BM_OK;
    }
    if (k == 0u) {
        if (w_sum != NULL) {
            memset(w_sum, 0, (size_t)n * sizeof(int32_t));
        }
        return BM_OK;
    }
    if (w_i8 == NULL || w_pos == NULL || w_neg == NULL) {
        return BM_ERR_ARG;
    }
    size_t chk = 0;
    if (mul_overflow_size((size_t)n, (size_t)ldw_i8, &chk) ||
        mul_overflow_size((size_t)n, (size_t)ldw_words, &chk) ||
        mul_overflow_size(chk, sizeof(uint32_t), &chk)) {
        return BM_ERR_RANGE;
    }
    // Validate every active entry lies in {-1, 0, +1} before writing outputs.
    const int8x16_t vmin = vdupq_n_s8(-1);
    const int8x16_t vmax = vdupq_n_s8(1);
    for (uint32_t j = 0; j < n; j++) {
        const int8_t *row = w_i8 + (size_t)j * ldw_i8;
        uint32_t p = 0;
        uint8x16_t bad = vdupq_n_u8(0);
        for (; p + 16u <= k; p += 16u) {
            const int8x16_t v = vld1q_s8(row + p);
            bad = vorrq_u8(bad, vorrq_u8(vcltq_s8(v, vmin), vcgtq_s8(v, vmax)));
        }
        if (vmaxvq_u8(bad) != 0) {
            return BM_ERR_ARG;
        }
        for (; p < k; p++) {
            if (row[p] < -1 || row[p] > 1) {
                return BM_ERR_ARG;
            }
        }
    }

    static const uint8_t bp[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                   1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t bitpos = vld1q_u8(bp);
    const int8x16_t vpos1 = vdupq_n_s8(1);
    const int8x16_t vneg1 = vdupq_n_s8(-1);
    const size_t full_words = k / 32u;
    const uint32_t rem = k & 31u;

    for (uint32_t j = 0; j < n; j++) {
        const int8_t *src = w_i8 + (size_t)j * ldw_i8;
        uint32_t *dp = w_pos + (size_t)j * ldw_words;
        uint32_t *dn = w_neg + (size_t)j * ldw_words;
        int32_t sum = 0;
        for (size_t w = 0; w < full_words; w++) {
            const int8x16_t v0 = vld1q_s8(src + w * 32u);
            const int8x16_t v1 = vld1q_s8(src + w * 32u + 16u);
            const uint8x16_t p0 = vandq_u8(vceqq_s8(v0, vpos1), bitpos);
            const uint8x16_t p1 = vandq_u8(vceqq_s8(v1, vpos1), bitpos);
            const uint8x16_t n0 = vandq_u8(vceqq_s8(v0, vneg1), bitpos);
            const uint8x16_t n1 = vandq_u8(vceqq_s8(v1, vneg1), bitpos);
            const uint8x16_t tp = vpaddq_u8(p0, p1);
            const uint8x16_t tn = vpaddq_u8(n0, n1);
            const uint8x16_t u = vpaddq_u8(tp, tn);
            const uint32x4_t res = vreinterpretq_u32_u8(vpaddq_u8(u, u));
            const uint32_t wp_val = vgetq_lane_u32(res, 0);
            const uint32_t wn_val = vgetq_lane_u32(res, 1);
            dp[w] = wp_val;
            dn[w] = wn_val;
            if (w_sum != NULL) {
                sum += __builtin_popcount(wp_val) - __builtin_popcount(wn_val);
            }
        }
        if (rem != 0u) {
            uint32_t wp_val = 0u;
            uint32_t wn_val = 0u;
            const size_t base = full_words * 32u;
            for (uint32_t b = 0; b < rem; b++) {
                const int8_t v = src[base + b];
                if (v == 1) {
                    wp_val |= (1u << b);
                    sum++;
                } else if (v == -1) {
                    wn_val |= (1u << b);
                    sum--;
                }
            }
            dp[full_words] = wp_val;
            dn[full_words] = wn_val;
        }
        if (w_sum != NULL) {
            w_sum[j] = sum;
        }
    }
    return BM_OK;
}

bm_status bm_bitnet_unpack_ternary(uint32_t n, uint32_t k,
                                   const uint32_t *w_pos, const uint32_t *w_neg,
                                   uint32_t ldw_words, int8_t *w_i8,
                                   uint32_t ldw_i8)
{
    const size_t kw = bm_bitnet_k_words(k);
    if (ldw_i8 < k || ldw_words < kw) {
        return BM_ERR_ARG;
    }
    if (n == 0u || k == 0u) {
        return BM_OK;
    }
    if (w_pos == NULL || w_neg == NULL || w_i8 == NULL) {
        return BM_ERR_ARG;
    }
    size_t chk = 0;
    if (mul_overflow_size((size_t)n, (size_t)ldw_i8, &chk) ||
        mul_overflow_size((size_t)n, (size_t)ldw_words, &chk) ||
        mul_overflow_size(chk, sizeof(uint32_t), &chk)) {
        return BM_ERR_RANGE;
    }
    const uint32_t last_mask = tail_mask_for_k(k);
    const size_t full_words = k / 32u;
    const uint32_t rem = k & 31u;

    // Validate disjoint active bit-planes before mutating w_i8.
    for (uint32_t j = 0; j < n; j++) {
        const uint32_t *sp = w_pos + (size_t)j * ldw_words;
        const uint32_t *sn = w_neg + (size_t)j * ldw_words;
        for (size_t w = 0; w < full_words; w++) {
            if ((sp[w] & sn[w]) != 0u) {
                return BM_ERR_ARG;
            }
        }
        if (rem != 0u && ((sp[full_words] & sn[full_words]) & last_mask) != 0u) {
            return BM_ERR_ARG;
        }
    }

    for (uint32_t j = 0; j < n; j++) {
        const uint32_t *sp = w_pos + (size_t)j * ldw_words;
        const uint32_t *sn = w_neg + (size_t)j * ldw_words;
        int8_t *dst = w_i8 + (size_t)j * ldw_i8;
        for (size_t w = 0; w < full_words; w++) {
            const uint32_t pv = sp[w];
            const uint32_t nv = sn[w];
            for (uint32_t b = 0; b < 32u; b++) {
                dst[w * 32u + b] =
                    (int8_t)(((pv >> b) & 1u) - ((nv >> b) & 1u));
            }
        }
        if (rem != 0u) {
            const uint32_t pv = sp[full_words] & last_mask;
            const uint32_t nv = sn[full_words] & last_mask;
            const size_t base = full_words * 32u;
            for (uint32_t b = 0; b < rem; b++) {
                dst[base + b] = (int8_t)(((pv >> b) & 1u) - ((nv >> b) & 1u));
            }
        }
    }
    return BM_OK;
}

bm_status bm_bitnet_pack_a4_planes(uint32_t m, uint32_t k, const int8_t *a_i8,
                                   uint32_t lda, uint32_t *a_planes,
                                   uint32_t lda_words)
{
    const size_t kw = bm_bitnet_k_words(k);
    if (lda < k || lda_words < kw) {
        return BM_ERR_ARG;
    }
    if (m == 0u || k == 0u) {
        return BM_OK;
    }
    if (a_i8 == NULL || a_planes == NULL) {
        return BM_ERR_ARG;
    }
    size_t chk = 0;
    if (mul_overflow_size((size_t)m, (size_t)lda, &chk) ||
        mul_overflow_size((size_t)m, (size_t)lda_words, &chk) ||
        mul_overflow_size(chk, 4u * sizeof(uint32_t), &chk)) {
        return BM_ERR_RANGE;
    }
    // Validate every entry lies in [-8, +7] before writing a_planes.
    const int8x16_t vmin = vdupq_n_s8(-8);
    const int8x16_t vmax = vdupq_n_s8(7);
    for (uint32_t i = 0; i < m; i++) {
        const int8_t *row = a_i8 + (size_t)i * lda;
        uint32_t p = 0;
        uint8x16_t bad = vdupq_n_u8(0);
        for (; p + 16u <= k; p += 16u) {
            const int8x16_t v = vld1q_s8(row + p);
            bad = vorrq_u8(bad, vorrq_u8(vcltq_s8(v, vmin), vcgtq_s8(v, vmax)));
        }
        if (vmaxvq_u8(bad) != 0) {
            return BM_ERR_ARG;
        }
        for (; p < k; p++) {
            if (row[p] < -8 || row[p] > 7) {
                return BM_ERR_ARG;
            }
        }
    }

    static const uint8_t bp[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                   1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t bitpos = vld1q_u8(bp);
    const uint8x16_t b0 = vdupq_n_u8(1u);
    const uint8x16_t b1 = vdupq_n_u8(2u);
    const uint8x16_t b2 = vdupq_n_u8(4u);
    const uint8x16_t b3 = vdupq_n_u8(8u);
    const size_t full_words = k / 32u;
    const uint32_t rem = k & 31u;
    const size_t plane_stride = (size_t)m * (size_t)lda_words;

    for (uint32_t i = 0; i < m; i++) {
        const int8_t *src = a_i8 + (size_t)i * lda;
        uint32_t *d0 = a_planes + 0u * plane_stride + (size_t)i * lda_words;
        uint32_t *d1 = a_planes + 1u * plane_stride + (size_t)i * lda_words;
        uint32_t *d2 = a_planes + 2u * plane_stride + (size_t)i * lda_words;
        uint32_t *d3 = a_planes + 3u * plane_stride + (size_t)i * lda_words;
        for (size_t w = 0; w < full_words; w++) {
            const uint32x4_t res =
                slice4_32bytes(src + w * 32u, b0, b1, b2, b3, bitpos);
            d0[w] = vgetq_lane_u32(res, 0);
            d1[w] = vgetq_lane_u32(res, 1);
            d2[w] = vgetq_lane_u32(res, 2);
            d3[w] = vgetq_lane_u32(res, 3);
        }
        if (rem != 0u) {
            uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            const size_t base = full_words * 32u;
            for (uint32_t b = 0; b < rem; b++) {
                const uint32_t v = (uint32_t)(uint8_t)src[base + b];
                p0 |= ((v >> 0) & 1u) << b;
                p1 |= ((v >> 1) & 1u) << b;
                p2 |= ((v >> 2) & 1u) << b;
                p3 |= ((v >> 3) & 1u) << b;
            }
            d0[full_words] = p0;
            d1[full_words] = p1;
            d2[full_words] = p2;
            d3[full_words] = p3;
        }
    }
    return BM_OK;
}

uint32_t bm_sme_bitnet_default_threads(uint32_t m, uint32_t n, uint32_t k)
{
    if (m == 0u || n == 0u || k == 0u) {
        return 1u;
    }
    if (m <= NEON_DECODE_MAX_M) {
        const uint64_t work = (uint64_t)m * (uint64_t)n * (uint64_t)k;
        if (work < 65536ull) {
            return 1u;
        }
        const uint32_t pc = perf_core_count();
        const uint32_t max_n = (n + 15u) / 16u;
        return pc < max_n ? pc : (max_n > 0u ? max_n : 1u);
    }
    const double ops = 2.0 * (double)m * (double)n * (double)k;
    if (ops < 4.0e6) {
        return 1u;
    }
    return 2u;
}

// ============================================================================
// Normal-mode NEON decode engines (M <= 8, or fallback without SME2)
// ============================================================================

typedef struct neon_decode_job {
    uint32_t m, n, k;
    size_t lda, ldw, ldc, kw, full_words;
    uint32_t last_mask;
    int has_rem;
    const int8_t *a;
    const uint32_t *a_planes; // [m][4][kw] for A4 popcount decode
    const uint32_t *w_pos;
    const uint32_t *w_neg;
    const float *row_scales;
    float w_scale;
    int to_f32;
    int32_t *c_i32;
    float *c_f32;
    uint32_t parts;
} neon_decode_job;

static inline void store_elem(const neon_decode_job *job, size_t r, size_t col,
                              int32_t val)
{
    if (job->to_f32) {
        const float sc =
            (job->row_scales != NULL ? job->row_scales[r] : 1.0f) *
            job->w_scale;
        job->c_f32[r * job->ldc + col] = (float)val * sc;
    } else {
        job->c_i32[r * job->ldc + col] = val;
    }
}

static inline int32_t scalar_ternary_dot(const int8_t *a, const uint32_t *wp,
                                         const uint32_t *wn, size_t full_words,
                                         uint32_t rem, uint32_t last_mask)
{
    int32_t acc = 0;
    for (size_t w = 0; w < full_words; w++) {
        const uint32_t pv = wp[w];
        const uint32_t nv = wn[w];
        const int8_t *ab = a + w * 32u;
        for (uint32_t b = 0; b < 32u; b++) {
            acc += (int32_t)ab[b] *
                   ((int32_t)((pv >> b) & 1u) - (int32_t)((nv >> b) & 1u));
        }
    }
    if (rem != 0u) {
        const uint32_t pv = wp[full_words] & last_mask;
        const uint32_t nv = wn[full_words] & last_mask;
        const int8_t *ab = a + full_words * 32u;
        for (uint32_t b = 0; b < rem; b++) {
            acc += (int32_t)ab[b] *
                   ((int32_t)((pv >> b) & 1u) - (int32_t)((nv >> b) & 1u));
        }
    }
    return acc;
}

static void neon_sdot_range(const neon_decode_job *job, size_t n0, size_t n1)
{
    static const uint8_t bm[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                   1, 2, 4, 8, 16, 32, 64, 128};
    static const uint8_t ti[8][16] = {
        {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
        {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
        {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5},
        {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7},
        {8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9},
        {10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11},
        {12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13},
        {14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15},
    };
    const uint8x16_t bmask = vld1q_u8(bm);
    uint8x16_t idx[8];
    for (int i = 0; i < 8; i++) {
        idx[i] = vld1q_u8(ti[i]);
    }

    const size_t full_words = job->full_words;
    const size_t vec_words = full_words & ~(size_t)3u;
    const uint32_t rem = job->k & 31u;
    const uint32_t mask = job->last_mask;

    if (job->m == 1u) {
        const int8_t *a = job->a;
        size_t j = n0;
        for (; j + 4u <= n1; j += 4u) {
            const uint32_t *wp0 = job->w_pos + (j + 0u) * job->ldw;
            const uint32_t *wn0 = job->w_neg + (j + 0u) * job->ldw;
            const uint32_t *wp1 = job->w_pos + (j + 1u) * job->ldw;
            const uint32_t *wn1 = job->w_neg + (j + 1u) * job->ldw;
            const uint32_t *wp2 = job->w_pos + (j + 2u) * job->ldw;
            const uint32_t *wn2 = job->w_neg + (j + 2u) * job->ldw;
            const uint32_t *wp3 = job->w_pos + (j + 3u) * job->ldw;
            const uint32_t *wn3 = job->w_neg + (j + 3u) * job->ldw;
            int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
            int32x4_t acc2 = vdupq_n_s32(0), acc3 = vdupq_n_s32(0);
            for (size_t q = 0; q < vec_words; q += 4u) {
                const uint8x16_t vp0 = vld1q_u8((const uint8_t *)(wp0 + q));
                const uint8x16_t vn0 = vld1q_u8((const uint8_t *)(wn0 + q));
                const uint8x16_t vp1 = vld1q_u8((const uint8_t *)(wp1 + q));
                const uint8x16_t vn1 = vld1q_u8((const uint8_t *)(wn1 + q));
                const uint8x16_t vp2 = vld1q_u8((const uint8_t *)(wp2 + q));
                const uint8x16_t vn2 = vld1q_u8((const uint8_t *)(wn2 + q));
                const uint8x16_t vp3 = vld1q_u8((const uint8_t *)(wp3 + q));
                const uint8x16_t vn3 = vld1q_u8((const uint8_t *)(wn3 + q));
                const int8_t *ap = a + q * 32u;
                for (int b = 0; b < 8; b++) {
                    const int8x16_t av = vld1q_s8(ap + (size_t)b * 16u);
                    const uint8x16_t ib = idx[b];
                    const int8x16_t w0 = vsubq_s8(
                        vreinterpretq_s8_u8(
                            vtstq_u8(vqtbl1q_u8(vn0, ib), bmask)),
                        vreinterpretq_s8_u8(
                            vtstq_u8(vqtbl1q_u8(vp0, ib), bmask)));
                    const int8x16_t w1 = vsubq_s8(
                        vreinterpretq_s8_u8(
                            vtstq_u8(vqtbl1q_u8(vn1, ib), bmask)),
                        vreinterpretq_s8_u8(
                            vtstq_u8(vqtbl1q_u8(vp1, ib), bmask)));
                    const int8x16_t w2 = vsubq_s8(
                        vreinterpretq_s8_u8(
                            vtstq_u8(vqtbl1q_u8(vn2, ib), bmask)),
                        vreinterpretq_s8_u8(
                            vtstq_u8(vqtbl1q_u8(vp2, ib), bmask)));
                    const int8x16_t w3 = vsubq_s8(
                        vreinterpretq_s8_u8(
                            vtstq_u8(vqtbl1q_u8(vn3, ib), bmask)),
                        vreinterpretq_s8_u8(
                            vtstq_u8(vqtbl1q_u8(vp3, ib), bmask)));
                    acc0 = vdotq_s32(acc0, av, w0);
                    acc1 = vdotq_s32(acc1, av, w1);
                    acc2 = vdotq_s32(acc2, av, w2);
                    acc3 = vdotq_s32(acc3, av, w3);
                }
            }
            int32_t s0 = vaddvq_s32(acc0), s1 = vaddvq_s32(acc1);
            int32_t s2 = vaddvq_s32(acc2), s3 = vaddvq_s32(acc3);
            if (vec_words < full_words || rem != 0u) {
                s0 += scalar_ternary_dot(a + vec_words * 32u, wp0 + vec_words,
                                         wn0 + vec_words,
                                         full_words - vec_words, rem, mask);
                s1 += scalar_ternary_dot(a + vec_words * 32u, wp1 + vec_words,
                                         wn1 + vec_words,
                                         full_words - vec_words, rem, mask);
                s2 += scalar_ternary_dot(a + vec_words * 32u, wp2 + vec_words,
                                         wn2 + vec_words,
                                         full_words - vec_words, rem, mask);
                s3 += scalar_ternary_dot(a + vec_words * 32u, wp3 + vec_words,
                                         wn3 + vec_words,
                                         full_words - vec_words, rem, mask);
            }
            store_elem(job, 0u, j + 0u, s0);
            store_elem(job, 0u, j + 1u, s1);
            store_elem(job, 0u, j + 2u, s2);
            store_elem(job, 0u, j + 3u, s3);
        }
        for (; j < n1; j++) {
            const uint32_t *wp = job->w_pos + j * job->ldw;
            const uint32_t *wn = job->w_neg + j * job->ldw;
            int32x4_t acc = vdupq_n_s32(0);
            for (size_t q = 0; q < vec_words; q += 4u) {
                const uint8x16_t vp = vld1q_u8((const uint8_t *)(wp + q));
                const uint8x16_t vn = vld1q_u8((const uint8_t *)(wn + q));
                const int8_t *ap = a + q * 32u;
                for (int b = 0; b < 8; b++) {
                    const int8x16_t av = vld1q_s8(ap + (size_t)b * 16u);
                    const int8x16_t wv = vsubq_s8(
                        vreinterpretq_s8_u8(
                            vtstq_u8(vqtbl1q_u8(vn, idx[b]), bmask)),
                        vreinterpretq_s8_u8(
                            vtstq_u8(vqtbl1q_u8(vp, idx[b]), bmask)));
                    acc = vdotq_s32(acc, av, wv);
                }
            }
            int32_t s = vaddvq_s32(acc);
            if (vec_words < full_words || rem != 0u) {
                s += scalar_ternary_dot(a + vec_words * 32u, wp + vec_words,
                                        wn + vec_words, full_words - vec_words,
                                        rem, mask);
            }
            store_elem(job, 0u, j, s);
        }
        return;
    }

    // Batched M >= 2: unpack W once and dot up to 8 rows of A in registers.
    for (uint32_t m0 = 0; m0 < job->m; m0 += NEON_DECODE_MAX_M) {
        const uint32_t mb = job->m - m0 < NEON_DECODE_MAX_M
                                ? job->m - m0
                                : NEON_DECODE_MAX_M;
        for (size_t j = n0; j < n1; j++) {
            const uint32_t *wp = job->w_pos + j * job->ldw;
            const uint32_t *wn = job->w_neg + j * job->ldw;
            int32x4_t acc[NEON_DECODE_MAX_M];
            for (uint32_t r = 0; r < mb; r++) {
                acc[r] = vdupq_n_s32(0);
            }
            for (size_t q = 0; q < vec_words; q += 4u) {
                const uint8x16_t vp = vld1q_u8((const uint8_t *)(wp + q));
                const uint8x16_t vn = vld1q_u8((const uint8_t *)(wn + q));
                for (int b = 0; b < 8; b++) {
                    const int8x16_t wv = vsubq_s8(
                        vreinterpretq_s8_u8(
                            vtstq_u8(vqtbl1q_u8(vn, idx[b]), bmask)),
                        vreinterpretq_s8_u8(
                            vtstq_u8(vqtbl1q_u8(vp, idx[b]), bmask)));
                    const size_t koff = q * 32u + (size_t)b * 16u;
                    for (uint32_t r = 0; r < mb; r++) {
                        const int8x16_t av =
                            vld1q_s8(job->a + (size_t)(m0 + r) * job->lda +
                                     koff);
                        acc[r] = vdotq_s32(acc[r], av, wv);
                    }
                }
            }
            for (uint32_t r = 0; r < mb; r++) {
                int32_t s = vaddvq_s32(acc[r]);
                if (vec_words < full_words || rem != 0u) {
                    s += scalar_ternary_dot(
                        job->a + (size_t)(m0 + r) * job->lda + vec_words * 32u,
                        wp + vec_words, wn + vec_words, full_words - vec_words,
                        rem, mask);
                }
                store_elem(job, m0 + r, j, s);
            }
        }
    }
}

static void neon_sdot_part(void *ctx, uint32_t index)
{
    const neon_decode_job *job = ctx;
    const size_t n4 = (job->n + 3u) / 4u;
    const size_t n0 = ((size_t)index * n4 / job->parts) * 4u;
    size_t n1 = ((size_t)(index + 1u) * n4 / job->parts) * 4u;
    if (n1 > job->n) {
        n1 = job->n;
    }
    if (n0 < n1) {
        neon_sdot_range(job, n0, n1);
    }
}

static void neon_pop4_range(const neon_decode_job *job, size_t n0, size_t n1)
{
    const size_t kw = job->kw;
    const size_t full_words = job->full_words;
    const size_t full_bytes = full_words * 4u;
    const size_t vec_bytes = full_bytes & ~(size_t)31u;
    const uint32_t mask = job->last_mask;
    const int has_rem = job->has_rem;

    if (job->m == 1u) {
        const uint32_t *ap0 = job->a_planes + 0u * kw;
        const uint32_t *ap1 = job->a_planes + 1u * kw;
        const uint32_t *ap2 = job->a_planes + 2u * kw;
        const uint32_t *ap3 = job->a_planes + 3u * kw;
        const uint8_t *a0b = (const uint8_t *)ap0;
        const uint8_t *a1b = (const uint8_t *)ap1;
        const uint8_t *a2b = (const uint8_t *)ap2;
        const uint8_t *a3b = (const uint8_t *)ap3;
        for (size_t j = n0; j < n1; j++) {
            const uint32_t *wp = job->w_pos + j * job->ldw;
            const uint32_t *wn = job->w_neg + j * job->ldw;
            const uint8_t *pb = (const uint8_t *)wp;
            const uint8_t *nb = (const uint8_t *)wn;
            uint32x4_t sp0 = vdupq_n_u32(0), sn0 = vdupq_n_u32(0);
            uint32x4_t sp1 = vdupq_n_u32(0), sn1 = vdupq_n_u32(0);
            uint32x4_t sp2 = vdupq_n_u32(0), sn2 = vdupq_n_u32(0);
            uint32x4_t sp3 = vdupq_n_u32(0), sn3 = vdupq_n_u32(0);
            for (size_t off = 0; off < vec_bytes; off += 32u) {
                const uint8x16_t p0 = vld1q_u8(pb + off);
                const uint8x16_t p1 = vld1q_u8(pb + off + 16u);
                const uint8x16_t n0v = vld1q_u8(nb + off);
                const uint8x16_t n1v = vld1q_u8(nb + off + 16u);
                uint8x16_t x0 = vld1q_u8(a0b + off);
                uint8x16_t x1 = vld1q_u8(a0b + off + 16u);
                sp0 = vpadalq_u16(
                    sp0, vpaddlq_u8(vaddq_u8(vcntq_u8(vandq_u8(x0, p0)),
                                             vcntq_u8(vandq_u8(x1, p1)))));
                sn0 = vpadalq_u16(
                    sn0, vpaddlq_u8(vaddq_u8(vcntq_u8(vandq_u8(x0, n0v)),
                                             vcntq_u8(vandq_u8(x1, n1v)))));
                x0 = vld1q_u8(a1b + off);
                x1 = vld1q_u8(a1b + off + 16u);
                sp1 = vpadalq_u16(
                    sp1, vpaddlq_u8(vaddq_u8(vcntq_u8(vandq_u8(x0, p0)),
                                             vcntq_u8(vandq_u8(x1, p1)))));
                sn1 = vpadalq_u16(
                    sn1, vpaddlq_u8(vaddq_u8(vcntq_u8(vandq_u8(x0, n0v)),
                                             vcntq_u8(vandq_u8(x1, n1v)))));
                x0 = vld1q_u8(a2b + off);
                x1 = vld1q_u8(a2b + off + 16u);
                sp2 = vpadalq_u16(
                    sp2, vpaddlq_u8(vaddq_u8(vcntq_u8(vandq_u8(x0, p0)),
                                             vcntq_u8(vandq_u8(x1, p1)))));
                sn2 = vpadalq_u16(
                    sn2, vpaddlq_u8(vaddq_u8(vcntq_u8(vandq_u8(x0, n0v)),
                                             vcntq_u8(vandq_u8(x1, n1v)))));
                x0 = vld1q_u8(a3b + off);
                x1 = vld1q_u8(a3b + off + 16u);
                sp3 = vpadalq_u16(
                    sp3, vpaddlq_u8(vaddq_u8(vcntq_u8(vandq_u8(x0, p0)),
                                             vcntq_u8(vandq_u8(x1, p1)))));
                sn3 = vpadalq_u16(
                    sn3, vpaddlq_u8(vaddq_u8(vcntq_u8(vandq_u8(x0, n0v)),
                                             vcntq_u8(vandq_u8(x1, n1v)))));
            }
            int32_t d0 = (int32_t)vaddvq_u32(sp0) - (int32_t)vaddvq_u32(sn0);
            int32_t d1 = (int32_t)vaddvq_u32(sp1) - (int32_t)vaddvq_u32(sn1);
            int32_t d2 = (int32_t)vaddvq_u32(sp2) - (int32_t)vaddvq_u32(sn2);
            int32_t d3 = (int32_t)vaddvq_u32(sp3) - (int32_t)vaddvq_u32(sn3);
            for (size_t w = vec_bytes / 4u; w < full_words; w++) {
                const uint32_t pv = wp[w], nv = wn[w];
                d0 += __builtin_popcount(ap0[w] & pv) -
                      __builtin_popcount(ap0[w] & nv);
                d1 += __builtin_popcount(ap1[w] & pv) -
                      __builtin_popcount(ap1[w] & nv);
                d2 += __builtin_popcount(ap2[w] & pv) -
                      __builtin_popcount(ap2[w] & nv);
                d3 += __builtin_popcount(ap3[w] & pv) -
                      __builtin_popcount(ap3[w] & nv);
            }
            if (has_rem) {
                const uint32_t pv = wp[full_words] & mask;
                const uint32_t nv = wn[full_words] & mask;
                d0 += __builtin_popcount(ap0[full_words] & pv) -
                      __builtin_popcount(ap0[full_words] & nv);
                d1 += __builtin_popcount(ap1[full_words] & pv) -
                      __builtin_popcount(ap1[full_words] & nv);
                d2 += __builtin_popcount(ap2[full_words] & pv) -
                      __builtin_popcount(ap2[full_words] & nv);
                d3 += __builtin_popcount(ap3[full_words] & pv) -
                      __builtin_popcount(ap3[full_words] & nv);
            }
            store_elem(job, 0u, j,
                       (int32_t)((uint32_t)d0 + ((uint32_t)d1 << 1) +
                                 ((uint32_t)d2 << 2) - ((uint32_t)d3 << 3)));
        }
        return;
    }

    // Batched M >= 2: read W once per row and accumulate all m rows.
    const size_t row_stride = 4u * kw;
    for (size_t j = n0; j < n1; j++) {
        const uint32_t *wp = job->w_pos + j * job->ldw;
        const uint32_t *wn = job->w_neg + j * job->ldw;
        const uint8_t *pb = (const uint8_t *)wp;
        const uint8_t *nb = (const uint8_t *)wn;
        for (uint32_t m0 = 0; m0 < job->m; m0 += 4u) {
            const uint32_t mb = job->m - m0 < 4u ? job->m - m0 : 4u;
            uint32x4_t sp[4][4], sn[4][4];
            for (uint32_t r = 0; r < mb; r++) {
                for (int b = 0; b < 4; b++) {
                    sp[r][b] = vdupq_n_u32(0);
                    sn[r][b] = vdupq_n_u32(0);
                }
            }
            for (size_t off = 0; off < vec_bytes; off += 32u) {
                const uint8x16_t p0 = vld1q_u8(pb + off);
                const uint8x16_t p1 = vld1q_u8(pb + off + 16u);
                const uint8x16_t n0v = vld1q_u8(nb + off);
                const uint8x16_t n1v = vld1q_u8(nb + off + 16u);
                for (uint32_t r = 0; r < mb; r++) {
                    const uint32_t *base = job->a_planes + (m0 + r) * row_stride;
                    for (int b = 0; b < 4; b++) {
                        const uint8_t *ab =
                            (const uint8_t *)(base + (size_t)b * kw);
                        const uint8x16_t x0 = vld1q_u8(ab + off);
                        const uint8x16_t x1 = vld1q_u8(ab + off + 16u);
                        sp[r][b] = vpadalq_u16(
                            sp[r][b],
                            vpaddlq_u8(vaddq_u8(vcntq_u8(vandq_u8(x0, p0)),
                                                vcntq_u8(vandq_u8(x1, p1)))));
                        sn[r][b] = vpadalq_u16(
                            sn[r][b],
                            vpaddlq_u8(vaddq_u8(vcntq_u8(vandq_u8(x0, n0v)),
                                                vcntq_u8(vandq_u8(x1, n1v)))));
                    }
                }
            }
            for (uint32_t r = 0; r < mb; r++) {
                const uint32_t *base = job->a_planes + (m0 + r) * row_stride;
                int32_t d[4];
                for (int b = 0; b < 4; b++) {
                    d[b] = (int32_t)vaddvq_u32(sp[r][b]) -
                           (int32_t)vaddvq_u32(sn[r][b]);
                    const uint32_t *ap = base + (size_t)b * kw;
                    for (size_t w = vec_bytes / 4u; w < full_words; w++) {
                        d[b] += __builtin_popcount(ap[w] & wp[w]) -
                                __builtin_popcount(ap[w] & wn[w]);
                    }
                    if (has_rem) {
                        const uint32_t pv = wp[full_words] & mask;
                        const uint32_t nv = wn[full_words] & mask;
                        d[b] += __builtin_popcount(ap[full_words] & pv) -
                                __builtin_popcount(ap[full_words] & nv);
                    }
                }
                store_elem(job, m0 + r, j,
                           (int32_t)((uint32_t)d[0] + ((uint32_t)d[1] << 1) +
                                     ((uint32_t)d[2] << 2) -
                                     ((uint32_t)d[3] << 3)));
            }
        }
    }
}

static void neon_pop4_part(void *ctx, uint32_t index)
{
    const neon_decode_job *job = ctx;
    const size_t n0 = (size_t)job->n * index / job->parts;
    const size_t n1 = (size_t)job->n * (index + 1u) / job->parts;
    if (n0 < n1) {
        neon_pop4_range(job, n0, n1);
    }
}

static void slice_a4_row_packed(const int8_t *a, size_t lda, uint32_t m,
                                uint32_t k, uint32_t *out)
{
    static const uint8_t bp[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                   1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t bitpos = vld1q_u8(bp);
    const uint8x16_t b0 = vdupq_n_u8(1u);
    const uint8x16_t b1 = vdupq_n_u8(2u);
    const uint8x16_t b2 = vdupq_n_u8(4u);
    const uint8x16_t b3 = vdupq_n_u8(8u);
    const size_t kw = bm_bitnet_k_words(k);
    const size_t full = k / 32u;
    const uint32_t rem = k & 31u;
    for (uint32_t i = 0; i < m; i++) {
        const int8_t *src = a + (size_t)i * lda;
        uint32_t *d0 = out + ((size_t)i * 4u + 0u) * kw;
        uint32_t *d1 = out + ((size_t)i * 4u + 1u) * kw;
        uint32_t *d2 = out + ((size_t)i * 4u + 2u) * kw;
        uint32_t *d3 = out + ((size_t)i * 4u + 3u) * kw;
        for (size_t w = 0; w < full; w++) {
            const uint32x4_t res =
                slice4_32bytes(src + w * 32u, b0, b1, b2, b3, bitpos);
            d0[w] = vgetq_lane_u32(res, 0);
            d1[w] = vgetq_lane_u32(res, 1);
            d2[w] = vgetq_lane_u32(res, 2);
            d3[w] = vgetq_lane_u32(res, 3);
        }
        if (rem != 0u) {
            uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            const size_t base = full * 32u;
            for (uint32_t b = 0; b < rem; b++) {
                const uint32_t v = (uint32_t)(uint8_t)src[base + b];
                p0 |= ((v >> 0) & 1u) << b;
                p1 |= ((v >> 1) & 1u) << b;
                p2 |= ((v >> 2) & 1u) << b;
                p3 |= ((v >> 3) & 1u) << b;
            }
            d0[full] = p0;
            d1[full] = p1;
            d2[full] = p2;
            d3[full] = p3;
        }
    }
}

// ============================================================================
// Common NEON transpose + w_sum computation
// ============================================================================

static inline void neon_trn4x4_u32_store(uint32x4_t r0, uint32x4_t r1,
                                         uint32x4_t r2, uint32x4_t r3,
                                         uint32_t *out, size_t stride, size_t g)
{
    const uint32x4_t t0 = vtrn1q_u32(r0, r1);
    const uint32x4_t t1 = vtrn2q_u32(r0, r1);
    const uint32x4_t t2 = vtrn1q_u32(r2, r3);
    const uint32x4_t t3 = vtrn2q_u32(r2, r3);
    const uint32x4_t c0 = vreinterpretq_u32_u64(
        vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    const uint32x4_t c1 = vreinterpretq_u32_u64(
        vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    const uint32x4_t c2 = vreinterpretq_u32_u64(
        vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    const uint32x4_t c3 = vreinterpretq_u32_u64(
        vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    vst1q_u32(out + 0u * stride + g, c0);
    vst1q_u32(out + 1u * stride + g, c1);
    vst1q_u32(out + 2u * stride + g, c2);
    vst1q_u32(out + 3u * stride + g, c3);
}

typedef struct wsum_job {
    const uint32_t *w_pos;
    const uint32_t *w_neg;
    size_t ldw, n, full_words;
    int has_rem;
    uint32_t last_mask;
    int32_t *w_sum;
    uint32_t parts;
} wsum_job;

static void compute_wsum_part(void *ctx, uint32_t idx)
{
    const wsum_job *job = ctx;
    const size_t n0 = job->n * idx / job->parts;
    const size_t n1 = job->n * (idx + 1u) / job->parts;
    const size_t full_bytes = job->full_words * 4u;
    const size_t vec_bytes = full_bytes & ~(size_t)63u;
    for (size_t j = n0; j < n1; j++) {
        const uint32_t *wp = job->w_pos + j * job->ldw;
        const uint32_t *wn = job->w_neg + j * job->ldw;
        const uint8_t *pb = (const uint8_t *)wp;
        const uint8_t *nb = (const uint8_t *)wn;
        uint32x4_t sp = vdupq_n_u32(0), sn = vdupq_n_u32(0);
        for (size_t off = 0; off < vec_bytes; off += 64u) {
            const uint8x16_t cp = vaddq_u8(
                vaddq_u8(vcntq_u8(vld1q_u8(pb + off)),
                         vcntq_u8(vld1q_u8(pb + off + 16u))),
                vaddq_u8(vcntq_u8(vld1q_u8(pb + off + 32u)),
                         vcntq_u8(vld1q_u8(pb + off + 48u))));
            const uint8x16_t cn = vaddq_u8(
                vaddq_u8(vcntq_u8(vld1q_u8(nb + off)),
                         vcntq_u8(vld1q_u8(nb + off + 16u))),
                vaddq_u8(vcntq_u8(vld1q_u8(nb + off + 32u)),
                         vcntq_u8(vld1q_u8(nb + off + 48u))));
            sp = vpadalq_u16(sp, vpaddlq_u8(cp));
            sn = vpadalq_u16(sn, vpaddlq_u8(cn));
        }
        int32_t sum = (int32_t)vaddvq_u32(sp) - (int32_t)vaddvq_u32(sn);
        for (size_t w = vec_bytes / 4u; w < job->full_words; w++) {
            sum += __builtin_popcount(wp[w]) - __builtin_popcount(wn[w]);
        }
        if (job->has_rem) {
            sum += __builtin_popcount(wp[job->full_words] & job->last_mask) -
                   __builtin_popcount(wn[job->full_words] & job->last_mask);
        }
        job->w_sum[j] = sum;
    }
}

static void compute_wsum(const uint32_t *w_pos, const uint32_t *w_neg,
                         size_t ldw, uint32_t n, uint32_t k, int32_t *w_sum,
                         uint32_t max_threads)
{
    uint32_t parts = max_threads;
    if (parts == 0u) {
        parts = (uint64_t)n * k >= 262144ull ? perf_core_count() : 1u;
    }
    if (parts > n) {
        parts = n;
    }
    if (parts < 1u) {
        parts = 1u;
    }
    wsum_job job = {
        .w_pos = w_pos,
        .w_neg = w_neg,
        .ldw = ldw,
        .n = n,
        .full_words = k / 32u,
        .has_rem = (k & 31u) != 0u,
        .last_mask = tail_mask_for_k(k),
        .w_sum = w_sum,
        .parts = parts,
    };
    bm_sme_pool_run(compute_wsum_part, &job, parts);
}

// ============================================================================
// W1.58A4 4-Tile-in-ZA SME2 BMOPA/BMOPS Engine
//
// Packed A block (16 rows x kw words x 4 planes): [kw][4][16] uint32_t (64 u32/word).
// Packed W block (16 cols x kw words x 2 planes): [kw][2][16] uint32_t (32 u32/word).
// ============================================================================

static void pack_a4_block_neon(const int8_t *a, size_t lda, uint32_t rows,
                               size_t p0_words, size_t kw, uint32_t k_total,
                               uint32_t *out)
{
    static const uint8_t bp[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                   1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t bitpos = vld1q_u8(bp);
    const uint8x16_t b0 = vdupq_n_u8(1u);
    const uint8x16_t b1 = vdupq_n_u8(2u);
    const uint8x16_t b2 = vdupq_n_u8(4u);
    const uint8x16_t b3 = vdupq_n_u8(8u);

    const size_t k_base = p0_words * 32u;
    const size_t k_rem_total = k_total > k_base ? (size_t)k_total - k_base : 0u;
    const size_t full_w = k_rem_total / 32u < kw ? k_rem_total / 32u : kw;
    const uint32_t tail_bits =
        (full_w < kw && k_rem_total > full_w * 32u)
            ? (uint32_t)(k_rem_total - full_w * 32u)
            : 0u;

    for (size_t q = 0; q < full_w; q++) {
        uint32_t *dq = out + q * 64u;
        const size_t koff = k_base + q * 32u;
        uint32_t g = 0;
        for (; g + 4u <= rows; g += 4u) {
            const uint32x4_t x0 =
                slice4_32bytes(a + (size_t)(g + 0u) * lda + koff, b0, b1, b2,
                               b3, bitpos);
            const uint32x4_t x1 =
                slice4_32bytes(a + (size_t)(g + 1u) * lda + koff, b0, b1, b2,
                               b3, bitpos);
            const uint32x4_t x2 =
                slice4_32bytes(a + (size_t)(g + 2u) * lda + koff, b0, b1, b2,
                               b3, bitpos);
            const uint32x4_t x3 =
                slice4_32bytes(a + (size_t)(g + 3u) * lda + koff, b0, b1, b2,
                               b3, bitpos);
            neon_trn4x4_u32_store(x0, x1, x2, x3, dq, TILE, g);
        }
        for (uint32_t r = g; r < rows; r++) {
            const uint32x4_t x =
                slice4_32bytes(a + (size_t)r * lda + koff, b0, b1, b2, b3,
                               bitpos);
            dq[0u * TILE + r] = vgetq_lane_u32(x, 0);
            dq[1u * TILE + r] = vgetq_lane_u32(x, 1);
            dq[2u * TILE + r] = vgetq_lane_u32(x, 2);
            dq[3u * TILE + r] = vgetq_lane_u32(x, 3);
        }
        if (rows < TILE) {
            for (uint32_t p = 0; p < 4u; p++) {
                memset(dq + p * TILE + rows, 0,
                       (TILE - rows) * sizeof(uint32_t));
            }
        }
    }
    if (tail_bits != 0u) {
        uint32_t *dq = out + full_w * 64u;
        memset(dq, 0, 64u * sizeof(uint32_t));
        const size_t koff = k_base + full_w * 32u;
        for (uint32_t r = 0; r < rows; r++) {
            const int8_t *src = a + (size_t)r * lda + koff;
            uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            for (uint32_t b = 0; b < tail_bits; b++) {
                const uint32_t v = (uint32_t)(uint8_t)src[b];
                p0 |= ((v >> 0) & 1u) << b;
                p1 |= ((v >> 1) & 1u) << b;
                p2 |= ((v >> 2) & 1u) << b;
                p3 |= ((v >> 3) & 1u) << b;
            }
            dq[0u * TILE + r] = p0;
            dq[1u * TILE + r] = p1;
            dq[2u * TILE + r] = p2;
            dq[3u * TILE + r] = p3;
        }
    }
}

static void pack_w2_block_neon(const uint32_t *w_pos, const uint32_t *w_neg,
                               size_t ldw, uint32_t cols, size_t p0_words,
                               size_t kw, int mask_last, uint32_t last_mask,
                               uint32_t *out)
{
    const size_t kw_full = mask_last ? kw - 1u : kw;
    const uint32_t *bp = w_pos + p0_words;
    const uint32_t *bn = w_neg + p0_words;
    size_t q = 0;
    if (cols == TILE) {
        for (; q + 4u <= kw_full; q += 4u) {
            uint32_t *dst = out + q * 32u;
            for (uint32_t g = 0; g < TILE; g += 4u) {
                neon_trn4x4_u32_store(
                    vld1q_u32(bp + (size_t)(g + 0u) * ldw + q),
                    vld1q_u32(bp + (size_t)(g + 1u) * ldw + q),
                    vld1q_u32(bp + (size_t)(g + 2u) * ldw + q),
                    vld1q_u32(bp + (size_t)(g + 3u) * ldw + q), dst, 32u, g);
                neon_trn4x4_u32_store(
                    vld1q_u32(bn + (size_t)(g + 0u) * ldw + q),
                    vld1q_u32(bn + (size_t)(g + 1u) * ldw + q),
                    vld1q_u32(bn + (size_t)(g + 2u) * ldw + q),
                    vld1q_u32(bn + (size_t)(g + 3u) * ldw + q), dst + TILE, 32u,
                    g);
            }
        }
        for (; q < kw_full; q++) {
            uint32_t *dst = out + q * 32u;
            for (uint32_t c = 0; c < TILE; c++) {
                dst[c] = bp[(size_t)c * ldw + q];
                dst[TILE + c] = bn[(size_t)c * ldw + q];
            }
        }
    } else {
        for (; q + 4u <= kw_full; q += 4u) {
            uint32_t *dst = out + q * 32u;
            uint32_t g = 0;
            for (; g + 4u <= cols; g += 4u) {
                neon_trn4x4_u32_store(
                    vld1q_u32(bp + (size_t)(g + 0u) * ldw + q),
                    vld1q_u32(bp + (size_t)(g + 1u) * ldw + q),
                    vld1q_u32(bp + (size_t)(g + 2u) * ldw + q),
                    vld1q_u32(bp + (size_t)(g + 3u) * ldw + q), dst, 32u, g);
                neon_trn4x4_u32_store(
                    vld1q_u32(bn + (size_t)(g + 0u) * ldw + q),
                    vld1q_u32(bn + (size_t)(g + 1u) * ldw + q),
                    vld1q_u32(bn + (size_t)(g + 2u) * ldw + q),
                    vld1q_u32(bn + (size_t)(g + 3u) * ldw + q), dst + TILE, 32u,
                    g);
            }
            for (size_t u = 0; u < 4u; u++) {
                uint32_t *du = dst + u * 32u;
                for (uint32_t c = g; c < cols; c++) {
                    du[c] = bp[(size_t)c * ldw + q + u];
                    du[TILE + c] = bn[(size_t)c * ldw + q + u];
                }
                memset(du + cols, 0, (TILE - cols) * sizeof(uint32_t));
                memset(du + TILE + cols, 0, (TILE - cols) * sizeof(uint32_t));
            }
        }
        for (; q < kw_full; q++) {
            uint32_t *dst = out + q * 32u;
            for (uint32_t c = 0; c < cols; c++) {
                dst[c] = bp[(size_t)c * ldw + q];
                dst[TILE + c] = bn[(size_t)c * ldw + q];
            }
            memset(dst + cols, 0, (TILE - cols) * sizeof(uint32_t));
            memset(dst + TILE + cols, 0, (TILE - cols) * sizeof(uint32_t));
        }
    }
    if (mask_last) {
        uint32_t *dst = out + (kw - 1u) * 32u;
        const size_t w = kw - 1u;
        for (uint32_t c = 0; c < cols; c++) {
            dst[c] = bp[(size_t)c * ldw + w] & last_mask;
            dst[TILE + c] = bn[(size_t)c * ldw + w] & last_mask;
        }
        if (cols < TILE) {
            memset(dst + cols, 0, (TILE - cols) * sizeof(uint32_t));
            memset(dst + TILE + cols, 0, (TILE - cols) * sizeof(uint32_t));
        }
    }
}

static void pack_w2_strip_neon(const uint32_t *w_pos, const uint32_t *w_neg,
                               size_t ldw, size_t j0, size_t nc,
                               size_t p0_words, size_t kw, int mask_last,
                               uint32_t last_mask, uint32_t *out)
{
    for (size_t c = 0; c < nc; c += TILE) {
        const uint32_t cols = (uint32_t)(nc - c < TILE ? nc - c : TILE);
        pack_w2_block_neon(w_pos + (j0 + c) * ldw, w_neg + (j0 + c) * ldw, ldw,
                           cols, p0_words, kw, mask_last, last_mask,
                           out + (c / TILE) * kw * 32u);
    }
}

#define A4_BMOPA_STEP(a_v, w_v)                                                \
    do {                                                                       \
        const svuint32_t wp_ = svget2((w_v), 0);                               \
        const svuint32_t wn_ = svget2((w_v), 1);                               \
        svbmopa_za32_u32_m(0, all, all, svget4((a_v), 0), wp_);                \
        svbmopa_za32_u32_m(1, all, all, svget4((a_v), 1), wp_);                \
        svbmopa_za32_u32_m(2, all, all, svget4((a_v), 2), wp_);                \
        svbmopa_za32_u32_m(3, all, all, svget4((a_v), 3), wp_);                \
        svbmops_za32_u32_m(0, all, all, svget4((a_v), 0), wn_);                \
        svbmops_za32_u32_m(1, all, all, svget4((a_v), 1), wn_);                \
        svbmops_za32_u32_m(2, all, all, svget4((a_v), 2), wn_);                \
        svbmops_za32_u32_m(3, all, all, svget4((a_v), 3), wn_);                \
    } while (0)

// Runs a batch of 16-row packed A blocks across one or more packed W strips
// [0, num_strips) inside a SINGLE streaming entry so smstart/smstop overhead
// is amortized across the entire macro-block. Each strip keeps its W blocks
// <= 128 KiB (L1D-resident across all rows of the macro-block). For single-
// pass full-width strips with large ldc, drains raw int32 tiles into a 4 KiB
// L1 staging buffer and fuses float32 row scaling into contiguous streaming
// cache-line stores.
__arm_locally_streaming __arm_new("za")
static void a4_compute_strips(
    const uint32_t *ap_base, const uint32_t *wp_base, size_t w_strip_words,
    size_t num_strips, size_t strip_cols, size_t n_rem, const int32_t *wsum_base,
    int32_t *c_acc_base, size_t ldc_acc, int32_t *c_i32_base,
    float *c_f32_base, size_t ldc_out, const float *row_scales, float w_scale,
    uint32_t total_rows, size_t kw, int to_f32, int load_acc, int final_pass,
    int stream_c)
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    const svint32_t none = svundef_s32();
    int32_t stage[TILE * A4_STAGE_MAX_COLS] __attribute__((aligned(128)));

    size_t s = 0;
    do {
        const size_t j_off = s * strip_cols;
        const size_t nc =
            n_rem - j_off < strip_cols ? n_rem - j_off : strip_cols;
        const uint32_t *wp_strip = wp_base + s * w_strip_words;
        const int32_t *wsum = wsum_base + j_off;
        int32_t *c_acc = c_acc_base != NULL ? c_acc_base + j_off : NULL;
        int32_t *c_i32 = c_i32_base != NULL ? c_i32_base + j_off : NULL;
        float *c_f32 = c_f32_base != NULL ? c_f32_base + j_off : NULL;
        const int use_stage = !load_acc && final_pass &&
                              nc <= A4_STAGE_MAX_COLS && (nc & 15u) == 0u &&
                              ldc_out >= 512u;

        uint32_t r0 = 0;
        do {
            const uint32_t rows =
                total_rows - r0 < TILE ? total_rows - r0 : TILE;
            const uint32_t *ai = ap_base + (size_t)(r0 / TILE) * kw * 64u;
            const int full_r = (rows == TILE);

            size_t j = 0;
            do {
                const uint32_t *wj = wp_strip + (j / TILE) * kw * 32u;
                const svbool_t col_pred = svwhilelt_b32_u64(j, nc);

                svzero_za();
                size_t q = 0;
                if (kw >= 2u) {
                    svuint32x4_t a0 = svld1_u32_x4(full, ai);
                    svuint32x2_t w0 = svld1_u32_x2(full, wj);
                    for (; q + 2u < kw; q += 2u) {
                        const svuint32x4_t a1 =
                            svld1_u32_x4(full, ai + (q + 1u) * 64u);
                        const svuint32x2_t w1 =
                            svld1_u32_x2(full, wj + (q + 1u) * 32u);
                        A4_BMOPA_STEP(a0, w0);
                        a0 = svld1_u32_x4(full, ai + (q + 2u) * 64u);
                        w0 = svld1_u32_x2(full, wj + (q + 2u) * 32u);
                        A4_BMOPA_STEP(a1, w1);
                    }
                    if (q + 2u == kw) {
                        const svuint32x4_t a1 =
                            svld1_u32_x4(full, ai + (q + 1u) * 64u);
                        const svuint32x2_t w1 =
                            svld1_u32_x2(full, wj + (q + 1u) * 32u);
                        A4_BMOPA_STEP(a0, w0);
                        A4_BMOPA_STEP(a1, w1);
                        q += 2u;
                    } else {
                        A4_BMOPA_STEP(a0, w0);
                        q += 1u;
                    }
                }
                for (; q < kw; q++) {
                    const svuint32x4_t a0 = svld1_u32_x4(full, ai + q * 64u);
                    const svuint32x2_t w0 = svld1_u32_x2(full, wj + q * 32u);
                    A4_BMOPA_STEP(a0, w0);
                }

                if (use_stage && full_r) {
                    const svint32_t vs = svld1_s32(all, wsum + j);
                    for (uint32_t r = 0; r < TILE; r += 2u) {
                        const svint32_t d0 =
                            svread_hor_za32_s32_m(none, all, 0, r + 0u);
                        const svint32_t d1 =
                            svread_hor_za32_s32_m(none, all, 1, r + 0u);
                        const svint32_t d2 =
                            svread_hor_za32_s32_m(none, all, 2, r + 0u);
                        const svint32_t d3 =
                            svread_hor_za32_s32_m(none, all, 3, r + 0u);
                        const svint32_t e0 =
                            svread_hor_za32_s32_m(none, all, 0, r + 1u);
                        const svint32_t e1 =
                            svread_hor_za32_s32_m(none, all, 1, r + 1u);
                        const svint32_t e2 =
                            svread_hor_za32_s32_m(none, all, 2, r + 1u);
                        const svint32_t e3 =
                            svread_hor_za32_s32_m(none, all, 3, r + 1u);
                        const svint32_t a01 = svadd_s32_x(
                            all, svsub_s32_x(all, d0, vs),
                            svlsl_n_s32_x(all, d1, 1));
                        const svint32_t a23 = svsub_s32_x(
                            all, svlsl_n_s32_x(all, d2, 2),
                            svlsl_n_s32_x(all, d3, 3));
                        const svint32_t s0 =
                            svasr_n_s32_x(all, svadd_s32_x(all, a01, a23), 1);
                        const svint32_t b01 = svadd_s32_x(
                            all, svsub_s32_x(all, e0, vs),
                            svlsl_n_s32_x(all, e1, 1));
                        const svint32_t b23 = svsub_s32_x(
                            all, svlsl_n_s32_x(all, e2, 2),
                            svlsl_n_s32_x(all, e3, 3));
                        const svint32_t s1 =
                            svasr_n_s32_x(all, svadd_s32_x(all, b01, b23), 1);
                        svst1_s32(all,
                                  stage + (size_t)(r + 0u) * A4_STAGE_MAX_COLS +
                                      j,
                                  s0);
                        svst1_s32(all,
                                  stage + (size_t)(r + 1u) * A4_STAGE_MAX_COLS +
                                      j,
                                  s1);
                    }
                    j += TILE;
                    continue;
                }

                const svint32_t vs =
                    final_pass ? svld1_s32(col_pred, wsum + j) : svdup_s32(0);
                for (uint32_t r = 0; r < rows; r++) {
                    const svint32_t d0 = svread_hor_za32_s32_m(none, all, 0, r);
                    const svint32_t d1 = svread_hor_za32_s32_m(none, all, 1, r);
                    const svint32_t d2 = svread_hor_za32_s32_m(none, all, 2, r);
                    const svint32_t d3 = svread_hor_za32_s32_m(none, all, 3, r);
                    const svint32_t a01 =
                        svadd_s32_x(all, d0, svlsl_n_s32_x(all, d1, 1));
                    const svint32_t a23 = svsub_s32_x(
                        all, svlsl_n_s32_x(all, d2, 2),
                        svlsl_n_s32_x(all, d3, 3));
                    svint32_t raw = svadd_s32_x(all, a01, a23);
                    if (load_acc) {
                        const svint32_t prev = svld1_s32(
                            col_pred, c_acc + (size_t)(r0 + r) * ldc_acc + j);
                        raw = svadd_s32_x(all, prev, raw);
                    }
                    if (!final_pass) {
                        svst1_s32(col_pred,
                                  c_acc + (size_t)(r0 + r) * ldc_acc + j, raw);
                    } else {
                        const svint32_t val =
                            svasr_n_s32_x(all, svsub_s32_x(all, raw, vs), 1);
                        if (to_f32) {
                            const float sc =
                                (row_scales != NULL ? row_scales[r0 + r] : 1.0f) *
                                w_scale;
                            const svfloat32_t fv = svmul_f32_x(
                                all, svcvt_f32_s32_x(all, val), svdup_f32(sc));
                            svst1_f32(col_pred,
                                      c_f32 + (size_t)(r0 + r) * ldc_out + j,
                                      fv);
                        } else {
                            svst1_s32(col_pred,
                                      c_i32 + (size_t)(r0 + r) * ldc_out + j,
                                      val);
                        }
                    }
                }
                j += TILE;
            } while (j < nc);

            if (use_stage && full_r) {
                if (to_f32) {
                    for (uint32_t r = 0; r < TILE; r++) {
                        const int32_t *src =
                            stage + (size_t)r * A4_STAGE_MAX_COLS;
                        float *dst = c_f32 + (size_t)(r0 + r) * ldc_out;
                        const float sc =
                            (row_scales != NULL ? row_scales[r0 + r] : 1.0f) *
                            w_scale;
                        const svfloat32_t vsc = svdup_f32(sc);
                        size_t c = 0;
                        if (stream_c) {
                            for (; c + 32u <= nc; c += 32u) {
                                const svint32x2_t iv =
                                    svld1_s32_x2(full, src + c);
                                const svfloat32_t f0 = svmul_f32_x(
                                    all, svcvt_f32_s32_x(all, svget2(iv, 0)),
                                    vsc);
                                const svfloat32_t f1 = svmul_f32_x(
                                    all, svcvt_f32_s32_x(all, svget2(iv, 1)),
                                    vsc);
                                svstnt1_f32_x2(full, dst + c,
                                               svcreate2(f0, f1));
                            }
                        } else {
                            for (; c + 32u <= nc; c += 32u) {
                                const svint32x2_t iv =
                                    svld1_s32_x2(full, src + c);
                                const svfloat32_t f0 = svmul_f32_x(
                                    all, svcvt_f32_s32_x(all, svget2(iv, 0)),
                                    vsc);
                                const svfloat32_t f1 = svmul_f32_x(
                                    all, svcvt_f32_s32_x(all, svget2(iv, 1)),
                                    vsc);
                                svst1_f32_x2(full, dst + c, svcreate2(f0, f1));
                            }
                        }
                        for (; c < nc; c += TILE) {
                            const svfloat32_t f0 = svmul_f32_x(
                                all,
                                svcvt_f32_s32_x(all, svld1_s32(all, src + c)),
                                vsc);
                            svst1_f32(all, dst + c, f0);
                        }
                    }
                } else {
                    for (uint32_t r = 0; r < TILE; r++) {
                        const int32_t *src =
                            stage + (size_t)r * A4_STAGE_MAX_COLS;
                        int32_t *dst = c_i32 + (size_t)(r0 + r) * ldc_out;
                        size_t c = 0;
                        if (stream_c) {
                            for (; c + 32u <= nc; c += 32u) {
                                svstnt1_s32_x2(full, dst + c,
                                               svld1_s32_x2(full, src + c));
                            }
                        } else {
                            for (; c + 32u <= nc; c += 32u) {
                                svst1_s32_x2(full, dst + c,
                                             svld1_s32_x2(full, src + c));
                            }
                        }
                        for (; c < nc; c += TILE) {
                            svst1_s32(all, dst + c, svld1_s32(all, src + c));
                        }
                    }
                }
            }
            r0 += TILE;
        } while (r0 < total_rows);
        s++;
    } while (s < num_strips);
}

#undef A4_BMOPA_STEP

typedef struct a4_pipe_job {
    const int8_t *a;
    const uint32_t *w_pos;
    const uint32_t *w_neg;
    const int32_t *w_sum;
    const float *row_scales;
    float w_scale;
    int32_t *c_acc;
    int32_t *c_i32;
    float *c_f32;
    size_t lda, ldw, ldc_acc, ldc_out;
    uint32_t m_slab, n, k_total;
    size_t p0_words, kw;
    int mask_last;
    uint32_t last_mask;
    int to_f32, load_acc, final_pass, stream_c;
    size_t strip_cols, nstrips;
    size_t mb_rows, nmb;
    uint32_t engines, helpers, total_parts;
    uint32_t at_once;
    int w_all_cached;
    uint32_t *a_pass;
    uint32_t *w_buf;
    size_t w_strip_words;
    _Alignas(128) _Atomic uint8_t a_state[MAX_MACRO_BLOCKS];
    _Alignas(128) _Atomic uint8_t w_state[MAX_STRIPS];
    _Alignas(128) _Atomic size_t w_packed_count;
    _Alignas(128) _Atomic uint64_t mb_claim;
    _Alignas(128) _Atomic uint64_t strip_claim[MAX_STRIPS];
    padded_atomic_size ring_ready[A4_RING_SLOTS];
    padded_atomic_size ring_done[2];
} a4_pipe_job;

static void a4_pack_mb(const a4_pipe_job *job, size_t mb)
{
    const uint32_t r0 = (uint32_t)(mb * job->mb_rows);
    const uint32_t rows =
        job->m_slab - r0 < job->mb_rows ? job->m_slab - r0 : (uint32_t)job->mb_rows;
    uint32_t *dst = job->a_pass + (size_t)(r0 / TILE) * job->kw * 64u;
    for (uint32_t r = 0; r < rows; r += TILE) {
        const uint32_t br = rows - r < TILE ? rows - r : TILE;
        pack_a4_block_neon(job->a + (size_t)(r0 + r) * job->lda, job->lda, br,
                           job->p0_words, job->kw, job->k_total,
                           dst + (size_t)(r / TILE) * job->kw * 64u);
    }
}

static void a4_pipe_part(void *ctx, uint32_t idx)
{
    a4_pipe_job *job = ctx;
    // Busy-pool fallback: run sequentially on part 0 with zero synchronization.
    if (job->at_once < job->total_parts) {
        if (idx != 0u) {
            return;
        }
        uint32_t *wp_slot = job->w_buf;
        for (size_t mb = 0; mb < job->nmb; mb++) {
            a4_pack_mb(job, mb);
        }
        for (size_t s = 0; s < job->nstrips; s++) {
            const size_t j0 = s * job->strip_cols;
            const size_t nc =
                job->n - j0 < job->strip_cols ? job->n - j0 : job->strip_cols;
            pack_w2_strip_neon(job->w_pos, job->w_neg, job->ldw, j0, nc,
                               job->p0_words, job->kw, job->mask_last,
                               job->last_mask, wp_slot);
            a4_compute_strips(
                job->a_pass, wp_slot, job->w_strip_words, 1u, job->strip_cols,
                nc, job->w_sum + j0,
                job->c_acc != NULL ? job->c_acc + j0 : NULL, job->ldc_acc,
                job->c_i32 != NULL ? job->c_i32 + j0 : NULL,
                job->c_f32 != NULL ? job->c_f32 + j0 : NULL, job->ldc_out,
                job->row_scales, job->w_scale, job->m_slab, job->kw,
                job->to_f32, job->load_acc, job->final_pass, job->stream_c);
        }
        return;
    }

    if (idx >= job->engines) {
        // Normal-mode NEON packer helper: pack W strips and A macro-blocks.
        const uint32_t hid = idx - job->engines;
        // Pack strip 0 first so engines start immediately.
        if (job->w_all_cached) {
            if (try_claim_u8(job->w_state, 0u)) {
                const size_t nc = job->n < job->strip_cols ? job->n
                                                           : job->strip_cols;
                pack_w2_strip_neon(job->w_pos, job->w_neg, job->ldw, 0u, nc,
                                   job->p0_words, job->kw, job->mask_last,
                                   job->last_mask, job->w_buf);
                atomic_store_explicit(&job->w_state[0], 2,
                                      memory_order_release);
                atomic_fetch_add_explicit(&job->w_packed_count, 1u,
                                          memory_order_release);
            }
            // Pack first and last A macro-blocks early for both engines.
            const size_t priority[2] = {0u, job->nmb - 1u};
            for (int p = 0; p < 2; p++) {
                const size_t mb = priority[p];
                if (try_claim_u8(job->a_state, mb)) {
                    a4_pack_mb(job, mb);
                    atomic_store_explicit(&job->a_state[mb], 2,
                                          memory_order_release);
                }
            }
            // Pack remaining W strips.
            for (size_t s = 1u; s < job->nstrips; s++) {
                if (try_claim_u8(job->w_state, s)) {
                    const size_t j0 = s * job->strip_cols;
                    const size_t nc = job->n - j0 < job->strip_cols
                                          ? job->n - j0
                                          : job->strip_cols;
                    pack_w2_strip_neon(job->w_pos, job->w_neg, job->ldw, j0, nc,
                                       job->p0_words, job->kw, job->mask_last,
                                       job->last_mask,
                                       job->w_buf + s * job->w_strip_words);
                    atomic_store_explicit(&job->w_state[s], 2,
                                          memory_order_release);
                    atomic_fetch_add_explicit(&job->w_packed_count, 1u,
                                              memory_order_release);
                }
            }
            // Pack all remaining A macro-blocks.
            for (size_t mb = 0; mb < job->nmb; mb++) {
                const size_t target =
                    (hid & 1u) != 0u ? (job->nmb - 1u - mb) : mb;
                if (try_claim_u8(job->a_state, target)) {
                    a4_pack_mb(job, target);
                    atomic_store_explicit(&job->a_state[target], 2,
                                          memory_order_release);
                }
            }
        } else {
            // Ring-buffered W mode: helper 0 streams W strips into 4-slot ring;
            // other helpers pack A macro-blocks first, then exit cleanly.
            if (hid == 0u) {
                for (size_t s = 0; s < job->nstrips; s++) {
                    if (s >= A4_RING_SLOTS) {
                        const size_t need = s - A4_RING_SLOTS + 1u;
                        for (uint32_t e = 0; e < job->engines; e++) {
                            wait_ge_size(&job->ring_done[e].v, need);
                        }
                    }
                    const size_t j0 = s * job->strip_cols;
                    const size_t nc = job->n - j0 < job->strip_cols
                                          ? job->n - j0
                                          : job->strip_cols;
                    const size_t slot = s & (A4_RING_SLOTS - 1u);
                    pack_w2_strip_neon(job->w_pos, job->w_neg, job->ldw, j0, nc,
                                       job->p0_words, job->kw, job->mask_last,
                                       job->last_mask,
                                       job->w_buf + slot * job->w_strip_words);
                    atomic_store_explicit(&job->ring_ready[slot].v, s + 1u,
                                          memory_order_release);
                }
            } else {
                for (size_t mb = 0; mb < job->nmb; mb++) {
                    const size_t target =
                        (hid & 1u) != 0u ? mb : (job->nmb - 1u - mb);
                    if (try_claim_u8(job->a_state, target)) {
                        a4_pack_mb(job, target);
                        atomic_store_explicit(&job->a_state[target], 2,
                                              memory_order_release);
                    }
                }
            }
        }
        return;
    }

    // SME2 engine thread (idx == 0 or 1).
    if (job->w_all_cached) {
        // Macro-block-outer order: each engine keeps its A macro-block hot in
        // L2 and sweeps all L1-resident W strips inside ONE streaming entry.
        size_t mb = 0;
        while ((idx == 0u ? claim_lo : claim_hi)(&job->mb_claim, &mb)) {
            if (atomic_load_explicit(&job->a_state[mb], memory_order_acquire) !=
                2) {
                if (try_claim_u8(job->a_state, mb)) {
                    a4_pack_mb(job, mb);
                    atomic_store_explicit(&job->a_state[mb], 2,
                                          memory_order_release);
                } else {
                    wait_eq_u8(&job->a_state[mb], 2);
                }
            }
            const uint32_t r0 = (uint32_t)(mb * job->mb_rows);
            const uint32_t rows = job->m_slab - r0 < job->mb_rows
                                      ? job->m_slab - r0
                                      : (uint32_t)job->mb_rows;
            const uint32_t *ap_mb =
                job->a_pass + (size_t)(r0 / TILE) * job->kw * 64u;
            int32_t *ca_mb =
                job->c_acc != NULL ? job->c_acc + (size_t)r0 * job->ldc_acc
                                   : NULL;
            int32_t *ci_mb =
                job->c_i32 != NULL ? job->c_i32 + (size_t)r0 * job->ldc_out
                                   : NULL;
            float *cf_mb =
                job->c_f32 != NULL ? job->c_f32 + (size_t)r0 * job->ldc_out
                                   : NULL;
            const float *rs_mb =
                job->row_scales != NULL ? job->row_scales + r0 : NULL;

            size_t s = 0;
            while (s < job->nstrips) {
                if (atomic_load_explicit(&job->w_packed_count,
                                         memory_order_acquire) ==
                    job->nstrips) {
                    const size_t j0 = s * job->strip_cols;
                    a4_compute_strips(
                        ap_mb, job->w_buf + s * job->w_strip_words,
                        job->w_strip_words, job->nstrips - s, job->strip_cols,
                        job->n - j0, job->w_sum + j0,
                        ca_mb != NULL ? ca_mb + j0 : NULL, job->ldc_acc,
                        ci_mb != NULL ? ci_mb + j0 : NULL,
                        cf_mb != NULL ? cf_mb + j0 : NULL, job->ldc_out, rs_mb,
                        job->w_scale, rows, job->kw, job->to_f32, job->load_acc,
                        job->final_pass, job->stream_c);
                    break;
                }
                const size_t j0 = s * job->strip_cols;
                const size_t nc = job->n - j0 < job->strip_cols
                                      ? job->n - j0
                                      : job->strip_cols;
                if (atomic_load_explicit(&job->w_state[s],
                                         memory_order_acquire) != 2) {
                    if (try_claim_u8(job->w_state, s)) {
                        pack_w2_strip_neon(job->w_pos, job->w_neg, job->ldw, j0,
                                           nc, job->p0_words, job->kw,
                                           job->mask_last, job->last_mask,
                                           job->w_buf + s * job->w_strip_words);
                        atomic_store_explicit(&job->w_state[s], 2,
                                              memory_order_release);
                        atomic_fetch_add_explicit(&job->w_packed_count, 1u,
                                                  memory_order_release);
                    } else {
                        wait_eq_u8(&job->w_state[s], 2);
                    }
                }
                // Batch any contiguous already-packed strips in one streaming
                // call to avoid unnecessary smstart/smstop transitions.
                size_t s_end = s + 1u;
                while (s_end < job->nstrips &&
                       atomic_load_explicit(&job->w_state[s_end],
                                            memory_order_acquire) == 2) {
                    s_end++;
                }
                a4_compute_strips(
                    ap_mb, job->w_buf + s * job->w_strip_words,
                    job->w_strip_words, s_end - s, job->strip_cols, job->n - j0,
                    job->w_sum + j0, ca_mb != NULL ? ca_mb + j0 : NULL,
                    job->ldc_acc, ci_mb != NULL ? ci_mb + j0 : NULL,
                    cf_mb != NULL ? cf_mb + j0 : NULL, job->ldc_out, rs_mb,
                    job->w_scale, rows, job->kw, job->to_f32, job->load_acc,
                    job->final_pass, job->stream_c);
                s = s_end;
            }
        }
        return;
    }

    for (size_t s = 0; s < job->nstrips; s++) {
        const size_t j0 = s * job->strip_cols;
        const size_t nc =
            job->n - j0 < job->strip_cols ? job->n - j0 : job->strip_cols;
        const size_t slot = s & (A4_RING_SLOTS - 1u);
        wait_ge_size(&job->ring_ready[slot].v, s + 1u);
        const uint32_t *wp_strip = job->w_buf + slot * job->w_strip_words;

        size_t mb = 0;
        while ((idx == 0u ? claim_lo : claim_hi)(&job->strip_claim[s], &mb)) {
            if (atomic_load_explicit(&job->a_state[mb], memory_order_acquire) !=
                2) {
                if (try_claim_u8(job->a_state, mb)) {
                    a4_pack_mb(job, mb);
                    atomic_store_explicit(&job->a_state[mb], 2,
                                          memory_order_release);
                } else {
                    wait_eq_u8(&job->a_state[mb], 2);
                }
            }
            const uint32_t r0 = (uint32_t)(mb * job->mb_rows);
            const uint32_t rows = job->m_slab - r0 < job->mb_rows
                                      ? job->m_slab - r0
                                      : (uint32_t)job->mb_rows;
            a4_compute_strips(
                job->a_pass + (size_t)(r0 / TILE) * job->kw * 64u, wp_strip,
                job->w_strip_words, 1u, job->strip_cols, nc, job->w_sum + j0,
                job->c_acc != NULL ? job->c_acc + (size_t)r0 * job->ldc_acc + j0
                                   : NULL,
                job->ldc_acc,
                job->c_i32 != NULL ? job->c_i32 + (size_t)r0 * job->ldc_out + j0
                                   : NULL,
                job->c_f32 != NULL ? job->c_f32 + (size_t)r0 * job->ldc_out + j0
                                   : NULL,
                job->ldc_out,
                job->row_scales != NULL ? job->row_scales + r0 : NULL,
                job->w_scale, rows, job->kw, job->to_f32, job->load_acc,
                job->final_pass, job->stream_c);
        }

        atomic_store_explicit(&job->ring_done[idx].v, s + 1u,
                              memory_order_release);
    }
}

// Column-split 2-engine path for thin M (9 <= m < 32) so both SME2 engines work.
typedef struct a4_col_job {
    const uint32_t *a_packed;
    const uint32_t *w_pos;
    const uint32_t *w_neg;
    const int32_t *w_sum;
    const float *row_scales;
    float w_scale;
    int32_t *c_acc;
    int32_t *c_i32;
    float *c_f32;
    size_t ldw, ldc_acc, ldc_out;
    uint32_t m_slab, n;
    size_t p0_words, kw;
    int mask_last;
    uint32_t last_mask;
    int to_f32, load_acc, final_pass;
    uint32_t parts;
    uint32_t *w_scratch;
    size_t w_strip_words;
    size_t strip_cols;
} a4_col_job;

static void a4_col_part(void *ctx, uint32_t idx)
{
    const a4_col_job *job = ctx;
    const size_t nblocks = (job->n + TILE - 1u) / TILE;
    const size_t j_begin = (nblocks * idx / job->parts) * TILE;
    size_t j_end = (nblocks * (idx + 1u) / job->parts) * TILE;
    if (j_end > job->n) {
        j_end = job->n;
    }
    if (j_begin >= j_end) {
        return;
    }
    uint32_t *wbuf = job->w_scratch + (size_t)idx * job->w_strip_words;
    for (size_t j0 = j_begin; j0 < j_end; j0 += job->strip_cols) {
        const size_t nc =
            j_end - j0 < job->strip_cols ? j_end - j0 : job->strip_cols;
        pack_w2_strip_neon(job->w_pos, job->w_neg, job->ldw, j0, nc,
                           job->p0_words, job->kw, job->mask_last,
                           job->last_mask, wbuf);
        a4_compute_strips(
            job->a_packed, wbuf, job->w_strip_words, 1u, job->strip_cols, nc,
            job->w_sum + j0, job->c_acc != NULL ? job->c_acc + j0 : NULL,
            job->ldc_acc, job->c_i32 != NULL ? job->c_i32 + j0 : NULL,
            job->c_f32 != NULL ? job->c_f32 + j0 : NULL, job->ldc_out,
            job->row_scales, job->w_scale, job->m_slab, job->kw, job->to_f32,
            job->load_acc, job->final_pass, 0);
    }
}

static bm_status run_sme_w158a4(uint32_t m, uint32_t n, uint32_t k,
                                const int8_t *a, uint32_t lda,
                                const uint32_t *w_pos, const uint32_t *w_neg,
                                uint32_t ldw, const int32_t *w_sum_in,
                                const float *row_scales, float w_scale,
                                int to_f32, int32_t *c_i32, float *c_f32,
                                uint32_t ldc, uint32_t threads)
{
    const size_t kw_total = bm_bitnet_k_words(k);
    const uint32_t last_mask = tail_mask_for_k(k);
    const int has_rem = (k & 31u) != 0u;

    // Auto-compute w_sum when NULL.
    scratch_lease wsum_lease = {.ptr = NULL, .slot = -1};
    const int32_t *w_sum = w_sum_in;
    if (w_sum == NULL) {
        wsum_lease = scratch_acquire((size_t)n * sizeof(int32_t));
        if (wsum_lease.ptr == NULL) {
            return BM_ERR_MEMORY;
        }
        compute_wsum(w_pos, w_neg, ldw, n, k, wsum_lease.ptr,
                     threads == 1u ? 1u : 0u);
        w_sum = wsum_lease.ptr;
    }

    const size_t kc_w = kw_total < A4_KC_WORDS ? kw_total : A4_KC_WORDS;
    const int multi_pass = (kw_total > kc_w);

    // Choose strip_cols (multiple of 16) keeping each W strip <= 128 KiB (L1D
    // resident across all rows of a macro-block), while keeping nstrips <= MAX_STRIPS.
    size_t strip_cols = A4_STRIP_COLS;
    while (strip_cols > 32u &&
           (strip_cols / TILE) * kc_w * 32u * 4u > (128u << 10)) {
        strip_cols /= 2u;
    }
    while ((n + strip_cols - 1u) / strip_cols > MAX_STRIPS) {
        strip_cols *= 2u;
    }
    const size_t nstrips = (n + strip_cols - 1u) / strip_cols;
    const size_t w_strip_words = (strip_cols / TILE) * kc_w * 32u;

    // Choose outer M-slab so A_pass <= 32 MiB and (if multi-pass f32) c_acc <= 64 MiB.
    size_t max_m_for_a = A4_MAX_A_PASS / (kc_w * 64u * 4u / TILE);
    if (max_m_for_a < TILE) {
        max_m_for_a = TILE;
    }
    max_m_for_a = (max_m_for_a / TILE) * TILE;
    size_t max_m_slab = m;
    if (max_m_slab > max_m_for_a) {
        max_m_slab = max_m_for_a;
    }
    if (multi_pass && to_f32) {
        size_t max_m_c = C_ACC_MAX_ELEMS / n;
        if (max_m_c < TILE) {
            max_m_c = TILE;
        }
        max_m_c = (max_m_c / TILE) * TILE;
        if (max_m_slab > max_m_c) {
            max_m_slab = max_m_c;
        }
    }

    const uint32_t engines =
        (threads == 1u || (2.0 * (double)m * n * k < 4.0e6)) ? 1u : 2u;
    const int use_pipe =
        (engines == 2u && max_m_slab >= 32u && nstrips <= MAX_STRIPS &&
         (threads == 0u || threads >= 2u));

    // Decide whether all W strips fit in <= 16 MiB for zero-wait helper packing.
    const size_t w_all_bytes = nstrips * w_strip_words * sizeof(uint32_t);
    const size_t w_min_col_bytes =
        (size_t)engines * w_strip_words * sizeof(uint32_t);
    const int w_all_cached = use_pipe && (w_all_bytes <= A4_MAX_W_PASS);
    size_t w_buf_bytes =
        use_pipe
            ? (w_all_cached
                   ? w_all_bytes
                   : A4_RING_SLOTS * w_strip_words * sizeof(uint32_t))
            : w_min_col_bytes;
    if (w_buf_bytes < w_min_col_bytes) {
        w_buf_bytes = w_min_col_bytes;
    }

    const size_t m_slab_pad = pad_up(max_m_slab, TILE);
    const size_t a_pass_bytes =
        (m_slab_pad / TILE) * kc_w * 64u * sizeof(uint32_t);
    const size_t c_acc_bytes =
        (multi_pass && to_f32) ? (size_t)max_m_slab * n * sizeof(int32_t) : 0u;

    const size_t off_w = pad_up(a_pass_bytes, 128u);
    const size_t off_c = pad_up(off_w + w_buf_bytes, 128u);
    const size_t total_scratch = off_c + c_acc_bytes;
    scratch_lease lease = scratch_acquire(total_scratch);
    if (lease.ptr == NULL) {
        scratch_release(&wsum_lease);
        return BM_ERR_MEMORY;
    }

    uint32_t *a_pass = (uint32_t *)lease.ptr;
    uint32_t *w_buf = (uint32_t *)((uint8_t *)lease.ptr + off_w);
    int32_t *c_acc_tmp =
        c_acc_bytes > 0u ? (int32_t *)((uint8_t *)lease.ptr + off_c) : NULL;
    const int stream_c = !multi_pass && ((size_t)m * n * 4u >= STREAM_C_BYTES) &&
                         ((ldc & 15u) == 0u);

    for (uint32_t m0 = 0; m0 < m; m0 += (uint32_t)max_m_slab) {
        const uint32_t m_slab =
            m - m0 < max_m_slab ? m - m0 : (uint32_t)max_m_slab;
        int32_t *c_acc_slab =
            to_f32 ? c_acc_tmp : (c_i32 + (size_t)m0 * ldc);
        const size_t ldc_acc = to_f32 ? (size_t)n : (size_t)ldc;

        for (size_t p0 = 0; p0 < kw_total; p0 += kc_w) {
            const size_t kw =
                kw_total - p0 < kc_w ? kw_total - p0 : kc_w;
            const int load_acc = (p0 > 0u);
            const int final_pass = (p0 + kw >= kw_total);
            const int mask_last = final_pass && has_rem;

            if (use_pipe && m_slab >= 32u) {
                size_t mb_blocks = A4_MB_BLOCKS;
                const size_t m_blocks = (m_slab + TILE - 1u) / TILE;
                while (mb_blocks > 1u && m_blocks < mb_blocks * 4u) {
                    mb_blocks /= 2u;
                }
                while ((m_blocks + mb_blocks - 1u) / mb_blocks >
                       MAX_MACRO_BLOCKS) {
                    mb_blocks *= 2u;
                }
                const size_t mb_rows = mb_blocks * TILE;
                const size_t nmb = (m_slab + mb_rows - 1u) / mb_rows;
                const uint32_t pc = perf_core_count();
                uint32_t helpers = 0u;
                if (threads == 0u) {
                    const uint32_t avail = pc > 2u ? pc - 2u : 0u;
                    helpers = avail >= 4u ? 4u : avail;
                    if (!w_all_cached && helpers < 2u && avail >= 2u) {
                        helpers = 2u;
                    }
                } else if (threads > 2u) {
                    helpers = threads - 2u;
                    if (helpers > 4u) {
                        helpers = 4u;
                    }
                }
                // Ring mode needs at least 1 helper dedicated to W.
                if (!w_all_cached && helpers == 0u) {
                    goto col_or_serial;
                }

                a4_pipe_job job;
                job.a = a + (size_t)m0 * lda;
                job.w_pos = w_pos;
                job.w_neg = w_neg;
                job.w_sum = w_sum;
                job.row_scales = row_scales != NULL ? row_scales + m0 : NULL;
                job.w_scale = w_scale;
                job.c_acc = c_acc_slab;
                job.c_i32 = c_i32 != NULL ? c_i32 + (size_t)m0 * ldc : NULL;
                job.c_f32 = c_f32 != NULL ? c_f32 + (size_t)m0 * ldc : NULL;
                job.lda = lda;
                job.ldw = ldw;
                job.ldc_acc = ldc_acc;
                job.ldc_out = ldc;
                job.m_slab = m_slab;
                job.n = n;
                job.k_total = k;
                job.p0_words = p0;
                job.kw = kw;
                job.mask_last = mask_last;
                job.last_mask = last_mask;
                job.to_f32 = to_f32;
                job.load_acc = load_acc;
                job.final_pass = final_pass;
                job.stream_c = stream_c;
                job.strip_cols = strip_cols;
                job.nstrips = nstrips;
                job.mb_rows = mb_rows;
                job.nmb = nmb;
                job.engines = 2u;
                job.helpers = helpers;
                job.total_parts = 2u + helpers;
                job.at_once = 1u;
                job.w_all_cached = w_all_cached;
                job.a_pass = a_pass;
                job.w_buf = w_buf;
                job.w_strip_words = w_strip_words;

                for (size_t b = 0; b < nmb; b++) {
                    atomic_init(&job.a_state[b], 0);
                }
                atomic_init(&job.w_packed_count, 0u);
                atomic_init(&job.mb_claim, (uint64_t)nmb << 32);
                for (size_t s = 0; s < nstrips; s++) {
                    atomic_init(&job.w_state[s], 0);
                    atomic_init(&job.strip_claim[s], (uint64_t)nmb << 32);
                }
                for (uint32_t sl = 0; sl < A4_RING_SLOTS; sl++) {
                    atomic_init(&job.ring_ready[sl].v, 0u);
                }
                atomic_init(&job.ring_done[0].v, 0u);
                atomic_init(&job.ring_done[1].v, 0u);

                bm_sme_pool_run_report(a4_pipe_part, &job, job.total_parts,
                                       &job.at_once);
                continue;
            }

        col_or_serial:
            for (uint32_t r = 0; r < m_slab; r += TILE) {
                const uint32_t br = m_slab - r < TILE ? m_slab - r : TILE;
                pack_a4_block_neon(a + (size_t)(m0 + r) * lda, lda, br, p0, kw,
                                   k, a_pass + (size_t)(r / TILE) * kw * 64u);
            }
            const uint32_t col_parts =
                (engines == 2u && n >= 32u) ? 2u : 1u;
            a4_col_job cj = {
                .a_packed = a_pass,
                .w_pos = w_pos,
                .w_neg = w_neg,
                .w_sum = w_sum,
                .row_scales = row_scales != NULL ? row_scales + m0 : NULL,
                .w_scale = w_scale,
                .c_acc = c_acc_slab,
                .c_i32 = c_i32 != NULL ? c_i32 + (size_t)m0 * ldc : NULL,
                .c_f32 = c_f32 != NULL ? c_f32 + (size_t)m0 * ldc : NULL,
                .ldw = ldw,
                .ldc_acc = ldc_acc,
                .ldc_out = ldc,
                .m_slab = m_slab,
                .n = n,
                .p0_words = p0,
                .kw = kw,
                .mask_last = mask_last,
                .last_mask = last_mask,
                .to_f32 = to_f32,
                .load_acc = load_acc,
                .final_pass = final_pass,
                .parts = col_parts,
                .w_scratch = w_buf,
                .w_strip_words = w_strip_words,
                .strip_cols = strip_cols,
            };
            bm_sme_pool_run(a4_col_part, &cj, col_parts);
        }
    }

    scratch_release(&lease);
    scratch_release(&wsum_lease);
    return BM_OK;
}

// ============================================================================
// W1.58A8 SME2 SMOPA Engine with On-the-Fly NEON 2-bit -> int8 W Unpacking
//
// Packed A block (32 rows x kc_pad): [kq][32][4] int8_t (128 bytes/k-quad).
// Packed B block (32 cols x kc_pad): [kq][32][4] int8_t (128 bytes/k-quad).
// ============================================================================

static inline void neon_trn4x4_s8quad(uint32x4_t r0, uint32x4_t r1,
                                      uint32x4_t r2, uint32x4_t r3, int8_t *out,
                                      size_t g)
{
    const uint32x4_t t0 = vtrn1q_u32(r0, r1);
    const uint32x4_t t1 = vtrn2q_u32(r0, r1);
    const uint32x4_t t2 = vtrn1q_u32(r2, r3);
    const uint32x4_t t3 = vtrn2q_u32(r2, r3);
    vst1q_s8(out + 0u * 128u + 4u * g,
             vreinterpretq_s8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0),
                                             vreinterpretq_u64_u32(t2))));
    vst1q_s8(out + 1u * 128u + 4u * g,
             vreinterpretq_s8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1),
                                             vreinterpretq_u64_u32(t3))));
    vst1q_s8(out + 2u * 128u + 4u * g,
             vreinterpretq_s8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0),
                                             vreinterpretq_u64_u32(t2))));
    vst1q_s8(out + 3u * 128u + 4u * g,
             vreinterpretq_s8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1),
                                             vreinterpretq_u64_u32(t3))));
}

static void pack_a8_block_neon(const int8_t *a, size_t lda, uint32_t rows,
                               size_t k0, size_t kc, int8_t *out)
{
    const int8_t *base = a + k0;
    const size_t kq_full = kc / 4u;
    const size_t rem = kc & 3u;
    size_t q = 0;
    if (rows == SQUARE) {
        for (; q + 4u <= kq_full; q += 4u) {
            int8_t *dst = out + q * 128u;
            for (uint32_t g = 0; g < SQUARE; g += 4u) {
                const int8_t *s0 = base + (size_t)(g + 0u) * lda + 4u * q;
                const int8_t *s1 = base + (size_t)(g + 1u) * lda + 4u * q;
                const int8_t *s2 = base + (size_t)(g + 2u) * lda + 4u * q;
                const int8_t *s3 = base + (size_t)(g + 3u) * lda + 4u * q;
                neon_trn4x4_s8quad(vreinterpretq_u32_s8(vld1q_s8(s0)),
                                   vreinterpretq_u32_s8(vld1q_s8(s1)),
                                   vreinterpretq_u32_s8(vld1q_s8(s2)),
                                   vreinterpretq_u32_s8(vld1q_s8(s3)), dst, g);
            }
        }
        for (; q < kq_full; q++) {
            int8_t *dst = out + q * 128u;
            for (uint32_t r = 0; r < SQUARE; r++) {
                memcpy(dst + 4u * r, base + (size_t)r * lda + 4u * q, 4u);
            }
        }
    } else {
        for (; q + 4u <= kq_full; q += 4u) {
            int8_t *dst = out + q * 128u;
            uint32_t g = 0;
            for (; g + 4u <= rows; g += 4u) {
                const int8_t *s0 = base + (size_t)(g + 0u) * lda + 4u * q;
                const int8_t *s1 = base + (size_t)(g + 1u) * lda + 4u * q;
                const int8_t *s2 = base + (size_t)(g + 2u) * lda + 4u * q;
                const int8_t *s3 = base + (size_t)(g + 3u) * lda + 4u * q;
                neon_trn4x4_s8quad(vreinterpretq_u32_s8(vld1q_s8(s0)),
                                   vreinterpretq_u32_s8(vld1q_s8(s1)),
                                   vreinterpretq_u32_s8(vld1q_s8(s2)),
                                   vreinterpretq_u32_s8(vld1q_s8(s3)), dst, g);
            }
            for (size_t u = 0; u < 4u; u++) {
                int8_t *du = dst + u * 128u;
                for (uint32_t r = g; r < rows; r++) {
                    memcpy(du + 4u * r, base + (size_t)r * lda + 4u * (q + u),
                           4u);
                }
                memset(du + 4u * rows, 0, 4u * (SQUARE - rows));
            }
        }
        for (; q < kq_full; q++) {
            int8_t *dst = out + q * 128u;
            for (uint32_t r = 0; r < rows; r++) {
                memcpy(dst + 4u * r, base + (size_t)r * lda + 4u * q, 4u);
            }
            memset(dst + 4u * rows, 0, 4u * (SQUARE - rows));
        }
    }
    if (rem != 0u) {
        int8_t *tail = out + kq_full * 128u;
        memset(tail, 0, 128u);
        for (uint32_t r = 0; r < rows; r++) {
            const int8_t *src = base + (size_t)r * lda + 4u * kq_full;
            tail[4u * r + 0u] = src[0];
            if (rem > 1u) {
                tail[4u * r + 1u] = src[1];
            }
            if (rem > 2u) {
                tail[4u * r + 2u] = src[2];
            }
        }
    }
}

// Unpacks 2-bit (w_pos, w_neg) rows [0, cols) across words [p0_w, p0_w + kw)
// directly into a 32-column SMOPA B-block [kq_pad][32][4] int8_t, masking
// unused tail bits on the final word strictly to 0.
static void unpack_w_to_smopa_block(const uint32_t *w_pos,
                                    const uint32_t *w_neg, size_t ldw,
                                    uint32_t cols, size_t p0_w, size_t kc,
                                    int mask_last, uint32_t last_mask,
                                    int8_t *out)
{
    static const uint8_t bm[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                   1, 2, 4, 8, 16, 32, 64, 128};
    static const uint8_t idx0[16] = {0, 0, 0, 0, 0, 0, 0, 0,
                                     1, 1, 1, 1, 1, 1, 1, 1};
    static const uint8_t idx1[16] = {2, 2, 2, 2, 2, 2, 2, 2,
                                     3, 3, 3, 3, 3, 3, 3, 3};
    const uint8x16_t bmask = vld1q_u8(bm);
    const uint8x16_t ti0 = vld1q_u8(idx0);
    const uint8x16_t ti1 = vld1q_u8(idx1);

    const size_t full_w = kc / 32u;
    const uint32_t tail_bits = (uint32_t)(kc & 31u);
    const size_t kq_pad = (kc + 3u) / 4u;
    const uint32_t *bp = w_pos + p0_w;
    const uint32_t *bn = w_neg + p0_w;

    for (size_t q = 0; q < full_w; q++) {
        uint32_t g = 0;
        for (; g + 4u <= cols; g += 4u) {
            uint32x4_t lo[4], hi[4];
            for (uint32_t r = 0; r < 4u; r++) {
                const uint32_t pv = bp[(size_t)(g + r) * ldw + q];
                const uint32_t nv = bn[(size_t)(g + r) * ldw + q];
                const uint8x16_t vp = vreinterpretq_u8_u32(vdupq_n_u32(pv));
                const uint8x16_t vn = vreinterpretq_u8_u32(vdupq_n_u32(nv));
                const int8x16_t wlo = vsubq_s8(
                    vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vn, ti0), bmask)),
                    vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vp, ti0), bmask)));
                const int8x16_t whi = vsubq_s8(
                    vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vn, ti1), bmask)),
                    vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vp, ti1), bmask)));
                lo[r] = vreinterpretq_u32_s8(wlo);
                hi[r] = vreinterpretq_u32_s8(whi);
            }
            neon_trn4x4_s8quad(lo[0], lo[1], lo[2], lo[3],
                               out + (q * 8u) * 128u, g);
            neon_trn4x4_s8quad(hi[0], hi[1], hi[2], hi[3],
                               out + (q * 8u + 4u) * 128u, g);
        }
        if (g < SQUARE) {
            for (uint32_t u = 0; u < 8u; u++) {
                int8_t *du = out + (q * 8u + u) * 128u;
                for (uint32_t c = g; c < cols; c++) {
                    const uint32_t pv = bp[(size_t)c * ldw + q];
                    const uint32_t nv = bn[(size_t)c * ldw + q];
                    for (uint32_t b = 0; b < 4u; b++) {
                        const uint32_t sh = u * 4u + b;
                        du[4u * c + b] = (int8_t)(((pv >> sh) & 1u) -
                                                  ((nv >> sh) & 1u));
                    }
                }
                if (cols < SQUARE) {
                    memset(du + 4u * cols, 0, 4u * (SQUARE - cols));
                }
            }
        }
    }
    if (tail_bits != 0u) {
        const size_t q0 = full_w * 8u;
        const size_t tail_quads = kq_pad - q0;
        memset(out + q0 * 128u, 0, tail_quads * 128u);
        const uint32_t msk = mask_last ? last_mask : ((1u << tail_bits) - 1u);
        for (uint32_t c = 0; c < cols; c++) {
            const uint32_t pv = bp[(size_t)c * ldw + full_w] & msk;
            const uint32_t nv = bn[(size_t)c * ldw + full_w] & msk;
            for (uint32_t t = 0; t < tail_bits; t++) {
                const size_t qi = q0 + (t >> 2);
                out[qi * 128u + 4u * c + (t & 3u)] =
                    (int8_t)(((pv >> t) & 1u) - ((nv >> t) & 1u));
            }
        }
    }
}

static void unpack_w_to_smopa_strip(const uint32_t *w_pos,
                                    const uint32_t *w_neg, size_t ldw,
                                    size_t j0, size_t nc, size_t p0_w,
                                    size_t kc, int mask_last,
                                    uint32_t last_mask, int8_t *out)
{
    const size_t kq_pad = (kc + 3u) / 4u;
    const size_t blk_bytes = kq_pad * 128u;
    for (size_t c = 0; c < nc; c += SQUARE) {
        const uint32_t cols = (uint32_t)(nc - c < SQUARE ? nc - c : SQUARE);
        unpack_w_to_smopa_block(w_pos + (j0 + c) * ldw, w_neg + (j0 + c) * ldw,
                                ldw, cols, p0_w, kc, mask_last, last_mask,
                                out + (c / SQUARE) * blk_bytes);
    }
}

#define S8_STEP(zn0, zn1, zm0, zm1)                                            \
    do {                                                                       \
        svmopa_za32_s8_m(0, all8, all8, (zn0), (zm0));                         \
        svmopa_za32_s8_m(1, all8, all8, (zn0), (zm1));                         \
        svmopa_za32_s8_m(2, all8, all8, (zn1), (zm0));                         \
        svmopa_za32_s8_m(3, all8, all8, (zn1), (zm1));                         \
    } while (0)

#define S8_PAIR(zn, zm)                                                        \
    do {                                                                       \
        S8_STEP(svget4((zn), 0), svget4((zn), 1), svget4((zm), 0),             \
                svget4((zm), 1));                                              \
        S8_STEP(svget4((zn), 2), svget4((zn), 3), svget4((zm), 2),             \
                svget4((zm), 3));                                              \
    } while (0)

// Runs a batch of 32-row packed A blocks across a packed SMOPA B strip [0, nc)
// inside ONE streaming entry.
__arm_locally_streaming __arm_new("za")
static void a8_compute_strip_batch(
    const int8_t *ap_base, const int8_t *bp_strip, int32_t *c_acc,
    size_t ldc_acc, int32_t *c_i32, float *c_f32, size_t ldc_out,
    const float *row_scales, float w_scale, uint32_t total_rows, size_t nc,
    size_t kq, int to_f32, int load_acc, int final_pass, int stream_c)
{
    const svbool_t all8 = svptrue_b8();
    const svbool_t all32 = svptrue_b32();
    const svcount_t full8 = svptrue_c8();
    const svcount_t full32 = svptrue_c32();
    const svint32_t none = svundef_s32();
    const size_t blk_bytes = kq * 128u;

    uint32_t r0 = 0;
    do {
        const uint32_t rows =
            total_rows - r0 < SQUARE ? total_rows - r0 : SQUARE;
        const uint32_t top_rows = rows < TILE ? rows : TILE;
        const int8_t *ai = ap_base + (size_t)(r0 / SQUARE) * blk_bytes;

        size_t j = 0;
        do {
            const int8_t *bj = bp_strip + (j / SQUARE) * blk_bytes;
            const size_t cols = nc - j < SQUARE ? nc - j : SQUARE;
            const svbool_t left = svwhilelt_b32_u64(0u, cols);
            const svbool_t right = svwhilelt_b32_u64(TILE, cols);

            if (load_acc) {
                if (rows < SQUARE || cols < SQUARE) {
                    svzero_za();
                }
                const int32_t *row = c_acc + (size_t)r0 * ldc_acc + j;
                for (uint32_t r = 0; r < top_rows; r++) {
                    svld1_hor_za32(0, r, left, row);
                    svld1_hor_za32(1, r, right, row + TILE);
                    row += ldc_acc;
                }
                for (uint32_t r = 0; r + TILE < rows; r++) {
                    svld1_hor_za32(2, r, left, row);
                    svld1_hor_za32(3, r, right, row + TILE);
                    row += ldc_acc;
                }
            } else {
                svzero_za();
            }

            size_t q = 0;
            if (kq >= 4u) {
                svint8x4_t zn0 = svld1_s8_x4(full8, ai);
                svint8x4_t zm0 = svld1_s8_x4(full8, bj);
                for (; q + 6u <= kq; q += 4u) {
                    const svint8x4_t zn1 =
                        svld1_s8_x4(full8, ai + (q + 2u) * 128u);
                    const svint8x4_t zm1 =
                        svld1_s8_x4(full8, bj + (q + 2u) * 128u);
                    S8_PAIR(zn0, zm0);
                    zn0 = svld1_s8_x4(full8, ai + (q + 4u) * 128u);
                    zm0 = svld1_s8_x4(full8, bj + (q + 4u) * 128u);
                    S8_PAIR(zn1, zm1);
                }
                S8_PAIR(zn0, zm0);
                q += 2u;
            }
            for (; q < kq; q++) {
                const svint8x2_t zn = svld1_s8_x2(full8, ai + q * 128u);
                const svint8x2_t zm = svld1_s8_x2(full8, bj + q * 128u);
                S8_STEP(svget2(zn, 0), svget2(zn, 1), svget2(zm, 0),
                        svget2(zm, 1));
            }

            if (!final_pass) {
                int32_t *row = c_acc + (size_t)r0 * ldc_acc + j;
                for (uint32_t r = 0; r < top_rows; r++) {
                    svst1_hor_za32(0, r, left, row);
                    svst1_hor_za32(1, r, right, row + TILE);
                    row += ldc_acc;
                }
                for (uint32_t r = 0; r + TILE < rows; r++) {
                    svst1_hor_za32(2, r, left, row);
                    svst1_hor_za32(3, r, right, row + TILE);
                    row += ldc_acc;
                }
            } else if (!to_f32) {
                int32_t *row = c_i32 + (size_t)r0 * ldc_out + j;
                if (stream_c && rows == SQUARE && cols == SQUARE) {
                    for (uint32_t r = 0; r < TILE; r++) {
                        svstnt1_s32_x2(
                            full32, row,
                            svcreate2(svread_hor_za32_s32_m(none, all32, 0, r),
                                      svread_hor_za32_s32_m(none, all32, 1, r)));
                        row += ldc_out;
                    }
                    for (uint32_t r = 0; r < TILE; r++) {
                        svstnt1_s32_x2(
                            full32, row,
                            svcreate2(svread_hor_za32_s32_m(none, all32, 2, r),
                                      svread_hor_za32_s32_m(none, all32, 3, r)));
                        row += ldc_out;
                    }
                } else {
                    for (uint32_t r = 0; r < top_rows; r++) {
                        svst1_hor_za32(0, r, left, row);
                        svst1_hor_za32(1, r, right, row + TILE);
                        row += ldc_out;
                    }
                    for (uint32_t r = 0; r + TILE < rows; r++) {
                        svst1_hor_za32(2, r, left, row);
                        svst1_hor_za32(3, r, right, row + TILE);
                        row += ldc_out;
                    }
                }
            } else {
                float *row = c_f32 + (size_t)r0 * ldc_out + j;
                const int stnt_f32 =
                    stream_c && rows == SQUARE && cols == SQUARE;
                for (uint32_t r = 0; r < top_rows; r++) {
                    const float sc =
                        (row_scales != NULL ? row_scales[r0 + r] : 1.0f) *
                        w_scale;
                    const svfloat32_t vsc = svdup_f32(sc);
                    const svfloat32_t f0 = svmul_f32_x(
                        all32,
                        svcvt_f32_s32_x(
                            all32, svread_hor_za32_s32_m(none, all32, 0, r)),
                        vsc);
                    const svfloat32_t f1 = svmul_f32_x(
                        all32,
                        svcvt_f32_s32_x(
                            all32, svread_hor_za32_s32_m(none, all32, 1, r)),
                        vsc);
                    if (stnt_f32) {
                        svstnt1_f32_x2(full32, row, svcreate2(f0, f1));
                    } else {
                        svst1_f32(left, row, f0);
                        svst1_f32(right, row + TILE, f1);
                    }
                    row += ldc_out;
                }
                for (uint32_t r = 0; r + TILE < rows; r++) {
                    const float sc =
                        (row_scales != NULL ? row_scales[r0 + TILE + r] : 1.0f) *
                        w_scale;
                    const svfloat32_t vsc = svdup_f32(sc);
                    const svfloat32_t f2 = svmul_f32_x(
                        all32,
                        svcvt_f32_s32_x(
                            all32, svread_hor_za32_s32_m(none, all32, 2, r)),
                        vsc);
                    const svfloat32_t f3 = svmul_f32_x(
                        all32,
                        svcvt_f32_s32_x(
                            all32, svread_hor_za32_s32_m(none, all32, 3, r)),
                        vsc);
                    if (stnt_f32) {
                        svstnt1_f32_x2(full32, row, svcreate2(f2, f3));
                    } else {
                        svst1_f32(left, row, f2);
                        svst1_f32(right, row + TILE, f3);
                    }
                    row += ldc_out;
                }
            }
            j += SQUARE;
        } while (j < nc);
        r0 += SQUARE;
    } while (r0 < total_rows);
}

#undef S8_PAIR
#undef S8_STEP

typedef struct a8_pipe_job {
    const int8_t *a;
    const uint32_t *w_pos;
    const uint32_t *w_neg;
    const float *row_scales;
    float w_scale;
    int32_t *c_acc;
    int32_t *c_i32;
    float *c_f32;
    size_t lda, ldw, ldc_acc, ldc_out;
    uint32_t m_slab, n;
    size_t k0, kc, p0_w, kq_pad;
    int mask_last;
    uint32_t last_mask;
    int to_f32, load_acc, final_pass, stream_c;
    size_t strip_cols, nstrips;
    size_t mb_rows, nmb;
    uint32_t engines, helpers, total_parts;
    uint32_t at_once;
    int8_t *a_pass;
    int8_t *b_ring;
    size_t b_strip_bytes;
    _Alignas(128) _Atomic uint8_t a_state[MAX_MACRO_BLOCKS];
    _Alignas(128) _Atomic uint64_t strip_claim[MAX_STRIPS];
    padded_atomic_size ring_ready[A8_RING_SLOTS];
    padded_atomic_size ring_done[2];
} a8_pipe_job;

static void a8_pack_mb(const a8_pipe_job *job, size_t mb)
{
    const uint32_t r0 = (uint32_t)(mb * job->mb_rows);
    const uint32_t rows = job->m_slab - r0 < job->mb_rows
                              ? job->m_slab - r0
                              : (uint32_t)job->mb_rows;
    const size_t blk_bytes = job->kq_pad * 128u;
    int8_t *dst = job->a_pass + (size_t)(r0 / SQUARE) * blk_bytes;
    for (uint32_t r = 0; r < rows; r += SQUARE) {
        const uint32_t br = rows - r < SQUARE ? rows - r : SQUARE;
        pack_a8_block_neon(job->a + (size_t)(r0 + r) * job->lda, job->lda, br,
                           job->k0, job->kc,
                           dst + (size_t)(r / SQUARE) * blk_bytes);
    }
}

static void a8_pipe_part(void *ctx, uint32_t idx)
{
    a8_pipe_job *job = ctx;
    if (job->at_once < job->total_parts) {
        if (idx != 0u) {
            return;
        }
        for (size_t mb = 0; mb < job->nmb; mb++) {
            a8_pack_mb(job, mb);
        }
        for (size_t s = 0; s < job->nstrips; s++) {
            const size_t j0 = s * job->strip_cols;
            const size_t nc =
                job->n - j0 < job->strip_cols ? job->n - j0 : job->strip_cols;
            unpack_w_to_smopa_strip(job->w_pos, job->w_neg, job->ldw, j0, nc,
                                    job->p0_w, job->kc, job->mask_last,
                                    job->last_mask, job->b_ring);
            a8_compute_strip_batch(
                job->a_pass, job->b_ring,
                job->c_acc != NULL ? job->c_acc + j0 : NULL, job->ldc_acc,
                job->c_i32 != NULL ? job->c_i32 + j0 : NULL,
                job->c_f32 != NULL ? job->c_f32 + j0 : NULL, job->ldc_out,
                job->row_scales, job->w_scale, job->m_slab, nc, job->kq_pad,
                job->to_f32, job->load_acc, job->final_pass, job->stream_c);
        }
        return;
    }

    if (idx >= job->engines) {
        const uint32_t hid = idx - job->engines;
        if (hid == 0u) {
            // Dedicated 2-bit -> int8 B-panel unpacker streaming into ring.
            for (size_t s = 0; s < job->nstrips; s++) {
                if (s >= A8_RING_SLOTS) {
                    const size_t need = s - A8_RING_SLOTS + 1u;
                    for (uint32_t e = 0; e < job->engines; e++) {
                        wait_ge_size(&job->ring_done[e].v, need);
                    }
                }
                const size_t j0 = s * job->strip_cols;
                const size_t nc = job->n - j0 < job->strip_cols
                                      ? job->n - j0
                                      : job->strip_cols;
                const size_t slot = s & (A8_RING_SLOTS - 1u);
                unpack_w_to_smopa_strip(
                    job->w_pos, job->w_neg, job->ldw, j0, nc, job->p0_w,
                    job->kc, job->mask_last, job->last_mask,
                    job->b_ring + slot * job->b_strip_bytes);
                atomic_store_explicit(&job->ring_ready[slot].v, s + 1u,
                                      memory_order_release);
            }
        } else {
            // Helper threads pack A macro-blocks in parallel.
            for (size_t mb = 0; mb < job->nmb; mb++) {
                const size_t target =
                    (hid & 1u) != 0u ? mb : (job->nmb - 1u - mb);
                if (try_claim_u8(job->a_state, target)) {
                    a8_pack_mb(job, target);
                    atomic_store_explicit(&job->a_state[target], 2,
                                          memory_order_release);
                }
            }
        }
        return;
    }

    // SME2 engine thread (idx == 0 or 1).
    const size_t blk_bytes = job->kq_pad * 128u;
    for (size_t s = 0; s < job->nstrips; s++) {
        const size_t j0 = s * job->strip_cols;
        const size_t nc =
            job->n - j0 < job->strip_cols ? job->n - j0 : job->strip_cols;
        const size_t slot = s & (A8_RING_SLOTS - 1u);
        wait_ge_size(&job->ring_ready[slot].v, s + 1u);
        const int8_t *bp = job->b_ring + slot * job->b_strip_bytes;

        size_t mb = 0;
        while ((idx == 0u ? claim_lo : claim_hi)(&job->strip_claim[s], &mb)) {
            if (atomic_load_explicit(&job->a_state[mb], memory_order_acquire) !=
                2) {
                if (try_claim_u8(job->a_state, mb)) {
                    a8_pack_mb(job, mb);
                    atomic_store_explicit(&job->a_state[mb], 2,
                                          memory_order_release);
                } else {
                    wait_eq_u8(&job->a_state[mb], 2);
                }
            }
            const uint32_t r0 = (uint32_t)(mb * job->mb_rows);
            const uint32_t rows = job->m_slab - r0 < job->mb_rows
                                      ? job->m_slab - r0
                                      : (uint32_t)job->mb_rows;
            a8_compute_strip_batch(
                job->a_pass + (size_t)(r0 / SQUARE) * blk_bytes, bp,
                job->c_acc != NULL ? job->c_acc + (size_t)r0 * job->ldc_acc + j0
                                   : NULL,
                job->ldc_acc,
                job->c_i32 != NULL ? job->c_i32 + (size_t)r0 * job->ldc_out + j0
                                   : NULL,
                job->c_f32 != NULL ? job->c_f32 + (size_t)r0 * job->ldc_out + j0
                                   : NULL,
                job->ldc_out,
                job->row_scales != NULL ? job->row_scales + r0 : NULL,
                job->w_scale, rows, nc, job->kq_pad, job->to_f32, job->load_acc,
                job->final_pass, job->stream_c);
        }
        atomic_store_explicit(&job->ring_done[idx].v, s + 1u,
                              memory_order_release);
    }
}

typedef struct a8_col_job {
    const int8_t *a_packed;
    const uint32_t *w_pos;
    const uint32_t *w_neg;
    const float *row_scales;
    float w_scale;
    int32_t *c_acc;
    int32_t *c_i32;
    float *c_f32;
    size_t ldw, ldc_acc, ldc_out;
    uint32_t m_slab, n;
    size_t p0_w, kc, kq_pad;
    int mask_last;
    uint32_t last_mask;
    int to_f32, load_acc, final_pass;
    uint32_t parts;
    int8_t *b_scratch;
    size_t b_strip_bytes;
    size_t strip_cols;
} a8_col_job;

static void a8_col_part(void *ctx, uint32_t idx)
{
    const a8_col_job *job = ctx;
    const size_t nblocks = (job->n + SQUARE - 1u) / SQUARE;
    const size_t j_begin = (nblocks * idx / job->parts) * SQUARE;
    size_t j_end = (nblocks * (idx + 1u) / job->parts) * SQUARE;
    if (j_end > job->n) {
        j_end = job->n;
    }
    if (j_begin >= j_end) {
        return;
    }
    int8_t *bbuf = job->b_scratch + (size_t)idx * job->b_strip_bytes;
    for (size_t j0 = j_begin; j0 < j_end; j0 += job->strip_cols) {
        const size_t nc =
            j_end - j0 < job->strip_cols ? j_end - j0 : job->strip_cols;
        unpack_w_to_smopa_strip(job->w_pos, job->w_neg, job->ldw, j0, nc,
                                job->p0_w, job->kc, job->mask_last,
                                job->last_mask, bbuf);
        a8_compute_strip_batch(
            job->a_packed, bbuf, job->c_acc != NULL ? job->c_acc + j0 : NULL,
            job->ldc_acc, job->c_i32 != NULL ? job->c_i32 + j0 : NULL,
            job->c_f32 != NULL ? job->c_f32 + j0 : NULL, job->ldc_out,
            job->row_scales, job->w_scale, job->m_slab, nc, job->kq_pad,
            job->to_f32, job->load_acc, job->final_pass, 0);
    }
}

static bm_status run_sme_w158a8(uint32_t m, uint32_t n, uint32_t k,
                                const int8_t *a, uint32_t lda,
                                const uint32_t *w_pos, const uint32_t *w_neg,
                                uint32_t ldw, const float *row_scales,
                                float w_scale, int to_f32, int32_t *c_i32,
                                float *c_f32, uint32_t ldc, uint32_t threads)
{
    const uint32_t last_mask = tail_mask_for_k(k);
    const int has_rem = (k & 31u) != 0u;
    const size_t kc_max = k < A8_KC ? (size_t)k : (size_t)A8_KC;
    const int multi_pass = ((size_t)k > kc_max);

    const size_t strip_cols = A8_STRIP_COLS;
    const size_t nstrips = (n + strip_cols - 1u) / strip_cols;
    const size_t kq_max = (kc_max + 3u) / 4u;
    const size_t b_strip_bytes = (strip_cols / SQUARE) * kq_max * 128u;

    size_t max_m_for_a = A8_MAX_A_PASS / (kq_max * 4u);
    if (max_m_for_a < SQUARE) {
        max_m_for_a = SQUARE;
    }
    max_m_for_a = (max_m_for_a / SQUARE) * SQUARE;
    size_t max_m_slab = m;
    if (max_m_slab > max_m_for_a) {
        max_m_slab = max_m_for_a;
    }
    if (multi_pass && to_f32) {
        size_t max_m_c = C_ACC_MAX_ELEMS / n;
        if (max_m_c < SQUARE) {
            max_m_c = SQUARE;
        }
        max_m_c = (max_m_c / SQUARE) * SQUARE;
        if (max_m_slab > max_m_c) {
            max_m_slab = max_m_c;
        }
    }

    const uint32_t engines =
        (threads == 1u || (2.0 * (double)m * n * k < 4.0e6)) ? 1u : 2u;
    const uint32_t pc = perf_core_count();
    const uint32_t avail_helpers = pc > 2u ? pc - 2u : 0u;
    const int use_pipe =
        (engines == 2u && max_m_slab >= 64u && nstrips <= MAX_STRIPS &&
         avail_helpers >= 1u && (threads == 0u || threads >= 3u));

    const size_t m_slab_pad = pad_up(max_m_slab, SQUARE);
    const size_t a_pass_bytes = (m_slab_pad / SQUARE) * kq_max * 128u;
    const size_t b_buf_bytes =
        use_pipe ? A8_RING_SLOTS * b_strip_bytes : (size_t)engines * b_strip_bytes;
    const size_t c_acc_bytes =
        (multi_pass && to_f32) ? (size_t)max_m_slab * n * sizeof(int32_t) : 0u;

    const size_t off_b = pad_up(a_pass_bytes, 128u);
    const size_t off_c = pad_up(off_b + b_buf_bytes, 128u);
    scratch_lease lease = scratch_acquire(off_c + c_acc_bytes);
    if (lease.ptr == NULL) {
        return BM_ERR_MEMORY;
    }

    int8_t *a_pass = (int8_t *)lease.ptr;
    int8_t *b_buf = (int8_t *)((uint8_t *)lease.ptr + off_b);
    int32_t *c_acc_tmp =
        c_acc_bytes > 0u ? (int32_t *)((uint8_t *)lease.ptr + off_c) : NULL;
    const int stream_c =
        !multi_pass && ((size_t)m * n * 4u >= STREAM_C_BYTES) &&
        ((ldc & 15u) == 0u);

    for (uint32_t m0 = 0; m0 < m; m0 += (uint32_t)max_m_slab) {
        const uint32_t m_slab =
            m - m0 < max_m_slab ? m - m0 : (uint32_t)max_m_slab;
        int32_t *c_acc_slab =
            to_f32 ? c_acc_tmp : (c_i32 + (size_t)m0 * ldc);
        const size_t ldc_acc = to_f32 ? (size_t)n : (size_t)ldc;

        for (size_t k0 = 0; k0 < k; k0 += kc_max) {
            const size_t kc = k - k0 < kc_max ? k - k0 : kc_max;
            const size_t p0_w = k0 / 32u;
            const size_t kq_pad = (kc + 3u) / 4u;
            const int load_acc = (k0 > 0u);
            const int final_pass = (k0 + kc >= k);
            const int mask_last = final_pass && has_rem;

            if (use_pipe && m_slab >= 64u) {
                size_t mb_blocks = A8_MB_BLOCKS;
                const size_t m_blocks = (m_slab + SQUARE - 1u) / SQUARE;
                while (mb_blocks > 1u && m_blocks < mb_blocks * 4u) {
                    mb_blocks /= 2u;
                }
                while ((m_blocks + mb_blocks - 1u) / mb_blocks >
                       MAX_MACRO_BLOCKS) {
                    mb_blocks *= 2u;
                }
                const size_t mb_rows = mb_blocks * SQUARE;
                const size_t nmb = (m_slab + mb_rows - 1u) / mb_rows;
                uint32_t helpers =
                    threads == 0u
                        ? (avail_helpers >= 3u ? 3u : avail_helpers)
                        : (threads - 2u < 3u ? threads - 2u : 3u);

                a8_pipe_job job;
                job.a = a + (size_t)m0 * lda;
                job.w_pos = w_pos;
                job.w_neg = w_neg;
                job.row_scales = row_scales != NULL ? row_scales + m0 : NULL;
                job.w_scale = w_scale;
                job.c_acc = c_acc_slab;
                job.c_i32 = c_i32 != NULL ? c_i32 + (size_t)m0 * ldc : NULL;
                job.c_f32 = c_f32 != NULL ? c_f32 + (size_t)m0 * ldc : NULL;
                job.lda = lda;
                job.ldw = ldw;
                job.ldc_acc = ldc_acc;
                job.ldc_out = ldc;
                job.m_slab = m_slab;
                job.n = n;
                job.k0 = k0;
                job.kc = kc;
                job.p0_w = p0_w;
                job.kq_pad = kq_pad;
                job.mask_last = mask_last;
                job.last_mask = last_mask;
                job.to_f32 = to_f32;
                job.load_acc = load_acc;
                job.final_pass = final_pass;
                job.stream_c = stream_c;
                job.strip_cols = strip_cols;
                job.nstrips = nstrips;
                job.mb_rows = mb_rows;
                job.nmb = nmb;
                job.engines = 2u;
                job.helpers = helpers;
                job.total_parts = 2u + helpers;
                job.at_once = 1u;
                job.a_pass = a_pass;
                job.b_ring = b_buf;
                job.b_strip_bytes = b_strip_bytes;

                for (size_t b = 0; b < nmb; b++) {
                    atomic_init(&job.a_state[b], 0);
                }
                for (size_t s = 0; s < nstrips; s++) {
                    atomic_init(&job.strip_claim[s], (uint64_t)nmb << 32);
                }
                for (uint32_t sl = 0; sl < A8_RING_SLOTS; sl++) {
                    atomic_init(&job.ring_ready[sl].v, 0u);
                }
                atomic_init(&job.ring_done[0].v, 0u);
                atomic_init(&job.ring_done[1].v, 0u);

                bm_sme_pool_run_report(a8_pipe_part, &job, job.total_parts,
                                       &job.at_once);
                continue;
            }

            const size_t blk_bytes = kq_pad * 128u;
            for (uint32_t r = 0; r < m_slab; r += SQUARE) {
                const uint32_t br = m_slab - r < SQUARE ? m_slab - r : SQUARE;
                pack_a8_block_neon(a + (size_t)(m0 + r) * lda, lda, br, k0, kc,
                                   a_pass + (size_t)(r / SQUARE) * blk_bytes);
            }
            const uint32_t col_parts = (engines == 2u && n >= 64u) ? 2u : 1u;
            a8_col_job cj = {
                .a_packed = a_pass,
                .w_pos = w_pos,
                .w_neg = w_neg,
                .row_scales = row_scales != NULL ? row_scales + m0 : NULL,
                .w_scale = w_scale,
                .c_acc = c_acc_slab,
                .c_i32 = c_i32 != NULL ? c_i32 + (size_t)m0 * ldc : NULL,
                .c_f32 = c_f32 != NULL ? c_f32 + (size_t)m0 * ldc : NULL,
                .ldw = ldw,
                .ldc_acc = ldc_acc,
                .ldc_out = ldc,
                .m_slab = m_slab,
                .n = n,
                .p0_w = p0_w,
                .kc = kc,
                .kq_pad = kq_pad,
                .mask_last = mask_last,
                .last_mask = last_mask,
                .to_f32 = to_f32,
                .load_acc = load_acc,
                .final_pass = final_pass,
                .parts = col_parts,
                .b_scratch = b_buf,
                .b_strip_bytes = b_strip_bytes,
                .strip_cols = strip_cols,
            };
            bm_sme_pool_run(a8_col_part, &cj, col_parts);
        }
    }

    scratch_release(&lease);
    return BM_OK;
}

// ============================================================================
// Public CPU entry points + validation
// ============================================================================

static bm_status dispatch_cpu_bitnet(uint32_t m, uint32_t n, uint32_t k,
                                     const int8_t *a, uint32_t lda,
                                     const uint32_t *w_pos,
                                     const uint32_t *w_neg, uint32_t ldw,
                                     const int32_t *w_sum,
                                     const float *row_scales, float w_scale,
                                     int to_f32, int is_a4, int32_t *c_i32,
                                     float *c_f32, uint32_t ldc,
                                     uint32_t threads)
{
    if (threads > BM_BITNET_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    const size_t kw = bm_bitnet_k_words(k);
    if (lda < k || ldw < kw || ldc < n) {
        return BM_ERR_ARG;
    }
    if (m == 0u || n == 0u) {
        return BM_OK;
    }
    if ((to_f32 && c_f32 == NULL) || (!to_f32 && c_i32 == NULL)) {
        return BM_ERR_ARG;
    }
    size_t chk = 0;
    if (mul_overflow_size((size_t)m, (size_t)ldc, &chk) ||
        mul_overflow_size(chk, 4u, &chk)) {
        return BM_ERR_RANGE;
    }
    if (k == 0u) {
        for (uint32_t i = 0; i < m; i++) {
            if (to_f32) {
                memset(c_f32 + (size_t)i * ldc, 0, (size_t)n * sizeof(float));
            } else {
                memset(c_i32 + (size_t)i * ldc, 0, (size_t)n * sizeof(int32_t));
            }
        }
        return BM_OK;
    }
    if (a == NULL || w_pos == NULL || w_neg == NULL) {
        return BM_ERR_ARG;
    }
    if (mul_overflow_size((size_t)m, (size_t)lda, &chk) ||
        mul_overflow_size((size_t)n, (size_t)ldw, &chk) ||
        mul_overflow_size(chk, sizeof(uint32_t), &chk)) {
        return BM_ERR_RANGE;
    }

    const uint32_t neon_max_m =
        is_a4 ? NEON_DECODE_MAX_M_A4 : NEON_DECODE_MAX_M_A8;
    const int use_sme =
        m > neon_max_m &&
        (is_a4 ? bm_sme_bi32_present() : bm_sme_i8_present());

    if (!use_sme) {
        uint32_t parts = threads != 0u ? threads
                                       : bm_sme_bitnet_default_threads(m, n, k);
        if (parts > n) {
            parts = n;
        }
        if (parts < 1u) {
            parts = 1u;
        }
        uint32_t stack_ap[4096];
        scratch_lease lease = {.ptr = NULL, .slot = -1};
        uint32_t *ap = NULL;
        if (is_a4) {
            size_t need_words = 0;
            if (mul_overflow_size((size_t)m * 4u, kw, &need_words)) {
                return BM_ERR_RANGE;
            }
            if (need_words <= 4096u) {
                ap = stack_ap;
            } else {
                size_t need_bytes = 0;
                if (mul_overflow_size(need_words, sizeof(uint32_t),
                                      &need_bytes)) {
                    return BM_ERR_RANGE;
                }
                lease = scratch_acquire(need_bytes);
                if (lease.ptr == NULL) {
                    return BM_ERR_MEMORY;
                }
                ap = lease.ptr;
            }
            slice_a4_row_packed(a, lda, m, k, ap);
        }
        neon_decode_job job = {
            .m = m,
            .n = n,
            .k = k,
            .lda = lda,
            .ldw = ldw,
            .ldc = ldc,
            .kw = kw,
            .full_words = k / 32u,
            .last_mask = tail_mask_for_k(k),
            .has_rem = (k & 31u) != 0u,
            .a = a,
            .a_planes = ap,
            .w_pos = w_pos,
            .w_neg = w_neg,
            .row_scales = row_scales,
            .w_scale = w_scale,
            .to_f32 = to_f32,
            .c_i32 = c_i32,
            .c_f32 = c_f32,
            .parts = parts,
        };
        bm_sme_pool_run(is_a4 ? neon_pop4_part : neon_sdot_part, &job, parts);
        scratch_release(&lease);
        return BM_OK;
    }

    if (is_a4) {
        return run_sme_w158a4(m, n, k, a, lda, w_pos, w_neg, ldw, w_sum,
                              row_scales, w_scale, to_f32, c_i32, c_f32, ldc,
                              threads);
    }
    return run_sme_w158a8(m, n, k, a, lda, w_pos, w_neg, ldw, row_scales,
                          w_scale, to_f32, c_i32, c_f32, ldc, threads);
}

bm_status bm_sme_bitnet_w158a8_i32(uint32_t m, uint32_t n, uint32_t k,
                                   const int8_t *a, uint32_t lda,
                                   const uint32_t *w_pos, const uint32_t *w_neg,
                                   uint32_t ldw, int32_t *c, uint32_t ldc,
                                   uint32_t threads)
{
    return dispatch_cpu_bitnet(m, n, k, a, lda, w_pos, w_neg, ldw, NULL, NULL,
                               1.0f, 0, 0, c, NULL, ldc, threads);
}

bm_status bm_sme_bitnet_w158a8_f32(uint32_t m, uint32_t n, uint32_t k,
                                   const int8_t *a, uint32_t lda,
                                   const uint32_t *w_pos, const uint32_t *w_neg,
                                   uint32_t ldw, const float *row_scales,
                                   float w_scale, float *c, uint32_t ldc,
                                   uint32_t threads)
{
    return dispatch_cpu_bitnet(m, n, k, a, lda, w_pos, w_neg, ldw, NULL,
                               row_scales, w_scale, 1, 0, NULL, c, ldc,
                               threads);
}

bm_status bm_sme_bitnet_w158a4_i32(uint32_t m, uint32_t n, uint32_t k,
                                   const int8_t *a, uint32_t lda,
                                   const uint32_t *w_pos, const uint32_t *w_neg,
                                   uint32_t ldw, const int32_t *w_sum,
                                   int32_t *c, uint32_t ldc, uint32_t threads)
{
    return dispatch_cpu_bitnet(m, n, k, a, lda, w_pos, w_neg, ldw, w_sum, NULL,
                               1.0f, 0, 1, c, NULL, ldc, threads);
}

bm_status bm_sme_bitnet_w158a4_f32(uint32_t m, uint32_t n, uint32_t k,
                                   const int8_t *a, uint32_t lda,
                                   const uint32_t *w_pos, const uint32_t *w_neg,
                                   uint32_t ldw, const int32_t *w_sum,
                                   const float *row_scales, float w_scale,
                                   float *c, uint32_t ldc, uint32_t threads)
{
    return dispatch_cpu_bitnet(m, n, k, a, lda, w_pos, w_neg, ldw, w_sum,
                               row_scales, w_scale, 1, 1, NULL, c, ldc,
                               threads);
}
