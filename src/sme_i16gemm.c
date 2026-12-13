// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <arm_sme.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#include <sched.h>
#endif
#endif

#include <baremetal/sme.h>

#include "sme_pool.h"

// Common constants, feature probes, 128-byte-aligned scratch cache, and waits.

#define SCRATCH_MAX_BYTES (48u << 20)
#define MAX_DYN_STRIPS 64u
#define MAX_DYN_BLOCKS 256u
#define MAX_BURST_HELPERS 3u
#define RAMP0_COLS 128u
#define TALL_MAX_STRIPS 16u
#define TALL_MB 16u
#define CHUNKS_PER_PART 4u

typedef struct {
    _Alignas(128) _Atomic size_t v;
} padded_atomic_size;

typedef struct {
    _Alignas(128) _Atomic uint32_t v;
} padded_atomic_u32;

static int sysctl_int(const char *name)
{
    int value = 0;
    size_t size = sizeof value;
    if (sysctlbyname(name, &value, &size, NULL, 0) != 0) {
        return 0;
    }
    return value;
}

int bm_sme_i16i32_present(void)
{
    static _Atomic int known;
    int value = atomic_load_explicit(&known, memory_order_relaxed);
    if (value == 0) {
        const int ok = bm_sme_present() &&
                       (sysctl_int("hw.optional.arm.SME_I16I32") == 1 ||
                        sysctl_int("hw.optional.arm.FEAT_SME_I16I32") == 1);
        value = ok ? 2 : 1;
        atomic_store_explicit(&known, value, memory_order_relaxed);
    }
    return value == 2;
}

int bm_sme_i16i64_present(void)
{
    static _Atomic int known;
    int value = atomic_load_explicit(&known, memory_order_relaxed);
    if (value == 0) {
        const int ok = bm_sme_present() &&
                       (sysctl_int("hw.optional.arm.FEAT_SME_I16I64") == 1 ||
                        sysctl_int("hw.optional.arm.SME_I16I64") == 1);
        value = ok ? 2 : 1;
        atomic_store_explicit(&known, value, memory_order_relaxed);
    }
    return value == 2;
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
        cores = 2;
    } else {
        cores = raw < BM_SME_MAX_THREADS ? (uint32_t)raw : BM_SME_MAX_THREADS;
    }
    atomic_store_explicit(&cached, cores, memory_order_relaxed);
    return cores;
}

typedef struct {
    void *ptr;
    size_t cap;
} i16_scratch_slot;

static pthread_mutex_t scratch_mu = PTHREAD_MUTEX_INITIALIZER;
static i16_scratch_slot scratch_slots[2];

static void *i16_scratch_alloc(size_t bytes, size_t *out_cap)
{
    if (bytes > SIZE_MAX - 16384u) {
        return NULL;
    }
    size_t cap = bytes + 16u;
    if (cap >= 16384u) {
        cap = (cap + 16383u) & ~(size_t)16383u;
    } else if (cap < 2048u) {
        cap = 2048u;
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 128u, cap) != 0) {
        return NULL;
    }
    *out_cap = cap;
    return raw;
}

static void *i16_scratch_acquire(size_t bytes, size_t *out_cap)
{
    void *ptr = NULL;
    size_t cap = 0;
    if (pthread_mutex_trylock(&scratch_mu) == 0) {
        int pick = -1;
        if (scratch_slots[0].ptr != NULL && scratch_slots[0].cap >= bytes) {
            pick = 0;
        }
        if (scratch_slots[1].ptr != NULL && scratch_slots[1].cap >= bytes &&
            (pick < 0 || scratch_slots[1].cap < scratch_slots[0].cap)) {
            pick = 1;
        }
        if (pick < 0 && bytes <= SCRATCH_MAX_BYTES) {
            if (scratch_slots[0].ptr != NULL && scratch_slots[1].ptr != NULL) {
                pick = scratch_slots[0].cap <= scratch_slots[1].cap ? 0 : 1;
            } else if (scratch_slots[0].ptr != NULL) {
                pick = 0;
            } else if (scratch_slots[1].ptr != NULL) {
                pick = 1;
            }
        }
        if (pick >= 0) {
            ptr = scratch_slots[pick].ptr;
            cap = scratch_slots[pick].cap;
            scratch_slots[pick].ptr = NULL;
            scratch_slots[pick].cap = 0;
        }
        pthread_mutex_unlock(&scratch_mu);
    }
    if (ptr != NULL) {
        if (cap >= bytes) {
            *out_cap = cap;
            return ptr;
        }
        free(ptr);
    }
    return i16_scratch_alloc(bytes, out_cap);
}

static void i16_scratch_release(void *ptr, size_t cap)
{
    if (ptr == NULL) {
        return;
    }
    void *evict = ptr;
    if (cap <= SCRATCH_MAX_BYTES && pthread_mutex_trylock(&scratch_mu) == 0) {
        if (scratch_slots[0].ptr == NULL) {
            scratch_slots[0].ptr = ptr;
            scratch_slots[0].cap = cap;
            evict = NULL;
        } else if (scratch_slots[1].ptr == NULL) {
            scratch_slots[1].ptr = ptr;
            scratch_slots[1].cap = cap;
            evict = NULL;
        } else {
            const int smaller =
                scratch_slots[0].cap <= scratch_slots[1].cap ? 0 : 1;
            if (cap > scratch_slots[smaller].cap) {
                evict = scratch_slots[smaller].ptr;
                scratch_slots[smaller].ptr = ptr;
                scratch_slots[smaller].cap = cap;
            }
        }
        pthread_mutex_unlock(&scratch_mu);
    }
    free(evict);
}

__attribute__((destructor)) static void i16_scratch_fini(void)
{
    pthread_mutex_lock(&scratch_mu);
    for (int i = 0; i < 2; i++) {
        free(scratch_slots[i].ptr);
        scratch_slots[i].ptr = NULL;
        scratch_slots[i].cap = 0;
    }
    pthread_mutex_unlock(&scratch_mu);
}

static inline __attribute__((always_inline)) size_t
pad_even(size_t k) __arm_streaming_compatible
{
    return (k + 1u) & ~(size_t)1u;
}

static inline __attribute__((always_inline)) size_t
pad_quad(size_t k) __arm_streaming_compatible
{
    return (k + 3u) & ~(size_t)3u;
}

static inline int claim_lo(_Atomic uint64_t *range, size_t *blk)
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
            *blk = lo;
            return 1;
        }
    }
}

static inline int claim_hi(_Atomic uint64_t *range, size_t *blk)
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
            *blk = hi - 1u;
            return 1;
        }
    }
}

static inline uint32_t claim_lo2(_Atomic uint64_t *range, size_t *blk)
{
    uint64_t cur = atomic_load_explicit(range, memory_order_relaxed);
    for (;;) {
        const uint32_t lo = (uint32_t)cur;
        const uint32_t hi = (uint32_t)(cur >> 32);
        if (lo >= hi) {
            return 0;
        }
        const uint32_t take = hi - lo >= 2u ? 2u : 1u;
        const uint64_t next = (uint64_t)(lo + take) | ((uint64_t)hi << 32);
        if (atomic_compare_exchange_weak_explicit(
                range, &cur, next, memory_order_relaxed,
                memory_order_relaxed)) {
            *blk = lo;
            return take;
        }
    }
}

static inline uint32_t claim_hi2(_Atomic uint64_t *range, size_t *blk)
{
    uint64_t cur = atomic_load_explicit(range, memory_order_relaxed);
    for (;;) {
        const uint32_t lo = (uint32_t)cur;
        const uint32_t hi = (uint32_t)(cur >> 32);
        if (lo >= hi) {
            return 0;
        }
        const uint32_t take = hi - lo >= 2u ? 2u : 1u;
        const uint64_t next = (uint64_t)lo | ((uint64_t)(hi - take) << 32);
        if (atomic_compare_exchange_weak_explicit(
                range, &cur, next, memory_order_relaxed,
                memory_order_relaxed)) {
            *blk = hi - take;
            return take;
        }
    }
}

static inline void wait_ge_size(_Atomic size_t *addr, size_t target)
{
    while (atomic_load_explicit(addr, memory_order_acquire) < target) {
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
        sched_yield();
        continue;
#endif
#endif
        uint64_t v;
        __asm__ volatile("ldaxr %0, [%1]\n\t"
                         "cmp %0, %2\n\t"
                         "b.hs 1f\n\t"
                         "wfe\n\t"
                         "1:\n\t"
                         "clrex"
                         : "=&r"(v)
                         : "r"(addr), "r"((uint64_t)target)
                         : "cc", "memory");
    }
}

static inline void wait_ge_u32(_Atomic uint32_t *addr, uint32_t target)
{
    while (atomic_load_explicit(addr, memory_order_acquire) < target) {
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
        sched_yield();
        continue;
#endif
#endif
        uint32_t v;
        __asm__ volatile("ldaxr %w0, [%1]\n\t"
                         "cmp %w0, %w2\n\t"
                         "b.hs 1f\n\t"
                         "wfe\n\t"
                         "1:\n\t"
                         "clrex"
                         : "=&r"(v)
                         : "r"(addr), "r"(target)
                         : "cc", "memory");
    }
}

static inline void spin_pause(void)
{
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    sched_yield();
    return;
#endif
#endif
    __asm__ volatile("yield");
}

static inline int try_claim_a(_Atomic uint8_t *a_state, size_t b)
{
    uint8_t zero = 0;
    return atomic_load_explicit(&a_state[b], memory_order_relaxed) == 0 &&
           atomic_compare_exchange_strong_explicit(
               &a_state[b], &zero, 1, memory_order_relaxed,
               memory_order_relaxed);
}

static inline void panel_slice_aligned(size_t cols, uint32_t slice,
                                       uint32_t slices, size_t align,
                                       size_t *lo, size_t *hi)
{
    const size_t blks = (cols + align - 1u) / align;
    const size_t b0 = (size_t)slice * blks / slices;
    const size_t b1 = (size_t)(slice + 1u) * blks / slices;
    *lo = b0 * align;
    const size_t end = b1 * align;
    *hi = end < cols ? end : cols;
}

// ============================================================================
// Engine 1: bm_sme_i16gemm_i32 (FEAT_SME_I16I32, SMOPA.S, ZA32 1x4 MR=16 NR=64)
// ============================================================================

#define I32_TILE 16u
#define I32_MR 16u
#define I32_NR 64u
#define I32_PACK_AHEAD 128u

#define I32_KC_WIDE 2048u
#define I32_NARROW_COLS 64u
#define I32_NARROW_KC 2048u
#define I32_NARROW_K_MAX 32u

#define I32_KCMAX 2048u
#define I32_KCMAX_BIG 4096u
#define I32_KC_DEEP 8192u
#define I32_NC 1024u
#define I32_PANEL_I16 2097152u
#define I32_RING_PANEL_I16 1048576u
#define I32_BIG_PANEL_I16 4194304u
#define I32_BIG_B_BYTES (32u << 20)
#define I32_STREAM_C_BYTES (48u << 20)
#define I32_A_PASS_I16 33554432u
#define I32_FAST_PACK_A_BYTES (16u << 20)
#define I32_SHARE_I16 131072u

#define I32_AHEAD_MIN_OPS 0.75e9
#define I32_AHEAD_MIN_B_BYTES (512u << 10)
#define I32_AHEAD_BLOCKS 64u
#define I32_AHEAD_WIDE_BLOCKS 128u
#define I32_AHEAD_MIN_COLS 768u
#define I32_WIDE_ROW_SPLIT_MIN_M 128u

#define I32_TALL_MAX_B_I16 8388608u
#define I32_TALL_STRIP_I16 1048576u
#define I32_TALL_STRIP_DEEP_I16 2097152u

#define I32_COL_AHEAD_MIN_COLS 1024u
#define I32_COL_AHEAD_MIN_B (2u << 20)
#define I32_COL_AHEAD_STRIP_I16 524288u

#define I32_THIN_MAX_M 64u
#define I32_THIN_KC 1024u
#define I32_THIN_A_MAX_I16 8388608u
#define I32_SMALL_1T_I16 32768u

#define I32_PACK_B_GROUP 2u

typedef struct i32_job {
    size_t m, n, k;
    const int16_t *a, *b;
    int32_t *c;
    uint32_t parts;
    int split_rows;
    int fast_pack_a;
    int tall_ahead;
    int col_ahead;
    int thin_unpacked;
    int16_t *thin_ap_shared;
    size_t thin_m_pad;
    size_t thin_chunk_cols;
    uint32_t thin_nchunks;
    _Alignas(128) _Atomic uint32_t thin_next_chunk;
    size_t tall_mb;
    size_t tall_ng;
    size_t tall_slot_i16;
    int16_t *tall_a_ring;
    int16_t *tall_b_pass;
    _Alignas(128) _Atomic uint32_t tall_b_ready[TALL_MAX_STRIPS];
    _Alignas(128) _Atomic uint64_t tall_claim[2][TALL_MAX_STRIPS];
    padded_atomic_size col_slot_ready[2][2];
    padded_atomic_u32 col_pack_cnt[2][2];
    uint32_t chunks_per_part;
    size_t chunk_blocks;
    size_t blocks;
    _Atomic uint32_t claimed[BM_SME_MAX_THREADS];
    size_t kc, nc, nc0;
    int16_t *packs;
    size_t pack_i16;
    int16_t *a_pass_base;
    size_t a_pass_stride;
    int merge;
    uint32_t at_once;
    int16_t *shared_panel;
    size_t panel_i16;
    uint32_t packers;
    bm_sme_barrier bar;
    _Atomic size_t panel_ready;
    padded_atomic_size part_done[BM_SME_MAX_THREADS];
    _Atomic uint32_t b0_done_cnt;
    _Atomic uint8_t a_state[MAX_DYN_BLOCKS];
    _Atomic uint64_t strip_claim[MAX_DYN_STRIPS];
} i32_job;

typedef struct i32_gemv_job {
    size_t m, n, k;
    const int16_t *a, *b;
    int32_t *c;
    int32_t *partials;
    size_t partial_stride;
    uint32_t parts;
} i32_gemv_job;

// Normal-mode NEON exact int16 -> int32 matrix-vector product (n == 1).
// Scalar accumulation uses uint32_t for modular two's-complement wrap with
// zero signed-overflow undefined behavior.
static void i32_gemv_n1_part(void *ctx, uint32_t index)
{
    const i32_gemv_job *job = ctx;
    const size_t m = job->m, k = job->k;
    const size_t blks = (m + 3u) / 4u;
    const size_t r0 = ((size_t)index * blks / job->parts) * 4u;
    size_t r1 = ((size_t)(index + 1u) * blks / job->parts) * 4u;
    if (r1 > m) {
        r1 = m;
    }
    const int16_t *b = job->b;
    size_t i = r0;
    for (; i + 4u <= r1; i += 4u) {
        const int16_t *a0 = job->a + (i + 0u) * k;
        const int16_t *a1 = job->a + (i + 1u) * k;
        const int16_t *a2 = job->a + (i + 2u) * k;
        const int16_t *a3 = job->a + (i + 3u) * k;
        int32x4_t s0l = vdupq_n_s32(0), s0h = vdupq_n_s32(0);
        int32x4_t s1l = vdupq_n_s32(0), s1h = vdupq_n_s32(0);
        int32x4_t s2l = vdupq_n_s32(0), s2h = vdupq_n_s32(0);
        int32x4_t s3l = vdupq_n_s32(0), s3h = vdupq_n_s32(0);
        size_t p = 0;
        for (; p + 16u <= k; p += 16u) {
            const int16x8_t b0 = vld1q_s16(b + p);
            const int16x8_t b1 = vld1q_s16(b + p + 8);
            const int16x8_t x00 = vld1q_s16(a0 + p);
            const int16x8_t x01 = vld1q_s16(a0 + p + 8);
            s0l = vmlal_s16(s0l, vget_low_s16(x00), vget_low_s16(b0));
            s0h = vmlal_high_s16(s0h, x00, b0);
            s0l = vmlal_s16(s0l, vget_low_s16(x01), vget_low_s16(b1));
            s0h = vmlal_high_s16(s0h, x01, b1);

            const int16x8_t x10 = vld1q_s16(a1 + p);
            const int16x8_t x11 = vld1q_s16(a1 + p + 8);
            s1l = vmlal_s16(s1l, vget_low_s16(x10), vget_low_s16(b0));
            s1h = vmlal_high_s16(s1h, x10, b0);
            s1l = vmlal_s16(s1l, vget_low_s16(x11), vget_low_s16(b1));
            s1h = vmlal_high_s16(s1h, x11, b1);

            const int16x8_t x20 = vld1q_s16(a2 + p);
            const int16x8_t x21 = vld1q_s16(a2 + p + 8);
            s2l = vmlal_s16(s2l, vget_low_s16(x20), vget_low_s16(b0));
            s2h = vmlal_high_s16(s2h, x20, b0);
            s2l = vmlal_s16(s2l, vget_low_s16(x21), vget_low_s16(b1));
            s2h = vmlal_high_s16(s2h, x21, b1);

            const int16x8_t x30 = vld1q_s16(a3 + p);
            const int16x8_t x31 = vld1q_s16(a3 + p + 8);
            s3l = vmlal_s16(s3l, vget_low_s16(x30), vget_low_s16(b0));
            s3h = vmlal_high_s16(s3h, x30, b0);
            s3l = vmlal_s16(s3l, vget_low_s16(x31), vget_low_s16(b1));
            s3h = vmlal_high_s16(s3h, x31, b1);
        }
        uint32_t acc0 = vaddvq_u32(vaddq_u32(vreinterpretq_u32_s32(s0l),
                                             vreinterpretq_u32_s32(s0h)));
        uint32_t acc1 = vaddvq_u32(vaddq_u32(vreinterpretq_u32_s32(s1l),
                                             vreinterpretq_u32_s32(s1h)));
        uint32_t acc2 = vaddvq_u32(vaddq_u32(vreinterpretq_u32_s32(s2l),
                                             vreinterpretq_u32_s32(s2h)));
        uint32_t acc3 = vaddvq_u32(vaddq_u32(vreinterpretq_u32_s32(s3l),
                                             vreinterpretq_u32_s32(s3h)));
        for (; p < k; p++) {
            const int32_t bv = b[p];
            acc0 += (uint32_t)((int32_t)a0[p] * bv);
            acc1 += (uint32_t)((int32_t)a1[p] * bv);
            acc2 += (uint32_t)((int32_t)a2[p] * bv);
            acc3 += (uint32_t)((int32_t)a3[p] * bv);
        }
        job->c[i + 0u] = (int32_t)acc0;
        job->c[i + 1u] = (int32_t)acc1;
        job->c[i + 2u] = (int32_t)acc2;
        job->c[i + 3u] = (int32_t)acc3;
    }
    for (; i < r1; i++) {
        const int16_t *ar = job->a + i * k;
        int32x4_t sl = vdupq_n_s32(0), sh = vdupq_n_s32(0);
        size_t p = 0;
        for (; p + 8u <= k; p += 8u) {
            const int16x8_t av = vld1q_s16(ar + p);
            const int16x8_t bv = vld1q_s16(b + p);
            sl = vmlal_s16(sl, vget_low_s16(av), vget_low_s16(bv));
            sh = vmlal_high_s16(sh, av, bv);
        }
        uint32_t acc = vaddvq_u32(vaddq_u32(vreinterpretq_u32_s32(sl),
                                            vreinterpretq_u32_s32(sh)));
        for (; p < k; p++) {
            acc += (uint32_t)((int32_t)ar[p] * (int32_t)b[p]);
        }
        job->c[i] = (int32_t)acc;
    }
}

static void i32_gemv_m1_accum(const int16_t *a, const int16_t *b, size_t n,
                              size_t p0, size_t p1, size_t j0, size_t j1,
                              int32_t *dst)
{
    const size_t len = j1 - j0;
    memset(dst, 0, len * sizeof(int32_t));
    size_t p = p0;
    for (; p + 4u <= p1; p += 4u) {
        const int16x4_t a0 = vdup_n_s16(a[p + 0u]);
        const int16x4_t a1 = vdup_n_s16(a[p + 1u]);
        const int16x4_t a2 = vdup_n_s16(a[p + 2u]);
        const int16x4_t a3 = vdup_n_s16(a[p + 3u]);
        const int16_t *b0 = b + (p + 0u) * n + j0;
        const int16_t *b1 = b + (p + 1u) * n + j0;
        const int16_t *b2 = b + (p + 2u) * n + j0;
        const int16_t *b3 = b + (p + 3u) * n + j0;
        size_t j = 0;
        for (; j + 16u <= len; j += 16u) {
            int32x4_t v0 = vld1q_s32(dst + j + 0);
            int32x4_t v1 = vld1q_s32(dst + j + 4);
            int32x4_t v2 = vld1q_s32(dst + j + 8);
            int32x4_t v3 = vld1q_s32(dst + j + 12);
            const int16x8_t r00 = vld1q_s16(b0 + j);
            const int16x8_t r01 = vld1q_s16(b0 + j + 8);
            v0 = vmlal_s16(v0, vget_low_s16(r00), a0);
            v1 = vmlal_s16(v1, vget_high_s16(r00), a0);
            v2 = vmlal_s16(v2, vget_low_s16(r01), a0);
            v3 = vmlal_s16(v3, vget_high_s16(r01), a0);
            const int16x8_t r10 = vld1q_s16(b1 + j);
            const int16x8_t r11 = vld1q_s16(b1 + j + 8);
            v0 = vmlal_s16(v0, vget_low_s16(r10), a1);
            v1 = vmlal_s16(v1, vget_high_s16(r10), a1);
            v2 = vmlal_s16(v2, vget_low_s16(r11), a1);
            v3 = vmlal_s16(v3, vget_high_s16(r11), a1);
            const int16x8_t r20 = vld1q_s16(b2 + j);
            const int16x8_t r21 = vld1q_s16(b2 + j + 8);
            v0 = vmlal_s16(v0, vget_low_s16(r20), a2);
            v1 = vmlal_s16(v1, vget_high_s16(r20), a2);
            v2 = vmlal_s16(v2, vget_low_s16(r21), a2);
            v3 = vmlal_s16(v3, vget_high_s16(r21), a2);
            const int16x8_t r30 = vld1q_s16(b3 + j);
            const int16x8_t r31 = vld1q_s16(b3 + j + 8);
            v0 = vmlal_s16(v0, vget_low_s16(r30), a3);
            v1 = vmlal_s16(v1, vget_high_s16(r30), a3);
            v2 = vmlal_s16(v2, vget_low_s16(r31), a3);
            v3 = vmlal_s16(v3, vget_high_s16(r31), a3);
            vst1q_s32(dst + j + 0, v0);
            vst1q_s32(dst + j + 4, v1);
            vst1q_s32(dst + j + 8, v2);
            vst1q_s32(dst + j + 12, v3);
        }
        for (; j < len; j++) {
            uint32_t acc = (uint32_t)dst[j];
            acc += (uint32_t)((int32_t)a[p + 0u] * (int32_t)b0[j]);
            acc += (uint32_t)((int32_t)a[p + 1u] * (int32_t)b1[j]);
            acc += (uint32_t)((int32_t)a[p + 2u] * (int32_t)b2[j]);
            acc += (uint32_t)((int32_t)a[p + 3u] * (int32_t)b3[j]);
            dst[j] = (int32_t)acc;
        }
    }
    for (; p < p1; p++) {
        const int16x4_t av = vdup_n_s16(a[p]);
        const int16_t *bp = b + p * n + j0;
        size_t j = 0;
        for (; j + 8u <= len; j += 8u) {
            const int16x8_t bv = vld1q_s16(bp + j);
            vst1q_s32(dst + j + 0,
                      vmlal_s16(vld1q_s32(dst + j + 0), vget_low_s16(bv), av));
            vst1q_s32(dst + j + 4,
                      vmlal_s16(vld1q_s32(dst + j + 4), vget_high_s16(bv), av));
        }
        for (; j < len; j++) {
            uint32_t acc = (uint32_t)dst[j];
            acc += (uint32_t)((int32_t)a[p] * (int32_t)bp[j]);
            dst[j] = (int32_t)acc;
        }
    }
}

static void i32_gemv_m1_part(void *ctx, uint32_t index)
{
    const i32_gemv_job *job = ctx;
    const size_t n = job->n, k = job->k;
    if (job->partials != NULL) {
        const size_t p0 = (size_t)index * k / job->parts;
        const size_t p1 = (size_t)(index + 1u) * k / job->parts;
        int32_t *dst = job->partials + (size_t)index * job->partial_stride;
        i32_gemv_m1_accum(job->a, job->b, n, p0, p1, 0, n, dst);
        return;
    }
    const size_t blks = (n + 31u) / 32u;
    const size_t c0 = ((size_t)index * blks / job->parts) * 32u;
    size_t c1 = ((size_t)(index + 1u) * blks / job->parts) * 32u;
    if (c1 > n) {
        c1 = n;
    }
    for (size_t j0 = c0; j0 < c1; j0 += 512u) {
        const size_t j1 = j0 + 512u < c1 ? j0 + 512u : c1;
        i32_gemv_m1_accum(job->a, job->b, n, 0, k, j0, j1, job->c + j0);
    }
}

static void i32_k1_part(void *ctx, uint32_t index)
{
    const i32_gemv_job *job = ctx;
    const size_t m = job->m, n = job->n;
    const size_t r0 = (size_t)index * m / job->parts;
    const size_t r1 = (size_t)(index + 1u) * m / job->parts;
    const int16_t *b = job->b;
    for (size_t i = r0; i < r1; i++) {
        const int16_t as = job->a[i];
        const int16x4_t av = vdup_n_s16(as);
        int32_t *cr = job->c + i * n;
        size_t j = 0;
        for (; j + 16u <= n; j += 16u) {
            const int16x8_t b0 = vld1q_s16(b + j);
            const int16x8_t b1 = vld1q_s16(b + j + 8);
            vst1q_s32(cr + j + 0, vmull_s16(vget_low_s16(b0), av));
            vst1q_s32(cr + j + 4, vmull_s16(vget_high_s16(b0), av));
            vst1q_s32(cr + j + 8, vmull_s16(vget_low_s16(b1), av));
            vst1q_s32(cr + j + 12, vmull_s16(vget_high_s16(b1), av));
        }
        for (; j < n; j++) {
            cr[j] = (int32_t)as * (int32_t)b[j];
        }
    }
}

// i32 packing: 2-way int16 pairs for ZA32 SMOPA.S (MR = 16, NR = 64).

static inline __attribute__((always_inline)) void
i32_pack_a_pairs_inner(const int16_t *a, size_t lda, uint32_t rows, size_t p0,
                       size_t kcp_full, int16_t *out, int pf_ahead)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const size_t kc_full = 2u * kcp_full;
    for (size_t q = 0; q < kcp_full; q += I32_TILE) {
        const svbool_t cols = svwhilelt_b32_u64(q, kcp_full);
        for (uint32_t r = 0; r < I32_TILE; r++) {
            if (r < rows) {
                const int16_t *src = a + (size_t)r * lda + p0 + 2u * q;
                if (pf_ahead && 2u * q + I32_PACK_AHEAD < kc_full) {
                    __builtin_prefetch(src + I32_PACK_AHEAD);
                }
                svld1_hor_za32(0, r, cols, src);
            } else {
                svld1_hor_za32(0, r, svpfalse_b(), a);
            }
        }
        const size_t steps = kcp_full - q < I32_TILE ? kcp_full - q : I32_TILE;
        for (uint32_t c = 0; c < steps; c++) {
            svst1_ver_za32(0, c, all, out + (q + c) * (2u * I32_MR));
        }
    }
}

// Four-tile full-line transpose for 16 rows across 64 k-pairs (256 bytes = 2
// cache lines per row) in ZA32.
static inline __attribute__((always_inline)) void
i32_pack_a_16_inner(const int16_t *a, size_t lda, size_t p0, size_t kcp_full,
                    int16_t *out)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const int16_t *base = a + p0;
    size_t q = 0;
    for (; q + 4u * I32_TILE <= kcp_full; q += 4u * I32_TILE) {
        const int pf = 2u * q + I32_PACK_AHEAD < 2u * kcp_full;
        for (uint32_t r = 0; r < I32_TILE; r++) {
            const int16_t *row = base + (size_t)r * lda + 2u * q;
            if (pf) {
                __builtin_prefetch(row + I32_PACK_AHEAD);
            }
            svld1_hor_za32(0, r, all, row + 0u * I32_TILE);
            svld1_hor_za32(1, r, all, row + 2u * I32_TILE);
            svld1_hor_za32(2, r, all, row + 4u * I32_TILE);
            svld1_hor_za32(3, r, all, row + 6u * I32_TILE);
        }
        int16_t *d0 = out + (q + 0u * I32_TILE) * (2u * I32_MR);
        int16_t *d1 = out + (q + 1u * I32_TILE) * (2u * I32_MR);
        int16_t *d2 = out + (q + 2u * I32_TILE) * (2u * I32_MR);
        int16_t *d3 = out + (q + 3u * I32_TILE) * (2u * I32_MR);
        for (uint32_t c = 0; c < I32_TILE; c++) {
            svst1_ver_za32(0, c, all, d0 + c * (2u * I32_MR));
            svst1_ver_za32(1, c, all, d1 + c * (2u * I32_MR));
            svst1_ver_za32(2, c, all, d2 + c * (2u * I32_MR));
            svst1_ver_za32(3, c, all, d3 + c * (2u * I32_MR));
        }
    }
    if (q < kcp_full) {
        i32_pack_a_pairs_inner(a, lda, I32_MR, p0 + 2u * q, kcp_full - q,
                               out + q * (2u * I32_MR), 0);
    }
}

static inline __attribute__((always_inline)) void
i32_pack_a_tail_scalar(const int16_t *a, size_t lda, uint32_t rows, size_t p0,
                       size_t kc, int16_t *out) __arm_streaming_compatible
{
    int16_t *tail = out + (kc / 2u) * (2u * I32_MR);
    for (uint32_t r = 0; r < I32_MR; r++) {
        tail[2u * r + 0u] = r < rows ? a[(size_t)r * lda + p0 + kc - 1u] : 0;
        tail[2u * r + 1u] = 0;
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i32_pack_a_16_za(const int16_t *a, size_t lda, size_t p0,
                             size_t kcp_full, int16_t *out)
{
    i32_pack_a_16_inner(a, lda, p0, kcp_full, out);
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i32_pack_a_pairs_za(const int16_t *a, size_t lda, uint32_t rows,
                                size_t p0, size_t kcp_full, int16_t *out,
                                int pf_ahead)
{
    i32_pack_a_pairs_inner(a, lda, rows, p0, kcp_full, out, pf_ahead);
}

static void i32_pack_a_za(const int16_t *a, size_t lda, uint32_t rows,
                          size_t p0, size_t kc, int16_t *out, int fast,
                          int pf_ahead)
{
    if (kc >= 2u) {
        if (rows == I32_MR && fast && kc >= 8u * I32_TILE) {
            i32_pack_a_16_za(a, lda, p0, kc / 2u, out);
        } else {
            i32_pack_a_pairs_za(a, lda, rows, p0, kc / 2u, out, pf_ahead);
        }
    }
    if ((kc & 1u) != 0) {
        i32_pack_a_tail_scalar(a, lda, rows, p0, kc, out);
    }
}

// Normal-mode NEON 4x4 transpose of 32-bit int16 pairs for helper threads.
static inline void i32_neon_trn4x4(uint32x4_t r0, uint32x4_t r1, uint32x4_t r2,
                                   uint32x4_t r3, int16_t *out, size_t g)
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
    vst1q_s16(out + 0u * (2u * I32_MR) + 2u * g, vreinterpretq_s16_u32(c0));
    vst1q_s16(out + 1u * (2u * I32_MR) + 2u * g, vreinterpretq_s16_u32(c1));
    vst1q_s16(out + 2u * (2u * I32_MR) + 2u * g, vreinterpretq_s16_u32(c2));
    vst1q_s16(out + 3u * (2u * I32_MR) + 2u * g, vreinterpretq_s16_u32(c3));
}

static inline uint32x4_t load_s16_pairs4(const int16_t *src)
{
    return vreinterpretq_u32_s16(vld1q_s16(src));
}

static void i32_pack_a_neon_block(const int16_t *a, size_t lda, uint32_t rows,
                                  size_t p0, size_t kc, int16_t *out)
{
    const int16_t *base = a + p0;
    const size_t kcp = kc / 2u;
    size_t q = 0;
    if (rows == I32_MR) {
        for (; q + 16u <= kcp; q += 16u) {
            const int pf = 2u * q + I32_PACK_AHEAD < kc;
            int16_t *dst = out + q * (2u * I32_MR);
            for (uint32_t g = 0; g < I32_MR; g += 4u) {
                const int16_t *s0 = base + (size_t)(g + 0u) * lda + 2u * q;
                const int16_t *s1 = base + (size_t)(g + 1u) * lda + 2u * q;
                const int16_t *s2 = base + (size_t)(g + 2u) * lda + 2u * q;
                const int16_t *s3 = base + (size_t)(g + 3u) * lda + 2u * q;
                if (pf) {
                    __builtin_prefetch(s0 + I32_PACK_AHEAD);
                    __builtin_prefetch(s1 + I32_PACK_AHEAD);
                    __builtin_prefetch(s2 + I32_PACK_AHEAD);
                    __builtin_prefetch(s3 + I32_PACK_AHEAD);
                }
                i32_neon_trn4x4(load_s16_pairs4(s0 + 0),
                                load_s16_pairs4(s1 + 0),
                                load_s16_pairs4(s2 + 0),
                                load_s16_pairs4(s3 + 0),
                                dst + 0u * (2u * I32_MR), g);
                i32_neon_trn4x4(load_s16_pairs4(s0 + 8),
                                load_s16_pairs4(s1 + 8),
                                load_s16_pairs4(s2 + 8),
                                load_s16_pairs4(s3 + 8),
                                dst + 4u * (2u * I32_MR), g);
                i32_neon_trn4x4(load_s16_pairs4(s0 + 16),
                                load_s16_pairs4(s1 + 16),
                                load_s16_pairs4(s2 + 16),
                                load_s16_pairs4(s3 + 16),
                                dst + 8u * (2u * I32_MR), g);
                i32_neon_trn4x4(load_s16_pairs4(s0 + 24),
                                load_s16_pairs4(s1 + 24),
                                load_s16_pairs4(s2 + 24),
                                load_s16_pairs4(s3 + 24),
                                dst + 12u * (2u * I32_MR), g);
            }
        }
        for (; q < kcp; q++) {
            int16_t *dst = out + q * (2u * I32_MR);
            for (uint32_t r = 0; r < I32_MR; r++) {
                dst[2u * r + 0u] = base[(size_t)r * lda + 2u * q + 0u];
                dst[2u * r + 1u] = base[(size_t)r * lda + 2u * q + 1u];
            }
        }
    } else {
        for (; q + 4u <= kcp; q += 4u) {
            uint32_t g = 0;
            for (; g + 4u <= rows; g += 4u) {
                const int16_t *s0 = base + (size_t)(g + 0u) * lda + 2u * q;
                const int16_t *s1 = base + (size_t)(g + 1u) * lda + 2u * q;
                const int16_t *s2 = base + (size_t)(g + 2u) * lda + 2u * q;
                const int16_t *s3 = base + (size_t)(g + 3u) * lda + 2u * q;
                i32_neon_trn4x4(load_s16_pairs4(s0), load_s16_pairs4(s1),
                                load_s16_pairs4(s2), load_s16_pairs4(s3),
                                out + q * (2u * I32_MR), g);
            }
            for (size_t c = 0; c < 4u; c++) {
                int16_t *dst = out + (q + c) * (2u * I32_MR);
                for (uint32_t r = g; r < rows; r++) {
                    dst[2u * r + 0u] = base[(size_t)r * lda + 2u * (q + c) + 0u];
                    dst[2u * r + 1u] = base[(size_t)r * lda + 2u * (q + c) + 1u];
                }
                for (uint32_t r = rows; r < I32_MR; r++) {
                    dst[2u * r + 0u] = 0;
                    dst[2u * r + 1u] = 0;
                }
            }
        }
        for (; q < kcp; q++) {
            int16_t *dst = out + q * (2u * I32_MR);
            for (uint32_t r = 0; r < rows; r++) {
                dst[2u * r + 0u] = base[(size_t)r * lda + 2u * q + 0u];
                dst[2u * r + 1u] = base[(size_t)r * lda + 2u * q + 1u];
            }
            for (uint32_t r = rows; r < I32_MR; r++) {
                dst[2u * r + 0u] = 0;
                dst[2u * r + 1u] = 0;
            }
        }
    }
    if ((kc & 1u) != 0) {
        i32_pack_a_tail_scalar(a, lda, rows, p0, kc, out);
    }
}

static inline void i32_pack_b_pair16(int16_t *dst, const int16_t *r0,
                                     const int16_t *r1)
{
    const int16x8_t a0 = vld1q_s16(r0 + 0);
    const int16x8_t a1 = vld1q_s16(r0 + 8);
    const int16x8_t b0 = vld1q_s16(r1 + 0);
    const int16x8_t b1 = vld1q_s16(r1 + 8);
    vst1q_s16(dst + 0, vzip1q_s16(a0, b0));
    vst1q_s16(dst + 8, vzip2q_s16(a0, b0));
    vst1q_s16(dst + 16, vzip1q_s16(a1, b1));
    vst1q_s16(dst + 24, vzip2q_s16(a1, b1));
}

static inline void i32_pack_b_pair32(int16_t *dst, const int16_t *r0,
                                     const int16_t *r1)
{
    i32_pack_b_pair16(dst + 0, r0 + 0, r1 + 0);
    i32_pack_b_pair16(dst + 32, r0 + 16, r1 + 16);
}

static inline void i32_pack_b_pair64_cached(int16_t *dst, const int16_t *r0,
                                            const int16_t *r1)
{
    i32_pack_b_pair32(dst + 0, r0 + 0, r1 + 0);
    i32_pack_b_pair32(dst + 64, r0 + 32, r1 + 32);
}

static inline void i32_pack_b_pair64_nt(int16_t *dst, const int16_t *r0,
                                        const int16_t *r1)
{
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    i32_pack_b_pair64_cached(dst, r0, r1);
    return;
#endif
#endif
    for (int half = 0; half < 2; half++) {
        const int16_t *s0 = r0 + half * 32;
        const int16_t *s1 = r1 + half * 32;
        int16_t *d = dst + half * 64;
        const int16x8_t a0 = vld1q_s16(s0 + 0);
        const int16x8_t a1 = vld1q_s16(s0 + 8);
        const int16x8_t a2 = vld1q_s16(s0 + 16);
        const int16x8_t a3 = vld1q_s16(s0 + 24);
        const int16x8_t b0 = vld1q_s16(s1 + 0);
        const int16x8_t b1 = vld1q_s16(s1 + 8);
        const int16x8_t b2 = vld1q_s16(s1 + 16);
        const int16x8_t b3 = vld1q_s16(s1 + 24);
        const int16x8_t z0 = vzip1q_s16(a0, b0);
        const int16x8_t z1 = vzip2q_s16(a0, b0);
        const int16x8_t z2 = vzip1q_s16(a1, b1);
        const int16x8_t z3 = vzip2q_s16(a1, b1);
        const int16x8_t z4 = vzip1q_s16(a2, b2);
        const int16x8_t z5 = vzip2q_s16(a2, b2);
        const int16x8_t z6 = vzip1q_s16(a3, b3);
        const int16x8_t z7 = vzip2q_s16(a3, b3);
        __asm__ volatile("stnp %q0, %q1, [%8]\n\t"
                         "stnp %q2, %q3, [%8, #32]\n\t"
                         "stnp %q4, %q5, [%8, #64]\n\t"
                         "stnp %q6, %q7, [%8, #96]"
                         :
                         : "w"(z0), "w"(z1), "w"(z2), "w"(z3), "w"(z4), "w"(z5),
                           "w"(z6), "w"(z7), "r"(d)
                         : "memory");
    }
}

// Packs columns [0, cols) of rows [0, kc) of B into NR = 64 column blocks
// (128-col grouped walk for full cache-line utilization). Any trailing partial
// block (< 64 cols) is packed compactly at width 16, 32, or 64.
static void i32_pack_b(const int16_t *b, size_t ldb, size_t kc, size_t cols,
                       size_t panel_i16, int16_t *out)
{
    static const int16_t zero64[I32_NR] = {0};
    const size_t kcp = kc / 2u;
    const size_t kc_pad = pad_even(kc);
    const size_t groups = I32_PACK_B_GROUP * I32_NR;
    if (panel_i16 >= I32_BIG_PANEL_I16 && cols % groups == 0 &&
        ldb % I32_NR == 0 && ((uintptr_t)b & (I32_NR * 2u - 1u)) == 0) {
        for (size_t j0 = 0; j0 < cols; j0 += groups) {
            int16_t *d0 = out + j0 * kc_pad;
            int16_t *d1 = d0 + kc_pad * I32_NR;
            for (size_t q = 0; q < kcp; q++) {
                const int16_t *s0 = b + (2u * q) * ldb + j0;
                const int16_t *s1 = s0 + ldb;
                const size_t off = q * (2u * I32_NR);
                i32_pack_b_pair64_nt(d0 + off, s0, s1);
                i32_pack_b_pair64_nt(d1 + off, s0 + I32_NR, s1 + I32_NR);
            }
            if ((kc & 1u) != 0) {
                const int16_t *s0 = b + (kc - 1u) * ldb + j0;
                const size_t off = kcp * (2u * I32_NR);
                i32_pack_b_pair64_nt(d0 + off, s0, zero64);
                i32_pack_b_pair64_nt(d1 + off, s0 + I32_NR, zero64);
            }
        }
        return;
    }
    size_t j0 = 0;
    for (; j0 + groups <= cols; j0 += groups) {
        int16_t *d0 = out + j0 * kc_pad;
        int16_t *d1 = d0 + kc_pad * I32_NR;
        for (size_t q = 0; q < kcp; q++) {
            const int16_t *s0 = b + (2u * q) * ldb + j0;
            const int16_t *s1 = s0 + ldb;
            const size_t off = q * (2u * I32_NR);
            i32_pack_b_pair64_cached(d0 + off, s0, s1);
            i32_pack_b_pair64_cached(d1 + off, s0 + I32_NR, s1 + I32_NR);
        }
        if ((kc & 1u) != 0) {
            const int16_t *s0 = b + (kc - 1u) * ldb + j0;
            const size_t off = kcp * (2u * I32_NR);
            i32_pack_b_pair64_cached(d0 + off, s0, zero64);
            i32_pack_b_pair64_cached(d1 + off, s0 + I32_NR, zero64);
        }
    }
    for (; j0 + I32_NR <= cols; j0 += I32_NR) {
        int16_t *dst = out + j0 * kc_pad;
        for (size_t q = 0; q < kcp; q++) {
            const int16_t *s0 = b + (2u * q) * ldb + j0;
            i32_pack_b_pair64_cached(dst + q * (2u * I32_NR), s0, s0 + ldb);
        }
        if ((kc & 1u) != 0) {
            i32_pack_b_pair64_cached(dst + kcp * (2u * I32_NR),
                                     b + (kc - 1u) * ldb + j0, zero64);
        }
    }
    if (j0 < cols) {
        const size_t width = cols - j0;
        int16_t *dst = out + j0 * kc_pad;
        int16_t tmp0[I32_NR] = {0};
        int16_t tmp1[I32_NR] = {0};
        if (width <= 16u) {
            for (size_t q = 0; q < kcp; q++) {
                const int16_t *s0 = b + (2u * q) * ldb + j0;
                memcpy(tmp0, s0, width * sizeof(int16_t));
                memcpy(tmp1, s0 + ldb, width * sizeof(int16_t));
                i32_pack_b_pair16(dst + q * 32u, tmp0, tmp1);
            }
            if ((kc & 1u) != 0) {
                memcpy(tmp0, b + (kc - 1u) * ldb + j0, width * sizeof(int16_t));
                i32_pack_b_pair16(dst + kcp * 32u, tmp0, zero64);
            }
        } else if (width <= 32u) {
            for (size_t q = 0; q < kcp; q++) {
                const int16_t *s0 = b + (2u * q) * ldb + j0;
                memcpy(tmp0, s0, width * sizeof(int16_t));
                memcpy(tmp1, s0 + ldb, width * sizeof(int16_t));
                i32_pack_b_pair32(dst + q * 64u, tmp0, tmp1);
            }
            if ((kc & 1u) != 0) {
                memcpy(tmp0, b + (kc - 1u) * ldb + j0, width * sizeof(int16_t));
                i32_pack_b_pair32(dst + kcp * 64u, tmp0, zero64);
            }
        } else {
            for (size_t q = 0; q < kcp; q++) {
                const int16_t *s0 = b + (2u * q) * ldb + j0;
                memcpy(tmp0, s0, width * sizeof(int16_t));
                memcpy(tmp1, s0 + ldb, width * sizeof(int16_t));
                i32_pack_b_pair64_cached(dst + q * (2u * I32_NR), tmp0, tmp1);
            }
            if ((kc & 1u) != 0) {
                memcpy(tmp0, b + (kc - 1u) * ldb + j0, width * sizeof(int16_t));
                i32_pack_b_pair64_cached(dst + kcp * (2u * I32_NR), tmp0,
                                         zero64);
            }
        }
    }
}

// i32 SMOPA.S micro-kernels (1x4 primary, 1x3, 1x2, 2x1, 1x1, and unpacked).

#define I32_1X4_STEP(zn, zm)                                                   \
    do {                                                                       \
        svmopa_za32_s16_m(0, all16, all16, zn, svget4(zm, 0));                 \
        svmopa_za32_s16_m(1, all16, all16, zn, svget4(zm, 1));                 \
        svmopa_za32_s16_m(2, all16, all16, zn, svget4(zm, 2));                 \
        svmopa_za32_s16_m(3, all16, all16, zn, svget4(zm, 3));                 \
    } while (0)

#define I32_1X3_STEP(zn, zm)                                                   \
    do {                                                                       \
        svmopa_za32_s16_m(0, all16, all16, zn, svget4(zm, 0));                 \
        svmopa_za32_s16_m(1, all16, all16, zn, svget4(zm, 1));                 \
        svmopa_za32_s16_m(2, all16, all16, zn, svget4(zm, 2));                 \
    } while (0)

static inline __attribute__((always_inline)) void
i32_block_1x4(const int16_t *ap, const int16_t *bp, int32_t *c, size_t ldc,
              uint32_t rows, size_t cols, size_t kcp, int accumulate,
              int stream_c)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svbool_t all32 = svptrue_b32();
    const svcount_t full16 = svptrue_c16();
    const svbool_t c0 = svwhilelt_b32_u64(0, cols);
    const svbool_t c1 = svwhilelt_b32_u64(I32_TILE, cols);
    const svbool_t c2 = svwhilelt_b32_u64(2u * I32_TILE, cols);
    const svbool_t c3 = svwhilelt_b32_u64(3u * I32_TILE, cols);
    const size_t o1 = cols > I32_TILE ? I32_TILE : 0;
    const size_t o2 = cols > 2u * I32_TILE ? 2u * I32_TILE : 0;
    const size_t o3 = cols > 3u * I32_TILE ? 3u * I32_TILE : 0;
    if (accumulate) {
        if (rows < I32_MR) {
            svzero_za();
        }
        const int32_t *row = c;
        for (uint32_t r = 0; r < rows; r++) {
            svld1_hor_za32(0, r, c0, row);
            svld1_hor_za32(1, r, c1, row + o1);
            svld1_hor_za32(2, r, c2, row + o2);
            svld1_hor_za32(3, r, c3, row + o3);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    size_t q = 0;
    if (kcp >= 4u) {
        svint16x4_t zn0 = svld1_s16_x4(full16, ap);
        svint16x4_t zm0 = svld1_s16_x4(full16, bp);
        for (; q + 8u <= kcp; q += 4u) {
            svint16x4_t zm1 = svld1_s16_x4(full16, bp + (q + 1u) * 128u);
            I32_1X4_STEP(svget4(zn0, 0), zm0);
            svint16x4_t zm2 = svld1_s16_x4(full16, bp + (q + 2u) * 128u);
            I32_1X4_STEP(svget4(zn0, 1), zm1);
            svint16x4_t zm3 = svld1_s16_x4(full16, bp + (q + 3u) * 128u);
            I32_1X4_STEP(svget4(zn0, 2), zm2);
            const svint16_t a3 = svget4(zn0, 3);
            zn0 = svld1_s16_x4(full16, ap + (q + 4u) * 32u);
            zm0 = svld1_s16_x4(full16, bp + (q + 4u) * 128u);
            I32_1X4_STEP(a3, zm3);
        }
        svint16x4_t zm1 = svld1_s16_x4(full16, bp + (q + 1u) * 128u);
        I32_1X4_STEP(svget4(zn0, 0), zm0);
        svint16x4_t zm2 = svld1_s16_x4(full16, bp + (q + 2u) * 128u);
        I32_1X4_STEP(svget4(zn0, 1), zm1);
        svint16x4_t zm3 = svld1_s16_x4(full16, bp + (q + 3u) * 128u);
        I32_1X4_STEP(svget4(zn0, 2), zm2);
        I32_1X4_STEP(svget4(zn0, 3), zm3);
        q += 4u;
    }
    for (; q < kcp; q++) {
        const svint16_t zn = svld1_s16(all16, ap + q * 32u);
        const svint16x4_t zm = svld1_s16_x4(full16, bp + q * 128u);
        I32_1X4_STEP(zn, zm);
    }
    if (stream_c && cols >= I32_NR) {
        const svint32_t none = svundef_s32();
        const svcount_t full32 = svptrue_c32();
        int32_t *row = c;
        for (uint32_t r = 0; r < rows; r++) {
            svstnt1_s32_x4(full32, row,
                           svcreate4(svread_hor_za32_s32_m(none, all32, 0, r),
                                     svread_hor_za32_s32_m(none, all32, 1, r),
                                     svread_hor_za32_s32_m(none, all32, 2, r),
                                     svread_hor_za32_s32_m(none, all32, 3, r)));
            row += ldc;
        }
        return;
    }
    int32_t *row = c;
    for (uint32_t r = 0; r < rows; r++) {
        svst1_hor_za32(0, r, c0, row);
        svst1_hor_za32(1, r, c1, row + o1);
        svst1_hor_za32(2, r, c2, row + o2);
        svst1_hor_za32(3, r, c3, row + o3);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
i32_block_1x3(const int16_t *ap, const int16_t *bp, int32_t *c, size_t ldc,
              uint32_t rows, size_t cols, size_t kcp, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t full16 = svptrue_c16();
    const svbool_t c0 = svwhilelt_b32_u64(0, cols);
    const svbool_t c1 = svwhilelt_b32_u64(I32_TILE, cols);
    const svbool_t c2 = svwhilelt_b32_u64(2u * I32_TILE, cols);
    const size_t o1 = cols > I32_TILE ? I32_TILE : 0;
    const size_t o2 = cols > 2u * I32_TILE ? 2u * I32_TILE : 0;
    if (accumulate) {
        if (rows < I32_MR) {
            svzero_za();
        }
        const int32_t *row = c;
        for (uint32_t r = 0; r < rows; r++) {
            svld1_hor_za32(0, r, c0, row);
            svld1_hor_za32(1, r, c1, row + o1);
            svld1_hor_za32(2, r, c2, row + o2);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    size_t q = 0;
    for (; q + 4u <= kcp; q += 4u) {
        const svint16x4_t zn = svld1_s16_x4(full16, ap + q * 32u);
        I32_1X3_STEP(svget4(zn, 0), svld1_s16_x4(full16, bp + (q + 0u) * 128u));
        I32_1X3_STEP(svget4(zn, 1), svld1_s16_x4(full16, bp + (q + 1u) * 128u));
        I32_1X3_STEP(svget4(zn, 2), svld1_s16_x4(full16, bp + (q + 2u) * 128u));
        I32_1X3_STEP(svget4(zn, 3), svld1_s16_x4(full16, bp + (q + 3u) * 128u));
    }
    for (; q < kcp; q++) {
        const svint16_t zn = svld1_s16(all16, ap + q * 32u);
        const svint16x4_t zm = svld1_s16_x4(full16, bp + q * 128u);
        I32_1X3_STEP(zn, zm);
    }
    int32_t *row = c;
    for (uint32_t r = 0; r < rows; r++) {
        svst1_hor_za32(0, r, c0, row);
        svst1_hor_za32(1, r, c1, row + o1);
        svst1_hor_za32(2, r, c2, row + o2);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
i32_block_1x2(const int16_t *ap, const int16_t *bp, int32_t *c, size_t ldc,
              uint32_t rows, size_t cols, size_t kcp, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t full16 = svptrue_c16();
    const svbool_t c0 = svwhilelt_b32_u64(0, cols);
    const svbool_t c1 = svwhilelt_b32_u64(I32_TILE, cols);
    const size_t o1 = cols > I32_TILE ? I32_TILE : 0;
    if (accumulate) {
        if (rows < I32_MR) {
            svzero_za();
        }
        const int32_t *row = c;
        for (uint32_t r = 0; r < rows; r++) {
            svld1_hor_za32(0, r, c0, row);
            svld1_hor_za32(1, r, c1, row + o1);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    size_t q = 0;
    for (; q + 2u <= kcp; q += 2u) {
        const svint16x2_t zn = svld1_s16_x2(full16, ap + q * 32u);
        const svint16x4_t zm = svld1_s16_x4(full16, bp + q * 64u);
        svmopa_za32_s16_m(0, all16, all16, svget2(zn, 0), svget4(zm, 0));
        svmopa_za32_s16_m(1, all16, all16, svget2(zn, 0), svget4(zm, 1));
        svmopa_za32_s16_m(0, all16, all16, svget2(zn, 1), svget4(zm, 2));
        svmopa_za32_s16_m(1, all16, all16, svget2(zn, 1), svget4(zm, 3));
    }
    for (; q < kcp; q++) {
        const svint16_t zn = svld1_s16(all16, ap + q * 32u);
        const svint16x2_t zm = svld1_s16_x2(full16, bp + q * 64u);
        svmopa_za32_s16_m(0, all16, all16, zn, svget2(zm, 0));
        svmopa_za32_s16_m(1, all16, all16, zn, svget2(zm, 1));
    }
    int32_t *row = c;
    for (uint32_t r = 0; r < rows; r++) {
        svst1_hor_za32(0, r, c0, row);
        svst1_hor_za32(1, r, c1, row + o1);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
i32_block_1x1(const int16_t *ap, const int16_t *bp, int32_t *c, size_t ldc,
              uint32_t rows, size_t cols, size_t kcp, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t full16 = svptrue_c16();
    const svbool_t c0 = svwhilelt_b32_u64(0, cols);
    if (accumulate) {
        if (rows < I32_MR) {
            svzero_za();
        }
        for (uint32_t r = 0; r < rows; r++) {
            svld1_hor_za32(0, r, c0, c + (size_t)r * ldc);
        }
    } else {
        svzero_za();
    }
    size_t q = 0;
    for (; q + 4u <= kcp; q += 4u) {
        const svint16x4_t zn = svld1_s16_x4(full16, ap + q * 32u);
        const svint16x4_t zm = svld1_s16_x4(full16, bp + q * 32u);
        svmopa_za32_s16_m(0, all16, all16, svget4(zn, 0), svget4(zm, 0));
        svmopa_za32_s16_m(0, all16, all16, svget4(zn, 1), svget4(zm, 1));
        svmopa_za32_s16_m(0, all16, all16, svget4(zn, 2), svget4(zm, 2));
        svmopa_za32_s16_m(0, all16, all16, svget4(zn, 3), svget4(zm, 3));
    }
    for (; q < kcp; q++) {
        svmopa_za32_s16_m(0, all16, all16, svld1_s16(all16, ap + q * 32u),
                          svld1_s16(all16, bp + q * 32u));
    }
    for (uint32_t r = 0; r < rows; r++) {
        svst1_hor_za32(0, r, c0, c + (size_t)r * ldc);
    }
}

// Paired 2x1 tail kernel (32 rows x 1..16 cols, 2 ZA32 tiles = 100% SMOPA.S
// ceiling on trailing 1..16 column strips).
static inline __attribute__((always_inline)) void
i32_block_2x1(const int16_t *ap0, const int16_t *ap1, const int16_t *bp,
              int32_t *c, size_t ldc, uint32_t rows, size_t cols, size_t kcp,
              int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t full16 = svptrue_c16();
    const svbool_t c0 = svwhilelt_b32_u64(0, cols);
    if (accumulate) {
        if (rows < 2u * I32_MR) {
            svzero_za();
        }
        for (uint32_t r = 0; r < I32_MR; r++) {
            svld1_hor_za32(0, r, c0, c + (size_t)r * ldc);
        }
        for (uint32_t r = 0; r + I32_MR < rows; r++) {
            svld1_hor_za32(1, r, c0, c + (size_t)(r + I32_MR) * ldc);
        }
    } else {
        svzero_za();
    }
    size_t q = 0;
    for (; q + 4u <= kcp; q += 4u) {
        const svint16x4_t zn0 = svld1_s16_x4(full16, ap0 + q * 32u);
        const svint16x4_t zn1 = svld1_s16_x4(full16, ap1 + q * 32u);
        const svint16x4_t zm = svld1_s16_x4(full16, bp + q * 32u);
        svmopa_za32_s16_m(0, all16, all16, svget4(zn0, 0), svget4(zm, 0));
        svmopa_za32_s16_m(1, all16, all16, svget4(zn1, 0), svget4(zm, 0));
        svmopa_za32_s16_m(0, all16, all16, svget4(zn0, 1), svget4(zm, 1));
        svmopa_za32_s16_m(1, all16, all16, svget4(zn1, 1), svget4(zm, 1));
        svmopa_za32_s16_m(0, all16, all16, svget4(zn0, 2), svget4(zm, 2));
        svmopa_za32_s16_m(1, all16, all16, svget4(zn1, 2), svget4(zm, 2));
        svmopa_za32_s16_m(0, all16, all16, svget4(zn0, 3), svget4(zm, 3));
        svmopa_za32_s16_m(1, all16, all16, svget4(zn1, 3), svget4(zm, 3));
    }
    for (; q < kcp; q++) {
        const svint16_t b0 = svld1_s16(all16, bp + q * 32u);
        svmopa_za32_s16_m(0, all16, all16, svld1_s16(all16, ap0 + q * 32u), b0);
        svmopa_za32_s16_m(1, all16, all16, svld1_s16(all16, ap1 + q * 32u), b0);
    }
    for (uint32_t r = 0; r < I32_MR; r++) {
        svst1_hor_za32(0, r, c0, c + (size_t)r * ldc);
    }
    for (uint32_t r = 0; r + I32_MR < rows; r++) {
        svst1_hor_za32(1, r, c0, c + (size_t)(r + I32_MR) * ldc);
    }
}

// Unpacked-B 1x4 micro-kernel: reads two 64-col (128-byte) rows of B in place
// and interleaves with 4 svzip instructions per k-pair.
static inline __attribute__((always_inline)) void
i32_wide_unpacked_block(const int16_t *ap, const int16_t *b, size_t ldb,
                        int32_t *c, size_t ldc, uint32_t rows, size_t cols,
                        size_t kc, int accumulate, int pf)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t live16 = svwhilelt_c16_u64(0, cols, 2);
    const svbool_t c0 = svwhilelt_b32_u64(0, cols);
    const svbool_t c1 = svwhilelt_b32_u64(I32_TILE, cols);
    const svbool_t c2 = svwhilelt_b32_u64(2u * I32_TILE, cols);
    const svbool_t c3 = svwhilelt_b32_u64(3u * I32_TILE, cols);
    const size_t o1 = cols > I32_TILE ? I32_TILE : 0;
    const size_t o2 = cols > 2u * I32_TILE ? 2u * I32_TILE : 0;
    const size_t o3 = cols > 3u * I32_TILE ? 3u * I32_TILE : 0;
    const int do_pf = pf && ldb >= 256u;
    if (accumulate) {
        if (rows < I32_MR) {
            svzero_za();
        }
        const int32_t *row = c;
        for (uint32_t r = 0; r < rows; r++) {
            svld1_hor_za32(0, r, c0, row);
            svld1_hor_za32(1, r, c1, row + o1);
            svld1_hor_za32(2, r, c2, row + o2);
            svld1_hor_za32(3, r, c3, row + o3);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    const size_t kcp = kc / 2u;
    for (size_t q = 0; q < kcp; q++) {
        const int16_t *brow = b + (2u * q) * ldb;
        if (do_pf && q + 4u < kcp) {
            __builtin_prefetch(brow + 8u * ldb);
            __builtin_prefetch(brow + 9u * ldb);
        }
        const svint16_t zn = svld1_s16(all16, ap + q * 32u);
        const svint16x2_t r0 = svld1_s16_x2(live16, brow);
        const svint16x2_t r1 = svld1_s16_x2(live16, brow + ldb);
        const svint16_t a0 = svget2(r0, 0), a1 = svget2(r0, 1);
        const svint16_t b0 = svget2(r1, 0), b1 = svget2(r1, 1);
        svmopa_za32_s16_m(0, all16, all16, zn, svzip1_s16(a0, b0));
        svmopa_za32_s16_m(1, all16, all16, zn, svzip2_s16(a0, b0));
        svmopa_za32_s16_m(2, all16, all16, zn, svzip1_s16(a1, b1));
        svmopa_za32_s16_m(3, all16, all16, zn, svzip2_s16(a1, b1));
    }
    if ((kc & 1u) != 0) {
        const svint16_t zn = svld1_s16(all16, ap + kcp * 32u);
        const svint16x2_t r0 = svld1_s16_x2(live16, b + (kc - 1u) * ldb);
        const svint16_t a0 = svget2(r0, 0), a1 = svget2(r0, 1);
        const svint16_t z = svdup_s16(0);
        svmopa_za32_s16_m(0, all16, all16, zn, svzip1_s16(a0, z));
        svmopa_za32_s16_m(1, all16, all16, zn, svzip2_s16(a0, z));
        svmopa_za32_s16_m(2, all16, all16, zn, svzip1_s16(a1, z));
        svmopa_za32_s16_m(3, all16, all16, zn, svzip2_s16(a1, z));
    }
    int32_t *row = c;
    for (uint32_t r = 0; r < rows; r++) {
        svst1_hor_za32(0, r, c0, row);
        svst1_hor_za32(1, r, c1, row + o1);
        svst1_hor_za32(2, r, c2, row + o2);
        svst1_hor_za32(3, r, c3, row + o3);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
i32_panel_inner(const int16_t *ap, const int16_t *bp, int32_t *c, size_t ldc,
                uint32_t rows, size_t cols, size_t kc, int accumulate,
                int stream_c)
    __arm_streaming __arm_inout("za")
{
    const size_t kcp = pad_even(kc) / 2u;
    const size_t kc_pad = 2u * kcp;
    size_t j = 0;
    for (; j + I32_NR <= cols; j += I32_NR) {
        i32_block_1x4(ap, bp + j * kc_pad, c + j, ldc, rows, I32_NR, kcp,
                      accumulate, stream_c);
    }
    if (j < cols) {
        const size_t rem = cols - j;
        if (rem <= 16u) {
            i32_block_1x1(ap, bp + j * kc_pad, c + j, ldc, rows, rem, kcp,
                          accumulate);
        } else if (rem <= 32u) {
            i32_block_1x2(ap, bp + j * kc_pad, c + j, ldc, rows, rem, kcp,
                          accumulate);
        } else if (rem <= 48u) {
            i32_block_1x3(ap, bp + j * kc_pad, c + j, ldc, rows, rem, kcp,
                          accumulate);
        } else {
            i32_block_1x4(ap, bp + j * kc_pad, c + j, ldc, rows, rem, kcp,
                          accumulate, 0);
        }
    }
}

static inline __attribute__((always_inline)) void
i32_panel_pair_inner(const int16_t *ap0, const int16_t *ap1, const int16_t *bp,
                     int32_t *c, size_t ldc, uint32_t rows, size_t cols,
                     size_t kc, int accumulate, int stream_c)
    __arm_streaming __arm_inout("za")
{
    const size_t kcp = pad_even(kc) / 2u;
    const size_t kc_pad = 2u * kcp;
    const size_t full = (cols / I32_NR) * I32_NR;
    const size_t rem = cols - full;
    for (size_t j = 0; j < full; j += I32_NR) {
        i32_block_1x4(ap0, bp + j * kc_pad, c + j, ldc, I32_MR, I32_NR, kcp,
                      accumulate, stream_c);
        i32_block_1x4(ap1, bp + j * kc_pad, c + (size_t)I32_MR * ldc + j, ldc,
                      rows - I32_MR, I32_NR, kcp, accumulate, stream_c);
    }
    if (rem > 0) {
        if (rem <= 16u) {
            i32_block_2x1(ap0, ap1, bp + full * kc_pad, c + full, ldc, rows,
                          rem, kcp, accumulate);
        } else if (rem <= 32u) {
            i32_block_1x2(ap0, bp + full * kc_pad, c + full, ldc, I32_MR, rem,
                          kcp, accumulate);
            i32_block_1x2(ap1, bp + full * kc_pad,
                          c + (size_t)I32_MR * ldc + full, ldc, rows - I32_MR,
                          rem, kcp, accumulate);
        } else if (rem <= 48u) {
            i32_block_1x3(ap0, bp + full * kc_pad, c + full, ldc, I32_MR, rem,
                          kcp, accumulate);
            i32_block_1x3(ap1, bp + full * kc_pad,
                          c + (size_t)I32_MR * ldc + full, ldc, rows - I32_MR,
                          rem, kcp, accumulate);
        } else {
            i32_block_1x4(ap0, bp + full * kc_pad, c + full, ldc, I32_MR, rem,
                          kcp, accumulate, 0);
            i32_block_1x4(ap1, bp + full * kc_pad,
                          c + (size_t)I32_MR * ldc + full, ldc, rows - I32_MR,
                          rem, kcp, accumulate, 0);
        }
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i32_panel(const int16_t *ap, const int16_t *bp, int32_t *c,
                      size_t ldc, uint32_t rows, size_t cols, size_t kc,
                      int accumulate, int stream_c)
{
    i32_panel_inner(ap, bp, c, ldc, rows, cols, kc, accumulate, stream_c);
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i32_panel_pair(const int16_t *ap0, const int16_t *ap1,
                           const int16_t *bp, int32_t *c, size_t ldc,
                           uint32_t rows, size_t cols, size_t kc,
                           int accumulate, int stream_c)
{
    i32_panel_pair_inner(ap0, ap1, bp, c, ldc, rows, cols, kc, accumulate,
                         stream_c);
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i32_wide_panel(const int16_t *ap, const int16_t *b, size_t ldb,
                           int32_t *c, size_t ldc, uint32_t rows, size_t cols,
                           size_t kc, int accumulate)
{
    for (size_t j = 0; j < cols; j += I32_NR) {
        i32_wide_unpacked_block(ap, b + j, ldb, c + j, ldc, rows, cols - j, kc,
                                accumulate, 1);
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i32_narrow_k_rows(const int16_t *a, size_t lda, const int16_t *b,
                              size_t ldb, int32_t *c, size_t ldc, uint32_t rows,
                              size_t cols, size_t k, int16_t *ap)
{
    for (uint32_t i0 = 0; i0 < rows; i0 += I32_MR) {
        const uint32_t blk = rows - i0 < I32_MR ? rows - i0 : I32_MR;
        if (k >= 2u) {
            i32_pack_a_pairs_inner(a + (size_t)i0 * lda, lda, blk, 0, k / 2u,
                                   ap, 0);
        }
        if ((k & 1u) != 0) {
            i32_pack_a_tail_scalar(a + (size_t)i0 * lda, lda, blk, 0, k, ap);
        }
        for (size_t j = 0; j < cols; j += I32_NR) {
            i32_wide_unpacked_block(ap, b + j, ldb, c + (size_t)i0 * ldc + j,
                                    ldc, blk, cols - j, k, 0, 0);
        }
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i32_thin_unpacked_strip(const int16_t *ap_all, size_t m,
                                    const int16_t *b, size_t ldb, int32_t *c,
                                    size_t ldc, size_t cols, size_t kc,
                                    int accumulate)
{
    const size_t kc_pad = pad_even(kc);
    for (size_t j = 0; j < cols; j += I32_NR) {
        for (size_t i0 = 0; i0 < m; i0 += I32_MR) {
            const uint32_t rows =
                (uint32_t)(m - i0 < I32_MR ? m - i0 : I32_MR);
            i32_wide_unpacked_block(ap_all + i0 * kc_pad, b + j, ldb,
                                    c + i0 * ldc + j, ldc, rows, cols - j, kc,
                                    accumulate, i0 == 0);
        }
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i32_thin_small_1t(const int16_t *a, const int16_t *b, int32_t *c,
                              size_t m, size_t n, size_t k, int16_t *ap)
{
    const size_t kc_pad = pad_even(k);
    for (size_t i0 = 0; i0 < m; i0 += I32_MR) {
        const uint32_t rows = (uint32_t)(m - i0 < I32_MR ? m - i0 : I32_MR);
        if (k >= 2u) {
            i32_pack_a_pairs_inner(a + i0 * k, k, rows, 0, k / 2u,
                                   ap + i0 * kc_pad, 0);
        }
        if ((k & 1u) != 0) {
            i32_pack_a_tail_scalar(a + i0 * k, k, rows, 0, k, ap + i0 * kc_pad);
        }
    }
    for (size_t j = 0; j < n; j += I32_NR) {
        for (size_t i0 = 0; i0 < m; i0 += I32_MR) {
            const uint32_t rows =
                (uint32_t)(m - i0 < I32_MR ? m - i0 : I32_MR);
            i32_wide_unpacked_block(ap + i0 * kc_pad, b + j, n, c + i0 * n + j,
                                    n, rows, n - j, k, 0, i0 == 0);
        }
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i32_strip_streaming(const i32_job *job, int16_t *ap, size_t r0,
                                size_t r1, size_t p0, size_t kc, size_t jc,
                                size_t nc, const int16_t *panel,
                                const int16_t *apass, int stream_c,
                                int wide_ahead)
{
    const size_t n = job->n, k = job->k;
    const size_t kc_pad = pad_even(kc);
    const int acc = p0 > 0;
    const int pair_tail = (nc % I32_NR) > 0 && (nc % I32_NR) <= 16u;
    size_t i0 = r0;
    if (pair_tail) {
        for (; i0 + I32_MR < r1; i0 += 2u * I32_MR) {
            const uint32_t rows =
                (uint32_t)(r1 - i0 < 2u * I32_MR ? r1 - i0 : 2u * I32_MR);
            const int16_t *b0;
            const int16_t *b1;
            if (apass != NULL) {
                b0 = apass + (i0 - r0) * kc_pad;
                b1 = apass + (i0 + I32_MR - r0) * kc_pad;
            } else {
                b0 = ap;
                b1 = ap + I32_MR * kc_pad;
                if (kc >= 2u) {
                    if (job->fast_pack_a && !wide_ahead &&
                        kc >= 8u * I32_TILE) {
                        i32_pack_a_16_inner(job->a + i0 * k, k, p0, kc / 2u,
                                            ap);
                    } else {
                        i32_pack_a_pairs_inner(job->a + i0 * k, k, I32_MR, p0,
                                               kc / 2u, ap, wide_ahead);
                    }
                    if (rows - I32_MR == I32_MR && job->fast_pack_a &&
                        !wide_ahead && kc >= 8u * I32_TILE) {
                        i32_pack_a_16_inner(job->a + (i0 + I32_MR) * k, k, p0,
                                            kc / 2u, ap + I32_MR * kc_pad);
                    } else {
                        i32_pack_a_pairs_inner(
                            job->a + (i0 + I32_MR) * k, k, rows - I32_MR, p0,
                            kc / 2u, ap + I32_MR * kc_pad, wide_ahead);
                    }
                }
                if ((kc & 1u) != 0) {
                    i32_pack_a_tail_scalar(job->a + i0 * k, k, I32_MR, p0, kc,
                                           ap);
                    i32_pack_a_tail_scalar(job->a + (i0 + I32_MR) * k, k,
                                           rows - I32_MR, p0, kc,
                                           ap + I32_MR * kc_pad);
                }
            }
            i32_panel_pair_inner(b0, b1, panel, job->c + i0 * n + jc, n, rows,
                                 nc, kc, acc, stream_c);
        }
    }
    for (; i0 < r1; i0 += I32_MR) {
        const uint32_t rows = (uint32_t)(r1 - i0 < I32_MR ? r1 - i0 : I32_MR);
        const int16_t *blk =
            apass != NULL ? apass + (i0 - r0) * kc_pad : ap;
        if (apass == NULL) {
            if (kc >= 2u) {
                if (rows == I32_MR && job->fast_pack_a && !wide_ahead &&
                    kc >= 8u * I32_TILE) {
                    i32_pack_a_16_inner(job->a + i0 * k, k, p0, kc / 2u, ap);
                } else {
                    i32_pack_a_pairs_inner(job->a + i0 * k, k, rows, p0,
                                           kc / 2u, ap, wide_ahead);
                }
            }
            if ((kc & 1u) != 0) {
                i32_pack_a_tail_scalar(job->a + i0 * k, k, rows, p0, kc, ap);
            }
        }
        i32_panel_inner(blk, panel, job->c + i0 * n + jc, n, rows, nc, kc, acc,
                        stream_c);
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i32_pack_a_rows_streaming(const i32_job *job, size_t r0, size_t r1,
                                      size_t p0, size_t kc, int16_t *apass,
                                      int wide_ahead)
{
    const size_t k = job->k;
    const size_t kc_pad = pad_even(kc);
    for (size_t i0 = r0; i0 < r1; i0 += I32_MR) {
        const uint32_t rows = (uint32_t)(r1 - i0 < I32_MR ? r1 - i0 : I32_MR);
        int16_t *dst = apass + (i0 - r0) * kc_pad;
        if (kc >= 2u) {
            if (rows == I32_MR && job->fast_pack_a && !wide_ahead &&
                kc >= 8u * I32_TILE) {
                i32_pack_a_16_inner(job->a + i0 * k, k, p0, kc / 2u, dst);
            } else {
                i32_pack_a_pairs_inner(job->a + i0 * k, k, rows, p0, kc / 2u,
                                       dst, wide_ahead);
            }
        }
        if ((kc & 1u) != 0) {
            i32_pack_a_tail_scalar(job->a + i0 * k, k, rows, p0, kc, dst);
        }
    }
}

static int i32_narrow_wide(size_t m, size_t n, size_t k)
{
    const double ops = 2.0 * (double)m * (double)n * (double)k;
    return m > I32_TILE && k > I32_NARROW_K_MAX && n <= I32_NARROW_COLS &&
           ops >= 5.0e8;
}

static inline int i32_thin_unpacked_shape(size_t m, size_t n, size_t k)
{
    return m > I32_TILE && m <= I32_THIN_MAX_M && k > I32_NARROW_K_MAX &&
           n > I32_NARROW_COLS;
}

static void i32_thin_pack_a_pass(const int16_t *a, size_t m, size_t k,
                                 size_t p0, size_t pkc, int16_t *dst)
{
    const size_t pkc_pad = pad_even(pkc);
    for (size_t i0 = 0; i0 < m; i0 += I32_MR) {
        const uint32_t rows = (uint32_t)(m - i0 < I32_MR ? m - i0 : I32_MR);
        i32_pack_a_za(a + i0 * k, k, rows, p0, pkc, dst + i0 * pkc_pad, 0, 0);
    }
}

static void i32_gemm_thin_unpacked(i32_job *job, int16_t *ap_local)
{
    const size_t m = job->m, n = job->n, k = job->k;
    const size_t m_pad = job->thin_m_pad;
    for (;;) {
        const uint32_t ch = atomic_fetch_add_explicit(&job->thin_next_chunk, 1,
                                                      memory_order_relaxed);
        if (ch >= job->thin_nchunks) {
            break;
        }
        const size_t c0 = (size_t)ch * job->thin_chunk_cols;
        const size_t c1 =
            c0 + job->thin_chunk_cols < n ? c0 + job->thin_chunk_cols : n;
        size_t pass = 0;
        for (size_t p0 = 0; p0 < k; p0 += I32_THIN_KC, pass++) {
            const size_t pkc = k - p0 < I32_THIN_KC ? k - p0 : I32_THIN_KC;
            const int16_t *ap;
            if (job->thin_ap_shared != NULL) {
                ap = job->thin_ap_shared + pass * I32_THIN_KC * m_pad;
            } else {
                i32_thin_pack_a_pass(job->a, m, k, p0, pkc, ap_local);
                ap = ap_local;
            }
            i32_thin_unpacked_strip(ap, m, job->b + p0 * n + c0, n, job->c + c0,
                                    n, c1 - c0, pkc, p0 > 0);
        }
    }
}

static void i32_gemm_rect(i32_job *job, int16_t *ap, uint32_t part,
                          uint32_t share, size_t r0, size_t r1, size_t c0,
                          size_t c1)
{
    const size_t n = job->n, k = job->k;
    if (r0 >= r1 || c0 >= c1) {
        return;
    }
    if (k <= I32_NARROW_K_MAX && r1 - r0 > I32_TILE) {
        i32_narrow_k_rows(job->a + r0 * k, k, job->b + c0, n,
                          job->c + r0 * n + c0, n, (uint32_t)(r1 - r0), c1 - c0,
                          k, ap);
        return;
    }
    if (r1 - r0 <= I32_TILE && share == 0) {
        const uint32_t rows = (uint32_t)(r1 - r0);
        for (size_t p0 = 0; p0 < k; p0 += I32_KC_WIDE) {
            const size_t kc = k - p0 < I32_KC_WIDE ? k - p0 : I32_KC_WIDE;
            i32_pack_a_za(job->a + r0 * k, k, rows, p0, kc, ap, 0, 0);
            i32_wide_panel(ap, job->b + p0 * n + c0, n, job->c + r0 * n + c0, n,
                           rows, c1 - c0, kc, p0 > 0);
        }
        return;
    }
    const int ahead = i32_narrow_wide(job->m, n, k);
    const int stream_c =
        !job->merge &&
        (double)job->m * (double)n * (double)sizeof(int32_t) >=
            (double)I32_STREAM_C_BYTES;
    const size_t kcmax = job->kc;
    const size_t ncmax = job->nc;
    const size_t kcmax_pad = pad_even(kcmax);
    const size_t share_cols =
        share != 0
            ? ((ncmax + share - 1u) / share + I32_NR - 1u) / I32_NR * I32_NR
            : 0;
    int16_t *panel =
        share != 0 ? job->shared_panel : ap + 2u * kcmax_pad * I32_MR;
    int16_t *apass = job->a_pass_base != NULL
                         ? job->a_pass_base + job->a_pass_stride * part
                         : NULL;
    for (size_t p0 = 0; p0 < k; p0 += kcmax) {
        const size_t kc = k - p0 < kcmax ? k - p0 : kcmax;
        const size_t kc_pad = pad_even(kc);
        if (apass != NULL) {
            i32_pack_a_rows_streaming(job, r0, r1, p0, kc, apass, ahead);
        }
        for (size_t jc = c0; jc < c1; jc += ncmax) {
            const size_t nc = c1 - jc < ncmax ? c1 - jc : ncmax;
            if (share == 0) {
                i32_pack_b(job->b + p0 * n + jc, n, kc, nc, kc * nc, panel);
            } else {
                const size_t lo = part * share_cols;
                const size_t hi = lo + share_cols < nc ? lo + share_cols : nc;
                if (lo < hi) {
                    i32_pack_b(job->b + p0 * n + jc + lo, n, kc, hi - lo,
                               kc * nc, panel + lo * kc_pad);
                }
                bm_sme_barrier_wait(&job->bar);
            }
            i32_strip_streaming(job, ap, r0, r1, p0, kc, jc, nc, panel, apass,
                                stream_c && p0 + kc == k, ahead);
            if (share != 0) {
                bm_sme_barrier_wait(&job->bar);
            }
        }
    }
}

static size_t i32_strips(const i32_job *job)
{
    if (job->nc0 != 0) {
        return 1u + (job->n - job->nc0 + job->nc - 1u) / job->nc;
    }
    return (job->n + job->nc - 1u) / job->nc;
}

static void i32_panel_at(const i32_job *job, size_t t, size_t strips,
                         size_t *p0, size_t *kc, size_t *jc, size_t *nc)
{
    const size_t pass = t / strips;
    const size_t strip = t - pass * strips;
    *p0 = pass * job->kc;
    *kc = job->k - *p0 < job->kc ? job->k - *p0 : job->kc;
    if (job->nc0 != 0) {
        if (strip == 0) {
            *jc = 0;
            *nc = job->nc0;
        } else {
            *jc = job->nc0 + (strip - 1u) * job->nc;
            *nc = job->n - *jc < job->nc ? job->n - *jc : job->nc;
        }
        return;
    }
    *jc = strip * job->nc;
    *nc = job->n - *jc < job->nc ? job->n - *jc : job->nc;
}

static inline int i32_b0_done(const i32_job *job)
{
    return atomic_load_explicit(&job->b0_done_cnt, memory_order_acquire) >=
           job->packers;
}

static inline void i32_pack_a_neon_claim(i32_job *job, size_t b, int16_t *a_all,
                                         size_t blk_i16)
{
    if (!try_claim_a(job->a_state, b)) {
        return;
    }
    const size_t i0 = b * I32_MR;
    const uint32_t rows =
        (uint32_t)(job->m - i0 < I32_MR ? job->m - i0 : I32_MR);
    i32_pack_a_neon_block(job->a + i0 * job->k, job->k, rows, 0, job->k,
                          a_all + b * blk_i16);
    atomic_store_explicit(&job->a_state[b], 2, memory_order_release);
}

static inline void i32_pack_a_sme_claim(i32_job *job, size_t b, int16_t *a_all,
                                        size_t blk_i16)
{
    if (!try_claim_a(job->a_state, b)) {
        return;
    }
    const size_t i0 = b * I32_MR;
    const uint32_t rows =
        (uint32_t)(job->m - i0 < I32_MR ? job->m - i0 : I32_MR);
    i32_pack_a_za(job->a + i0 * job->k, job->k, rows, 0, job->k,
                  a_all + b * blk_i16, job->fast_pack_a, 0);
    atomic_store_explicit(&job->a_state[b], 2, memory_order_release);
}

static void i32_panels_ahead_dyn(i32_job *job, uint32_t part, size_t strips)
{
    const size_t m = job->m, n = job->n, k = job->k;
    const size_t kc_pad = pad_even(k);
    const size_t blocks = job->blocks;
    const uint32_t packers = job->packers;
    const size_t blk_i16 = I32_MR * kc_pad;
    int16_t *const a_all = job->a_pass_base;

    if (part == 2u) {
        size_t p0, kc, jc, nc;
        i32_panel_at(job, 0, strips, &p0, &kc, &jc, &nc);
        size_t lo, hi;
        panel_slice_aligned(nc, 0, packers, I32_NR, &lo, &hi);
        if (lo < hi) {
            i32_pack_b(job->b + p0 * n + jc + lo, n, kc, hi - lo, kc * nc,
                       job->shared_panel + lo * kc_pad);
        }
        atomic_fetch_add_explicit(&job->b0_done_cnt, 1, memory_order_release);
        for (size_t t = 1u; t < strips; t++) {
            if (t >= 2u) {
                wait_ge_size(&job->part_done[0].v, t - 1u);
                wait_ge_size(&job->part_done[1].v, t - 1u);
            }
            i32_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
            int16_t *slot = job->shared_panel + (t & 1u) * job->panel_i16;
            i32_pack_b(job->b + p0 * n + jc, n, kc, nc, kc * nc, slot);
            atomic_store_explicit(&job->panel_ready, t + 1u,
                                  memory_order_release);
        }
        return;
    }

    if (part >= 3u) {
        const uint32_t pid = part - 2u;
        size_t p0, kc, jc, nc;
        i32_panel_at(job, 0, strips, &p0, &kc, &jc, &nc);
        size_t lo, hi;
        panel_slice_aligned(nc, pid, packers, I32_NR, &lo, &hi);
        if (lo < hi) {
            i32_pack_b(job->b + p0 * n + jc + lo, n, kc, hi - lo, kc * nc,
                       job->shared_panel + lo * kc_pad);
        }
        atomic_fetch_add_explicit(&job->b0_done_cnt, 1, memory_order_release);
        const uint32_t a_helpers = packers - 1u;
        const size_t mid = blocks / 2u;
        const size_t step = (pid & 1u) ? 1u : (size_t)-1;
        size_t b = mid + (pid - 1u) - a_helpers / 2u;
        if (b >= blocks) {
            b = mid;
        }
        for (size_t tried = 0; tried < blocks; tried++) {
            i32_pack_a_neon_claim(job, b, a_all, blk_i16);
            b += step;
            if (b >= blocks) {
                b = (step == 1u) ? 0 : blocks - 1u;
            }
        }
        return;
    }

    if (part == 0) {
        for (size_t b = 0; b < blocks && !i32_b0_done(job); b++) {
            i32_pack_a_sme_claim(job, b, a_all, blk_i16);
        }
    } else {
        for (size_t idx = blocks; idx > 0 && !i32_b0_done(job); idx--) {
            i32_pack_a_sme_claim(job, idx - 1u, a_all, blk_i16);
        }
    }
    wait_ge_u32(&job->b0_done_cnt, packers);

    for (size_t t = 0; t < strips; t++) {
        size_t p0, kc, jc, nc;
        i32_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
        if (t > 0) {
            wait_ge_size(&job->panel_ready, t + 1u);
        }
        const int16_t *panel = job->shared_panel + (t & 1u) * job->panel_i16;
        const int pair_tail = (nc % I32_NR) > 0 && (nc % I32_NR) <= 16u;
        for (;;) {
            size_t b = 0;
            uint32_t take = 0;
            if (pair_tail) {
                take = part == 0 ? claim_lo2(&job->strip_claim[t], &b)
                                 : claim_hi2(&job->strip_claim[t], &b);
            } else {
                take = (uint32_t)(part == 0 ? claim_lo(&job->strip_claim[t], &b)
                                            : claim_hi(&job->strip_claim[t], &b));
            }
            if (take == 0) {
                break;
            }
            for (uint32_t u = 0; u < take; u++) {
                const size_t bu = b + u;
                uint8_t st = atomic_load_explicit(&job->a_state[bu],
                                                  memory_order_acquire);
                if (st != 2) {
                    if (try_claim_a(job->a_state, bu)) {
                        const size_t i0 = bu * I32_MR;
                        const uint32_t rows =
                            (uint32_t)(m - i0 < I32_MR ? m - i0 : I32_MR);
                        i32_pack_a_za(job->a + i0 * k, k, rows, 0, k,
                                      a_all + bu * blk_i16, job->fast_pack_a, 0);
                        atomic_store_explicit(&job->a_state[bu], 2,
                                              memory_order_release);
                    } else {
                        while (atomic_load_explicit(&job->a_state[bu],
                                                    memory_order_acquire) !=
                               2) {
                            spin_pause();
                        }
                    }
                }
            }
            const size_t i0 = b * I32_MR;
            if (take == 2u) {
                const uint32_t rows = (uint32_t)(
                    m - i0 < 2u * I32_MR ? m - i0 : 2u * I32_MR);
                i32_panel_pair(a_all + b * blk_i16, a_all + (b + 1u) * blk_i16,
                               panel, job->c + i0 * n + jc, n, rows, nc, k, 0,
                               0);
            } else {
                const uint32_t rows =
                    (uint32_t)(m - i0 < I32_MR ? m - i0 : I32_MR);
                i32_panel(a_all + b * blk_i16, panel, job->c + i0 * n + jc, n,
                          rows, nc, k, 0, 0);
            }
        }
        atomic_store_explicit(&job->part_done[part].v, t + 1u,
                              memory_order_release);
    }
}

static void i32_panels_ahead(i32_job *job, int16_t *ap, uint32_t part,
                             int packer, size_t r0, size_t r1, int ahead)
{
    const size_t n = job->n, k = job->k;
    const size_t strips = i32_strips(job);
    const size_t passes = (k + job->kc - 1u) / job->kc;
    const size_t total = passes * strips;
    if (job->parts == 2u && passes == 1u && job->a_pass_base != NULL &&
        strips <= MAX_DYN_STRIPS && job->blocks <= MAX_DYN_BLOCKS) {
        i32_panels_ahead_dyn(job, part, strips);
        return;
    }
    if (packer) {
        for (size_t t = 0; t < total; t++) {
            if (t >= 2u) {
                for (uint32_t j = 0; j < job->parts; j++) {
                    wait_ge_size(&job->part_done[j].v, t - 1u);
                }
            }
            size_t p0, kc, jc, nc;
            i32_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
            int16_t *slot = job->shared_panel + (t & 1u) * job->panel_i16;
            i32_pack_b(job->b + p0 * n + jc, n, kc, nc, kc * nc, slot);
            atomic_store_explicit(&job->panel_ready, t + 1u,
                                  memory_order_release);
        }
        return;
    }
    int16_t *apass = job->a_pass_base != NULL
                         ? job->a_pass_base + job->a_pass_stride * part
                         : NULL;
    const size_t q = job->blocks / job->parts;
    const size_t rem = job->blocks - q * job->parts;
    const int bal = (rem == 1u && strips >= 2u);
    size_t rem_i0 = 0;
    uint32_t rem_rows = 0;
    if (bal) {
        r0 = (size_t)part * q * I32_MR;
        r1 = (size_t)(part + 1u) * q * I32_MR;
        rem_i0 = (job->blocks - 1u) * I32_MR;
        rem_rows = (uint32_t)(job->m - rem_i0);
    }
    size_t packed = SIZE_MAX;
    for (size_t t = 0; t < total; t++) {
        size_t p0, kc, jc, nc;
        i32_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
        const size_t kc_pad = pad_even(kc);
        if (apass != NULL && packed != p0) {
            i32_pack_a_rows_streaming(job, r0, r1, p0, kc, apass, ahead);
            if (bal && part < strips) {
                i32_pack_a_za(job->a + rem_i0 * k, k, rem_rows, p0, kc,
                              apass + (r1 - r0) * kc_pad,
                              job->fast_pack_a && !ahead, ahead);
            }
            packed = p0;
        }
        wait_ge_size(&job->panel_ready, t + 1u);
        const int16_t *panel = job->shared_panel + (t & 1u) * job->panel_i16;
        i32_strip_streaming(job, ap, r0, r1, p0, kc, jc, nc, panel, apass, 0,
                            ahead);
        if (bal && (t % strips) % job->parts == part) {
            const int16_t *rblk =
                apass != NULL ? apass + (r1 - r0) * kc_pad : ap;
            if (apass == NULL) {
                i32_pack_a_za(job->a + rem_i0 * k, k, rem_rows, p0, kc, ap,
                              job->fast_pack_a && !ahead, ahead);
            }
            i32_panel(rblk, panel, job->c + rem_i0 * n + jc, n, rem_rows, nc,
                      kc, p0 > 0, 0);
        }
        atomic_store_explicit(&job->part_done[part].v, t + 1u,
                              memory_order_release);
    }
}

static void i32_tall_ahead(i32_job *job, uint32_t part)
{
    const size_t m = job->m, n = job->n, k = job->k;
    const size_t blocks = job->blocks;
    const size_t mb = job->tall_mb;
    const size_t total_mg = (blocks + mb - 1u) / mb;
    const size_t ng = job->tall_ng;
    const size_t nc = job->nc;
    const uint32_t helpers = job->packers;
    const size_t kc_step = job->kc;
    const size_t npasses = (k + kc_step - 1u) / kc_step;
    const size_t ngroups = (n + ng - 1u) / ng;

    if (part >= 2u) {
        const uint32_t hid = part - 2u;
        size_t done_base = 0;
        for (size_t pass = 0; pass < npasses; pass++) {
            const size_t p0 = pass * kc_step;
            const size_t pkc = k - p0 < kc_step ? k - p0 : kc_step;
            const size_t pkc_pad = pad_even(pkc);
            const size_t blk_i16 = I32_MR * pkc_pad;
            for (size_t grp = 0; grp < ngroups; grp++) {
                const size_t g_c0 = grp * ng;
                const size_t g_n = n - g_c0 < ng ? n - g_c0 : ng;
                const size_t strips = (g_n + nc - 1u) / nc;
                const uint32_t ready_val =
                    (uint32_t)(pass * ngroups + grp + 1u);
                if (pass > 0 || grp > 0) {
                    wait_ge_size(&job->part_done[0].v, done_base);
                    wait_ge_size(&job->part_done[1].v, done_base);
                }
                const size_t nc0 = g_n < nc ? g_n : nc;
                size_t lo, hi;
                panel_slice_aligned(nc0, hid, helpers, I32_NR, &lo, &hi);
                if (lo < hi) {
                    i32_pack_b(job->b + p0 * n + g_c0 + lo, n, pkc, hi - lo,
                               pkc * nc0, job->tall_b_pass + lo * pkc_pad);
                }
                if (atomic_fetch_add_explicit(&job->b0_done_cnt, 1,
                                              memory_order_acq_rel) +
                        1u ==
                    ready_val * helpers) {
                    atomic_store_explicit(&job->tall_b_ready[0], ready_val,
                                          memory_order_release);
                }
                if (hid == 0) {
                    if (helpers == 1u) {
                        for (size_t st = 1u; st < strips; st++) {
                            const size_t sc0 = st * nc;
                            const size_t snc =
                                g_n - sc0 < nc ? g_n - sc0 : nc;
                            i32_pack_b(job->b + p0 * n + g_c0 + sc0, n, pkc,
                                       snc, pkc * snc,
                                       job->tall_b_pass + sc0 * pkc_pad);
                            atomic_store_explicit(&job->tall_b_ready[st],
                                                  ready_val,
                                                  memory_order_release);
                        }
                    }
                    const size_t b_base = done_base;
                    for (size_t g = 0; g < total_mg; g++) {
                        const size_t mg_id = b_base + g;
                        if (mg_id >= 2u) {
                            wait_ge_size(&job->part_done[0].v, mg_id - 1u);
                            wait_ge_size(&job->part_done[1].v, mg_id - 1u);
                        }
                        const size_t slot = mg_id & 1u;
                        const size_t gb0 = g * mb;
                        const size_t gb1 =
                            gb0 + mb < blocks ? gb0 + mb : blocks;
                        const uint64_t claim_init = (uint64_t)(gb1 - gb0) << 32;
                        for (size_t st = 0; st < strips; st++) {
                            atomic_store_explicit(&job->tall_claim[slot][st],
                                                  claim_init,
                                                  memory_order_relaxed);
                        }
                        int16_t *a_slot =
                            job->tall_a_ring + slot * job->tall_slot_i16;
                        for (size_t b = gb0; b < gb1; b++) {
                            const size_t i0 = b * I32_MR;
                            const uint32_t rows =
                                (uint32_t)(m - i0 < I32_MR ? m - i0 : I32_MR);
                            i32_pack_a_neon_block(job->a + i0 * k, k, rows, p0,
                                                  pkc,
                                                  a_slot + (b - gb0) * blk_i16);
                        }
                        atomic_store_explicit(&job->panel_ready, mg_id + 1u,
                                              memory_order_release);
                    }
                } else {
                    const uint32_t b_helpers = helpers - 1u;
                    for (size_t st = 1u + (hid - 1u); st < strips;
                         st += b_helpers) {
                        const size_t sc0 = st * nc;
                        const size_t snc =
                            g_n - sc0 < nc ? g_n - sc0 : nc;
                        i32_pack_b(job->b + p0 * n + g_c0 + sc0, n, pkc, snc,
                                   pkc * snc,
                                   job->tall_b_pass + sc0 * pkc_pad);
                        atomic_store_explicit(&job->tall_b_ready[st], ready_val,
                                              memory_order_release);
                    }
                }
                done_base += total_mg;
            }
        }
        return;
    }

    size_t done_base = 0;
    for (size_t pass = 0; pass < npasses; pass++) {
        const size_t p0 = pass * kc_step;
        const size_t pkc = k - p0 < kc_step ? k - p0 : kc_step;
        const size_t pkc_pad = pad_even(pkc);
        const size_t blk_i16 = I32_MR * pkc_pad;
        const int acc = p0 > 0;
        for (size_t grp = 0; grp < ngroups; grp++) {
            const size_t g_c0 = grp * ng;
            const size_t g_n = n - g_c0 < ng ? n - g_c0 : ng;
            const size_t strips = (g_n + nc - 1u) / nc;
            const uint32_t ready_val = (uint32_t)(pass * ngroups + grp + 1u);
            for (size_t g = 0; g < total_mg; g++) {
                const size_t mg_id = done_base + g;
                wait_ge_size(&job->panel_ready, mg_id + 1u);
                const size_t slot = mg_id & 1u;
                const size_t gb0 = g * mb;
                const int16_t *a_slot =
                    job->tall_a_ring + slot * job->tall_slot_i16;
                for (size_t st = 0; st < strips; st++) {
                    if (g == 0) {
                        wait_ge_u32(&job->tall_b_ready[st], ready_val);
                    }
                    const size_t sc0 = st * nc;
                    const size_t snc = g_n - sc0 < nc ? g_n - sc0 : nc;
                    const int16_t *panel = job->tall_b_pass + sc0 * pkc_pad;
                    const int pair_tail =
                        (snc % I32_NR) > 0 && (snc % I32_NR) <= 16u;
                    for (;;) {
                        size_t loc = 0;
                        uint32_t take = 0;
                        if (pair_tail) {
                            take = part == 0
                                       ? claim_lo2(&job->tall_claim[slot][st],
                                                   &loc)
                                       : claim_hi2(&job->tall_claim[slot][st],
                                                   &loc);
                        } else {
                            take = (uint32_t)(part == 0
                                                  ? claim_lo(
                                                        &job->tall_claim[slot]
                                                                        [st],
                                                        &loc)
                                                  : claim_hi(
                                                        &job->tall_claim[slot]
                                                                        [st],
                                                        &loc));
                        }
                        if (take == 0) {
                            break;
                        }
                        const size_t i0 = (gb0 + loc) * I32_MR;
                        if (take == 2u) {
                            const uint32_t rows = (uint32_t)(
                                m - i0 < 2u * I32_MR ? m - i0 : 2u * I32_MR);
                            i32_panel_pair(a_slot + loc * blk_i16,
                                           a_slot + (loc + 1u) * blk_i16, panel,
                                           job->c + i0 * n + g_c0 + sc0, n,
                                           rows, snc, pkc, acc, 0);
                        } else {
                            const uint32_t rows = (uint32_t)(
                                m - i0 < I32_MR ? m - i0 : I32_MR);
                            i32_panel(a_slot + loc * blk_i16, panel,
                                      job->c + i0 * n + g_c0 + sc0, n, rows,
                                      snc, pkc, acc, 0);
                        }
                    }
                }
                atomic_store_explicit(&job->part_done[part].v, mg_id + 1u,
                                      memory_order_release);
            }
            done_base += total_mg;
        }
    }
}

static void i32_col_ahead(i32_job *job, int16_t *ap, uint32_t part)
{
    const size_t n = job->n, k = job->k;
    const size_t kc = job->kc;
    const size_t nc = job->nc;
    const size_t panel_i16 = job->panel_i16;
    const uint32_t hpe = job->packers / 2u;
    const uint32_t eng = part < 2u ? part : (part - 2u) / hpe;
    const size_t first = (size_t)eng * job->blocks / 2u;
    const size_t last = (size_t)(eng + 1u) * job->blocks / 2u;
    const size_t c0 = first * I32_NR;
    const size_t c1 = last * I32_NR < n ? last * I32_NR : n;
    const size_t estrips = (c1 - c0 + nc - 1u) / nc;
    const size_t passes = (k + kc - 1u) / kc;
    const size_t total_t = passes * estrips;
    int16_t *ring = job->shared_panel + (size_t)eng * 2u * panel_i16;

    if (part >= 2u) {
        const uint32_t slice = (part - 2u) % hpe;
        for (size_t t = 0; t < total_t; t++) {
            if (t >= 2u) {
                wait_ge_size(&job->part_done[eng].v, t - 1u);
            }
            const size_t pass = t / estrips;
            const size_t st = t - pass * estrips;
            const size_t p0 = pass * kc;
            const size_t pkc = k - p0 < kc ? k - p0 : kc;
            const size_t pkc_pad = pad_even(pkc);
            const size_t jc = c0 + st * nc;
            const size_t snc = c1 - jc < nc ? c1 - jc : nc;
            const size_t slot = t & 1u;
            size_t lo, hi;
            panel_slice_aligned(snc, slice, hpe, I32_NR, &lo, &hi);
            if (lo < hi) {
                i32_pack_b(job->b + p0 * n + jc + lo, n, pkc, hi - lo,
                           pkc * snc, ring + slot * panel_i16 + lo * pkc_pad);
            }
            if (atomic_fetch_add_explicit(&job->col_pack_cnt[eng][slot].v, 1,
                                          memory_order_acq_rel) +
                    1u ==
                hpe) {
                atomic_store_explicit(&job->col_pack_cnt[eng][slot].v, 0,
                                      memory_order_relaxed);
                atomic_store_explicit(&job->col_slot_ready[eng][slot].v, t + 1u,
                                      memory_order_release);
            }
        }
        return;
    }

    int16_t *apass = job->a_pass_base != NULL
                         ? job->a_pass_base + job->a_pass_stride * eng
                         : NULL;
    size_t packed = SIZE_MAX;
    for (size_t t = 0; t < total_t; t++) {
        const size_t pass = t / estrips;
        const size_t st = t - pass * estrips;
        const size_t p0 = pass * kc;
        const size_t pkc = k - p0 < kc ? k - p0 : kc;
        const size_t jc = c0 + st * nc;
        const size_t snc = c1 - jc < nc ? c1 - jc : nc;
        if (apass != NULL && packed != p0) {
            i32_pack_a_rows_streaming(job, 0, job->m, p0, pkc, apass, 0);
            packed = p0;
        }
        const size_t slot = t & 1u;
        wait_ge_size(&job->col_slot_ready[eng][slot].v, t + 1u);
        const int16_t *panel = ring + slot * panel_i16;
        i32_strip_streaming(job, ap, 0, job->m, p0, pkc, jc, snc, panel, apass,
                            0, 0);
        atomic_store_explicit(&job->part_done[eng].v, t + 1u,
                              memory_order_release);
    }
}

static void i32_gemm_blocks(i32_job *job, int16_t *ap, uint32_t part,
                            uint32_t share, size_t first, size_t last)
{
    const size_t span = job->split_rows ? job->m : job->n;
    const size_t align = job->split_rows ? I32_MR : I32_NR;
    if (first >= last) {
        return;
    }
    const size_t lo = first * align;
    const size_t hi = last * align < span ? last * align : span;
    if (job->split_rows) {
        i32_gemm_rect(job, ap, part, share, lo, hi, 0, job->n);
    } else {
        i32_gemm_rect(job, ap, part, share, 0, job->m, lo, hi);
    }
}

static void i32_gemm_chunk(i32_job *job, int16_t *ap, uint32_t part,
                           size_t chunk)
{
    const size_t span = job->split_rows ? job->m : job->n;
    const size_t align = job->split_rows ? I32_MR : I32_NR;
    const size_t lo = chunk * job->chunk_blocks * align;
    if (lo >= span) {
        return;
    }
    const size_t room = span - lo;
    const size_t width = job->chunk_blocks * align;
    const size_t hi = lo + (room < width ? room : width);
    if (job->split_rows) {
        i32_gemm_rect(job, ap, part, 0, lo, hi, 0, job->n);
    } else {
        i32_gemm_rect(job, ap, part, 0, 0, job->m, lo, hi);
    }
}

static void i32_part(void *ctx, uint32_t index)
{
    i32_job *job = ctx;
    if (job->thin_unpacked) {
        int16_t *ap_local =
            job->thin_ap_shared == NULL
                ? job->packs + job->pack_i16 * index
                : NULL;
        i32_gemm_thin_unpacked(job, ap_local);
        return;
    }
    int16_t *ap =
        index < job->parts ? job->packs + job->pack_i16 * index : NULL;
    if (job->merge) {
        const size_t first = (size_t)index * job->blocks / job->parts;
        const size_t last = (size_t)(index + 1u) * job->blocks / job->parts;
        if (job->packers != 0 && job->at_once == job->parts + job->packers) {
            if (job->tall_ahead) {
                i32_tall_ahead(job, index);
                return;
            }
            if (job->col_ahead) {
                i32_col_ahead(job, ap, index);
                return;
            }
            const int packer = index >= job->parts;
            const size_t r0 = first * I32_MR;
            const size_t r1 =
                last * I32_MR < job->m ? last * I32_MR : job->m;
            i32_panels_ahead(job, ap, index, packer, r0, r1,
                             i32_narrow_wide(job->m, job->n, job->k));
            return;
        }
        if (index >= job->parts) {
            return;
        }
        const uint32_t share =
            job->shared_panel != NULL && job->packers == 0 &&
                    job->at_once == job->parts
                ? job->parts
                : 0;
        i32_gemm_blocks(job, ap, index, share, first, last);
        return;
    }
    for (uint32_t i = 0; i < job->parts; i++) {
        const uint32_t owner = (index + i) % job->parts;
        for (;;) {
            const uint32_t taken = atomic_fetch_add_explicit(
                &job->claimed[owner], 1, memory_order_relaxed);
            if (taken >= job->chunks_per_part) {
                break;
            }
            i32_gemm_chunk(job, ap, index,
                           (size_t)owner * job->chunks_per_part + taken);
        }
    }
}

uint32_t bm_sme_i16gemm_default_threads(size_t m, size_t n, size_t k)
{
    if (n == 1 || m == 1) {
        const double bytes =
            (double)m * (double)n * (double)k * (double)sizeof(int16_t);
        return bytes < (double)(128u << 10) ? 1u : perf_core_count();
    }
    if (k == 1) {
        const double bytes = (double)m * (double)n * (double)sizeof(int32_t);
        return bytes < (double)(128u << 10) ? 1u : perf_core_count();
    }
    const double ops = 2.0 * (double)m * (double)n * (double)k;
    if (ops < 8.0e6) {
        return 1u;
    }
    const uint32_t pcores = perf_core_count();
    const uint32_t wide_t = pcores > 8u ? 8u : pcores;
    if (m <= I32_TILE || k <= I32_NARROW_K_MAX) {
        return wide_t;
    }
    if (ops < 32.0e6 &&
        (double)k * (double)n * (double)sizeof(int16_t) < (double)(1u << 20)) {
        return 1u;
    }
    if (i32_narrow_wide(m, n, k)) {
        return wide_t;
    }
    if (i32_thin_unpacked_shape(m, n, k)) {
        const size_t blks = (n + I32_NR - 1u) / I32_NR;
        const double b_bytes = (double)k * (double)n * (double)sizeof(int16_t);
        if (blks >= (size_t)wide_t * 3u &&
            b_bytes >= (m <= 32u ? (double)(1u << 20) : (double)(4u << 20))) {
            return wide_t;
        }
        if (blks >= 12u && pcores >= 4u) {
            return 4u;
        }
        return 2u;
    }
    return 2u;
}

bm_status bm_sme_i16gemm_i32(size_t m, size_t n, size_t k, const int16_t *a,
                             const int16_t *b, int32_t *c, uint32_t threads)
{
    if (threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (m == 0 || n == 0) {
        return BM_OK;
    }
    if (c == NULL || (k > 0 && (a == NULL || b == NULL))) {
        return BM_ERR_ARG;
    }
    if (m > SIZE_MAX / sizeof(int32_t) / n ||
        (k > 0 && (k > SIZE_MAX / 4u || m > SIZE_MAX / sizeof(int16_t) / k ||
                   k > SIZE_MAX / sizeof(int16_t) / n))) {
        return BM_ERR_RANGE;
    }
    if (!bm_sme_i16i32_present()) {
        return BM_ERR_UNSUPPORTED;
    }
    if (k == 0) {
        memset(c, 0, m * n * sizeof(int32_t));
        return BM_OK;
    }
    if (threads == 0) {
        threads = bm_sme_i16gemm_default_threads(m, n, k);
    }

    if (n == 1) {
        const size_t blks = (m + 3u) / 4u;
        const uint32_t parts = threads < blks ? threads : (uint32_t)blks;
        i32_gemv_job job = {.m = m, .n = 1, .k = k, .a = a, .b = b, .c = c,
                            .parts = parts};
        if (parts <= 1u) {
            i32_gemv_n1_part(&job, 0);
        } else {
            bm_sme_pool_run(i32_gemv_n1_part, &job, parts);
        }
        return BM_OK;
    }
    if (m == 1) {
        if (threads > 1u && k >= 64u && n <= 32768u) {
            const size_t kblks = k / 16u;
            const uint32_t parts = threads < kblks ? threads : (uint32_t)kblks;
            const size_t stride = (n + 31u) / 32u * 32u;
            size_t cap = 0;
            int32_t *partials =
                i16_scratch_acquire(stride * parts * sizeof(int32_t), &cap);
            if (partials == NULL) {
                return BM_ERR_MEMORY;
            }
            i32_gemv_job job = {.m = 1, .n = n, .k = k, .a = a, .b = b, .c = c,
                                .partials = partials, .partial_stride = stride,
                                .parts = parts};
            bm_sme_pool_run(i32_gemv_m1_part, &job, parts);
            size_t j = 0;
            for (; j + 4u <= n; j += 4u) {
                uint32x4_t acc = vreinterpretq_u32_s32(vld1q_s32(partials + j));
                for (uint32_t p = 1u; p < parts; p++) {
                    acc = vaddq_u32(acc, vreinterpretq_u32_s32(vld1q_s32(
                                             partials + (size_t)p * stride + j)));
                }
                vst1q_s32(c + j, vreinterpretq_s32_u32(acc));
            }
            for (; j < n; j++) {
                uint32_t acc = (uint32_t)partials[j];
                for (uint32_t p = 1u; p < parts; p++) {
                    acc += (uint32_t)partials[(size_t)p * stride + j];
                }
                c[j] = (int32_t)acc;
            }
            i16_scratch_release(partials, cap);
            return BM_OK;
        }
        const size_t blks = (n + 31u) / 32u;
        const uint32_t parts = threads < blks ? threads : (uint32_t)blks;
        i32_gemv_job job = {.m = 1, .n = n, .k = k, .a = a, .b = b, .c = c,
                            .parts = parts};
        if (parts <= 1u) {
            i32_gemv_m1_part(&job, 0);
        } else {
            bm_sme_pool_run(i32_gemv_m1_part, &job, parts);
        }
        return BM_OK;
    }
    if (k == 1) {
        const uint32_t parts = threads < m ? threads : (uint32_t)m;
        i32_gemv_job job = {.m = m, .n = n, .k = 1, .a = a, .b = b, .c = c,
                            .parts = parts};
        if (parts <= 1u) {
            i32_k1_part(&job, 0);
        } else {
            bm_sme_pool_run(i32_k1_part, &job, parts);
        }
        return BM_OK;
    }

    if (i32_thin_unpacked_shape(m, n, k)) {
        const size_t col_blks = (n + I32_NR - 1u) / I32_NR;
        const uint32_t parts =
            threads < col_blks ? threads : (uint32_t)col_blks;
        const size_t m_pad = (m + I32_MR - 1u) / I32_MR * I32_MR;
        if (parts == 1u && k <= I32_THIN_KC &&
            m_pad <= I32_SMALL_1T_I16 / pad_even(k)) {
            size_t cap = 0;
            int16_t *ap_buf = i16_scratch_acquire(
                m_pad * pad_even(k) * sizeof(int16_t), &cap);
            if (ap_buf == NULL) {
                return BM_ERR_MEMORY;
            }
            i32_thin_small_1t(a, b, c, m, n, k, ap_buf);
            i16_scratch_release(ap_buf, cap);
            return BM_OK;
        }
        const size_t npasses = (k + I32_THIN_KC - 1u) / I32_THIN_KC;
        const size_t pass_kc = k < I32_THIN_KC ? k : I32_THIN_KC;
        const size_t pass_kc_pad = pad_even(pass_kc);
        const size_t shared_i16 =
            npasses == 1u
                ? m_pad * pass_kc_pad
                : (npasses - 1u) * I32_THIN_KC * m_pad +
                      m_pad * pad_even(k - (npasses - 1u) * I32_THIN_KC);
        const int share_a = parts > 1u && shared_i16 <= I32_THIN_A_MAX_I16;
        const size_t alloc_i16 =
            share_a ? shared_i16 : (size_t)parts * m_pad * pass_kc_pad;
        size_t cap = 0;
        int16_t *packs = i16_scratch_acquire(alloc_i16 * sizeof(int16_t), &cap);
        if (packs == NULL) {
            return BM_ERR_MEMORY;
        }
        if (share_a) {
            size_t pass = 0;
            for (size_t p0 = 0; p0 < k; p0 += I32_THIN_KC, pass++) {
                const size_t pkc = k - p0 < I32_THIN_KC ? k - p0 : I32_THIN_KC;
                i32_thin_pack_a_pass(a, m, k, p0, pkc,
                                     packs + pass * I32_THIN_KC * m_pad);
            }
        }
        size_t target_chunks = (size_t)parts * 2u;
        if (target_chunks > col_blks) {
            target_chunks = col_blks;
        }
        const size_t chunk_blks =
            (col_blks + target_chunks - 1u) / target_chunks;
        const size_t chunk_cols = chunk_blks * I32_NR;
        const uint32_t nchunks =
            (uint32_t)((n + chunk_cols - 1u) / chunk_cols);
        i32_job job = {
            .m = m,
            .n = n,
            .k = k,
            .a = a,
            .b = b,
            .c = c,
            .parts = parts,
            .thin_unpacked = 1,
            .thin_m_pad = m_pad,
            .thin_chunk_cols = chunk_cols,
            .thin_nchunks = nchunks,
            .thin_ap_shared = share_a ? packs : NULL,
            .packs = packs,
            .pack_i16 = m_pad * pass_kc_pad,
        };
        atomic_init(&job.thin_next_chunk, 0);
        if (parts == 1u) {
            i32_part(&job, 0);
        } else {
            bm_sme_pool_run(i32_part, &job, parts);
        }
        i16_scratch_release(packs, cap);
        return BM_OK;
    }

    const int narrow = i32_narrow_wide(m, n, k);
    const int merge = m > I32_TILE && k > I32_NARROW_K_MAX && !narrow;
    const double ops = 2.0 * (double)m * (double)n * (double)k;
    const double a_bytes = (double)m * (double)k * (double)sizeof(int16_t);
    const double b_bytes = (double)n * (double)k * (double)sizeof(int16_t);
    const size_t kcmax = narrow ? I32_NARROW_KC
                         : b_bytes <= (double)I32_BIG_B_BYTES ? I32_KCMAX
                                                              : I32_KCMAX_BIG;
    const int multi_panel_b =
        (double)n * (double)(kcmax < k ? kcmax : k) * (double)sizeof(int16_t) >
        (double)I32_AHEAD_MIN_B_BYTES;

    size_t kc = kcmax;
    if (!narrow && k > kc) {
        const size_t deep = k < I32_KC_DEEP ? k : I32_KC_DEEP;
        const size_t passes = (k + deep - 1u) / deep;
        kc = (k + passes - 1u) / passes;
    }
    if (kc < k) {
        kc = pad_even(kc);
        if (kc > k) {
            kc = k;
        }
    } else {
        kc = k;
    }

    int split_rows = m > I32_TILE && m >= n;
    if (!split_rows && merge && m >= I32_WIDE_ROW_SPLIT_MIN_M &&
        n >= I32_AHEAD_MIN_COLS && ops >= I32_AHEAD_MIN_OPS && multi_panel_b) {
        const size_t rblocks = (m + I32_MR - 1u) / I32_MR;
        const uint32_t rparts =
            threads < rblocks ? threads : (uint32_t)rblocks;
        const size_t rtail =
            m - (size_t)(rparts - 1u) * rblocks / rparts * I32_MR;
        const size_t rper = (rblocks + rparts - 1u) / rparts;
        if (rparts > 1u && rtail > 0 &&
            ((rparts < BM_SME_MAX_THREADS && rper <= I32_AHEAD_BLOCKS) ||
             rper > I32_AHEAD_BLOCKS)) {
            split_rows = 1;
        }
    }

    i32_job job = {
        .m = m,
        .n = n,
        .k = k,
        .a = a,
        .b = b,
        .c = c,
        .split_rows = split_rows,
    };
    const size_t span = job.split_rows ? m : n;
    const size_t align = job.split_rows ? I32_MR : I32_NR;
    const size_t blocks = (span + align - 1u) / align;
    job.parts = threads < blocks ? threads : (uint32_t)blocks;
    job.blocks = blocks;
    job.chunks_per_part = job.parts == 1u ? 1u : CHUNKS_PER_PART;
    const size_t chunks = (size_t)job.parts * job.chunks_per_part;
    for (uint32_t i = 0; i < BM_SME_MAX_THREADS; i++) {
        atomic_init(&job.claimed[i], 0);
    }
    job.merge = merge;
    job.kc = kc;
    job.nc = n < I32_NC ? n : I32_NC;
    job.fast_pack_a =
        job.kc > I32_KCMAX || a_bytes >= (double)I32_FAST_PACK_A_BYTES;

    const size_t tail_rows =
        m - (size_t)(job.parts - 1u) * blocks / job.parts * I32_MR;
    const size_t blocks_a_part = (blocks + job.parts - 1u) / job.parts;
    const int dyn_l2 =
        job.parts == 2u && job.k <= job.kc &&
        blocks_a_part <= I32_AHEAD_WIDE_BLOCKS &&
        (double)m * (double)job.kc * (double)sizeof(int16_t) <=
            (double)(32u << 20);
    job.packers = job.merge && job.split_rows && job.parts > 1u &&
                          job.parts < BM_SME_MAX_THREADS &&
                          tail_rows > I32_TILE && n >= I32_AHEAD_MIN_COLS &&
                          (blocks_a_part <= I32_AHEAD_BLOCKS || dyn_l2) &&
                          ops >= I32_AHEAD_MIN_OPS && multi_panel_b
                      ? 1u
                      : 0u;

    if (job.merge) {
        const double budget =
            job.packers != 0
                ? (double)I32_RING_PANEL_I16
                : (b_bytes <= (double)I32_BIG_B_BYTES
                       ? (double)I32_PANEL_I16
                       : (double)I32_BIG_PANEL_I16);
        const double flat = (double)(kcmax < k ? kcmax : k);
        size_t strips = (size_t)(((double)n * flat + budget - 1.0) / budget);
        const size_t deep =
            (size_t)(((double)n * (double)job.kc +
                      (double)I32_BIG_PANEL_I16 - 1.0) /
                     (double)I32_BIG_PANEL_I16);
        if (deep > strips) {
            strips = deep;
        }
        if (strips < 1u) {
            strips = 1u;
        }
        if (job.packers != 0 && strips < 4u) {
            strips *= 2u;
        }
        job.nc = (n + strips - 1u) / strips;
        if (job.nc < n) {
            job.nc = (job.nc + I32_NR - 1u) / I32_NR * I32_NR;
            if (job.nc > n) {
                job.nc = n;
            }
        }
        if (job.nc < I32_NR) {
            job.nc = n < I32_NR ? n : I32_NR;
        }
        if (job.packers != 0 && job.parts == 2u && job.k <= job.kc &&
            b_bytes <= (double)I32_BIG_B_BYTES && strips >= 4u &&
            job.nc >= 256u && n > RAMP0_COLS) {
            const size_t rem_strips = strips - 1u;
            const size_t rem_n = n - RAMP0_COLS;
            size_t nc_rest = (rem_n + rem_strips - 1u) / rem_strips;
            nc_rest = (nc_rest + I32_NR - 1u) / I32_NR * I32_NR;
            if (nc_rest > rem_n) {
                nc_rest = rem_n;
            }
            if (nc_rest < I32_NR) {
                nc_rest = rem_n < I32_NR ? rem_n : I32_NR;
            }
            job.nc0 = RAMP0_COLS;
            job.nc = nc_rest;
        }
    }

    const size_t kc_pad = pad_even(job.kc);
    size_t tall_b_i16 = 0;
    size_t tall_ring_i16 = 0;
    const size_t b_pad_cols = (n + I32_NR - 1u) / I32_NR * I32_NR;
    if (job.merge && job.split_rows && job.parts == 2u &&
        job.parts < BM_SME_MAX_THREADS && job.packers == 0 &&
        tail_rows > I32_TILE && blocks_a_part > I32_AHEAD_BLOCKS &&
        n >= I32_AHEAD_MIN_COLS && multi_panel_b && ops >= I32_AHEAD_MIN_OPS) {
        const size_t max_ng = (I32_TALL_MAX_B_I16 / kc_pad) / I32_NR * I32_NR;
        size_t tall_ng = n;
        if (max_ng >= I32_NR && b_pad_cols > max_ng) {
            const size_t ngroups = (n + max_ng - 1u) / max_ng;
            tall_ng =
                ((n + ngroups - 1u) / ngroups + I32_NR - 1u) / I32_NR * I32_NR;
            if (tall_ng > max_ng) {
                tall_ng = max_ng;
            }
            if (tall_ng > n) {
                tall_ng = n;
            }
        }
        const size_t tall_ng_pad = (tall_ng + I32_NR - 1u) / I32_NR * I32_NR;
        const int tall_multi_outer = job.k > job.kc || tall_ng < n;
        const size_t strip_budget =
            (tall_multi_outer && job.kc > I32_KCMAX_BIG)
                ? (size_t)I32_TALL_STRIP_DEEP_I16
                : (size_t)I32_TALL_STRIP_I16;
        const size_t total_mg = (blocks + TALL_MB - 1u) / TALL_MB;
        size_t tstrips =
            (size_t)(((double)tall_ng * (double)job.kc + (double)strip_budget -
                      1.0) /
                     (double)strip_budget);
        if (tstrips < 1u) {
            tstrips = 1u;
        }
        if (max_ng >= I32_NR && total_mg >= 2u &&
            (double)tall_ng_pad * (double)kc_pad <=
                (double)I32_TALL_MAX_B_I16 &&
            tstrips <= TALL_MAX_STRIPS) {
            job.tall_ahead = 1;
            job.tall_ng = tall_ng;
            job.nc = (tall_ng + tstrips - 1u) / tstrips;
            if (job.nc < tall_ng) {
                job.nc = (job.nc + I32_NR - 1u) / I32_NR * I32_NR;
                if (job.nc > tall_ng) {
                    job.nc = tall_ng;
                }
            }
            if (job.nc < I32_NR) {
                job.nc = tall_ng < I32_NR ? tall_ng : I32_NR;
            }
            job.tall_mb = TALL_MB;
            job.tall_slot_i16 = job.tall_mb * I32_MR * kc_pad;
            tall_b_i16 = tall_ng_pad * kc_pad;
            tall_ring_i16 = 2u * job.tall_slot_i16;
            const uint32_t pcores = perf_core_count();
            const uint32_t room = BM_SME_MAX_THREADS > job.parts + 1u
                                      ? BM_SME_MAX_THREADS - job.parts - 1u
                                      : 0;
            uint32_t burst = pcores > 3u ? pcores - 3u : 0;
            if (burst > MAX_BURST_HELPERS) {
                burst = MAX_BURST_HELPERS;
            }
            if (burst > room) {
                burst = room;
            }
            job.packers = 1u + burst;
        }
    }

    if (job.merge && !job.split_rows && job.parts == 2u && job.packers == 0 &&
        m < I32_WIDE_ROW_SPLIT_MIN_M && blocks >= 4u &&
        n >= I32_COL_AHEAD_MIN_COLS && b_bytes >= (double)I32_COL_AHEAD_MIN_B) {
        const uint32_t pcores = perf_core_count();
        const uint32_t room = BM_SME_MAX_THREADS > job.parts
                                  ? BM_SME_MAX_THREADS - job.parts
                                  : 0;
        const uint32_t hpe = (pcores >= 6u && room >= 4u) ? 2u : 0u;
        if (hpe > 0) {
            const size_t half_cols = ((blocks + 1u) / 2u) * I32_NR;
            const size_t eng_cols = half_cols < n ? half_cols : n;
            size_t estrips =
                (size_t)(((double)eng_cols * (double)job.kc +
                          (double)I32_COL_AHEAD_STRIP_I16 - 1.0) /
                         (double)I32_COL_AHEAD_STRIP_I16);
            if (estrips < 2u) {
                estrips = 2u;
            }
            size_t col_nc = (eng_cols + estrips - 1u) / estrips;
            col_nc = (col_nc + I32_NR - 1u) / I32_NR * I32_NR;
            if (col_nc < 2u * I32_NR && eng_cols >= 2u * I32_NR) {
                col_nc = 2u * I32_NR;
            }
            if (col_nc > eng_cols) {
                col_nc = eng_cols;
            }
            if (col_nc < I32_NR) {
                col_nc = eng_cols < I32_NR ? eng_cols : I32_NR;
            }
            job.col_ahead = 1;
            job.nc = col_nc;
            job.packers = 2u * hpe;
        }
    }

    job.chunk_blocks =
        job.merge ? (blocks + job.parts - 1u) / job.parts
                  : (blocks + chunks - 1u) / chunks;
    const size_t wide_kc = k < I32_KC_WIDE ? k : I32_KC_WIDE;
    const size_t ap_kc_pad = m <= I32_TILE ? pad_even(wide_kc) : kc_pad;
    job.pack_i16 = 2u * ap_kc_pad * I32_MR;
    size_t panel_i16 = 0;
    if (m > I32_TILE) {
        const size_t cols = job.split_rows ? n : job.chunk_blocks * align;
        const size_t max_nc = job.nc0 > job.nc ? job.nc0 : job.nc;
        const size_t widest = cols < max_nc ? cols : max_nc;
        const size_t panel = (widest + I32_NR - 1u) / I32_NR * I32_NR;
        panel_i16 = kc_pad * panel;
        job.pack_i16 += panel_i16;
    }
    job.panel_i16 = panel_i16;

    size_t pass_i16 = 0;
    const size_t nstrips = i32_strips(&job);
    if (job.merge && !job.tall_ahead && nstrips > 1u) {
        const size_t row_blocks =
            job.split_rows ? (blocks + job.parts - 1u) / job.parts
                           : (m + I32_MR - 1u) / I32_MR;
        const size_t pi = row_blocks * I32_MR * kc_pad;
        if (pi <= I32_A_PASS_I16) {
            pass_i16 = pi;
        }
    }

    if (!job.tall_ahead && !job.col_ahead && job.packers == 1u &&
        job.parts == 2u && job.k <= job.kc && pass_i16 != 0 &&
        nstrips <= MAX_DYN_STRIPS && blocks <= MAX_DYN_BLOCKS) {
        const uint32_t pcores = perf_core_count();
        const uint32_t room = BM_SME_MAX_THREADS > job.parts + 1u
                                  ? BM_SME_MAX_THREADS - job.parts - 1u
                                  : 0;
        uint32_t burst = pcores > 3u ? pcores - 3u : 0;
        if (burst > MAX_BURST_HELPERS) {
            burst = MAX_BURST_HELPERS;
        }
        if (burst > room) {
            burst = room;
        }
        job.packers = 1u + burst;
    }

    const size_t last_rows =
        m - (size_t)(job.parts - 1u) * blocks / job.parts * I32_MR;
    const int share = job.merge && job.split_rows && job.parts > 1u &&
                      blocks >= 2u * job.parts && last_rows > I32_TILE &&
                      panel_i16 >= I32_SHARE_I16;
    const size_t shared_i16 =
        job.tall_ahead
            ? 0
            : (job.col_ahead
                   ? panel_i16 * 4u
                   : (job.packers != 0 ? panel_i16 * 2u
                                       : (share ? panel_i16 : 0)));
    const size_t apass_total = pass_i16 * job.parts;
    const uint32_t live = job.parts + job.packers;
    const size_t normal_i16 =
        job.pack_i16 * job.parts + apass_total + shared_i16;
    const size_t tall_i16 = tall_b_i16 + tall_ring_i16;
    const size_t alloc_i16 = tall_i16 > normal_i16 ? tall_i16 : normal_i16;
    size_t packs_cap = 0;
    job.packs = i16_scratch_acquire(alloc_i16 * sizeof(int16_t), &packs_cap);
    if (job.packs == NULL) {
        return BM_ERR_MEMORY;
    }
    job.tall_b_pass = job.tall_ahead ? job.packs : NULL;
    job.tall_a_ring = job.tall_ahead ? job.packs + tall_b_i16 : NULL;
    job.a_pass_base =
        pass_i16 != 0 ? job.packs + job.pack_i16 * job.parts : NULL;
    job.a_pass_stride = pass_i16;
    job.shared_panel =
        shared_i16 != 0
            ? job.packs + job.pack_i16 * job.parts + apass_total
            : NULL;

    atomic_init(&job.panel_ready, 0);
    atomic_init(&job.b0_done_cnt, 0);
    for (uint32_t i = 0; i < TALL_MAX_STRIPS; i++) {
        atomic_init(&job.tall_b_ready[i], 0);
        atomic_init(&job.tall_claim[0][i], 0);
        atomic_init(&job.tall_claim[1][i], 0);
    }
    for (uint32_t e = 0; e < 2u; e++) {
        for (uint32_t s = 0; s < 2u; s++) {
            atomic_init(&job.col_slot_ready[e][s].v, 0);
            atomic_init(&job.col_pack_cnt[e][s].v, 0);
        }
    }
    for (uint32_t i = 0; i < job.parts; i++) {
        atomic_init(&job.part_done[i].v, 0);
    }
    for (size_t b_idx = 0; b_idx < blocks && b_idx < MAX_DYN_BLOCKS; b_idx++) {
        atomic_init(&job.a_state[b_idx], 0);
    }
    for (size_t s = 0; s < nstrips && s < MAX_DYN_STRIPS; s++) {
        atomic_init(&job.strip_claim[s], (uint64_t)blocks << 32);
    }
    if (live == 1u) {
        job.at_once = 1u;
        i32_part(&job, 0);
    } else {
        bm_sme_barrier_init(&job.bar, live);
        bm_sme_pool_run_report(i32_part, &job, live, &job.at_once);
    }
    i16_scratch_release(job.packs, packs_cap);
    return BM_OK;
}

// ============================================================================
// Engine 2: bm_sme_i16gemm_i64 (FEAT_SME_I16I64, SMOPA.D, ZA64 2x4 MR=16 NR=32)
// ============================================================================

#define I64_TILE 8u
#define I64_MR 16u
#define I64_NR 32u
#define I64_WIDE_COLS 64u
#define I64_PACK_AHEAD 128u

#define I64_KC_WIDE 2048u
#define I64_NARROW_COLS 32u
#define I64_NARROW_KC 2048u
#define I64_NARROW_K_MAX 32u

#define I64_KCMAX 2048u
#define I64_KCMAX_BIG 4096u
#define I64_KC_DEEP 8192u
#define I64_NC 1024u
#define I64_PANEL_I16 2097152u
#define I64_RING_PANEL_I16 1048576u
#define I64_BIG_PANEL_I16 4194304u
#define I64_BIG_B_BYTES (32u << 20)
#define I64_STREAM_C_BYTES (48u << 20)
#define I64_A_PASS_I16 33554432u
#define I64_FAST_PACK_A_BYTES (16u << 20)
#define I64_SHARE_I16 131072u

#define I64_AHEAD_MIN_OPS 0.75e9
#define I64_AHEAD_MIN_B_BYTES (512u << 10)
#define I64_AHEAD_BLOCKS 64u
#define I64_AHEAD_WIDE_BLOCKS 128u
#define I64_AHEAD_MIN_COLS 512u
#define I64_WIDE_ROW_SPLIT_MIN_M 128u

#define I64_TALL_MAX_B_I16 8388608u
#define I64_TALL_STRIP_I16 1048576u
#define I64_TALL_STRIP_DEEP_I16 2097152u

#define I64_COL_AHEAD_MIN_COLS 512u
#define I64_COL_AHEAD_MIN_B (2u << 20)
#define I64_COL_AHEAD_STRIP_I16 524288u

#define I64_THIN_MAX_M 64u
#define I64_THIN_KC 1024u
#define I64_THIN_A_MAX_I16 8388608u
#define I64_SMALL_1T_I16 32768u

#define I64_PACK_B_GROUP 4u

typedef struct i64_job {
    size_t m, n, k;
    const int16_t *a, *b;
    int64_t *c;
    uint32_t parts;
    int split_rows;
    int fast_pack_a;
    int tall_ahead;
    int col_ahead;
    int thin_unpacked;
    int16_t *thin_ap_shared;
    size_t thin_m_pad;
    size_t thin_chunk_cols;
    uint32_t thin_nchunks;
    _Alignas(128) _Atomic uint32_t thin_next_chunk;
    size_t tall_mb;
    size_t tall_ng;
    size_t tall_slot_i16;
    int16_t *tall_a_ring;
    int16_t *tall_b_pass;
    _Alignas(128) _Atomic uint32_t tall_b_ready[TALL_MAX_STRIPS];
    _Alignas(128) _Atomic uint64_t tall_claim[2][TALL_MAX_STRIPS];
    padded_atomic_size col_slot_ready[2][2];
    padded_atomic_u32 col_pack_cnt[2][2];
    uint32_t chunks_per_part;
    size_t chunk_blocks;
    size_t blocks;
    _Atomic uint32_t claimed[BM_SME_MAX_THREADS];
    size_t kc, nc, nc0;
    int16_t *packs;
    size_t pack_i16;
    int16_t *a_pass_base;
    size_t a_pass_stride;
    int merge;
    uint32_t at_once;
    int16_t *shared_panel;
    size_t panel_i16;
    uint32_t packers;
    bm_sme_barrier bar;
    _Atomic size_t panel_ready;
    padded_atomic_size part_done[BM_SME_MAX_THREADS];
    _Atomic uint32_t b0_done_cnt;
    _Atomic uint8_t a_state[MAX_DYN_BLOCKS];
    _Atomic uint64_t strip_claim[MAX_DYN_STRIPS];
} i64_job;

typedef struct i64_gemv_job {
    size_t m, n, k;
    const int16_t *a, *b;
    int64_t *c;
    int64_t *partials;
    size_t partial_stride;
    uint32_t parts;
} i64_gemv_job;

// Normal-mode NEON exact int16 -> int64 matrix-vector product (n == 1).
// Uses vmull_s16 + vpadalq_s32 so every 32-bit product widens directly into
// 64-bit accumulators with zero intermediate 32-bit overflow.
static void i64_gemv_n1_part(void *ctx, uint32_t index)
{
    const i64_gemv_job *job = ctx;
    const size_t m = job->m, k = job->k;
    const size_t blks = (m + 3u) / 4u;
    const size_t r0 = ((size_t)index * blks / job->parts) * 4u;
    size_t r1 = ((size_t)(index + 1u) * blks / job->parts) * 4u;
    if (r1 > m) {
        r1 = m;
    }
    const int16_t *b = job->b;
    size_t i = r0;
    for (; i + 4u <= r1; i += 4u) {
        const int16_t *a0 = job->a + (i + 0u) * k;
        const int16_t *a1 = job->a + (i + 1u) * k;
        const int16_t *a2 = job->a + (i + 2u) * k;
        const int16_t *a3 = job->a + (i + 3u) * k;
        int64x2_t s0l = vdupq_n_s64(0), s0h = vdupq_n_s64(0);
        int64x2_t s1l = vdupq_n_s64(0), s1h = vdupq_n_s64(0);
        int64x2_t s2l = vdupq_n_s64(0), s2h = vdupq_n_s64(0);
        int64x2_t s3l = vdupq_n_s64(0), s3h = vdupq_n_s64(0);
        size_t p = 0;
        for (; p + 8u <= k; p += 8u) {
            const int16x8_t bv = vld1q_s16(b + p);
            const int16x4_t bl = vget_low_s16(bv);
            const int16x8_t x0 = vld1q_s16(a0 + p);
            s0l = vpadalq_s32(s0l, vmull_s16(vget_low_s16(x0), bl));
            s0h = vpadalq_s32(s0h, vmull_high_s16(x0, bv));
            const int16x8_t x1 = vld1q_s16(a1 + p);
            s1l = vpadalq_s32(s1l, vmull_s16(vget_low_s16(x1), bl));
            s1h = vpadalq_s32(s1h, vmull_high_s16(x1, bv));
            const int16x8_t x2 = vld1q_s16(a2 + p);
            s2l = vpadalq_s32(s2l, vmull_s16(vget_low_s16(x2), bl));
            s2h = vpadalq_s32(s2h, vmull_high_s16(x2, bv));
            const int16x8_t x3 = vld1q_s16(a3 + p);
            s3l = vpadalq_s32(s3l, vmull_s16(vget_low_s16(x3), bl));
            s3h = vpadalq_s32(s3h, vmull_high_s16(x3, bv));
        }
        int64_t acc0 = vaddvq_s64(vaddq_s64(s0l, s0h));
        int64_t acc1 = vaddvq_s64(vaddq_s64(s1l, s1h));
        int64_t acc2 = vaddvq_s64(vaddq_s64(s2l, s2h));
        int64_t acc3 = vaddvq_s64(vaddq_s64(s3l, s3h));
        for (; p < k; p++) {
            const int64_t bv = b[p];
            acc0 += (int64_t)a0[p] * bv;
            acc1 += (int64_t)a1[p] * bv;
            acc2 += (int64_t)a2[p] * bv;
            acc3 += (int64_t)a3[p] * bv;
        }
        job->c[i + 0u] = acc0;
        job->c[i + 1u] = acc1;
        job->c[i + 2u] = acc2;
        job->c[i + 3u] = acc3;
    }
    for (; i < r1; i++) {
        const int16_t *ar = job->a + i * k;
        int64x2_t sl = vdupq_n_s64(0), sh = vdupq_n_s64(0);
        size_t p = 0;
        for (; p + 8u <= k; p += 8u) {
            const int16x8_t av = vld1q_s16(ar + p);
            const int16x8_t bv = vld1q_s16(b + p);
            sl = vpadalq_s32(sl, vmull_s16(vget_low_s16(av), vget_low_s16(bv)));
            sh = vpadalq_s32(sh, vmull_high_s16(av, bv));
        }
        int64_t acc = vaddvq_s64(vaddq_s64(sl, sh));
        for (; p < k; p++) {
            acc += (int64_t)ar[p] * (int64_t)b[p];
        }
        job->c[i] = acc;
    }
}

static void i64_gemv_m1_accum(const int16_t *a, const int16_t *b, size_t n,
                              size_t p0, size_t p1, size_t j0, size_t j1,
                              int64_t *dst)
{
    const size_t len = j1 - j0;
    memset(dst, 0, len * sizeof(int64_t));
    size_t p = p0;
    for (; p + 4u <= p1; p += 4u) {
        const int16x4_t a0 = vdup_n_s16(a[p + 0u]);
        const int16x4_t a1 = vdup_n_s16(a[p + 1u]);
        const int16x4_t a2 = vdup_n_s16(a[p + 2u]);
        const int16x4_t a3 = vdup_n_s16(a[p + 3u]);
        const int16_t *b0 = b + (p + 0u) * n + j0;
        const int16_t *b1 = b + (p + 1u) * n + j0;
        const int16_t *b2 = b + (p + 2u) * n + j0;
        const int16_t *b3 = b + (p + 3u) * n + j0;
        size_t j = 0;
        for (; j + 8u <= len; j += 8u) {
            int64x2_t v0 = vld1q_s64(dst + j + 0);
            int64x2_t v1 = vld1q_s64(dst + j + 2);
            int64x2_t v2 = vld1q_s64(dst + j + 4);
            int64x2_t v3 = vld1q_s64(dst + j + 6);
            const int16x8_t r0 = vld1q_s16(b0 + j);
            const int32x4_t p0l = vmull_s16(vget_low_s16(r0), a0);
            const int32x4_t p0h = vmull_s16(vget_high_s16(r0), a0);
            v0 = vaddw_s32(v0, vget_low_s32(p0l));
            v1 = vaddw_high_s32(v1, p0l);
            v2 = vaddw_s32(v2, vget_low_s32(p0h));
            v3 = vaddw_high_s32(v3, p0h);

            const int16x8_t r1 = vld1q_s16(b1 + j);
            const int32x4_t p1l = vmull_s16(vget_low_s16(r1), a1);
            const int32x4_t p1h = vmull_s16(vget_high_s16(r1), a1);
            v0 = vaddw_s32(v0, vget_low_s32(p1l));
            v1 = vaddw_high_s32(v1, p1l);
            v2 = vaddw_s32(v2, vget_low_s32(p1h));
            v3 = vaddw_high_s32(v3, p1h);

            const int16x8_t r2 = vld1q_s16(b2 + j);
            const int32x4_t p2l = vmull_s16(vget_low_s16(r2), a2);
            const int32x4_t p2h = vmull_s16(vget_high_s16(r2), a2);
            v0 = vaddw_s32(v0, vget_low_s32(p2l));
            v1 = vaddw_high_s32(v1, p2l);
            v2 = vaddw_s32(v2, vget_low_s32(p2h));
            v3 = vaddw_high_s32(v3, p2h);

            const int16x8_t r3 = vld1q_s16(b3 + j);
            const int32x4_t p3l = vmull_s16(vget_low_s16(r3), a3);
            const int32x4_t p3h = vmull_s16(vget_high_s16(r3), a3);
            v0 = vaddw_s32(v0, vget_low_s32(p3l));
            v1 = vaddw_high_s32(v1, p3l);
            v2 = vaddw_s32(v2, vget_low_s32(p3h));
            v3 = vaddw_high_s32(v3, p3h);

            vst1q_s64(dst + j + 0, v0);
            vst1q_s64(dst + j + 2, v1);
            vst1q_s64(dst + j + 4, v2);
            vst1q_s64(dst + j + 6, v3);
        }
        for (; j < len; j++) {
            dst[j] += (int64_t)a[p + 0u] * (int64_t)b0[j] +
                      (int64_t)a[p + 1u] * (int64_t)b1[j] +
                      (int64_t)a[p + 2u] * (int64_t)b2[j] +
                      (int64_t)a[p + 3u] * (int64_t)b3[j];
        }
    }
    for (; p < p1; p++) {
        const int16x4_t av = vdup_n_s16(a[p]);
        const int16_t *bp = b + p * n + j0;
        size_t j = 0;
        for (; j + 4u <= len; j += 4u) {
            const int32x4_t prod = vmull_s16(vld1_s16(bp + j), av);
            vst1q_s64(dst + j + 0,
                      vaddw_s32(vld1q_s64(dst + j + 0), vget_low_s32(prod)));
            vst1q_s64(dst + j + 2,
                      vaddw_high_s32(vld1q_s64(dst + j + 2), prod));
        }
        for (; j < len; j++) {
            dst[j] += (int64_t)a[p] * (int64_t)bp[j];
        }
    }
}

static void i64_gemv_m1_part(void *ctx, uint32_t index)
{
    const i64_gemv_job *job = ctx;
    const size_t n = job->n, k = job->k;
    if (job->partials != NULL) {
        const size_t p0 = (size_t)index * k / job->parts;
        const size_t p1 = (size_t)(index + 1u) * k / job->parts;
        int64_t *dst = job->partials + (size_t)index * job->partial_stride;
        i64_gemv_m1_accum(job->a, job->b, n, p0, p1, 0, n, dst);
        return;
    }
    const size_t blks = (n + 15u) / 16u;
    const size_t c0 = ((size_t)index * blks / job->parts) * 16u;
    size_t c1 = ((size_t)(index + 1u) * blks / job->parts) * 16u;
    if (c1 > n) {
        c1 = n;
    }
    for (size_t j0 = c0; j0 < c1; j0 += 256u) {
        const size_t j1 = j0 + 256u < c1 ? j0 + 256u : c1;
        i64_gemv_m1_accum(job->a, job->b, n, 0, k, j0, j1, job->c + j0);
    }
}

static void i64_k1_part(void *ctx, uint32_t index)
{
    const i64_gemv_job *job = ctx;
    const size_t m = job->m, n = job->n;
    const size_t r0 = (size_t)index * m / job->parts;
    const size_t r1 = (size_t)(index + 1u) * m / job->parts;
    const int16_t *b = job->b;
    for (size_t i = r0; i < r1; i++) {
        const int16_t as = job->a[i];
        const int16x4_t av = vdup_n_s16(as);
        int64_t *cr = job->c + i * n;
        size_t j = 0;
        for (; j + 8u <= n; j += 8u) {
            const int16x8_t bv = vld1q_s16(b + j);
            const int32x4_t pl = vmull_s16(vget_low_s16(bv), av);
            const int32x4_t ph = vmull_s16(vget_high_s16(bv), av);
            vst1q_s64(cr + j + 0, vmovl_s32(vget_low_s32(pl)));
            vst1q_s64(cr + j + 2, vmovl_high_s32(pl));
            vst1q_s64(cr + j + 4, vmovl_s32(vget_low_s32(ph)));
            vst1q_s64(cr + j + 6, vmovl_high_s32(ph));
        }
        for (; j < n; j++) {
            cr[j] = (int64_t)as * (int64_t)b[j];
        }
    }
}

// i64 packing: 4-way int16 quads (64-bit elements) for ZA64 SMOPA.D (MR=16, NR=32).

static inline __attribute__((always_inline)) void
i64_pack_a_quads_inner(const int16_t *a, size_t lda, uint32_t rows, size_t p0,
                       size_t kq_full, uint32_t width, int16_t *out,
                       int pf_ahead)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const size_t kc_full = 4u * kq_full;
    for (uint32_t g = 0; g < width; g += I64_TILE) {
        for (size_t q = 0; q < kq_full; q += I64_TILE) {
            const svbool_t cols = svwhilelt_b64_u64(q, kq_full);
            for (uint32_t r = 0; r < I64_TILE; r++) {
                const uint32_t row = g + r;
                if (row < rows) {
                    const int16_t *src = a + (size_t)row * lda + p0 + 4u * q;
                    if (pf_ahead && 4u * q + I64_PACK_AHEAD < kc_full) {
                        __builtin_prefetch(src + I64_PACK_AHEAD);
                    }
                    svld1_hor_za64(0, r, cols, src);
                } else {
                    svld1_hor_za64(0, r, svpfalse_b(), a);
                }
            }
            const size_t steps =
                kq_full - q < I64_TILE ? kq_full - q : I64_TILE;
            for (uint32_t c = 0; c < steps; c++) {
                svst1_ver_za64(0, c, all,
                               out + (q + c) * (4u * width) + 4u * g);
            }
        }
    }
}

// Eight-tile full-line transpose for 16 rows across 32 k-quads (256 bytes = 2
// cache lines per row) in ZA64, sustaining 168 GB/s rw on M4 Pro.
static inline __attribute__((always_inline)) void
i64_pack_a_16_inner(const int16_t *a, size_t lda, size_t p0, size_t kq_full,
                    int16_t *out)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const int16_t *base = a + p0;
    size_t q = 0;
    for (; q + 4u * I64_TILE <= kq_full; q += 4u * I64_TILE) {
        const int pf = 4u * q + I64_PACK_AHEAD < 4u * kq_full;
        for (uint32_t r = 0; r < I64_TILE; r++) {
            const int16_t *row = base + (size_t)r * lda + 4u * q;
            if (pf) {
                __builtin_prefetch(row + I64_PACK_AHEAD);
            }
            svld1_hor_za64(0, r, all, row + 0u * I64_TILE);
            svld1_hor_za64(1, r, all, row + 4u * I64_TILE);
            svld1_hor_za64(2, r, all, row + 8u * I64_TILE);
            svld1_hor_za64(3, r, all, row + 12u * I64_TILE);
        }
        for (uint32_t r = 0; r < I64_TILE; r++) {
            const int16_t *row = base + (size_t)(r + I64_TILE) * lda + 4u * q;
            if (pf) {
                __builtin_prefetch(row + I64_PACK_AHEAD);
            }
            svld1_hor_za64(4, r, all, row + 0u * I64_TILE);
            svld1_hor_za64(5, r, all, row + 4u * I64_TILE);
            svld1_hor_za64(6, r, all, row + 8u * I64_TILE);
            svld1_hor_za64(7, r, all, row + 12u * I64_TILE);
        }
        int16_t *d0 = out + (q + 0u * I64_TILE) * (4u * I64_MR);
        int16_t *d1 = out + (q + 1u * I64_TILE) * (4u * I64_MR);
        int16_t *d2 = out + (q + 2u * I64_TILE) * (4u * I64_MR);
        int16_t *d3 = out + (q + 3u * I64_TILE) * (4u * I64_MR);
        for (uint32_t c = 0; c < I64_TILE; c++) {
            svst1_ver_za64(0, c, all, d0 + c * (4u * I64_MR));
            svst1_ver_za64(4, c, all, d0 + c * (4u * I64_MR) + 4u * I64_TILE);
        }
        for (uint32_t c = 0; c < I64_TILE; c++) {
            svst1_ver_za64(1, c, all, d1 + c * (4u * I64_MR));
            svst1_ver_za64(5, c, all, d1 + c * (4u * I64_MR) + 4u * I64_TILE);
        }
        for (uint32_t c = 0; c < I64_TILE; c++) {
            svst1_ver_za64(2, c, all, d2 + c * (4u * I64_MR));
            svst1_ver_za64(6, c, all, d2 + c * (4u * I64_MR) + 4u * I64_TILE);
        }
        for (uint32_t c = 0; c < I64_TILE; c++) {
            svst1_ver_za64(3, c, all, d3 + c * (4u * I64_MR));
            svst1_ver_za64(7, c, all, d3 + c * (4u * I64_MR) + 4u * I64_TILE);
        }
    }
    if (q < kq_full) {
        i64_pack_a_quads_inner(a, lda, I64_MR, p0 + 4u * q, kq_full - q, I64_MR,
                               out + q * (4u * I64_MR), 0);
    }
}

static inline __attribute__((always_inline)) void
i64_pack_a_tail_scalar(const int16_t *a, size_t lda, uint32_t rows, size_t p0,
                       size_t kc, uint32_t width,
                       int16_t *out) __arm_streaming_compatible
{
    const size_t kq_full = kc / 4u;
    const size_t rem = kc & 3u;
    int16_t *tail = out + kq_full * (4u * width);
    for (uint32_t r = 0; r < rows; r++) {
        const int16_t *src = a + (size_t)r * lda + p0 + 4u * kq_full;
        tail[4u * r + 0u] = src[0];
        tail[4u * r + 1u] = rem > 1u ? src[1] : 0;
        tail[4u * r + 2u] = rem > 2u ? src[2] : 0;
        tail[4u * r + 3u] = 0;
    }
    for (uint32_t r = rows; r < width; r++) {
        tail[4u * r + 0u] = 0;
        tail[4u * r + 1u] = 0;
        tail[4u * r + 2u] = 0;
        tail[4u * r + 3u] = 0;
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i64_pack_a_16_za(const int16_t *a, size_t lda, size_t p0,
                             size_t kq_full, int16_t *out)
{
    i64_pack_a_16_inner(a, lda, p0, kq_full, out);
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i64_pack_a_quads_za(const int16_t *a, size_t lda, uint32_t rows,
                                size_t p0, size_t kq_full, uint32_t width,
                                int16_t *out, int pf_ahead)
{
    i64_pack_a_quads_inner(a, lda, rows, p0, kq_full, width, out, pf_ahead);
}

static void i64_pack_a_za(const int16_t *a, size_t lda, uint32_t rows,
                          size_t p0, size_t kc, uint32_t width, int16_t *out,
                          int fast, int pf_ahead)
{
    if (kc >= 4u) {
        if (width == I64_MR && rows == I64_MR && fast && kc >= 16u * I64_TILE) {
            i64_pack_a_16_za(a, lda, p0, kc / 4u, out);
        } else {
            i64_pack_a_quads_za(a, lda, rows, p0, kc / 4u, width, out,
                                pf_ahead);
        }
    }
    if ((kc & 3u) != 0) {
        i64_pack_a_tail_scalar(a, lda, rows, p0, kc, width, out);
    }
}

// Normal-mode NEON 2x2 transpose of 64-bit int16x4 quads for helper threads.
static inline void i64_neon_trn2x2(uint64x2_t r0, uint64x2_t r1, int16_t *out,
                                   size_t g)
{
    vst1q_s16(out + 0u * (4u * I64_MR) + 4u * g,
              vreinterpretq_s16_u64(vtrn1q_u64(r0, r1)));
    vst1q_s16(out + 1u * (4u * I64_MR) + 4u * g,
              vreinterpretq_s16_u64(vtrn2q_u64(r0, r1)));
}

static inline uint64x2_t load_s16_quads2(const int16_t *src)
{
    return vreinterpretq_u64_s16(vld1q_s16(src));
}

static void i64_pack_a_neon_block(const int16_t *a, size_t lda, uint32_t rows,
                                  size_t p0, size_t kc, int16_t *out)
{
    const int16_t *base = a + p0;
    const size_t kq = kc / 4u;
    size_t q = 0;
    if (rows == I64_MR) {
        for (; q + 16u <= kq; q += 16u) {
            const int pf = 4u * q + I64_PACK_AHEAD < kc;
            int16_t *dst = out + q * (4u * I64_MR);
            for (uint32_t g = 0; g < I64_MR; g += 2u) {
                const int16_t *s0 = base + (size_t)(g + 0u) * lda + 4u * q;
                const int16_t *s1 = base + (size_t)(g + 1u) * lda + 4u * q;
                if (pf) {
                    __builtin_prefetch(s0 + I64_PACK_AHEAD);
                    __builtin_prefetch(s1 + I64_PACK_AHEAD);
                }
                for (size_t c = 0; c < 16u; c += 2u) {
                    i64_neon_trn2x2(load_s16_quads2(s0 + 4u * c),
                                    load_s16_quads2(s1 + 4u * c),
                                    dst + c * (4u * I64_MR), g);
                }
            }
        }
        for (; q < kq; q++) {
            int16_t *dst = out + q * (4u * I64_MR);
            for (uint32_t r = 0; r < I64_MR; r++) {
                memcpy(dst + 4u * r, base + (size_t)r * lda + 4u * q, 8u);
            }
        }
    } else {
        for (; q + 2u <= kq; q += 2u) {
            uint32_t g = 0;
            for (; g + 2u <= rows; g += 2u) {
                const int16_t *s0 = base + (size_t)(g + 0u) * lda + 4u * q;
                const int16_t *s1 = base + (size_t)(g + 1u) * lda + 4u * q;
                i64_neon_trn2x2(load_s16_quads2(s0), load_s16_quads2(s1),
                                out + q * (4u * I64_MR), g);
            }
            for (size_t c = 0; c < 2u; c++) {
                int16_t *dst = out + (q + c) * (4u * I64_MR);
                for (uint32_t r = g; r < rows; r++) {
                    memcpy(dst + 4u * r, base + (size_t)r * lda + 4u * (q + c),
                           8u);
                }
                if (rows < I64_MR) {
                    memset(dst + 4u * rows, 0,
                           4u * (I64_MR - rows) * sizeof(int16_t));
                }
            }
        }
        for (; q < kq; q++) {
            int16_t *dst = out + q * (4u * I64_MR);
            for (uint32_t r = 0; r < rows; r++) {
                memcpy(dst + 4u * r, base + (size_t)r * lda + 4u * q, 8u);
            }
            if (rows < I64_MR) {
                memset(dst + 4u * rows, 0,
                       4u * (I64_MR - rows) * sizeof(int16_t));
            }
        }
    }
    if ((kc & 3u) != 0) {
        i64_pack_a_tail_scalar(a, lda, rows, p0, kc, I64_MR, out);
    }
}

// Interleaves 4 rows x 32 columns of B into 32 int16x4 quads (256 bytes = 2 lines).
static inline void i64_pack_b_quad32_cached(int16_t *dst, const int16_t *r0,
                                            const int16_t *r1,
                                            const int16_t *r2,
                                            const int16_t *r3)
{
    for (size_t c = 0; c < I64_NR; c += 8u) {
        const int16x8_t a = vld1q_s16(r0 + c);
        const int16x8_t b = vld1q_s16(r1 + c);
        const int16x8_t d = vld1q_s16(r2 + c);
        const int16x8_t e = vld1q_s16(r3 + c);
        const int32x4_t ab0 = vreinterpretq_s32_s16(vzip1q_s16(a, b));
        const int32x4_t ab1 = vreinterpretq_s32_s16(vzip2q_s16(a, b));
        const int32x4_t de0 = vreinterpretq_s32_s16(vzip1q_s16(d, e));
        const int32x4_t de1 = vreinterpretq_s32_s16(vzip2q_s16(d, e));
        vst1q_s16(dst + 4u * c + 0, vreinterpretq_s16_s32(vzip1q_s32(ab0, de0)));
        vst1q_s16(dst + 4u * c + 8, vreinterpretq_s16_s32(vzip2q_s32(ab0, de0)));
        vst1q_s16(dst + 4u * c + 16,
                  vreinterpretq_s16_s32(vzip1q_s32(ab1, de1)));
        vst1q_s16(dst + 4u * c + 24,
                  vreinterpretq_s16_s32(vzip2q_s32(ab1, de1)));
    }
}

static inline void i64_pack_b_quad32_nt(int16_t *dst, const int16_t *r0,
                                        const int16_t *r1, const int16_t *r2,
                                        const int16_t *r3)
{
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    i64_pack_b_quad32_cached(dst, r0, r1, r2, r3);
    return;
#endif
#endif
    for (size_t half = 0; half < 2u; half++) {
        const size_t c0 = half * 16u;
        const int16x8_t a0 = vld1q_s16(r0 + c0);
        const int16x8_t b0 = vld1q_s16(r1 + c0);
        const int16x8_t d0 = vld1q_s16(r2 + c0);
        const int16x8_t e0 = vld1q_s16(r3 + c0);
        const int32x4_t ab0 = vreinterpretq_s32_s16(vzip1q_s16(a0, b0));
        const int32x4_t ab1 = vreinterpretq_s32_s16(vzip2q_s16(a0, b0));
        const int32x4_t de0 = vreinterpretq_s32_s16(vzip1q_s16(d0, e0));
        const int32x4_t de1 = vreinterpretq_s32_s16(vzip2q_s16(d0, e0));
        const int16x8_t z0 = vreinterpretq_s16_s32(vzip1q_s32(ab0, de0));
        const int16x8_t z1 = vreinterpretq_s16_s32(vzip2q_s32(ab0, de0));
        const int16x8_t z2 = vreinterpretq_s16_s32(vzip1q_s32(ab1, de1));
        const int16x8_t z3 = vreinterpretq_s16_s32(vzip2q_s32(ab1, de1));

        const int16x8_t a1 = vld1q_s16(r0 + c0 + 8u);
        const int16x8_t b1 = vld1q_s16(r1 + c0 + 8u);
        const int16x8_t d1 = vld1q_s16(r2 + c0 + 8u);
        const int16x8_t e1 = vld1q_s16(r3 + c0 + 8u);
        const int32x4_t ab2 = vreinterpretq_s32_s16(vzip1q_s16(a1, b1));
        const int32x4_t ab3 = vreinterpretq_s32_s16(vzip2q_s16(a1, b1));
        const int32x4_t de2 = vreinterpretq_s32_s16(vzip1q_s16(d1, e1));
        const int32x4_t de3 = vreinterpretq_s32_s16(vzip2q_s16(d1, e1));
        const int16x8_t z4 = vreinterpretq_s16_s32(vzip1q_s32(ab2, de2));
        const int16x8_t z5 = vreinterpretq_s16_s32(vzip2q_s32(ab2, de2));
        const int16x8_t z6 = vreinterpretq_s16_s32(vzip1q_s32(ab3, de3));
        const int16x8_t z7 = vreinterpretq_s16_s32(vzip2q_s32(ab3, de3));

        int16_t *out = dst + half * 64u;
        __asm__ volatile("stnp %q0, %q1, [%8]\n\t"
                         "stnp %q2, %q3, [%8, #32]\n\t"
                         "stnp %q4, %q5, [%8, #64]\n\t"
                         "stnp %q6, %q7, [%8, #96]"
                         :
                         : "w"(z0), "w"(z1), "w"(z2), "w"(z3), "w"(z4), "w"(z5),
                           "w"(z6), "w"(z7), "r"(out)
                         : "memory");
    }
}

// Packs columns [0, cols) of rows [0, kc) of B into NR = 32 column blocks
// (128-col grouped walk sustaining 80 GB/s rw), zero-padding partial k-quads
// and trailing columns past cols.
static void i64_pack_b(const int16_t *b, size_t ldb, size_t kc, size_t cols,
                       size_t panel_i16, int16_t *out)
{
    static const int16_t zero32[I64_NR] = {0};
    const size_t kq = kc / 4u;
    const size_t rem = kc & 3u;
    const size_t kc_pad = pad_quad(kc);
    const size_t groups = I64_PACK_B_GROUP * I64_NR;
    if (panel_i16 >= I64_BIG_PANEL_I16 && cols % groups == 0 &&
        ldb % 64u == 0 && ((uintptr_t)b & 127u) == 0) {
        for (size_t j0 = 0; j0 < cols; j0 += groups) {
            for (size_t q = 0; q < kq; q++) {
                const int16_t *s0 = b + (4u * q) * ldb + j0;
                const int16_t *s1 = s0 + ldb;
                const int16_t *s2 = s1 + ldb;
                const int16_t *s3 = s2 + ldb;
                int16_t *dst = out + j0 * kc_pad + q * (4u * I64_NR);
                for (unsigned g = 0; g < I64_PACK_B_GROUP; g++) {
                    i64_pack_b_quad32_nt(dst, s0, s1, s2, s3);
                    dst += kc_pad * I64_NR;
                    s0 += I64_NR;
                    s1 += I64_NR;
                    s2 += I64_NR;
                    s3 += I64_NR;
                }
            }
            if (rem != 0) {
                const int16_t *s0 = b + (4u * kq) * ldb + j0;
                const int16_t *s1 = rem > 1u ? s0 + ldb : NULL;
                const int16_t *s2 = rem > 2u ? s0 + 2u * ldb : NULL;
                int16_t *dst = out + j0 * kc_pad + kq * (4u * I64_NR);
                for (unsigned g = 0; g < I64_PACK_B_GROUP; g++) {
                    i64_pack_b_quad32_nt(dst, s0, s1 != NULL ? s1 : zero32,
                                         s2 != NULL ? s2 : zero32, zero32);
                    dst += kc_pad * I64_NR;
                    s0 += I64_NR;
                    if (s1 != NULL) {
                        s1 += I64_NR;
                    }
                    if (s2 != NULL) {
                        s2 += I64_NR;
                    }
                }
            }
        }
        return;
    }
    size_t j0 = 0;
    for (; j0 + groups <= cols; j0 += groups) {
        int16_t *d0 = out + j0 * kc_pad;
        int16_t *d1 = d0 + kc_pad * I64_NR;
        int16_t *d2 = d1 + kc_pad * I64_NR;
        int16_t *d3 = d2 + kc_pad * I64_NR;
        for (size_t q = 0; q < kq; q++) {
            const int16_t *s0 = b + (4u * q) * ldb + j0;
            const int16_t *s1 = s0 + ldb;
            const int16_t *s2 = s1 + ldb;
            const int16_t *s3 = s2 + ldb;
            const size_t off = q * (4u * I64_NR);
            i64_pack_b_quad32_cached(d0 + off, s0 + 0u * I64_NR,
                                     s1 + 0u * I64_NR, s2 + 0u * I64_NR,
                                     s3 + 0u * I64_NR);
            i64_pack_b_quad32_cached(d1 + off, s0 + 1u * I64_NR,
                                     s1 + 1u * I64_NR, s2 + 1u * I64_NR,
                                     s3 + 1u * I64_NR);
            i64_pack_b_quad32_cached(d2 + off, s0 + 2u * I64_NR,
                                     s1 + 2u * I64_NR, s2 + 2u * I64_NR,
                                     s3 + 2u * I64_NR);
            i64_pack_b_quad32_cached(d3 + off, s0 + 3u * I64_NR,
                                     s1 + 3u * I64_NR, s2 + 3u * I64_NR,
                                     s3 + 3u * I64_NR);
        }
        if (rem != 0) {
            const int16_t *s0 = b + (4u * kq) * ldb + j0;
            const int16_t *s1 = rem > 1u ? s0 + ldb : NULL;
            const int16_t *s2 = rem > 2u ? s0 + 2u * ldb : NULL;
            const size_t off = kq * (4u * I64_NR);
            i64_pack_b_quad32_cached(d0 + off, s0 + 0u * I64_NR,
                                     s1 != NULL ? s1 + 0u * I64_NR : zero32,
                                     s2 != NULL ? s2 + 0u * I64_NR : zero32,
                                     zero32);
            i64_pack_b_quad32_cached(d1 + off, s0 + 1u * I64_NR,
                                     s1 != NULL ? s1 + 1u * I64_NR : zero32,
                                     s2 != NULL ? s2 + 1u * I64_NR : zero32,
                                     zero32);
            i64_pack_b_quad32_cached(d2 + off, s0 + 2u * I64_NR,
                                     s1 != NULL ? s1 + 2u * I64_NR : zero32,
                                     s2 != NULL ? s2 + 2u * I64_NR : zero32,
                                     zero32);
            i64_pack_b_quad32_cached(d3 + off, s0 + 3u * I64_NR,
                                     s1 != NULL ? s1 + 3u * I64_NR : zero32,
                                     s2 != NULL ? s2 + 3u * I64_NR : zero32,
                                     zero32);
        }
    }
    for (; j0 + 2u * I64_NR <= cols; j0 += 2u * I64_NR) {
        int16_t *d0 = out + j0 * kc_pad;
        int16_t *d1 = d0 + kc_pad * I64_NR;
        for (size_t q = 0; q < kq; q++) {
            const int16_t *s0 = b + (4u * q) * ldb + j0;
            const int16_t *s1 = s0 + ldb;
            const int16_t *s2 = s1 + ldb;
            const int16_t *s3 = s2 + ldb;
            const size_t off = q * (4u * I64_NR);
            i64_pack_b_quad32_cached(d0 + off, s0 + 0u * I64_NR,
                                     s1 + 0u * I64_NR, s2 + 0u * I64_NR,
                                     s3 + 0u * I64_NR);
            i64_pack_b_quad32_cached(d1 + off, s0 + 1u * I64_NR,
                                     s1 + 1u * I64_NR, s2 + 1u * I64_NR,
                                     s3 + 1u * I64_NR);
        }
        if (rem != 0) {
            const int16_t *s0 = b + (4u * kq) * ldb + j0;
            const int16_t *s1 = rem > 1u ? s0 + ldb : NULL;
            const int16_t *s2 = rem > 2u ? s0 + 2u * ldb : NULL;
            const size_t off = kq * (4u * I64_NR);
            i64_pack_b_quad32_cached(d0 + off, s0 + 0u * I64_NR,
                                     s1 != NULL ? s1 + 0u * I64_NR : zero32,
                                     s2 != NULL ? s2 + 0u * I64_NR : zero32,
                                     zero32);
            i64_pack_b_quad32_cached(d1 + off, s0 + 1u * I64_NR,
                                     s1 != NULL ? s1 + 1u * I64_NR : zero32,
                                     s2 != NULL ? s2 + 1u * I64_NR : zero32,
                                     zero32);
        }
    }
    for (; j0 < cols; j0 += I64_NR) {
        const size_t width = cols - j0 < I64_NR ? cols - j0 : I64_NR;
        int16_t *dst = out + j0 * kc_pad;
        if (width == I64_NR) {
            for (size_t q = 0; q < kq; q++) {
                const int16_t *s0 = b + (4u * q) * ldb + j0;
                i64_pack_b_quad32_cached(dst + q * (4u * I64_NR), s0, s0 + ldb,
                                         s0 + 2u * ldb, s0 + 3u * ldb);
            }
            if (rem != 0) {
                const int16_t *s0 = b + (4u * kq) * ldb + j0;
                i64_pack_b_quad32_cached(dst + kq * (4u * I64_NR), s0,
                                         rem > 1u ? s0 + ldb : zero32,
                                         rem > 2u ? s0 + 2u * ldb : zero32,
                                         zero32);
            }
        } else {
            int16_t tmp0[I64_NR] = {0};
            int16_t tmp1[I64_NR] = {0};
            int16_t tmp2[I64_NR] = {0};
            int16_t tmp3[I64_NR] = {0};
            for (size_t q = 0; q < kq; q++) {
                const int16_t *s0 = b + (4u * q) * ldb + j0;
                memcpy(tmp0, s0, width * sizeof(int16_t));
                memcpy(tmp1, s0 + ldb, width * sizeof(int16_t));
                memcpy(tmp2, s0 + 2u * ldb, width * sizeof(int16_t));
                memcpy(tmp3, s0 + 3u * ldb, width * sizeof(int16_t));
                i64_pack_b_quad32_cached(dst + q * (4u * I64_NR), tmp0, tmp1,
                                         tmp2, tmp3);
            }
            if (rem != 0) {
                const int16_t *s0 = b + (4u * kq) * ldb + j0;
                memcpy(tmp0, s0, width * sizeof(int16_t));
                if (rem > 1u) {
                    memcpy(tmp1, s0 + ldb, width * sizeof(int16_t));
                } else {
                    memset(tmp1, 0, sizeof tmp1);
                }
                if (rem > 2u) {
                    memcpy(tmp2, s0 + 2u * ldb, width * sizeof(int16_t));
                } else {
                    memset(tmp2, 0, sizeof tmp2);
                }
                i64_pack_b_quad32_cached(dst + kq * (4u * I64_NR), tmp0, tmp1,
                                         tmp2, zero32);
            }
        }
    }
}

// i64 SMOPA.D micro-kernels (2x4 primary, 2x3, 2x2, 4x1, 1x8, 1x4, unpacked).

#define I64_RECT_STEP(a0, a1, bm)                                              \
    do {                                                                       \
        svmopa_za64_s16_m(0, all16, all16, a0, svget4(bm, 0));                 \
        svmopa_za64_s16_m(1, all16, all16, a0, svget4(bm, 1));                 \
        svmopa_za64_s16_m(2, all16, all16, a0, svget4(bm, 2));                 \
        svmopa_za64_s16_m(3, all16, all16, a0, svget4(bm, 3));                 \
        svmopa_za64_s16_m(4, all16, all16, a1, svget4(bm, 0));                 \
        svmopa_za64_s16_m(5, all16, all16, a1, svget4(bm, 1));                 \
        svmopa_za64_s16_m(6, all16, all16, a1, svget4(bm, 2));                 \
        svmopa_za64_s16_m(7, all16, all16, a1, svget4(bm, 3));                 \
    } while (0)

#define I64_WIDE_STEP(zn, zm0, zm1)                                            \
    do {                                                                       \
        svmopa_za64_s16_m(0, all16, all16, zn, svget4(zm0, 0));                \
        svmopa_za64_s16_m(1, all16, all16, zn, svget4(zm0, 1));                \
        svmopa_za64_s16_m(2, all16, all16, zn, svget4(zm0, 2));                \
        svmopa_za64_s16_m(3, all16, all16, zn, svget4(zm0, 3));                \
        svmopa_za64_s16_m(4, all16, all16, zn, svget4(zm1, 0));                \
        svmopa_za64_s16_m(5, all16, all16, zn, svget4(zm1, 1));                \
        svmopa_za64_s16_m(6, all16, all16, zn, svget4(zm1, 2));                \
        svmopa_za64_s16_m(7, all16, all16, zn, svget4(zm1, 3));                \
    } while (0)

#define I64_2X2_STEP(a0, a1, bm)                                               \
    do {                                                                       \
        svmopa_za64_s16_m(0, all16, all16, a0, svget2(bm, 0));                 \
        svmopa_za64_s16_m(1, all16, all16, a0, svget2(bm, 1));                 \
        svmopa_za64_s16_m(2, all16, all16, a1, svget2(bm, 0));                 \
        svmopa_za64_s16_m(3, all16, all16, a1, svget2(bm, 1));                 \
    } while (0)

#define I64_2X3_STEP(a0, a1, bm)                                               \
    do {                                                                       \
        svmopa_za64_s16_m(0, all16, all16, a0, svget4(bm, 0));                 \
        svmopa_za64_s16_m(1, all16, all16, a0, svget4(bm, 1));                 \
        svmopa_za64_s16_m(2, all16, all16, a0, svget4(bm, 2));                 \
        svmopa_za64_s16_m(4, all16, all16, a1, svget4(bm, 0));                 \
        svmopa_za64_s16_m(5, all16, all16, a1, svget4(bm, 1));                 \
        svmopa_za64_s16_m(6, all16, all16, a1, svget4(bm, 2));                 \
    } while (0)

#define I64_4X1_STEP(a0, a1, a2, a3, b0)                                       \
    do {                                                                       \
        svmopa_za64_s16_m(0, all16, all16, a0, b0);                            \
        svmopa_za64_s16_m(1, all16, all16, a1, b0);                            \
        svmopa_za64_s16_m(2, all16, all16, a2, b0);                            \
        svmopa_za64_s16_m(3, all16, all16, a3, b0);                            \
    } while (0)

static inline __attribute__((always_inline)) void
i64_rect_block(const int16_t *ap, const int16_t *bp, int64_t *c, size_t ldc,
               uint32_t rows, size_t cols, size_t kq, int accumulate,
               int stream_c)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svbool_t all64 = svptrue_b64();
    const svcount_t full16 = svptrue_c16();
    const svbool_t c0 = svwhilelt_b64_u64(0, cols);
    const svbool_t c1 = svwhilelt_b64_u64(I64_TILE, cols);
    const svbool_t c2 = svwhilelt_b64_u64(2u * I64_TILE, cols);
    const svbool_t c3 = svwhilelt_b64_u64(3u * I64_TILE, cols);
    const size_t o1 = cols > I64_TILE ? I64_TILE : 0;
    const size_t o2 = cols > 2u * I64_TILE ? 2u * I64_TILE : 0;
    const size_t o3 = cols > 3u * I64_TILE ? 3u * I64_TILE : 0;
    if (accumulate) {
        if (rows < I64_MR) {
            svzero_za();
        }
        const uint32_t top = rows < I64_TILE ? rows : I64_TILE;
        const int64_t *row = c;
        for (uint32_t r = 0; r < top; r++) {
            svld1_hor_za64(0, r, c0, row);
            svld1_hor_za64(1, r, c1, row + o1);
            svld1_hor_za64(2, r, c2, row + o2);
            svld1_hor_za64(3, r, c3, row + o3);
            row += ldc;
        }
        for (uint32_t r = 0; r + I64_TILE < rows; r++) {
            svld1_hor_za64(4, r, c0, row);
            svld1_hor_za64(5, r, c1, row + o1);
            svld1_hor_za64(6, r, c2, row + o2);
            svld1_hor_za64(7, r, c3, row + o3);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    size_t q = 0;
    if (kq >= 4u) {
        svint16x4_t zn0 = svld1_s16_x4(full16, ap);
        svint16x4_t zm00 = svld1_s16_x4(full16, bp);
        svint16x4_t zm01 = svld1_s16_x4(full16, bp + 128u);
        for (; q + 6u <= kq; q += 4u) {
            const svint16x4_t zn1 = svld1_s16_x4(full16, ap + (q + 2u) * 64u);
            const svint16x4_t zm10 = svld1_s16_x4(full16, bp + (q + 2u) * 128u);
            I64_RECT_STEP(svget4(zn0, 0), svget4(zn0, 1), zm00);
            const svint16x4_t zm11 = svld1_s16_x4(full16, bp + (q + 3u) * 128u);
            I64_RECT_STEP(svget4(zn0, 2), svget4(zn0, 3), zm01);
            zn0 = svld1_s16_x4(full16, ap + (q + 4u) * 64u);
            zm00 = svld1_s16_x4(full16, bp + (q + 4u) * 128u);
            I64_RECT_STEP(svget4(zn1, 0), svget4(zn1, 1), zm10);
            zm01 = svld1_s16_x4(full16, bp + (q + 5u) * 128u);
            I64_RECT_STEP(svget4(zn1, 2), svget4(zn1, 3), zm11);
        }
        I64_RECT_STEP(svget4(zn0, 0), svget4(zn0, 1), zm00);
        I64_RECT_STEP(svget4(zn0, 2), svget4(zn0, 3), zm01);
        q += 2u;
    }
    for (; q < kq; q++) {
        const svint16x2_t zn = svld1_s16_x2(full16, ap + q * 64u);
        const svint16x4_t zm = svld1_s16_x4(full16, bp + q * 128u);
        I64_RECT_STEP(svget2(zn, 0), svget2(zn, 1), zm);
    }
    if (stream_c && cols >= I64_NR) {
        const svint64_t none = svundef_s64();
        const svcount_t full64 = svptrue_c64();
        const uint32_t top = rows < I64_TILE ? rows : I64_TILE;
        int64_t *row = c;
        for (uint32_t r = 0; r < top; r++) {
            svstnt1_s64_x4(full64, row,
                           svcreate4(svread_hor_za64_s64_m(none, all64, 0, r),
                                     svread_hor_za64_s64_m(none, all64, 1, r),
                                     svread_hor_za64_s64_m(none, all64, 2, r),
                                     svread_hor_za64_s64_m(none, all64, 3, r)));
            row += ldc;
        }
        for (uint32_t r = 0; r + I64_TILE < rows; r++) {
            svstnt1_s64_x4(full64, row,
                           svcreate4(svread_hor_za64_s64_m(none, all64, 4, r),
                                     svread_hor_za64_s64_m(none, all64, 5, r),
                                     svread_hor_za64_s64_m(none, all64, 6, r),
                                     svread_hor_za64_s64_m(none, all64, 7, r)));
            row += ldc;
        }
        return;
    }
    const uint32_t top = rows < I64_TILE ? rows : I64_TILE;
    int64_t *row = c;
    for (uint32_t r = 0; r < top; r++) {
        svst1_hor_za64(0, r, c0, row);
        svst1_hor_za64(1, r, c1, row + o1);
        svst1_hor_za64(2, r, c2, row + o2);
        svst1_hor_za64(3, r, c3, row + o3);
        row += ldc;
    }
    for (uint32_t r = 0; r + I64_TILE < rows; r++) {
        svst1_hor_za64(4, r, c0, row);
        svst1_hor_za64(5, r, c1, row + o1);
        svst1_hor_za64(6, r, c2, row + o2);
        svst1_hor_za64(7, r, c3, row + o3);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
i64_rect_block_2x2(const int16_t *ap, const int16_t *bp, int64_t *c, size_t ldc,
                   uint32_t rows, size_t cols, size_t kq, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t full16 = svptrue_c16();
    const svbool_t c0 = svwhilelt_b64_u64(0, cols);
    const svbool_t c1 = svwhilelt_b64_u64(I64_TILE, cols);
    const size_t o1 = cols > I64_TILE ? I64_TILE : 0;
    if (accumulate) {
        if (rows < I64_MR) {
            svzero_za();
        }
        const uint32_t top = rows < I64_TILE ? rows : I64_TILE;
        const int64_t *row = c;
        for (uint32_t r = 0; r < top; r++) {
            svld1_hor_za64(0, r, c0, row);
            svld1_hor_za64(1, r, c1, row + o1);
            row += ldc;
        }
        for (uint32_t r = 0; r + I64_TILE < rows; r++) {
            svld1_hor_za64(2, r, c0, row);
            svld1_hor_za64(3, r, c1, row + o1);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    size_t q = 0;
    for (; q + 2u <= kq; q += 2u) {
        const svint16x4_t zn = svld1_s16_x4(full16, ap + q * 64u);
        const svint16x2_t zm0 = svld1_s16_x2(full16, bp + q * 128u);
        const svint16x2_t zm1 = svld1_s16_x2(full16, bp + (q + 1u) * 128u);
        I64_2X2_STEP(svget4(zn, 0), svget4(zn, 1), zm0);
        I64_2X2_STEP(svget4(zn, 2), svget4(zn, 3), zm1);
    }
    for (; q < kq; q++) {
        const svint16x2_t zn = svld1_s16_x2(full16, ap + q * 64u);
        const svint16x2_t zm = svld1_s16_x2(full16, bp + q * 128u);
        I64_2X2_STEP(svget2(zn, 0), svget2(zn, 1), zm);
    }
    const uint32_t top = rows < I64_TILE ? rows : I64_TILE;
    int64_t *row = c;
    for (uint32_t r = 0; r < top; r++) {
        svst1_hor_za64(0, r, c0, row);
        svst1_hor_za64(1, r, c1, row + o1);
        row += ldc;
    }
    for (uint32_t r = 0; r + I64_TILE < rows; r++) {
        svst1_hor_za64(2, r, c0, row);
        svst1_hor_za64(3, r, c1, row + o1);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
i64_rect_block_2x3(const int16_t *ap, const int16_t *bp, int64_t *c, size_t ldc,
                   uint32_t rows, size_t cols, size_t kq, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t full16 = svptrue_c16();
    const svbool_t c0 = svwhilelt_b64_u64(0, cols);
    const svbool_t c1 = svwhilelt_b64_u64(I64_TILE, cols);
    const svbool_t c2 = svwhilelt_b64_u64(2u * I64_TILE, cols);
    const size_t o1 = cols > I64_TILE ? I64_TILE : 0;
    const size_t o2 = cols > 2u * I64_TILE ? 2u * I64_TILE : 0;
    if (accumulate) {
        if (rows < I64_MR) {
            svzero_za();
        }
        const uint32_t top = rows < I64_TILE ? rows : I64_TILE;
        const int64_t *row = c;
        for (uint32_t r = 0; r < top; r++) {
            svld1_hor_za64(0, r, c0, row);
            svld1_hor_za64(1, r, c1, row + o1);
            svld1_hor_za64(2, r, c2, row + o2);
            row += ldc;
        }
        for (uint32_t r = 0; r + I64_TILE < rows; r++) {
            svld1_hor_za64(4, r, c0, row);
            svld1_hor_za64(5, r, c1, row + o1);
            svld1_hor_za64(6, r, c2, row + o2);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    size_t q = 0;
    for (; q + 2u <= kq; q += 2u) {
        const svint16x4_t zn = svld1_s16_x4(full16, ap + q * 64u);
        const svint16x4_t zm0 = svld1_s16_x4(full16, bp + q * 128u);
        const svint16x4_t zm1 = svld1_s16_x4(full16, bp + (q + 1u) * 128u);
        I64_2X3_STEP(svget4(zn, 0), svget4(zn, 1), zm0);
        I64_2X3_STEP(svget4(zn, 2), svget4(zn, 3), zm1);
    }
    for (; q < kq; q++) {
        const svint16x2_t zn = svld1_s16_x2(full16, ap + q * 64u);
        const svint16x4_t zm = svld1_s16_x4(full16, bp + q * 128u);
        I64_2X3_STEP(svget2(zn, 0), svget2(zn, 1), zm);
    }
    const uint32_t top = rows < I64_TILE ? rows : I64_TILE;
    int64_t *row = c;
    for (uint32_t r = 0; r < top; r++) {
        svst1_hor_za64(0, r, c0, row);
        svst1_hor_za64(1, r, c1, row + o1);
        svst1_hor_za64(2, r, c2, row + o2);
        row += ldc;
    }
    for (uint32_t r = 0; r + I64_TILE < rows; r++) {
        svst1_hor_za64(4, r, c0, row);
        svst1_hor_za64(5, r, c1, row + o1);
        svst1_hor_za64(6, r, c2, row + o2);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
i64_rect_block_4x1(const int16_t *ap0, const int16_t *ap1, const int16_t *bp,
                   int64_t *c, size_t ldc, uint32_t rows, size_t cols,
                   size_t kq, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t full16 = svptrue_c16();
    const svbool_t c0 = svwhilelt_b64_u64(0, cols);
    if (accumulate) {
        if (rows < 2u * I64_MR) {
            svzero_za();
        }
        const int64_t *row = c;
        for (uint32_t r = 0; r < I64_TILE; r++) {
            svld1_hor_za64(0, r, c0, row);
            row += ldc;
        }
        for (uint32_t r = 0; r < I64_TILE; r++) {
            svld1_hor_za64(1, r, c0, row);
            row += ldc;
        }
        const uint32_t r2 = rows - I64_MR < I64_TILE ? rows - I64_MR : I64_TILE;
        for (uint32_t r = 0; r < r2; r++) {
            svld1_hor_za64(2, r, c0, row);
            row += ldc;
        }
        for (uint32_t r = 0; r + I64_MR + I64_TILE < rows; r++) {
            svld1_hor_za64(3, r, c0, row);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    size_t q = 0;
    for (; q + 2u <= kq; q += 2u) {
        const svint16x4_t zn0 = svld1_s16_x4(full16, ap0 + q * 64u);
        const svint16x4_t zn1 = svld1_s16_x4(full16, ap1 + q * 64u);
        const svint16_t b0 = svld1_s16(all16, bp + q * 128u);
        const svint16_t b1 = svld1_s16(all16, bp + (q + 1u) * 128u);
        I64_4X1_STEP(svget4(zn0, 0), svget4(zn0, 1), svget4(zn1, 0),
                     svget4(zn1, 1), b0);
        I64_4X1_STEP(svget4(zn0, 2), svget4(zn0, 3), svget4(zn1, 2),
                     svget4(zn1, 3), b1);
    }
    for (; q < kq; q++) {
        const svint16x2_t zn0 = svld1_s16_x2(full16, ap0 + q * 64u);
        const svint16x2_t zn1 = svld1_s16_x2(full16, ap1 + q * 64u);
        const svint16_t b0 = svld1_s16(all16, bp + q * 128u);
        I64_4X1_STEP(svget2(zn0, 0), svget2(zn0, 1), svget2(zn1, 0),
                     svget2(zn1, 1), b0);
    }
    int64_t *row = c;
    for (uint32_t r = 0; r < I64_TILE; r++) {
        svst1_hor_za64(0, r, c0, row);
        row += ldc;
    }
    for (uint32_t r = 0; r < I64_TILE; r++) {
        svst1_hor_za64(1, r, c0, row);
        row += ldc;
    }
    const uint32_t r2 = rows - I64_MR < I64_TILE ? rows - I64_MR : I64_TILE;
    for (uint32_t r = 0; r < r2; r++) {
        svst1_hor_za64(2, r, c0, row);
        row += ldc;
    }
    for (uint32_t r = 0; r + I64_MR + I64_TILE < rows; r++) {
        svst1_hor_za64(3, r, c0, row);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
i64_wide_packed_block(const int16_t *ap, const int16_t *bp0, const int16_t *bp1,
                      int64_t *c, size_t ldc, uint32_t rows, size_t cols,
                      size_t kq, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t full16 = svptrue_c16();
    const svbool_t on0 = svwhilelt_b64_u64(0, cols);
    const svbool_t on1 = svwhilelt_b64_u64(I64_TILE, cols);
    const svbool_t on2 = svwhilelt_b64_u64(2u * I64_TILE, cols);
    const svbool_t on3 = svwhilelt_b64_u64(3u * I64_TILE, cols);
    const svbool_t on4 = svwhilelt_b64_u64(4u * I64_TILE, cols);
    const svbool_t on5 = svwhilelt_b64_u64(5u * I64_TILE, cols);
    const svbool_t on6 = svwhilelt_b64_u64(6u * I64_TILE, cols);
    const svbool_t on7 = svwhilelt_b64_u64(7u * I64_TILE, cols);
    const size_t o1 = cols > I64_TILE ? I64_TILE : 0;
    const size_t o2 = cols > 2u * I64_TILE ? 2u * I64_TILE : 0;
    const size_t o3 = cols > 3u * I64_TILE ? 3u * I64_TILE : 0;
    const size_t o4 = cols > 4u * I64_TILE ? 4u * I64_TILE : 0;
    const size_t o5 = cols > 5u * I64_TILE ? 5u * I64_TILE : 0;
    const size_t o6 = cols > 6u * I64_TILE ? 6u * I64_TILE : 0;
    const size_t o7 = cols > 7u * I64_TILE ? 7u * I64_TILE : 0;
    if (accumulate) {
        if (rows < I64_TILE) {
            svzero_za();
        }
        const int64_t *row = c;
        for (uint32_t r = 0; r < rows; r++) {
            svld1_hor_za64(0, r, on0, row);
            svld1_hor_za64(1, r, on1, row + o1);
            svld1_hor_za64(2, r, on2, row + o2);
            svld1_hor_za64(3, r, on3, row + o3);
            svld1_hor_za64(4, r, on4, row + o4);
            svld1_hor_za64(5, r, on5, row + o5);
            svld1_hor_za64(6, r, on6, row + o6);
            svld1_hor_za64(7, r, on7, row + o7);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    for (size_t q = 0; q < kq; q++) {
        const svint16_t zn = svld1_s16(all16, ap + q * 64u);
        const svint16x4_t zm0 = svld1_s16_x4(full16, bp0 + q * 128u);
        const svint16x4_t zm1 = svld1_s16_x4(full16, bp1 + q * 128u);
        I64_WIDE_STEP(zn, zm0, zm1);
    }
    int64_t *row = c;
    for (uint32_t r = 0; r < rows; r++) {
        svst1_hor_za64(0, r, on0, row);
        svst1_hor_za64(1, r, on1, row + o1);
        svst1_hor_za64(2, r, on2, row + o2);
        svst1_hor_za64(3, r, on3, row + o3);
        svst1_hor_za64(4, r, on4, row + o4);
        svst1_hor_za64(5, r, on5, row + o5);
        svst1_hor_za64(6, r, on6, row + o6);
        svst1_hor_za64(7, r, on7, row + o7);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
i64_wide_packed_block_1x4(const int16_t *ap, const int16_t *bp, int64_t *c,
                          size_t ldc, uint32_t rows, size_t cols, size_t kq,
                          int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t full16 = svptrue_c16();
    const svbool_t c0 = svwhilelt_b64_u64(0, cols);
    const svbool_t c1 = svwhilelt_b64_u64(I64_TILE, cols);
    const svbool_t c2 = svwhilelt_b64_u64(2u * I64_TILE, cols);
    const svbool_t c3 = svwhilelt_b64_u64(3u * I64_TILE, cols);
    const size_t o1 = cols > I64_TILE ? I64_TILE : 0;
    const size_t o2 = cols > 2u * I64_TILE ? 2u * I64_TILE : 0;
    const size_t o3 = cols > 3u * I64_TILE ? 3u * I64_TILE : 0;
    if (accumulate) {
        if (rows < I64_TILE) {
            svzero_za();
        }
        const int64_t *row = c;
        for (uint32_t r = 0; r < rows; r++) {
            svld1_hor_za64(0, r, c0, row);
            svld1_hor_za64(1, r, c1, row + o1);
            svld1_hor_za64(2, r, c2, row + o2);
            svld1_hor_za64(3, r, c3, row + o3);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    for (size_t q = 0; q < kq; q++) {
        const svint16_t zn = svld1_s16(all16, ap + q * 64u);
        const svint16x4_t zm = svld1_s16_x4(full16, bp + q * 128u);
        svmopa_za64_s16_m(0, all16, all16, zn, svget4(zm, 0));
        svmopa_za64_s16_m(1, all16, all16, zn, svget4(zm, 1));
        svmopa_za64_s16_m(2, all16, all16, zn, svget4(zm, 2));
        svmopa_za64_s16_m(3, all16, all16, zn, svget4(zm, 3));
    }
    int64_t *row = c;
    for (uint32_t r = 0; r < rows; r++) {
        svst1_hor_za64(0, r, c0, row);
        svst1_hor_za64(1, r, c1, row + o1);
        svst1_hor_za64(2, r, c2, row + o2);
        svst1_hor_za64(3, r, c3, row + o3);
        row += ldc;
    }
}

// Helper: interleave 4 rows x 32 cols of B into 4 int16x4 vectors (each 8 cols).
static inline __attribute__((always_inline)) svint16x4_t
i64_zip4_32(svint16_t r0, svint16_t r1, svint16_t r2, svint16_t r3)
    __arm_streaming
{
    const svint32_t ab0 = svreinterpret_s32_s16(svzip1_s16(r0, r1));
    const svint32_t ab1 = svreinterpret_s32_s16(svzip2_s16(r0, r1));
    const svint32_t cd0 = svreinterpret_s32_s16(svzip1_s16(r2, r3));
    const svint32_t cd1 = svreinterpret_s32_s16(svzip2_s16(r2, r3));
    return svcreate4(svreinterpret_s16_s32(svzip1_s32(ab0, cd0)),
                     svreinterpret_s16_s32(svzip2_s32(ab0, cd0)),
                     svreinterpret_s16_s32(svzip1_s32(ab1, cd1)),
                     svreinterpret_s16_s32(svzip2_s32(ab1, cd1)));
}

// Unpacked-B 1x8 wide micro-kernel (rows <= 8, cols <= 64, ap stride 32 int16).
static inline __attribute__((always_inline)) void
i64_wide_unpacked_block(const int16_t *ap, const int16_t *b, size_t ldb,
                        int64_t *c, size_t ldc, uint32_t rows, size_t cols,
                        size_t kc, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t live16 = svwhilelt_c16_u64(0, cols, 2);
    const svbool_t on0 = svwhilelt_b64_u64(0, cols);
    const svbool_t on1 = svwhilelt_b64_u64(I64_TILE, cols);
    const svbool_t on2 = svwhilelt_b64_u64(2u * I64_TILE, cols);
    const svbool_t on3 = svwhilelt_b64_u64(3u * I64_TILE, cols);
    const svbool_t on4 = svwhilelt_b64_u64(4u * I64_TILE, cols);
    const svbool_t on5 = svwhilelt_b64_u64(5u * I64_TILE, cols);
    const svbool_t on6 = svwhilelt_b64_u64(6u * I64_TILE, cols);
    const svbool_t on7 = svwhilelt_b64_u64(7u * I64_TILE, cols);
    const size_t o1 = cols > I64_TILE ? I64_TILE : 0;
    const size_t o2 = cols > 2u * I64_TILE ? 2u * I64_TILE : 0;
    const size_t o3 = cols > 3u * I64_TILE ? 3u * I64_TILE : 0;
    const size_t o4 = cols > 4u * I64_TILE ? 4u * I64_TILE : 0;
    const size_t o5 = cols > 5u * I64_TILE ? 5u * I64_TILE : 0;
    const size_t o6 = cols > 6u * I64_TILE ? 6u * I64_TILE : 0;
    const size_t o7 = cols > 7u * I64_TILE ? 7u * I64_TILE : 0;
    if (accumulate) {
        if (rows < I64_TILE) {
            svzero_za();
        }
        const int64_t *row = c;
        for (uint32_t r = 0; r < rows; r++) {
            svld1_hor_za64(0, r, on0, row);
            svld1_hor_za64(1, r, on1, row + o1);
            svld1_hor_za64(2, r, on2, row + o2);
            svld1_hor_za64(3, r, on3, row + o3);
            svld1_hor_za64(4, r, on4, row + o4);
            svld1_hor_za64(5, r, on5, row + o5);
            svld1_hor_za64(6, r, on6, row + o6);
            svld1_hor_za64(7, r, on7, row + o7);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    const size_t kq = kc / 4u;
    for (size_t q = 0; q < kq; q++) {
        const svint16_t zn = svld1_s16(all16, ap + q * 32u);
        const int16_t *brow = b + (4u * q) * ldb;
        const svint16x2_t r0 = svld1_s16_x2(live16, brow);
        const svint16x2_t r1 = svld1_s16_x2(live16, brow + ldb);
        const svint16x2_t r2 = svld1_s16_x2(live16, brow + 2u * ldb);
        const svint16x2_t r3 = svld1_s16_x2(live16, brow + 3u * ldb);
        const svint16x4_t zm0 =
            i64_zip4_32(svget2(r0, 0), svget2(r1, 0), svget2(r2, 0),
                        svget2(r3, 0));
        const svint16x4_t zm1 =
            i64_zip4_32(svget2(r0, 1), svget2(r1, 1), svget2(r2, 1),
                        svget2(r3, 1));
        I64_WIDE_STEP(zn, zm0, zm1);
    }
    const size_t rem = kc & 3u;
    if (rem != 0) {
        const svint16_t zn = svld1_s16(all16, ap + kq * 32u);
        const svint16_t z = svdup_s16(0);
        const svint16x2_t z2 = svcreate2(z, z);
        const int16_t *brow = b + (4u * kq) * ldb;
        const svint16x2_t r0 = svld1_s16_x2(live16, brow);
        const svint16x2_t r1 = rem > 1u ? svld1_s16_x2(live16, brow + ldb) : z2;
        const svint16x2_t r2 =
            rem > 2u ? svld1_s16_x2(live16, brow + 2u * ldb) : z2;
        const svint16x4_t zm0 =
            i64_zip4_32(svget2(r0, 0), svget2(r1, 0), svget2(r2, 0), z);
        const svint16x4_t zm1 =
            i64_zip4_32(svget2(r0, 1), svget2(r1, 1), svget2(r2, 1), z);
        I64_WIDE_STEP(zn, zm0, zm1);
    }
    int64_t *row = c;
    for (uint32_t r = 0; r < rows; r++) {
        svst1_hor_za64(0, r, on0, row);
        svst1_hor_za64(1, r, on1, row + o1);
        svst1_hor_za64(2, r, on2, row + o2);
        svst1_hor_za64(3, r, on3, row + o3);
        svst1_hor_za64(4, r, on4, row + o4);
        svst1_hor_za64(5, r, on5, row + o5);
        svst1_hor_za64(6, r, on6, row + o6);
        svst1_hor_za64(7, r, on7, row + o7);
        row += ldc;
    }
}

// Unpacked-B 2x4 micro-kernel (rows <= 16, cols <= 32, ap stride 64 int16).
static inline __attribute__((always_inline)) void
i64_rect_unpacked_block(const int16_t *ap, const int16_t *b, size_t ldb,
                        int64_t *c, size_t ldc, uint32_t rows, size_t cols,
                        size_t kc, int accumulate, int pf)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t full16 = svptrue_c16();
    const svbool_t live16 =
        svwhilelt_b16_u64(0, cols < I64_NR ? cols : I64_NR);
    const svbool_t c0 = svwhilelt_b64_u64(0, cols);
    const svbool_t c1 = svwhilelt_b64_u64(I64_TILE, cols);
    const svbool_t c2 = svwhilelt_b64_u64(2u * I64_TILE, cols);
    const svbool_t c3 = svwhilelt_b64_u64(3u * I64_TILE, cols);
    const size_t o1 = cols > I64_TILE ? I64_TILE : 0;
    const size_t o2 = cols > 2u * I64_TILE ? 2u * I64_TILE : 0;
    const size_t o3 = cols > 3u * I64_TILE ? 3u * I64_TILE : 0;
    const int do_pf = pf && ldb >= 256u;
    if (accumulate) {
        if (rows < I64_MR) {
            svzero_za();
        }
        const uint32_t top = rows < I64_TILE ? rows : I64_TILE;
        const int64_t *row = c;
        for (uint32_t r = 0; r < top; r++) {
            svld1_hor_za64(0, r, c0, row);
            svld1_hor_za64(1, r, c1, row + o1);
            svld1_hor_za64(2, r, c2, row + o2);
            svld1_hor_za64(3, r, c3, row + o3);
            row += ldc;
        }
        for (uint32_t r = 0; r + I64_TILE < rows; r++) {
            svld1_hor_za64(4, r, c0, row);
            svld1_hor_za64(5, r, c1, row + o1);
            svld1_hor_za64(6, r, c2, row + o2);
            svld1_hor_za64(7, r, c3, row + o3);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    const size_t kq = kc / 4u;
    for (size_t q = 0; q < kq; q++) {
        const int16_t *brow = b + (4u * q) * ldb;
        if (do_pf && q + 4u < kq) {
            const int16_t *pfb = brow + 16u * ldb;
            __builtin_prefetch(pfb);
            __builtin_prefetch(pfb + ldb);
            __builtin_prefetch(pfb + 2u * ldb);
            __builtin_prefetch(pfb + 3u * ldb);
        }
        const svint16x2_t zn = svld1_s16_x2(full16, ap + q * 64u);
        const svint16_t r0 = svld1_s16(live16, brow);
        const svint16_t r1 = svld1_s16(live16, brow + ldb);
        const svint16_t r2 = svld1_s16(live16, brow + 2u * ldb);
        const svint16_t r3 = svld1_s16(live16, brow + 3u * ldb);
        const svint16x4_t zm = i64_zip4_32(r0, r1, r2, r3);
        I64_RECT_STEP(svget2(zn, 0), svget2(zn, 1), zm);
    }
    const size_t rem = kc & 3u;
    if (rem != 0) {
        const svint16x2_t zn = svld1_s16_x2(full16, ap + kq * 64u);
        const svint16_t z = svdup_s16(0);
        const int16_t *brow = b + (4u * kq) * ldb;
        const svint16_t r0 = svld1_s16(live16, brow);
        const svint16_t r1 = rem > 1u ? svld1_s16(live16, brow + ldb) : z;
        const svint16_t r2 = rem > 2u ? svld1_s16(live16, brow + 2u * ldb) : z;
        const svint16x4_t zm = i64_zip4_32(r0, r1, r2, z);
        I64_RECT_STEP(svget2(zn, 0), svget2(zn, 1), zm);
    }
    const uint32_t top = rows < I64_TILE ? rows : I64_TILE;
    int64_t *row = c;
    for (uint32_t r = 0; r < top; r++) {
        svst1_hor_za64(0, r, c0, row);
        svst1_hor_za64(1, r, c1, row + o1);
        svst1_hor_za64(2, r, c2, row + o2);
        svst1_hor_za64(3, r, c3, row + o3);
        row += ldc;
    }
    for (uint32_t r = 0; r + I64_TILE < rows; r++) {
        svst1_hor_za64(4, r, c0, row);
        svst1_hor_za64(5, r, c1, row + o1);
        svst1_hor_za64(6, r, c2, row + o2);
        svst1_hor_za64(7, r, c3, row + o3);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
i64_rect_panel_inner(const int16_t *ap, const int16_t *bp, int64_t *c,
                     size_t ldc, uint32_t rows, size_t cols, size_t kc,
                     int accumulate, int stream_c)
    __arm_streaming __arm_inout("za")
{
    const size_t kq = pad_quad(kc) / 4u;
    const size_t kc_pad = 4u * kq;
    if (rows <= I64_TILE && !stream_c) {
        size_t j = 0;
        for (; j + I64_NR < cols; j += I64_WIDE_COLS) {
            i64_wide_packed_block(ap, bp + j * kc_pad,
                                  bp + (j + I64_NR) * kc_pad, c + j, ldc, rows,
                                  cols - j, kq, accumulate);
        }
        if (j < cols) {
            i64_wide_packed_block_1x4(ap, bp + j * kc_pad, c + j, ldc, rows,
                                      cols - j, kq, accumulate);
        }
        return;
    }
    size_t j = 0;
    for (; j + 3u * I64_TILE < cols; j += I64_NR) {
        i64_rect_block(ap, bp + j * kc_pad, c + j, ldc, rows, cols - j, kq,
                       accumulate, stream_c);
    }
    if (j < cols) {
        const size_t rem = cols - j;
        if (rem <= 2u * I64_TILE) {
            i64_rect_block_2x2(ap, bp + j * kc_pad, c + j, ldc, rows, rem, kq,
                               accumulate);
        } else {
            i64_rect_block_2x3(ap, bp + j * kc_pad, c + j, ldc, rows, rem, kq,
                               accumulate);
        }
    }
}

static inline __attribute__((always_inline)) void
i64_rect_panel_pair_inner(const int16_t *ap0, const int16_t *ap1,
                          const int16_t *bp, int64_t *c, size_t ldc,
                          uint32_t rows, size_t cols, size_t kc, int accumulate,
                          int stream_c)
    __arm_streaming __arm_inout("za")
{
    const size_t kq = pad_quad(kc) / 4u;
    const size_t kc_pad = 4u * kq;
    const size_t full = (cols / I64_NR) * I64_NR;
    const size_t rem = cols - full;
    for (size_t j = 0; j < full; j += I64_NR) {
        i64_rect_block(ap0, bp + j * kc_pad, c + j, ldc, I64_MR, I64_NR, kq,
                       accumulate, stream_c);
        i64_rect_block(ap1, bp + j * kc_pad, c + (size_t)I64_MR * ldc + j, ldc,
                       rows - I64_MR, I64_NR, kq, accumulate, stream_c);
    }
    if (rem > 0) {
        if (rem <= I64_TILE) {
            i64_rect_block_4x1(ap0, ap1, bp + full * kc_pad, c + full, ldc,
                               rows, rem, kq, accumulate);
        } else if (rem <= 2u * I64_TILE) {
            i64_rect_block_2x2(ap0, bp + full * kc_pad, c + full, ldc, I64_MR,
                               rem, kq, accumulate);
            i64_rect_block_2x2(ap1, bp + full * kc_pad,
                               c + (size_t)I64_MR * ldc + full, ldc,
                               rows - I64_MR, rem, kq, accumulate);
        } else if (rem <= 3u * I64_TILE) {
            i64_rect_block_2x3(ap0, bp + full * kc_pad, c + full, ldc, I64_MR,
                               rem, kq, accumulate);
            i64_rect_block_2x3(ap1, bp + full * kc_pad,
                               c + (size_t)I64_MR * ldc + full, ldc,
                               rows - I64_MR, rem, kq, accumulate);
        } else {
            i64_rect_block(ap0, bp + full * kc_pad, c + full, ldc, I64_MR, rem,
                           kq, accumulate, stream_c);
            i64_rect_block(ap1, bp + full * kc_pad,
                           c + (size_t)I64_MR * ldc + full, ldc, rows - I64_MR,
                           rem, kq, accumulate, stream_c);
        }
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i64_rect_panel(const int16_t *ap, const int16_t *bp, int64_t *c,
                           size_t ldc, uint32_t rows, size_t cols, size_t kc,
                           int accumulate, int stream_c)
{
    i64_rect_panel_inner(ap, bp, c, ldc, rows, cols, kc, accumulate, stream_c);
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i64_rect_panel_pair(const int16_t *ap0, const int16_t *ap1,
                                const int16_t *bp, int64_t *c, size_t ldc,
                                uint32_t rows, size_t cols, size_t kc,
                                int accumulate, int stream_c)
{
    i64_rect_panel_pair_inner(ap0, ap1, bp, c, ldc, rows, cols, kc, accumulate,
                              stream_c);
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i64_wide_panel(const int16_t *ap, const int16_t *b, size_t ldb,
                           int64_t *c, size_t ldc, uint32_t rows, size_t cols,
                           size_t kc, int accumulate)
{
    for (size_t j = 0; j < cols; j += I64_WIDE_COLS) {
        i64_wide_unpacked_block(ap, b + j, ldb, c + j, ldc, rows, cols - j, kc,
                                accumulate);
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i64_narrow_k_rows(const int16_t *a, size_t lda, const int16_t *b,
                              size_t ldb, int64_t *c, size_t ldc, uint32_t rows,
                              size_t cols, size_t k, int16_t *ap)
{
    for (uint32_t i0 = 0; i0 < rows; i0 += I64_TILE) {
        const uint32_t blk = rows - i0 < I64_TILE ? rows - i0 : I64_TILE;
        if (k >= 4u) {
            i64_pack_a_quads_inner(a + (size_t)i0 * lda, lda, blk, 0, k / 4u,
                                   I64_TILE, ap, 0);
        }
        if ((k & 3u) != 0) {
            i64_pack_a_tail_scalar(a + (size_t)i0 * lda, lda, blk, 0, k,
                                   I64_TILE, ap);
        }
        for (size_t j = 0; j < cols; j += I64_WIDE_COLS) {
            i64_wide_unpacked_block(ap, b + j, ldb, c + (size_t)i0 * ldc + j,
                                    ldc, blk, cols - j, k, 0);
        }
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i64_thin_unpacked_strip(const int16_t *ap_all, size_t m,
                                    const int16_t *b, size_t ldb, int64_t *c,
                                    size_t ldc, size_t cols, size_t kc,
                                    int accumulate)
{
    const size_t kc_pad = pad_quad(kc);
    const size_t full16 = (m / I64_MR) * I64_MR;
    const uint32_t tail = (uint32_t)(m - full16);
    if (tail == 0 || tail > I64_TILE) {
        for (size_t j = 0; j < cols; j += I64_NR) {
            for (size_t i0 = 0; i0 < m; i0 += I64_MR) {
                const uint32_t rows =
                    (uint32_t)(m - i0 < I64_MR ? m - i0 : I64_MR);
                i64_rect_unpacked_block(ap_all + i0 * kc_pad, b + j, ldb,
                                        c + i0 * ldc + j, ldc, rows, cols - j,
                                        kc, accumulate, i0 == 0);
            }
        }
    } else {
        for (size_t j = 0; j < cols; j += I64_WIDE_COLS) {
            const size_t rem_cols = cols - j;
            for (size_t i0 = 0; i0 < full16; i0 += I64_MR) {
                i64_rect_unpacked_block(ap_all + i0 * kc_pad, b + j, ldb,
                                        c + i0 * ldc + j, ldc, I64_MR, rem_cols,
                                        kc, accumulate, i0 == 0);
                if (rem_cols > I64_NR) {
                    i64_rect_unpacked_block(
                        ap_all + i0 * kc_pad, b + j + I64_NR, ldb,
                        c + i0 * ldc + j + I64_NR, ldc, I64_MR,
                        rem_cols - I64_NR, kc, accumulate, i0 == 0);
                }
            }
            i64_wide_unpacked_block(ap_all + full16 * kc_pad, b + j, ldb,
                                    c + full16 * ldc + j, ldc, tail, rem_cols,
                                    kc, accumulate);
        }
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i64_thin_small_1t(const int16_t *a, const int16_t *b, int64_t *c,
                              size_t m, size_t n, size_t k, int16_t *ap)
{
    const size_t kc_pad = pad_quad(k);
    const size_t full16 = (m / I64_MR) * I64_MR;
    const uint32_t tail = (uint32_t)(m - full16);
    for (size_t i0 = 0; i0 < full16; i0 += I64_MR) {
        if (k >= 4u) {
            i64_pack_a_quads_inner(a + i0 * k, k, I64_MR, 0, k / 4u, I64_MR,
                                   ap + i0 * kc_pad, 0);
        }
        if ((k & 3u) != 0) {
            i64_pack_a_tail_scalar(a + i0 * k, k, I64_MR, 0, k, I64_MR,
                                   ap + i0 * kc_pad);
        }
    }
    if (tail > 0) {
        const uint32_t w = tail <= I64_TILE ? I64_TILE : I64_MR;
        if (k >= 4u) {
            i64_pack_a_quads_inner(a + full16 * k, k, tail, 0, k / 4u, w,
                                   ap + full16 * kc_pad, 0);
        }
        if ((k & 3u) != 0) {
            i64_pack_a_tail_scalar(a + full16 * k, k, tail, 0, k, w,
                                   ap + full16 * kc_pad);
        }
    }
    if (tail == 0 || tail > I64_TILE) {
        for (size_t j = 0; j < n; j += I64_NR) {
            for (size_t i0 = 0; i0 < m; i0 += I64_MR) {
                const uint32_t rows =
                    (uint32_t)(m - i0 < I64_MR ? m - i0 : I64_MR);
                i64_rect_unpacked_block(ap + i0 * kc_pad, b + j, n,
                                        c + i0 * n + j, n, rows, n - j, k, 0,
                                        i0 == 0);
            }
        }
    } else {
        for (size_t j = 0; j < n; j += I64_WIDE_COLS) {
            const size_t rem_cols = n - j;
            for (size_t i0 = 0; i0 < full16; i0 += I64_MR) {
                i64_rect_unpacked_block(ap + i0 * kc_pad, b + j, n,
                                        c + i0 * n + j, n, I64_MR, rem_cols, k,
                                        0, i0 == 0);
                if (rem_cols > I64_NR) {
                    i64_rect_unpacked_block(ap + i0 * kc_pad, b + j + I64_NR, n,
                                            c + i0 * n + j + I64_NR, n, I64_MR,
                                            rem_cols - I64_NR, k, 0, i0 == 0);
                }
            }
            i64_wide_unpacked_block(ap + full16 * kc_pad, b + j, n,
                                    c + full16 * n + j, n, tail, rem_cols, k,
                                    0);
        }
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i64_strip_streaming(const i64_job *job, int16_t *ap, size_t r0,
                                size_t r1, size_t p0, size_t kc, size_t jc,
                                size_t nc, const int16_t *panel,
                                const int16_t *apass, int stream_c,
                                int wide_ahead)
{
    const size_t n = job->n, k = job->k;
    const size_t kc_pad = pad_quad(kc);
    const int acc = p0 > 0;
    const int pair_tail = (nc % I64_NR) > 0 && (nc % I64_NR) <= I64_TILE;
    size_t i0 = r0;
    if (pair_tail) {
        for (; i0 + I64_MR < r1; i0 += 2u * I64_MR) {
            const uint32_t rows =
                (uint32_t)(r1 - i0 < 2u * I64_MR ? r1 - i0 : 2u * I64_MR);
            const int16_t *b0;
            const int16_t *b1;
            if (apass != NULL) {
                b0 = apass + (i0 - r0) * kc_pad;
                b1 = apass + (i0 + I64_MR - r0) * kc_pad;
            } else {
                b0 = ap;
                b1 = ap + I64_MR * kc_pad;
                if (kc >= 4u) {
                    if (job->fast_pack_a && !wide_ahead &&
                        kc >= 16u * I64_TILE) {
                        i64_pack_a_16_inner(job->a + i0 * k, k, p0, kc / 4u,
                                            ap);
                    } else {
                        i64_pack_a_quads_inner(job->a + i0 * k, k, I64_MR, p0,
                                               kc / 4u, I64_MR, ap, wide_ahead);
                    }
                    if (rows - I64_MR == I64_MR && job->fast_pack_a &&
                        !wide_ahead && kc >= 16u * I64_TILE) {
                        i64_pack_a_16_inner(job->a + (i0 + I64_MR) * k, k, p0,
                                            kc / 4u, ap + I64_MR * kc_pad);
                    } else {
                        i64_pack_a_quads_inner(
                            job->a + (i0 + I64_MR) * k, k, rows - I64_MR, p0,
                            kc / 4u, I64_MR, ap + I64_MR * kc_pad, wide_ahead);
                    }
                }
                if ((kc & 3u) != 0) {
                    i64_pack_a_tail_scalar(job->a + i0 * k, k, I64_MR, p0, kc,
                                           I64_MR, ap);
                    i64_pack_a_tail_scalar(job->a + (i0 + I64_MR) * k, k,
                                           rows - I64_MR, p0, kc, I64_MR,
                                           ap + I64_MR * kc_pad);
                }
            }
            i64_rect_panel_pair_inner(b0, b1, panel, job->c + i0 * n + jc, n,
                                      rows, nc, kc, acc, stream_c);
        }
    }
    for (; i0 < r1; i0 += I64_MR) {
        const uint32_t rows = (uint32_t)(r1 - i0 < I64_MR ? r1 - i0 : I64_MR);
        const int16_t *blk =
            apass != NULL ? apass + (i0 - r0) * kc_pad : ap;
        if (apass == NULL) {
            if (kc >= 4u) {
                if (rows == I64_MR && job->fast_pack_a && !wide_ahead &&
                    kc >= 16u * I64_TILE) {
                    i64_pack_a_16_inner(job->a + i0 * k, k, p0, kc / 4u, ap);
                } else {
                    i64_pack_a_quads_inner(job->a + i0 * k, k, rows, p0,
                                           kc / 4u, I64_MR, ap, wide_ahead);
                }
            }
            if ((kc & 3u) != 0) {
                i64_pack_a_tail_scalar(job->a + i0 * k, k, rows, p0, kc, I64_MR,
                                       ap);
            }
        }
        i64_rect_panel_inner(blk, panel, job->c + i0 * n + jc, n, rows, nc, kc,
                             acc, stream_c);
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void i64_pack_a_rows_streaming(const i64_job *job, size_t r0, size_t r1,
                                      size_t p0, size_t kc, int16_t *apass,
                                      int wide_ahead)
{
    const size_t k = job->k;
    const size_t kc_pad = pad_quad(kc);
    for (size_t i0 = r0; i0 < r1; i0 += I64_MR) {
        const uint32_t rows = (uint32_t)(r1 - i0 < I64_MR ? r1 - i0 : I64_MR);
        int16_t *dst = apass + (i0 - r0) * kc_pad;
        if (kc >= 4u) {
            if (rows == I64_MR && job->fast_pack_a && !wide_ahead &&
                kc >= 16u * I64_TILE) {
                i64_pack_a_16_inner(job->a + i0 * k, k, p0, kc / 4u, dst);
            } else {
                i64_pack_a_quads_inner(job->a + i0 * k, k, rows, p0, kc / 4u,
                                       I64_MR, dst, wide_ahead);
            }
        }
        if ((kc & 3u) != 0) {
            i64_pack_a_tail_scalar(job->a + i0 * k, k, rows, p0, kc, I64_MR,
                                   dst);
        }
    }
}

static int i64_narrow_wide(size_t m, size_t n, size_t k)
{
    const double ops = 2.0 * (double)m * (double)n * (double)k;
    return m > I64_TILE && k > I64_NARROW_K_MAX && n <= I64_NARROW_COLS &&
           ops >= 5.0e8;
}

static inline int i64_thin_unpacked_shape(size_t m, size_t n, size_t k)
{
    return m > I64_TILE && m <= I64_THIN_MAX_M && k > I64_NARROW_K_MAX &&
           n > I64_NARROW_COLS;
}

static void i64_thin_pack_a_pass(const int16_t *a, size_t m, size_t k,
                                 size_t p0, size_t pkc, int16_t *dst)
{
    const size_t pkc_pad = pad_quad(pkc);
    const size_t full16 = (m / I64_MR) * I64_MR;
    const uint32_t tail = (uint32_t)(m - full16);
    for (size_t i0 = 0; i0 < full16; i0 += I64_MR) {
        i64_pack_a_za(a + i0 * k, k, I64_MR, p0, pkc, I64_MR,
                      dst + i0 * pkc_pad, 0, 0);
    }
    if (tail > 0) {
        const uint32_t w = tail <= I64_TILE ? I64_TILE : I64_MR;
        i64_pack_a_za(a + full16 * k, k, tail, p0, pkc, w,
                      dst + full16 * pkc_pad, 0, 0);
    }
}

static void i64_gemm_thin_unpacked(i64_job *job, int16_t *ap_local)
{
    const size_t m = job->m, n = job->n, k = job->k;
    const size_t m_pad = job->thin_m_pad;
    for (;;) {
        const uint32_t ch = atomic_fetch_add_explicit(&job->thin_next_chunk, 1,
                                                      memory_order_relaxed);
        if (ch >= job->thin_nchunks) {
            break;
        }
        const size_t c0 = (size_t)ch * job->thin_chunk_cols;
        const size_t c1 =
            c0 + job->thin_chunk_cols < n ? c0 + job->thin_chunk_cols : n;
        size_t pass = 0;
        for (size_t p0 = 0; p0 < k; p0 += I64_THIN_KC, pass++) {
            const size_t pkc = k - p0 < I64_THIN_KC ? k - p0 : I64_THIN_KC;
            const int16_t *ap;
            if (job->thin_ap_shared != NULL) {
                ap = job->thin_ap_shared + pass * I64_THIN_KC * m_pad;
            } else {
                i64_thin_pack_a_pass(job->a, m, k, p0, pkc, ap_local);
                ap = ap_local;
            }
            i64_thin_unpacked_strip(ap, m, job->b + p0 * n + c0, n, job->c + c0,
                                    n, c1 - c0, pkc, p0 > 0);
        }
    }
}

static void i64_gemm_rect(i64_job *job, int16_t *ap, uint32_t part,
                          uint32_t share, size_t r0, size_t r1, size_t c0,
                          size_t c1)
{
    const size_t n = job->n, k = job->k;
    if (r0 >= r1 || c0 >= c1) {
        return;
    }
    if (k <= I64_NARROW_K_MAX && r1 - r0 > I64_TILE) {
        i64_narrow_k_rows(job->a + r0 * k, k, job->b + c0, n,
                          job->c + r0 * n + c0, n, (uint32_t)(r1 - r0), c1 - c0,
                          k, ap);
        return;
    }
    if (r1 - r0 <= I64_TILE && share == 0) {
        const uint32_t rows = (uint32_t)(r1 - r0);
        for (size_t p0 = 0; p0 < k; p0 += I64_KC_WIDE) {
            const size_t kc = k - p0 < I64_KC_WIDE ? k - p0 : I64_KC_WIDE;
            i64_pack_a_za(job->a + r0 * k, k, rows, p0, kc, I64_TILE, ap, 0, 0);
            i64_wide_panel(ap, job->b + p0 * n + c0, n, job->c + r0 * n + c0, n,
                           rows, c1 - c0, kc, p0 > 0);
        }
        return;
    }
    const int ahead = i64_narrow_wide(job->m, n, k);
    const int stream_c =
        !job->merge &&
        (double)job->m * (double)n * (double)sizeof(int64_t) >=
            (double)I64_STREAM_C_BYTES;
    const size_t kcmax = job->kc;
    const size_t ncmax = job->nc;
    const size_t kcmax_pad = pad_quad(kcmax);
    const size_t share_cols =
        share != 0
            ? ((ncmax + share - 1u) / share + I64_NR - 1u) / I64_NR * I64_NR
            : 0;
    int16_t *panel =
        share != 0 ? job->shared_panel : ap + 2u * kcmax_pad * I64_MR;
    int16_t *apass = job->a_pass_base != NULL
                         ? job->a_pass_base + job->a_pass_stride * part
                         : NULL;
    for (size_t p0 = 0; p0 < k; p0 += kcmax) {
        const size_t kc = k - p0 < kcmax ? k - p0 : kcmax;
        const size_t kc_pad = pad_quad(kc);
        if (apass != NULL) {
            i64_pack_a_rows_streaming(job, r0, r1, p0, kc, apass, ahead);
        }
        for (size_t jc = c0; jc < c1; jc += ncmax) {
            const size_t nc = c1 - jc < ncmax ? c1 - jc : ncmax;
            if (share == 0) {
                i64_pack_b(job->b + p0 * n + jc, n, kc, nc, kc * nc, panel);
            } else {
                const size_t lo = part * share_cols;
                const size_t hi = lo + share_cols < nc ? lo + share_cols : nc;
                if (lo < hi) {
                    i64_pack_b(job->b + p0 * n + jc + lo, n, kc, hi - lo,
                               kc * nc, panel + lo * kc_pad);
                }
                bm_sme_barrier_wait(&job->bar);
            }
            i64_strip_streaming(job, ap, r0, r1, p0, kc, jc, nc, panel, apass,
                                stream_c && p0 + kc == k, ahead);
            if (share != 0) {
                bm_sme_barrier_wait(&job->bar);
            }
        }
    }
}

static size_t i64_strips(const i64_job *job)
{
    if (job->nc0 != 0) {
        return 1u + (job->n - job->nc0 + job->nc - 1u) / job->nc;
    }
    return (job->n + job->nc - 1u) / job->nc;
}

static void i64_panel_at(const i64_job *job, size_t t, size_t strips,
                         size_t *p0, size_t *kc, size_t *jc, size_t *nc)
{
    const size_t pass = t / strips;
    const size_t strip = t - pass * strips;
    *p0 = pass * job->kc;
    *kc = job->k - *p0 < job->kc ? job->k - *p0 : job->kc;
    if (job->nc0 != 0) {
        if (strip == 0) {
            *jc = 0;
            *nc = job->nc0;
        } else {
            *jc = job->nc0 + (strip - 1u) * job->nc;
            *nc = job->n - *jc < job->nc ? job->n - *jc : job->nc;
        }
        return;
    }
    *jc = strip * job->nc;
    *nc = job->n - *jc < job->nc ? job->n - *jc : job->nc;
}

static inline int i64_b0_done(const i64_job *job)
{
    return atomic_load_explicit(&job->b0_done_cnt, memory_order_acquire) >=
           job->packers;
}

static inline void i64_pack_a_neon_claim(i64_job *job, size_t b, int16_t *a_all,
                                         size_t blk_i16)
{
    if (!try_claim_a(job->a_state, b)) {
        return;
    }
    const size_t i0 = b * I64_MR;
    const uint32_t rows =
        (uint32_t)(job->m - i0 < I64_MR ? job->m - i0 : I64_MR);
    i64_pack_a_neon_block(job->a + i0 * job->k, job->k, rows, 0, job->k,
                          a_all + b * blk_i16);
    atomic_store_explicit(&job->a_state[b], 2, memory_order_release);
}

static inline void i64_pack_a_sme_claim(i64_job *job, size_t b, int16_t *a_all,
                                        size_t blk_i16)
{
    if (!try_claim_a(job->a_state, b)) {
        return;
    }
    const size_t i0 = b * I64_MR;
    const uint32_t rows =
        (uint32_t)(job->m - i0 < I64_MR ? job->m - i0 : I64_MR);
    i64_pack_a_za(job->a + i0 * job->k, job->k, rows, 0, job->k, I64_MR,
                  a_all + b * blk_i16, job->fast_pack_a, 0);
    atomic_store_explicit(&job->a_state[b], 2, memory_order_release);
}

static void i64_panels_ahead_dyn(i64_job *job, uint32_t part, size_t strips)
{
    const size_t m = job->m, n = job->n, k = job->k;
    const size_t kc_pad = pad_quad(k);
    const size_t blocks = job->blocks;
    const uint32_t packers = job->packers;
    const size_t blk_i16 = I64_MR * kc_pad;
    int16_t *const a_all = job->a_pass_base;

    if (part == 2u) {
        size_t p0, kc, jc, nc;
        i64_panel_at(job, 0, strips, &p0, &kc, &jc, &nc);
        size_t lo, hi;
        panel_slice_aligned(nc, 0, packers, I64_NR, &lo, &hi);
        if (lo < hi) {
            i64_pack_b(job->b + p0 * n + jc + lo, n, kc, hi - lo, kc * nc,
                       job->shared_panel + lo * kc_pad);
        }
        atomic_fetch_add_explicit(&job->b0_done_cnt, 1, memory_order_release);
        for (size_t t = 1u; t < strips; t++) {
            if (t >= 2u) {
                wait_ge_size(&job->part_done[0].v, t - 1u);
                wait_ge_size(&job->part_done[1].v, t - 1u);
            }
            i64_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
            int16_t *slot = job->shared_panel + (t & 1u) * job->panel_i16;
            i64_pack_b(job->b + p0 * n + jc, n, kc, nc, kc * nc, slot);
            atomic_store_explicit(&job->panel_ready, t + 1u,
                                  memory_order_release);
        }
        return;
    }

    if (part >= 3u) {
        const uint32_t pid = part - 2u;
        size_t p0, kc, jc, nc;
        i64_panel_at(job, 0, strips, &p0, &kc, &jc, &nc);
        size_t lo, hi;
        panel_slice_aligned(nc, pid, packers, I64_NR, &lo, &hi);
        if (lo < hi) {
            i64_pack_b(job->b + p0 * n + jc + lo, n, kc, hi - lo, kc * nc,
                       job->shared_panel + lo * kc_pad);
        }
        atomic_fetch_add_explicit(&job->b0_done_cnt, 1, memory_order_release);
        const uint32_t a_helpers = packers - 1u;
        const size_t mid = blocks / 2u;
        const size_t step = (pid & 1u) ? 1u : (size_t)-1;
        size_t b = mid + (pid - 1u) - a_helpers / 2u;
        if (b >= blocks) {
            b = mid;
        }
        for (size_t tried = 0; tried < blocks; tried++) {
            i64_pack_a_neon_claim(job, b, a_all, blk_i16);
            b += step;
            if (b >= blocks) {
                b = (step == 1u) ? 0 : blocks - 1u;
            }
        }
        return;
    }

    if (part == 0) {
        for (size_t b = 0; b < blocks && !i64_b0_done(job); b++) {
            i64_pack_a_sme_claim(job, b, a_all, blk_i16);
        }
    } else {
        for (size_t idx = blocks; idx > 0 && !i64_b0_done(job); idx--) {
            i64_pack_a_sme_claim(job, idx - 1u, a_all, blk_i16);
        }
    }
    wait_ge_u32(&job->b0_done_cnt, packers);

    for (size_t t = 0; t < strips; t++) {
        size_t p0, kc, jc, nc;
        i64_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
        if (t > 0) {
            wait_ge_size(&job->panel_ready, t + 1u);
        }
        const int16_t *panel = job->shared_panel + (t & 1u) * job->panel_i16;
        const int pair_tail = (nc % I64_NR) > 0 && (nc % I64_NR) <= I64_TILE;
        for (;;) {
            size_t b = 0;
            uint32_t take = 0;
            if (pair_tail) {
                take = part == 0 ? claim_lo2(&job->strip_claim[t], &b)
                                 : claim_hi2(&job->strip_claim[t], &b);
            } else {
                take = (uint32_t)(part == 0 ? claim_lo(&job->strip_claim[t], &b)
                                            : claim_hi(&job->strip_claim[t], &b));
            }
            if (take == 0) {
                break;
            }
            for (uint32_t u = 0; u < take; u++) {
                const size_t bu = b + u;
                uint8_t st = atomic_load_explicit(&job->a_state[bu],
                                                  memory_order_acquire);
                if (st != 2) {
                    if (try_claim_a(job->a_state, bu)) {
                        const size_t i0 = bu * I64_MR;
                        const uint32_t rows =
                            (uint32_t)(m - i0 < I64_MR ? m - i0 : I64_MR);
                        i64_pack_a_za(job->a + i0 * k, k, rows, 0, k, I64_MR,
                                      a_all + bu * blk_i16, job->fast_pack_a,
                                      0);
                        atomic_store_explicit(&job->a_state[bu], 2,
                                              memory_order_release);
                    } else {
                        while (atomic_load_explicit(&job->a_state[bu],
                                                    memory_order_acquire) !=
                               2) {
                            spin_pause();
                        }
                    }
                }
            }
            const size_t i0 = b * I64_MR;
            if (take == 2u) {
                const uint32_t rows = (uint32_t)(
                    m - i0 < 2u * I64_MR ? m - i0 : 2u * I64_MR);
                i64_rect_panel_pair(a_all + b * blk_i16,
                                    a_all + (b + 1u) * blk_i16, panel,
                                    job->c + i0 * n + jc, n, rows, nc, k, 0, 0);
            } else {
                const uint32_t rows =
                    (uint32_t)(m - i0 < I64_MR ? m - i0 : I64_MR);
                i64_rect_panel(a_all + b * blk_i16, panel, job->c + i0 * n + jc,
                               n, rows, nc, k, 0, 0);
            }
        }
        atomic_store_explicit(&job->part_done[part].v, t + 1u,
                              memory_order_release);
    }
}

static void i64_panels_ahead(i64_job *job, int16_t *ap, uint32_t part,
                             int packer, size_t r0, size_t r1, int ahead)
{
    const size_t n = job->n, k = job->k;
    const size_t strips = i64_strips(job);
    const size_t passes = (k + job->kc - 1u) / job->kc;
    const size_t total = passes * strips;
    if (job->parts == 2u && passes == 1u && job->a_pass_base != NULL &&
        strips <= MAX_DYN_STRIPS && job->blocks <= MAX_DYN_BLOCKS) {
        i64_panels_ahead_dyn(job, part, strips);
        return;
    }
    if (packer) {
        for (size_t t = 0; t < total; t++) {
            if (t >= 2u) {
                for (uint32_t j = 0; j < job->parts; j++) {
                    wait_ge_size(&job->part_done[j].v, t - 1u);
                }
            }
            size_t p0, kc, jc, nc;
            i64_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
            int16_t *slot = job->shared_panel + (t & 1u) * job->panel_i16;
            i64_pack_b(job->b + p0 * n + jc, n, kc, nc, kc * nc, slot);
            atomic_store_explicit(&job->panel_ready, t + 1u,
                                  memory_order_release);
        }
        return;
    }
    int16_t *apass = job->a_pass_base != NULL
                         ? job->a_pass_base + job->a_pass_stride * part
                         : NULL;
    const size_t q = job->blocks / job->parts;
    const size_t rem = job->blocks - q * job->parts;
    const int bal = (rem == 1u && strips >= 2u);
    size_t rem_i0 = 0;
    uint32_t rem_rows = 0;
    if (bal) {
        r0 = (size_t)part * q * I64_MR;
        r1 = (size_t)(part + 1u) * q * I64_MR;
        rem_i0 = (job->blocks - 1u) * I64_MR;
        rem_rows = (uint32_t)(job->m - rem_i0);
    }
    size_t packed = SIZE_MAX;
    for (size_t t = 0; t < total; t++) {
        size_t p0, kc, jc, nc;
        i64_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
        const size_t kc_pad = pad_quad(kc);
        if (apass != NULL && packed != p0) {
            i64_pack_a_rows_streaming(job, r0, r1, p0, kc, apass, ahead);
            if (bal && part < strips) {
                i64_pack_a_za(job->a + rem_i0 * k, k, rem_rows, p0, kc, I64_MR,
                              apass + (r1 - r0) * kc_pad,
                              job->fast_pack_a && !ahead, ahead);
            }
            packed = p0;
        }
        wait_ge_size(&job->panel_ready, t + 1u);
        const int16_t *panel = job->shared_panel + (t & 1u) * job->panel_i16;
        i64_strip_streaming(job, ap, r0, r1, p0, kc, jc, nc, panel, apass, 0,
                            ahead);
        if (bal && (t % strips) % job->parts == part) {
            const int16_t *rblk =
                apass != NULL ? apass + (r1 - r0) * kc_pad : ap;
            if (apass == NULL) {
                i64_pack_a_za(job->a + rem_i0 * k, k, rem_rows, p0, kc, I64_MR,
                              ap, job->fast_pack_a && !ahead, ahead);
            }
            i64_rect_panel(rblk, panel, job->c + rem_i0 * n + jc, n, rem_rows,
                           nc, kc, p0 > 0, 0);
        }
        atomic_store_explicit(&job->part_done[part].v, t + 1u,
                              memory_order_release);
    }
}

static void i64_tall_ahead(i64_job *job, uint32_t part)
{
    const size_t m = job->m, n = job->n, k = job->k;
    const size_t blocks = job->blocks;
    const size_t mb = job->tall_mb;
    const size_t total_mg = (blocks + mb - 1u) / mb;
    const size_t ng = job->tall_ng;
    const size_t nc = job->nc;
    const uint32_t helpers = job->packers;
    const size_t kc_step = job->kc;
    const size_t npasses = (k + kc_step - 1u) / kc_step;
    const size_t ngroups = (n + ng - 1u) / ng;

    if (part >= 2u) {
        const uint32_t hid = part - 2u;
        size_t done_base = 0;
        for (size_t pass = 0; pass < npasses; pass++) {
            const size_t p0 = pass * kc_step;
            const size_t pkc = k - p0 < kc_step ? k - p0 : kc_step;
            const size_t pkc_pad = pad_quad(pkc);
            const size_t blk_i16 = I64_MR * pkc_pad;
            for (size_t grp = 0; grp < ngroups; grp++) {
                const size_t g_c0 = grp * ng;
                const size_t g_n = n - g_c0 < ng ? n - g_c0 : ng;
                const size_t strips = (g_n + nc - 1u) / nc;
                const uint32_t ready_val =
                    (uint32_t)(pass * ngroups + grp + 1u);
                if (pass > 0 || grp > 0) {
                    wait_ge_size(&job->part_done[0].v, done_base);
                    wait_ge_size(&job->part_done[1].v, done_base);
                }
                const size_t nc0 = g_n < nc ? g_n : nc;
                size_t lo, hi;
                panel_slice_aligned(nc0, hid, helpers, I64_NR, &lo, &hi);
                if (lo < hi) {
                    i64_pack_b(job->b + p0 * n + g_c0 + lo, n, pkc, hi - lo,
                               pkc * nc0, job->tall_b_pass + lo * pkc_pad);
                }
                if (atomic_fetch_add_explicit(&job->b0_done_cnt, 1,
                                              memory_order_acq_rel) +
                        1u ==
                    ready_val * helpers) {
                    atomic_store_explicit(&job->tall_b_ready[0], ready_val,
                                          memory_order_release);
                }
                if (hid == 0) {
                    if (helpers == 1u) {
                        for (size_t st = 1u; st < strips; st++) {
                            const size_t sc0 = st * nc;
                            const size_t snc = g_n - sc0 < nc ? g_n - sc0 : nc;
                            i64_pack_b(job->b + p0 * n + g_c0 + sc0, n, pkc,
                                       snc, pkc * snc,
                                       job->tall_b_pass + sc0 * pkc_pad);
                            atomic_store_explicit(&job->tall_b_ready[st],
                                                  ready_val,
                                                  memory_order_release);
                        }
                    }
                    const size_t b_base = done_base;
                    for (size_t g = 0; g < total_mg; g++) {
                        const size_t mg_id = b_base + g;
                        if (mg_id >= 2u) {
                            wait_ge_size(&job->part_done[0].v, mg_id - 1u);
                            wait_ge_size(&job->part_done[1].v, mg_id - 1u);
                        }
                        const size_t slot = mg_id & 1u;
                        const size_t gb0 = g * mb;
                        const size_t gb1 =
                            gb0 + mb < blocks ? gb0 + mb : blocks;
                        const uint64_t claim_init = (uint64_t)(gb1 - gb0) << 32;
                        for (size_t st = 0; st < strips; st++) {
                            atomic_store_explicit(&job->tall_claim[slot][st],
                                                  claim_init,
                                                  memory_order_relaxed);
                        }
                        int16_t *a_slot =
                            job->tall_a_ring + slot * job->tall_slot_i16;
                        for (size_t b = gb0; b < gb1; b++) {
                            const size_t i0 = b * I64_MR;
                            const uint32_t rows =
                                (uint32_t)(m - i0 < I64_MR ? m - i0 : I64_MR);
                            i64_pack_a_neon_block(job->a + i0 * k, k, rows, p0,
                                                  pkc,
                                                  a_slot + (b - gb0) * blk_i16);
                        }
                        atomic_store_explicit(&job->panel_ready, mg_id + 1u,
                                              memory_order_release);
                    }
                } else {
                    const uint32_t b_helpers = helpers - 1u;
                    for (size_t st = 1u + (hid - 1u); st < strips;
                         st += b_helpers) {
                        const size_t sc0 = st * nc;
                        const size_t snc = g_n - sc0 < nc ? g_n - sc0 : nc;
                        i64_pack_b(job->b + p0 * n + g_c0 + sc0, n, pkc, snc,
                                   pkc * snc,
                                   job->tall_b_pass + sc0 * pkc_pad);
                        atomic_store_explicit(&job->tall_b_ready[st], ready_val,
                                              memory_order_release);
                    }
                }
                done_base += total_mg;
            }
        }
        return;
    }

    size_t done_base = 0;
    for (size_t pass = 0; pass < npasses; pass++) {
        const size_t p0 = pass * kc_step;
        const size_t pkc = k - p0 < kc_step ? k - p0 : kc_step;
        const size_t pkc_pad = pad_quad(pkc);
        const size_t blk_i16 = I64_MR * pkc_pad;
        const int acc = p0 > 0;
        for (size_t grp = 0; grp < ngroups; grp++) {
            const size_t g_c0 = grp * ng;
            const size_t g_n = n - g_c0 < ng ? n - g_c0 : ng;
            const size_t strips = (g_n + nc - 1u) / nc;
            const uint32_t ready_val = (uint32_t)(pass * ngroups + grp + 1u);
            for (size_t g = 0; g < total_mg; g++) {
                const size_t mg_id = done_base + g;
                wait_ge_size(&job->panel_ready, mg_id + 1u);
                const size_t slot = mg_id & 1u;
                const size_t gb0 = g * mb;
                const int16_t *a_slot =
                    job->tall_a_ring + slot * job->tall_slot_i16;
                for (size_t st = 0; st < strips; st++) {
                    if (g == 0) {
                        wait_ge_u32(&job->tall_b_ready[st], ready_val);
                    }
                    const size_t sc0 = st * nc;
                    const size_t snc = g_n - sc0 < nc ? g_n - sc0 : nc;
                    const int16_t *panel = job->tall_b_pass + sc0 * pkc_pad;
                    const int pair_tail =
                        (snc % I64_NR) > 0 && (snc % I64_NR) <= I64_TILE;
                    for (;;) {
                        size_t loc = 0;
                        uint32_t take = 0;
                        if (pair_tail) {
                            take = part == 0
                                       ? claim_lo2(&job->tall_claim[slot][st],
                                                   &loc)
                                       : claim_hi2(&job->tall_claim[slot][st],
                                                   &loc);
                        } else {
                            take = (uint32_t)(part == 0
                                                  ? claim_lo(
                                                        &job->tall_claim[slot]
                                                                        [st],
                                                        &loc)
                                                  : claim_hi(
                                                        &job->tall_claim[slot]
                                                                        [st],
                                                        &loc));
                        }
                        if (take == 0) {
                            break;
                        }
                        const size_t i0 = (gb0 + loc) * I64_MR;
                        if (take == 2u) {
                            const uint32_t rows = (uint32_t)(
                                m - i0 < 2u * I64_MR ? m - i0 : 2u * I64_MR);
                            i64_rect_panel_pair(a_slot + loc * blk_i16,
                                                a_slot + (loc + 1u) * blk_i16,
                                                panel,
                                                job->c + i0 * n + g_c0 + sc0, n,
                                                rows, snc, pkc, acc, 0);
                        } else {
                            const uint32_t rows = (uint32_t)(
                                m - i0 < I64_MR ? m - i0 : I64_MR);
                            i64_rect_panel(a_slot + loc * blk_i16, panel,
                                           job->c + i0 * n + g_c0 + sc0, n,
                                           rows, snc, pkc, acc, 0);
                        }
                    }
                }
                atomic_store_explicit(&job->part_done[part].v, mg_id + 1u,
                                      memory_order_release);
            }
            done_base += total_mg;
        }
    }
}

static void i64_col_ahead(i64_job *job, int16_t *ap, uint32_t part)
{
    const size_t n = job->n, k = job->k;
    const size_t kc = job->kc;
    const size_t nc = job->nc;
    const size_t panel_i16 = job->panel_i16;
    const uint32_t hpe = job->packers / 2u;
    const uint32_t eng = part < 2u ? part : (part - 2u) / hpe;
    const size_t first = (size_t)eng * job->blocks / 2u;
    const size_t last = (size_t)(eng + 1u) * job->blocks / 2u;
    const size_t align = job->m > I64_TILE ? I64_NR : I64_WIDE_COLS;
    const size_t c0 = first * align;
    const size_t c1 = last * align < n ? last * align : n;
    const size_t estrips = (c1 - c0 + nc - 1u) / nc;
    const size_t passes = (k + kc - 1u) / kc;
    const size_t total_t = passes * estrips;
    int16_t *ring = job->shared_panel + (size_t)eng * 2u * panel_i16;

    if (part >= 2u) {
        const uint32_t slice = (part - 2u) % hpe;
        for (size_t t = 0; t < total_t; t++) {
            if (t >= 2u) {
                wait_ge_size(&job->part_done[eng].v, t - 1u);
            }
            const size_t pass = t / estrips;
            const size_t st = t - pass * estrips;
            const size_t p0 = pass * kc;
            const size_t pkc = k - p0 < kc ? k - p0 : kc;
            const size_t pkc_pad = pad_quad(pkc);
            const size_t jc = c0 + st * nc;
            const size_t snc = c1 - jc < nc ? c1 - jc : nc;
            const size_t slot = t & 1u;
            size_t lo, hi;
            panel_slice_aligned(snc, slice, hpe, I64_NR, &lo, &hi);
            if (lo < hi) {
                i64_pack_b(job->b + p0 * n + jc + lo, n, pkc, hi - lo,
                           pkc * snc, ring + slot * panel_i16 + lo * pkc_pad);
            }
            if (atomic_fetch_add_explicit(&job->col_pack_cnt[eng][slot].v, 1,
                                          memory_order_acq_rel) +
                    1u ==
                hpe) {
                atomic_store_explicit(&job->col_pack_cnt[eng][slot].v, 0,
                                      memory_order_relaxed);
                atomic_store_explicit(&job->col_slot_ready[eng][slot].v, t + 1u,
                                      memory_order_release);
            }
        }
        return;
    }

    int16_t *apass = job->a_pass_base != NULL
                         ? job->a_pass_base + job->a_pass_stride * eng
                         : NULL;
    size_t packed = SIZE_MAX;
    for (size_t t = 0; t < total_t; t++) {
        const size_t pass = t / estrips;
        const size_t st = t - pass * estrips;
        const size_t p0 = pass * kc;
        const size_t pkc = k - p0 < kc ? k - p0 : kc;
        const size_t jc = c0 + st * nc;
        const size_t snc = c1 - jc < nc ? c1 - jc : nc;
        if (apass != NULL && packed != p0) {
            i64_pack_a_rows_streaming(job, 0, job->m, p0, pkc, apass, 0);
            packed = p0;
        }
        const size_t slot = t & 1u;
        wait_ge_size(&job->col_slot_ready[eng][slot].v, t + 1u);
        const int16_t *panel = ring + slot * panel_i16;
        i64_strip_streaming(job, ap, 0, job->m, p0, pkc, jc, snc, panel, apass,
                            0, 0);
        atomic_store_explicit(&job->part_done[eng].v, t + 1u,
                              memory_order_release);
    }
}

static void i64_gemm_blocks(i64_job *job, int16_t *ap, uint32_t part,
                            uint32_t share, size_t first, size_t last)
{
    const size_t span = job->split_rows ? job->m : job->n;
    const size_t align =
        job->split_rows ? I64_MR : (job->m > I64_TILE ? I64_NR : I64_WIDE_COLS);
    if (first >= last) {
        return;
    }
    const size_t lo = first * align;
    const size_t hi = last * align < span ? last * align : span;
    if (job->split_rows) {
        i64_gemm_rect(job, ap, part, share, lo, hi, 0, job->n);
    } else {
        i64_gemm_rect(job, ap, part, share, 0, job->m, lo, hi);
    }
}

static void i64_gemm_chunk(i64_job *job, int16_t *ap, uint32_t part,
                           size_t chunk)
{
    const size_t span = job->split_rows ? job->m : job->n;
    const size_t align =
        job->split_rows ? I64_MR : (job->m > I64_TILE ? I64_NR : I64_WIDE_COLS);
    const size_t lo = chunk * job->chunk_blocks * align;
    if (lo >= span) {
        return;
    }
    const size_t room = span - lo;
    const size_t width = job->chunk_blocks * align;
    const size_t hi = lo + (room < width ? room : width);
    if (job->split_rows) {
        i64_gemm_rect(job, ap, part, 0, lo, hi, 0, job->n);
    } else {
        i64_gemm_rect(job, ap, part, 0, 0, job->m, lo, hi);
    }
}

static void i64_part(void *ctx, uint32_t index)
{
    i64_job *job = ctx;
    if (job->thin_unpacked) {
        int16_t *ap_local =
            job->thin_ap_shared == NULL
                ? job->packs + job->pack_i16 * index
                : NULL;
        i64_gemm_thin_unpacked(job, ap_local);
        return;
    }
    int16_t *ap =
        index < job->parts ? job->packs + job->pack_i16 * index : NULL;
    if (job->merge) {
        const size_t first = (size_t)index * job->blocks / job->parts;
        const size_t last = (size_t)(index + 1u) * job->blocks / job->parts;
        if (job->packers != 0 && job->at_once == job->parts + job->packers) {
            if (job->tall_ahead) {
                i64_tall_ahead(job, index);
                return;
            }
            if (job->col_ahead) {
                i64_col_ahead(job, ap, index);
                return;
            }
            const int packer = index >= job->parts;
            const size_t r0 = first * I64_MR;
            const size_t r1 =
                last * I64_MR < job->m ? last * I64_MR : job->m;
            i64_panels_ahead(job, ap, index, packer, r0, r1,
                             i64_narrow_wide(job->m, job->n, job->k));
            return;
        }
        if (index >= job->parts) {
            return;
        }
        const uint32_t share =
            job->shared_panel != NULL && job->packers == 0 &&
                    job->at_once == job->parts
                ? job->parts
                : 0;
        i64_gemm_blocks(job, ap, index, share, first, last);
        return;
    }
    for (uint32_t i = 0; i < job->parts; i++) {
        const uint32_t owner = (index + i) % job->parts;
        for (;;) {
            const uint32_t taken = atomic_fetch_add_explicit(
                &job->claimed[owner], 1, memory_order_relaxed);
            if (taken >= job->chunks_per_part) {
                break;
            }
            i64_gemm_chunk(job, ap, index,
                           (size_t)owner * job->chunks_per_part + taken);
        }
    }
}

uint32_t bm_sme_i16gemm_i64_default_threads(size_t m, size_t n, size_t k)
{
    if (n == 1 || m == 1) {
        const double bytes =
            (double)m * (double)n * (double)k * (double)sizeof(int16_t);
        return bytes < (double)(128u << 10) ? 1u : perf_core_count();
    }
    if (k == 1) {
        const double bytes = (double)m * (double)n * (double)sizeof(int64_t);
        return bytes < (double)(128u << 10) ? 1u : perf_core_count();
    }
    const double ops = 2.0 * (double)m * (double)n * (double)k;
    if (ops < 8.0e6) {
        return 1u;
    }
    const uint32_t pcores = perf_core_count();
    const uint32_t wide_t = pcores > 8u ? 8u : pcores;
    if (m <= I64_TILE || k <= I64_NARROW_K_MAX) {
        return wide_t;
    }
    if (ops < 32.0e6 &&
        (double)k * (double)n * (double)sizeof(int16_t) < (double)(1u << 20)) {
        return 1u;
    }
    if (i64_narrow_wide(m, n, k)) {
        return wide_t;
    }
    if (i64_thin_unpacked_shape(m, n, k)) {
        const size_t align = (m % I64_MR > 0 && m % I64_MR <= I64_TILE)
                                 ? I64_WIDE_COLS
                                 : I64_NR;
        const size_t blks = (n + align - 1u) / align;
        const double b_bytes = (double)k * (double)n * (double)sizeof(int16_t);
        if (blks >= (size_t)wide_t * 3u &&
            b_bytes >= (m <= 32u ? (double)(1u << 20) : (double)(4u << 20))) {
            return wide_t;
        }
        if (blks >= 12u && pcores >= 4u) {
            return 4u;
        }
        return 2u;
    }
    return 2u;
}

bm_status bm_sme_i16gemm_i64(size_t m, size_t n, size_t k, const int16_t *a,
                             const int16_t *b, int64_t *c, uint32_t threads)
{
    if (threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (m == 0 || n == 0) {
        return BM_OK;
    }
    if (c == NULL || (k > 0 && (a == NULL || b == NULL))) {
        return BM_ERR_ARG;
    }
    if (m > SIZE_MAX / sizeof(int64_t) / n ||
        (k > 0 && (k > SIZE_MAX / 4u || m > SIZE_MAX / sizeof(int16_t) / k ||
                   k > SIZE_MAX / sizeof(int16_t) / n))) {
        return BM_ERR_RANGE;
    }
    if (!bm_sme_i16i64_present()) {
        return BM_ERR_UNSUPPORTED;
    }
    if (k == 0) {
        memset(c, 0, m * n * sizeof(int64_t));
        return BM_OK;
    }
    if (threads == 0) {
        threads = bm_sme_i16gemm_i64_default_threads(m, n, k);
    }

    if (n == 1) {
        const size_t blks = (m + 3u) / 4u;
        const uint32_t parts = threads < blks ? threads : (uint32_t)blks;
        i64_gemv_job job = {.m = m, .n = 1, .k = k, .a = a, .b = b, .c = c,
                            .parts = parts};
        if (parts <= 1u) {
            i64_gemv_n1_part(&job, 0);
        } else {
            bm_sme_pool_run(i64_gemv_n1_part, &job, parts);
        }
        return BM_OK;
    }
    if (m == 1) {
        if (threads > 1u && k >= 64u && n <= 16384u) {
            const size_t kblks = k / 16u;
            const uint32_t parts = threads < kblks ? threads : (uint32_t)kblks;
            const size_t stride = (n + 15u) / 16u * 16u;
            size_t cap = 0;
            int64_t *partials =
                i16_scratch_acquire(stride * parts * sizeof(int64_t), &cap);
            if (partials == NULL) {
                return BM_ERR_MEMORY;
            }
            i64_gemv_job job = {.m = 1, .n = n, .k = k, .a = a, .b = b, .c = c,
                                .partials = partials, .partial_stride = stride,
                                .parts = parts};
            bm_sme_pool_run(i64_gemv_m1_part, &job, parts);
            size_t j = 0;
            for (; j + 2u <= n; j += 2u) {
                int64x2_t acc = vld1q_s64(partials + j);
                for (uint32_t p = 1u; p < parts; p++) {
                    acc = vaddq_s64(acc, vld1q_s64(partials +
                                                   (size_t)p * stride + j));
                }
                vst1q_s64(c + j, acc);
            }
            for (; j < n; j++) {
                int64_t acc = partials[j];
                for (uint32_t p = 1u; p < parts; p++) {
                    acc += partials[(size_t)p * stride + j];
                }
                c[j] = acc;
            }
            i16_scratch_release(partials, cap);
            return BM_OK;
        }
        const size_t blks = (n + 15u) / 16u;
        const uint32_t parts = threads < blks ? threads : (uint32_t)blks;
        i64_gemv_job job = {.m = 1, .n = n, .k = k, .a = a, .b = b, .c = c,
                            .parts = parts};
        if (parts <= 1u) {
            i64_gemv_m1_part(&job, 0);
        } else {
            bm_sme_pool_run(i64_gemv_m1_part, &job, parts);
        }
        return BM_OK;
    }
    if (k == 1) {
        const uint32_t parts = threads < m ? threads : (uint32_t)m;
        i64_gemv_job job = {.m = m, .n = n, .k = 1, .a = a, .b = b, .c = c,
                            .parts = parts};
        if (parts <= 1u) {
            i64_k1_part(&job, 0);
        } else {
            bm_sme_pool_run(i64_k1_part, &job, parts);
        }
        return BM_OK;
    }

    if (i64_thin_unpacked_shape(m, n, k)) {
        const size_t align = (m % I64_MR > 0 && m % I64_MR <= I64_TILE)
                                 ? I64_WIDE_COLS
                                 : I64_NR;
        const size_t col_blks = (n + align - 1u) / align;
        const uint32_t parts =
            threads < col_blks ? threads : (uint32_t)col_blks;
        const size_t m_pad =
            (m / I64_MR) * I64_MR +
            (m % I64_MR == 0 ? 0 : (m % I64_MR <= I64_TILE ? I64_TILE : I64_MR));
        if (parts == 1u && k <= I64_THIN_KC &&
            m_pad <= I64_SMALL_1T_I16 / pad_quad(k)) {
            size_t cap = 0;
            int16_t *ap_buf = i16_scratch_acquire(
                m_pad * pad_quad(k) * sizeof(int16_t), &cap);
            if (ap_buf == NULL) {
                return BM_ERR_MEMORY;
            }
            i64_thin_small_1t(a, b, c, m, n, k, ap_buf);
            i16_scratch_release(ap_buf, cap);
            return BM_OK;
        }
        const size_t npasses = (k + I64_THIN_KC - 1u) / I64_THIN_KC;
        const size_t pass_kc = k < I64_THIN_KC ? k : I64_THIN_KC;
        const size_t pass_kc_pad = pad_quad(pass_kc);
        const size_t shared_i16 =
            npasses == 1u
                ? m_pad * pass_kc_pad
                : (npasses - 1u) * I64_THIN_KC * m_pad +
                      m_pad * pad_quad(k - (npasses - 1u) * I64_THIN_KC);
        const int share_a = parts > 1u && shared_i16 <= I64_THIN_A_MAX_I16;
        const size_t alloc_i16 =
            share_a ? shared_i16 : (size_t)parts * m_pad * pass_kc_pad;
        size_t cap = 0;
        int16_t *packs = i16_scratch_acquire(alloc_i16 * sizeof(int16_t), &cap);
        if (packs == NULL) {
            return BM_ERR_MEMORY;
        }
        if (share_a) {
            size_t pass = 0;
            for (size_t p0 = 0; p0 < k; p0 += I64_THIN_KC, pass++) {
                const size_t pkc = k - p0 < I64_THIN_KC ? k - p0 : I64_THIN_KC;
                i64_thin_pack_a_pass(a, m, k, p0, pkc,
                                     packs + pass * I64_THIN_KC * m_pad);
            }
        }
        size_t target_chunks = (size_t)parts * 2u;
        if (target_chunks > col_blks) {
            target_chunks = col_blks;
        }
        const size_t chunk_blks =
            (col_blks + target_chunks - 1u) / target_chunks;
        const size_t chunk_cols = chunk_blks * align;
        const uint32_t nchunks =
            (uint32_t)((n + chunk_cols - 1u) / chunk_cols);
        i64_job job = {
            .m = m,
            .n = n,
            .k = k,
            .a = a,
            .b = b,
            .c = c,
            .parts = parts,
            .thin_unpacked = 1,
            .thin_m_pad = m_pad,
            .thin_chunk_cols = chunk_cols,
            .thin_nchunks = nchunks,
            .thin_ap_shared = share_a ? packs : NULL,
            .packs = packs,
            .pack_i16 = m_pad * pass_kc_pad,
        };
        atomic_init(&job.thin_next_chunk, 0);
        if (parts == 1u) {
            i64_part(&job, 0);
        } else {
            bm_sme_pool_run(i64_part, &job, parts);
        }
        i16_scratch_release(packs, cap);
        return BM_OK;
    }

    const int narrow = i64_narrow_wide(m, n, k);
    const int merge = m > I64_TILE && k > I64_NARROW_K_MAX && !narrow;
    const double ops = 2.0 * (double)m * (double)n * (double)k;
    const double a_bytes = (double)m * (double)k * (double)sizeof(int16_t);
    const double b_bytes = (double)n * (double)k * (double)sizeof(int16_t);
    const size_t kcmax = narrow ? I64_NARROW_KC
                         : b_bytes <= (double)I64_BIG_B_BYTES ? I64_KCMAX
                                                              : I64_KCMAX_BIG;
    const int multi_panel_b =
        (double)n * (double)(kcmax < k ? kcmax : k) * (double)sizeof(int16_t) >
        (double)I64_AHEAD_MIN_B_BYTES;

    size_t kc = kcmax;
    if (!narrow && k > kc) {
        const size_t deep = k < I64_KC_DEEP ? k : I64_KC_DEEP;
        const size_t passes = (k + deep - 1u) / deep;
        kc = (k + passes - 1u) / passes;
    }
    if (kc < k) {
        kc = pad_quad(kc);
        if (kc > k) {
            kc = k;
        }
    } else {
        kc = k;
    }

    int split_rows = m > I64_TILE && m >= n;
    if (!split_rows && merge && m >= I64_WIDE_ROW_SPLIT_MIN_M &&
        n >= I64_AHEAD_MIN_COLS && ops >= I64_AHEAD_MIN_OPS && multi_panel_b) {
        const size_t rblocks = (m + I64_MR - 1u) / I64_MR;
        const uint32_t rparts =
            threads < rblocks ? threads : (uint32_t)rblocks;
        const size_t rtail =
            m - (size_t)(rparts - 1u) * rblocks / rparts * I64_MR;
        const size_t rper = (rblocks + rparts - 1u) / rparts;
        if (rparts > 1u && rtail > I64_TILE &&
            ((rparts < BM_SME_MAX_THREADS && rper <= I64_AHEAD_BLOCKS) ||
             rper > I64_AHEAD_BLOCKS)) {
            split_rows = 1;
        }
    }

    i64_job job = {
        .m = m,
        .n = n,
        .k = k,
        .a = a,
        .b = b,
        .c = c,
        .split_rows = split_rows,
    };
    const size_t span = job.split_rows ? m : n;
    const size_t align =
        job.split_rows ? I64_MR : (m > I64_TILE ? I64_NR : I64_WIDE_COLS);
    const size_t blocks = (span + align - 1u) / align;
    job.parts = threads < blocks ? threads : (uint32_t)blocks;
    job.blocks = blocks;
    job.chunks_per_part = job.parts == 1u ? 1u : CHUNKS_PER_PART;
    const size_t chunks = (size_t)job.parts * job.chunks_per_part;
    for (uint32_t i = 0; i < BM_SME_MAX_THREADS; i++) {
        atomic_init(&job.claimed[i], 0);
    }
    job.merge = merge;
    job.kc = kc;
    job.nc = n < I64_NC ? n : I64_NC;
    job.fast_pack_a =
        job.kc > I64_KCMAX || a_bytes >= (double)I64_FAST_PACK_A_BYTES;

    const size_t tail_rows =
        m - (size_t)(job.parts - 1u) * blocks / job.parts * I64_MR;
    const size_t blocks_a_part = (blocks + job.parts - 1u) / job.parts;
    const int dyn_l2 =
        job.parts == 2u && job.k <= job.kc &&
        blocks_a_part <= I64_AHEAD_WIDE_BLOCKS &&
        (double)m * (double)job.kc * (double)sizeof(int16_t) <=
            (double)(32u << 20);
    job.packers = job.merge && job.split_rows && job.parts > 1u &&
                          job.parts < BM_SME_MAX_THREADS &&
                          tail_rows > I64_TILE && n >= I64_AHEAD_MIN_COLS &&
                          (blocks_a_part <= I64_AHEAD_BLOCKS || dyn_l2) &&
                          ops >= I64_AHEAD_MIN_OPS && multi_panel_b
                      ? 1u
                      : 0u;

    if (job.merge) {
        const double budget =
            job.packers != 0
                ? (double)I64_RING_PANEL_I16
                : (b_bytes <= (double)I64_BIG_B_BYTES
                       ? (double)I64_PANEL_I16
                       : (double)I64_BIG_PANEL_I16);
        const double flat = (double)(kcmax < k ? kcmax : k);
        size_t strips = (size_t)(((double)n * flat + budget - 1.0) / budget);
        const size_t deep =
            (size_t)(((double)n * (double)job.kc +
                      (double)I64_BIG_PANEL_I16 - 1.0) /
                     (double)I64_BIG_PANEL_I16);
        if (deep > strips) {
            strips = deep;
        }
        if (strips < 1u) {
            strips = 1u;
        }
        if (job.packers != 0 && strips < 4u) {
            strips *= 2u;
        }
        job.nc = (n + strips - 1u) / strips;
        if (job.nc < n) {
            job.nc = (job.nc + I64_NR - 1u) / I64_NR * I64_NR;
            if (job.nc > n) {
                job.nc = n;
            }
        }
        if (job.nc < I64_NR) {
            job.nc = n < I64_NR ? n : I64_NR;
        }
        if (job.packers != 0 && job.parts == 2u && job.k <= job.kc &&
            b_bytes <= (double)I64_BIG_B_BYTES && strips >= 4u &&
            job.nc >= 224u && n > RAMP0_COLS) {
            const size_t rem_strips = strips - 1u;
            const size_t rem_n = n - RAMP0_COLS;
            size_t nc_rest = (rem_n + rem_strips - 1u) / rem_strips;
            nc_rest = (nc_rest + I64_NR - 1u) / I64_NR * I64_NR;
            if (nc_rest > rem_n) {
                nc_rest = rem_n;
            }
            if (nc_rest < I64_NR) {
                nc_rest = rem_n < I64_NR ? rem_n : I64_NR;
            }
            job.nc0 = RAMP0_COLS;
            job.nc = nc_rest;
        }
    }

    const size_t kc_pad = pad_quad(job.kc);
    size_t tall_b_i16 = 0;
    size_t tall_ring_i16 = 0;
    const size_t b_pad_cols = (n + I64_NR - 1u) / I64_NR * I64_NR;
    if (job.merge && job.split_rows && job.parts == 2u &&
        job.parts < BM_SME_MAX_THREADS && job.packers == 0 &&
        tail_rows > I64_TILE && blocks_a_part > I64_AHEAD_BLOCKS &&
        n >= I64_AHEAD_MIN_COLS && multi_panel_b && ops >= I64_AHEAD_MIN_OPS) {
        const size_t max_ng = (I64_TALL_MAX_B_I16 / kc_pad) / I64_NR * I64_NR;
        size_t tall_ng = n;
        if (max_ng >= I64_NR && b_pad_cols > max_ng) {
            const size_t ngroups = (n + max_ng - 1u) / max_ng;
            tall_ng =
                ((n + ngroups - 1u) / ngroups + I64_NR - 1u) / I64_NR * I64_NR;
            if (tall_ng > max_ng) {
                tall_ng = max_ng;
            }
            if (tall_ng > n) {
                tall_ng = n;
            }
        }
        const size_t tall_ng_pad = (tall_ng + I64_NR - 1u) / I64_NR * I64_NR;
        const int tall_multi_outer = job.k > job.kc || tall_ng < n;
        const size_t strip_budget =
            (tall_multi_outer && job.kc > I64_KCMAX_BIG)
                ? (size_t)I64_TALL_STRIP_DEEP_I16
                : (size_t)I64_TALL_STRIP_I16;
        const size_t total_mg = (blocks + TALL_MB - 1u) / TALL_MB;
        size_t tstrips =
            (size_t)(((double)tall_ng * (double)job.kc + (double)strip_budget -
                      1.0) /
                     (double)strip_budget);
        if (tstrips < 1u) {
            tstrips = 1u;
        }
        if (max_ng >= I64_NR && total_mg >= 2u &&
            (double)tall_ng_pad * (double)kc_pad <=
                (double)I64_TALL_MAX_B_I16 &&
            tstrips <= TALL_MAX_STRIPS) {
            job.tall_ahead = 1;
            job.tall_ng = tall_ng;
            job.nc = (tall_ng + tstrips - 1u) / tstrips;
            if (job.nc < tall_ng) {
                job.nc = (job.nc + I64_NR - 1u) / I64_NR * I64_NR;
                if (job.nc > tall_ng) {
                    job.nc = tall_ng;
                }
            }
            if (job.nc < I64_NR) {
                job.nc = tall_ng < I64_NR ? tall_ng : I64_NR;
            }
            job.tall_mb = TALL_MB;
            job.tall_slot_i16 = job.tall_mb * I64_MR * kc_pad;
            tall_b_i16 = tall_ng_pad * kc_pad;
            tall_ring_i16 = 2u * job.tall_slot_i16;
            const uint32_t pcores = perf_core_count();
            const uint32_t room = BM_SME_MAX_THREADS > job.parts + 1u
                                      ? BM_SME_MAX_THREADS - job.parts - 1u
                                      : 0;
            uint32_t burst = pcores > 3u ? pcores - 3u : 0;
            if (burst > MAX_BURST_HELPERS) {
                burst = MAX_BURST_HELPERS;
            }
            if (burst > room) {
                burst = room;
            }
            job.packers = 1u + burst;
        }
    }

    if (job.merge && !job.split_rows && job.parts == 2u && job.packers == 0 &&
        m < I64_WIDE_ROW_SPLIT_MIN_M && blocks >= 4u &&
        n >= I64_COL_AHEAD_MIN_COLS && b_bytes >= (double)I64_COL_AHEAD_MIN_B) {
        const uint32_t pcores = perf_core_count();
        const uint32_t room = BM_SME_MAX_THREADS > job.parts
                                  ? BM_SME_MAX_THREADS - job.parts
                                  : 0;
        const uint32_t hpe = (pcores >= 6u && room >= 4u) ? 2u : 0u;
        if (hpe > 0) {
            const size_t half_cols = ((blocks + 1u) / 2u) * align;
            const size_t eng_cols = half_cols < n ? half_cols : n;
            size_t estrips =
                (size_t)(((double)eng_cols * (double)job.kc +
                          (double)I64_COL_AHEAD_STRIP_I16 - 1.0) /
                         (double)I64_COL_AHEAD_STRIP_I16);
            if (estrips < 2u) {
                estrips = 2u;
            }
            size_t col_nc = (eng_cols + estrips - 1u) / estrips;
            col_nc = (col_nc + I64_NR - 1u) / I64_NR * I64_NR;
            if (col_nc < 2u * I64_NR && eng_cols >= 2u * I64_NR) {
                col_nc = 2u * I64_NR;
            }
            if (col_nc > eng_cols) {
                col_nc = eng_cols;
            }
            if (col_nc < I64_NR) {
                col_nc = eng_cols < I64_NR ? eng_cols : I64_NR;
            }
            job.col_ahead = 1;
            job.nc = col_nc;
            job.packers = 2u * hpe;
        }
    }

    job.chunk_blocks =
        job.merge ? (blocks + job.parts - 1u) / job.parts
                  : (blocks + chunks - 1u) / chunks;
    const size_t wide_kc = k < I64_KC_WIDE ? k : I64_KC_WIDE;
    const size_t ap_kc_pad = m <= I64_TILE ? pad_quad(wide_kc) : kc_pad;
    job.pack_i16 = 2u * ap_kc_pad * I64_MR;
    size_t panel_i16 = 0;
    if (m > I64_TILE) {
        const size_t cols = job.split_rows ? n : job.chunk_blocks * align;
        const size_t max_nc = job.nc0 > job.nc ? job.nc0 : job.nc;
        const size_t widest = cols < max_nc ? cols : max_nc;
        const size_t panel = (widest + I64_NR - 1u) / I64_NR * I64_NR;
        panel_i16 = kc_pad * panel;
        job.pack_i16 += panel_i16;
    }
    job.panel_i16 = panel_i16;

    size_t pass_i16 = 0;
    const size_t nstrips = i64_strips(&job);
    if (job.merge && !job.tall_ahead && nstrips > 1u) {
        const size_t row_blocks =
            job.split_rows ? (blocks + job.parts - 1u) / job.parts
                           : (m + I64_MR - 1u) / I64_MR;
        const size_t pi = row_blocks * I64_MR * kc_pad;
        if (pi <= I64_A_PASS_I16) {
            pass_i16 = pi;
        }
    }

    if (!job.tall_ahead && !job.col_ahead && job.packers == 1u &&
        job.parts == 2u && job.k <= job.kc && pass_i16 != 0 &&
        nstrips <= MAX_DYN_STRIPS && blocks <= MAX_DYN_BLOCKS) {
        const uint32_t pcores = perf_core_count();
        const uint32_t room = BM_SME_MAX_THREADS > job.parts + 1u
                                  ? BM_SME_MAX_THREADS - job.parts - 1u
                                  : 0;
        uint32_t burst = pcores > 3u ? pcores - 3u : 0;
        if (burst > MAX_BURST_HELPERS) {
            burst = MAX_BURST_HELPERS;
        }
        if (burst > room) {
            burst = room;
        }
        job.packers = 1u + burst;
    }

    const size_t last_rows =
        m - (size_t)(job.parts - 1u) * blocks / job.parts * I64_MR;
    const int share = job.merge && job.split_rows && job.parts > 1u &&
                      blocks >= 2u * job.parts && last_rows > I64_TILE &&
                      panel_i16 >= I64_SHARE_I16;
    const size_t shared_i16 =
        job.tall_ahead
            ? 0
            : (job.col_ahead
                   ? panel_i16 * 4u
                   : (job.packers != 0 ? panel_i16 * 2u
                                       : (share ? panel_i16 : 0)));
    const size_t apass_total = pass_i16 * job.parts;
    const uint32_t live = job.parts + job.packers;
    const size_t normal_i16 =
        job.pack_i16 * job.parts + apass_total + shared_i16;
    const size_t tall_i16 = tall_b_i16 + tall_ring_i16;
    const size_t alloc_i16 = tall_i16 > normal_i16 ? tall_i16 : normal_i16;
    size_t packs_cap = 0;
    job.packs = i16_scratch_acquire(alloc_i16 * sizeof(int16_t), &packs_cap);
    if (job.packs == NULL) {
        return BM_ERR_MEMORY;
    }
    job.tall_b_pass = job.tall_ahead ? job.packs : NULL;
    job.tall_a_ring = job.tall_ahead ? job.packs + tall_b_i16 : NULL;
    job.a_pass_base =
        pass_i16 != 0 ? job.packs + job.pack_i16 * job.parts : NULL;
    job.a_pass_stride = pass_i16;
    job.shared_panel =
        shared_i16 != 0
            ? job.packs + job.pack_i16 * job.parts + apass_total
            : NULL;

    atomic_init(&job.panel_ready, 0);
    atomic_init(&job.b0_done_cnt, 0);
    for (uint32_t i = 0; i < TALL_MAX_STRIPS; i++) {
        atomic_init(&job.tall_b_ready[i], 0);
        atomic_init(&job.tall_claim[0][i], 0);
        atomic_init(&job.tall_claim[1][i], 0);
    }
    for (uint32_t e = 0; e < 2u; e++) {
        for (uint32_t s = 0; s < 2u; s++) {
            atomic_init(&job.col_slot_ready[e][s].v, 0);
            atomic_init(&job.col_pack_cnt[e][s].v, 0);
        }
    }
    for (uint32_t i = 0; i < job.parts; i++) {
        atomic_init(&job.part_done[i].v, 0);
    }
    for (size_t b_idx = 0; b_idx < blocks && b_idx < MAX_DYN_BLOCKS; b_idx++) {
        atomic_init(&job.a_state[b_idx], 0);
    }
    for (size_t s = 0; s < nstrips && s < MAX_DYN_STRIPS; s++) {
        atomic_init(&job.strip_claim[s], (uint64_t)blocks << 32);
    }
    if (live == 1u) {
        job.at_once = 1u;
        i64_part(&job, 0);
    } else {
        bm_sme_barrier_init(&job.bar, live);
        bm_sme_pool_run_report(i64_part, &job, live, &job.at_once);
    }
    i16_scratch_release(job.packs, packs_cap);
    return BM_OK;
}
