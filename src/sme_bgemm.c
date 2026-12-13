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

#include <baremetal/sme.h>

#include "sme_pool.h"

// One ZA32 tile holds 16 x 16 32-bit integers at a 512-bit vector length.
// Binary outer products BMOPA (svbmopa_za32_u32_m) and BMOPS
// (svbmops_za32_u32_m) consume one 32-bit word (32 bits) per row/column
// element and accumulate +popcount(~(a ^ b)) or -popcount(~(a ^ b)) into ZA32:
//   square: two A vectors against two B vectors, 32 x 32 outputs;
//   wide:   one A vector against four B vectors, 16 x 64 outputs;
//   tall:   four A vectors against one B vector, 64 x 16 outputs.
#define TILE 16u
#define SQUARE 32u
#define WIDE_COLS 64u
#define TALL_ROWS 64u

// Outer-pass k depth in 32-bit words (2048 words = 65536 bits single-pass).
#define KCMAX 2048u
#define PANEL_WORDS 524288u
#define BIG_PANEL_WORDS 2097152u
#define BIG_B_BYTES (32u << 20)
#define A_PASS_BYTES (32u << 20)
#define STREAM_C_BYTES (32u << 20)
#define STAGE_COLS 256u

// Maximum whole-C uint32 accumulator for multi-pass float32 output.
#define C_ACC_MAX_ELEMS 16777216u
#define C_ACC_PART_ELEMS 1048576u

// Pipeline thresholds and bounds.
#define NEON_THIN_MAX 4u
#define AHEAD_MIN_OPS 1.0e9
#define AHEAD_MIN_B_BYTES (512u << 10)
#define AHEAD_MIN_COLS 512u
#define MAX_DYN_STRIPS 64u
#define MAX_DYN_BLOCKS 512u
#define MAX_BURST_HELPERS 3u
#define THIN_WIDE_MIN_COLS 1024u
#define THIN_WIDE_STRIP_BYTES (512u << 10)
#define PACK_AHEAD_WORDS 64u

// Scratch buffer cache: two 128-byte-aligned slots up to 48 MiB each,
// acquired via trylock so concurrent callers never block each other.
#define SCRATCH_SLOTS 2u
#define SCRATCH_MAX_BYTES (48u << 20)

typedef enum bgemm_mode {
    BGEMM_BIPOLAR_I32 = 0,
    BGEMM_BIPOLAR_F32 = 1,
    BGEMM_HAMMING_U32 = 2,
} bgemm_mode;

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
    if (posix_memalign(&ptr, 128, sz) != 0) {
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

static int sysctl_int(const char *name)
{
    int value = 0;
    size_t size = sizeof value;
    if (sysctlbyname(name, &value, &size, NULL, 0) != 0) {
        return 0;
    }
    return value;
}

int bm_sme_bi32_present(void)
{
    static _Atomic int known;
    int value = atomic_load_explicit(&known, memory_order_relaxed);
    if (value == 0) {
        int ok = bm_sme_present() &&
                 (sysctl_int("hw.optional.arm.SME_BI32I32") == 1 ||
                  sysctl_int("hw.optional.arm.FEAT_SME_BI32I32") == 1);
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

// Normal-mode wait primitives (yield under TSan, ldaxr+wfe otherwise).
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

static inline int try_claim_a(_Atomic uint8_t *a_state, size_t b)
{
    uint8_t zero = 0;
    return atomic_load_explicit(&a_state[b], memory_order_relaxed) == 0 &&
           atomic_compare_exchange_strong_explicit(
               &a_state[b], &zero, 1, memory_order_relaxed,
               memory_order_relaxed);
}

// ============================================================================
// Packing routines (shared layout for A[m, k_words] and B[n, k_words]):
// Each block of `width` rows (16, 32, or 64) over `kw` words is transposed to
// [kw, width] uint32_t. When mask_last is set, the final word `kw - 1` of each
// active row is masked with `last_mask` so unused upper bits are strictly 0.
// ============================================================================

__arm_locally_streaming __arm_new("za")
static void pack_u32_za_general(const uint32_t *src, size_t lda, uint32_t rows,
                                size_t p0, size_t kw_full, uint32_t width,
                                uint32_t *out)
{
    const svbool_t all = svptrue_b32();
    for (uint32_t g = 0; g < width; g += TILE) {
        for (size_t q = 0; q < kw_full; q += TILE) {
            const svbool_t cols = svwhilelt_b32_u64(q, kw_full);
            for (uint32_t r = 0; r < TILE; r++) {
                const uint32_t row = g + r;
                if (row < rows) {
                    svld1_hor_za32(0, r, cols,
                                   src + (size_t)row * lda + p0 + q);
                } else {
                    svld1_hor_za32(0, r, svpfalse_b(), src);
                }
            }
            const size_t steps = kw_full - q < TILE ? kw_full - q : TILE;
            for (uint32_t c = 0; c < steps; c++) {
                svst1_ver_za32(0, c, all, out + (q + c) * width + g);
            }
        }
    }
}

// Four-tile full-line transpose for 32 rows across a multiple of 32 words.
__arm_locally_streaming __arm_new("za")
static void pack_u32_za_32(const uint32_t *src, size_t lda, size_t p0,
                           size_t kw32, uint32_t *out)
{
    const svbool_t all = svptrue_b32();
    const uint32_t *base = src + p0;
    for (size_t q = 0; q < kw32; q += SQUARE) {
        const int pf = q + PACK_AHEAD_WORDS < kw32;
        for (uint32_t r = 0; r < TILE; r++) {
            const uint32_t *row = base + (size_t)r * lda + q;
            if (pf) {
                __builtin_prefetch(row + PACK_AHEAD_WORDS);
            }
            svld1_hor_za32(0, r, all, row);
            svld1_hor_za32(1, r, all, row + TILE);
        }
        for (uint32_t r = 0; r < TILE; r++) {
            const uint32_t *row = base + (size_t)(r + TILE) * lda + q;
            if (pf) {
                __builtin_prefetch(row + PACK_AHEAD_WORDS);
            }
            svld1_hor_za32(2, r, all, row);
            svld1_hor_za32(3, r, all, row + TILE);
        }
        uint32_t *dst0 = out + q * SQUARE;
        for (uint32_t c = 0; c < TILE; c++) {
            svst1_ver_za32(0, c, all, dst0 + c * SQUARE);
            svst1_ver_za32(2, c, all, dst0 + c * SQUARE + TILE);
        }
        uint32_t *dst1 = out + (q + TILE) * SQUARE;
        for (uint32_t c = 0; c < TILE; c++) {
            svst1_ver_za32(1, c, all, dst1 + c * SQUARE);
            svst1_ver_za32(3, c, all, dst1 + c * SQUARE + TILE);
        }
    }
}

static inline void pack_u32_last_masked(const uint32_t *src, size_t lda,
                                        uint32_t rows, size_t p0, size_t kw,
                                        uint32_t width, uint32_t last_mask,
                                        uint32_t *out)
{
    uint32_t *tail = out + (kw - 1u) * width;
    const size_t w = p0 + kw - 1u;
    for (uint32_t r = 0; r < rows; r++) {
        tail[r] = src[(size_t)r * lda + w] & last_mask;
    }
    if (rows < width) {
        memset(tail + rows, 0, (width - rows) * sizeof(uint32_t));
    }
}

static void pack_u32_za_block(const uint32_t *src, size_t lda, uint32_t rows,
                              size_t p0, size_t kw, uint32_t width,
                              int mask_last, uint32_t last_mask, uint32_t *out)
{
    const size_t kw_full = mask_last ? kw - 1u : kw;
    if (width == SQUARE && rows == SQUARE) {
        const size_t kw32 = kw_full & ~(size_t)(SQUARE - 1u);
        if (kw32 > 0) {
            pack_u32_za_32(src, lda, p0, kw32, out);
        }
        if (kw_full > kw32) {
            pack_u32_za_general(src, lda, SQUARE, p0 + kw32, kw_full - kw32,
                                SQUARE, out + kw32 * SQUARE);
        }
    } else if (kw_full > 0) {
        pack_u32_za_general(src, lda, rows, p0, kw_full, width, out);
    }
    if (mask_last) {
        pack_u32_last_masked(src, lda, rows, p0, kw, width, last_mask, out);
    }
}

static void pack_u32_za_panel(const uint32_t *src, size_t lda, size_t total_rows,
                              size_t p0, size_t kw, uint32_t block_width,
                              int mask_last, uint32_t last_mask, uint32_t *out)
{
    for (size_t i = 0; i < total_rows; i += block_width) {
        const uint32_t rows = (uint32_t)(total_rows - i < block_width
                                             ? total_rows - i
                                             : block_width);
        pack_u32_za_block(src + i * lda, lda, rows, p0, kw, block_width,
                          mask_last, last_mask, out + i * kw);
    }
}

// Normal-mode NEON 4x4 uint32 transpose so helper threads pack without
// entering streaming mode or contending for the SME2 engines.
static inline void neon_trn4x4_u32(uint32x4_t r0, uint32x4_t r1, uint32x4_t r2,
                                   uint32x4_t r3, uint32_t *out, size_t stride,
                                   size_t g)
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
    vst1q_u32(out + 0 * stride + g, c0);
    vst1q_u32(out + 1 * stride + g, c1);
    vst1q_u32(out + 2 * stride + g, c2);
    vst1q_u32(out + 3 * stride + g, c3);
}

static void pack_u32_neon_block(const uint32_t *src, size_t lda, uint32_t rows,
                                size_t p0, size_t kw, uint32_t width,
                                int mask_last, uint32_t last_mask,
                                uint32_t *out)
{
    const uint32_t *base = src + p0;
    const size_t kw_full = mask_last ? kw - 1u : kw;
    size_t q = 0;
    if (rows == width) {
        for (; q + 16 <= kw_full; q += 16) {
            const int pf = q + PACK_AHEAD_WORDS < kw_full;
            uint32_t *dst = out + q * width;
            for (uint32_t g = 0; g < width; g += 4) {
                const uint32_t *s0 = base + (size_t)(g + 0) * lda + q;
                const uint32_t *s1 = base + (size_t)(g + 1) * lda + q;
                const uint32_t *s2 = base + (size_t)(g + 2) * lda + q;
                const uint32_t *s3 = base + (size_t)(g + 3) * lda + q;
                if (pf) {
                    __builtin_prefetch(s0 + PACK_AHEAD_WORDS);
                    __builtin_prefetch(s1 + PACK_AHEAD_WORDS);
                    __builtin_prefetch(s2 + PACK_AHEAD_WORDS);
                    __builtin_prefetch(s3 + PACK_AHEAD_WORDS);
                }
                neon_trn4x4_u32(vld1q_u32(s0 + 0), vld1q_u32(s1 + 0),
                                vld1q_u32(s2 + 0), vld1q_u32(s3 + 0),
                                dst + 0 * width, width, g);
                neon_trn4x4_u32(vld1q_u32(s0 + 4), vld1q_u32(s1 + 4),
                                vld1q_u32(s2 + 4), vld1q_u32(s3 + 4),
                                dst + 4 * width, width, g);
                neon_trn4x4_u32(vld1q_u32(s0 + 8), vld1q_u32(s1 + 8),
                                vld1q_u32(s2 + 8), vld1q_u32(s3 + 8),
                                dst + 8 * width, width, g);
                neon_trn4x4_u32(vld1q_u32(s0 + 12), vld1q_u32(s1 + 12),
                                vld1q_u32(s2 + 12), vld1q_u32(s3 + 12),
                                dst + 12 * width, width, g);
            }
        }
        for (; q + 4 <= kw_full; q += 4) {
            uint32_t *dst = out + q * width;
            for (uint32_t g = 0; g < width; g += 4) {
                const uint32_t *s0 = base + (size_t)(g + 0) * lda + q;
                const uint32_t *s1 = base + (size_t)(g + 1) * lda + q;
                const uint32_t *s2 = base + (size_t)(g + 2) * lda + q;
                const uint32_t *s3 = base + (size_t)(g + 3) * lda + q;
                neon_trn4x4_u32(vld1q_u32(s0), vld1q_u32(s1), vld1q_u32(s2),
                                vld1q_u32(s3), dst, width, g);
            }
        }
        for (; q < kw_full; q++) {
            uint32_t *dst = out + q * width;
            for (uint32_t r = 0; r < width; r++) {
                dst[r] = base[(size_t)r * lda + q];
            }
        }
    } else {
        for (; q + 4 <= kw_full; q += 4) {
            uint32_t g = 0;
            for (; g + 4 <= rows; g += 4) {
                const uint32_t *s0 = base + (size_t)(g + 0) * lda + q;
                const uint32_t *s1 = base + (size_t)(g + 1) * lda + q;
                const uint32_t *s2 = base + (size_t)(g + 2) * lda + q;
                const uint32_t *s3 = base + (size_t)(g + 3) * lda + q;
                neon_trn4x4_u32(vld1q_u32(s0), vld1q_u32(s1), vld1q_u32(s2),
                                vld1q_u32(s3), out + q * width, width, g);
            }
            for (size_t c = 0; c < 4; c++) {
                uint32_t *dst = out + (q + c) * width;
                for (uint32_t r = g; r < rows; r++) {
                    dst[r] = base[(size_t)r * lda + q + c];
                }
                if (rows < width) {
                    memset(dst + rows, 0, (width - rows) * sizeof(uint32_t));
                }
            }
        }
        for (; q < kw_full; q++) {
            uint32_t *dst = out + q * width;
            for (uint32_t r = 0; r < rows; r++) {
                dst[r] = base[(size_t)r * lda + q];
            }
            if (rows < width) {
                memset(dst + rows, 0, (width - rows) * sizeof(uint32_t));
            }
        }
    }
    if (mask_last) {
        pack_u32_last_masked(src, lda, rows, p0, kw, width, last_mask, out);
    }
}

static void pack_u32_neon_panel(const uint32_t *src, size_t lda,
                                size_t total_rows, size_t p0, size_t kw,
                                uint32_t block_width, int mask_last,
                                uint32_t last_mask, uint32_t *out)
{
    for (size_t i = 0; i < total_rows; i += block_width) {
        const uint32_t rows = (uint32_t)(total_rows - i < block_width
                                             ? total_rows - i
                                             : block_width);
        pack_u32_neon_block(src + i * lda, lda, rows, p0, kw, block_width,
                            mask_last, last_mask, out + i * kw);
    }
}

// ============================================================================
// Streaming SME2 BMOPA / BMOPS micro-kernels
// ============================================================================

#define BSTEP(op, zn0, zn1, zm0, zm1)                                          \
    do {                                                                       \
        op(0, all, all, zn0, zm0);                                             \
        op(1, all, all, zn0, zm1);                                             \
        op(2, all, all, zn1, zm0);                                             \
        op(3, all, all, zn1, zm1);                                             \
    } while (0)

#define BPAIR(op, zn, zm)                                                      \
    do {                                                                       \
        BSTEP(op, svget4(zn, 0), svget4(zn, 1), svget4(zm, 0), svget4(zm, 1)); \
        BSTEP(op, svget4(zn, 2), svget4(zn, 3), svget4(zm, 2), svget4(zm, 3)); \
    } while (0)

static inline __attribute__((always_inline)) void
za_fill_u32(uint32_t val) __arm_streaming __arm_inout("za")
{
    const svuint32_t v = svdup_u32(val);
    const svuint32x4_t v4 = svcreate4(v, v, v, v);
    for (uint32_t s = 0; s < TILE; s++) {
        svwrite_za32_u32_vg1x4(s, v4);
    }
}

// 2 x 2 (32 x 32) ZA32 micro-kernel over kw packed words.
// For BGEMM_HAMMING_U32: initializes ZA to 32 * total_k_words on pass 0 and
// runs BMOPS, leaving exact uint32 Hamming distances directly in ZA with zero
// streaming vector ALU on store.
// For BGEMM_BIPOLAR_I32 / BGEMM_BIPOLAR_F32: runs BMOPA from zero, saves raw
// uint32 XNOR sums to c_acc on intermediate passes, and applies
// (2 * x - bias) (exact mod 2^32) once on the final pass.
static inline __attribute__((always_inline)) void
square_block(const uint32_t *ap, const uint32_t *bp, uint32_t *c_acc,
             size_t ldc_acc, void *c_out, size_t ldc_out, uint32_t rows,
             size_t cols, size_t kw, bgemm_mode mode, uint32_t init_ham,
             uint32_t bias, int load_acc, int final_pass, int stream_c)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    const svbool_t left = svwhilelt_b32_u64(0, cols);
    const svbool_t right = svwhilelt_b32_u64(TILE, cols);
    const uint32_t top_rows = rows < TILE ? rows : TILE;

    if (load_acc) {
        if (rows < SQUARE) {
            svzero_za();
        }
        const uint32_t *row = c_acc;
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
    } else if (mode == BGEMM_HAMMING_U32) {
        za_fill_u32(init_ham);
    } else {
        svzero_za();
    }

    size_t q = 0;
    if (mode == BGEMM_HAMMING_U32) {
        if (kw >= 4) {
            svuint32x4_t zn0 = svld1_u32_x4(full, ap);
            svuint32x4_t zm0 = svld1_u32_x4(full, bp);
            for (; q + 6 <= kw; q += 4) {
                const svuint32x4_t zn1 =
                    svld1_u32_x4(full, ap + (q + 2) * SQUARE);
                const svuint32x4_t zm1 =
                    svld1_u32_x4(full, bp + (q + 2) * SQUARE);
                BPAIR(svbmops_za32_u32_m, zn0, zm0);
                zn0 = svld1_u32_x4(full, ap + (q + 4) * SQUARE);
                zm0 = svld1_u32_x4(full, bp + (q + 4) * SQUARE);
                BPAIR(svbmops_za32_u32_m, zn1, zm1);
            }
            BPAIR(svbmops_za32_u32_m, zn0, zm0);
            q += 2;
        }
        for (; q < kw; q++) {
            const svuint32x2_t zn = svld1_u32_x2(full, ap + q * SQUARE);
            const svuint32x2_t zm = svld1_u32_x2(full, bp + q * SQUARE);
            BSTEP(svbmops_za32_u32_m, svget2(zn, 0), svget2(zn, 1),
                  svget2(zm, 0), svget2(zm, 1));
        }
    } else {
        if (kw >= 4) {
            svuint32x4_t zn0 = svld1_u32_x4(full, ap);
            svuint32x4_t zm0 = svld1_u32_x4(full, bp);
            for (; q + 6 <= kw; q += 4) {
                const svuint32x4_t zn1 =
                    svld1_u32_x4(full, ap + (q + 2) * SQUARE);
                const svuint32x4_t zm1 =
                    svld1_u32_x4(full, bp + (q + 2) * SQUARE);
                BPAIR(svbmopa_za32_u32_m, zn0, zm0);
                zn0 = svld1_u32_x4(full, ap + (q + 4) * SQUARE);
                zm0 = svld1_u32_x4(full, bp + (q + 4) * SQUARE);
                BPAIR(svbmopa_za32_u32_m, zn1, zm1);
            }
            BPAIR(svbmopa_za32_u32_m, zn0, zm0);
            q += 2;
        }
        for (; q < kw; q++) {
            const svuint32x2_t zn = svld1_u32_x2(full, ap + q * SQUARE);
            const svuint32x2_t zm = svld1_u32_x2(full, bp + q * SQUARE);
            BSTEP(svbmopa_za32_u32_m, svget2(zn, 0), svget2(zn, 1),
                  svget2(zm, 0), svget2(zm, 1));
        }
    }

    if (!final_pass) {
        uint32_t *row = c_acc;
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
        return;
    }

    if (mode == BGEMM_HAMMING_U32) {
        uint32_t *row = (uint32_t *)c_out;
        if (stream_c && cols >= SQUARE && rows == SQUARE) {
            const svuint32_t none = svundef_u32();
            for (uint32_t r = 0; r < TILE; r++) {
                svstnt1_u32_x2(
                    full, row,
                    svcreate2(svread_hor_za32_u32_m(none, all, 0, r),
                              svread_hor_za32_u32_m(none, all, 1, r)));
                row += ldc_out;
            }
            for (uint32_t r = 0; r < TILE; r++) {
                svstnt1_u32_x2(
                    full, row,
                    svcreate2(svread_hor_za32_u32_m(none, all, 2, r),
                              svread_hor_za32_u32_m(none, all, 3, r)));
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
        return;
    }

    const svuint32_t none = svundef_u32();
    const svuint32_t vbias = svdup_u32(bias);
    if (mode == BGEMM_BIPOLAR_I32) {
        int32_t *row = (int32_t *)c_out;
        if (cols >= SQUARE && rows == SQUARE) {
#define STORE_BIP_I32_HALF(t0, t1, stfn)                                       \
    for (uint32_t r = 0; r < TILE; r += 2) {                                   \
        const svuint32_t u0 = svread_hor_za32_u32_m(none, all, t0, r + 0);     \
        const svuint32_t v0 = svread_hor_za32_u32_m(none, all, t1, r + 0);     \
        const svuint32_t u1 = svread_hor_za32_u32_m(none, all, t0, r + 1);     \
        const svuint32_t v1 = svread_hor_za32_u32_m(none, all, t1, r + 1);     \
        const svint32_t a0 = svreinterpret_s32_u32(                            \
            svsub_u32_x(all, svadd_u32_x(all, u0, u0), vbias));                \
        const svint32_t b0 = svreinterpret_s32_u32(                            \
            svsub_u32_x(all, svadd_u32_x(all, v0, v0), vbias));                \
        const svint32_t a1 = svreinterpret_s32_u32(                            \
            svsub_u32_x(all, svadd_u32_x(all, u1, u1), vbias));                \
        const svint32_t b1 = svreinterpret_s32_u32(                            \
            svsub_u32_x(all, svadd_u32_x(all, v1, v1), vbias));                \
        stfn(full, row + 0 * ldc_out, svcreate2(a0, b0));                      \
        stfn(full, row + 1 * ldc_out, svcreate2(a1, b1));                      \
        row += 2 * ldc_out;                                                    \
    }
            if (stream_c) {
                STORE_BIP_I32_HALF(0, 1, svstnt1_s32_x2);
                STORE_BIP_I32_HALF(2, 3, svstnt1_s32_x2);
            } else {
                STORE_BIP_I32_HALF(0, 1, svst1_s32_x2);
                STORE_BIP_I32_HALF(2, 3, svst1_s32_x2);
            }
#undef STORE_BIP_I32_HALF
        } else {
            for (uint32_t r = 0; r < top_rows; r++) {
                const svuint32_t u0 = svread_hor_za32_u32_m(none, all, 0, r);
                const svuint32_t v0 = svread_hor_za32_u32_m(none, all, 1, r);
                svst1_s32(left, row,
                          svreinterpret_s32_u32(svsub_u32_x(
                              all, svadd_u32_x(all, u0, u0), vbias)));
                svst1_s32(right, row + TILE,
                          svreinterpret_s32_u32(svsub_u32_x(
                              all, svadd_u32_x(all, v0, v0), vbias)));
                row += ldc_out;
            }
            for (uint32_t r = 0; r + TILE < rows; r++) {
                const svuint32_t u0 = svread_hor_za32_u32_m(none, all, 2, r);
                const svuint32_t v0 = svread_hor_za32_u32_m(none, all, 3, r);
                svst1_s32(left, row,
                          svreinterpret_s32_u32(svsub_u32_x(
                              all, svadd_u32_x(all, u0, u0), vbias)));
                svst1_s32(right, row + TILE,
                          svreinterpret_s32_u32(svsub_u32_x(
                              all, svadd_u32_x(all, v0, v0), vbias)));
                row += ldc_out;
            }
        }
        return;
    }

    // BGEMM_BIPOLAR_F32
    float *row = (float *)c_out;
    if (cols >= SQUARE && rows == SQUARE) {
#define STORE_BIP_F32_HALF(t0, t1, stfn)                                       \
    for (uint32_t r = 0; r < TILE; r += 2) {                                   \
        const svuint32_t u0 = svread_hor_za32_u32_m(none, all, t0, r + 0);     \
        const svuint32_t v0 = svread_hor_za32_u32_m(none, all, t1, r + 0);     \
        const svuint32_t u1 = svread_hor_za32_u32_m(none, all, t0, r + 1);     \
        const svuint32_t v1 = svread_hor_za32_u32_m(none, all, t1, r + 1);     \
        const svfloat32_t a0 = svcvt_f32_s32_x(                                \
            all, svreinterpret_s32_u32(                                        \
                     svsub_u32_x(all, svadd_u32_x(all, u0, u0), vbias)));      \
        const svfloat32_t b0 = svcvt_f32_s32_x(                                \
            all, svreinterpret_s32_u32(                                        \
                     svsub_u32_x(all, svadd_u32_x(all, v0, v0), vbias)));      \
        const svfloat32_t a1 = svcvt_f32_s32_x(                                \
            all, svreinterpret_s32_u32(                                        \
                     svsub_u32_x(all, svadd_u32_x(all, u1, u1), vbias)));      \
        const svfloat32_t b1 = svcvt_f32_s32_x(                                \
            all, svreinterpret_s32_u32(                                        \
                     svsub_u32_x(all, svadd_u32_x(all, v1, v1), vbias)));      \
        stfn(full, row + 0 * ldc_out, svcreate2(a0, b0));                      \
        stfn(full, row + 1 * ldc_out, svcreate2(a1, b1));                      \
        row += 2 * ldc_out;                                                    \
    }
        if (stream_c) {
            STORE_BIP_F32_HALF(0, 1, svstnt1_f32_x2);
            STORE_BIP_F32_HALF(2, 3, svstnt1_f32_x2);
        } else {
            STORE_BIP_F32_HALF(0, 1, svst1_f32_x2);
            STORE_BIP_F32_HALF(2, 3, svst1_f32_x2);
        }
#undef STORE_BIP_F32_HALF
    } else {
        for (uint32_t r = 0; r < top_rows; r++) {
            const svuint32_t u0 = svread_hor_za32_u32_m(none, all, 0, r);
            const svuint32_t v0 = svread_hor_za32_u32_m(none, all, 1, r);
            svst1_f32(left, row,
                      svcvt_f32_s32_x(
                          all, svreinterpret_s32_u32(svsub_u32_x(
                                   all, svadd_u32_x(all, u0, u0), vbias))));
            svst1_f32(right, row + TILE,
                      svcvt_f32_s32_x(
                          all, svreinterpret_s32_u32(svsub_u32_x(
                                   all, svadd_u32_x(all, v0, v0), vbias))));
            row += ldc_out;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            const svuint32_t u0 = svread_hor_za32_u32_m(none, all, 2, r);
            const svuint32_t v0 = svread_hor_za32_u32_m(none, all, 3, r);
            svst1_f32(left, row,
                      svcvt_f32_s32_x(
                          all, svreinterpret_s32_u32(svsub_u32_x(
                                   all, svadd_u32_x(all, u0, u0), vbias))));
            svst1_f32(right, row + TILE,
                      svcvt_f32_s32_x(
                          all, svreinterpret_s32_u32(svsub_u32_x(
                                   all, svadd_u32_x(all, v0, v0), vbias))));
            row += ldc_out;
        }
    }
}

// L1-staged 32 x 256 contiguous panel kernel for single-pass square_panel:
// accumulates eight 32x32 tiles into a 32 KiB L1D-resident buffer via direct
// svst1_hor_za32, then flushes one row at a time (1 KiB = 8 contiguous cache
// lines per row) via 4-vector streaming stores (svstnt1_*_x4 for large C,
// svst1_*_x4 otherwise). Eliminates power-of-2 ldc cache-set/TLB thrashing
// and hides streaming vector ALU latency across 4-register groups.
static inline __attribute__((always_inline)) void
stage_chunk_256(const uint32_t *ap, const uint32_t *bp, void *c_out,
                size_t ldc_out, uint32_t rows, size_t kw, bgemm_mode mode,
                uint32_t init_ham, uint32_t bias, int stream_c)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    const uint32_t top_rows = rows < TILE ? rows : TILE;
    uint32_t buf[SQUARE * STAGE_COLS] __attribute__((aligned(128)));

    for (size_t jj = 0; jj < STAGE_COLS; jj += SQUARE) {
        const uint32_t *b = bp + jj * kw;
        if (mode == BGEMM_HAMMING_U32) {
            za_fill_u32(init_ham);
            size_t q = 0;
            if (kw >= 4) {
                svuint32x4_t zn0 = svld1_u32_x4(full, ap);
                svuint32x4_t zm0 = svld1_u32_x4(full, b);
                for (; q + 6 <= kw; q += 4) {
                    const svuint32x4_t zn1 =
                        svld1_u32_x4(full, ap + (q + 2) * SQUARE);
                    const svuint32x4_t zm1 =
                        svld1_u32_x4(full, b + (q + 2) * SQUARE);
                    BPAIR(svbmops_za32_u32_m, zn0, zm0);
                    zn0 = svld1_u32_x4(full, ap + (q + 4) * SQUARE);
                    zm0 = svld1_u32_x4(full, b + (q + 4) * SQUARE);
                    BPAIR(svbmops_za32_u32_m, zn1, zm1);
                }
                BPAIR(svbmops_za32_u32_m, zn0, zm0);
                q += 2;
            }
            for (; q < kw; q++) {
                const svuint32x2_t zn = svld1_u32_x2(full, ap + q * SQUARE);
                const svuint32x2_t zm = svld1_u32_x2(full, b + q * SQUARE);
                BSTEP(svbmops_za32_u32_m, svget2(zn, 0), svget2(zn, 1),
                      svget2(zm, 0), svget2(zm, 1));
            }
        } else {
            svzero_za();
            size_t q = 0;
            if (kw >= 4) {
                svuint32x4_t zn0 = svld1_u32_x4(full, ap);
                svuint32x4_t zm0 = svld1_u32_x4(full, b);
                for (; q + 6 <= kw; q += 4) {
                    const svuint32x4_t zn1 =
                        svld1_u32_x4(full, ap + (q + 2) * SQUARE);
                    const svuint32x4_t zm1 =
                        svld1_u32_x4(full, b + (q + 2) * SQUARE);
                    BPAIR(svbmopa_za32_u32_m, zn0, zm0);
                    zn0 = svld1_u32_x4(full, ap + (q + 4) * SQUARE);
                    zm0 = svld1_u32_x4(full, b + (q + 4) * SQUARE);
                    BPAIR(svbmopa_za32_u32_m, zn1, zm1);
                }
                BPAIR(svbmopa_za32_u32_m, zn0, zm0);
                q += 2;
            }
            for (; q < kw; q++) {
                const svuint32x2_t zn = svld1_u32_x2(full, ap + q * SQUARE);
                const svuint32x2_t zm = svld1_u32_x2(full, b + q * SQUARE);
                BSTEP(svbmopa_za32_u32_m, svget2(zn, 0), svget2(zn, 1),
                      svget2(zm, 0), svget2(zm, 1));
            }
        }
        uint32_t *brow = buf + jj;
        for (uint32_t r = 0; r < top_rows; r++) {
            svst1_hor_za32(0, r, all, brow);
            svst1_hor_za32(1, r, all, brow + TILE);
            brow += STAGE_COLS;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svst1_hor_za32(2, r, all, brow);
            svst1_hor_za32(3, r, all, brow + TILE);
            brow += STAGE_COLS;
        }
    }

    if (mode == BGEMM_HAMMING_U32) {
        if (stream_c) {
            for (uint32_t r = 0; r < rows; r++) {
                const uint32_t *src = buf + (size_t)r * STAGE_COLS;
                uint32_t *dst = (uint32_t *)c_out + (size_t)r * ldc_out;
                svstnt1_u32_x4(full, dst + 0, svld1_u32_x4(full, src + 0));
                svstnt1_u32_x4(full, dst + 64, svld1_u32_x4(full, src + 64));
                svstnt1_u32_x4(full, dst + 128, svld1_u32_x4(full, src + 128));
                svstnt1_u32_x4(full, dst + 192, svld1_u32_x4(full, src + 192));
            }
        } else {
            for (uint32_t r = 0; r < rows; r++) {
                const uint32_t *src = buf + (size_t)r * STAGE_COLS;
                uint32_t *dst = (uint32_t *)c_out + (size_t)r * ldc_out;
                svst1_u32_x4(full, dst + 0, svld1_u32_x4(full, src + 0));
                svst1_u32_x4(full, dst + 64, svld1_u32_x4(full, src + 64));
                svst1_u32_x4(full, dst + 128, svld1_u32_x4(full, src + 128));
                svst1_u32_x4(full, dst + 192, svld1_u32_x4(full, src + 192));
            }
        }
        return;
    }

    const svuint32_t vbias = svdup_u32(bias);
    if (mode == BGEMM_BIPOLAR_I32) {
        for (uint32_t r = 0; r < rows; r++) {
            const uint32_t *src = buf + (size_t)r * STAGE_COLS;
            int32_t *dst = (int32_t *)c_out + (size_t)r * ldc_out;
            for (size_t off = 0; off < STAGE_COLS; off += 64) {
                const svuint32x4_t x = svld1_u32_x4(full, src + off);
                const svuint32_t x0 = svget4(x, 0);
                const svuint32_t x1 = svget4(x, 1);
                const svuint32_t x2 = svget4(x, 2);
                const svuint32_t x3 = svget4(x, 3);
                const svint32x4_t out4 = svcreate4(
                    svreinterpret_s32_u32(
                        svsub_u32_x(all, svadd_u32_x(all, x0, x0), vbias)),
                    svreinterpret_s32_u32(
                        svsub_u32_x(all, svadd_u32_x(all, x1, x1), vbias)),
                    svreinterpret_s32_u32(
                        svsub_u32_x(all, svadd_u32_x(all, x2, x2), vbias)),
                    svreinterpret_s32_u32(
                        svsub_u32_x(all, svadd_u32_x(all, x3, x3), vbias)));
                if (stream_c) {
                    svstnt1_s32_x4(full, dst + off, out4);
                } else {
                    svst1_s32_x4(full, dst + off, out4);
                }
            }
        }
        return;
    }

    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t *src = buf + (size_t)r * STAGE_COLS;
        float *dst = (float *)c_out + (size_t)r * ldc_out;
        for (size_t off = 0; off < STAGE_COLS; off += 64) {
            const svuint32x4_t x = svld1_u32_x4(full, src + off);
            const svuint32_t x0 = svget4(x, 0);
            const svuint32_t x1 = svget4(x, 1);
            const svuint32_t x2 = svget4(x, 2);
            const svuint32_t x3 = svget4(x, 3);
            const svfloat32x4_t out4 = svcreate4(
                svcvt_f32_s32_x(all, svreinterpret_s32_u32(svsub_u32_x(
                                         all, svadd_u32_x(all, x0, x0),
                                         vbias))),
                svcvt_f32_s32_x(all, svreinterpret_s32_u32(svsub_u32_x(
                                         all, svadd_u32_x(all, x1, x1),
                                         vbias))),
                svcvt_f32_s32_x(all, svreinterpret_s32_u32(svsub_u32_x(
                                         all, svadd_u32_x(all, x2, x2),
                                         vbias))),
                svcvt_f32_s32_x(all, svreinterpret_s32_u32(svsub_u32_x(
                                         all, svadd_u32_x(all, x3, x3),
                                         vbias))));
            if (stream_c) {
                svstnt1_f32_x4(full, dst + off, out4);
            } else {
                svst1_f32_x4(full, dst + off, out4);
            }
        }
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void square_panel_staged(const uint32_t *ap, const uint32_t *bp,
                                void *c_out, size_t ldc_out, uint32_t rows,
                                size_t cols_256, size_t kw, bgemm_mode mode,
                                uint32_t init_ham, uint32_t bias, int stream_c)
{
    for (size_t j = 0; j < cols_256; j += STAGE_COLS) {
        stage_chunk_256(ap, bp + j * kw, (uint32_t *)c_out + j, ldc_out, rows,
                        kw, mode, init_ham, bias, stream_c);
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void square_panel_direct(const uint32_t *ap, const uint32_t *bp,
                                uint32_t *c_acc, size_t ldc_acc, void *c_out,
                                size_t ldc_out, uint32_t rows, size_t cols,
                                size_t kw, bgemm_mode mode, uint32_t init_ham,
                                uint32_t bias, int load_acc, int final_pass,
                                int stream_c)
{
    for (size_t j = 0; j < cols; j += SQUARE) {
        square_block(ap, bp + j * kw, c_acc != NULL ? c_acc + j : NULL, ldc_acc,
                     c_out != NULL ? (uint32_t *)c_out + j : NULL, ldc_out,
                     rows, cols - j, kw, mode, init_ham, bias, load_acc,
                     final_pass, stream_c);
    }
}

static void square_panel(const uint32_t *ap, const uint32_t *bp,
                         uint32_t *c_acc, size_t ldc_acc, void *c_out,
                         size_t ldc_out, uint32_t rows, size_t cols, size_t kw,
                         bgemm_mode mode, uint32_t init_ham, uint32_t bias,
                         int load_acc, int final_pass, int stream_c)
{
    size_t j = 0;
    if (!load_acc && final_pass && cols >= STAGE_COLS &&
        (mode != BGEMM_HAMMING_U32 || ldc_out >= 1024u)) {
        const size_t cols_256 = cols & ~(size_t)(STAGE_COLS - 1u);
        square_panel_staged(ap, bp, c_out, ldc_out, rows, cols_256, kw, mode,
                            init_ham, bias, stream_c);
        j = cols_256;
    }
    if (j < cols) {
        square_panel_direct(ap, bp + j * kw, c_acc != NULL ? c_acc + j : NULL,
                            ldc_acc,
                            c_out != NULL ? (uint32_t *)c_out + j : NULL,
                            ldc_out, rows, cols - j, kw, mode, init_ham, bias,
                            load_acc, final_pass, stream_c);
    }
}

// 1 x 4 (16 x 64) ZA32 micro-kernel for thin m (m <= 16).
static inline __attribute__((always_inline)) void
wide_block_1x4(const uint32_t *ap, const uint32_t *bp, uint32_t *c_acc,
               size_t ldc_acc, void *c_out, size_t ldc_out, uint32_t rows,
               size_t cols, size_t kw, bgemm_mode mode, uint32_t init_ham,
               uint32_t bias, int load_acc, int final_pass)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    const svbool_t on0 = svwhilelt_b32_u64(0, cols);
    const svbool_t on1 = svwhilelt_b32_u64(TILE, cols);
    const svbool_t on2 = svwhilelt_b32_u64(2 * TILE, cols);
    const svbool_t on3 = svwhilelt_b32_u64(3 * TILE, cols);

    if (load_acc) {
        if (rows < TILE) {
            svzero_za();
        }
        for (uint32_t r = 0; r < rows; r++) {
            const uint32_t *row = c_acc + (size_t)r * ldc_acc;
            svld1_hor_za32(0, r, on0, row);
            svld1_hor_za32(1, r, on1, row + TILE);
            svld1_hor_za32(2, r, on2, row + 2 * TILE);
            svld1_hor_za32(3, r, on3, row + 3 * TILE);
        }
    } else if (mode == BGEMM_HAMMING_U32) {
        za_fill_u32(init_ham);
    } else {
        svzero_za();
    }

#define WIDE_LOOP(op)                                                          \
    do {                                                                       \
        size_t q = 0;                                                          \
        for (; q + 4 <= kw; q += 4) {                                          \
            const svuint32x4_t zn = svld1_u32_x4(full, ap + q * TILE);         \
            const svuint32x4_t b0 =                                            \
                svld1_u32_x4(full, bp + (q + 0) * WIDE_COLS);                  \
            const svuint32x4_t b1 =                                            \
                svld1_u32_x4(full, bp + (q + 1) * WIDE_COLS);                  \
            op(0, all, all, svget4(zn, 0), svget4(b0, 0));                     \
            op(1, all, all, svget4(zn, 0), svget4(b0, 1));                     \
            op(2, all, all, svget4(zn, 0), svget4(b0, 2));                     \
            op(3, all, all, svget4(zn, 0), svget4(b0, 3));                     \
            const svuint32x4_t b2 =                                            \
                svld1_u32_x4(full, bp + (q + 2) * WIDE_COLS);                  \
            op(0, all, all, svget4(zn, 1), svget4(b1, 0));                     \
            op(1, all, all, svget4(zn, 1), svget4(b1, 1));                     \
            op(2, all, all, svget4(zn, 1), svget4(b1, 2));                     \
            op(3, all, all, svget4(zn, 1), svget4(b1, 3));                     \
            const svuint32x4_t b3 =                                            \
                svld1_u32_x4(full, bp + (q + 3) * WIDE_COLS);                  \
            op(0, all, all, svget4(zn, 2), svget4(b2, 0));                     \
            op(1, all, all, svget4(zn, 2), svget4(b2, 1));                     \
            op(2, all, all, svget4(zn, 2), svget4(b2, 2));                     \
            op(3, all, all, svget4(zn, 2), svget4(b2, 3));                     \
            op(0, all, all, svget4(zn, 3), svget4(b3, 0));                     \
            op(1, all, all, svget4(zn, 3), svget4(b3, 1));                     \
            op(2, all, all, svget4(zn, 3), svget4(b3, 2));                     \
            op(3, all, all, svget4(zn, 3), svget4(b3, 3));                     \
        }                                                                      \
        for (; q < kw; q++) {                                                  \
            const svuint32_t zn = svld1_u32(all, ap + q * TILE);               \
            const svuint32x4_t b0 = svld1_u32_x4(full, bp + q * WIDE_COLS);    \
            op(0, all, all, zn, svget4(b0, 0));                                \
            op(1, all, all, zn, svget4(b0, 1));                                \
            op(2, all, all, zn, svget4(b0, 2));                                \
            op(3, all, all, zn, svget4(b0, 3));                                \
        }                                                                      \
    } while (0)

    if (mode == BGEMM_HAMMING_U32) {
        WIDE_LOOP(svbmops_za32_u32_m);
    } else {
        WIDE_LOOP(svbmopa_za32_u32_m);
    }
#undef WIDE_LOOP

    if (!final_pass || mode == BGEMM_HAMMING_U32) {
        uint32_t *base = !final_pass ? c_acc : (uint32_t *)c_out;
        const size_t ld = !final_pass ? ldc_acc : ldc_out;
        for (uint32_t r = 0; r < rows; r++) {
            uint32_t *row = base + (size_t)r * ld;
            svst1_hor_za32(0, r, on0, row);
            svst1_hor_za32(1, r, on1, row + TILE);
            svst1_hor_za32(2, r, on2, row + 2 * TILE);
            svst1_hor_za32(3, r, on3, row + 3 * TILE);
        }
        return;
    }

    const svuint32_t none = svundef_u32();
    const svuint32_t vbias = svdup_u32(bias);
    if (mode == BGEMM_BIPOLAR_I32) {
        for (uint32_t r = 0; r < rows; r++) {
            int32_t *row = (int32_t *)c_out + (size_t)r * ldc_out;
            const svuint32_t u0 = svread_hor_za32_u32_m(none, all, 0, r);
            const svuint32_t u1 = svread_hor_za32_u32_m(none, all, 1, r);
            const svuint32_t u2 = svread_hor_za32_u32_m(none, all, 2, r);
            const svuint32_t u3 = svread_hor_za32_u32_m(none, all, 3, r);
            svst1_s32(on0, row,
                      svreinterpret_s32_u32(
                          svsub_u32_x(all, svadd_u32_x(all, u0, u0), vbias)));
            svst1_s32(on1, row + TILE,
                      svreinterpret_s32_u32(
                          svsub_u32_x(all, svadd_u32_x(all, u1, u1), vbias)));
            svst1_s32(on2, row + 2 * TILE,
                      svreinterpret_s32_u32(
                          svsub_u32_x(all, svadd_u32_x(all, u2, u2), vbias)));
            svst1_s32(on3, row + 3 * TILE,
                      svreinterpret_s32_u32(
                          svsub_u32_x(all, svadd_u32_x(all, u3, u3), vbias)));
        }
        return;
    }

    for (uint32_t r = 0; r < rows; r++) {
        float *row = (float *)c_out + (size_t)r * ldc_out;
        const svuint32_t u0 = svread_hor_za32_u32_m(none, all, 0, r);
        const svuint32_t u1 = svread_hor_za32_u32_m(none, all, 1, r);
        const svuint32_t u2 = svread_hor_za32_u32_m(none, all, 2, r);
        const svuint32_t u3 = svread_hor_za32_u32_m(none, all, 3, r);
        svst1_f32(on0, row,
                  svcvt_f32_s32_x(all, svreinterpret_s32_u32(svsub_u32_x(
                                           all, svadd_u32_x(all, u0, u0),
                                           vbias))));
        svst1_f32(on1, row + TILE,
                  svcvt_f32_s32_x(all, svreinterpret_s32_u32(svsub_u32_x(
                                           all, svadd_u32_x(all, u1, u1),
                                           vbias))));
        svst1_f32(on2, row + 2 * TILE,
                  svcvt_f32_s32_x(all, svreinterpret_s32_u32(svsub_u32_x(
                                           all, svadd_u32_x(all, u2, u2),
                                           vbias))));
        svst1_f32(on3, row + 3 * TILE,
                  svcvt_f32_s32_x(all, svreinterpret_s32_u32(svsub_u32_x(
                                           all, svadd_u32_x(all, u3, u3),
                                           vbias))));
    }
}

__arm_locally_streaming __arm_new("za")
static void wide_panel_1x4(const uint32_t *ap, const uint32_t *bp,
                           uint32_t *c_acc, size_t ldc_acc, void *c_out,
                           size_t ldc_out, uint32_t rows, size_t cols,
                           size_t kw, bgemm_mode mode, uint32_t init_ham,
                           uint32_t bias, int load_acc, int final_pass)
{
    for (size_t j = 0; j < cols; j += WIDE_COLS) {
        wide_block_1x4(ap, bp + j * kw, c_acc != NULL ? c_acc + j : NULL,
                       ldc_acc, c_out != NULL ? (uint32_t *)c_out + j : NULL,
                       ldc_out, rows, cols - j, kw, mode, init_ham, bias,
                       load_acc, final_pass);
    }
}

// 4 x 1 (64 x 16) ZA32 micro-kernel for thin n (n <= 16, m > 16).
static inline __attribute__((always_inline)) void
tall_block_4x1(const uint32_t *ap, const uint32_t *bp, uint32_t *c_acc,
               size_t ldc_acc, void *c_out, size_t ldc_out, uint32_t rows,
               size_t cols, size_t kw, bgemm_mode mode, uint32_t init_ham,
               uint32_t bias, int load_acc, int final_pass)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    const svbool_t on = svwhilelt_b32_u64(0, cols);

    if (load_acc) {
        if (rows < TALL_ROWS) {
            svzero_za();
        }
        const uint32_t *row = c_acc;
        for (uint32_t r = 0; r < rows && r < TILE; r++) {
            svld1_hor_za32(0, r, on, row);
            row += ldc_acc;
        }
        for (uint32_t r = 0; r + TILE < rows && r < TILE; r++) {
            svld1_hor_za32(1, r, on, row);
            row += ldc_acc;
        }
        for (uint32_t r = 0; r + 2 * TILE < rows && r < TILE; r++) {
            svld1_hor_za32(2, r, on, row);
            row += ldc_acc;
        }
        for (uint32_t r = 0; r + 3 * TILE < rows && r < TILE; r++) {
            svld1_hor_za32(3, r, on, row);
            row += ldc_acc;
        }
    } else if (mode == BGEMM_HAMMING_U32) {
        za_fill_u32(init_ham);
    } else {
        svzero_za();
    }

#define TALL_LOOP(op)                                                          \
    do {                                                                       \
        size_t q = 0;                                                          \
        for (; q + 4 <= kw; q += 4) {                                          \
            const svuint32x4_t zm = svld1_u32_x4(full, bp + q * TILE);         \
            const svuint32x4_t a0 =                                            \
                svld1_u32_x4(full, ap + (q + 0) * TALL_ROWS);                  \
            const svuint32x4_t a1 =                                            \
                svld1_u32_x4(full, ap + (q + 1) * TALL_ROWS);                  \
            op(0, all, all, svget4(a0, 0), svget4(zm, 0));                     \
            op(1, all, all, svget4(a0, 1), svget4(zm, 0));                     \
            op(2, all, all, svget4(a0, 2), svget4(zm, 0));                     \
            op(3, all, all, svget4(a0, 3), svget4(zm, 0));                     \
            const svuint32x4_t a2 =                                            \
                svld1_u32_x4(full, ap + (q + 2) * TALL_ROWS);                  \
            op(0, all, all, svget4(a1, 0), svget4(zm, 1));                     \
            op(1, all, all, svget4(a1, 1), svget4(zm, 1));                     \
            op(2, all, all, svget4(a1, 2), svget4(zm, 1));                     \
            op(3, all, all, svget4(a1, 3), svget4(zm, 1));                     \
            const svuint32x4_t a3 =                                            \
                svld1_u32_x4(full, ap + (q + 3) * TALL_ROWS);                  \
            op(0, all, all, svget4(a2, 0), svget4(zm, 2));                     \
            op(1, all, all, svget4(a2, 1), svget4(zm, 2));                     \
            op(2, all, all, svget4(a2, 2), svget4(zm, 2));                     \
            op(3, all, all, svget4(a2, 3), svget4(zm, 2));                     \
            op(0, all, all, svget4(a3, 0), svget4(zm, 3));                     \
            op(1, all, all, svget4(a3, 1), svget4(zm, 3));                     \
            op(2, all, all, svget4(a3, 2), svget4(zm, 3));                     \
            op(3, all, all, svget4(a3, 3), svget4(zm, 3));                     \
        }                                                                      \
        for (; q < kw; q++) {                                                  \
            const svuint32_t zm = svld1_u32(all, bp + q * TILE);               \
            const svuint32x4_t a0 = svld1_u32_x4(full, ap + q * TALL_ROWS);    \
            op(0, all, all, svget4(a0, 0), zm);                                \
            op(1, all, all, svget4(a0, 1), zm);                                \
            op(2, all, all, svget4(a0, 2), zm);                                \
            op(3, all, all, svget4(a0, 3), zm);                                \
        }                                                                      \
    } while (0)

    if (mode == BGEMM_HAMMING_U32) {
        TALL_LOOP(svbmops_za32_u32_m);
    } else {
        TALL_LOOP(svbmopa_za32_u32_m);
    }
#undef TALL_LOOP

    if (!final_pass || mode == BGEMM_HAMMING_U32) {
        uint32_t *row = !final_pass ? c_acc : (uint32_t *)c_out;
        const size_t ld = !final_pass ? ldc_acc : ldc_out;
        for (uint32_t r = 0; r < rows && r < TILE; r++) {
            svst1_hor_za32(0, r, on, row);
            row += ld;
        }
        for (uint32_t r = 0; r + TILE < rows && r < TILE; r++) {
            svst1_hor_za32(1, r, on, row);
            row += ld;
        }
        for (uint32_t r = 0; r + 2 * TILE < rows && r < TILE; r++) {
            svst1_hor_za32(2, r, on, row);
            row += ld;
        }
        for (uint32_t r = 0; r + 3 * TILE < rows && r < TILE; r++) {
            svst1_hor_za32(3, r, on, row);
            row += ld;
        }
        return;
    }

    const svuint32_t none = svundef_u32();
    const svuint32_t vbias = svdup_u32(bias);
    if (mode == BGEMM_BIPOLAR_I32) {
        int32_t *row = (int32_t *)c_out;
#define TALL_ST_I32(tile, base_r)                                              \
    for (uint32_t r = 0; r + (base_r) < rows && r < TILE; r++) {               \
        const svuint32_t u = svread_hor_za32_u32_m(none, all, tile, r);        \
        svst1_s32(on, row,                                                     \
                  svreinterpret_s32_u32(                                       \
                      svsub_u32_x(all, svadd_u32_x(all, u, u), vbias)));       \
        row += ldc_out;                                                        \
    }
        TALL_ST_I32(0, 0);
        TALL_ST_I32(1, TILE);
        TALL_ST_I32(2, 2 * TILE);
        TALL_ST_I32(3, 3 * TILE);
#undef TALL_ST_I32
        return;
    }

    float *row = (float *)c_out;
#define TALL_ST_F32(tile, base_r)                                              \
    for (uint32_t r = 0; r + (base_r) < rows && r < TILE; r++) {               \
        const svuint32_t u = svread_hor_za32_u32_m(none, all, tile, r);        \
        svst1_f32(on, row,                                                     \
                  svcvt_f32_s32_x(                                             \
                      all, svreinterpret_s32_u32(svsub_u32_x(                  \
                               all, svadd_u32_x(all, u, u), vbias))));         \
        row += ldc_out;                                                        \
    }
    TALL_ST_F32(0, 0);
    TALL_ST_F32(1, TILE);
    TALL_ST_F32(2, 2 * TILE);
    TALL_ST_F32(3, 3 * TILE);
#undef TALL_ST_F32
}

__arm_locally_streaming __arm_new("za")
static void tall_panel_4x1(const uint32_t *ap, const uint32_t *bp,
                           uint32_t *c_acc, size_t ldc_acc, void *c_out,
                           size_t ldc_out, uint32_t rows, size_t cols,
                           size_t kw, bgemm_mode mode, uint32_t init_ham,
                           uint32_t bias, int load_acc, int final_pass)
{
    tall_block_4x1(ap, bp, c_acc, ldc_acc, c_out, ldc_out, rows, cols, kw, mode,
                   init_ham, bias, load_acc, final_pass);
}

// ============================================================================
// Normal-mode NEON vcnt fast path for ultra-thin m <= 4 or n <= 4
// ============================================================================

static inline void store_one_out(void *out, size_t idx, bgemm_mode mode,
                                 uint32_t k_bits, uint32_t dist)
{
    if (mode == BGEMM_HAMMING_U32) {
        ((uint32_t *)out)[idx] = dist;
    } else {
        const int32_t bip =
            (int32_t)(k_bits - 2u * dist); // exact mod 2^32 for k_bits<=INT32_MAX
        if (mode == BGEMM_BIPOLAR_I32) {
            ((int32_t *)out)[idx] = bip;
        } else {
            ((float *)out)[idx] = (float)bip;
        }
    }
}

static inline uint32_t neon_hamming_pair(const uint32_t *a, const uint32_t *b,
                                         size_t full_words, int has_rem,
                                         uint32_t last_mask)
{
    const uint8_t *ab = (const uint8_t *)a;
    const uint8_t *bb = (const uint8_t *)b;
    const size_t full_bytes = full_words * 4u;
    uint32x4_t total32 = vdupq_n_u32(0);
    size_t off = 0;
    // Flush uint16x8 into uint32x4 every 2048 bytes so uint16 lanes never wrap.
    while (off + 64u <= full_bytes) {
        const size_t chunk_end =
            off + 2048u <= full_bytes ? off + 2048u : full_bytes;
        uint16x8_t acc16 = vdupq_n_u16(0);
        for (; off + 64u <= chunk_end; off += 64u) {
            const uint8x16_t s0 =
                vcntq_u8(veorq_u8(vld1q_u8(ab + off + 0),
                                  vld1q_u8(bb + off + 0)));
            const uint8x16_t s1 =
                vcntq_u8(veorq_u8(vld1q_u8(ab + off + 16),
                                  vld1q_u8(bb + off + 16)));
            const uint8x16_t s2 =
                vcntq_u8(veorq_u8(vld1q_u8(ab + off + 32),
                                  vld1q_u8(bb + off + 32)));
            const uint8x16_t s3 =
                vcntq_u8(veorq_u8(vld1q_u8(ab + off + 48),
                                  vld1q_u8(bb + off + 48)));
            acc16 = vpadalq_u8(acc16,
                               vaddq_u8(vaddq_u8(s0, s1), vaddq_u8(s2, s3)));
        }
        total32 = vpadalq_u16(total32, acc16);
    }
    if (off + 16u <= full_bytes) {
        uint16x8_t acc16 = vdupq_n_u16(0);
        for (; off + 16u <= full_bytes; off += 16u) {
            acc16 = vpadalq_u8(
                acc16, vcntq_u8(veorq_u8(vld1q_u8(ab + off),
                                         vld1q_u8(bb + off))));
        }
        total32 = vpadalq_u16(total32, acc16);
    }
    uint32_t dist = vaddvq_u32(total32);
    for (size_t w = off / 4u; w < full_words; w++) {
        dist += (uint32_t)__builtin_popcount(a[w] ^ b[w]);
    }
    if (has_rem) {
        dist += (uint32_t)__builtin_popcount((a[full_words] ^ b[full_words]) &
                                             last_mask);
    }
    return dist;
}

typedef struct neon_thin_job {
    const uint32_t *a;
    const uint32_t *b;
    void *out;
    size_t m, n, k_words, full_words;
    uint32_t k_bits, last_mask;
    int has_rem;
    bgemm_mode mode;
    uint32_t parts;
    int thin_m;
} neon_thin_job;

static void neon_thin_part(void *ctx, uint32_t idx)
{
    const neon_thin_job *job = ctx;
    const size_t kw = job->k_words;
    const size_t full_words = job->full_words;
    const size_t full_bytes = full_words * 4u;
    const int has_rem = job->has_rem;
    const uint32_t mask = job->last_mask;

    if (job->thin_m) {
        const size_t blks = (job->n + 31u) / 32u;
        const size_t j0 = ((size_t)idx * blks / job->parts) * 32u;
        size_t j1 = ((size_t)(idx + 1u) * blks / job->parts) * 32u;
        if (j1 > job->n) {
            j1 = job->n;
        }
        if (j0 >= j1) {
            return;
        }
        if (job->m == 1u && job->mode == BGEMM_HAMMING_U32) {
            uint32_t *orow = (uint32_t *)job->out;
            const uint32_t *aw = job->a;
            size_t j = j0;
            for (; j + 2u <= j1; j += 2u) {
                orow[j + 0] = neon_hamming_pair(aw, job->b + (j + 0) * kw,
                                                full_words, has_rem, mask);
                orow[j + 1] = neon_hamming_pair(aw, job->b + (j + 1) * kw,
                                                full_words, has_rem, mask);
            }
            if (j < j1) {
                orow[j] = neon_hamming_pair(aw, job->b + j * kw, full_words,
                                            has_rem, mask);
            }
            return;
        }
        if (job->m == 4u && full_bytes >= 32u) {
            const uint8_t *a0 = (const uint8_t *)(job->a + 0 * kw);
            const uint8_t *a1 = (const uint8_t *)(job->a + 1 * kw);
            const uint8_t *a2 = (const uint8_t *)(job->a + 2 * kw);
            const uint8_t *a3 = (const uint8_t *)(job->a + 3 * kw);
            size_t j = j0;
            for (; j + 2 <= j1; j += 2) {
                const uint32_t *bw0 = job->b + (j + 0) * kw;
                const uint32_t *bw1 = job->b + (j + 1) * kw;
                const uint8_t *b0 = (const uint8_t *)bw0;
                const uint8_t *b1 = (const uint8_t *)bw1;
                uint32x4_t t00 = vdupq_n_u32(0), t01 = vdupq_n_u32(0);
                uint32x4_t t10 = vdupq_n_u32(0), t11 = vdupq_n_u32(0);
                uint32x4_t t20 = vdupq_n_u32(0), t21 = vdupq_n_u32(0);
                uint32x4_t t30 = vdupq_n_u32(0), t31 = vdupq_n_u32(0);
                size_t off = 0;
                while (off + 32u <= full_bytes) {
                    const size_t end =
                        off + 2048u <= full_bytes ? off + 2048u : full_bytes;
                    uint16x8_t c00 = vdupq_n_u16(0), c01 = vdupq_n_u16(0);
                    uint16x8_t c10 = vdupq_n_u16(0), c11 = vdupq_n_u16(0);
                    uint16x8_t c20 = vdupq_n_u16(0), c21 = vdupq_n_u16(0);
                    uint16x8_t c30 = vdupq_n_u16(0), c31 = vdupq_n_u16(0);
                    for (; off + 32u <= end; off += 32u) {
                        const uint8x16_t va0l = vld1q_u8(a0 + off);
                        const uint8x16_t va0h = vld1q_u8(a0 + off + 16);
                        const uint8x16_t va1l = vld1q_u8(a1 + off);
                        const uint8x16_t va1h = vld1q_u8(a1 + off + 16);
                        const uint8x16_t va2l = vld1q_u8(a2 + off);
                        const uint8x16_t va2h = vld1q_u8(a2 + off + 16);
                        const uint8x16_t va3l = vld1q_u8(a3 + off);
                        const uint8x16_t va3h = vld1q_u8(a3 + off + 16);
                        const uint8x16_t vb0l = vld1q_u8(b0 + off);
                        const uint8x16_t vb0h = vld1q_u8(b0 + off + 16);
                        const uint8x16_t vb1l = vld1q_u8(b1 + off);
                        const uint8x16_t vb1h = vld1q_u8(b1 + off + 16);
                        c00 = vpadalq_u8(
                            c00, vaddq_u8(vcntq_u8(veorq_u8(va0l, vb0l)),
                                          vcntq_u8(veorq_u8(va0h, vb0h))));
                        c01 = vpadalq_u8(
                            c01, vaddq_u8(vcntq_u8(veorq_u8(va0l, vb1l)),
                                          vcntq_u8(veorq_u8(va0h, vb1h))));
                        c10 = vpadalq_u8(
                            c10, vaddq_u8(vcntq_u8(veorq_u8(va1l, vb0l)),
                                          vcntq_u8(veorq_u8(va1h, vb0h))));
                        c11 = vpadalq_u8(
                            c11, vaddq_u8(vcntq_u8(veorq_u8(va1l, vb1l)),
                                          vcntq_u8(veorq_u8(va1h, vb1h))));
                        c20 = vpadalq_u8(
                            c20, vaddq_u8(vcntq_u8(veorq_u8(va2l, vb0l)),
                                          vcntq_u8(veorq_u8(va2h, vb0h))));
                        c21 = vpadalq_u8(
                            c21, vaddq_u8(vcntq_u8(veorq_u8(va2l, vb1l)),
                                          vcntq_u8(veorq_u8(va2h, vb1h))));
                        c30 = vpadalq_u8(
                            c30, vaddq_u8(vcntq_u8(veorq_u8(va3l, vb0l)),
                                          vcntq_u8(veorq_u8(va3h, vb0h))));
                        c31 = vpadalq_u8(
                            c31, vaddq_u8(vcntq_u8(veorq_u8(va3l, vb1l)),
                                          vcntq_u8(veorq_u8(va3h, vb1h))));
                    }
                    t00 = vpadalq_u16(t00, c00);
                    t01 = vpadalq_u16(t01, c01);
                    t10 = vpadalq_u16(t10, c10);
                    t11 = vpadalq_u16(t11, c11);
                    t20 = vpadalq_u16(t20, c20);
                    t21 = vpadalq_u16(t21, c21);
                    t30 = vpadalq_u16(t30, c30);
                    t31 = vpadalq_u16(t31, c31);
                }
                uint32_t d[4][2] = {
                    {vaddvq_u32(t00), vaddvq_u32(t01)},
                    {vaddvq_u32(t10), vaddvq_u32(t11)},
                    {vaddvq_u32(t20), vaddvq_u32(t21)},
                    {vaddvq_u32(t30), vaddvq_u32(t31)},
                };
                for (size_t w = off / 4u; w < full_words; w++) {
                    for (size_t r = 0; r < 4; r++) {
                        const uint32_t aw = job->a[r * kw + w];
                        d[r][0] += (uint32_t)__builtin_popcount(aw ^ bw0[w]);
                        d[r][1] += (uint32_t)__builtin_popcount(aw ^ bw1[w]);
                    }
                }
                if (has_rem) {
                    for (size_t r = 0; r < 4; r++) {
                        const uint32_t aw = job->a[r * kw + full_words];
                        d[r][0] += (uint32_t)__builtin_popcount(
                            (aw ^ bw0[full_words]) & mask);
                        d[r][1] += (uint32_t)__builtin_popcount(
                            (aw ^ bw1[full_words]) & mask);
                    }
                }
                for (size_t r = 0; r < 4; r++) {
                    store_one_out(job->out, r * job->n + j + 0, job->mode,
                                  job->k_bits, d[r][0]);
                    store_one_out(job->out, r * job->n + j + 1, job->mode,
                                  job->k_bits, d[r][1]);
                }
            }
            for (; j < j1; j++) {
                const uint32_t *bw = job->b + j * kw;
                for (size_t r = 0; r < 4; r++) {
                    const uint32_t d = neon_hamming_pair(
                        job->a + r * kw, bw, full_words, has_rem, mask);
                    store_one_out(job->out, r * job->n + j, job->mode,
                                  job->k_bits, d);
                }
            }
            return;
        }
        for (size_t j = j0; j < j1; j++) {
            const uint32_t *bw = job->b + j * kw;
            for (size_t i = 0; i < job->m; i++) {
                const uint32_t d = neon_hamming_pair(job->a + i * kw, bw,
                                                     full_words, has_rem, mask);
                store_one_out(job->out, i * job->n + j, job->mode, job->k_bits,
                              d);
            }
        }
        return;
    }

    const size_t i0 = ((size_t)idx * job->m / job->parts);
    const size_t i1 = ((size_t)(idx + 1) * job->m / job->parts);
    for (size_t i = i0; i < i1; i++) {
        const uint32_t *aw = job->a + i * kw;
        for (size_t j = 0; j < job->n; j++) {
            const uint32_t d = neon_hamming_pair(aw, job->b + j * kw,
                                                 full_words, has_rem, mask);
            store_one_out(job->out, i * job->n + j, job->mode, job->k_bits, d);
        }
    }
}

// ============================================================================
// SME2 job structure and lock-free pipelines
// ============================================================================

typedef struct bgemm_job {
    size_t m, n, k_bits, k_words;
    uint32_t init_ham, bias, last_mask;
    int has_rem;
    bgemm_mode mode;
    const uint32_t *a, *b;
    void *out;
    uint32_t *c_acc;
    uint32_t *c_acc_parts;
    size_t c_acc_part_elems;
    size_t c_acc_chunk_rows;

    uint32_t parts;
    uint32_t packers;
    uint32_t at_once;
    size_t blocks;
    size_t kc, nc;
    int stream_c;
    int thin_wide_ahead;
    int shared_single;
    int dyn_ahead;
    int huge_multipass;

    uint32_t *packs;
    size_t pack_words;
    uint32_t *a_pass_base;
    size_t a_pass_stride;
    uint32_t *shared_panel;
    size_t panel_words;
    uint32_t *ap_thin;

    bm_sme_barrier bar;
    _Alignas(128) _Atomic size_t panel_ready;
    padded_atomic_size part_done[BM_SME_MAX_THREADS];
    _Alignas(128) _Atomic uint32_t b0_done_cnt;
    _Atomic uint8_t a_state[MAX_DYN_BLOCKS];
    _Atomic uint64_t strip_claim[MAX_DYN_STRIPS];
    padded_atomic_size col_slot_ready[2][2];
    padded_atomic_u32 col_pack_cnt[2][2];
} bgemm_job;

static inline void panel0_slice(size_t nc, uint32_t p, uint32_t total,
                                size_t align, size_t *lo_out, size_t *hi_out)
{
    const size_t nblks = (nc + align - 1u) / align;
    size_t lo = ((size_t)p * nblks / total) * align;
    size_t hi = ((size_t)(p + 1u) * nblks / total) * align;
    if (lo > nc) {
        lo = nc;
    }
    if (hi > nc) {
        hi = nc;
    }
    *lo_out = lo;
    *hi_out = hi;
}

static size_t bgemm_strips(const bgemm_job *job)
{
    return (job->n + job->nc - 1u) / job->nc;
}

static void bgemm_panel_at(const bgemm_job *job, size_t t, size_t strips,
                           size_t *p0, size_t *kc, size_t *jc, size_t *nc)
{
    const size_t pass = t / strips;
    const size_t strip = t - pass * strips;
    *p0 = pass * job->kc;
    *kc = job->k_words - *p0 < job->kc ? job->k_words - *p0 : job->kc;
    *jc = strip * job->nc;
    *nc = job->n - *jc < job->nc ? job->n - *jc : job->nc;
}

static void bgemm_strip(const bgemm_job *job, uint32_t *ap, size_t r0,
                        size_t r1, size_t p0, size_t kc, size_t jc, size_t nc,
                        const uint32_t *panel, const uint32_t *apass,
                        uint32_t *c_acc_base, size_t ldc_acc, size_t c_acc_r0,
                        size_t c_acc_c0)
{
    const size_t kw = job->k_words;
    const int load_acc = p0 > 0;
    const int final_pass = p0 + kc == kw;
    const int mask_last = final_pass && job->has_rem;
    const int stream_c = final_pass && job->stream_c;
    for (size_t i0 = r0; i0 < r1; i0 += SQUARE) {
        const uint32_t rows =
            (uint32_t)(r1 - i0 < SQUARE ? r1 - i0 : SQUARE);
        const uint32_t *block = apass != NULL ? apass + (i0 - r0) * kc : ap;
        if (apass == NULL) {
            pack_u32_za_block(job->a + i0 * kw, kw, rows, p0, kc, SQUARE,
                              mask_last, job->last_mask, ap);
        }
        uint32_t *ca = c_acc_base != NULL
                           ? c_acc_base + (i0 - c_acc_r0) * ldc_acc + c_acc_c0
                           : NULL;
        void *co = (uint32_t *)job->out + i0 * job->n + jc;
        square_panel(block, panel, ca, ldc_acc, co, job->n, rows, nc, kc,
                     job->mode, job->init_ham, job->bias, load_acc, final_pass,
                     stream_c);
    }
}

// Multi-pass fallback for huge m * n > C_ACC_MAX_ELEMS with float32 output.
static void bgemm_rect_multipass(const bgemm_job *job, uint32_t *ap,
                                 uint32_t part, size_t r0, size_t r1,
                                 size_t c0, size_t c1)
{
    const size_t kw = job->k_words;
    const size_t kcmax = job->kc;
    const size_t ncmax = job->nc;
    uint32_t *panel = ap + kcmax * SQUARE;
    uint32_t *c_part = job->c_acc_parts + job->c_acc_part_elems * part;
    const size_t chunk = job->c_acc_chunk_rows;
    for (size_t jc = c0; jc < c1; jc += ncmax) {
        const size_t nc = c1 - jc < ncmax ? c1 - jc : ncmax;
        for (size_t rb = r0; rb < r1; rb += chunk) {
            const size_t rb_end = r1 - rb < chunk ? r1 : rb + chunk;
            for (size_t p0 = 0; p0 < kw; p0 += kcmax) {
                const size_t kc = kw - p0 < kcmax ? kw - p0 : kcmax;
                const int mask_last = (p0 + kc == kw) && job->has_rem;
                pack_u32_za_panel(job->b + jc * kw, kw, nc, p0, kc, SQUARE,
                                  mask_last, job->last_mask, panel);
                bgemm_strip(job, ap, rb, rb_end, p0, kc, jc, nc, panel, NULL,
                            c_part, nc, rb, 0);
            }
        }
    }
}

// Thin-m (m <= 16) serial/fallback path using 1x4 (16x64) wide micro-kernel.
static void bgemm_wide_rect(const bgemm_job *job, uint32_t *ap, size_t c0,
                            size_t c1)
{
    const size_t kw = job->k_words;
    const uint32_t rows = (uint32_t)job->m;
    const size_t kcmax = job->kc;
    const size_t ncmax = job->nc;
    uint32_t *panel = ap + kcmax * TILE;
    if (kw <= kcmax || job->mode != BGEMM_BIPOLAR_F32) {
        for (size_t p0 = 0; p0 < kw; p0 += kcmax) {
            const size_t kc = kw - p0 < kcmax ? kw - p0 : kcmax;
            const int load_acc = p0 > 0;
            const int final_pass = p0 + kc == kw;
            const int mask_last = final_pass && job->has_rem;
            pack_u32_za_block(job->a, kw, rows, p0, kc, TILE, mask_last,
                              job->last_mask, ap);
            for (size_t jc = c0; jc < c1; jc += ncmax) {
                const size_t nc = c1 - jc < ncmax ? c1 - jc : ncmax;
                pack_u32_za_panel(job->b + jc * kw, kw, nc, p0, kc, WIDE_COLS,
                                  mask_last, job->last_mask, panel);
                wide_panel_1x4(ap, panel, (uint32_t *)job->out + jc, job->n,
                               (uint32_t *)job->out + jc, job->n, rows, nc, kc,
                               job->mode, job->init_ham, job->bias, load_acc,
                               final_pass);
            }
        }
        return;
    }
    // Multi-pass float32 thin-m: stack accumulator over bounded column strips.
    uint32_t c_buf[TILE * 256u];
    const size_t strip = ncmax < 256u ? ncmax : 256u;
    for (size_t jc = c0; jc < c1; jc += strip) {
        const size_t nc = c1 - jc < strip ? c1 - jc : strip;
        for (size_t p0 = 0; p0 < kw; p0 += kcmax) {
            const size_t kc = kw - p0 < kcmax ? kw - p0 : kcmax;
            const int final_pass = p0 + kc == kw;
            const int mask_last = final_pass && job->has_rem;
            pack_u32_za_block(job->a, kw, rows, p0, kc, TILE, mask_last,
                              job->last_mask, ap);
            pack_u32_za_panel(job->b + jc * kw, kw, nc, p0, kc, WIDE_COLS,
                              mask_last, job->last_mask, panel);
            wide_panel_1x4(ap, panel, c_buf, nc, (uint32_t *)job->out + jc,
                           job->n, rows, nc, kc, job->mode, job->init_ham,
                           job->bias, p0 > 0, final_pass);
        }
    }
}

// Thin-m (5 <= m <= 16) lock-free pipeline: 2 SME engines + up to 6 NEON B
// packers feeding private 2-slot column ring buffers.
static void bgemm_thin_wide_ahead(bgemm_job *job, uint32_t part)
{
    const size_t n = job->n, kw = job->k_words;
    const size_t kc = job->kc, nc = job->nc;
    const uint32_t hpe = job->packers / 2u;
    const uint32_t eng = part < 2u ? part : (part - 2u) / hpe;
    const size_t first = (size_t)eng * job->blocks / 2u;
    const size_t last = (size_t)(eng + 1u) * job->blocks / 2u;
    const size_t c0 = first * WIDE_COLS;
    const size_t c1 = last * WIDE_COLS < n ? last * WIDE_COLS : n;
    if (c0 >= c1) {
        return;
    }
    const size_t span_c = c1 - c0;
    const size_t estrips = (span_c + nc - 1u) / nc;
    const size_t npasses = (kw + kc - 1u) / kc;
    const size_t total_t = npasses * estrips;
    const size_t panel_words = job->panel_words;
    uint32_t *ring = job->shared_panel + (size_t)eng * 2u * panel_words;

    if (part >= 2u) {
        const uint32_t slice = (part - 2u) % hpe;
        for (size_t t = 0; t < total_t; t++) {
            if (t >= 2u) {
                wait_ge_size(&job->part_done[eng].v, t - 1u);
            }
            const size_t pass = t / estrips;
            const size_t st = t - pass * estrips;
            const size_t p0 = pass * kc;
            const size_t pkc = kw - p0 < kc ? kw - p0 : kc;
            const int mask_last = (p0 + pkc == kw) && job->has_rem;
            const size_t jc = c0 + st * nc;
            const size_t snc = c1 - jc < nc ? c1 - jc : nc;
            const size_t slot = t & 1u;
            size_t lo, hi;
            panel0_slice(snc, slice, hpe, WIDE_COLS, &lo, &hi);
            if (lo < hi) {
                pack_u32_neon_panel(job->b + (jc + lo) * kw, kw, hi - lo, p0,
                                    pkc, WIDE_COLS, mask_last, job->last_mask,
                                    ring + slot * panel_words + lo * pkc);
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

    const uint32_t rows = (uint32_t)job->m;
    uint32_t *ca_base = job->c_acc != NULL ? job->c_acc : (uint32_t *)job->out;
    for (size_t t = 0; t < total_t; t++) {
        const size_t pass = t / estrips;
        const size_t st = t - pass * estrips;
        const size_t p0 = pass * kc;
        const size_t pkc = kw - p0 < kc ? kw - p0 : kc;
        const size_t jc = c0 + st * nc;
        const size_t snc = c1 - jc < nc ? c1 - jc : nc;
        const size_t slot = t & 1u;
        while (atomic_load_explicit(&job->col_slot_ready[eng][slot].v,
                                    memory_order_acquire) <= t) {
            __asm__ volatile("yield");
        }
        const uint32_t *panel = ring + slot * panel_words;
        const uint32_t *ap = job->ap_thin + pass * kc * TILE;
        wide_panel_1x4(ap, panel, ca_base + jc, n, (uint32_t *)job->out + jc, n,
                       rows, snc, pkc, job->mode, job->init_ham, job->bias,
                       pass > 0, p0 + pkc == kw);
        atomic_store_explicit(&job->part_done[eng].v, t + 1u,
                              memory_order_release);
    }
}

// Thin-n (5 <= n <= 16, m > 16) path using 4x1 (64x16) tall micro-kernel.
static void bgemm_tall_rect(const bgemm_job *job, uint32_t *ap, size_t r0,
                            size_t r1)
{
    const size_t kw = job->k_words;
    const size_t kcmax = job->kc;
    uint32_t *bp = ap + kcmax * TALL_ROWS;
    if (kw <= kcmax || job->mode != BGEMM_BIPOLAR_F32) {
        for (size_t p0 = 0; p0 < kw; p0 += kcmax) {
            const size_t kc = kw - p0 < kcmax ? kw - p0 : kcmax;
            const int load_acc = p0 > 0;
            const int final_pass = p0 + kc == kw;
            const int mask_last = final_pass && job->has_rem;
            pack_u32_za_block(job->b, kw, (uint32_t)job->n, p0, kc, TILE,
                              mask_last, job->last_mask, bp);
            for (size_t i0 = r0; i0 < r1; i0 += TALL_ROWS) {
                const uint32_t rows =
                    (uint32_t)(r1 - i0 < TALL_ROWS ? r1 - i0 : TALL_ROWS);
                pack_u32_za_block(job->a + i0 * kw, kw, rows, p0, kc, TALL_ROWS,
                                  mask_last, job->last_mask, ap);
                tall_panel_4x1(ap, bp, (uint32_t *)job->out + i0 * job->n,
                               job->n, (uint32_t *)job->out + i0 * job->n,
                               job->n, rows, job->n, kc, job->mode,
                               job->init_ham, job->bias, load_acc, final_pass);
            }
        }
        return;
    }
    uint32_t c_buf[TALL_ROWS * TILE];
    for (size_t i0 = r0; i0 < r1; i0 += TALL_ROWS) {
        const uint32_t rows =
            (uint32_t)(r1 - i0 < TALL_ROWS ? r1 - i0 : TALL_ROWS);
        for (size_t p0 = 0; p0 < kw; p0 += kcmax) {
            const size_t kc = kw - p0 < kcmax ? kw - p0 : kcmax;
            const int final_pass = p0 + kc == kw;
            const int mask_last = final_pass && job->has_rem;
            pack_u32_za_block(job->b, kw, (uint32_t)job->n, p0, kc, TILE,
                              mask_last, job->last_mask, bp);
            pack_u32_za_block(job->a + i0 * kw, kw, rows, p0, kc, TALL_ROWS,
                              mask_last, job->last_mask, ap);
            tall_panel_4x1(ap, bp, c_buf, TILE,
                           (uint32_t *)job->out + i0 * job->n, job->n, rows,
                           job->n, kc, job->mode, job->init_ham, job->bias,
                           p0 > 0, final_pass);
        }
    }
}

// Single-strip shared-B + dynamic two-ended row claiming across 2 SME engines.
static void bgemm_shared_single(bgemm_job *job, uint32_t *ap, uint32_t part)
{
    const size_t kw = job->k_words;
    const size_t n = job->n;
    const int mask_last = job->has_rem;
    size_t lo, hi;
    panel0_slice(n, part, job->parts, SQUARE, &lo, &hi);
    if (lo < hi) {
        pack_u32_za_panel(job->b + lo * kw, kw, hi - lo, 0, kw, SQUARE,
                          mask_last, job->last_mask,
                          job->shared_panel + lo * kw);
    }
    bm_sme_barrier_wait(&job->bar);
    size_t b = 0;
    while (part == 0 ? claim_lo(&job->strip_claim[0], &b)
                     : claim_hi(&job->strip_claim[0], &b)) {
        const size_t i0 = b * SQUARE;
        const uint32_t rows =
            (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
        pack_u32_za_block(job->a + i0 * kw, kw, rows, 0, kw, SQUARE, mask_last,
                          job->last_mask, ap);
        square_panel(ap, job->shared_panel, (uint32_t *)job->out + i0 * n, n,
                     (uint32_t *)job->out + i0 * n, n, rows, n, kw, job->mode,
                     job->init_ham, job->bias, 0, 1, job->stream_c);
    }
}

static inline int b0_done(const bgemm_job *job)
{
    return atomic_load_explicit(&job->b0_done_cnt, memory_order_acquire) >=
           job->packers;
}

static inline void pack_a_neon_claim(bgemm_job *job, size_t b, uint32_t *sapass)
{
    if (!try_claim_a(job->a_state, b)) {
        return;
    }
    const size_t i0 = b * SQUARE;
    const uint32_t rows =
        (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
    pack_u32_neon_block(job->a + i0 * job->k_words, job->k_words, rows, 0,
                        job->k_words, SQUARE, job->has_rem, job->last_mask,
                        sapass + b * SQUARE * job->k_words);
    atomic_store_explicit(&job->a_state[b], 2, memory_order_release);
}

static inline void pack_a_sme_claim(bgemm_job *job, size_t b, uint32_t *sapass)
{
    if (!try_claim_a(job->a_state, b)) {
        return;
    }
    const size_t i0 = b * SQUARE;
    const uint32_t rows =
        (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
    pack_u32_za_block(job->a + i0 * job->k_words, job->k_words, rows, 0,
                      job->k_words, SQUARE, job->has_rem, job->last_mask,
                      sapass + b * SQUARE * job->k_words);
    atomic_store_explicit(&job->a_state[b], 2, memory_order_release);
}

// Single-pass two-engine lock-free 2-slot B ring buffer + dynamic A claiming.
static void bgemm_panels_ahead_dyn(bgemm_job *job, uint32_t part, size_t strips)
{
    const size_t n = job->n, kw = job->k_words;
    const size_t panel_words = job->panel_words;
    uint32_t *sapass = job->a_pass_base;

    if (part == 2u) {
        for (size_t t = 0; t < strips; t++) {
            if (t >= 2u) {
                wait_ge_size(&job->part_done[0].v, t - 1u);
                wait_ge_size(&job->part_done[1].v, t - 1u);
            }
            size_t p0, pkc, jc, nc;
            bgemm_panel_at(job, t, strips, &p0, &pkc, &jc, &nc);
            if (t == 0) {
                size_t lo, hi;
                panel0_slice(nc, 0, job->packers, SQUARE, &lo, &hi);
                if (lo < hi) {
                    pack_u32_neon_panel(job->b + (jc + lo) * kw, kw, hi - lo, 0,
                                        kw, SQUARE, job->has_rem,
                                        job->last_mask,
                                        job->shared_panel + lo * kw);
                }
                atomic_fetch_add_explicit(&job->b0_done_cnt, 1,
                                          memory_order_release);
                atomic_store_explicit(&job->panel_ready, 1,
                                      memory_order_release);
            } else {
                pack_u32_neon_panel(job->b + jc * kw, kw, nc, 0, kw, SQUARE,
                                    job->has_rem, job->last_mask,
                                    job->shared_panel +
                                        (t & 1u) * panel_words);
                atomic_store_explicit(&job->panel_ready, t + 1u,
                                      memory_order_release);
            }
        }
        return;
    }

    if (part >= 3u) {
        size_t p0, pkc, jc, nc;
        bgemm_panel_at(job, 0, strips, &p0, &pkc, &jc, &nc);
        size_t lo, hi;
        panel0_slice(nc, part - 2u, job->packers, SQUARE, &lo, &hi);
        if (lo < hi) {
            pack_u32_neon_panel(job->b + (jc + lo) * kw, kw, hi - lo, 0, kw,
                                SQUARE, job->has_rem, job->last_mask,
                                job->shared_panel + lo * kw);
        }
        atomic_fetch_add_explicit(&job->b0_done_cnt, 1, memory_order_release);
        if (part == 3u && job->packers >= 3u) {
            for (size_t idx = job->blocks; idx > 0; idx--) {
                pack_a_neon_claim(job, idx - 1u, sapass);
            }
        } else if (part == 4u) {
            for (size_t b = 0; b < job->blocks; b++) {
                pack_a_neon_claim(job, b, sapass);
            }
        } else {
            size_t b_lo = 0, b_hi = job->blocks;
            while (b_lo < b_hi) {
                pack_a_neon_claim(job, b_lo++, sapass);
                if (b_lo < b_hi) {
                    pack_a_neon_claim(job, --b_hi, sapass);
                }
            }
        }
        return;
    }

    if (part == 0) {
        for (size_t b = 0; b < job->blocks && !b0_done(job); b++) {
            pack_a_sme_claim(job, b, sapass);
        }
    } else {
        for (size_t idx = job->blocks; idx > 0 && !b0_done(job); idx--) {
            pack_a_sme_claim(job, idx - 1u, sapass);
        }
    }
    while (!b0_done(job)) {
        __asm__ volatile("yield");
    }

    for (size_t t = 0; t < strips; t++) {
        if (t > 0) {
            while (atomic_load_explicit(&job->panel_ready,
                                        memory_order_acquire) <= t) {
                __asm__ volatile("yield");
            }
        }
        size_t p0, pkc, jc, nc;
        bgemm_panel_at(job, t, strips, &p0, &pkc, &jc, &nc);
        const uint32_t *panel = job->shared_panel + (t & 1u) * panel_words;
        size_t b = 0;
        while (part == 0 ? claim_lo(&job->strip_claim[t], &b)
                         : claim_hi(&job->strip_claim[t], &b)) {
            const size_t i0 = b * SQUARE;
            const uint32_t rows =
                (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
            if (atomic_load_explicit(&job->a_state[b], memory_order_acquire) !=
                2) {
                if (try_claim_a(job->a_state, b)) {
                    pack_u32_za_block(job->a + i0 * kw, kw, rows, 0, kw, SQUARE,
                                      job->has_rem, job->last_mask,
                                      sapass + b * SQUARE * kw);
                    atomic_store_explicit(&job->a_state[b], 2,
                                          memory_order_release);
                } else {
                    while (atomic_load_explicit(&job->a_state[b],
                                                memory_order_acquire) != 2) {
                        __asm__ volatile("yield");
                    }
                }
            }
            void *co = (uint32_t *)job->out + i0 * n + jc;
            square_panel(sapass + b * SQUARE * kw, panel, (uint32_t *)co, n, co,
                         n, rows, nc, kw, job->mode, job->init_ham, job->bias,
                         0, 1, job->stream_c);
        }
        atomic_store_explicit(&job->part_done[part].v, t + 1u,
                              memory_order_release);
    }
}

// Multi-pass or huge-M lock-free 2-slot B ring buffer pack-ahead.
static void bgemm_panels_ahead(bgemm_job *job, uint32_t *ap, uint32_t part,
                               size_t r0, size_t r1)
{
    const size_t kw = job->k_words;
    const size_t strips = bgemm_strips(job);
    const size_t panels = ((kw + job->kc - 1u) / job->kc) * strips;
    const size_t panel_words = job->panel_words;

    if (part >= job->parts) {
        if (part != job->parts) {
            return;
        }
        for (size_t t = 0; t < panels; t++) {
            if (t >= 2u) {
                for (uint32_t p = 0; p < job->parts; p++) {
                    wait_ge_size(&job->part_done[p].v, t - 1u);
                }
            }
            size_t p0, kc, jc, nc;
            bgemm_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
            const int mask_last = (p0 + kc == kw) && job->has_rem;
            pack_u32_neon_panel(job->b + jc * kw, kw, nc, p0, kc, SQUARE,
                                mask_last, job->last_mask,
                                job->shared_panel + (t & 1u) * panel_words);
            atomic_store_explicit(&job->panel_ready, t + 1u,
                                  memory_order_release);
        }
        return;
    }

    uint32_t *apass = job->a_pass_base != NULL
                          ? job->a_pass_base + job->a_pass_stride * part
                          : NULL;
    uint32_t *ca_base = job->c_acc != NULL ? job->c_acc : (uint32_t *)job->out;
    size_t packed = SIZE_MAX;
    for (size_t t = 0; t < panels; t++) {
        size_t p0, kc, jc, nc;
        bgemm_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
        const int mask_last = (p0 + kc == kw) && job->has_rem;
        if (apass != NULL && packed != p0) {
            pack_u32_za_panel(job->a + r0 * kw, kw, r1 - r0, p0, kc, SQUARE,
                              mask_last, job->last_mask, apass);
            packed = p0;
        }
        while (atomic_load_explicit(&job->panel_ready, memory_order_acquire) <=
               t) {
            __asm__ volatile("yield");
        }
        const uint32_t *panel = job->shared_panel + (t & 1u) * panel_words;
        bgemm_strip(job, ap, r0, r1, p0, kc, jc, nc, panel, apass, ca_base,
                    job->n, 0, jc);
        atomic_store_explicit(&job->part_done[part].v, t + 1u,
                              memory_order_release);
    }
}

// General barrier-free fallback / non-2T / busy-pool path for square 2x2.
static void bgemm_rect(const bgemm_job *job, uint32_t *ap, uint32_t part,
                       size_t r0, size_t r1, size_t c0, size_t c1)
{
    if (r0 >= r1 || c0 >= c1) {
        return;
    }
    if (job->huge_multipass) {
        bgemm_rect_multipass(job, ap, part, r0, r1, c0, c1);
        return;
    }
    const size_t kw = job->k_words;
    const size_t kcmax = job->kc;
    const size_t ncmax = job->nc;
    uint32_t *panel = ap + kcmax * SQUARE;
    uint32_t *apass = job->a_pass_base != NULL && !job->dyn_ahead
                          ? job->a_pass_base + job->a_pass_stride * part
                          : NULL;
    uint32_t *ca_base = job->c_acc != NULL ? job->c_acc : (uint32_t *)job->out;
    for (size_t p0 = 0; p0 < kw; p0 += kcmax) {
        const size_t kc = kw - p0 < kcmax ? kw - p0 : kcmax;
        const int mask_last = (p0 + kc == kw) && job->has_rem;
        if (apass != NULL) {
            pack_u32_za_panel(job->a + r0 * kw, kw, r1 - r0, p0, kc, SQUARE,
                              mask_last, job->last_mask, apass);
        }
        for (size_t jc = c0; jc < c1; jc += ncmax) {
            const size_t nc = c1 - jc < ncmax ? c1 - jc : ncmax;
            pack_u32_za_panel(job->b + jc * kw, kw, nc, p0, kc, SQUARE,
                              mask_last, job->last_mask, panel);
            bgemm_strip(job, ap, r0, r1, p0, kc, jc, nc, panel, apass, ca_base,
                        job->n, 0, jc);
        }
    }
}

static void bgemm_part(void *ctx, uint32_t index)
{
    bgemm_job *job = ctx;
    if (job->m <= TILE) {
        if (job->thin_wide_ahead && job->at_once == job->parts + job->packers) {
            bgemm_thin_wide_ahead(job, index);
            return;
        }
        if (index >= job->parts) {
            return;
        }
        const size_t first = (size_t)index * job->blocks / job->parts;
        const size_t last = (size_t)(index + 1u) * job->blocks / job->parts;
        const size_t c0 = first * WIDE_COLS;
        const size_t c1 =
            last * WIDE_COLS < job->n ? last * WIDE_COLS : job->n;
        if (c0 < c1) {
            bgemm_wide_rect(job, job->packs + job->pack_words * index, c0, c1);
        }
        return;
    }
    if (job->n <= TILE) {
        if (index >= job->parts) {
            return;
        }
        const size_t first = (size_t)index * job->blocks / job->parts;
        const size_t last = (size_t)(index + 1u) * job->blocks / job->parts;
        const size_t r0 = first * TALL_ROWS;
        const size_t r1 =
            last * TALL_ROWS < job->m ? last * TALL_ROWS : job->m;
        if (r0 < r1) {
            bgemm_tall_rect(job, job->packs + job->pack_words * index, r0, r1);
        }
        return;
    }

    uint32_t *ap =
        index < job->parts ? job->packs + job->pack_words * index : NULL;
    if (job->shared_single && job->at_once == job->parts) {
        bgemm_shared_single(job, ap, index);
        return;
    }
    if (job->packers != 0 && job->at_once == job->parts + job->packers) {
        if (job->dyn_ahead) {
            bgemm_panels_ahead_dyn(job, index, bgemm_strips(job));
            return;
        }
        const size_t first =
            index < job->parts ? (size_t)index * job->blocks / job->parts : 0;
        const size_t last = index < job->parts
                                ? (size_t)(index + 1u) * job->blocks / job->parts
                                : 0;
        const size_t r0 = first * SQUARE;
        const size_t r1 = last * SQUARE < job->m ? last * SQUARE : job->m;
        bgemm_panels_ahead(job, ap, index, r0, r1);
        return;
    }
    if (index >= job->parts) {
        return;
    }
    const size_t first = (size_t)index * job->blocks / job->parts;
    const size_t last = (size_t)(index + 1u) * job->blocks / job->parts;
    const size_t r0 = first * SQUARE;
    const size_t r1 = last * SQUARE < job->m ? last * SQUARE : job->m;
    bgemm_rect(job, ap, index, r0, r1, 0, job->n);
}

uint32_t bm_sme_bgemm_default_threads(size_t m, size_t n, size_t k_bits)
{
    if (m == 0 || n == 0 || k_bits == 0) {
        return 1;
    }
    const size_t k_words = (k_bits + 31u) / 32u;
    const double ops = 2.0 * (double)m * (double)n * (double)k_bits;
    if (m <= NEON_THIN_MAX || n <= NEON_THIN_MAX) {
        const double bytes =
            ((double)m * (double)k_words + (double)n * (double)k_words +
             (double)m * (double)n) *
            4.0;
        const uint32_t pcores = perf_core_count();
        if (bytes >= (double)(256u << 10)) {
            return pcores;
        }
        if (bytes >= (double)(64u << 10)) {
            return pcores < 4u ? pcores : 4u;
        }
        return 1;
    }
    if ((m <= TILE || n <= TILE) && ops >= 32.0e6) {
        return 2;
    }
    if (ops < 150.0e6) {
        return 1;
    }
    return 2;
}

static bm_status bgemm_run(const uint32_t *a, const uint32_t *b, void *out,
                           size_t m, size_t n, size_t k_bits, bgemm_mode mode,
                           uint32_t threads)
{
    if (a == NULL || b == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    if (m == 0 || n == 0 || k_bits == 0 || k_bits > (size_t)INT32_MAX ||
        threads > BM_SME_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (m > SIZE_MAX - WIDE_COLS || n > SIZE_MAX - WIDE_COLS) {
        return BM_ERR_ARG;
    }
    const size_t k_words = (k_bits + 31u) / 32u;
    if (m > SIZE_MAX / sizeof(uint32_t) / n ||
        m > SIZE_MAX / sizeof(uint32_t) / k_words ||
        n > SIZE_MAX / sizeof(uint32_t) / k_words) {
        return BM_ERR_ARG;
    }
    if (!bm_sme_bi32_present()) {
        return BM_ERR_UNSUPPORTED;
    }
    if (threads == 0) {
        threads = bm_sme_bgemm_default_threads(m, n, k_bits);
    }

    const uint32_t rem_bits = (uint32_t)(k_bits & 31u);
    const int has_rem = rem_bits != 0;
    const uint32_t last_mask = has_rem ? ((1u << rem_bits) - 1u) : 0xffffffffu;

    // Path 1: Normal-mode multi-threaded NEON vcnt for ultra-thin m or n <= 4.
    if (m <= NEON_THIN_MAX || n <= NEON_THIN_MAX) {
        const int thin_m = m <= NEON_THIN_MAX;
        const size_t span = thin_m ? (n + 31u) / 32u : m;
        uint32_t parts = threads < span ? threads : (uint32_t)span;
        if (parts < 1u) {
            parts = 1u;
        }
        neon_thin_job njob = {
            .a = a,
            .b = b,
            .out = out,
            .m = m,
            .n = n,
            .k_words = k_words,
            .full_words = k_bits / 32u,
            .k_bits = (uint32_t)k_bits,
            .last_mask = last_mask,
            .has_rem = has_rem,
            .mode = mode,
            .parts = parts,
            .thin_m = thin_m,
        };
        if (parts == 1u) {
            neon_thin_part(&njob, 0);
        } else {
            bm_sme_pool_run(neon_thin_part, &njob, parts);
        }
        return BM_OK;
    }

    // Choose outer k pass depth (single-pass up to 65536 bits = 2048 words).
    size_t kc = k_words;
    if (k_words > KCMAX) {
        const size_t passes = (k_words + KCMAX - 1u) / KCMAX;
        kc = (k_words + passes - 1u) / passes;
        kc = (kc + 3u) & ~(size_t)3u;
        if (kc > k_words) {
            kc = k_words;
        }
    }

    const double ops = 2.0 * (double)m * (double)n * (double)k_bits;
    const double b_bytes = (double)n * (double)k_words * 4.0;
    const double c_bytes = (double)m * (double)n * 4.0;
    const int stream_c = c_bytes >= (double)STREAM_C_BYTES;

    bgemm_job job = {
        .m = m,
        .n = n,
        .k_bits = k_bits,
        .k_words = k_words,
        .init_ham = (uint32_t)(32ull * (uint64_t)k_words),
        .bias = (uint32_t)(64ull * (uint64_t)k_words - (uint64_t)k_bits),
        .last_mask = last_mask,
        .has_rem = has_rem,
        .mode = mode,
        .a = a,
        .b = b,
        .out = out,
        .kc = kc,
        .stream_c = stream_c,
    };

    // Path 2: Thin-m (5 <= m <= 16) using 1x4 (16x64) wide micro-kernel.
    if (m <= TILE) {
        const size_t blocks = (n + WIDE_COLS - 1u) / WIDE_COLS;
        job.blocks = blocks;
        job.parts = threads < blocks ? threads : (uint32_t)blocks;
        const size_t strip_budget =
            b_bytes <= (double)BIG_B_BYTES ? PANEL_WORDS : BIG_PANEL_WORDS;
        size_t nc = (strip_budget / kc) & ~(size_t)(WIDE_COLS - 1u);
        if (nc < WIDE_COLS) {
            nc = WIDE_COLS;
        }
        if (nc > n) {
            nc = n;
        }
        job.nc = nc;

        const uint32_t pcores = perf_core_count();
        if (job.parts == 2u && n >= THIN_WIDE_MIN_COLS &&
            b_bytes >= (double)AHEAD_MIN_B_BYTES && pcores >= 6u &&
            blocks >= 4u) {
            const uint32_t room = BM_SME_MAX_THREADS > 2u
                                      ? BM_SME_MAX_THREADS - 2u
                                      : 0u;
            uint32_t hpe = (pcores >= 8u && room >= 6u) ? 3u : 2u;
            if (2u * hpe > room) {
                hpe = room / 2u;
            }
            const size_t half_cols = ((blocks + 1u) / 2u) * WIDE_COLS;
            const size_t eng_cols = half_cols < n ? half_cols : n;
            size_t estrips =
                (size_t)(((double)eng_cols * (double)kc * 4.0 +
                          (double)THIN_WIDE_STRIP_BYTES - 1.0) /
                         (double)THIN_WIDE_STRIP_BYTES);
            if (estrips < 2u) {
                estrips = 2u;
            }
            size_t wnc = (eng_cols + estrips - 1u) / estrips;
            wnc = (wnc + WIDE_COLS - 1u) / WIDE_COLS * WIDE_COLS;
            if (wnc < WIDE_COLS) {
                wnc = WIDE_COLS;
            }
            if (wnc > eng_cols) {
                wnc = eng_cols;
            }
            if (hpe > 0u && wnc >= WIDE_COLS) {
                job.thin_wide_ahead = 1;
                job.nc = wnc;
                job.packers = 2u * hpe;
            }
        }

        const size_t panel_cols =
            (job.nc + WIDE_COLS - 1u) / WIDE_COLS * WIDE_COLS;
        job.panel_words = kc * panel_cols;
        job.pack_words = kc * TILE + job.panel_words;
        const size_t npasses = (k_words + kc - 1u) / kc;
        const size_t ap_thin_words =
            job.thin_wide_ahead ? npasses * kc * TILE : 0u;
        const size_t shared_words =
            job.thin_wide_ahead ? job.panel_words * 4u : 0u;
        const size_t total_words =
            job.pack_words * job.parts + ap_thin_words + shared_words;

        uint32_t *c_acc_alloc = NULL;
        if (job.thin_wide_ahead && mode == BGEMM_BIPOLAR_F32 &&
            k_words > kc) {
            c_acc_alloc = malloc(m * n * sizeof(uint32_t));
            if (c_acc_alloc == NULL) {
                return BM_ERR_MEMORY;
            }
            job.c_acc = c_acc_alloc;
        }
        scratch_lease lease = scratch_acquire(total_words * sizeof(uint32_t));
        if (lease.ptr == NULL) {
            free(c_acc_alloc);
            return BM_ERR_MEMORY;
        }
        job.packs = (uint32_t *)lease.ptr;
        job.ap_thin =
            ap_thin_words != 0 ? job.packs + job.pack_words * job.parts : NULL;
        job.shared_panel =
            shared_words != 0
                ? job.packs + job.pack_words * job.parts + ap_thin_words
                : NULL;
        if (job.thin_wide_ahead) {
            for (size_t pass = 0; pass < npasses; pass++) {
                const size_t p0 = pass * kc;
                const size_t pkc = k_words - p0 < kc ? k_words - p0 : kc;
                const int mask_last = (p0 + pkc == k_words) && has_rem;
                pack_u32_za_block(a, k_words, (uint32_t)m, p0, pkc, TILE,
                                  mask_last, last_mask,
                                  job.ap_thin + pass * kc * TILE);
            }
            for (uint32_t e = 0; e < 2u; e++) {
                atomic_init(&job.part_done[e].v, 0);
                for (uint32_t s = 0; s < 2u; s++) {
                    atomic_init(&job.col_slot_ready[e][s].v, 0);
                    atomic_init(&job.col_pack_cnt[e][s].v, 0);
                }
            }
        }
        const uint32_t live = job.parts + job.packers;
        if (live == 1u) {
            job.at_once = 1u;
            bgemm_part(&job, 0);
        } else {
            bm_sme_pool_run_report(bgemm_part, &job, live, &job.at_once);
        }
        scratch_release(&lease);
        free(c_acc_alloc);
        return BM_OK;
    }

    // Path 3: Thin-n (5 <= n <= 16, m > 16) using 4x1 (64x16) tall kernel.
    if (n <= TILE) {
        const size_t blocks = (m + TALL_ROWS - 1u) / TALL_ROWS;
        job.blocks = blocks;
        job.parts = threads < blocks ? threads : (uint32_t)blocks;
        job.pack_words = kc * (TALL_ROWS + TILE);
        scratch_lease lease =
            scratch_acquire(job.pack_words * job.parts * sizeof(uint32_t));
        if (lease.ptr == NULL) {
            return BM_ERR_MEMORY;
        }
        job.packs = (uint32_t *)lease.ptr;
        if (job.parts == 1u) {
            job.at_once = 1u;
            bgemm_part(&job, 0);
        } else {
            bm_sme_pool_run_report(bgemm_part, &job, job.parts, &job.at_once);
        }
        scratch_release(&lease);
        return BM_OK;
    }

    // Path 4: Core 2 x 2 (32 x 32) square SME2 pipelines.
    const size_t blocks = (m + SQUARE - 1u) / SQUARE;
    job.blocks = blocks;
    job.parts = threads < blocks ? threads : (uint32_t)blocks;

    const int huge_multipass = mode == BGEMM_BIPOLAR_F32 && k_words > kc &&
                               (double)m * (double)n > (double)C_ACC_MAX_ELEMS;
    job.huge_multipass = huge_multipass;

    const double panel_budget = b_bytes <= (double)BIG_B_BYTES
                                    ? (double)PANEL_WORDS
                                    : (double)BIG_PANEL_WORDS;
    size_t strips = (size_t)(((double)n * (double)kc + panel_budget - 1.0) /
                             panel_budget);
    if (strips < 1u) {
        strips = 1u;
    }
    job.nc = (n + strips - 1u) / strips;
    if (job.nc < n) {
        job.nc = (job.nc + SQUARE - 1u) / SQUARE * SQUARE;
        if (job.nc > n) {
            job.nc = n;
        }
    }
    if (job.nc < SQUARE) {
        job.nc = n < SQUARE ? n : SQUARE;
    }
    const size_t nstrips = bgemm_strips(&job);

    // Choose pipeline strategy for 2-engine runs.
    if (!huge_multipass && job.parts == 2u && k_words <= kc && nstrips == 1u) {
        job.shared_single = 1;
    } else if (!huge_multipass && job.parts == 2u && nstrips >= 2u &&
               n >= AHEAD_MIN_COLS && b_bytes >= (double)AHEAD_MIN_B_BYTES &&
               ops >= AHEAD_MIN_OPS && job.parts < BM_SME_MAX_THREADS) {
        job.packers = 1u;
    }

    const size_t panel_cols = (job.nc + SQUARE - 1u) / SQUARE * SQUARE;
    job.panel_words = kc * panel_cols;
    job.pack_words = kc * SQUARE + job.panel_words;

    size_t pass_words = 0;
    if (!huge_multipass && !job.shared_single && nstrips > 1u) {
        const size_t row_blocks = (blocks + job.parts - 1u) / job.parts;
        const size_t pw = row_blocks * SQUARE * kc;
        if (pw * sizeof(uint32_t) <= A_PASS_BYTES) {
            pass_words = pw;
        }
    }

    if (job.packers == 1u && k_words <= kc && pass_words != 0 &&
        nstrips <= MAX_DYN_STRIPS && blocks <= MAX_DYN_BLOCKS) {
        job.dyn_ahead = 1;
        const uint32_t pcores = perf_core_count();
        const uint32_t room = BM_SME_MAX_THREADS > job.parts + 1u
                                  ? BM_SME_MAX_THREADS - job.parts - 1u
                                  : 0u;
        uint32_t burst = pcores > 3u ? pcores - 3u : 0u;
        if (burst > MAX_BURST_HELPERS) {
            burst = MAX_BURST_HELPERS;
        }
        if (burst > room) {
            burst = room;
        }
        job.packers = 1u + burst;
    }

    const size_t apass_total =
        job.dyn_ahead ? blocks * SQUARE * kc : pass_words * job.parts;
    const size_t shared_words =
        job.shared_single ? job.panel_words
                          : (job.packers != 0 ? job.panel_words * 2u : 0u);
    const size_t total_words =
        job.pack_words * job.parts + apass_total + shared_words;

    uint32_t *c_acc_alloc = NULL;
    if (mode == BGEMM_BIPOLAR_F32 && k_words > kc) {
        if (!huge_multipass) {
            c_acc_alloc = malloc(m * n * sizeof(uint32_t));
            if (c_acc_alloc == NULL) {
                return BM_ERR_MEMORY;
            }
            job.c_acc = c_acc_alloc;
        } else {
            const size_t nc_alloc = job.nc > 0 ? job.nc : 1u;
            size_t chunk_rows = (C_ACC_PART_ELEMS / nc_alloc) & ~(size_t)31u;
            if (chunk_rows < SQUARE) {
                chunk_rows = SQUARE;
            }
            if (chunk_rows > m) {
                chunk_rows = m;
            }
            job.c_acc_chunk_rows = chunk_rows;
            job.c_acc_part_elems = chunk_rows * nc_alloc;
            job.c_acc_parts =
                malloc(job.c_acc_part_elems * job.parts * sizeof(uint32_t));
            if (job.c_acc_parts == NULL) {
                return BM_ERR_MEMORY;
            }
        }
    }

    scratch_lease lease = scratch_acquire(total_words * sizeof(uint32_t));
    if (lease.ptr == NULL) {
        free(c_acc_alloc);
        free(job.c_acc_parts);
        return BM_ERR_MEMORY;
    }
    job.packs = (uint32_t *)lease.ptr;
    job.a_pass_base =
        apass_total != 0 ? job.packs + job.pack_words * job.parts : NULL;
    job.a_pass_stride = pass_words;
    job.shared_panel =
        shared_words != 0
            ? job.packs + job.pack_words * job.parts + apass_total
            : NULL;

    atomic_init(&job.panel_ready, 0);
    atomic_init(&job.b0_done_cnt, 0);
    for (uint32_t i = 0; i < job.parts; i++) {
        atomic_init(&job.part_done[i].v, 0);
    }
    for (size_t b_idx = 0; b_idx < blocks && b_idx < MAX_DYN_BLOCKS; b_idx++) {
        atomic_init(&job.a_state[b_idx], 0);
    }
    for (size_t s = 0; s < nstrips && s < MAX_DYN_STRIPS; s++) {
        atomic_init(&job.strip_claim[s], (uint64_t)blocks << 32);
    }
    const uint32_t live = job.parts + job.packers;
    bm_sme_barrier_init(&job.bar, live);
    if (live == 1u) {
        job.at_once = 1u;
        bgemm_part(&job, 0);
    } else {
        bm_sme_pool_run_report(bgemm_part, &job, live, &job.at_once);
    }

    scratch_release(&lease);
    free(c_acc_alloc);
    free(job.c_acc_parts);
    return BM_OK;
}

bm_status bm_sme_bgemm_bipolar(const uint32_t *a, const uint32_t *b, int32_t *c,
                               size_t m, size_t n, size_t k_bits,
                               uint32_t threads)
{
    return bgemm_run(a, b, c, m, n, k_bits, BGEMM_BIPOLAR_I32, threads);
}

bm_status bm_sme_bgemm_f32(const uint32_t *a, const uint32_t *b, float *c,
                           size_t m, size_t n, size_t k_bits, uint32_t threads)
{
    return bgemm_run(a, b, c, m, n, k_bits, BGEMM_BIPOLAR_F32, threads);
}

bm_status bm_sme_hamming(const uint32_t *a, const uint32_t *b, uint32_t *out,
                         size_t m, size_t n, size_t k_bits, uint32_t threads)
{
    return bgemm_run(a, b, out, m, n, k_bits, BGEMM_HAMMING_U32, threads);
}

// ============================================================================
// Fused SME2 1-bit BMOPA / BMOPS Top-K Binary Vector Retrieval
// Zero O(M * N) distance matrix materialization; exact canonical (dist, idx)
// ascending order (equivalently descending bipolar dot product, ascending idx).
// ============================================================================

#include <pthread/qos.h>

#define TOPK_RING_SLOTS 32u
#define TOPK_TILE_COLS 256u
#define TOPK_PAD_STRIDE 288u
#define TOPK_L1_COLS 1024u
#define TOPK_L1_STRIDE 1056u
#define TOPK_B_SLOTS 4u
#define TOPK_MAX_CONS 4u
#define TOPK_U16_MAX_KW 2047u
#define TOPK_MP_STRIP 256u
#define TOPK_A_BATCH_BYTES (8u << 20)
#define TOPK_RING_BATCH 4u
#define TOPK_V7_MAX_KW 256u

static inline size_t topk_align128(size_t bytes)
{
    return (bytes + 127u) & ~(size_t)127u;
}

static int topk_ranges_overlap(const void *p1, size_t n1, const void *p2,
                               size_t n2)
{
    const uintptr_t a = (uintptr_t)p1;
    const uintptr_t b = (uintptr_t)p2;
    if (a == b) {
        return n1 > 0 && n2 > 0;
    }
    if (a < b) {
        return (b - a) < n1;
    }
    return (a - b) < n2;
}

#if defined(__has_feature) && __has_feature(thread_sanitizer)
static inline void topk_wait_ge_u64(_Atomic uint64_t *addr, uint64_t want)
{
    while (atomic_load_explicit(addr, memory_order_acquire) < want) {
        sched_yield();
    }
}
#endif

typedef struct {
    _Alignas(128) _Atomic uint64_t v;
} padded_atomic_u64;

typedef struct topk_state {
    uint64_t *buf;
    uint32_t k;
    uint32_t cnt;
    uint32_t thresh_dist;
} topk_state;

static inline void heap4_sift_down(uint64_t *h, uint32_t n, uint32_t i,
                                   uint64_t v)
{
    for (;;) {
        const uint32_t c = (i << 2) + 1u;
        if (c >= n) {
            break;
        }
        uint32_t best = c;
        uint64_t bv = h[c];
        const uint32_t end = c + 4u < n ? c + 4u : n;
        for (uint32_t j = c + 1u; j < end; j++) {
            if (h[j] > bv) {
                bv = h[j];
                best = j;
            }
        }
        if (v >= bv) {
            break;
        }
        h[i] = bv;
        i = best;
    }
    h[i] = v;
}

static inline void heap4_build(uint64_t *h, uint32_t k)
{
    if (k < 2u) {
        return;
    }
    for (uint32_t i = (k - 2u) >> 2;; i--) {
        heap4_sift_down(h, k, i, h[i]);
        if (i == 0u) {
            break;
        }
    }
}

static inline void heap4_push_key(topk_state *st, uint64_t key)
{
    if (__builtin_expect(st->k == 1u, 0)) {
        if (st->cnt == 0u || key < st->buf[0]) {
            st->buf[0] = key;
            st->cnt = 1u;
            st->thresh_dist = (uint32_t)(key >> 32);
        }
        return;
    }
    if (__builtin_expect(st->cnt < st->k, 0)) {
        st->buf[st->cnt++] = key;
        if (st->cnt == st->k) {
            heap4_build(st->buf, st->k);
            st->thresh_dist = (uint32_t)(st->buf[0] >> 32);
        }
        return;
    }
    if (key < st->buf[0]) {
        heap4_sift_down(st->buf, st->k, 0u, key);
        st->thresh_dist = (uint32_t)(st->buf[0] >> 32);
    }
}

static inline void heap4_push_dist(topk_state *st, uint32_t dist, uint32_t idx)
{
    heap4_push_key(st, ((uint64_t)dist << 32) | (uint64_t)idx);
}

static inline void heap4_push_xnor(topk_state *st, uint32_t xnor, uint32_t idx,
                                   uint32_t init_ham)
{
    const uint32_t dist = init_ham - xnor;
    heap4_push_key(st, ((uint64_t)dist << 32) | (uint64_t)idx);
}

static inline void heap4_sort_asc(uint64_t *h, uint32_t k)
{
    if (k < 2u) {
        return;
    }
    for (uint32_t end = k; end > 1u; end--) {
        const uint64_t last = h[end - 1u];
        h[end - 1u] = h[0];
        heap4_sift_down(h, end - 1u, 0u, last);
    }
}

static inline void topk_write_sorted(const uint64_t *keys, size_t topk,
                                     size_t k_bits, int is_bipolar,
                                     void *out_val, uint32_t *out_idx)
{
    if (!is_bipolar) {
        uint32_t *dst = (uint32_t *)out_val;
        for (size_t r = 0; r < topk; r++) {
            dst[r] = (uint32_t)(keys[r] >> 32);
            out_idx[r] = (uint32_t)keys[r];
        }
    } else {
        int32_t *dst = (int32_t *)out_val;
        const int64_t kb = (int64_t)k_bits;
        for (size_t r = 0; r < topk; r++) {
            const int64_t dist = (int64_t)(uint32_t)(keys[r] >> 32);
            dst[r] = (int32_t)(kb - 2ll * dist);
            out_idx[r] = (uint32_t)keys[r];
        }
    }
}

// ============================================================================
// Pure streaming SME2 BMOPA / BMOPS tile drain kernels (zero atomics, zero NEON)
// ============================================================================

static inline __attribute__((always_inline)) void
bmopa_32x32_zero(const uint32_t *ap, const uint32_t *bp, size_t kw)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    svzero_za();
    size_t q = 0;
    if (kw >= 4u) {
        svuint32x4_t zn0 = svld1_u32_x4(full, ap);
        svuint32x4_t zm0 = svld1_u32_x4(full, bp);
        for (; q + 6u <= kw; q += 4u) {
            const svuint32x4_t zn1 = svld1_u32_x4(full, ap + (q + 2u) * SQUARE);
            const svuint32x4_t zm1 = svld1_u32_x4(full, bp + (q + 2u) * SQUARE);
            BPAIR(svbmopa_za32_u32_m, zn0, zm0);
            zn0 = svld1_u32_x4(full, ap + (q + 4u) * SQUARE);
            zm0 = svld1_u32_x4(full, bp + (q + 4u) * SQUARE);
            BPAIR(svbmopa_za32_u32_m, zn1, zm1);
        }
        BPAIR(svbmopa_za32_u32_m, zn0, zm0);
        q += 2u;
    }
    for (; q < kw; q++) {
        const svuint32x2_t zn = svld1_u32_x2(full, ap + q * SQUARE);
        const svuint32x2_t zm = svld1_u32_x2(full, bp + q * SQUARE);
        BSTEP(svbmopa_za32_u32_m, svget2(zn, 0), svget2(zn, 1), svget2(zm, 0),
              svget2(zm, 1));
    }
}

static inline __attribute__((always_inline)) void
bmops_32x32_ham(const uint32_t *ap, const uint32_t *bp, size_t kw,
                uint32_t init_ham) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    za_fill_u32(init_ham);
    size_t q = 0;
    if (kw >= 4u) {
        svuint32x4_t zn0 = svld1_u32_x4(full, ap);
        svuint32x4_t zm0 = svld1_u32_x4(full, bp);
        for (; q + 6u <= kw; q += 4u) {
            const svuint32x4_t zn1 = svld1_u32_x4(full, ap + (q + 2u) * SQUARE);
            const svuint32x4_t zm1 = svld1_u32_x4(full, bp + (q + 2u) * SQUARE);
            BPAIR(svbmops_za32_u32_m, zn0, zm0);
            zn0 = svld1_u32_x4(full, ap + (q + 4u) * SQUARE);
            zm0 = svld1_u32_x4(full, bp + (q + 4u) * SQUARE);
            BPAIR(svbmops_za32_u32_m, zn1, zm1);
        }
        BPAIR(svbmops_za32_u32_m, zn0, zm0);
        q += 2u;
    }
    for (; q < kw; q++) {
        const svuint32x2_t zn = svld1_u32_x2(full, ap + q * SQUARE);
        const svuint32x2_t zm = svld1_u32_x2(full, bp + q * SQUARE);
        BSTEP(svbmops_za32_u32_m, svget2(zn, 0), svget2(zn, 1), svget2(zm, 0),
              svget2(zm, 1));
    }
}

static inline __attribute__((always_inline)) void
bmopa_16x64_zero(const uint32_t *ap, const uint32_t *bp, size_t kw)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    svzero_za();
    size_t q = 0;
    for (; q + 4u <= kw; q += 4u) {
        const svuint32x4_t zn = svld1_u32_x4(full, ap + q * TILE);
        const svuint32x4_t b0 = svld1_u32_x4(full, bp + (q + 0u) * WIDE_COLS);
        const svuint32x4_t b1 = svld1_u32_x4(full, bp + (q + 1u) * WIDE_COLS);
        svbmopa_za32_u32_m(0, all, all, svget4(zn, 0), svget4(b0, 0));
        svbmopa_za32_u32_m(1, all, all, svget4(zn, 0), svget4(b0, 1));
        svbmopa_za32_u32_m(2, all, all, svget4(zn, 0), svget4(b0, 2));
        svbmopa_za32_u32_m(3, all, all, svget4(zn, 0), svget4(b0, 3));
        const svuint32x4_t b2 = svld1_u32_x4(full, bp + (q + 2u) * WIDE_COLS);
        svbmopa_za32_u32_m(0, all, all, svget4(zn, 1), svget4(b1, 0));
        svbmopa_za32_u32_m(1, all, all, svget4(zn, 1), svget4(b1, 1));
        svbmopa_za32_u32_m(2, all, all, svget4(zn, 1), svget4(b1, 2));
        svbmopa_za32_u32_m(3, all, all, svget4(zn, 1), svget4(b1, 3));
        const svuint32x4_t b3 = svld1_u32_x4(full, bp + (q + 3u) * WIDE_COLS);
        svbmopa_za32_u32_m(0, all, all, svget4(zn, 2), svget4(b2, 0));
        svbmopa_za32_u32_m(1, all, all, svget4(zn, 2), svget4(b2, 1));
        svbmopa_za32_u32_m(2, all, all, svget4(zn, 2), svget4(b2, 2));
        svbmopa_za32_u32_m(3, all, all, svget4(zn, 2), svget4(b2, 3));
        svbmopa_za32_u32_m(0, all, all, svget4(zn, 3), svget4(b3, 0));
        svbmopa_za32_u32_m(1, all, all, svget4(zn, 3), svget4(b3, 1));
        svbmopa_za32_u32_m(2, all, all, svget4(zn, 3), svget4(b3, 2));
        svbmopa_za32_u32_m(3, all, all, svget4(zn, 3), svget4(b3, 3));
    }
    for (; q < kw; q++) {
        const svuint32_t zn = svld1_u32(all, ap + q * TILE);
        const svuint32x4_t b0 = svld1_u32_x4(full, bp + q * WIDE_COLS);
        svbmopa_za32_u32_m(0, all, all, zn, svget4(b0, 0));
        svbmopa_za32_u32_m(1, all, all, zn, svget4(b0, 1));
        svbmopa_za32_u32_m(2, all, all, zn, svget4(b0, 2));
        svbmopa_za32_u32_m(3, all, all, zn, svget4(b0, 3));
    }
}

static inline __attribute__((always_inline)) void
bmops_16x64_ham(const uint32_t *ap, const uint32_t *bp, size_t kw,
                uint32_t init_ham) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    za_fill_u32(init_ham);
    size_t q = 0;
    for (; q + 4u <= kw; q += 4u) {
        const svuint32x4_t zn = svld1_u32_x4(full, ap + q * TILE);
        const svuint32x4_t b0 = svld1_u32_x4(full, bp + (q + 0u) * WIDE_COLS);
        const svuint32x4_t b1 = svld1_u32_x4(full, bp + (q + 1u) * WIDE_COLS);
        svbmops_za32_u32_m(0, all, all, svget4(zn, 0), svget4(b0, 0));
        svbmops_za32_u32_m(1, all, all, svget4(zn, 0), svget4(b0, 1));
        svbmops_za32_u32_m(2, all, all, svget4(zn, 0), svget4(b0, 2));
        svbmops_za32_u32_m(3, all, all, svget4(zn, 0), svget4(b0, 3));
        const svuint32x4_t b2 = svld1_u32_x4(full, bp + (q + 2u) * WIDE_COLS);
        svbmops_za32_u32_m(0, all, all, svget4(zn, 1), svget4(b1, 0));
        svbmops_za32_u32_m(1, all, all, svget4(zn, 1), svget4(b1, 1));
        svbmops_za32_u32_m(2, all, all, svget4(zn, 1), svget4(b1, 2));
        svbmops_za32_u32_m(3, all, all, svget4(zn, 1), svget4(b1, 3));
        const svuint32x4_t b3 = svld1_u32_x4(full, bp + (q + 3u) * WIDE_COLS);
        svbmops_za32_u32_m(0, all, all, svget4(zn, 2), svget4(b2, 0));
        svbmops_za32_u32_m(1, all, all, svget4(zn, 2), svget4(b2, 1));
        svbmops_za32_u32_m(2, all, all, svget4(zn, 2), svget4(b2, 2));
        svbmops_za32_u32_m(3, all, all, svget4(zn, 2), svget4(b2, 3));
        svbmops_za32_u32_m(0, all, all, svget4(zn, 3), svget4(b3, 0));
        svbmops_za32_u32_m(1, all, all, svget4(zn, 3), svget4(b3, 1));
        svbmops_za32_u32_m(2, all, all, svget4(zn, 3), svget4(b3, 2));
        svbmops_za32_u32_m(3, all, all, svget4(zn, 3), svget4(b3, 3));
    }
    for (; q < kw; q++) {
        const svuint32_t zn = svld1_u32(all, ap + q * TILE);
        const svuint32x4_t b0 = svld1_u32_x4(full, bp + q * WIDE_COLS);
        svbmops_za32_u32_m(0, all, all, zn, svget4(b0, 0));
        svbmops_za32_u32_m(1, all, all, zn, svget4(b0, 1));
        svbmops_za32_u32_m(2, all, all, zn, svget4(b0, 2));
        svbmops_za32_u32_m(3, all, all, zn, svget4(b0, 3));
    }
}

static inline __attribute__((always_inline)) void
drain_za_32x32_u16(uint16_t *buf16, size_t jj, size_t stride)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    for (uint32_t k = 0; k < 4u; k++) {
        const svuint32x4_t a0 = svread_za32_u32_vg1x4(4u * k + 0u);
        const svuint32x4_t a1 = svread_za32_u32_vg1x4(4u * k + 1u);
        svst1_u16(all16, buf16 + (size_t)(k + 0u) * stride + jj,
                  svuzp1_u16(svreinterpret_u16_u32(svget4(a0, 0)),
                             svreinterpret_u16_u32(svget4(a1, 0))));
        svst1_u16(all16, buf16 + (size_t)(k + 4u) * stride + jj,
                  svuzp1_u16(svreinterpret_u16_u32(svget4(a0, 1)),
                             svreinterpret_u16_u32(svget4(a1, 1))));
        svst1_u16(all16, buf16 + (size_t)(k + 8u) * stride + jj,
                  svuzp1_u16(svreinterpret_u16_u32(svget4(a0, 2)),
                             svreinterpret_u16_u32(svget4(a1, 2))));
        svst1_u16(all16, buf16 + (size_t)(k + 12u) * stride + jj,
                  svuzp1_u16(svreinterpret_u16_u32(svget4(a0, 3)),
                             svreinterpret_u16_u32(svget4(a1, 3))));
        const svuint32x4_t b0 = svread_za32_u32_vg1x4(4u * k + 2u);
        const svuint32x4_t b1 = svread_za32_u32_vg1x4(4u * k + 3u);
        svst1_u16(all16, buf16 + (size_t)(16u + k + 0u) * stride + jj,
                  svuzp1_u16(svreinterpret_u16_u32(svget4(b0, 0)),
                             svreinterpret_u16_u32(svget4(b1, 0))));
        svst1_u16(all16, buf16 + (size_t)(16u + k + 4u) * stride + jj,
                  svuzp1_u16(svreinterpret_u16_u32(svget4(b0, 1)),
                             svreinterpret_u16_u32(svget4(b1, 1))));
        svst1_u16(all16, buf16 + (size_t)(16u + k + 8u) * stride + jj,
                  svuzp1_u16(svreinterpret_u16_u32(svget4(b0, 2)),
                             svreinterpret_u16_u32(svget4(b1, 2))));
        svst1_u16(all16, buf16 + (size_t)(16u + k + 12u) * stride + jj,
                  svuzp1_u16(svreinterpret_u16_u32(svget4(b0, 3)),
                             svreinterpret_u16_u32(svget4(b1, 3))));
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void sme_drain_32x_u16(const uint32_t *ap, const uint32_t *bp, size_t kw,
                              size_t vcols, uint16_t *buf16, size_t stride)
{
    for (size_t jj = 0; jj < vcols; jj += SQUARE) {
        bmopa_32x32_zero(ap, bp + jj * kw, kw);
        drain_za_32x32_u16(buf16, jj, stride);
    }
}

#if defined(__has_feature) && __has_feature(thread_sanitizer)
__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void sme_drain_32x_u16_ring_batch(const uint32_t *ap,
                                         const uint32_t *panel, size_t off0,
                                         size_t nc, size_t kw,
                                         uint16_t (*ring_data)[SQUARE * TOPK_PAD_STRIDE],
                                         uint64_t seq0, uint32_t batch)
{
    for (uint32_t b = 0; b < batch; b++) {
        const size_t off = off0 + (size_t)b * TOPK_TILE_COLS;
        const size_t vcols =
            nc - off < TOPK_TILE_COLS ? nc - off : TOPK_TILE_COLS;
        const uint32_t rslot = (uint32_t)((seq0 + b) & (TOPK_RING_SLOTS - 1u));
        uint16_t *buf16 = ring_data[rslot];
        const uint32_t *bp_chunk = panel + off * kw;
        for (size_t jj = 0; jj < vcols; jj += SQUARE) {
            bmopa_32x32_zero(ap, bp_chunk + jj * kw, kw);
            drain_za_32x32_u16(buf16, jj, TOPK_PAD_STRIDE);
        }
    }
}
#endif

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void sme_drain_32x_u32(const uint32_t *ap, const uint32_t *bp, size_t kw,
                              uint32_t init_ham, uint32_t rows, size_t vcols,
                              uint32_t *buf32, size_t stride)
{
    const svbool_t all = svptrue_b32();
    const uint32_t top_rows = rows < TILE ? rows : TILE;
    for (size_t jj = 0; jj < vcols; jj += SQUARE) {
        bmops_32x32_ham(ap, bp + jj * kw, kw, init_ham);
        uint32_t *brow = buf32 + jj;
        for (uint32_t r = 0; r < top_rows; r++) {
            svst1_hor_za32(0, r, all, brow);
            svst1_hor_za32(1, r, all, brow + TILE);
            brow += stride;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svst1_hor_za32(2, r, all, brow);
            svst1_hor_za32(3, r, all, brow + TILE);
            brow += stride;
        }
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void sme_drain_16x_u16(const uint32_t *ap, const uint32_t *bp, size_t kw,
                              size_t vcols, uint16_t *buf16, size_t stride)
{
    const svbool_t all16 = svptrue_b16();
    for (size_t jj = 0; jj < vcols; jj += WIDE_COLS) {
        bmopa_16x64_zero(ap, bp + jj * kw, kw);
        for (uint32_t k = 0; k < 4u; k++) {
            const svuint32x4_t a0 = svread_za32_u32_vg1x4(4u * k + 0u);
            const svuint32x4_t a1 = svread_za32_u32_vg1x4(4u * k + 1u);
            const svuint32x4_t a2 = svread_za32_u32_vg1x4(4u * k + 2u);
            const svuint32x4_t a3 = svread_za32_u32_vg1x4(4u * k + 3u);
            svst1_u16(all16, buf16 + (size_t)(k + 0u) * stride + jj,
                      svuzp1_u16(svreinterpret_u16_u32(svget4(a0, 0)),
                                 svreinterpret_u16_u32(svget4(a1, 0))));
            svst1_u16(all16, buf16 + (size_t)(k + 0u) * stride + jj + SQUARE,
                      svuzp1_u16(svreinterpret_u16_u32(svget4(a2, 0)),
                                 svreinterpret_u16_u32(svget4(a3, 0))));
            svst1_u16(all16, buf16 + (size_t)(k + 4u) * stride + jj,
                      svuzp1_u16(svreinterpret_u16_u32(svget4(a0, 1)),
                                 svreinterpret_u16_u32(svget4(a1, 1))));
            svst1_u16(all16, buf16 + (size_t)(k + 4u) * stride + jj + SQUARE,
                      svuzp1_u16(svreinterpret_u16_u32(svget4(a2, 1)),
                                 svreinterpret_u16_u32(svget4(a3, 1))));
            svst1_u16(all16, buf16 + (size_t)(k + 8u) * stride + jj,
                      svuzp1_u16(svreinterpret_u16_u32(svget4(a0, 2)),
                                 svreinterpret_u16_u32(svget4(a1, 2))));
            svst1_u16(all16, buf16 + (size_t)(k + 8u) * stride + jj + SQUARE,
                      svuzp1_u16(svreinterpret_u16_u32(svget4(a2, 2)),
                                 svreinterpret_u16_u32(svget4(a3, 2))));
            svst1_u16(all16, buf16 + (size_t)(k + 12u) * stride + jj,
                      svuzp1_u16(svreinterpret_u16_u32(svget4(a0, 3)),
                                 svreinterpret_u16_u32(svget4(a1, 3))));
            svst1_u16(all16, buf16 + (size_t)(k + 12u) * stride + jj + SQUARE,
                      svuzp1_u16(svreinterpret_u16_u32(svget4(a2, 3)),
                                 svreinterpret_u16_u32(svget4(a3, 3))));
        }
    }
}

__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void sme_drain_16x_u32(const uint32_t *ap, const uint32_t *bp, size_t kw,
                              uint32_t init_ham, uint32_t rows, size_t vcols,
                              uint32_t *buf32, size_t stride)
{
    const svbool_t all = svptrue_b32();
    for (size_t jj = 0; jj < vcols; jj += WIDE_COLS) {
        bmops_16x64_ham(ap, bp + jj * kw, kw, init_ham);
        uint32_t *brow = buf32 + jj;
        for (uint32_t r = 0; r < rows; r++) {
            svst1_hor_za32(0, r, all, brow);
            svst1_hor_za32(1, r, all, brow + TILE);
            svst1_hor_za32(2, r, all, brow + 2u * TILE);
            svst1_hor_za32(3, r, all, brow + 3u * TILE);
            brow += stride;
        }
    }
}

// ============================================================================
// Normal-mode NEON threshold-rejecting Top-K scanners (zero SVE)
// ============================================================================

__attribute__((noinline))
static void neon_scan_u16_one_row_hit(const uint16_t *row, size_t cols,
                                      uint32_t jbase, uint32_t init_ham,
                                      uint32_t k, topk_state *st,
                                      uint32_t *nxp)
{
    uint32_t nx = *nxp;
    uint16x8_t vt = vdupq_n_u16((uint16_t)(nx <= 65535u ? nx : 65535u));
    for (size_t c = 0; c < cols; c += 32u) {
        const uint16x8_t h = vorrq_u16(
            vorrq_u16(vcgeq_u16(vld1q_u16(row + c + 0u), vt),
                      vcgeq_u16(vld1q_u16(row + c + 8u), vt)),
            vorrq_u16(vcgeq_u16(vld1q_u16(row + c + 16u), vt),
                      vcgeq_u16(vld1q_u16(row + c + 24u), vt)));
        if (__builtin_expect(vmaxvq_u16(h) != 0u, 0)) {
            for (size_t u = 0; u < 32u; u++) {
                const uint32_t x = row[c + u];
                if (x >= nx) {
                    heap4_push_xnor(st, x, jbase + (uint32_t)(c + u), init_ham);
                    nx = st->cnt < k ? 0u : (init_ham - st->thresh_dist + 1u);
                    if (nx > init_ham) {
                        *nxp = nx;
                        return;
                    }
                    vt = vdupq_n_u16((uint16_t)nx);
                }
            }
        }
    }
    *nxp = nx;
}

static inline void neon_scan_u16_one_row_full(const uint16_t *row, size_t cols,
                                              uint32_t rmax, uint32_t jbase,
                                              uint32_t init_ham, uint32_t k,
                                              topk_state *st, uint32_t *nxp)
{
    if (__builtin_expect(rmax < *nxp, 1)) {
        return;
    }
    neon_scan_u16_one_row_hit(row, cols, jbase, init_ham, k, st, nxp);
}

static inline void neon_scan_u16_rows_aligned(const uint16_t *buf16,
                                              uint32_t r_lo, uint32_t ri_end,
                                              size_t vcols, size_t stride,
                                              uint32_t jbase, uint32_t init_ham,
                                              uint32_t k, topk_state *sts,
                                              uint32_t *nxrow)
{
    uint32_t ri = 0;
    for (; ri + 2u <= ri_end; ri += 2u) {
        const uint16_t *row0 = buf16 + (size_t)(r_lo + ri + 0u) * stride;
        const uint16_t *row1 = buf16 + (size_t)(r_lo + ri + 1u) * stride;
        uint16x8_t a0 = vld1q_u16(row0 + 0u);
        uint16x8_t a1 = vld1q_u16(row0 + 8u);
        uint16x8_t a2 = vld1q_u16(row0 + 16u);
        uint16x8_t a3 = vld1q_u16(row0 + 24u);
        uint16x8_t b0 = vld1q_u16(row1 + 0u);
        uint16x8_t b1 = vld1q_u16(row1 + 8u);
        uint16x8_t b2 = vld1q_u16(row1 + 16u);
        uint16x8_t b3 = vld1q_u16(row1 + 24u);
        for (size_t c = 32u; c < vcols; c += 32u) {
            a0 = vmaxq_u16(a0, vld1q_u16(row0 + c + 0u));
            a1 = vmaxq_u16(a1, vld1q_u16(row0 + c + 8u));
            a2 = vmaxq_u16(a2, vld1q_u16(row0 + c + 16u));
            a3 = vmaxq_u16(a3, vld1q_u16(row0 + c + 24u));
            b0 = vmaxq_u16(b0, vld1q_u16(row1 + c + 0u));
            b1 = vmaxq_u16(b1, vld1q_u16(row1 + c + 8u));
            b2 = vmaxq_u16(b2, vld1q_u16(row1 + c + 16u));
            b3 = vmaxq_u16(b3, vld1q_u16(row1 + c + 24u));
        }
        const uint32_t rmax0 =
            vmaxvq_u16(vmaxq_u16(vmaxq_u16(a0, a1), vmaxq_u16(a2, a3)));
        const uint32_t rmax1 =
            vmaxvq_u16(vmaxq_u16(vmaxq_u16(b0, b1), vmaxq_u16(b2, b3)));
        neon_scan_u16_one_row_full(row0, vcols, rmax0, jbase, init_ham, k,
                                   &sts[ri + 0u], &nxrow[ri + 0u]);
        neon_scan_u16_one_row_full(row1, vcols, rmax1, jbase, init_ham, k,
                                   &sts[ri + 1u], &nxrow[ri + 1u]);
    }
    if (ri < ri_end) {
        const uint16_t *row0 = buf16 + (size_t)(r_lo + ri) * stride;
        uint16x8_t a0 = vld1q_u16(row0 + 0u);
        uint16x8_t a1 = vld1q_u16(row0 + 8u);
        uint16x8_t a2 = vld1q_u16(row0 + 16u);
        uint16x8_t a3 = vld1q_u16(row0 + 24u);
        for (size_t c = 32u; c < vcols; c += 32u) {
            a0 = vmaxq_u16(a0, vld1q_u16(row0 + c + 0u));
            a1 = vmaxq_u16(a1, vld1q_u16(row0 + c + 8u));
            a2 = vmaxq_u16(a2, vld1q_u16(row0 + c + 16u));
            a3 = vmaxq_u16(a3, vld1q_u16(row0 + c + 24u));
        }
        const uint32_t rmax0 =
            vmaxvq_u16(vmaxq_u16(vmaxq_u16(a0, a1), vmaxq_u16(a2, a3)));
        neon_scan_u16_one_row_full(row0, vcols, rmax0, jbase, init_ham, k,
                                   &sts[ri], &nxrow[ri]);
    }
}

static void neon_scan_u16_rows(const uint16_t *buf16, uint32_t r_lo,
                               uint32_t ri_end, size_t vcols, size_t stride,
                               uint32_t jbase, uint32_t init_ham, uint32_t k,
                               topk_state *sts, uint32_t *nxrow)
{
    if (__builtin_expect(vcols == TOPK_TILE_COLS, 1)) {
        neon_scan_u16_rows_aligned(buf16, r_lo, ri_end, TOPK_TILE_COLS, stride,
                                   jbase, init_ham, k, sts, nxrow);
        return;
    }
    if (vcols >= 32u && (vcols & 31u) == 0u) {
        neon_scan_u16_rows_aligned(buf16, r_lo, ri_end, vcols, stride, jbase,
                                   init_ham, k, sts, nxrow);
        return;
    }

    // Ragged final chunk (1 <= vcols < 256): never read past vcols.
    const size_t full32 = vcols & ~(size_t)31u;
    for (uint32_t ri = 0; ri < ri_end; ri++) {
        const uint16_t *row = buf16 + (size_t)(r_lo + ri) * stride;
        uint32_t nx = nxrow[ri];
        if (nx > init_ham) {
            continue;
        }
        topk_state *st = &sts[ri];
        if (full32 > 0u) {
            uint16x8_t m0 = vld1q_u16(row + 0u);
            uint16x8_t m1 = vld1q_u16(row + 8u);
            uint16x8_t m2 = vld1q_u16(row + 16u);
            uint16x8_t m3 = vld1q_u16(row + 24u);
            for (size_t c = 32u; c < full32; c += 32u) {
                m0 = vmaxq_u16(m0, vld1q_u16(row + c + 0u));
                m1 = vmaxq_u16(m1, vld1q_u16(row + c + 8u));
                m2 = vmaxq_u16(m2, vld1q_u16(row + c + 16u));
                m3 = vmaxq_u16(m3, vld1q_u16(row + c + 24u));
            }
            const uint32_t rmax =
                vmaxvq_u16(vmaxq_u16(vmaxq_u16(m0, m1), vmaxq_u16(m2, m3)));
            if (rmax >= nx) {
                uint16x8_t vt =
                    vdupq_n_u16((uint16_t)(nx <= 65535u ? nx : 65535u));
                for (size_t c = 0; c < full32; c += 32u) {
                    const uint16x8_t h = vorrq_u16(
                        vorrq_u16(vcgeq_u16(vld1q_u16(row + c + 0u), vt),
                                  vcgeq_u16(vld1q_u16(row + c + 8u), vt)),
                        vorrq_u16(vcgeq_u16(vld1q_u16(row + c + 16u), vt),
                                  vcgeq_u16(vld1q_u16(row + c + 24u), vt)));
                    if (vmaxvq_u16(h) != 0u) {
                        for (size_t u = 0; u < 32u; u++) {
                            const uint32_t x = row[c + u];
                            if (x >= nx) {
                                heap4_push_xnor(st, x, jbase + (uint32_t)(c + u),
                                                init_ham);
                                nx = st->cnt < k
                                         ? 0u
                                         : (init_ham - st->thresh_dist + 1u);
                                if (nx > init_ham) {
                                    nxrow[ri] = nx;
                                    goto next_rag_row;
                                }
                                vt = vdupq_n_u16((uint16_t)nx);
                            }
                        }
                    }
                }
            }
        }
        for (size_t c = full32; c < vcols; c++) {
            const uint32_t x = row[c];
            if (x >= nx) {
                heap4_push_xnor(st, x, jbase + (uint32_t)c, init_ham);
                nx = st->cnt < k ? 0u : (init_ham - st->thresh_dist + 1u);
                if (nx > init_ham) {
                    break;
                }
            }
        }
        nxrow[ri] = nx;
    next_rag_row:;
    }
}

static void neon_scan_u32_dist_rows(const uint32_t *buf32, uint32_t rows,
                                    size_t vcols, size_t stride, uint32_t jbase,
                                    uint32_t k, topk_state *sts,
                                    uint32_t *tdrow)
{
    const size_t full16 = vcols & ~(size_t)15u;
    for (uint32_t ri = 0; ri < rows; ri++) {
        uint32_t td = tdrow[ri];
        if (td == 0u) {
            continue;
        }
        const uint32_t *row = buf32 + (size_t)ri * stride;
        topk_state *st = &sts[ri];
        if (full16 > 0u) {
            uint32x4_t m0 = vld1q_u32(row + 0u);
            uint32x4_t m1 = vld1q_u32(row + 4u);
            uint32x4_t m2 = vld1q_u32(row + 8u);
            uint32x4_t m3 = vld1q_u32(row + 12u);
            for (size_t c = 16u; c < full16; c += 16u) {
                m0 = vminq_u32(m0, vld1q_u32(row + c + 0u));
                m1 = vminq_u32(m1, vld1q_u32(row + c + 4u));
                m2 = vminq_u32(m2, vld1q_u32(row + c + 8u));
                m3 = vminq_u32(m3, vld1q_u32(row + c + 12u));
            }
            const uint32_t rmin =
                vminvq_u32(vminq_u32(vminq_u32(m0, m1), vminq_u32(m2, m3)));
            if (rmin < td) {
                uint32x4_t vt = vdupq_n_u32(td);
                for (size_t c = 0; c < full16; c += 16u) {
                    const uint32x4_t h = vorrq_u32(
                        vorrq_u32(vcltq_u32(vld1q_u32(row + c + 0u), vt),
                                  vcltq_u32(vld1q_u32(row + c + 4u), vt)),
                        vorrq_u32(vcltq_u32(vld1q_u32(row + c + 8u), vt),
                                  vcltq_u32(vld1q_u32(row + c + 12u), vt)));
                    if (__builtin_expect(vmaxvq_u32(h) != 0u, 0)) {
                        for (size_t u = 0; u < 16u; u++) {
                            const uint32_t d = row[c + u];
                            if (d < td) {
                                heap4_push_dist(st, d, jbase + (uint32_t)(c + u));
                                td = st->cnt < k ? UINT32_MAX : st->thresh_dist;
                                if (td == 0u) {
                                    tdrow[ri] = 0u;
                                    goto next_u32_row;
                                }
                                vt = vdupq_n_u32(td);
                            }
                        }
                    }
                }
            }
        }
        for (size_t c = full16; c < vcols; c++) {
            const uint32_t d = row[c];
            if (d < td) {
                heap4_push_dist(st, d, jbase + (uint32_t)c);
                td = st->cnt < k ? UINT32_MAX : st->thresh_dist;
                if (td == 0u) {
                    break;
                }
            }
        }
        tdrow[ri] = td;
    next_u32_row:;
    }
}

// ============================================================================
// Path 1: Ultra-thin m <= 4 multi-threaded NEON vcntq_u8 + fused Top-K
// ============================================================================

static inline void neon_hamming_1x4(const uint32_t *a, const uint32_t *b0,
                                    const uint32_t *b1, const uint32_t *b2,
                                    const uint32_t *b3, size_t full_words,
                                    int has_rem, uint32_t last_mask,
                                    uint32_t out_d[4])
{
    const uint8_t *ab = (const uint8_t *)a;
    const uint8_t *bb0 = (const uint8_t *)b0;
    const uint8_t *bb1 = (const uint8_t *)b1;
    const uint8_t *bb2 = (const uint8_t *)b2;
    const uint8_t *bb3 = (const uint8_t *)b3;
    const size_t full_bytes = full_words * 4u;
    uint32x4_t t0 = vdupq_n_u32(0), t1 = vdupq_n_u32(0);
    uint32x4_t t2 = vdupq_n_u32(0), t3 = vdupq_n_u32(0);
    size_t off = 0;
    while (off + 64u <= full_bytes) {
        const size_t end =
            off + 2048u <= full_bytes ? off + 2048u : full_bytes;
        uint16x8_t c0 = vdupq_n_u16(0), c1 = vdupq_n_u16(0);
        uint16x8_t c2 = vdupq_n_u16(0), c3 = vdupq_n_u16(0);
        for (; off + 64u <= end; off += 64u) {
            const uint8x16_t a0 = vld1q_u8(ab + off + 0u);
            const uint8x16_t a1 = vld1q_u8(ab + off + 16u);
            const uint8x16_t a2 = vld1q_u8(ab + off + 32u);
            const uint8x16_t a3 = vld1q_u8(ab + off + 48u);
#define ACC_1X4(acc, bp)                                                       \
    do {                                                                       \
        const uint8x16_t p0 = vcntq_u8(veorq_u8(a0, vld1q_u8((bp) + off)));    \
        const uint8x16_t p1 =                                                  \
            vcntq_u8(veorq_u8(a1, vld1q_u8((bp) + off + 16u)));                \
        const uint8x16_t p2 =                                                  \
            vcntq_u8(veorq_u8(a2, vld1q_u8((bp) + off + 32u)));                \
        const uint8x16_t p3 =                                                  \
            vcntq_u8(veorq_u8(a3, vld1q_u8((bp) + off + 48u)));                \
        acc = vpadalq_u8(acc, vaddq_u8(vaddq_u8(p0, p1), vaddq_u8(p2, p3)));   \
    } while (0)
            ACC_1X4(c0, bb0);
            ACC_1X4(c1, bb1);
            ACC_1X4(c2, bb2);
            ACC_1X4(c3, bb3);
#undef ACC_1X4
        }
        t0 = vpadalq_u16(t0, c0);
        t1 = vpadalq_u16(t1, c1);
        t2 = vpadalq_u16(t2, c2);
        t3 = vpadalq_u16(t3, c3);
    }
    if (off + 16u <= full_bytes) {
        uint16x8_t c0 = vdupq_n_u16(0), c1 = vdupq_n_u16(0);
        uint16x8_t c2 = vdupq_n_u16(0), c3 = vdupq_n_u16(0);
        for (; off + 16u <= full_bytes; off += 16u) {
            const uint8x16_t av = vld1q_u8(ab + off);
            c0 = vpadalq_u8(c0, vcntq_u8(veorq_u8(av, vld1q_u8(bb0 + off))));
            c1 = vpadalq_u8(c1, vcntq_u8(veorq_u8(av, vld1q_u8(bb1 + off))));
            c2 = vpadalq_u8(c2, vcntq_u8(veorq_u8(av, vld1q_u8(bb2 + off))));
            c3 = vpadalq_u8(c3, vcntq_u8(veorq_u8(av, vld1q_u8(bb3 + off))));
        }
        t0 = vpadalq_u16(t0, c0);
        t1 = vpadalq_u16(t1, c1);
        t2 = vpadalq_u16(t2, c2);
        t3 = vpadalq_u16(t3, c3);
    }
    uint32_t d0 = vaddvq_u32(t0);
    uint32_t d1 = vaddvq_u32(t1);
    uint32_t d2 = vaddvq_u32(t2);
    uint32_t d3 = vaddvq_u32(t3);
    for (size_t w = off / 4u; w < full_words; w++) {
        const uint32_t aw = a[w];
        d0 += (uint32_t)__builtin_popcount(aw ^ b0[w]);
        d1 += (uint32_t)__builtin_popcount(aw ^ b1[w]);
        d2 += (uint32_t)__builtin_popcount(aw ^ b2[w]);
        d3 += (uint32_t)__builtin_popcount(aw ^ b3[w]);
    }
    if (has_rem) {
        const uint32_t aw = a[full_words];
        d0 += (uint32_t)__builtin_popcount((aw ^ b0[full_words]) & last_mask);
        d1 += (uint32_t)__builtin_popcount((aw ^ b1[full_words]) & last_mask);
        d2 += (uint32_t)__builtin_popcount((aw ^ b2[full_words]) & last_mask);
        d3 += (uint32_t)__builtin_popcount((aw ^ b3[full_words]) & last_mask);
    }
    out_d[0] = d0;
    out_d[1] = d1;
    out_d[2] = d2;
    out_d[3] = d3;
}

typedef struct topk_neon_job {
    const uint32_t *a;
    const uint32_t *b;
    uint64_t *part_keys;
    size_t m, n, k_words, full_words, topk;
    size_t total_cap;
    size_t part_off[BM_SME_MAX_THREADS];
    size_t part_j0[BM_SME_MAX_THREADS];
    size_t part_j1[BM_SME_MAX_THREADS];
    uint32_t part_cap[BM_SME_MAX_THREADS];
    uint32_t last_mask;
    int has_rem;
    uint32_t parts;
} topk_neon_job;

static void topk_neon_thin_part(void *ctx, uint32_t idx)
{
    const topk_neon_job *job = ctx;
    const size_t j0 = job->part_j0[idx];
    const size_t j1 = job->part_j1[idx];
    const uint32_t cap = job->part_cap[idx];
    if (j0 >= j1 || cap == 0u) {
        return;
    }
    const size_t kw = job->k_words;
    const size_t full_words = job->full_words;
    const size_t full_bytes = full_words * 4u;
    const int has_rem = job->has_rem;
    const uint32_t mask = job->last_mask;

    if (job->m == 1u) {
        uint64_t *dst = job->part_keys + job->part_off[idx];
        const uint32_t *aw = job->a;
        if (cap == 1u) {
            uint32_t best_d = UINT32_MAX;
            uint32_t best_j = 0u;
            size_t j = j0;
            for (; j + 4u <= j1; j += 4u) {
                if (j + 8u < j1) {
                    __builtin_prefetch(job->b + (j + 8u) * kw);
                    __builtin_prefetch(job->b + (j + 9u) * kw);
                }
                uint32_t d[4];
                neon_hamming_1x4(aw, job->b + (j + 0u) * kw,
                                 job->b + (j + 1u) * kw,
                                 job->b + (j + 2u) * kw,
                                 job->b + (j + 3u) * kw, full_words, has_rem,
                                 mask, d);
                for (uint32_t u = 0; u < 4u; u++) {
                    if (d[u] < best_d) {
                        best_d = d[u];
                        best_j = (uint32_t)(j + u);
                    }
                }
            }
            for (; j < j1; j++) {
                const uint32_t d = neon_hamming_pair(aw, job->b + j * kw,
                                                     full_words, has_rem, mask);
                if (d < best_d) {
                    best_d = d;
                    best_j = (uint32_t)j;
                }
            }
            dst[0] = ((uint64_t)best_d << 32) | (uint64_t)best_j;
            return;
        }
        topk_state st = {dst, cap, 0u, UINT32_MAX};
        uint32_t td = UINT32_MAX;
        size_t j = j0;
        for (; j + 4u <= j1; j += 4u) {
            if (j + 8u < j1) {
                __builtin_prefetch(job->b + (j + 8u) * kw);
                __builtin_prefetch(job->b + (j + 9u) * kw);
            }
            uint32_t d[4];
            neon_hamming_1x4(aw, job->b + (j + 0u) * kw, job->b + (j + 1u) * kw,
                             job->b + (j + 2u) * kw, job->b + (j + 3u) * kw,
                             full_words, has_rem, mask, d);
            for (uint32_t u = 0; u < 4u; u++) {
                if (d[u] < td) {
                    heap4_push_dist(&st, d[u], (uint32_t)(j + u));
                    td = st.cnt < cap ? UINT32_MAX : st.thresh_dist;
                }
            }
        }
        for (; j < j1; j++) {
            const uint32_t d = neon_hamming_pair(aw, job->b + j * kw,
                                                 full_words, has_rem, mask);
            if (d < td) {
                heap4_push_dist(&st, d, (uint32_t)j);
                td = st.cnt < cap ? UINT32_MAX : st.thresh_dist;
            }
        }
        return;
    }

    topk_state sts[NEON_THIN_MAX];
    uint32_t tds[NEON_THIN_MAX];
    for (size_t r = 0; r < job->m; r++) {
        sts[r] = (topk_state){
            job->part_keys + r * job->total_cap + job->part_off[idx], cap, 0u,
            UINT32_MAX};
        tds[r] = UINT32_MAX;
    }

    if (job->m == 4u && full_bytes >= 32u) {
        const uint8_t *a0 = (const uint8_t *)(job->a + 0u * kw);
        const uint8_t *a1 = (const uint8_t *)(job->a + 1u * kw);
        const uint8_t *a2 = (const uint8_t *)(job->a + 2u * kw);
        const uint8_t *a3 = (const uint8_t *)(job->a + 3u * kw);
        size_t j = j0;
        for (; j + 2u <= j1; j += 2u) {
            const uint32_t *bw0 = job->b + (j + 0u) * kw;
            const uint32_t *bw1 = job->b + (j + 1u) * kw;
            const uint8_t *b0 = (const uint8_t *)bw0;
            const uint8_t *b1 = (const uint8_t *)bw1;
            uint32x4_t t00 = vdupq_n_u32(0), t01 = vdupq_n_u32(0);
            uint32x4_t t10 = vdupq_n_u32(0), t11 = vdupq_n_u32(0);
            uint32x4_t t20 = vdupq_n_u32(0), t21 = vdupq_n_u32(0);
            uint32x4_t t30 = vdupq_n_u32(0), t31 = vdupq_n_u32(0);
            size_t off = 0;
            while (off + 32u <= full_bytes) {
                const size_t end =
                    off + 2048u <= full_bytes ? off + 2048u : full_bytes;
                uint16x8_t c00 = vdupq_n_u16(0), c01 = vdupq_n_u16(0);
                uint16x8_t c10 = vdupq_n_u16(0), c11 = vdupq_n_u16(0);
                uint16x8_t c20 = vdupq_n_u16(0), c21 = vdupq_n_u16(0);
                uint16x8_t c30 = vdupq_n_u16(0), c31 = vdupq_n_u16(0);
                for (; off + 32u <= end; off += 32u) {
                    const uint8x16_t va0l = vld1q_u8(a0 + off);
                    const uint8x16_t va0h = vld1q_u8(a0 + off + 16u);
                    const uint8x16_t va1l = vld1q_u8(a1 + off);
                    const uint8x16_t va1h = vld1q_u8(a1 + off + 16u);
                    const uint8x16_t va2l = vld1q_u8(a2 + off);
                    const uint8x16_t va2h = vld1q_u8(a2 + off + 16u);
                    const uint8x16_t va3l = vld1q_u8(a3 + off);
                    const uint8x16_t va3h = vld1q_u8(a3 + off + 16u);
                    const uint8x16_t vb0l = vld1q_u8(b0 + off);
                    const uint8x16_t vb0h = vld1q_u8(b0 + off + 16u);
                    const uint8x16_t vb1l = vld1q_u8(b1 + off);
                    const uint8x16_t vb1h = vld1q_u8(b1 + off + 16u);
                    c00 = vpadalq_u8(c00,
                                     vaddq_u8(vcntq_u8(veorq_u8(va0l, vb0l)),
                                              vcntq_u8(veorq_u8(va0h, vb0h))));
                    c01 = vpadalq_u8(c01,
                                     vaddq_u8(vcntq_u8(veorq_u8(va0l, vb1l)),
                                              vcntq_u8(veorq_u8(va0h, vb1h))));
                    c10 = vpadalq_u8(c10,
                                     vaddq_u8(vcntq_u8(veorq_u8(va1l, vb0l)),
                                              vcntq_u8(veorq_u8(va1h, vb0h))));
                    c11 = vpadalq_u8(c11,
                                     vaddq_u8(vcntq_u8(veorq_u8(va1l, vb1l)),
                                              vcntq_u8(veorq_u8(va1h, vb1h))));
                    c20 = vpadalq_u8(c20,
                                     vaddq_u8(vcntq_u8(veorq_u8(va2l, vb0l)),
                                              vcntq_u8(veorq_u8(va2h, vb0h))));
                    c21 = vpadalq_u8(c21,
                                     vaddq_u8(vcntq_u8(veorq_u8(va2l, vb1l)),
                                              vcntq_u8(veorq_u8(va2h, vb1h))));
                    c30 = vpadalq_u8(c30,
                                     vaddq_u8(vcntq_u8(veorq_u8(va3l, vb0l)),
                                              vcntq_u8(veorq_u8(va3h, vb0h))));
                    c31 = vpadalq_u8(c31,
                                     vaddq_u8(vcntq_u8(veorq_u8(va3l, vb1l)),
                                              vcntq_u8(veorq_u8(va3h, vb1h))));
                }
                t00 = vpadalq_u16(t00, c00);
                t01 = vpadalq_u16(t01, c01);
                t10 = vpadalq_u16(t10, c10);
                t11 = vpadalq_u16(t11, c11);
                t20 = vpadalq_u16(t20, c20);
                t21 = vpadalq_u16(t21, c21);
                t30 = vpadalq_u16(t30, c30);
                t31 = vpadalq_u16(t31, c31);
            }
            uint32_t d[4][2] = {
                {vaddvq_u32(t00), vaddvq_u32(t01)},
                {vaddvq_u32(t10), vaddvq_u32(t11)},
                {vaddvq_u32(t20), vaddvq_u32(t21)},
                {vaddvq_u32(t30), vaddvq_u32(t31)},
            };
            for (size_t w = off / 4u; w < full_words; w++) {
                for (size_t r = 0; r < 4u; r++) {
                    const uint32_t aw = job->a[r * kw + w];
                    d[r][0] += (uint32_t)__builtin_popcount(aw ^ bw0[w]);
                    d[r][1] += (uint32_t)__builtin_popcount(aw ^ bw1[w]);
                }
            }
            if (has_rem) {
                for (size_t r = 0; r < 4u; r++) {
                    const uint32_t aw = job->a[r * kw + full_words];
                    d[r][0] += (uint32_t)__builtin_popcount(
                        (aw ^ bw0[full_words]) & mask);
                    d[r][1] += (uint32_t)__builtin_popcount(
                        (aw ^ bw1[full_words]) & mask);
                }
            }
            for (size_t r = 0; r < 4u; r++) {
                if (d[r][0] < tds[r]) {
                    heap4_push_dist(&sts[r], d[r][0], (uint32_t)(j + 0u));
                    tds[r] = sts[r].cnt < cap ? UINT32_MAX : sts[r].thresh_dist;
                }
                if (d[r][1] < tds[r]) {
                    heap4_push_dist(&sts[r], d[r][1], (uint32_t)(j + 1u));
                    tds[r] = sts[r].cnt < cap ? UINT32_MAX : sts[r].thresh_dist;
                }
            }
        }
        for (; j < j1; j++) {
            const uint32_t *bw = job->b + j * kw;
            for (size_t r = 0; r < 4u; r++) {
                const uint32_t d = neon_hamming_pair(job->a + r * kw, bw,
                                                     full_words, has_rem, mask);
                if (d < tds[r]) {
                    heap4_push_dist(&sts[r], d, (uint32_t)j);
                    tds[r] = sts[r].cnt < cap ? UINT32_MAX : sts[r].thresh_dist;
                }
            }
        }
        return;
    }

    for (size_t j = j0; j < j1; j++) {
        const uint32_t *bw = job->b + j * kw;
        for (size_t r = 0; r < job->m; r++) {
            const uint32_t d = neon_hamming_pair(job->a + r * kw, bw,
                                                 full_words, has_rem, mask);
            if (d < tds[r]) {
                heap4_push_dist(&sts[r], d, (uint32_t)j);
                tds[r] = sts[r].cnt < cap ? UINT32_MAX : sts[r].thresh_dist;
            }
        }
    }
}

static bm_status topk_run_neon_thin(const uint32_t *a, const uint32_t *b,
                                    void *out_val, uint32_t *out_idx, size_t m,
                                    size_t n, size_t k_bits, size_t k_words,
                                    size_t topk, int has_rem,
                                    uint32_t last_mask, int is_bipolar,
                                    uint32_t threads)
{
    uint32_t want = threads;
    if (want == 0u) {
        const uint32_t pcores = perf_core_count();
        const double b_bytes = (double)n * (double)k_words * 4.0;
        if (b_bytes >= (double)(64u << 10) && n >= 256u) {
            want = pcores;
        } else if (b_bytes >= (double)(16u << 10) && n >= 128u) {
            want = pcores < 4u ? pcores : 4u;
        } else {
            want = 1u;
        }
    }
    const size_t span = (n + 31u) / 32u;
    uint32_t parts = want < span ? want : (uint32_t)span;
    if (parts < 1u) {
        parts = 1u;
    }

    topk_neon_job job = {
        .a = a,
        .b = b,
        .m = m,
        .n = n,
        .k_words = k_words,
        .full_words = k_bits / 32u,
        .topk = topk,
        .last_mask = last_mask,
        .has_rem = has_rem,
        .parts = parts,
    };

    size_t total_cap = 0;
    for (uint32_t p = 0; p < parts; p++) {
        const size_t j0 = ((size_t)p * span / parts) * 32u;
        size_t j1 = ((size_t)(p + 1u) * span / parts) * 32u;
        if (j1 > n) {
            j1 = n;
        }
        job.part_j0[p] = j0;
        job.part_j1[p] = j1;
        const size_t len = j1 > j0 ? j1 - j0 : 0u;
        const uint32_t cap = (uint32_t)(len < topk ? len : topk);
        job.part_cap[p] = cap;
        job.part_off[p] = total_cap;
        total_cap += cap;
    }
    job.total_cap = total_cap;

    const size_t part_bytes = topk_align128(m * total_cap * sizeof(uint64_t));
    const size_t merge_bytes =
        parts > 1u ? topk_align128(topk * sizeof(uint64_t)) : 0u;
    scratch_lease lease = scratch_acquire(part_bytes + merge_bytes);
    if (lease.ptr == NULL) {
        return BM_ERR_MEMORY;
    }
    job.part_keys = (uint64_t *)lease.ptr;
    uint64_t *merge_buf =
        parts > 1u ? (uint64_t *)((uint8_t *)lease.ptr + part_bytes) : NULL;

    if (parts == 1u) {
        topk_neon_thin_part(&job, 0u);
        for (size_t r = 0; r < m; r++) {
            uint64_t *keys = job.part_keys + r * total_cap;
            heap4_sort_asc(keys, (uint32_t)topk);
            topk_write_sorted(keys, topk, k_bits, is_bipolar,
                              (uint32_t *)out_val + r * topk,
                              out_idx + r * topk);
        }
    } else {
        bm_sme_pool_run(topk_neon_thin_part, &job, parts);
        for (size_t r = 0; r < m; r++) {
            const uint64_t *src = job.part_keys + r * total_cap;
            topk_state dst = {merge_buf, (uint32_t)topk, 0u, UINT32_MAX};
            for (size_t u = 0; u < total_cap; u++) {
                heap4_push_key(&dst, src[u]);
            }
            heap4_sort_asc(merge_buf, (uint32_t)topk);
            topk_write_sorted(merge_buf, topk, k_bits, is_bipolar,
                              (uint32_t *)out_val + r * topk,
                              out_idx + r * topk);
        }
    }

    scratch_release(&lease);
    return BM_OK;
}

// ============================================================================
// Path 2: Multi-pass k_words > KCMAX (k_bits > 65536, m >= 5)
// Strictly O(4 MiB + M * topk) L2-tiled uint32 accumulation + NEON Top-K.
// ============================================================================

typedef struct topk_mp_job {
    const uint32_t *a;
    const uint32_t *b;
    void *out_val;
    uint32_t *out_idx;
    uint8_t *scratch;
    size_t m, n, k_bits, k_words, kc, topk;
    size_t work_bytes;
    size_t keys_off;
    size_t part_stride_keys;
    uint32_t init_ham, last_mask;
    int has_rem, is_bipolar;
    int split_n;
    int use_wide;
    uint32_t parts;
    size_t n_c0[2], n_c1[2];
    uint32_t n_cap[2];
} topk_mp_job;

static void topk_mp_part(void *ctx, uint32_t part)
{
    const topk_mp_job *job = ctx;
    const size_t kw = job->k_words;
    const size_t kcmax = job->kc;
    const size_t topk = job->topk;
    uint8_t *work = job->scratch + (size_t)part * job->work_bytes;

    if (job->use_wide) {
        const size_t c0 = job->n_c0[part];
        const size_t c1 = job->n_c1[part];
        const uint32_t cap = job->n_cap[part];
        if (c0 >= c1 || cap == 0u) {
            return;
        }
        const uint32_t rows = (uint32_t)job->m;
        uint32_t *ap = (uint32_t *)work;
        uint32_t *bp = ap + kcmax * TILE;
        uint32_t *c_tile = bp + kcmax * TOPK_MP_STRIP;
        uint64_t *kbase = (uint64_t *)(job->scratch + job->keys_off) +
                          (size_t)part * job->part_stride_keys;
        topk_state sts[TILE];
        uint32_t tds[TILE];
        for (uint32_t r = 0; r < rows; r++) {
            sts[r] = (topk_state){kbase + (size_t)r * cap, cap, 0u, UINT32_MAX};
            tds[r] = UINT32_MAX;
        }
        for (size_t jc = c0; jc < c1; jc += TOPK_MP_STRIP) {
            const size_t nc =
                c1 - jc < TOPK_MP_STRIP ? c1 - jc : TOPK_MP_STRIP;
            for (size_t p0 = 0; p0 < kw; p0 += kcmax) {
                const size_t pkc = kw - p0 < kcmax ? kw - p0 : kcmax;
                const int final_pass = p0 + pkc == kw;
                const int mask_last = final_pass && job->has_rem;
                pack_u32_za_block(job->a, kw, rows, p0, pkc, TILE, mask_last,
                                  job->last_mask, ap);
                pack_u32_za_panel(job->b + jc * kw, kw, nc, p0, pkc, WIDE_COLS,
                                  mask_last, job->last_mask, bp);
                wide_panel_1x4(ap, bp, c_tile, nc, c_tile, nc, rows, nc, pkc,
                               BGEMM_HAMMING_U32, job->init_ham, 0u, p0 > 0u,
                               final_pass);
            }
            neon_scan_u32_dist_rows(c_tile, rows, nc, nc, (uint32_t)jc, cap,
                                    sts, tds);
        }
        if (job->parts == 1u) {
            for (uint32_t r = 0; r < rows; r++) {
                uint64_t *keys = kbase + (size_t)r * cap;
                heap4_sort_asc(keys, cap);
                topk_write_sorted(keys, topk, job->k_bits, job->is_bipolar,
                                  (uint32_t *)job->out_val + (size_t)r * topk,
                                  job->out_idx + (size_t)r * topk);
            }
        }
        return;
    }

    // Square 2x2 (32 x 32) multi-pass.
    uint32_t *ap = (uint32_t *)work;
    uint32_t *bp = ap + kcmax * SQUARE;
    uint32_t *c_tile = bp + kcmax * TOPK_MP_STRIP;

    if (job->split_n) {
        const size_t c0 = job->n_c0[part];
        const size_t c1 = job->n_c1[part];
        const uint32_t cap = job->n_cap[part];
        if (c0 >= c1 || cap == 0u) {
            return;
        }
        const uint32_t rows = (uint32_t)job->m;
        uint64_t *kbase = (uint64_t *)(job->scratch + job->keys_off) +
                          (size_t)part * job->part_stride_keys;
        topk_state sts[SQUARE];
        uint32_t tds[SQUARE];
        for (uint32_t r = 0; r < rows; r++) {
            sts[r] = (topk_state){kbase + (size_t)r * cap, cap, 0u, UINT32_MAX};
            tds[r] = UINT32_MAX;
        }
        for (size_t jc = c0; jc < c1; jc += TOPK_MP_STRIP) {
            const size_t nc =
                c1 - jc < TOPK_MP_STRIP ? c1 - jc : TOPK_MP_STRIP;
            for (size_t p0 = 0; p0 < kw; p0 += kcmax) {
                const size_t pkc = kw - p0 < kcmax ? kw - p0 : kcmax;
                const int final_pass = p0 + pkc == kw;
                const int mask_last = final_pass && job->has_rem;
                pack_u32_za_block(job->a, kw, rows, p0, pkc, SQUARE, mask_last,
                                  job->last_mask, ap);
                pack_u32_za_panel(job->b + jc * kw, kw, nc, p0, pkc, SQUARE,
                                  mask_last, job->last_mask, bp);
                square_panel(ap, bp, c_tile, nc, c_tile, nc, rows, nc, pkc,
                             BGEMM_HAMMING_U32, job->init_ham, 0u, p0 > 0u,
                             final_pass, 0);
            }
            neon_scan_u32_dist_rows(c_tile, rows, nc, nc, (uint32_t)jc, cap,
                                    sts, tds);
        }
        return;
    }

    // M-row-split: each part owns disjoint 32-row blocks -> zero merge!
    const size_t blocks = (job->m + SQUARE - 1u) / SQUARE;
    const size_t b0 = (size_t)part * blocks / job->parts;
    const size_t b1 = (size_t)(part + 1u) * blocks / job->parts;
    uint64_t *kbase = (uint64_t *)(job->scratch + job->keys_off) +
                      (size_t)part * job->part_stride_keys;
    for (size_t blk = b0; blk < b1; blk++) {
        const size_t r0 = blk * SQUARE;
        const uint32_t rows =
            (uint32_t)(job->m - r0 < SQUARE ? job->m - r0 : SQUARE);
        topk_state sts[SQUARE];
        uint32_t tds[SQUARE];
        for (uint32_t r = 0; r < rows; r++) {
            sts[r] = (topk_state){kbase + (size_t)r * topk, (uint32_t)topk, 0u,
                                  UINT32_MAX};
            tds[r] = UINT32_MAX;
        }
        for (size_t jc = 0; jc < job->n; jc += TOPK_MP_STRIP) {
            const size_t nc =
                job->n - jc < TOPK_MP_STRIP ? job->n - jc : TOPK_MP_STRIP;
            for (size_t p0 = 0; p0 < kw; p0 += kcmax) {
                const size_t pkc = kw - p0 < kcmax ? kw - p0 : kcmax;
                const int final_pass = p0 + pkc == kw;
                const int mask_last = final_pass && job->has_rem;
                pack_u32_za_block(job->a + r0 * kw, kw, rows, p0, pkc, SQUARE,
                                  mask_last, job->last_mask, ap);
                pack_u32_za_panel(job->b + jc * kw, kw, nc, p0, pkc, SQUARE,
                                  mask_last, job->last_mask, bp);
                square_panel(ap, bp, c_tile, nc, c_tile, nc, rows, nc, pkc,
                             BGEMM_HAMMING_U32, job->init_ham, 0u, p0 > 0u,
                             final_pass, 0);
            }
            neon_scan_u32_dist_rows(c_tile, rows, nc, nc, (uint32_t)jc,
                                    (uint32_t)topk, sts, tds);
        }
        for (uint32_t r = 0; r < rows; r++) {
            uint64_t *keys = kbase + (size_t)r * topk;
            heap4_sort_asc(keys, (uint32_t)topk);
            topk_write_sorted(keys, topk, job->k_bits, job->is_bipolar,
                              (uint32_t *)job->out_val + (r0 + r) * topk,
                              job->out_idx + (r0 + r) * topk);
        }
    }
}

static bm_status topk_run_multipass(const uint32_t *a, const uint32_t *b,
                                    void *out_val, uint32_t *out_idx, size_t m,
                                    size_t n, size_t k_bits, size_t k_words,
                                    size_t topk, int has_rem,
                                    uint32_t last_mask, int is_bipolar,
                                    uint32_t threads)
{
    const size_t passes = (k_words + KCMAX - 1u) / KCMAX;
    size_t kc = (k_words + passes - 1u) / passes;
    kc = (kc + 3u) & ~(size_t)3u;
    if (kc > KCMAX) {
        kc = KCMAX;
    }
    if (kc > k_words) {
        kc = k_words;
    }

    const uint32_t max_eng = (threads == 1u) ? 1u : 2u;
    const int use_wide = m <= TILE;
    const size_t blocks = (m + SQUARE - 1u) / SQUARE;
    int split_n = 0;
    uint32_t parts = 1u;
    size_t n_c0[2] = {0, 0}, n_c1[2] = {n, 0};
    uint32_t n_cap[2] = {(uint32_t)topk, 0u};

    if (use_wide) {
        const size_t wblks = (n + WIDE_COLS - 1u) / WIDE_COLS;
        parts = (max_eng == 2u && wblks >= 2u) ? 2u : 1u;
        split_n = (parts == 2u);
        if (parts == 2u) {
            const size_t half = (wblks / 2u) * WIDE_COLS;
            n_c0[0] = 0u;
            n_c1[0] = half;
            n_c0[1] = half;
            n_c1[1] = n;
            n_cap[0] = (uint32_t)(half < topk ? half : topk);
            n_cap[1] = (uint32_t)(n - half < topk ? n - half : topk);
        }
    } else if (blocks == 1u) {
        const size_t sblks = (n + SQUARE - 1u) / SQUARE;
        parts = (max_eng == 2u && sblks >= 2u) ? 2u : 1u;
        split_n = (parts == 2u);
        if (parts == 2u) {
            const size_t half = (sblks / 2u) * SQUARE;
            n_c0[0] = 0u;
            n_c1[0] = half;
            n_c0[1] = half;
            n_c1[1] = n;
            n_cap[0] = (uint32_t)(half < topk ? half : topk);
            n_cap[1] = (uint32_t)(n - half < topk ? n - half : topk);
        }
    } else {
        parts = max_eng < blocks ? max_eng : (uint32_t)blocks;
    }

    const size_t a_w = use_wide ? TILE : SQUARE;
    const size_t work_words =
        kc * a_w + kc * TOPK_MP_STRIP + a_w * TOPK_MP_STRIP;
    const size_t work_bytes = topk_align128(work_words * sizeof(uint32_t));
    const size_t part_stride_keys =
        split_n ? (m * topk) : (SQUARE * topk);
    const size_t keys_off = work_bytes * parts;
    const size_t keys_bytes =
        topk_align128(parts * part_stride_keys * sizeof(uint64_t));
    const size_t merge_bytes =
        split_n ? topk_align128(topk * sizeof(uint64_t)) : 0u;

    scratch_lease lease = scratch_acquire(keys_off + keys_bytes + merge_bytes);
    if (lease.ptr == NULL) {
        return BM_ERR_MEMORY;
    }

    topk_mp_job job = {
        .a = a,
        .b = b,
        .out_val = out_val,
        .out_idx = out_idx,
        .scratch = (uint8_t *)lease.ptr,
        .m = m,
        .n = n,
        .k_bits = k_bits,
        .k_words = k_words,
        .kc = kc,
        .topk = topk,
        .work_bytes = work_bytes,
        .keys_off = keys_off,
        .part_stride_keys = part_stride_keys,
        .init_ham = (uint32_t)(32ull * (uint64_t)k_words),
        .last_mask = last_mask,
        .has_rem = has_rem,
        .is_bipolar = is_bipolar,
        .split_n = split_n,
        .use_wide = use_wide,
        .parts = parts,
        .n_c0 = {n_c0[0], n_c0[1]},
        .n_c1 = {n_c1[0], n_c1[1]},
        .n_cap = {n_cap[0], n_cap[1]},
    };

    if (parts == 1u) {
        topk_mp_part(&job, 0u);
    } else {
        bm_sme_pool_run(topk_mp_part, &job, parts);
    }

    if (split_n) {
        const uint64_t *k0 = (const uint64_t *)(job.scratch + keys_off);
        const uint64_t *k1 = k0 + part_stride_keys;
        uint64_t *mbuf =
            (uint64_t *)(job.scratch + keys_off + keys_bytes);
        for (size_t r = 0; r < m; r++) {
            topk_state dst = {mbuf, (uint32_t)topk, 0u, UINT32_MAX};
            for (uint32_t u = 0; u < n_cap[0]; u++) {
                heap4_push_key(&dst, k0[r * n_cap[0] + u]);
            }
            for (uint32_t u = 0; u < n_cap[1]; u++) {
                heap4_push_key(&dst, k1[r * n_cap[1] + u]);
            }
            heap4_sort_asc(mbuf, (uint32_t)topk);
            topk_write_sorted(mbuf, topk, k_bits, is_bipolar,
                              (uint32_t *)out_val + r * topk,
                              out_idx + r * topk);
        }
    }

    scratch_release(&lease);
    return BM_OK;
}

// ============================================================================
// Single-pass Path 3 & Path 4: N-split SME2 (5 <= m <= 48, k_words <= KCMAX)
// 1x4 wide (16x64) for 5 <= m <= 16; 2x2 square (32x32) for 17 <= m <= 48.
// ============================================================================

typedef struct topk_nsplit_job {
    const uint32_t *a;
    const uint32_t *b;
    void *out_val;
    uint32_t *out_idx;
    uint32_t *ap;
    uint32_t *b_rings;
    uint8_t *l1_bufs;
    uint64_t *part_keys;
    size_t m, n, k_bits, k_words, nc, topk;
    size_t panel_words;
    size_t l1_stride_bytes;
    size_t part_stride_keys;
    uint32_t init_ham, last_mask;
    uint32_t b_width;
    int has_rem, is_bipolar, use_wide, use_u16;
    uint32_t parts, hpe, live, at_once;
    size_t c0[2], c1[2];
    uint32_t cap[2];
    padded_atomic_size col_ready[2][2];
    padded_atomic_u32 col_pack_cnt[2][2];
    padded_atomic_size eng_done[2];
} topk_nsplit_job;

static void topk_nsplit_run_range(const topk_nsplit_job *j, uint32_t *bp_local,
                                  uint8_t *l1_buf, size_t c0, size_t c1,
                                  uint32_t cap, uint64_t *kbase)
{
    const size_t kw = j->k_words;
    const size_t ncmax = j->nc;
    const uint32_t init_ham = j->init_ham;
    topk_state sts[48];
    uint32_t thr[48];
    for (size_t r = 0; r < j->m; r++) {
        sts[r] = (topk_state){kbase + r * cap, cap, 0u, UINT32_MAX};
        thr[r] = j->use_u16 ? 0u : UINT32_MAX;
    }

    for (size_t jc = c0; jc < c1; jc += ncmax) {
        const size_t snc = c1 - jc < ncmax ? c1 - jc : ncmax;
        pack_u32_neon_panel(j->b + jc * kw, kw, snc, 0u, kw, j->b_width,
                            j->has_rem, j->last_mask, bp_local);
        const size_t step = j->use_u16 ? TOPK_L1_COLS : TOPK_TILE_COLS;
        if (j->use_wide) {
            for (size_t off = 0; off < snc; off += step) {
                const size_t vc = snc - off < step ? snc - off : step;
                if (j->use_u16) {
                    uint16_t *b16 = (uint16_t *)l1_buf;
                    sme_drain_16x_u16(j->ap, bp_local + off * kw, kw, vc, b16,
                                      TOPK_L1_STRIDE);
                    neon_scan_u16_rows(b16, 0u, (uint32_t)j->m, vc,
                                       TOPK_L1_STRIDE, (uint32_t)(jc + off),
                                       init_ham, cap, sts, thr);
                } else {
                    uint32_t *b32 = (uint32_t *)l1_buf;
                    sme_drain_16x_u32(j->ap, bp_local + off * kw, kw, init_ham,
                                      (uint32_t)j->m, vc, b32, TOPK_TILE_COLS);
                    neon_scan_u32_dist_rows(b32, (uint32_t)j->m, vc,
                                            TOPK_TILE_COLS,
                                            (uint32_t)(jc + off), cap, sts,
                                            thr);
                }
            }
        } else {
            const size_t nblk = (j->m + SQUARE - 1u) / SQUARE;
            for (size_t blk = 0; blk < nblk; blk++) {
                const size_t r0 = blk * SQUARE;
                const uint32_t rows =
                    (uint32_t)(j->m - r0 < SQUARE ? j->m - r0 : SQUARE);
                const uint32_t *ap_blk = j->ap + blk * SQUARE * kw;
                for (size_t off = 0; off < snc; off += step) {
                    const size_t vc = snc - off < step ? snc - off : step;
                    if (j->use_u16) {
                        uint16_t *b16 = (uint16_t *)l1_buf;
                        sme_drain_32x_u16(ap_blk, bp_local + off * kw, kw, vc,
                                          b16, TOPK_L1_STRIDE);
                        neon_scan_u16_rows(b16, 0u, rows, vc, TOPK_L1_STRIDE,
                                           (uint32_t)(jc + off), init_ham, cap,
                                           sts + r0, thr + r0);
                    } else {
                        uint32_t *b32 = (uint32_t *)l1_buf;
                        sme_drain_32x_u32(ap_blk, bp_local + off * kw, kw,
                                          init_ham, rows, vc, b32,
                                          TOPK_TILE_COLS);
                        neon_scan_u32_dist_rows(b32, rows, vc, TOPK_TILE_COLS,
                                                (uint32_t)(jc + off), cap,
                                                sts + r0, thr + r0);
                    }
                }
            }
        }
    }
}

static void topk_nsplit_worker(void *ctx, uint32_t tid)
{
    topk_nsplit_job *j = ctx;
    if (j->hpe > 0u && j->at_once != j->live) {
        if (tid == 0u) {
            for (uint32_t e = 0; e < j->parts; e++) {
                topk_nsplit_run_range(
                    j, j->b_rings + (size_t)e * 2u * j->panel_words,
                    j->l1_bufs, j->c0[e], j->c1[e], j->cap[e],
                    j->part_keys + (size_t)e * j->part_stride_keys);
            }
        }
        return;
    }

    if (j->hpe == 0u) {
        if (tid < j->parts) {
            topk_nsplit_run_range(
                j, j->b_rings + (size_t)tid * j->panel_words,
                j->l1_bufs + (size_t)tid * j->l1_stride_bytes, j->c0[tid],
                j->c1[tid], j->cap[tid],
                j->part_keys + (size_t)tid * j->part_stride_keys);
        }
        return;
    }

    const uint32_t eng = tid < 2u ? tid : (tid - 2u) / j->hpe;
    const size_t c0 = j->c0[eng];
    const size_t c1 = j->c1[eng];
    const size_t nc = j->nc;
    const size_t kw = j->k_words;
    const size_t estrips = (c1 - c0 + nc - 1u) / nc;
    uint32_t *ring = j->b_rings + (size_t)eng * 2u * j->panel_words;

    if (tid >= 2u) {
        const uint32_t slice = (tid - 2u) % j->hpe;
        for (size_t s = 0; s < estrips; s++) {
            if (s >= 2u) {
                wait_ge_size(&j->eng_done[eng].v, s - 1u);
            }
            const size_t jc = c0 + s * nc;
            const size_t snc = c1 - jc < nc ? c1 - jc : nc;
            const size_t slot = s & 1u;
            size_t lo, hi;
            panel0_slice(snc, slice, j->hpe, j->b_width, &lo, &hi);
            if (lo < hi) {
                pack_u32_neon_panel(j->b + (jc + lo) * kw, kw, hi - lo, 0u, kw,
                                    j->b_width, j->has_rem, j->last_mask,
                                    ring + slot * j->panel_words + lo * kw);
            }
            if (atomic_fetch_add_explicit(&j->col_pack_cnt[eng][slot].v, 1u,
                                          memory_order_acq_rel) +
                    1u ==
                j->hpe) {
                atomic_store_explicit(&j->col_pack_cnt[eng][slot].v, 0u,
                                      memory_order_relaxed);
                atomic_store_explicit(&j->col_ready[eng][slot].v, s + 1u,
                                      memory_order_release);
            }
        }
        return;
    }

    const uint32_t cap = j->cap[eng];
    uint8_t *l1_buf = j->l1_bufs + (size_t)eng * j->l1_stride_bytes;
    uint64_t *kbase = j->part_keys + (size_t)eng * j->part_stride_keys;
    topk_state sts[48];
    uint32_t thr[48];
    for (size_t r = 0; r < j->m; r++) {
        sts[r] = (topk_state){kbase + r * cap, cap, 0u, UINT32_MAX};
        thr[r] = j->use_u16 ? 0u : UINT32_MAX;
    }

    const size_t step = j->use_u16 ? TOPK_L1_COLS : TOPK_TILE_COLS;
    for (size_t s = 0; s < estrips; s++) {
        const size_t jc = c0 + s * nc;
        const size_t snc = c1 - jc < nc ? c1 - jc : nc;
        const size_t slot = s & 1u;
        wait_ge_size(&j->col_ready[eng][slot].v, s + 1u);
        const uint32_t *panel = ring + slot * j->panel_words;
        if (j->use_wide) {
            for (size_t off = 0; off < snc; off += step) {
                const size_t vc = snc - off < step ? snc - off : step;
                if (j->use_u16) {
                    uint16_t *b16 = (uint16_t *)l1_buf;
                    sme_drain_16x_u16(j->ap, panel + off * kw, kw, vc, b16,
                                      TOPK_L1_STRIDE);
                    neon_scan_u16_rows(b16, 0u, (uint32_t)j->m, vc,
                                       TOPK_L1_STRIDE, (uint32_t)(jc + off),
                                       j->init_ham, cap, sts, thr);
                } else {
                    uint32_t *b32 = (uint32_t *)l1_buf;
                    sme_drain_16x_u32(j->ap, panel + off * kw, kw, j->init_ham,
                                      (uint32_t)j->m, vc, b32, TOPK_TILE_COLS);
                    neon_scan_u32_dist_rows(b32, (uint32_t)j->m, vc,
                                            TOPK_TILE_COLS,
                                            (uint32_t)(jc + off), cap, sts,
                                            thr);
                }
            }
        } else {
            const size_t nblk = (j->m + SQUARE - 1u) / SQUARE;
            for (size_t blk = 0; blk < nblk; blk++) {
                const size_t r0 = blk * SQUARE;
                const uint32_t rows =
                    (uint32_t)(j->m - r0 < SQUARE ? j->m - r0 : SQUARE);
                const uint32_t *ap_blk = j->ap + blk * SQUARE * kw;
                for (size_t off = 0; off < snc; off += step) {
                    const size_t vc = snc - off < step ? snc - off : step;
                    if (j->use_u16) {
                        uint16_t *b16 = (uint16_t *)l1_buf;
                        sme_drain_32x_u16(ap_blk, panel + off * kw, kw, vc, b16,
                                          TOPK_L1_STRIDE);
                        neon_scan_u16_rows(b16, 0u, rows, vc, TOPK_L1_STRIDE,
                                           (uint32_t)(jc + off), j->init_ham,
                                           cap, sts + r0, thr + r0);
                    } else {
                        uint32_t *b32 = (uint32_t *)l1_buf;
                        sme_drain_32x_u32(ap_blk, panel + off * kw, kw,
                                          j->init_ham, rows, vc, b32,
                                          TOPK_TILE_COLS);
                        neon_scan_u32_dist_rows(b32, rows, vc, TOPK_TILE_COLS,
                                                (uint32_t)(jc + off), cap,
                                                sts + r0, thr + r0);
                    }
                }
            }
        }
        atomic_store_explicit(&j->eng_done[eng].v, s + 1u,
                              memory_order_release);
    }
}

static bm_status topk_run_nsplit(const uint32_t *a, const uint32_t *b,
                                 void *out_val, uint32_t *out_idx, size_t m,
                                 size_t n, size_t k_bits, size_t k_words,
                                 size_t topk, int has_rem, uint32_t last_mask,
                                 int is_bipolar, uint32_t threads)
{
    const int use_wide = m <= TILE;
    const uint32_t b_width = use_wide ? WIDE_COLS : SQUARE;
    const int use_u16 = k_words <= TOPK_U16_MAX_KW;
    const size_t wblks = (n + b_width - 1u) / b_width;
    const uint32_t parts = (threads != 1u && wblks >= 2u) ? 2u : 1u;

    size_t c0[2] = {0u, 0u}, c1[2] = {n, 0u};
    uint32_t cap[2] = {(uint32_t)topk, 0u};
    if (parts == 2u) {
        const size_t half = (wblks / 2u) * b_width;
        c0[0] = 0u;
        c1[0] = half;
        c0[1] = half;
        c1[1] = n;
        cap[0] = (uint32_t)(half < topk ? half : topk);
        cap[1] = (uint32_t)(n - half < topk ? n - half : topk);
    }

    const size_t eng_max_c =
        parts == 2u ? ((c1[0] - c0[0] > c1[1] - c0[1]) ? (c1[0] - c0[0])
                                                       : (c1[1] - c0[1]))
                    : n;
    const double b_bytes = (double)n * (double)k_words * 4.0;
    const uint32_t pcores = perf_core_count();
    uint32_t hpe = 0u;
    size_t nc = (524288u / k_words) & ~(size_t)(TOPK_TILE_COLS - 1u);
    if (nc < TOPK_TILE_COLS) {
        nc = TOPK_TILE_COLS;
    }
    if (nc > eng_max_c) {
        nc = eng_max_c;
    }

    if (parts == 2u && n >= 2048u && b_bytes >= (double)(256u << 10) &&
        pcores >= 6u && (threads == 0u || threads >= 4u)) {
        const uint32_t max_t =
            threads == 0u ? (pcores < 8u ? pcores : 8u) : threads;
        const uint32_t room = max_t > 2u ? max_t - 2u : 0u;
        hpe = room >= 6u ? 3u : (room >= 4u ? 2u : (room >= 2u ? 1u : 0u));
        if (hpe > 0u) {
            size_t tnc = (131072u / k_words) & ~(size_t)(TOPK_TILE_COLS - 1u);
            if (tnc < TOPK_TILE_COLS) {
                tnc = TOPK_TILE_COLS;
            }
            if (tnc > 8192u) {
                tnc = 8192u;
            }
            if (tnc > eng_max_c) {
                tnc = eng_max_c;
            }
            const size_t estrips = (eng_max_c + tnc - 1u) / tnc;
            if (estrips < 2u) {
                hpe = 0u;
            } else {
                nc = tnc;
            }
        }
    }

    const size_t a_blocks = use_wide ? 1u : (m + SQUARE - 1u) / SQUARE;
    const size_t a_width = use_wide ? TILE : SQUARE;
    const size_t ap_bytes =
        topk_align128(a_blocks * a_width * k_words * sizeof(uint32_t));
    const size_t panel_cols =
        ((nc + b_width - 1u) / b_width) * b_width;
    const size_t panel_words = panel_cols * k_words;
    const size_t b_slots_per_eng = hpe > 0u ? 2u : 1u;
    const size_t b_bytes_alloc = topk_align128(
        (size_t)parts * b_slots_per_eng * panel_words * sizeof(uint32_t));
    const size_t l1_rows = use_wide ? TILE : SQUARE;
    const size_t l1_elem = use_u16 ? (l1_rows * TOPK_L1_STRIDE * sizeof(uint16_t))
                                   : (l1_rows * TOPK_TILE_COLS * sizeof(uint32_t));
    const size_t l1_stride_bytes = topk_align128(l1_elem);
    const size_t l1_total_bytes = l1_stride_bytes * parts;
    const size_t part_stride_keys = m * topk;
    const size_t keys_bytes =
        topk_align128((size_t)parts * part_stride_keys * sizeof(uint64_t));
    const size_t merge_bytes =
        parts == 2u ? topk_align128(topk * sizeof(uint64_t)) : 0u;

    scratch_lease lease = scratch_acquire(
        ap_bytes + b_bytes_alloc + l1_total_bytes + keys_bytes + merge_bytes);
    if (lease.ptr == NULL) {
        return BM_ERR_MEMORY;
    }

    uint8_t *ptr = (uint8_t *)lease.ptr;
    uint32_t *ap = (uint32_t *)ptr;
    ptr += ap_bytes;
    uint32_t *b_rings = (uint32_t *)ptr;
    ptr += b_bytes_alloc;
    uint8_t *l1_bufs = ptr;
    ptr += l1_total_bytes;
    uint64_t *part_keys = (uint64_t *)ptr;
    ptr += keys_bytes;
    uint64_t *merge_buf = parts == 2u ? (uint64_t *)ptr : NULL;

    pack_u32_neon_panel(a, k_words, m, 0u, k_words, a_width, has_rem, last_mask,
                        ap);

    const uint32_t live = parts + parts * hpe;
    topk_nsplit_job job = {
        .a = a,
        .b = b,
        .out_val = out_val,
        .out_idx = out_idx,
        .ap = ap,
        .b_rings = b_rings,
        .l1_bufs = l1_bufs,
        .part_keys = part_keys,
        .m = m,
        .n = n,
        .k_bits = k_bits,
        .k_words = k_words,
        .nc = nc,
        .topk = topk,
        .panel_words = panel_words,
        .l1_stride_bytes = l1_stride_bytes,
        .part_stride_keys = part_stride_keys,
        .init_ham = (uint32_t)(32ull * (uint64_t)k_words),
        .last_mask = last_mask,
        .b_width = b_width,
        .has_rem = has_rem,
        .is_bipolar = is_bipolar,
        .use_wide = use_wide,
        .use_u16 = use_u16,
        .parts = parts,
        .hpe = hpe,
        .live = live,
        .at_once = 0u,
        .c0 = {c0[0], c0[1]},
        .c1 = {c1[0], c1[1]},
        .cap = {cap[0], cap[1]},
    };
    for (uint32_t e = 0; e < 2u; e++) {
        atomic_init(&job.eng_done[e].v, 0u);
        for (uint32_t s = 0; s < 2u; s++) {
            atomic_init(&job.col_ready[e][s].v, 0u);
            atomic_init(&job.col_pack_cnt[e][s].v, 0u);
        }
    }

    if (live == 1u) {
        job.at_once = 1u;
        topk_nsplit_worker(&job, 0u);
    } else {
        bm_sme_pool_run_report(topk_nsplit_worker, &job, live, &job.at_once);
    }

    if (parts == 1u) {
        for (size_t r = 0; r < m; r++) {
            uint64_t *keys = part_keys + r * cap[0];
            heap4_sort_asc(keys, cap[0]);
            topk_write_sorted(keys, topk, k_bits, is_bipolar,
                              (uint32_t *)out_val + r * topk,
                              out_idx + r * topk);
        }
    } else {
        const uint64_t *k0 = part_keys;
        const uint64_t *k1 = part_keys + part_stride_keys;
        for (size_t r = 0; r < m; r++) {
            topk_state dst = {merge_buf, (uint32_t)topk, 0u, UINT32_MAX};
            for (uint32_t u = 0; u < cap[0]; u++) {
                heap4_push_key(&dst, k0[r * cap[0] + u]);
            }
            for (uint32_t u = 0; u < cap[1]; u++) {
                heap4_push_key(&dst, k1[r * cap[1] + u]);
            }
            heap4_sort_asc(merge_buf, (uint32_t)topk);
            topk_write_sorted(merge_buf, topk, k_bits, is_bipolar,
                              (uint32_t *)out_val + r * topk,
                              out_idx + r * topk);
        }
    }

    scratch_release(&lease);
    return BM_OK;
}

// ============================================================================
// Single-pass Path 5: Core Batch M-row-split SME2 (m >= 49, k_words <= KCMAX)
//   5A: Async 2-SME producers + 2..6 normal-mode NEON consumers + 1..4 B-packers
//       over a 32-slot PAD_STRIDE=288 uint16 ring + 4-slot B-panel ring.
//   5B: Barrier-free / 2-slot B-ring L1D-staged SME2 (explicit threads, small
//       shapes, large k_words > 256, and exact k_words == 2048 uint32 path).
// ============================================================================

typedef struct topk_u16_ring {
    uint16_t data[TOPK_RING_SLOTS][SQUARE * TOPK_PAD_STRIDE]
        __attribute__((aligned(128)));
    uint32_t blk_id[TOPK_RING_SLOTS];
    uint32_t j_base[TOPK_RING_SLOTS];
    uint16_t valid_cols[TOPK_RING_SLOTS];
    uint8_t valid_rows[TOPK_RING_SLOTS];
    padded_atomic_u64 prod_seq;
    padded_atomic_u64 cons_done[TOPK_MAX_CONS];
} topk_u16_ring;

typedef struct topk_v7_job {
    const uint32_t *a;
    const uint32_t *b;
    void *out_val;
    uint32_t *out_idx;
    uint32_t *ap;
    uint32_t *b_ring;
    topk_u16_ring *rings;
    uint8_t *cons_mem;
    size_t cons_stride;
    size_t mb, n, k_bits, k_words, sc, nstrips, total_chunks, pwords, topk;
    size_t blocks, b_mid;
    uint32_t init_ham, last_mask;
    int has_rem, is_bipolar, do_pair;
    uint32_t ncons, npack, live, at_once;
    uint32_t role[BM_SME_MAX_THREADS];
    padded_atomic_u32 pair_arrived;
    padded_atomic_u32 ping_turn;
    padded_atomic_u32 ping_val;
    padded_atomic_u32 roles_ready;
    padded_atomic_size b_ready[TOPK_B_SLOTS];
    padded_atomic_size eng_b_done[2];
    padded_atomic_u32 b_pack_cnt[TOPK_B_SLOTS];
} topk_v7_job;

static void topk_square_serial_l1(const uint32_t *ap_base, const uint32_t *b,
                                  void *out_val, uint32_t *out_idx, size_t mb,
                                  size_t n, size_t k_bits, size_t kw, size_t sc,
                                  size_t topk, uint32_t init_ham, int has_rem,
                                  uint32_t last_mask, int is_bipolar,
                                  int use_u16, int b_prepacked,
                                  uint32_t *bp_buf, uint8_t *l1_buf,
                                  uint64_t *keys_buf, size_t b0, size_t b1)
{
    const size_t nloc = b1 - b0;
    const size_t nstrips = (n + sc - 1u) / sc;
    const size_t step = use_u16 ? TOPK_L1_COLS : TOPK_TILE_COLS;
    const size_t q_total = nloc * SQUARE;
    topk_state *sts = NULL;
    uint32_t *thr = NULL;
    topk_state stack_sts[512];
    uint32_t stack_thr[512];
    int heap_meta = 0;
    if (q_total <= 512u) {
        sts = stack_sts;
        thr = stack_thr;
    } else {
        sts = malloc(q_total * sizeof(topk_state));
        thr = malloc(q_total * sizeof(uint32_t));
        if (sts == NULL || thr == NULL) {
            free(sts);
            free(thr);
            for (size_t blk = b0; blk < b1; blk++) {
                const size_t r0 = blk * SQUARE;
                const uint32_t rows =
                    (uint32_t)(mb - r0 < SQUARE ? mb - r0 : SQUARE);
                for (uint32_t r = 0; r < rows; r++) {
                    stack_sts[r] = (topk_state){keys_buf + (size_t)r * topk,
                                                (uint32_t)topk, 0u, UINT32_MAX};
                    stack_thr[r] = use_u16 ? 0u : UINT32_MAX;
                }
                const uint32_t *ap = ap_base + blk * SQUARE * kw;
                for (size_t s = 0; s < nstrips; s++) {
                    const size_t jc = s * sc;
                    const size_t snc = n - jc < sc ? n - jc : sc;
                    if (!b_prepacked) {
                        pack_u32_neon_panel(b + jc * kw, kw, snc, 0u, kw,
                                            SQUARE, has_rem, last_mask, bp_buf);
                    }
                    for (size_t off = 0; off < snc; off += step) {
                        const size_t vc = snc - off < step ? snc - off : step;
                        if (use_u16) {
                            uint16_t *b16 = (uint16_t *)l1_buf;
                            sme_drain_32x_u16(ap, bp_buf + off * kw, kw, vc,
                                              b16, TOPK_L1_STRIDE);
                            neon_scan_u16_rows(
                                b16, 0u, rows, vc, TOPK_L1_STRIDE,
                                (uint32_t)(jc + off), init_ham, (uint32_t)topk,
                                stack_sts, stack_thr);
                        } else {
                            uint32_t *b32 = (uint32_t *)l1_buf;
                            sme_drain_32x_u32(ap, bp_buf + off * kw, kw,
                                              init_ham, rows, vc, b32,
                                              TOPK_TILE_COLS);
                            neon_scan_u32_dist_rows(
                                b32, rows, vc, TOPK_TILE_COLS,
                                (uint32_t)(jc + off), (uint32_t)topk, stack_sts,
                                stack_thr);
                        }
                    }
                }
                for (uint32_t r = 0; r < rows; r++) {
                    uint64_t *kptr = keys_buf + (size_t)r * topk;
                    heap4_sort_asc(kptr, (uint32_t)topk);
                    topk_write_sorted(kptr, topk, k_bits, is_bipolar,
                                      (uint32_t *)out_val + (r0 + r) * topk,
                                      out_idx + (r0 + r) * topk);
                }
            }
            return;
        }
        heap_meta = 1;
    }

    for (size_t i = 0; i < q_total; i++) {
        sts[i] = (topk_state){keys_buf + i * topk, (uint32_t)topk, 0u,
                              UINT32_MAX};
        thr[i] = use_u16 ? 0u : UINT32_MAX;
    }

    for (size_t s = 0; s < nstrips; s++) {
        const size_t jc = s * sc;
        const size_t snc = n - jc < sc ? n - jc : sc;
        if (!b_prepacked) {
            pack_u32_neon_panel(b + jc * kw, kw, snc, 0u, kw, SQUARE, has_rem,
                                last_mask, bp_buf);
        }
        for (size_t blk = b0; blk < b1; blk++) {
            const size_t r0 = blk * SQUARE;
            const uint32_t rows =
                (uint32_t)(mb - r0 < SQUARE ? mb - r0 : SQUARE);
            const size_t loc = blk - b0;
            const uint32_t *ap = ap_base + blk * SQUARE * kw;
            for (size_t off = 0; off < snc; off += step) {
                const size_t vc = snc - off < step ? snc - off : step;
                if (use_u16) {
                    uint16_t *b16 = (uint16_t *)l1_buf;
                    sme_drain_32x_u16(ap, bp_buf + off * kw, kw, vc, b16,
                                      TOPK_L1_STRIDE);
                    neon_scan_u16_rows(b16, 0u, rows, vc, TOPK_L1_STRIDE,
                                       (uint32_t)(jc + off), init_ham,
                                       (uint32_t)topk, sts + loc * SQUARE,
                                       thr + loc * SQUARE);
                } else {
                    uint32_t *b32 = (uint32_t *)l1_buf;
                    sme_drain_32x_u32(ap, bp_buf + off * kw, kw, init_ham, rows,
                                      vc, b32, TOPK_TILE_COLS);
                    neon_scan_u32_dist_rows(b32, rows, vc, TOPK_TILE_COLS,
                                            (uint32_t)(jc + off),
                                            (uint32_t)topk, sts + loc * SQUARE,
                                            thr + loc * SQUARE);
                }
            }
        }
    }

    for (size_t blk = b0; blk < b1; blk++) {
        const size_t r0 = blk * SQUARE;
        const uint32_t rows = (uint32_t)(mb - r0 < SQUARE ? mb - r0 : SQUARE);
        const size_t loc = blk - b0;
        for (uint32_t r = 0; r < rows; r++) {
            uint64_t *kptr = keys_buf + (loc * SQUARE + r) * topk;
            heap4_sort_asc(kptr, (uint32_t)topk);
            topk_write_sorted(kptr, topk, k_bits, is_bipolar,
                              (uint32_t *)out_val + (r0 + r) * topk,
                              out_idx + (r0 + r) * topk);
        }
    }

    if (heap_meta) {
        free(sts);
        free(thr);
    }
}

#if !(defined(__has_feature) && __has_feature(thread_sanitizer))
// Single-entry continuous streaming SME2 producer for Release/Debug/ASan:
// enters streaming mode ONCE for the entire corpus scan (eliminating ~560 ns
// per-batch SMSTART/SMSTOP overhead across thousands of tiles). Uses only
// inline acquire/release loads/stores and yield, with zero external calls.
__attribute__((noinline)) __arm_locally_streaming __arm_new("za")
static void sme_prod_u16_ring_stream(const uint32_t *ap_base,
                                     const uint32_t *b_ring, size_t mb,
                                     size_t n, size_t b0, size_t b1,
                                     size_t nstrips, size_t sc, size_t kw,
                                     size_t pwords, uint32_t ncons,
                                     padded_atomic_size *b_ready,
                                     _Atomic size_t *eng_b_done,
                                     topk_u16_ring *rg)
{
    uint64_t seq = 0u;
    for (size_t s = 0; s < nstrips; s++) {
        const size_t bslot = s & (TOPK_B_SLOTS - 1u);
        while (atomic_load_explicit(&b_ready[bslot].v, memory_order_acquire) <=
               s) {
            __asm__ volatile("yield");
        }
        const uint32_t *panel = b_ring + bslot * pwords;
        const size_t jc = s * sc;
        const size_t snc = n - jc < sc ? n - jc : sc;
        for (size_t blk = b0; blk < b1; blk++) {
            const uint32_t *ap = ap_base + blk * SQUARE * kw;
            const uint32_t loc_blk = (uint32_t)(blk - b0);
            const uint8_t vrows =
                (uint8_t)(mb - blk * SQUARE < SQUARE ? mb - blk * SQUARE
                                                     : SQUARE);
            for (size_t off = 0; off < snc; off += TOPK_TILE_COLS) {
                if (seq >= TOPK_RING_SLOTS) {
                    const uint64_t need = seq - TOPK_RING_SLOTS + 1u;
                    for (uint32_t c = 0; c < ncons; c++) {
                        while (atomic_load_explicit(&rg->cons_done[c].v,
                                                    memory_order_acquire) <
                               need) {
                            __asm__ volatile("yield");
                        }
                    }
                }
                const size_t vc =
                    snc - off < TOPK_TILE_COLS ? snc - off : TOPK_TILE_COLS;
                const uint32_t rslot = (uint32_t)(seq & (TOPK_RING_SLOTS - 1u));
                uint16_t *buf16 = rg->data[rslot];
                const uint32_t *bp_chunk = panel + off * kw;
                for (size_t jj = 0; jj < vc; jj += SQUARE) {
                    bmopa_32x32_zero(ap, bp_chunk + jj * kw, kw);
                    drain_za_32x32_u16(buf16, jj, TOPK_PAD_STRIDE);
                }
                rg->blk_id[rslot] = loc_blk;
                rg->j_base[rslot] = (uint32_t)(jc + off);
                rg->valid_cols[rslot] = (uint16_t)vc;
                rg->valid_rows[rslot] = vrows;
                seq++;
                atomic_store_explicit(&rg->prod_seq.v, seq,
                                      memory_order_release);
            }
        }
        atomic_store_explicit(eng_b_done, s + 1u, memory_order_release);
    }
}
#endif

#if !(defined(__has_feature) && __has_feature(thread_sanitizer))
static inline uint64_t topk_cntvct(void)
{
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
}
#endif

static void topk_v7_worker(void *ctx, uint32_t tid)
{
    topk_v7_job *j = ctx;
    if (j->at_once != j->live) {
        if (tid == 0u) {
            topk_square_serial_l1(
                j->ap, j->b, j->out_val, j->out_idx, j->mb, j->n, j->k_bits,
                j->k_words, j->sc, j->topk, j->init_ham, j->has_rem,
                j->last_mask, j->is_bipolar, 1, 0, j->b_ring,
                (uint8_t *)j->rings[0].data[0], (uint64_t *)j->cons_mem, 0u,
                j->blocks);
        }
        return;
    }

    const size_t sc = j->sc;
    const size_t kw = j->k_words;
    const size_t nstrips = j->nstrips;
    const size_t pwords = j->pwords;

    // Role encoding:
    //   0           : SME2 producer 0
    //   1           : SME2 producer 1
    //   10 + sub    : NEON consumer `sub` paired with engine 0
    //   20 + sub    : NEON consumer `sub` paired with engine 1
    //   30 + psl    : NEON B-panel packer `psl`
    uint32_t role;
#if !(defined(__has_feature) && __has_feature(thread_sanitizer))
    if (j->do_pair) {
        atomic_fetch_add_explicit(&j->pair_arrived.v, 1u, memory_order_acq_rel);
        while (atomic_load_explicit(&j->pair_arrived.v, memory_order_acquire) <
               j->live) {
            __asm__ volatile("yield");
        }
        if (tid == 0u) {
            uint64_t lat[BM_SME_MAX_THREADS];
            lat[0] = 0u;
            for (uint32_t peer = 1u; peer < j->live; peer++) {
                atomic_store_explicit(&j->ping_val.v, 0u, memory_order_relaxed);
                atomic_store_explicit(&j->ping_turn.v, peer,
                                      memory_order_release);
                uint64_t t0 = 0u;
                for (uint32_t it = 0u; it < 20u; it++) {
                    if (it == 4u) {
                        t0 = topk_cntvct();
                    }
                    atomic_store_explicit(&j->ping_val.v, 2u * it + 1u,
                                          memory_order_release);
                    while (atomic_load_explicit(&j->ping_val.v,
                                                memory_order_acquire) !=
                           2u * it + 2u) {
                    }
                }
                lat[peer] = topk_cntvct() - t0;
            }
            atomic_store_explicit(&j->ping_turn.v, j->live,
                                  memory_order_release);

            // Normalize ping-pong latency (16 iterations) to nanoseconds via
            // cntfrq_el0 so classification is portable across 24 MHz and 1 GHz
            // Apple Silicon timers:
            //   < 2400 ns        -> same P-cluster as tid=0 (clA, ~1250 ns)
            //   2400 .. 5500 ns  -> opposite P-cluster (clB, ~3900 ns)
            //   >= 5500 ns       -> E-core / preempted (clE)
            uint64_t freq = 0u;
            __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
            if (freq == 0u) {
                freq = 1000000000ull;
            }
            uint32_t clA[BM_SME_MAX_THREADS], clB[BM_SME_MAX_THREADS],
                clE[BM_SME_MAX_THREADS];
            uint32_t nA = 0u, nB = 0u, nE = 0u;
            clA[nA++] = 0u;
            for (uint32_t t = 1u; t < j->live; t++) {
                const uint64_t ns = (lat[t] * 1000000000ull) / freq;
                if (ns < 2400ull) {
                    clA[nA++] = t;
                } else if (ns < 5500ull) {
                    clB[nB++] = t;
                } else {
                    clE[nE++] = t;
                }
            }
            uint32_t ia = 0u, ib = 0u, ie = 0u;
            j->role[clA[ia++]] = 0u;
            const uint32_t p1 =
                ib < nB ? clB[ib++] : (ia < nA ? clA[ia++] : clE[ie++]);
            j->role[p1] = 1u;
            for (uint32_t c = 0u; c < j->ncons; c++) {
                const uint32_t t =
                    ia < nA ? clA[ia++] : (ib < nB ? clB[ib++] : clE[ie++]);
                j->role[t] = 10u + c;
            }
            for (uint32_t c = 0u; c < j->ncons; c++) {
                const uint32_t t =
                    ib < nB ? clB[ib++] : (ia < nA ? clA[ia++] : clE[ie++]);
                j->role[t] = 20u + c;
            }
            for (uint32_t p = 0u; p < j->npack; p++) {
                uint32_t t;
                if (ia < nA && ((p & 1u) == 0u || ib >= nB)) {
                    t = clA[ia++];
                } else if (ib < nB) {
                    t = clB[ib++];
                } else {
                    t = clE[ie++];
                }
                j->role[t] = 30u + p;
            }
            atomic_store_explicit(&j->roles_ready.v, 1u, memory_order_release);
        } else {
            while (atomic_load_explicit(&j->ping_turn.v, memory_order_acquire) <
                   tid) {
                __asm__ volatile("yield");
            }
            if (atomic_load_explicit(&j->ping_turn.v, memory_order_acquire) ==
                tid) {
                for (uint32_t it = 0u; it < 20u; it++) {
                    while (atomic_load_explicit(&j->ping_val.v,
                                                memory_order_acquire) !=
                           2u * it + 1u) {
                    }
                    atomic_store_explicit(&j->ping_val.v, 2u * it + 2u,
                                          memory_order_release);
                }
            }
            while (atomic_load_explicit(&j->roles_ready.v,
                                        memory_order_acquire) == 0u) {
                __asm__ volatile("yield");
            }
        }
        role = j->role[tid];
    } else
#endif
    {
        const uint32_t p0_cnt = j->npack / 2u;
        const uint32_t half = 1u + j->ncons + p0_cnt;
        if (tid == 0u) {
            role = 0u;
        } else if (tid == half) {
            role = 1u;
        } else if (tid >= 1u && tid <= j->ncons) {
            role = 10u + (tid - 1u);
        } else if (tid >= half + 1u && tid <= half + j->ncons) {
            role = 20u + (tid - half - 1u);
        } else {
            const uint32_t psl =
                tid < half ? (tid - 1u - j->ncons)
                           : (p0_cnt + (tid - half - 1u - j->ncons));
            role = 30u + psl;
        }
    }

    // Role 1: Normal-mode NEON B-packers feeding the 4-slot B-panel ring.
    if (role >= 30u) {
        const uint32_t psl = role - 30u;
        for (size_t s = 0; s < nstrips; s++) {
            if (s >= TOPK_B_SLOTS) {
                const size_t need = s - TOPK_B_SLOTS + 1u;
                wait_ge_size(&j->eng_b_done[0].v, need);
                wait_ge_size(&j->eng_b_done[1].v, need);
            }
            const size_t slot = s & (TOPK_B_SLOTS - 1u);
            const size_t jc = s * sc;
            const size_t snc = j->n - jc < sc ? j->n - jc : sc;
            size_t lo, hi;
            panel0_slice(snc, psl, j->npack, SQUARE, &lo, &hi);
            if (lo < hi) {
                pack_u32_neon_panel(j->b + (jc + lo) * kw, kw, hi - lo, 0u, kw,
                                    SQUARE, j->has_rem, j->last_mask,
                                    j->b_ring + slot * pwords + lo * kw);
            }
            if (atomic_fetch_add_explicit(&j->b_pack_cnt[slot].v, 1u,
                                          memory_order_acq_rel) +
                    1u ==
                j->npack) {
                atomic_store_explicit(&j->b_pack_cnt[slot].v, 0u,
                                      memory_order_relaxed);
                atomic_store_explicit(&j->b_ready[slot].v, s + 1u,
                                      memory_order_release);
            }
        }
        return;
    }

    // Role 2: 2 SME2 BMOPA producers draining into private 32-slot u16 rings.
    if (role < 2u) {
        const uint32_t prod_eng = role;
        const size_t b0 = prod_eng == 0u ? 0u : j->b_mid;
        const size_t b1 = prod_eng == 0u ? j->b_mid : j->blocks;
        topk_u16_ring *rg = &j->rings[prod_eng];
#if !(defined(__has_feature) && __has_feature(thread_sanitizer))
        sme_prod_u16_ring_stream(j->ap, j->b_ring, j->mb, j->n, b0, b1, nstrips,
                                 sc, kw, pwords, j->ncons, j->b_ready,
                                 &j->eng_b_done[prod_eng].v, rg);
#else
        uint64_t seq = 0u;
        for (size_t s = 0; s < nstrips; s++) {
            const size_t bslot = s & (TOPK_B_SLOTS - 1u);
            wait_ge_size(&j->b_ready[bslot].v, s + 1u);
            const uint32_t *panel = j->b_ring + bslot * pwords;
            const size_t jc = s * sc;
            const size_t snc = j->n - jc < sc ? j->n - jc : sc;
            const size_t chunks =
                (snc + TOPK_TILE_COLS - 1u) / TOPK_TILE_COLS;
            for (size_t blk = b0; blk < b1; blk++) {
                const uint32_t *ap = j->ap + blk * SQUARE * kw;
                const uint32_t loc_blk = (uint32_t)(blk - b0);
                const uint8_t vrows =
                    (uint8_t)(j->mb - blk * SQUARE < SQUARE
                                  ? j->mb - blk * SQUARE
                                  : SQUARE);
                size_t ci = 0u;
                while (ci < chunks) {
                    uint64_t min_done = UINT64_MAX;
                    for (uint32_t c = 0; c < j->ncons; c++) {
                        const uint64_t d = atomic_load_explicit(
                            &rg->cons_done[c].v, memory_order_acquire);
                        if (d < min_done) {
                            min_done = d;
                        }
                    }
                    if (seq - min_done >= TOPK_RING_SLOTS) {
                        const uint64_t need = seq - TOPK_RING_SLOTS + 1u;
                        min_done = UINT64_MAX;
                        for (uint32_t c = 0; c < j->ncons; c++) {
                            topk_wait_ge_u64(&rg->cons_done[c].v, need);
                            const uint64_t d = atomic_load_explicit(
                                &rg->cons_done[c].v, memory_order_acquire);
                            if (d < min_done) {
                                min_done = d;
                            }
                        }
                    }
                    const uint64_t avail = TOPK_RING_SLOTS - (seq - min_done);
                    uint32_t batch = seq == 0u ? 1u : TOPK_RING_BATCH;
                    if ((uint64_t)batch > avail) {
                        batch = (uint32_t)avail;
                    }
                    if ((size_t)batch > chunks - ci) {
                        batch = (uint32_t)(chunks - ci);
                    }
                    const size_t off0 = ci * TOPK_TILE_COLS;
                    sme_drain_32x_u16_ring_batch(ap, panel, off0, snc, kw,
                                                 rg->data, seq, batch);
                    for (uint32_t b = 0; b < batch; b++) {
                        const size_t off = off0 + (size_t)b * TOPK_TILE_COLS;
                        const size_t vc = snc - off < TOPK_TILE_COLS
                                              ? snc - off
                                              : TOPK_TILE_COLS;
                        const uint32_t rslot =
                            (uint32_t)((seq + b) & (TOPK_RING_SLOTS - 1u));
                        rg->blk_id[rslot] = loc_blk;
                        rg->j_base[rslot] = (uint32_t)(jc + off);
                        rg->valid_cols[rslot] = (uint16_t)vc;
                        rg->valid_rows[rslot] = vrows;
                    }
                    seq += batch;
                    ci += batch;
                    atomic_store_explicit(&rg->prod_seq.v, seq,
                                          memory_order_release);
                }
            }
            atomic_store_explicit(&j->eng_b_done[prod_eng].v, s + 1u,
                                  memory_order_release);
        }
#endif
        return;
    }

    // Role 3: Normal-mode NEON consumers scanning 32-row chunks via vmaxq_u16.
    const uint32_t eng = role >= 20u ? 1u : 0u;
    const uint32_t sub = role - (eng ? 20u : 10u);
    const uint32_t cid = eng * j->ncons + sub;
    const size_t b0 = eng == 0u ? 0u : j->b_mid;
    const size_t b1 = eng == 0u ? j->b_mid : j->blocks;
    const size_t nloc = b1 - b0;
    const uint32_t r_lo = (sub * SQUARE) / j->ncons;
    const uint32_t r_hi = ((sub + 1u) * SQUARE) / j->ncons;
    const uint32_t nrows = r_hi - r_lo;
    topk_u16_ring *rg = &j->rings[eng];
    const uint64_t total_seq = (uint64_t)j->total_chunks * (uint64_t)nloc;
    const uint32_t k = (uint32_t)j->topk;
    const uint32_t init_ham = j->init_ham;

    uint8_t *cmem = j->cons_mem + (size_t)cid * j->cons_stride;
    const size_t q_cnt = nloc * nrows;
    const size_t h_bytes = topk_align128(q_cnt * k * sizeof(uint64_t));
    const size_t s_bytes = topk_align128(q_cnt * sizeof(topk_state));
    uint64_t *hmem = (uint64_t *)cmem;
    topk_state *sts = (topk_state *)(cmem + h_bytes);
    uint32_t *nxmem = (uint32_t *)(cmem + h_bytes + s_bytes);
    for (size_t i = 0; i < q_cnt; i++) {
        sts[i] = (topk_state){hmem + i * k, k, 0u, UINT32_MAX};
        nxmem[i] = 0u;
    }

    for (uint64_t seq = 0u; seq < total_seq; seq++) {
#if defined(__has_feature) && __has_feature(thread_sanitizer)
        topk_wait_ge_u64(&rg->prod_seq.v, seq + 1u);
#else
        while (atomic_load_explicit(&rg->prod_seq.v, memory_order_acquire) <=
               seq) {
            __asm__ volatile("yield");
        }
#endif
        const uint32_t rslot = (uint32_t)(seq & (TOPK_RING_SLOTS - 1u));
        const uint32_t loc_blk = rg->blk_id[rslot];
        const uint32_t jbase = rg->j_base[rslot];
        const size_t vcols = rg->valid_cols[rslot];
        const uint32_t vrows = rg->valid_rows[rslot];
        const uint32_t ri_end =
            r_hi <= vrows ? nrows : (vrows > r_lo ? vrows - r_lo : 0u);
        if (ri_end > 0u) {
            neon_scan_u16_rows(rg->data[rslot], r_lo, ri_end, vcols,
                               TOPK_PAD_STRIDE, jbase, init_ham, k,
                               sts + (size_t)loc_blk * nrows,
                               nxmem + (size_t)loc_blk * nrows);
        }
        atomic_store_explicit(&rg->cons_done[sub].v, seq + 1u,
                              memory_order_release);
    }

    for (size_t loc = 0; loc < nloc; loc++) {
        const size_t r0 = (b0 + loc) * SQUARE + r_lo;
        for (uint32_t ri = 0; ri < nrows; ri++) {
            const size_t q = r0 + ri;
            if (q >= j->mb) {
                break;
            }
            uint64_t *keys = hmem + (loc * nrows + ri) * k;
            heap4_sort_asc(keys, k);
            topk_write_sorted(keys, j->topk, j->k_bits, j->is_bipolar,
                              (uint32_t *)j->out_val + q * j->topk,
                              j->out_idx + q * j->topk);
        }
    }
}

typedef struct topk_l1_job {
    const uint32_t *a;
    const uint32_t *b;
    void *out_val;
    uint32_t *out_idx;
    uint32_t *ap;
    uint32_t *b_ring;
    uint8_t *l1_bufs;
    uint64_t *keys_mem;
    size_t l1_stride, keys_stride;
    size_t mb, n, k_bits, k_words, sc, nstrips, pwords, topk;
    size_t blocks, b_mid;
    uint32_t init_ham, last_mask;
    int has_rem, is_bipolar, use_u16, b_shared;
    uint32_t parts, npack, live, at_once;
    padded_atomic_size b_ready[2];
    padded_atomic_size eng_b_done[2];
    padded_atomic_u32 b_pack_cnt[2];
} topk_l1_job;

static void topk_l1_worker(void *ctx, uint32_t tid)
{
    topk_l1_job *j = ctx;
    if (j->npack > 0u && j->at_once != j->live) {
        if (tid == 0u) {
            topk_square_serial_l1(j->ap, j->b, j->out_val, j->out_idx, j->mb,
                                  j->n, j->k_bits, j->k_words, j->sc, j->topk,
                                  j->init_ham, j->has_rem, j->last_mask,
                                  j->is_bipolar, j->use_u16, 0, j->b_ring,
                                  j->l1_bufs, j->keys_mem, 0u, j->blocks);
        }
        return;
    }

    if (j->npack == 0u) {
        if (tid >= j->parts) {
            return;
        }
        const size_t b0 =
            j->parts == 1u ? 0u : (tid == 0u ? 0u : j->b_mid);
        const size_t b1 =
            j->parts == 1u ? j->blocks : (tid == 0u ? j->b_mid : j->blocks);
        if (b0 < b1) {
            uint32_t *bp =
                j->b_shared ? j->b_ring : (j->b_ring + (size_t)tid * j->pwords);
            topk_square_serial_l1(
                j->ap, j->b, j->out_val, j->out_idx, j->mb, j->n, j->k_bits,
                j->k_words, j->sc, j->topk, j->init_ham, j->has_rem,
                j->last_mask, j->is_bipolar, j->use_u16, j->b_shared, bp,
                j->l1_bufs + (size_t)tid * j->l1_stride,
                j->keys_mem + (size_t)tid * j->keys_stride, b0, b1);
        }
        return;
    }

    const size_t sc = j->sc;
    const size_t kw = j->k_words;
    const size_t nstrips = j->nstrips;
    const size_t pwords = j->pwords;
    const size_t step = j->use_u16 ? TOPK_L1_COLS : TOPK_TILE_COLS;

    if (tid >= 2u) {
        const uint32_t psl = tid - 2u;
        for (size_t s = 0; s < nstrips; s++) {
            if (s >= 2u) {
                wait_ge_size(&j->eng_b_done[0].v, s - 1u);
                wait_ge_size(&j->eng_b_done[1].v, s - 1u);
            }
            const size_t slot = s & 1u;
            const size_t jc = s * sc;
            const size_t snc = j->n - jc < sc ? j->n - jc : sc;
            size_t lo, hi;
            panel0_slice(snc, psl, j->npack, SQUARE, &lo, &hi);
            if (lo < hi) {
                pack_u32_neon_panel(j->b + (jc + lo) * kw, kw, hi - lo, 0u, kw,
                                    SQUARE, j->has_rem, j->last_mask,
                                    j->b_ring + slot * pwords + lo * kw);
            }
            if (atomic_fetch_add_explicit(&j->b_pack_cnt[slot].v, 1u,
                                          memory_order_acq_rel) +
                    1u ==
                j->npack) {
                atomic_store_explicit(&j->b_pack_cnt[slot].v, 0u,
                                      memory_order_relaxed);
                atomic_store_explicit(&j->b_ready[slot].v, s + 1u,
                                      memory_order_release);
            }
        }
        return;
    }

    const size_t b0 = tid == 0u ? 0u : j->b_mid;
    const size_t b1 = tid == 0u ? j->b_mid : j->blocks;
    const size_t nloc = b1 - b0;
    uint8_t *l1_buf = j->l1_bufs + (size_t)tid * j->l1_stride;
    uint64_t *kbase = j->keys_mem + (size_t)tid * j->keys_stride;
    const size_t q_total = nloc * SQUARE;
    topk_state stack_sts[512];
    uint32_t stack_thr[512];
    topk_state *sts = stack_sts;
    uint32_t *thr = stack_thr;
    int heap_meta = 0;
    if (q_total > 512u) {
        sts = malloc(q_total * sizeof(topk_state));
        thr = malloc(q_total * sizeof(uint32_t));
        if (sts != NULL && thr != NULL) {
            heap_meta = 1;
        } else {
            free(sts);
            free(thr);
            sts = NULL;
            thr = NULL;
        }
    }
    if (sts != NULL) {
        for (size_t i = 0; i < q_total; i++) {
            sts[i] = (topk_state){kbase + i * j->topk, (uint32_t)j->topk, 0u,
                                  UINT32_MAX};
            thr[i] = j->use_u16 ? 0u : UINT32_MAX;
        }
    }
    for (size_t s = 0; s < nstrips; s++) {
        const size_t slot = s & 1u;
        wait_ge_size(&j->b_ready[slot].v, s + 1u);
        const uint32_t *panel = j->b_ring + slot * pwords;
        const size_t jc = s * sc;
        const size_t snc = j->n - jc < sc ? j->n - jc : sc;
        if (sts != NULL) {
            for (size_t blk = b0; blk < b1; blk++) {
                const size_t r0 = blk * SQUARE;
                const uint32_t rows =
                    (uint32_t)(j->mb - r0 < SQUARE ? j->mb - r0 : SQUARE);
                const size_t loc = blk - b0;
                const uint32_t *ap = j->ap + blk * SQUARE * kw;
                for (size_t off = 0; off < snc; off += step) {
                    const size_t vc = snc - off < step ? snc - off : step;
                    if (j->use_u16) {
                        uint16_t *b16 = (uint16_t *)l1_buf;
                        sme_drain_32x_u16(ap, panel + off * kw, kw, vc, b16,
                                          TOPK_L1_STRIDE);
                        neon_scan_u16_rows(b16, 0u, rows, vc, TOPK_L1_STRIDE,
                                           (uint32_t)(jc + off), j->init_ham,
                                           (uint32_t)j->topk,
                                           sts + loc * SQUARE,
                                           thr + loc * SQUARE);
                    } else {
                        uint32_t *b32 = (uint32_t *)l1_buf;
                        sme_drain_32x_u32(ap, panel + off * kw, kw, j->init_ham,
                                          rows, vc, b32, TOPK_TILE_COLS);
                        neon_scan_u32_dist_rows(
                            b32, rows, vc, TOPK_TILE_COLS, (uint32_t)(jc + off),
                            (uint32_t)j->topk, sts + loc * SQUARE,
                            thr + loc * SQUARE);
                    }
                }
            }
        }
        atomic_store_explicit(&j->eng_b_done[tid].v, s + 1u,
                              memory_order_release);
    }
    if (sts != NULL) {
        for (size_t blk = b0; blk < b1; blk++) {
            const size_t r0 = blk * SQUARE;
            const uint32_t rows =
                (uint32_t)(j->mb - r0 < SQUARE ? j->mb - r0 : SQUARE);
            const size_t loc = blk - b0;
            for (uint32_t r = 0; r < rows; r++) {
                uint64_t *kptr = kbase + (loc * SQUARE + r) * j->topk;
                heap4_sort_asc(kptr, (uint32_t)j->topk);
                topk_write_sorted(kptr, j->topk, j->k_bits, j->is_bipolar,
                                  (uint32_t *)j->out_val + (r0 + r) * j->topk,
                                  j->out_idx + (r0 + r) * j->topk);
            }
        }
        if (heap_meta) {
            free(sts);
            free(thr);
        }
    }
}

static bm_status topk_run_square_batch(const uint32_t *a, const uint32_t *b,
                                       void *out_val, uint32_t *out_idx,
                                       size_t mb, size_t n, size_t k_bits,
                                       size_t k_words, size_t topk, int has_rem,
                                       uint32_t last_mask, int is_bipolar,
                                       uint32_t threads)
{
    const size_t blocks = (mb + SQUARE - 1u) / SQUARE;
    const size_t b_mid = blocks / 2u;
    const int use_u16 = k_words <= TOPK_U16_MAX_KW;
    const uint32_t pcores = perf_core_count();
    const double b_bytes = (double)n * (double)k_words * 4.0;
    const double mn = (double)mb * (double)n;

    // Choose strip size sc aligned to TOPK_TILE_COLS = 256 so each B-ring slot
    // stays <= ~2-3 MiB (comfortably L2-resident across 4 slots).
    size_t sc = (524288u / k_words) & ~(size_t)(TOPK_TILE_COLS - 1u);
    if (k_words == 96u) {
        sc = 8192u;
    }
    if (sc < TOPK_TILE_COLS) {
        sc = TOPK_TILE_COLS;
    }
    if (sc > 16384u) {
        sc = 16384u;
    }
    if (sc > n) {
        sc = n;
    }
    const size_t nstrips = (n + sc - 1u) / sc;
    const size_t panel_cols = ((sc + SQUARE - 1u) / SQUARE) * SQUARE;
    const size_t pwords = panel_cols * k_words;

    // Path 5A: Async 2-SME + 2..6 NEON consumer ring + 1..4 B-packers (v7).
    const int allow_v7 =
        use_u16 && k_words <= TOPK_V7_MAX_KW && blocks >= 2u && n >= 2048u &&
        mn >= 262144.0 && pcores >= 8u && BM_SME_MAX_THREADS >= 9u &&
        (threads == 0u || threads >= 8u);

    if (allow_v7) {
        // 8 active threads (2 SME producers + 2 cluster-local NEON consumers +
        // 4 B-packers) exceed one 5-core P-cluster so XNU keeps both P-clusters
        // populated while needing only 2 critical cores per cluster (P + C),
        // guaranteeing intra-cluster L2 locality even under 5+3 splits.
        uint32_t ncons = 1u;
        uint32_t npack = 4u;
        if (k_words < 24u && blocks >= 4u &&
            !(blocks <= 3u && b_bytes >= (double)(4u << 20))) {
            ncons = 2u;
            npack = 2u;
        }
        const uint32_t live = 2u + 2u * ncons + npack;
        const int do_pair = (n >= 4096u && mn * (double)k_bits >= 2.0e10);

        size_t total_chunks = 0u;
        for (size_t s = 0; s < nstrips; s++) {
            const size_t jc = s * sc;
            const size_t snc = n - jc < sc ? n - jc : sc;
            total_chunks += (snc + TOPK_TILE_COLS - 1u) / TOPK_TILE_COLS;
        }

        const size_t ap_bytes =
            topk_align128(blocks * SQUARE * k_words * sizeof(uint32_t));
        const size_t b_ring_bytes =
            topk_align128(TOPK_B_SLOTS * pwords * sizeof(uint32_t));
        const size_t rings_bytes = topk_align128(2u * sizeof(topk_u16_ring));
        const size_t max_nloc =
            (blocks - b_mid > b_mid) ? (blocks - b_mid) : b_mid;
        const size_t max_nrows = (SQUARE + ncons - 1u) / ncons;
        const size_t max_q = max_nloc * max_nrows;
        const size_t cons_stride =
            topk_align128(max_q * topk * sizeof(uint64_t)) +
            topk_align128(max_q * sizeof(topk_state)) +
            topk_align128(max_q * sizeof(uint32_t));
        const size_t fb_keys_bytes =
            topk_align128(blocks * SQUARE * topk * sizeof(uint64_t));
        size_t cons_total = cons_stride * (size_t)(2u * ncons);
        if (cons_total < fb_keys_bytes) {
            cons_total = fb_keys_bytes;
        }

        scratch_lease lease = scratch_acquire(ap_bytes + b_ring_bytes +
                                              rings_bytes + cons_total);
        if (lease.ptr == NULL) {
            return BM_ERR_MEMORY;
        }
        uint8_t *ptr = (uint8_t *)lease.ptr;
        uint32_t *ap = (uint32_t *)ptr;
        ptr += ap_bytes;
        uint32_t *b_ring = (uint32_t *)ptr;
        ptr += b_ring_bytes;
        topk_u16_ring *rings = (topk_u16_ring *)ptr;
        ptr += rings_bytes;
        uint8_t *cons_mem = ptr;

        pack_u32_neon_panel(a, k_words, mb, 0u, k_words, SQUARE, has_rem,
                            last_mask, ap);

        topk_v7_job job = {
            .a = a,
            .b = b,
            .out_val = out_val,
            .out_idx = out_idx,
            .ap = ap,
            .b_ring = b_ring,
            .rings = rings,
            .cons_mem = cons_mem,
            .cons_stride = cons_stride,
            .mb = mb,
            .n = n,
            .k_bits = k_bits,
            .k_words = k_words,
            .sc = sc,
            .nstrips = nstrips,
            .total_chunks = total_chunks,
            .pwords = pwords,
            .topk = topk,
            .blocks = blocks,
            .b_mid = b_mid,
            .init_ham = (uint32_t)(32ull * (uint64_t)k_words),
            .last_mask = last_mask,
            .has_rem = has_rem,
            .is_bipolar = is_bipolar,
            .do_pair = do_pair,
            .ncons = ncons,
            .npack = npack,
            .live = live,
            .at_once = 0u,
        };
        atomic_init(&job.pair_arrived.v, 0u);
        atomic_init(&job.ping_turn.v, 0u);
        atomic_init(&job.ping_val.v, 0u);
        atomic_init(&job.roles_ready.v, 0u);
        for (uint32_t s = 0; s < TOPK_B_SLOTS; s++) {
            atomic_init(&job.b_ready[s].v, 0u);
            atomic_init(&job.b_pack_cnt[s].v, 0u);
        }
        for (uint32_t e = 0; e < 2u; e++) {
            atomic_init(&job.eng_b_done[e].v, 0u);
            atomic_init(&rings[e].prod_seq.v, 0u);
            for (uint32_t c = 0; c < TOPK_MAX_CONS; c++) {
                atomic_init(&rings[e].cons_done[c].v, 0u);
            }
        }

        pthread_override_t ov = pthread_override_qos_class_start_np(
            pthread_self(), QOS_CLASS_USER_INTERACTIVE, 0);
        bm_sme_pool_run_report(topk_v7_worker, &job, live, &job.at_once);
        if (ov != NULL) {
            pthread_override_qos_class_end_np(ov);
        }
        scratch_release(&lease);
        return BM_OK;
    }

    // Path 5B: L1D-staged SME2 (1..2 SME engines + optional 1..2 B-packers).
    const uint32_t max_eng = (threads == 1u) ? 1u : 2u;
    const uint32_t parts = max_eng < blocks ? max_eng : (uint32_t)blocks;
    uint32_t npack = 0u;
    if (parts == 2u && nstrips >= 2u && n >= 2048u &&
        b_bytes >= (double)(256u << 10) && pcores >= 4u &&
        (threads == 0u || threads >= 3u)) {
        npack = (threads == 0u || threads >= 4u) && b_bytes >= (double)(8u << 20)
                    ? 2u
                    : 1u;
    }
    const int b_shared = (npack == 0u && nstrips == 1u);
    const uint32_t live = parts + npack;

    const size_t ap_bytes =
        topk_align128(blocks * SQUARE * k_words * sizeof(uint32_t));
    const size_t b_slots = b_shared ? 1u : (npack > 0u ? 2u : (size_t)parts);
    const size_t b_ring_bytes =
        topk_align128(b_slots * pwords * sizeof(uint32_t));
    const size_t l1_elem = use_u16
                               ? (SQUARE * TOPK_L1_STRIDE * sizeof(uint16_t))
                               : (SQUARE * TOPK_TILE_COLS * sizeof(uint32_t));
    const size_t l1_stride = topk_align128(l1_elem);
    const size_t l1_total = l1_stride * parts;
    const size_t max_nloc =
        parts == 1u ? blocks : ((blocks - b_mid > b_mid) ? (blocks - b_mid) : b_mid);
    const size_t keys_stride =
        topk_align128(max_nloc * SQUARE * topk * sizeof(uint64_t)) /
        sizeof(uint64_t);
    size_t keys_total_bytes = keys_stride * sizeof(uint64_t) * parts;
    const size_t fb_keys_bytes =
        topk_align128(blocks * SQUARE * topk * sizeof(uint64_t));
    if (keys_total_bytes < fb_keys_bytes) {
        keys_total_bytes = fb_keys_bytes;
    }

    scratch_lease lease =
        scratch_acquire(ap_bytes + b_ring_bytes + l1_total + keys_total_bytes);
    if (lease.ptr == NULL) {
        return BM_ERR_MEMORY;
    }
    uint8_t *ptr = (uint8_t *)lease.ptr;
    uint32_t *ap = (uint32_t *)ptr;
    ptr += ap_bytes;
    uint32_t *b_ring = (uint32_t *)ptr;
    ptr += b_ring_bytes;
    uint8_t *l1_bufs = ptr;
    ptr += l1_total;
    uint64_t *keys_mem = (uint64_t *)ptr;

    pack_u32_neon_panel(a, k_words, mb, 0u, k_words, SQUARE, has_rem, last_mask,
                        ap);
    if (b_shared) {
        pack_u32_neon_panel(b, k_words, n, 0u, k_words, SQUARE, has_rem,
                            last_mask, b_ring);
    }

    topk_l1_job job = {
        .a = a,
        .b = b,
        .out_val = out_val,
        .out_idx = out_idx,
        .ap = ap,
        .b_ring = b_ring,
        .l1_bufs = l1_bufs,
        .keys_mem = keys_mem,
        .l1_stride = l1_stride,
        .keys_stride = keys_stride,
        .mb = mb,
        .n = n,
        .k_bits = k_bits,
        .k_words = k_words,
        .sc = sc,
        .nstrips = nstrips,
        .pwords = pwords,
        .topk = topk,
        .blocks = blocks,
        .b_mid = b_mid,
        .init_ham = (uint32_t)(32ull * (uint64_t)k_words),
        .last_mask = last_mask,
        .has_rem = has_rem,
        .is_bipolar = is_bipolar,
        .use_u16 = use_u16,
        .b_shared = b_shared,
        .parts = parts,
        .npack = npack,
        .live = live,
        .at_once = 0u,
    };
    for (uint32_t s = 0; s < 2u; s++) {
        atomic_init(&job.b_ready[s].v, 0u);
        atomic_init(&job.eng_b_done[s].v, 0u);
        atomic_init(&job.b_pack_cnt[s].v, 0u);
    }

    if (live == 1u) {
        job.at_once = 1u;
        topk_l1_worker(&job, 0u);
    } else {
        bm_sme_pool_run_report(topk_l1_worker, &job, live, &job.at_once);
    }

    scratch_release(&lease);
    return BM_OK;
}

static bm_status bgemm_topk_run(const uint32_t *a, const uint32_t *b,
                                void *out_val, uint32_t *out_idx, size_t m,
                                size_t n, size_t k_bits, size_t topk,
                                int is_bipolar, uint32_t threads)
{
    if (a == NULL || b == NULL || out_val == NULL || out_idx == NULL) {
        return BM_ERR_ARG;
    }
    if (m == 0u || n == 0u || k_bits == 0u || topk == 0u || topk > n ||
        n > (size_t)UINT32_MAX || k_bits > (size_t)INT32_MAX ||
        threads > BM_SME_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (m > SIZE_MAX - WIDE_COLS || n > SIZE_MAX - WIDE_COLS) {
        return BM_ERR_ARG;
    }
    const size_t k_words = (k_bits + 31u) / 32u;
    if (m > SIZE_MAX / sizeof(uint32_t) / k_words ||
        n > SIZE_MAX / sizeof(uint32_t) / k_words ||
        m > SIZE_MAX / sizeof(uint64_t) / topk) {
        return BM_ERR_ARG;
    }

    const size_t a_bytes = m * k_words * sizeof(uint32_t);
    const size_t b_bytes = n * k_words * sizeof(uint32_t);
    const size_t out_bytes = m * topk * sizeof(uint32_t);
    if (topk_ranges_overlap(out_val, out_bytes, out_idx, out_bytes) ||
        topk_ranges_overlap(out_val, out_bytes, a, a_bytes) ||
        topk_ranges_overlap(out_val, out_bytes, b, b_bytes) ||
        topk_ranges_overlap(out_idx, out_bytes, a, a_bytes) ||
        topk_ranges_overlap(out_idx, out_bytes, b, b_bytes)) {
        return BM_ERR_ARG;
    }

    if (!bm_sme_bi32_present()) {
        return BM_ERR_UNSUPPORTED;
    }

    const uint32_t rem_bits = (uint32_t)(k_bits & 31u);
    const int has_rem = rem_bits != 0u;
    const uint32_t last_mask = has_rem ? ((1u << rem_bits) - 1u) : 0xffffffffu;

    // Path 1: Ultra-thin m <= 4 -> multi-threaded NEON vcntq_u8 + fused Top-K.
    if (m <= NEON_THIN_MAX) {
        return topk_run_neon_thin(a, b, out_val, out_idx, m, n, k_bits, k_words,
                                  topk, has_rem, last_mask, is_bipolar,
                                  threads);
    }

    // Path 2: Multi-pass k_words > KCMAX (k_bits > 65536) -> L2-tiled u32.
    if (k_words > KCMAX) {
        return topk_run_multipass(a, b, out_val, out_idx, m, n, k_bits, k_words,
                                  topk, has_rem, last_mask, is_bipolar,
                                  threads);
    }

    // Path 3 & Path 4: Thin/medium m <= 48 -> N-split SME2 (wide 16x64 for
    // 5..16, square 32x32 for 17..48) with 2-way merge.
    if (m <= 48u) {
        return topk_run_nsplit(a, b, out_val, out_idx, m, n, k_bits, k_words,
                               topk, has_rem, last_mask, is_bipolar, threads);
    }

    // Path 5: Core batch M-row-split SME2 (m >= 49). Super-batch M when
    // pre-packed A + heap keys would exceed the L2/scratch budget.
    const size_t per_row_bytes =
        k_words * sizeof(uint32_t) + topk * sizeof(uint64_t);
    size_t max_mb = m;
    if (per_row_bytes > 0u && m > TOPK_A_BATCH_BYTES / per_row_bytes) {
        max_mb = (TOPK_A_BATCH_BYTES / per_row_bytes) & ~(size_t)(2u * SQUARE - 1u);
        if (max_mb < 2u * SQUARE) {
            max_mb = 2u * SQUARE;
        }
    }
    for (size_t m0 = 0; m0 < m; m0 += max_mb) {
        const size_t mb = m - m0 < max_mb ? m - m0 : max_mb;
        bm_status st = topk_run_square_batch(
            a + m0 * k_words, b, (uint32_t *)out_val + m0 * topk,
            out_idx + m0 * topk, mb, n, k_bits, k_words, topk, has_rem,
            last_mask, is_bipolar, threads);
        if (st != BM_OK) {
            return st;
        }
    }
    return BM_OK;
}

bm_status bm_sme_hamming_topk(const uint32_t *a, const uint32_t *b,
                              uint32_t *out_dist, uint32_t *out_idx, size_t m,
                              size_t n, size_t k_bits, size_t topk,
                              uint32_t threads)
{
    return bgemm_topk_run(a, b, out_dist, out_idx, m, n, k_bits, topk, 0,
                          threads);
}

bm_status bm_sme_bgemm_topk(const uint32_t *a, const uint32_t *b,
                            int32_t *out_dot, uint32_t *out_idx, size_t m,
                            size_t n, size_t k_bits, size_t topk,
                            uint32_t threads)
{
    return bgemm_topk_run(a, b, out_dot, out_idx, m, n, k_bits, topk, 1,
                          threads);
}
