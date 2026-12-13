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
