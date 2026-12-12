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

// One ZA64 tile holds 8 x 8 float64 sums at a 512-bit streaming vector length,
// and ZA provides eight independent ZA64 tiles (za0.d..za7.d). Two arrangements
// use all eight tiles:
//   wide (1 x 8): one A vector against eight B vectors, 8 rows x 64 columns of
//                 C per pass, for m up to 8 and trailing 1..8 rows;
//   rect (2 x 4): two A vectors against four B vectors, 16 rows x 32 columns of
//                 C per pass (1.33x higher arithmetic intensity than 2 x 2,
//                 reaching 98.8-99.1% of the 502 GFLOPS/engine FMOPA.D ceiling
//                 on M4 Pro).
// Packed A holds MR = 16 doubles (128 bytes = 1 cache line) per k-step; packed
// B holds NR = 32 doubles (256 bytes = 2 cache lines) per k-step.
#define TILE 8u
#define MR 16u
#define NR 32u
#define WIDE_COLS 64u

// Fallback pass depth and column width outside the merged path.
#define KC 256u
#define KC_WIDE 512u
#define NC 1024u

// Deepest pass for B up to BIG_B_BYTES: an MR x KCMAX block of A is 128 KiB,
// matching an M4 Pro performance core's 128 KiB L1D.
#define KCMAX 1024u
#define KCMAX_BIG 2048u
#define KC_DEEP 4096u

// Packed B panel budgets in doubles (8 bytes each): 2 MiB under BIG_B_BYTES,
// 8 MiB past it.
#define PANEL_DOUBLES 262144u
#define BIG_PANEL_DOUBLES 1048576u
#define BIG_B_BYTES (32u << 20)

// Size of C from which the short-k non-merged path writes C non-temporally.
#define STREAM_C_BYTES (48u << 20)

// Maximum packed-A pass buffer per part in doubles (64 MiB).
#define A_PASS_DOUBLES 8388608u

// Size of A from which the eight-tile full-line transpose (pack_a_16) pays
// even at kc <= KCMAX: 32 MiB, matching the two 16 MiB P-cluster L2 caches.
#define FAST_PACK_A_MIN_BYTES (32u << 20)

// Chunks per thread on non-merged memory-bound or narrow-B paths.
#define CHUNKS_PER_PART 4u

// Narrow-B A-transpose-bound path (n <= NR, 1 block wide).
#define NARROW_COLS 32u
#define NARROW_KC 512u
#define PACK_AHEAD 32u

// Smallest panel of B (256 KiB) shared between row-cut parts.
#define SHARE_DOUBLES 32768u

// Pack-ahead thresholds tuned for 8-byte double operands and 1 TFLOPS 2-engine
// FP64 throughput (200 us ~ 0.20 Gflop, 500 us ~ 0.50 Gflop).
#define AHEAD_MIN_FLOPS 2.0e8
#define AHEAD_DOUBLE_STRIP_FLOPS 5.0e8
#define AHEAD_BLOCKS 64u
#define AHEAD_WIDE_BLOCKS 128u
#define AHEAD_MIN_COLS 512u
#define WIDE_ROW_SPLIT_MIN_M 256u

// Single-pass two-engine dynamic row-block claiming bounds.
#define MAX_DYN_STRIPS 64u
#define MAX_DYN_BLOCKS 256u
#define MAX_BURST_HELPERS 3u
#define RAMP0_COLS 128u

// Two-engine NEON macro-block tall pipeline bounds (16 MiB outer B groups,
// 2 MiB / 4 MiB strips, 16-block = 256-row A macro-blocks).
#define TALL_MAX_B_DOUBLES 2097152u
#define TALL_STRIP_DOUBLES 262144u
#define TALL_STRIP_DEEP_DOUBLES 524288u
#define TALL_MAX_STRIPS 16u
#define TALL_MB 16u

// Narrow-n deep-k macro-block pipeline bounds.
#define NARROW_AHEAD_MIN_COLS 33u
#define NARROW_AHEAD_MIN_M 128u
#define NARROW_AHEAD_MIN_FLOPS 8.0e7
#define NARROW_TALL_MB 8u
#define NARROW_A_HELPERS 3u
#define NARROW_WIDE_SMALL_N 256u
#define NARROW_WIDE_MIN_M 256u

// Shallow-wide two-engine column-cut B pack-ahead bounds (4 helpers, 256-512
// KiB strips per engine slot).
#define COL_AHEAD_MIN_COLS 512u
#define COL_AHEAD_MIN_B (2u << 20)
#define COL_AHEAD_STRIP_DOUBLES 65536u

// Maximum scratch buffer retained in the 2-slot 128-byte-aligned cache
// (48 MiB per slot) and single-entry limit for small 1-thread thin-m calls.
#define SCRATCH_MAX_DOUBLES 6291456u
#define SMALL_1T_DOUBLES 16384u

// Unpacked-B thin-m streaming path for small m with large B.
#define THIN_UNPACKED_MAX_M 48u
#define THIN_UNPACKED_WIDE_M 64u
#define THIN_UNPACKED_KC 512u
#define THIN_A_MAX_DOUBLES 2097152u
#define THIN_MULTI_MIN_B (1u << 20)
#define THIN_MULTI_WIDE_M 32u
#define THIN_MULTI_WIDE_B (4u << 20)
#define THIN_COL_AHEAD_MIN_N 1024u

// Grouped B packing: two 32-double (256-byte) blocks = 512 bytes per row step.
#define PACK_B_GROUP 2u

typedef struct {
    _Alignas(128) _Atomic size_t v;
} padded_atomic_size;

typedef struct {
    _Alignas(128) _Atomic uint32_t v;
} padded_atomic_u32;

typedef struct {
    _Alignas(128) _Atomic uint32_t s[TALL_MAX_STRIPS];
} padded_strip_done;

typedef struct dgemm_job {
    size_t m, n, k;
    const double *a, *b;
    double *c;
    uint32_t parts;
    int split_rows;
    int fast_pack_a;
    int tall_ahead;
    int col_ahead;
    int thin_unpacked;
    double *thin_ap_shared;
    size_t thin_m_pad;
    size_t thin_chunk_cols;
    size_t thin_nchunks;
    _Atomic uint32_t thin_next_chunk;
    size_t tall_mb;
    size_t tall_ng;
    size_t tall_slot_doubles;
    size_t tall_b_stride;
    uint32_t tall_a_helpers;
    double *tall_a_ring;
    double *tall_b_pass;
    _Alignas(128) _Atomic uint32_t tall_b_ready[2][TALL_MAX_STRIPS];
    padded_strip_done tall_b_done[2];
    padded_atomic_u32 tall_a_cnt[2];
    padded_atomic_u32 tall_b_cnt[2][TALL_MAX_STRIPS];
    _Alignas(128) _Atomic uint64_t tall_claim[2][TALL_MAX_STRIPS];
    padded_atomic_size col_slot_ready[2][2];
    padded_atomic_u32 col_pack_cnt[2][2];
    uint32_t chunks_per_part;
    size_t chunk_blocks;
    size_t blocks;
    _Atomic uint32_t claimed[BM_SME_MAX_THREADS];
    size_t kc, nc, nc0;
    double *packs;
    size_t pack_doubles;
    double *a_pass_base;
    size_t a_pass_stride;
    int merge;
    uint32_t at_once;
    double *shared_panel;
    size_t panel_doubles;
    uint32_t packers;
    bm_sme_barrier bar;
    _Atomic size_t panel_ready;
    padded_atomic_size part_done[BM_SME_MAX_THREADS];
    _Atomic uint32_t b0_done_cnt;
    _Atomic uint8_t a_state[MAX_DYN_BLOCKS];
    _Atomic uint64_t strip_claim[MAX_DYN_STRIPS];
} dgemm_job;

static int sysctl_int(const char *name)
{
    int value = 0;
    size_t size = sizeof value;
    if (sysctlbyname(name, &value, &size, NULL, 0) != 0) {
        return 0;
    }
    return value;
}

int bm_sme_f64_present(void)
{
    static _Atomic int known;
    int value = atomic_load_explicit(&known, memory_order_relaxed);
    if (value == 0) {
        const int ok = bm_sme_present() &&
                       (sysctl_int("hw.optional.arm.FEAT_SME_F64F64") == 1 ||
                        sysctl_int("hw.optional.arm.SME_F64F64") == 1);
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
    double *ptr;
    size_t cap;
} dgemm_scratch_slot;

static pthread_mutex_t scratch_mu = PTHREAD_MUTEX_INITIALIZER;
static dgemm_scratch_slot scratch_slots[2];

static double *dgemm_scratch_alloc(size_t doubles, size_t *out_cap)
{
    if (doubles > SIZE_MAX / sizeof(double) - 2048u) {
        return NULL;
    }
    size_t cap = doubles + 1u;
    if (cap >= 2048u) {
        cap = (cap + 2047u) & ~(size_t)2047u;
    } else if (cap < 256u) {
        cap = 256u;
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 128u, cap * sizeof(double)) != 0) {
        return NULL;
    }
    *out_cap = cap;
    return (double *)raw;
}

static double *dgemm_scratch_acquire(size_t doubles, size_t *out_cap)
{
    double *ptr = NULL;
    size_t cap = 0;
    if (pthread_mutex_trylock(&scratch_mu) == 0) {
        int pick = -1;
        if (scratch_slots[0].ptr != NULL && scratch_slots[0].cap >= doubles) {
            pick = 0;
        }
        if (scratch_slots[1].ptr != NULL && scratch_slots[1].cap >= doubles &&
            (pick < 0 || scratch_slots[1].cap < scratch_slots[0].cap)) {
            pick = 1;
        }
        if (pick < 0 && doubles <= SCRATCH_MAX_DOUBLES) {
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
        if (cap >= doubles) {
            *out_cap = cap;
            return ptr;
        }
        free(ptr);
    }
    return dgemm_scratch_alloc(doubles, out_cap);
}

static void dgemm_scratch_release(double *ptr, size_t cap)
{
    if (ptr == NULL) {
        return;
    }
    double *evict = ptr;
    if (cap <= SCRATCH_MAX_DOUBLES && pthread_mutex_trylock(&scratch_mu) == 0) {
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

__attribute__((destructor)) static void dgemm_scratch_fini(void)
{
    pthread_mutex_lock(&scratch_mu);
    for (int i = 0; i < 2; i++) {
        free(scratch_slots[i].ptr);
        scratch_slots[i].ptr = NULL;
        scratch_slots[i].cap = 0;
    }
    pthread_mutex_unlock(&scratch_mu);
}

// Packs rows [0, rows) of A's columns [p0, p0 + kc) so each k-step holds width
// doubles (TILE or MR), zero-padding rows past rows.
static inline __attribute__((always_inline)) void
pack_a_inner(const double *a, size_t lda, uint32_t rows, size_t p0, size_t kc,
             uint32_t width, double *out)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    for (uint32_t g = 0; g < width; g += TILE) {
        for (size_t q = 0; q < kc; q += TILE) {
            const svbool_t cols = svwhilelt_b64_u64(q, kc);
            for (uint32_t r = 0; r < TILE; r++) {
                const uint32_t row = g + r;
                if (row < rows) {
                    svld1_hor_za64(0, r, cols, a + (size_t)row * lda + p0 + q);
                } else {
                    svld1_hor_za64(0, r, svpfalse_b(), a);
                }
            }
            const size_t steps = kc - q < TILE ? kc - q : TILE;
            for (uint32_t c = 0; c < steps; c++) {
                svst1_ver_za64(0, c, all, out + (q + c) * width + g);
            }
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void pack_a(const double *a, size_t lda, uint32_t rows, size_t p0,
                   size_t kc, uint32_t width, double *out)
{
    pack_a_inner(a, lda, rows, p0, kc, width, out);
}

// Eight-tile full-line transpose for 16 rows across any kc in one streaming
// entry: reads 256 bytes (2 cache lines) per row on 32-step interior blocks.
static inline __attribute__((always_inline)) void
pack_a_16_inner(const double *a, size_t lda, size_t p0, size_t kc, double *out)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const double *base = a + p0;
    size_t q = 0;
    while (q < kc) {
        if (q + 4 * TILE <= kc) {
            const int pf = q + PACK_AHEAD + 4 * TILE <= kc;
            for (uint32_t r = 0; r < TILE; r++) {
                const double *row = base + (size_t)r * lda + q;
                if (pf) {
                    __builtin_prefetch(row + PACK_AHEAD);
                    __builtin_prefetch(row + PACK_AHEAD + 2 * TILE);
                }
                svld1_hor_za64(0, r, all, row);
                svld1_hor_za64(1, r, all, row + TILE);
                svld1_hor_za64(2, r, all, row + 2 * TILE);
                svld1_hor_za64(3, r, all, row + 3 * TILE);
            }
            for (uint32_t r = 0; r < TILE; r++) {
                const double *row = base + (size_t)(r + TILE) * lda + q;
                if (pf) {
                    __builtin_prefetch(row + PACK_AHEAD);
                    __builtin_prefetch(row + PACK_AHEAD + 2 * TILE);
                }
                svld1_hor_za64(4, r, all, row);
                svld1_hor_za64(5, r, all, row + TILE);
                svld1_hor_za64(6, r, all, row + 2 * TILE);
                svld1_hor_za64(7, r, all, row + 3 * TILE);
            }
            double *dst0 = out + q * MR;
            for (uint32_t c = 0; c < TILE; c++) {
                svst1_ver_za64(0, c, all, dst0 + c * MR);
                svst1_ver_za64(4, c, all, dst0 + c * MR + TILE);
            }
            double *dst1 = out + (q + TILE) * MR;
            for (uint32_t c = 0; c < TILE; c++) {
                svst1_ver_za64(1, c, all, dst1 + c * MR);
                svst1_ver_za64(5, c, all, dst1 + c * MR + TILE);
            }
            double *dst2 = out + (q + 2 * TILE) * MR;
            for (uint32_t c = 0; c < TILE; c++) {
                svst1_ver_za64(2, c, all, dst2 + c * MR);
                svst1_ver_za64(6, c, all, dst2 + c * MR + TILE);
            }
            double *dst3 = out + (q + 3 * TILE) * MR;
            for (uint32_t c = 0; c < TILE; c++) {
                svst1_ver_za64(3, c, all, dst3 + c * MR);
                svst1_ver_za64(7, c, all, dst3 + c * MR + TILE);
            }
            q += 4 * TILE;
        } else {
            const svbool_t cols = svwhilelt_b64_u64(q, kc);
            for (uint32_t r = 0; r < TILE; r++) {
                svld1_hor_za64(0, r, cols, base + (size_t)r * lda + q);
            }
            for (uint32_t r = 0; r < TILE; r++) {
                svld1_hor_za64(1, r, cols,
                               base + (size_t)(r + TILE) * lda + q);
            }
            const size_t steps = kc - q < TILE ? kc - q : TILE;
            double *dst = out + q * MR;
            for (uint32_t c = 0; c < steps; c++) {
                svst1_ver_za64(0, c, all, dst + c * MR);
                svst1_ver_za64(1, c, all, dst + c * MR + TILE);
            }
            q += TILE;
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void pack_a_16(const double *a, size_t lda, size_t p0, size_t kc,
                      double *out)
{
    pack_a_16_inner(a, lda, p0, kc, out);
}

static inline __attribute__((always_inline)) void
pack_a_ahead_inner(const double *a, size_t lda, uint32_t rows, size_t p0,
                   size_t kc, uint32_t width, double *out)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    for (uint32_t g = 0; g < width; g += TILE) {
        for (size_t q = 0; q < kc; q += TILE) {
            const svbool_t cols = svwhilelt_b64_u64(q, kc);
            for (uint32_t r = 0; r < TILE; r++) {
                const uint32_t row = g + r;
                if (row < rows) {
                    if (q + PACK_AHEAD < kc) {
                        __builtin_prefetch(a + (size_t)row * lda + p0 + q +
                                           PACK_AHEAD);
                    }
                    svld1_hor_za64(0, r, cols, a + (size_t)row * lda + p0 + q);
                } else {
                    svld1_hor_za64(0, r, svpfalse_b(), a);
                }
            }
            const size_t steps = kc - q < TILE ? kc - q : TILE;
            for (uint32_t c = 0; c < steps; c++) {
                svst1_ver_za64(0, c, all, out + (q + c) * width + g);
            }
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void pack_a_ahead(const double *a, size_t lda, uint32_t rows, size_t p0,
                         size_t kc, uint32_t width, double *out)
{
    pack_a_ahead_inner(a, lda, rows, p0, kc, width, out);
}

// Four-tile full-line transpose for 16 rows across any kc in one streaming
// entry: reads 128 bytes (1 cache line) per row on 16-step interior blocks.
static inline __attribute__((always_inline)) void
pack_a_16x16_inner(const double *a, size_t lda, size_t p0, size_t kc,
                   double *out)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const double *base = a + p0;
    size_t q = 0;
    while (q < kc) {
        if (q + MR <= kc) {
            for (uint32_t r = 0; r < TILE; r++) {
                const double *row = base + (size_t)r * lda + q;
                svld1_hor_za64(0, r, all, row);
                svld1_hor_za64(1, r, all, row + TILE);
            }
            for (uint32_t r = 0; r < TILE; r++) {
                const double *row = base + (size_t)(r + TILE) * lda + q;
                svld1_hor_za64(2, r, all, row);
                svld1_hor_za64(3, r, all, row + TILE);
            }
            double *dst0 = out + q * MR;
            for (uint32_t c = 0; c < TILE; c++) {
                svst1_ver_za64(0, c, all, dst0 + c * MR);
                svst1_ver_za64(2, c, all, dst0 + c * MR + TILE);
            }
            double *dst1 = out + (q + TILE) * MR;
            for (uint32_t c = 0; c < TILE; c++) {
                svst1_ver_za64(1, c, all, dst1 + c * MR);
                svst1_ver_za64(3, c, all, dst1 + c * MR + TILE);
            }
            q += MR;
        } else {
            const svbool_t cols = svwhilelt_b64_u64(q, kc);
            for (uint32_t r = 0; r < TILE; r++) {
                svld1_hor_za64(0, r, cols, base + (size_t)r * lda + q);
            }
            for (uint32_t r = 0; r < TILE; r++) {
                svld1_hor_za64(1, r, cols,
                               base + (size_t)(r + TILE) * lda + q);
            }
            const size_t steps = kc - q < TILE ? kc - q : TILE;
            double *dst = out + q * MR;
            for (uint32_t c = 0; c < steps; c++) {
                svst1_ver_za64(0, c, all, dst + c * MR);
                svst1_ver_za64(1, c, all, dst + c * MR + TILE);
            }
            q += TILE;
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void pack_a_16x16(const double *a, size_t lda, size_t p0, size_t kc,
                         double *out)
{
    pack_a_16x16_inner(a, lda, p0, kc, out);
}

static inline __attribute__((always_inline)) void
pack_a_fast_inner(const double *a, size_t lda, uint32_t rows, size_t p0,
                  size_t kc, double *out, int deep)
    __arm_streaming __arm_inout("za")
{
    if (rows == MR) {
        if (deep && kc >= 4 * TILE) {
            pack_a_16_inner(a, lda, p0, kc, out);
        } else if (kc >= MR) {
            pack_a_16x16_inner(a, lda, p0, kc, out);
        } else {
            pack_a_inner(a, lda, MR, p0, kc, MR, out);
        }
        return;
    }
    pack_a_inner(a, lda, rows, p0, kc, MR, out);
}

static inline void pack_a_fast(const double *a, size_t lda, uint32_t rows,
                               size_t p0, size_t kc, double *out, int deep)
{
    if (rows == MR) {
        if (deep && kc >= 4 * TILE) {
            pack_a_16(a, lda, p0, kc, out);
        } else if (kc >= MR) {
            pack_a_16x16(a, lda, p0, kc, out);
        } else {
            pack_a(a, lda, MR, p0, kc, MR, out);
        }
        return;
    }
    pack_a(a, lda, rows, p0, kc, MR, out);
}

// Normal-mode NEON 2x2 double transpose for helper threads so they pack A on
// idle performance cores without contending for the SME2 engines.
static inline void neon_trn2x2(float64x2_t r0, float64x2_t r1, double *out,
                               size_t g)
{
    vst1q_f64(out + 0 * MR + g, vtrn1q_f64(r0, r1));
    vst1q_f64(out + 1 * MR + g, vtrn2q_f64(r0, r1));
}

static void pack_a_neon_block(const double *a, size_t lda, uint32_t rows,
                              size_t p0, size_t kc, double *out)
{
    const double *base = a + p0;
    size_t q = 0;
    if (rows == MR) {
        for (; q + 16 <= kc; q += 16) {
            const int pf = q + PACK_AHEAD < kc;
            double *dst = out + q * MR;
            for (uint32_t g = 0; g < MR; g += 2) {
                const double *s0 = base + (size_t)(g + 0) * lda + q;
                const double *s1 = base + (size_t)(g + 1) * lda + q;
                if (pf) {
                    __builtin_prefetch(s0 + PACK_AHEAD);
                    __builtin_prefetch(s1 + PACK_AHEAD);
                }
                neon_trn2x2(vld1q_f64(s0 + 0), vld1q_f64(s1 + 0),
                            dst + 0 * MR, g);
                neon_trn2x2(vld1q_f64(s0 + 2), vld1q_f64(s1 + 2),
                            dst + 2 * MR, g);
                neon_trn2x2(vld1q_f64(s0 + 4), vld1q_f64(s1 + 4),
                            dst + 4 * MR, g);
                neon_trn2x2(vld1q_f64(s0 + 6), vld1q_f64(s1 + 6),
                            dst + 6 * MR, g);
                neon_trn2x2(vld1q_f64(s0 + 8), vld1q_f64(s1 + 8),
                            dst + 8 * MR, g);
                neon_trn2x2(vld1q_f64(s0 + 10), vld1q_f64(s1 + 10),
                            dst + 10 * MR, g);
                neon_trn2x2(vld1q_f64(s0 + 12), vld1q_f64(s1 + 12),
                            dst + 12 * MR, g);
                neon_trn2x2(vld1q_f64(s0 + 14), vld1q_f64(s1 + 14),
                            dst + 14 * MR, g);
            }
        }
        for (; q < kc; q++) {
            double *dst = out + q * MR;
            for (uint32_t r = 0; r < MR; r++) {
                dst[r] = base[(size_t)r * lda + q];
            }
        }
        return;
    }
    for (; q + 2 <= kc; q += 2) {
        uint32_t g = 0;
        for (; g + 2 <= rows; g += 2) {
            const double *s0 = base + (size_t)(g + 0) * lda + q;
            const double *s1 = base + (size_t)(g + 1) * lda + q;
            neon_trn2x2(vld1q_f64(s0), vld1q_f64(s1), out + q * MR, g);
        }
        for (size_t c = 0; c < 2; c++) {
            double *dst = out + (q + c) * MR;
            for (uint32_t r = g; r < rows; r++) {
                dst[r] = base[(size_t)r * lda + q + c];
            }
            for (uint32_t r = rows; r < MR; r++) {
                dst[r] = 0.0;
            }
        }
    }
    for (; q < kc; q++) {
        double *dst = out + q * MR;
        for (uint32_t r = 0; r < rows; r++) {
            dst[r] = base[(size_t)r * lda + q];
        }
        for (uint32_t r = rows; r < MR; r++) {
            dst[r] = 0.0;
        }
    }
}

// Copies a 32-double (256-byte = 2 cache lines) row of B. Under ThreadSanitizer
// falls back to NEON intrinsics so memory accesses remain visible to TSan.
static inline void pack_b_block_cached(double *dst, const double *src)
{
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    for (size_t i = 0; i < NR; i += 2) {
        vst1q_f64(dst + i, vld1q_f64(src + i));
    }
    return;
#endif
#endif
    __asm__ volatile("ldp q0, q1, [%1]\n\t"
                     "ldp q2, q3, [%1, #32]\n\t"
                     "ldp q4, q5, [%1, #64]\n\t"
                     "ldp q6, q7, [%1, #96]\n\t"
                     "stp q0, q1, [%0]\n\t"
                     "stp q2, q3, [%0, #32]\n\t"
                     "stp q4, q5, [%0, #64]\n\t"
                     "stp q6, q7, [%0, #96]\n\t"
                     "ldp q0, q1, [%1, #128]\n\t"
                     "ldp q2, q3, [%1, #160]\n\t"
                     "ldp q4, q5, [%1, #192]\n\t"
                     "ldp q6, q7, [%1, #224]\n\t"
                     "stp q0, q1, [%0, #128]\n\t"
                     "stp q2, q3, [%0, #160]\n\t"
                     "stp q4, q5, [%0, #192]\n\t"
                     "stp q6, q7, [%0, #224]"
                     :
                     : "r"(dst), "r"(src)
                     : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                       "memory");
}

static inline void pack_b_block_nt(double *dst, const double *src)
{
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    pack_b_block_cached(dst, src);
    return;
#endif
#endif
    __asm__ volatile("ldp q0, q1, [%1]\n\t"
                     "ldp q2, q3, [%1, #32]\n\t"
                     "ldp q4, q5, [%1, #64]\n\t"
                     "ldp q6, q7, [%1, #96]\n\t"
                     "stnp q0, q1, [%0]\n\t"
                     "stnp q2, q3, [%0, #32]\n\t"
                     "stnp q4, q5, [%0, #64]\n\t"
                     "stnp q6, q7, [%0, #96]\n\t"
                     "ldp q0, q1, [%1, #128]\n\t"
                     "ldp q2, q3, [%1, #160]\n\t"
                     "ldp q4, q5, [%1, #192]\n\t"
                     "ldp q6, q7, [%1, #224]\n\t"
                     "stnp q0, q1, [%0, #128]\n\t"
                     "stnp q2, q3, [%0, #160]\n\t"
                     "stnp q4, q5, [%0, #192]\n\t"
                     "stnp q6, q7, [%0, #224]"
                     :
                     : "r"(dst), "r"(src)
                     : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                       "memory");
}

// Packs columns [0, cols) of rows [0, kc) of B (row stride ldb) into NR = 32
// column blocks, each storing kc contiguous rows of 32 doubles, zero-padding
// trailing columns past cols.
static void pack_b(const double *b, size_t ldb, size_t kc, size_t cols,
                   size_t panel_doubles, double *out)
{
    const size_t groups = PACK_B_GROUP * NR;
    const int line_aligned =
        ldb % MR == 0 && ((uintptr_t)b & (MR * sizeof(double) - 1)) == 0;
    if (panel_doubles >= BIG_PANEL_DOUBLES && cols % groups == 0 &&
        line_aligned) {
        for (size_t j0 = 0; j0 < cols; j0 += groups) {
            for (size_t p = 0; p < kc; p++) {
                const double *src = b + p * ldb + j0;
                double *dst = out + j0 * kc + p * NR;
                for (unsigned g = 0; g < PACK_B_GROUP; g++) {
                    pack_b_block_nt(dst, src);
                    dst += kc * NR;
                    src += NR;
                }
            }
        }
        return;
    }
    if (kc > KCMAX_BIG && panel_doubles >= TALL_STRIP_DEEP_DOUBLES &&
        cols % groups == 0 && line_aligned) {
        for (size_t j0 = 0; j0 < cols; j0 += groups) {
            for (size_t p = 0; p < kc; p++) {
                const double *src = b + p * ldb + j0;
                double *dst = out + j0 * kc + p * NR;
                for (unsigned g = 0; g < PACK_B_GROUP; g++) {
                    pack_b_block_cached(dst, src);
                    dst += kc * NR;
                    src += NR;
                }
            }
        }
        return;
    }
    for (size_t j0 = 0; j0 < cols; j0 += NR) {
        const size_t width = cols - j0 < NR ? cols - j0 : NR;
        if (width == NR) {
            for (size_t p = 0; p < kc; p++) {
                pack_b_block_cached(out + j0 * kc + p * NR, b + p * ldb + j0);
            }
        } else {
            for (size_t p = 0; p < kc; p++) {
                double *dst = out + j0 * kc + p * NR;
                memcpy(dst, b + p * ldb + j0, width * sizeof(double));
                for (size_t j = width; j < NR; j++) {
                    dst[j] = 0.0;
                }
            }
        }
    }
}

#define WIDE_STEP(zn, zm0, zm1)                                                \
    do {                                                                       \
        svmopa_za64_f64_m(0, all, all, zn, svget4(zm0, 0));                    \
        svmopa_za64_f64_m(1, all, all, zn, svget4(zm0, 1));                    \
        svmopa_za64_f64_m(2, all, all, zn, svget4(zm0, 2));                    \
        svmopa_za64_f64_m(3, all, all, zn, svget4(zm0, 3));                    \
        svmopa_za64_f64_m(4, all, all, zn, svget4(zm1, 0));                    \
        svmopa_za64_f64_m(5, all, all, zn, svget4(zm1, 1));                    \
        svmopa_za64_f64_m(6, all, all, zn, svget4(zm1, 2));                    \
        svmopa_za64_f64_m(7, all, all, zn, svget4(zm1, 3));                    \
    } while (0)

// C[0..rows) x [0..64) (+)= Ap * B for kc steps using all eight ZA64 tiles
// side by side (1 x 8).
static inline __attribute__((always_inline)) void
wide_block(const double *ap, const double *b, size_t ldb, double *c, size_t ldc,
           uint32_t rows, size_t cols, size_t kc, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const svcount_t live0 = svwhilelt_c64_u64(0, cols, 4);
    const svcount_t live1 = svwhilelt_c64_u64(4 * TILE, cols, 4);
    const svbool_t on0 = svwhilelt_b64_u64(0, cols);
    const svbool_t on1 = svwhilelt_b64_u64(TILE, cols);
    const svbool_t on2 = svwhilelt_b64_u64(2 * TILE, cols);
    const svbool_t on3 = svwhilelt_b64_u64(3 * TILE, cols);
    const svbool_t on4 = svwhilelt_b64_u64(4 * TILE, cols);
    const svbool_t on5 = svwhilelt_b64_u64(5 * TILE, cols);
    const svbool_t on6 = svwhilelt_b64_u64(6 * TILE, cols);
    const svbool_t on7 = svwhilelt_b64_u64(7 * TILE, cols);
    const size_t o1 = cols > TILE ? TILE : 0;
    const size_t o2 = cols > 2 * TILE ? 2 * TILE : 0;
    const size_t o3 = cols > 3 * TILE ? 3 * TILE : 0;
    const size_t o4 = cols > 4 * TILE ? 4 * TILE : 0;
    const size_t o5 = cols > 5 * TILE ? 5 * TILE : 0;
    const size_t o6 = cols > 6 * TILE ? 6 * TILE : 0;
    const size_t o7 = cols > 7 * TILE ? 7 * TILE : 0;
    if (accumulate) {
        if (rows < TILE) {
            svzero_za();
        }
        const double *row = c;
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
    const svcount_t full = svptrue_c64();
    size_t p = 0;
    for (; p + 4 <= kc; p += 4) {
        const svfloat64x4_t zn = svld1_f64_x4(full, ap + p * TILE);
        const double *b0 = b + p * ldb;
        const double *b1 = b + (p + 1) * ldb;
        const double *b2 = b + (p + 2) * ldb;
        const double *b3 = b + (p + 3) * ldb;
        const svfloat64x4_t z00 = svld1_f64_x4(live0, b0);
        const svfloat64x4_t z01 = svld1_f64_x4(live1, b0 + o4);
        WIDE_STEP(svget4(zn, 0), z00, z01);
        const svfloat64x4_t z10 = svld1_f64_x4(live0, b1);
        const svfloat64x4_t z11 = svld1_f64_x4(live1, b1 + o4);
        WIDE_STEP(svget4(zn, 1), z10, z11);
        const svfloat64x4_t z20 = svld1_f64_x4(live0, b2);
        const svfloat64x4_t z21 = svld1_f64_x4(live1, b2 + o4);
        WIDE_STEP(svget4(zn, 2), z20, z21);
        const svfloat64x4_t z30 = svld1_f64_x4(live0, b3);
        const svfloat64x4_t z31 = svld1_f64_x4(live1, b3 + o4);
        WIDE_STEP(svget4(zn, 3), z30, z31);
    }
    for (; p < kc; p++) {
        const svfloat64_t zn = svld1_f64(all, ap + p * TILE);
        const double *bp = b + p * ldb;
        const svfloat64x4_t zm0 = svld1_f64_x4(live0, bp);
        const svfloat64x4_t zm1 = svld1_f64_x4(live1, bp + o4);
        WIDE_STEP(zn, zm0, zm1);
    }
    double *row = c;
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

#define RECT_STEP(a0, a1, bm)                                                  \
    do {                                                                       \
        svmopa_za64_f64_m(0, all, all, a0, svget4(bm, 0));                     \
        svmopa_za64_f64_m(1, all, all, a0, svget4(bm, 1));                     \
        svmopa_za64_f64_m(2, all, all, a0, svget4(bm, 2));                     \
        svmopa_za64_f64_m(3, all, all, a0, svget4(bm, 3));                     \
        svmopa_za64_f64_m(4, all, all, a1, svget4(bm, 0));                     \
        svmopa_za64_f64_m(5, all, all, a1, svget4(bm, 1));                     \
        svmopa_za64_f64_m(6, all, all, a1, svget4(bm, 2));                     \
        svmopa_za64_f64_m(7, all, all, a1, svget4(bm, 3));                     \
    } while (0)

// C[0..rows) x [0..32) (+)= Ap * Bp for kc steps using all eight ZA64 tiles in
// a 2 x 4 arrangement: tiles 0..3 hold rows 0..7, tiles 4..7 hold rows 8..15.
static inline __attribute__((always_inline)) void
rect_block(const double *ap, const double *bp, double *c, size_t ldc,
           uint32_t rows, size_t cols, size_t kc, int accumulate, int last)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const svbool_t c0 = svwhilelt_b64_u64(0, cols);
    const svbool_t c1 = svwhilelt_b64_u64(TILE, cols);
    const svbool_t c2 = svwhilelt_b64_u64(2 * TILE, cols);
    const svbool_t c3 = svwhilelt_b64_u64(3 * TILE, cols);
    const size_t o1 = cols > TILE ? TILE : 0;
    const size_t o2 = cols > 2 * TILE ? 2 * TILE : 0;
    const size_t o3 = cols > 3 * TILE ? 3 * TILE : 0;
    if (accumulate) {
        if (rows < MR) {
            svzero_za();
        }
        const uint32_t top_rows = rows < TILE ? rows : TILE;
        const double *row = c;
        for (uint32_t r = 0; r < top_rows; r++) {
            svld1_hor_za64(0, r, c0, row);
            svld1_hor_za64(1, r, c1, row + o1);
            svld1_hor_za64(2, r, c2, row + o2);
            svld1_hor_za64(3, r, c3, row + o3);
            row += ldc;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svld1_hor_za64(4, r, c0, row);
            svld1_hor_za64(5, r, c1, row + o1);
            svld1_hor_za64(6, r, c2, row + o2);
            svld1_hor_za64(7, r, c3, row + o3);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    const svcount_t full = svptrue_c64();
    size_t p = 0;
    if (kc >= 4) {
        svfloat64x4_t zn0 = svld1_f64_x4(full, ap);
        svfloat64x4_t zm00 = svld1_f64_x4(full, bp);
        svfloat64x4_t zm01 = svld1_f64_x4(full, bp + NR);
        for (; p + 6 <= kc; p += 4) {
            const svfloat64x4_t zn1 = svld1_f64_x4(full, ap + (p + 2) * MR);
            const svfloat64x4_t zm10 = svld1_f64_x4(full, bp + (p + 2) * NR);
            RECT_STEP(svget4(zn0, 0), svget4(zn0, 1), zm00);
            const svfloat64x4_t zm11 = svld1_f64_x4(full, bp + (p + 3) * NR);
            RECT_STEP(svget4(zn0, 2), svget4(zn0, 3), zm01);
            zn0 = svld1_f64_x4(full, ap + (p + 4) * MR);
            zm00 = svld1_f64_x4(full, bp + (p + 4) * NR);
            RECT_STEP(svget4(zn1, 0), svget4(zn1, 1), zm10);
            zm01 = svld1_f64_x4(full, bp + (p + 5) * NR);
            RECT_STEP(svget4(zn1, 2), svget4(zn1, 3), zm11);
        }
        RECT_STEP(svget4(zn0, 0), svget4(zn0, 1), zm00);
        RECT_STEP(svget4(zn0, 2), svget4(zn0, 3), zm01);
        p += 2;
    }
    for (; p < kc; p++) {
        const svfloat64x2_t zn = svld1_f64_x2(full, ap + p * MR);
        const svfloat64x4_t zm = svld1_f64_x4(full, bp + p * NR);
        RECT_STEP(svget2(zn, 0), svget2(zn, 1), zm);
    }
    if (last && cols >= NR) {
        const svfloat64_t none = svundef_f64();
        const uint32_t top_rows = rows < TILE ? rows : TILE;
        double *row = c;
        for (uint32_t r = 0; r < top_rows; r++) {
            svstnt1_f64_x4(full, row,
                           svcreate4(svread_hor_za64_f64_m(none, all, 0, r),
                                     svread_hor_za64_f64_m(none, all, 1, r),
                                     svread_hor_za64_f64_m(none, all, 2, r),
                                     svread_hor_za64_f64_m(none, all, 3, r)));
            row += ldc;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svstnt1_f64_x4(full, row,
                           svcreate4(svread_hor_za64_f64_m(none, all, 4, r),
                                     svread_hor_za64_f64_m(none, all, 5, r),
                                     svread_hor_za64_f64_m(none, all, 6, r),
                                     svread_hor_za64_f64_m(none, all, 7, r)));
            row += ldc;
        }
        return;
    }
    const uint32_t top_rows = rows < TILE ? rows : TILE;
    double *row = c;
    for (uint32_t r = 0; r < top_rows; r++) {
        svst1_hor_za64(0, r, c0, row);
        svst1_hor_za64(1, r, c1, row + o1);
        svst1_hor_za64(2, r, c2, row + o2);
        svst1_hor_za64(3, r, c3, row + o3);
        row += ldc;
    }
    for (uint32_t r = 0; r + TILE < rows; r++) {
        svst1_hor_za64(4, r, c0, row);
        svst1_hor_za64(5, r, c1, row + o1);
        svst1_hor_za64(6, r, c2, row + o2);
        svst1_hor_za64(7, r, c3, row + o3);
        row += ldc;
    }
}

__arm_locally_streaming __arm_new("za")
static void narrow_k_rows(const double *a, size_t lda, const double *b,
                          size_t ldb, double *c, size_t ldc, uint32_t rows,
                          size_t cols, size_t k, double *ap)
{
    const svbool_t all = svptrue_b64();
    const svbool_t on = svwhilelt_b64_u64(0, k);
    for (uint32_t i0 = 0; i0 < rows; i0 += TILE) {
        const uint32_t block = rows - i0 < TILE ? rows - i0 : TILE;
        for (uint32_t r = 0; r < TILE; r++) {
            if (r < block) {
                svld1_hor_za64(0, r, on, a + (size_t)(i0 + r) * lda);
            } else {
                svld1_hor_za64(0, r, svpfalse_b(), a);
            }
        }
        for (size_t t = 0; t < k; t++) {
            svst1_ver_za64(0, t, all, ap + t * TILE);
        }
        for (size_t j = 0; j < cols; j += WIDE_COLS) {
            wide_block(ap, b + j, ldb, c + (size_t)i0 * ldc + j, ldc, block,
                       cols - j, k, 0);
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void wide_panel(const double *ap, const double *b, size_t ldb, double *c,
                       size_t ldc, uint32_t rows, size_t cols, size_t kc,
                       int accumulate)
{
    for (size_t j = 0; j < cols; j += WIDE_COLS) {
        wide_block(ap, b + j, ldb, c + j, ldc, rows, cols - j, kc, accumulate);
    }
}

#define RECT_2X2_STEP(a0, a1, bm)                                              \
    do {                                                                       \
        svmopa_za64_f64_m(0, all, all, a0, svget2(bm, 0));                     \
        svmopa_za64_f64_m(1, all, all, a0, svget2(bm, 1));                     \
        svmopa_za64_f64_m(2, all, all, a1, svget2(bm, 0));                     \
        svmopa_za64_f64_m(3, all, all, a1, svget2(bm, 1));                     \
    } while (0)

#define RECT_2X3_STEP(a0, a1, bm)                                              \
    do {                                                                       \
        svmopa_za64_f64_m(0, all, all, a0, svget4(bm, 0));                     \
        svmopa_za64_f64_m(1, all, all, a0, svget4(bm, 1));                     \
        svmopa_za64_f64_m(2, all, all, a0, svget4(bm, 2));                     \
        svmopa_za64_f64_m(4, all, all, a1, svget4(bm, 0));                     \
        svmopa_za64_f64_m(5, all, all, a1, svget4(bm, 1));                     \
        svmopa_za64_f64_m(6, all, all, a1, svget4(bm, 2));                     \
    } while (0)

#define RECT_4X1_STEP(a0, a1, a2, a3, b0)                                      \
    do {                                                                       \
        svmopa_za64_f64_m(0, all, all, a0, b0);                                \
        svmopa_za64_f64_m(1, all, all, a1, b0);                                \
        svmopa_za64_f64_m(2, all, all, a2, b0);                                \
        svmopa_za64_f64_m(3, all, all, a3, b0);                                \
    } while (0)

static inline __attribute__((always_inline)) void
rect_block_2x2(const double *ap, const double *bp, double *c, size_t ldc,
               uint32_t rows, size_t cols, size_t kc, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const svcount_t full = svptrue_c64();
    const svbool_t c0 = svwhilelt_b64_u64(0, cols);
    const svbool_t c1 = svwhilelt_b64_u64(TILE, cols);
    const size_t o1 = cols > TILE ? TILE : 0;
    if (accumulate) {
        if (rows < MR) {
            svzero_za();
        }
        const uint32_t top = rows < TILE ? rows : TILE;
        const double *row = c;
        for (uint32_t r = 0; r < top; r++) {
            svld1_hor_za64(0, r, c0, row);
            svld1_hor_za64(1, r, c1, row + o1);
            row += ldc;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svld1_hor_za64(2, r, c0, row);
            svld1_hor_za64(3, r, c1, row + o1);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    size_t p = 0;
    for (; p + 2 <= kc; p += 2) {
        const svfloat64x4_t zn = svld1_f64_x4(full, ap + p * MR);
        const svfloat64x2_t zm0 = svld1_f64_x2(full, bp + p * NR);
        const svfloat64x2_t zm1 = svld1_f64_x2(full, bp + (p + 1) * NR);
        RECT_2X2_STEP(svget4(zn, 0), svget4(zn, 1), zm0);
        RECT_2X2_STEP(svget4(zn, 2), svget4(zn, 3), zm1);
    }
    for (; p < kc; p++) {
        const svfloat64x2_t zn = svld1_f64_x2(full, ap + p * MR);
        const svfloat64x2_t zm = svld1_f64_x2(full, bp + p * NR);
        RECT_2X2_STEP(svget2(zn, 0), svget2(zn, 1), zm);
    }
    const uint32_t top = rows < TILE ? rows : TILE;
    double *row = c;
    for (uint32_t r = 0; r < top; r++) {
        svst1_hor_za64(0, r, c0, row);
        svst1_hor_za64(1, r, c1, row + o1);
        row += ldc;
    }
    for (uint32_t r = 0; r + TILE < rows; r++) {
        svst1_hor_za64(2, r, c0, row);
        svst1_hor_za64(3, r, c1, row + o1);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
rect_block_2x3(const double *ap, const double *bp, double *c, size_t ldc,
               uint32_t rows, size_t cols, size_t kc, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const svcount_t full = svptrue_c64();
    const svbool_t c0 = svwhilelt_b64_u64(0, cols);
    const svbool_t c1 = svwhilelt_b64_u64(TILE, cols);
    const svbool_t c2 = svwhilelt_b64_u64(2 * TILE, cols);
    const size_t o1 = cols > TILE ? TILE : 0;
    const size_t o2 = cols > 2 * TILE ? 2 * TILE : 0;
    if (accumulate) {
        if (rows < MR) {
            svzero_za();
        }
        const uint32_t top = rows < TILE ? rows : TILE;
        const double *row = c;
        for (uint32_t r = 0; r < top; r++) {
            svld1_hor_za64(0, r, c0, row);
            svld1_hor_za64(1, r, c1, row + o1);
            svld1_hor_za64(2, r, c2, row + o2);
            row += ldc;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svld1_hor_za64(4, r, c0, row);
            svld1_hor_za64(5, r, c1, row + o1);
            svld1_hor_za64(6, r, c2, row + o2);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    size_t p = 0;
    for (; p + 2 <= kc; p += 2) {
        const svfloat64x4_t zn = svld1_f64_x4(full, ap + p * MR);
        const svfloat64x4_t zm0 = svld1_f64_x4(full, bp + p * NR);
        const svfloat64x4_t zm1 = svld1_f64_x4(full, bp + (p + 1) * NR);
        RECT_2X3_STEP(svget4(zn, 0), svget4(zn, 1), zm0);
        RECT_2X3_STEP(svget4(zn, 2), svget4(zn, 3), zm1);
    }
    for (; p < kc; p++) {
        const svfloat64x2_t zn = svld1_f64_x2(full, ap + p * MR);
        const svfloat64x4_t zm = svld1_f64_x4(full, bp + p * NR);
        RECT_2X3_STEP(svget2(zn, 0), svget2(zn, 1), zm);
    }
    const uint32_t top = rows < TILE ? rows : TILE;
    double *row = c;
    for (uint32_t r = 0; r < top; r++) {
        svst1_hor_za64(0, r, c0, row);
        svst1_hor_za64(1, r, c1, row + o1);
        svst1_hor_za64(2, r, c2, row + o2);
        row += ldc;
    }
    for (uint32_t r = 0; r + TILE < rows; r++) {
        svst1_hor_za64(4, r, c0, row);
        svst1_hor_za64(5, r, c1, row + o1);
        svst1_hor_za64(6, r, c2, row + o2);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
wide_packed_block(const double *ap, const double *bp0, const double *bp1,
                  double *c, size_t ldc, uint32_t rows, size_t cols, size_t kc,
                  int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const svcount_t full = svptrue_c64();
    const svbool_t on0 = svwhilelt_b64_u64(0, cols);
    const svbool_t on1 = svwhilelt_b64_u64(TILE, cols);
    const svbool_t on2 = svwhilelt_b64_u64(2 * TILE, cols);
    const svbool_t on3 = svwhilelt_b64_u64(3 * TILE, cols);
    const svbool_t on4 = svwhilelt_b64_u64(4 * TILE, cols);
    const svbool_t on5 = svwhilelt_b64_u64(5 * TILE, cols);
    const svbool_t on6 = svwhilelt_b64_u64(6 * TILE, cols);
    const svbool_t on7 = svwhilelt_b64_u64(7 * TILE, cols);
    const size_t o1 = cols > TILE ? TILE : 0;
    const size_t o2 = cols > 2 * TILE ? 2 * TILE : 0;
    const size_t o3 = cols > 3 * TILE ? 3 * TILE : 0;
    const size_t o4 = cols > 4 * TILE ? 4 * TILE : 0;
    const size_t o5 = cols > 5 * TILE ? 5 * TILE : 0;
    const size_t o6 = cols > 6 * TILE ? 6 * TILE : 0;
    const size_t o7 = cols > 7 * TILE ? 7 * TILE : 0;
    if (accumulate) {
        if (rows < TILE) {
            svzero_za();
        }
        const double *row = c;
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
    for (size_t p = 0; p < kc; p++) {
        const svfloat64_t zn = svld1_f64(all, ap + p * MR);
        const svfloat64x4_t zm0 = svld1_f64_x4(full, bp0 + p * NR);
        const svfloat64x4_t zm1 = svld1_f64_x4(full, bp1 + p * NR);
        WIDE_STEP(zn, zm0, zm1);
    }
    double *row = c;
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
wide_packed_block_1x4(const double *ap, const double *bp, double *c, size_t ldc,
                      uint32_t rows, size_t cols, size_t kc, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const svcount_t full = svptrue_c64();
    const svbool_t c0 = svwhilelt_b64_u64(0, cols);
    const svbool_t c1 = svwhilelt_b64_u64(TILE, cols);
    const svbool_t c2 = svwhilelt_b64_u64(2 * TILE, cols);
    const svbool_t c3 = svwhilelt_b64_u64(3 * TILE, cols);
    const size_t o1 = cols > TILE ? TILE : 0;
    const size_t o2 = cols > 2 * TILE ? 2 * TILE : 0;
    const size_t o3 = cols > 3 * TILE ? 3 * TILE : 0;
    if (accumulate) {
        if (rows < TILE) {
            svzero_za();
        }
        const double *row = c;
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
    for (size_t p = 0; p < kc; p++) {
        const svfloat64_t zn = svld1_f64(all, ap + p * MR);
        const svfloat64x4_t zm = svld1_f64_x4(full, bp + p * NR);
        svmopa_za64_f64_m(0, all, all, zn, svget4(zm, 0));
        svmopa_za64_f64_m(1, all, all, zn, svget4(zm, 1));
        svmopa_za64_f64_m(2, all, all, zn, svget4(zm, 2));
        svmopa_za64_f64_m(3, all, all, zn, svget4(zm, 3));
    }
    double *row = c;
    for (uint32_t r = 0; r < rows; r++) {
        svst1_hor_za64(0, r, c0, row);
        svst1_hor_za64(1, r, c1, row + o1);
        svst1_hor_za64(2, r, c2, row + o2);
        svst1_hor_za64(3, r, c3, row + o3);
        row += ldc;
    }
}

// 4 x 1 tail kernel (32 rows x 1..8 cols, 4 ZA64 tiles = 4x faster than 2 x 4
// on trailing 1..8 column blocks).
static inline __attribute__((always_inline)) void
rect_block_4x1(const double *ap0, const double *ap1, const double *bp,
               double *c, size_t ldc, uint32_t rows, size_t cols, size_t kc,
               int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const svcount_t full = svptrue_c64();
    const svbool_t c0 = svwhilelt_b64_u64(0, cols);
    if (accumulate) {
        if (rows < 2 * MR) {
            svzero_za();
        }
        const double *row = c;
        for (uint32_t r = 0; r < TILE; r++) {
            svld1_hor_za64(0, r, c0, row);
            row += ldc;
        }
        for (uint32_t r = 0; r < TILE; r++) {
            svld1_hor_za64(1, r, c0, row);
            row += ldc;
        }
        const uint32_t r2 = rows - MR < TILE ? rows - MR : TILE;
        for (uint32_t r = 0; r < r2; r++) {
            svld1_hor_za64(2, r, c0, row);
            row += ldc;
        }
        for (uint32_t r = 0; r + MR + TILE < rows; r++) {
            svld1_hor_za64(3, r, c0, row);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    size_t p = 0;
    for (; p + 2 <= kc; p += 2) {
        const svfloat64x4_t zn0 = svld1_f64_x4(full, ap0 + p * MR);
        const svfloat64x4_t zn1 = svld1_f64_x4(full, ap1 + p * MR);
        const svfloat64_t b0 = svld1_f64(all, bp + p * NR);
        const svfloat64_t b1 = svld1_f64(all, bp + (p + 1) * NR);
        RECT_4X1_STEP(svget4(zn0, 0), svget4(zn0, 1), svget4(zn1, 0),
                      svget4(zn1, 1), b0);
        RECT_4X1_STEP(svget4(zn0, 2), svget4(zn0, 3), svget4(zn1, 2),
                      svget4(zn1, 3), b1);
    }
    for (; p < kc; p++) {
        const svfloat64x2_t zn0 = svld1_f64_x2(full, ap0 + p * MR);
        const svfloat64x2_t zn1 = svld1_f64_x2(full, ap1 + p * MR);
        const svfloat64_t b0 = svld1_f64(all, bp + p * NR);
        RECT_4X1_STEP(svget2(zn0, 0), svget2(zn0, 1), svget2(zn1, 0),
                      svget2(zn1, 1), b0);
    }
    double *row = c;
    for (uint32_t r = 0; r < TILE; r++) {
        svst1_hor_za64(0, r, c0, row);
        row += ldc;
    }
    for (uint32_t r = 0; r < TILE; r++) {
        svst1_hor_za64(1, r, c0, row);
        row += ldc;
    }
    const uint32_t r2 = rows - MR < TILE ? rows - MR : TILE;
    for (uint32_t r = 0; r < r2; r++) {
        svst1_hor_za64(2, r, c0, row);
        row += ldc;
    }
    for (uint32_t r = 0; r + MR + TILE < rows; r++) {
        svst1_hor_za64(3, r, c0, row);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
rect_panel_inner(const double *ap, const double *bp, double *c, size_t ldc,
                 uint32_t rows, size_t cols, size_t kc, int accumulate,
                 int last)
    __arm_streaming __arm_inout("za")
{
    if (rows <= TILE && !last) {
        size_t j = 0;
        for (; j + NR < cols; j += WIDE_COLS) {
            wide_packed_block(ap, bp + j * kc, bp + (j + NR) * kc, c + j, ldc,
                              rows, cols - j, kc, accumulate);
        }
        if (j < cols) {
            wide_packed_block_1x4(ap, bp + j * kc, c + j, ldc, rows, cols - j,
                                  kc, accumulate);
        }
        return;
    }
    size_t j = 0;
    for (; j + 3 * TILE < cols; j += NR) {
        rect_block(ap, bp + j * kc, c + j, ldc, rows, cols - j, kc, accumulate,
                   last);
    }
    if (j < cols) {
        const size_t rem = cols - j;
        if (rem <= 2 * TILE) {
            rect_block_2x2(ap, bp + j * kc, c + j, ldc, rows, rem, kc,
                           accumulate);
        } else {
            rect_block_2x3(ap, bp + j * kc, c + j, ldc, rows, rem, kc,
                           accumulate);
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void rect_panel(const double *ap, const double *bp, double *c,
                       size_t ldc, uint32_t rows, size_t cols, size_t kc,
                       int accumulate, int last)
{
    rect_panel_inner(ap, bp, c, ldc, rows, cols, kc, accumulate, last);
}

static inline __attribute__((always_inline)) void
rect_panel_pair_inner(const double *ap0, const double *ap1, const double *bp,
                      double *c, size_t ldc, uint32_t rows, size_t cols,
                      size_t kc, int accumulate, int last)
    __arm_streaming __arm_inout("za")
{
    const size_t full_nr = (cols / NR) * NR;
    const size_t rem = cols - full_nr;
    for (size_t j = 0; j < full_nr; j += NR) {
        rect_block(ap0, bp + j * kc, c + j, ldc, MR, NR, kc, accumulate, last);
        rect_block(ap1, bp + j * kc, c + (size_t)MR * ldc + j, ldc, rows - MR,
                   NR, kc, accumulate, last);
    }
    if (rem > 0) {
        if (rem <= TILE) {
            rect_block_4x1(ap0, ap1, bp + full_nr * kc, c + full_nr, ldc, rows,
                           rem, kc, accumulate);
        } else if (rem <= 2 * TILE) {
            rect_block_2x2(ap0, bp + full_nr * kc, c + full_nr, ldc, MR, rem,
                           kc, accumulate);
            rect_block_2x2(ap1, bp + full_nr * kc,
                           c + (size_t)MR * ldc + full_nr, ldc, rows - MR, rem,
                           kc, accumulate);
        } else if (rem <= 3 * TILE) {
            rect_block_2x3(ap0, bp + full_nr * kc, c + full_nr, ldc, MR, rem,
                           kc, accumulate);
            rect_block_2x3(ap1, bp + full_nr * kc,
                           c + (size_t)MR * ldc + full_nr, ldc, rows - MR, rem,
                           kc, accumulate);
        } else {
            rect_block(ap0, bp + full_nr * kc, c + full_nr, ldc, MR, rem, kc,
                       accumulate, last);
            rect_block(ap1, bp + full_nr * kc, c + (size_t)MR * ldc + full_nr,
                       ldc, rows - MR, rem, kc, accumulate, last);
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void rect_panel_pair(const double *ap0, const double *ap1,
                            const double *bp, double *c, size_t ldc,
                            uint32_t rows, size_t cols, size_t kc,
                            int accumulate, int last)
{
    rect_panel_pair_inner(ap0, ap1, bp, c, ldc, rows, cols, kc, accumulate,
                          last);
}

// C[0..rows) x [0..32) (+)= Ap * B[0..kc, 0..32) reading B unpacked in place
// (32 doubles = 256 bytes = 2 cache lines per k-step) with 2 x 4 FMOPA.D.
static inline __attribute__((always_inline)) void
rect_unpacked_block(const double *ap, const double *b, size_t ldb, double *c,
                    size_t ldc, uint32_t rows, size_t cols, size_t kc,
                    int accumulate, int pf)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const svcount_t full = svptrue_c64();
    const svcount_t live = svwhilelt_c64_u64(0, cols, 4);
    const svbool_t c0 = svwhilelt_b64_u64(0, cols);
    const svbool_t c1 = svwhilelt_b64_u64(TILE, cols);
    const svbool_t c2 = svwhilelt_b64_u64(2 * TILE, cols);
    const svbool_t c3 = svwhilelt_b64_u64(3 * TILE, cols);
    const size_t o1 = cols > TILE ? TILE : 0;
    const size_t o2 = cols > 2 * TILE ? 2 * TILE : 0;
    const size_t o3 = cols > 3 * TILE ? 3 * TILE : 0;
    const int do_pf = pf && ldb >= 256u;
    if (accumulate) {
        if (rows < MR) {
            svzero_za();
        }
        const uint32_t top = rows < TILE ? rows : TILE;
        const double *row = c;
        for (uint32_t r = 0; r < top; r++) {
            svld1_hor_za64(0, r, c0, row);
            svld1_hor_za64(1, r, c1, row + o1);
            svld1_hor_za64(2, r, c2, row + o2);
            svld1_hor_za64(3, r, c3, row + o3);
            row += ldc;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svld1_hor_za64(4, r, c0, row);
            svld1_hor_za64(5, r, c1, row + o1);
            svld1_hor_za64(6, r, c2, row + o2);
            svld1_hor_za64(7, r, c3, row + o3);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    size_t p = 0;
    for (; p + 4 <= kc; p += 4) {
        if (do_pf && p + 12 <= kc) {
            __builtin_prefetch(b + (p + 8) * ldb);
            __builtin_prefetch(b + (p + 8) * ldb + o2);
            __builtin_prefetch(b + (p + 9) * ldb);
            __builtin_prefetch(b + (p + 9) * ldb + o2);
            __builtin_prefetch(b + (p + 10) * ldb);
            __builtin_prefetch(b + (p + 10) * ldb + o2);
            __builtin_prefetch(b + (p + 11) * ldb);
            __builtin_prefetch(b + (p + 11) * ldb + o2);
        }
        const svfloat64x4_t zn0 = svld1_f64_x4(full, ap + p * MR);
        const svfloat64x4_t zm0 = svld1_f64_x4(live, b + p * ldb);
        const svfloat64x4_t zm1 = svld1_f64_x4(live, b + (p + 1) * ldb);
        RECT_STEP(svget4(zn0, 0), svget4(zn0, 1), zm0);
        const svfloat64x4_t zn1 = svld1_f64_x4(full, ap + (p + 2) * MR);
        const svfloat64x4_t zm2 = svld1_f64_x4(live, b + (p + 2) * ldb);
        RECT_STEP(svget4(zn0, 2), svget4(zn0, 3), zm1);
        const svfloat64x4_t zm3 = svld1_f64_x4(live, b + (p + 3) * ldb);
        RECT_STEP(svget4(zn1, 0), svget4(zn1, 1), zm2);
        RECT_STEP(svget4(zn1, 2), svget4(zn1, 3), zm3);
    }
    for (; p < kc; p++) {
        const svfloat64x2_t zn = svld1_f64_x2(full, ap + p * MR);
        const svfloat64x4_t zm = svld1_f64_x4(live, b + p * ldb);
        RECT_STEP(svget2(zn, 0), svget2(zn, 1), zm);
    }
    const uint32_t top = rows < TILE ? rows : TILE;
    double *row = c;
    for (uint32_t r = 0; r < top; r++) {
        svst1_hor_za64(0, r, c0, row);
        svst1_hor_za64(1, r, c1, row + o1);
        svst1_hor_za64(2, r, c2, row + o2);
        svst1_hor_za64(3, r, c3, row + o3);
        row += ldc;
    }
    for (uint32_t r = 0; r + TILE < rows; r++) {
        svst1_hor_za64(4, r, c0, row);
        svst1_hor_za64(5, r, c1, row + o1);
        svst1_hor_za64(6, r, c2, row + o2);
        svst1_hor_za64(7, r, c3, row + o3);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
rect_unpacked_block_2x2(const double *ap, const double *b, size_t ldb,
                        double *c, size_t ldc, uint32_t rows, size_t cols,
                        size_t kc, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const svcount_t full = svptrue_c64();
    const svcount_t live = svwhilelt_c64_u64(0, cols, 2);
    const svbool_t c0 = svwhilelt_b64_u64(0, cols);
    const svbool_t c1 = svwhilelt_b64_u64(TILE, cols);
    const size_t o1 = cols > TILE ? TILE : 0;
    if (accumulate) {
        if (rows < MR) {
            svzero_za();
        }
        const uint32_t top = rows < TILE ? rows : TILE;
        const double *row = c;
        for (uint32_t r = 0; r < top; r++) {
            svld1_hor_za64(0, r, c0, row);
            svld1_hor_za64(1, r, c1, row + o1);
            row += ldc;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svld1_hor_za64(2, r, c0, row);
            svld1_hor_za64(3, r, c1, row + o1);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    size_t p = 0;
    for (; p + 2 <= kc; p += 2) {
        const svfloat64x4_t zn = svld1_f64_x4(full, ap + p * MR);
        const svfloat64x2_t zm0 = svld1_f64_x2(live, b + p * ldb);
        const svfloat64x2_t zm1 = svld1_f64_x2(live, b + (p + 1) * ldb);
        RECT_2X2_STEP(svget4(zn, 0), svget4(zn, 1), zm0);
        RECT_2X2_STEP(svget4(zn, 2), svget4(zn, 3), zm1);
    }
    for (; p < kc; p++) {
        const svfloat64x2_t zn = svld1_f64_x2(full, ap + p * MR);
        const svfloat64x2_t zm = svld1_f64_x2(live, b + p * ldb);
        RECT_2X2_STEP(svget2(zn, 0), svget2(zn, 1), zm);
    }
    const uint32_t top = rows < TILE ? rows : TILE;
    double *row = c;
    for (uint32_t r = 0; r < top; r++) {
        svst1_hor_za64(0, r, c0, row);
        svst1_hor_za64(1, r, c1, row + o1);
        row += ldc;
    }
    for (uint32_t r = 0; r + TILE < rows; r++) {
        svst1_hor_za64(2, r, c0, row);
        svst1_hor_za64(3, r, c1, row + o1);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
rect_unpacked_block_2x3(const double *ap, const double *b, size_t ldb,
                        double *c, size_t ldc, uint32_t rows, size_t cols,
                        size_t kc, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const svcount_t full = svptrue_c64();
    const svcount_t live = svwhilelt_c64_u64(0, cols, 4);
    const svbool_t c0 = svwhilelt_b64_u64(0, cols);
    const svbool_t c1 = svwhilelt_b64_u64(TILE, cols);
    const svbool_t c2 = svwhilelt_b64_u64(2 * TILE, cols);
    const size_t o1 = cols > TILE ? TILE : 0;
    const size_t o2 = cols > 2 * TILE ? 2 * TILE : 0;
    if (accumulate) {
        if (rows < MR) {
            svzero_za();
        }
        const uint32_t top = rows < TILE ? rows : TILE;
        const double *row = c;
        for (uint32_t r = 0; r < top; r++) {
            svld1_hor_za64(0, r, c0, row);
            svld1_hor_za64(1, r, c1, row + o1);
            svld1_hor_za64(2, r, c2, row + o2);
            row += ldc;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svld1_hor_za64(4, r, c0, row);
            svld1_hor_za64(5, r, c1, row + o1);
            svld1_hor_za64(6, r, c2, row + o2);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    size_t p = 0;
    for (; p + 2 <= kc; p += 2) {
        const svfloat64x4_t zn = svld1_f64_x4(full, ap + p * MR);
        const svfloat64x4_t zm0 = svld1_f64_x4(live, b + p * ldb);
        const svfloat64x4_t zm1 = svld1_f64_x4(live, b + (p + 1) * ldb);
        RECT_2X3_STEP(svget4(zn, 0), svget4(zn, 1), zm0);
        RECT_2X3_STEP(svget4(zn, 2), svget4(zn, 3), zm1);
    }
    for (; p < kc; p++) {
        const svfloat64x2_t zn = svld1_f64_x2(full, ap + p * MR);
        const svfloat64x4_t zm = svld1_f64_x4(live, b + p * ldb);
        RECT_2X3_STEP(svget2(zn, 0), svget2(zn, 1), zm);
    }
    const uint32_t top = rows < TILE ? rows : TILE;
    double *row = c;
    for (uint32_t r = 0; r < top; r++) {
        svst1_hor_za64(0, r, c0, row);
        svst1_hor_za64(1, r, c1, row + o1);
        svst1_hor_za64(2, r, c2, row + o2);
        row += ldc;
    }
    for (uint32_t r = 0; r + TILE < rows; r++) {
        svst1_hor_za64(4, r, c0, row);
        svst1_hor_za64(5, r, c1, row + o1);
        svst1_hor_za64(6, r, c2, row + o2);
        row += ldc;
    }
}

static inline __attribute__((always_inline)) void
thin_unpacked_col_block(const double *ap_all, size_t m, const double *b,
                        size_t ldb, double *c, size_t ldc, size_t rem_cols,
                        size_t kc, int accumulate)
    __arm_streaming __arm_inout("za")
{
    for (size_t i0 = 0; i0 < m; i0 += MR) {
        const uint32_t rows = (uint32_t)(m - i0 < MR ? m - i0 : MR);
        if (rem_cols <= 2 * TILE) {
            rect_unpacked_block_2x2(ap_all + i0 * kc, b, ldb, c + i0 * ldc, ldc,
                                    rows, rem_cols, kc, accumulate);
        } else if (rem_cols <= 3 * TILE) {
            rect_unpacked_block_2x3(ap_all + i0 * kc, b, ldb, c + i0 * ldc, ldc,
                                    rows, rem_cols, kc, accumulate);
        } else {
            rect_unpacked_block(ap_all + i0 * kc, b, ldb, c + i0 * ldc, ldc,
                                rows, rem_cols, kc, accumulate, i0 == 0);
        }
    }
}

static inline __attribute__((always_inline)) void
thin_unpacked_panel_inner(const double *ap_all, size_t m, const double *b,
                          size_t ldb, double *c, size_t ldc, size_t cols,
                          size_t kc, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const size_t full16 = (m / MR) * MR;
    const uint32_t tail = (uint32_t)(m - full16);
    if (tail == 0 || tail > TILE) {
        for (size_t j = 0; j < cols; j += NR) {
            thin_unpacked_col_block(ap_all, m, b + j, ldb, c + j, ldc, cols - j,
                                    kc, accumulate);
        }
        return;
    }
    for (size_t j = 0; j < cols; j += WIDE_COLS) {
        const size_t rem_cols = cols - j;
        thin_unpacked_col_block(ap_all, full16, b + j, ldb, c + j, ldc,
                                rem_cols < NR ? rem_cols : NR, kc, accumulate);
        if (rem_cols > NR) {
            thin_unpacked_col_block(ap_all, full16, b + j + NR, ldb,
                                    c + j + NR, ldc, rem_cols - NR, kc,
                                    accumulate);
        }
        wide_block(ap_all + full16 * kc, b + j, ldb, c + full16 * ldc + j, ldc,
                   tail, rem_cols, kc, accumulate);
    }
}

__arm_locally_streaming __arm_new("za")
static void thin_unpacked_panel(const double *ap_all, size_t m, const double *b,
                                size_t ldb, double *c, size_t ldc, size_t cols,
                                size_t kc, int accumulate)
{
    thin_unpacked_panel_inner(ap_all, m, b, ldb, c, ldc, cols, kc, accumulate);
}

// Single-streaming-entry path for small single-thread thin-m calls:
// packs A into a caller-provided scratch buffer using 4-tile 16x16 transposes
// and multiplies over unpacked B without leaving streaming mode.
__arm_locally_streaming __arm_new("za")
static void thin_unpacked_small_1t(const double *a, const double *b, double *c,
                                   size_t m, size_t n, size_t k, double *ap_buf)
{
    const svbool_t all = svptrue_b64();
    const size_t full16 = (m / MR) * MR;
    const uint32_t tail = (uint32_t)(m - full16);
    for (size_t i0 = 0; i0 < full16; i0 += MR) {
        const double *base = a + i0 * k;
        double *out = ap_buf + i0 * k;
        size_t q = 0;
        while (q < k) {
            if (q + MR <= k) {
                for (uint32_t r = 0; r < TILE; r++) {
                    const double *row = base + (size_t)r * k + q;
                    svld1_hor_za64(0, r, all, row);
                    svld1_hor_za64(1, r, all, row + TILE);
                }
                for (uint32_t r = 0; r < TILE; r++) {
                    const double *row = base + (size_t)(r + TILE) * k + q;
                    svld1_hor_za64(2, r, all, row);
                    svld1_hor_za64(3, r, all, row + TILE);
                }
                double *dst0 = out + q * MR;
                for (uint32_t col = 0; col < TILE; col++) {
                    svst1_ver_za64(0, col, all, dst0 + col * MR);
                    svst1_ver_za64(2, col, all, dst0 + col * MR + TILE);
                }
                double *dst1 = out + (q + TILE) * MR;
                for (uint32_t col = 0; col < TILE; col++) {
                    svst1_ver_za64(1, col, all, dst1 + col * MR);
                    svst1_ver_za64(3, col, all, dst1 + col * MR + TILE);
                }
                q += MR;
            } else {
                const svbool_t cols = svwhilelt_b64_u64(q, k);
                for (uint32_t r = 0; r < TILE; r++) {
                    svld1_hor_za64(0, r, cols, base + (size_t)r * k + q);
                }
                for (uint32_t r = 0; r < TILE; r++) {
                    svld1_hor_za64(1, r, cols,
                                   base + (size_t)(r + TILE) * k + q);
                }
                const size_t steps = k - q < TILE ? k - q : TILE;
                double *dst = out + q * MR;
                for (uint32_t col = 0; col < steps; col++) {
                    svst1_ver_za64(0, col, all, dst + col * MR);
                    svst1_ver_za64(1, col, all, dst + col * MR + TILE);
                }
                q += TILE;
            }
        }
    }
    if (tail > 0) {
        const uint32_t width = tail <= TILE ? TILE : MR;
        double *out = ap_buf + full16 * k;
        for (uint32_t g = 0; g < width; g += TILE) {
            for (size_t q = 0; q < k; q += TILE) {
                const svbool_t cols = svwhilelt_b64_u64(q, k);
                for (uint32_t r = 0; r < TILE; r++) {
                    const uint32_t row = g + r;
                    if (row < tail) {
                        svld1_hor_za64(0, r, cols,
                                       a + (full16 + row) * k + q);
                    } else {
                        svld1_hor_za64(0, r, svpfalse_b(), a);
                    }
                }
                const size_t steps = k - q < TILE ? k - q : TILE;
                for (uint32_t col = 0; col < steps; col++) {
                    svst1_ver_za64(0, col, all, out + (q + col) * width + g);
                }
            }
        }
    }
    thin_unpacked_panel_inner(ap_buf, m, b, n, c, n, n, k, 0);
}

static void thin_pack_a_pass(const double *a, size_t m, size_t k, size_t p0,
                             size_t pkc, double *dst)
{
    const size_t full16 = (m / MR) * MR;
    const uint32_t tail = (uint32_t)(m - full16);
    for (size_t i0 = 0; i0 < full16; i0 += MR) {
        pack_a_fast(a + i0 * k, k, MR, p0, pkc, dst + i0 * pkc, 0);
    }
    if (tail > TILE) {
        pack_a(a + full16 * k, k, tail, p0, pkc, MR, dst + full16 * pkc);
    } else if (tail > 0) {
        pack_a(a + full16 * k, k, tail, p0, pkc, TILE, dst + full16 * pkc);
    }
}

static inline int thin_unpacked_shape(size_t m, size_t n, size_t k)
{
    if (!(m > TILE && k > 32 && n > NARROW_COLS)) {
        return 0;
    }
    if (m <= THIN_UNPACKED_MAX_M) {
        return 1;
    }
    if (m > THIN_UNPACKED_WIDE_M || m >= n) {
        return 0;
    }
    const double b_bytes = (double)n * (double)k * (double)sizeof(double);
    if (n >= COL_AHEAD_MIN_COLS && n < THIN_COL_AHEAD_MIN_N &&
        b_bytes >= (double)COL_AHEAD_MIN_B) {
        return 0;
    }
    return 1;
}

static inline size_t thin_unpacked_align(size_t m)
{
    const size_t tail = m % MR;
    return (tail > 0 && tail <= TILE) ? WIDE_COLS : NR;
}

static void dgemm_thin_unpacked(dgemm_job *job, double *ap_local)
{
    const size_t n = job->n, k = job->k;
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
        for (size_t p0 = 0; p0 < k; p0 += THIN_UNPACKED_KC) {
            const size_t pkc =
                k - p0 < THIN_UNPACKED_KC ? k - p0 : THIN_UNPACKED_KC;
            const double *ap;
            if (job->thin_ap_shared != NULL) {
                ap = job->thin_ap_shared + p0 * m_pad;
            } else {
                thin_pack_a_pass(job->a, job->m, k, p0, pkc, ap_local);
                ap = ap_local;
            }
            thin_unpacked_panel(ap, job->m, job->b + p0 * n + c0, n,
                                job->c + c0, n, c1 - c0, pkc, p0 > 0);
        }
    }
}

static int narrow_wide(size_t m, size_t n, size_t k)
{
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    return m > TILE && k > 32 && n <= NARROW_COLS && flops >= 2.0e8;
}

__arm_locally_streaming __arm_new("za")
static void pack_a_rows(const dgemm_job *job, size_t r0, size_t r1, size_t p0,
                        size_t kc, double *apass, int wide_ahead)
{
    const size_t k = job->k;
    for (size_t i0 = r0; i0 < r1; i0 += MR) {
        const uint32_t rows = (uint32_t)(r1 - i0 < MR ? r1 - i0 : MR);
        if (wide_ahead) {
            pack_a_ahead_inner(job->a + i0 * k, k, rows, p0, kc, MR,
                               apass + (i0 - r0) * kc);
        } else {
            pack_a_fast_inner(job->a + i0 * k, k, rows, p0, kc,
                              apass + (i0 - r0) * kc, job->fast_pack_a);
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void dgemm_strip(dgemm_job *job, double *ap, size_t r0, size_t r1,
                        size_t p0, size_t kc, size_t jc, size_t nc,
                        const double *panel, double *apass, int last,
                        int wide_ahead)
{
    const size_t n = job->n, k = job->k;
    const size_t rem_c = nc % NR;
    const int use_pair = rem_c > 0 && rem_c <= TILE;
    size_t i0 = r0;
    while (i0 < r1) {
        if (use_pair && i0 + MR < r1) {
            const uint32_t rows =
                (uint32_t)(r1 - i0 < 2 * MR ? r1 - i0 : 2 * MR);
            const double *b0;
            const double *b1;
            if (apass != NULL) {
                b0 = apass + (i0 - r0) * kc;
                b1 = apass + (i0 + MR - r0) * kc;
            } else {
                double *ap0 = ap;
                double *ap1 = ap + kc * MR;
                if (wide_ahead) {
                    pack_a_ahead_inner(job->a + i0 * k, k, MR, p0, kc, MR, ap0);
                    pack_a_ahead_inner(job->a + (i0 + MR) * k, k, rows - MR, p0,
                                       kc, MR, ap1);
                } else {
                    pack_a_fast_inner(job->a + i0 * k, k, MR, p0, kc, ap0,
                                      job->fast_pack_a);
                    pack_a_fast_inner(job->a + (i0 + MR) * k, k, rows - MR, p0,
                                      kc, ap1, job->fast_pack_a);
                }
                b0 = ap0;
                b1 = ap1;
            }
            rect_panel_pair_inner(b0, b1, panel, job->c + i0 * n + jc, n, rows,
                                  nc, kc, p0 > 0, last);
            i0 += 2 * MR;
        } else {
            const uint32_t rows = (uint32_t)(r1 - i0 < MR ? r1 - i0 : MR);
            const double *block = apass != NULL ? apass + (i0 - r0) * kc : ap;
            if (apass == NULL) {
                if (wide_ahead) {
                    pack_a_ahead_inner(job->a + i0 * k, k, rows, p0, kc, MR,
                                       ap);
                } else {
                    pack_a_fast_inner(job->a + i0 * k, k, rows, p0, kc, ap,
                                      job->fast_pack_a);
                }
            }
            rect_panel_inner(block, panel, job->c + i0 * n + jc, n, rows, nc,
                             kc, p0 > 0, last);
            i0 += MR;
        }
    }
}

static void dgemm_rect(dgemm_job *job, double *ap, uint32_t part,
                       uint32_t share, size_t r0, size_t r1, size_t c0,
                       size_t c1)
{
    const size_t n = job->n, k = job->k;
    if (r0 >= r1 || c0 >= c1) {
        return;
    }
    if (k == 0) {
        for (size_t r = r0; r < r1; r++) {
            memset(job->c + r * n + c0, 0, (c1 - c0) * sizeof(double));
        }
        return;
    }
    const int ahead = narrow_wide(job->m, n, k);
    const int stream_c =
        !job->merge &&
        (double)job->m * (double)n * (double)sizeof(double) >=
            (double)STREAM_C_BYTES;
    if (k <= TILE && r1 - r0 > TILE) {
        narrow_k_rows(job->a + r0 * k, k, job->b + c0, n, job->c + r0 * n + c0,
                      n, (uint32_t)(r1 - r0), c1 - c0, k, ap);
        return;
    }
    if (r1 - r0 <= TILE) {
        const uint32_t rows = (uint32_t)(r1 - r0);
        for (size_t p0 = 0; p0 < k; p0 += KC_WIDE) {
            const size_t kc = k - p0 < KC_WIDE ? k - p0 : KC_WIDE;
            pack_a(job->a + r0 * k, k, rows, p0, kc, TILE, ap);
            wide_panel(ap, job->b + p0 * n + c0, n, job->c + r0 * n + c0, n,
                       rows, c1 - c0, kc, p0 > 0);
        }
        return;
    }
    const size_t kcmax = job->kc;
    const size_t ncmax = job->nc;
    const size_t share_cols =
        share != 0 ? ((ncmax + share - 1) / share + NR - 1) / NR * NR : 0;
    double *panel = share != 0 ? job->shared_panel : ap + 2 * kcmax * MR;
    double *apass = job->a_pass_base != NULL
                        ? job->a_pass_base + job->a_pass_stride * part
                        : NULL;
    for (size_t p0 = 0; p0 < k; p0 += kcmax) {
        const size_t kc = k - p0 < kcmax ? k - p0 : kcmax;
        if (apass != NULL) {
            pack_a_rows(job, r0, r1, p0, kc, apass, ahead);
        }
        for (size_t jc = c0; jc < c1; jc += ncmax) {
            const size_t nc = c1 - jc < ncmax ? c1 - jc : ncmax;
            if (share == 0) {
                pack_b(job->b + p0 * n + jc, n, kc, nc, kc * nc, panel);
            } else {
                const size_t lo = part * share_cols;
                const size_t hi = lo + share_cols < nc ? lo + share_cols : nc;
                if (lo < hi) {
                    pack_b(job->b + p0 * n + jc + lo, n, kc, hi - lo, kc * nc,
                           panel + lo * kc);
                }
            }
            if (share != 0) {
                bm_sme_barrier_wait(&job->bar);
            }
            dgemm_strip(job, ap, r0, r1, p0, kc, jc, nc, panel, apass,
                        stream_c && p0 + kc == k, ahead);
            if (share != 0) {
                bm_sme_barrier_wait(&job->bar);
            }
        }
    }
}

static size_t dgemm_strips(const dgemm_job *job)
{
    if (job->nc0 != 0) {
        return 1 + (job->n - job->nc0 + job->nc - 1) / job->nc;
    }
    return (job->n + job->nc - 1) / job->nc;
}

static void dgemm_panel_at(const dgemm_job *job, size_t t, size_t strips,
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
            *jc = job->nc0 + (strip - 1) * job->nc;
            *nc = job->n - *jc < job->nc ? job->n - *jc : job->nc;
        }
        return;
    }
    *jc = strip * job->nc;
    *nc = job->n - *jc < job->nc ? job->n - *jc : job->nc;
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
        const uint64_t next = (uint64_t)(lo + 1) | ((uint64_t)hi << 32);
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
        const uint64_t next = (uint64_t)lo | ((uint64_t)(hi - 1) << 32);
        if (atomic_compare_exchange_weak_explicit(
                range, &cur, next, memory_order_relaxed,
                memory_order_relaxed)) {
            *blk = hi - 1;
            return 1;
        }
    }
}

static inline int claim_lo2(_Atomic uint64_t *range, size_t *blk, size_t *cnt)
{
    uint64_t cur = atomic_load_explicit(range, memory_order_relaxed);
    for (;;) {
        const uint32_t lo = (uint32_t)cur;
        const uint32_t hi = (uint32_t)(cur >> 32);
        if (lo >= hi) {
            return 0;
        }
        const uint32_t take = hi - lo >= 2 ? 2u : 1u;
        const uint64_t next = (uint64_t)(lo + take) | ((uint64_t)hi << 32);
        if (atomic_compare_exchange_weak_explicit(
                range, &cur, next, memory_order_relaxed,
                memory_order_relaxed)) {
            *blk = lo;
            *cnt = take;
            return 1;
        }
    }
}

static inline int claim_hi2(_Atomic uint64_t *range, size_t *blk, size_t *cnt)
{
    uint64_t cur = atomic_load_explicit(range, memory_order_relaxed);
    for (;;) {
        const uint32_t lo = (uint32_t)cur;
        const uint32_t hi = (uint32_t)(cur >> 32);
        if (lo >= hi) {
            return 0;
        }
        const uint32_t take = hi - lo >= 2 ? 2u : 1u;
        const uint64_t next = (uint64_t)lo | ((uint64_t)(hi - take) << 32);
        if (atomic_compare_exchange_weak_explicit(
                range, &cur, next, memory_order_relaxed,
                memory_order_relaxed)) {
            *blk = hi - take;
            *cnt = take;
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

static inline int b0_done(const dgemm_job *job)
{
    return atomic_load_explicit(&job->b0_done_cnt, memory_order_acquire) >=
           job->packers;
}

static inline void panel0_slice(size_t nc, uint32_t p, uint32_t total,
                                size_t *lo_out, size_t *hi_out)
{
    const size_t nblks = (nc + NR - 1) / NR;
    size_t lo = ((size_t)p * nblks / total) * NR;
    size_t hi = ((size_t)(p + 1) * nblks / total) * NR;
    if (lo > nc) {
        lo = nc;
    }
    if (hi > nc) {
        hi = nc;
    }
    *lo_out = lo;
    *hi_out = hi;
}

static inline void pack_a_neon_claim(dgemm_job *job, size_t b, double *sapass)
{
    if (!try_claim_a(job->a_state, b)) {
        return;
    }
    const size_t i0 = b * MR;
    const uint32_t rows = (uint32_t)(job->m - i0 < MR ? job->m - i0 : MR);
    pack_a_neon_block(job->a + i0 * job->k, job->k, rows, 0, job->k,
                      sapass + b * MR * job->k);
    atomic_store_explicit(&job->a_state[b], 2, memory_order_release);
}

static inline void pack_a_sme_claim(dgemm_job *job, size_t b, double *sapass)
{
    if (!try_claim_a(job->a_state, b)) {
        return;
    }
    const size_t i0 = b * MR;
    const uint32_t rows = (uint32_t)(job->m - i0 < MR ? job->m - i0 : MR);
    pack_a_fast(job->a + i0 * job->k, job->k, rows, 0, job->k,
                sapass + b * MR * job->k, job->fast_pack_a);
    atomic_store_explicit(&job->a_state[b], 2, memory_order_release);
}

// Waits until *addr >= want without hammering the cluster's load queue while a
// helper sits idle ahead of the engines. Outside ThreadSanitizer, ldaxr arms
// the local monitor and wfe halts the core until the release store clears the
// cache line; under ThreadSanitizer, yields cleanly via sched_yield.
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

static inline void wait_ge_u32(_Atomic uint32_t *addr, uint32_t want)
{
    while (atomic_load_explicit(addr, memory_order_acquire) < want) {
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
        sched_yield();
        continue;
#endif
#endif
        uint32_t val;
        __asm__ volatile("ldaxr %w0, [%1]\n\t"
                         "cmp %w0, %w2\n\t"
                         "b.hs 1f\n\t"
                         "wfe\n\t"
                         "1:\n\t"
                         "clrex"
                         : "=&r"(val)
                         : "r"(addr), "r"(want)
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

// Single-pass two-engine pack-ahead with two-ended dynamic row claiming and
// startup helpers splitting panel 0 of B and NEON-packing unclaimed A blocks.
static void dgemm_panels_ahead_dyn(dgemm_job *job, uint32_t part, size_t strips)
{
    const size_t n = job->n, k = job->k;
    const size_t panel_doubles = job->panel_doubles;
    double *sapass = job->a_pass_base;
    if (part == 2) {
        for (size_t t = 0; t < strips; t++) {
            if (t >= 2) {
                wait_ge_size(&job->part_done[0].v, t - 1);
                wait_ge_size(&job->part_done[1].v, t - 1);
            }
            size_t p0, pkc, jc, nc;
            dgemm_panel_at(job, t, strips, &p0, &pkc, &jc, &nc);
            if (t == 0) {
                size_t lo, hi;
                panel0_slice(nc, 0, job->packers, &lo, &hi);
                if (lo < hi) {
                    pack_b(job->b + jc + lo, n, pkc, hi - lo, pkc * nc,
                           job->shared_panel + lo * pkc);
                }
                atomic_fetch_add_explicit(&job->b0_done_cnt, 1,
                                          memory_order_release);
                atomic_store_explicit(&job->panel_ready, 1,
                                      memory_order_release);
            } else {
                pack_b(job->b + jc, n, pkc, nc, pkc * nc,
                       job->shared_panel + (t & 1) * panel_doubles);
                atomic_store_explicit(&job->panel_ready, t + 1,
                                      memory_order_release);
            }
        }
        return;
    }
    if (part >= 3) {
        size_t p0, pkc, jc, nc;
        dgemm_panel_at(job, 0, strips, &p0, &pkc, &jc, &nc);
        size_t lo, hi;
        panel0_slice(nc, part - 2, job->packers, &lo, &hi);
        if (lo < hi) {
            pack_b(job->b + jc + lo, n, pkc, hi - lo, pkc * nc,
                   job->shared_panel + lo * pkc);
        }
        atomic_fetch_add_explicit(&job->b0_done_cnt, 1, memory_order_release);
        if (part == 3 && job->packers >= 3) {
            const size_t start = job->blocks > 2 ? job->blocks - 2 : job->blocks;
            for (size_t idx = start; idx > 0; idx--) {
                pack_a_neon_claim(job, idx - 1, sapass);
            }
            for (size_t idx = job->blocks; idx > start; idx--) {
                pack_a_neon_claim(job, idx - 1, sapass);
            }
        } else if (part == 4) {
            const size_t start = job->blocks > 2 ? 2 : 0;
            for (size_t b = start; b < job->blocks; b++) {
                pack_a_neon_claim(job, b, sapass);
            }
            for (size_t b = 0; b < start; b++) {
                pack_a_neon_claim(job, b, sapass);
            }
        } else {
            size_t b_lo = job->blocks / 2;
            size_t b_hi = b_lo;
            while (b_lo > 0 || b_hi < job->blocks) {
                if (b_hi < job->blocks) {
                    pack_a_neon_claim(job, b_hi++, sapass);
                }
                if (b_lo > 0) {
                    pack_a_neon_claim(job, --b_lo, sapass);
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
            pack_a_sme_claim(job, idx - 1, sapass);
        }
    }
    while (!b0_done(job)) {
        spin_pause();
    }
    for (size_t t = 0; t < strips; t++) {
        if (t > 0) {
            while (atomic_load_explicit(&job->panel_ready,
                                        memory_order_acquire) <= t) {
                spin_pause();
            }
        }
        size_t p0, pkc, jc, nc;
        dgemm_panel_at(job, t, strips, &p0, &pkc, &jc, &nc);
        const double *panel = job->shared_panel + (t & 1) * panel_doubles;
        const size_t rem_c = nc % NR;
        if (rem_c > 0 && rem_c <= TILE) {
            size_t b = 0, take = 0;
            while (part == 0 ? claim_lo2(&job->strip_claim[t], &b, &take)
                             : claim_hi2(&job->strip_claim[t], &b, &take)) {
                for (size_t off = 0; off < take; off++) {
                    const size_t bi = b + off;
                    if (atomic_load_explicit(&job->a_state[bi],
                                             memory_order_acquire) != 2) {
                        const size_t ri0 = bi * MR;
                        const uint32_t rrows = (uint32_t)(
                            job->m - ri0 < MR ? job->m - ri0 : MR);
                        if (try_claim_a(job->a_state, bi)) {
                            pack_a_fast(job->a + ri0 * k, k, rrows, 0, pkc,
                                        sapass + bi * MR * pkc,
                                        job->fast_pack_a);
                            atomic_store_explicit(&job->a_state[bi], 2,
                                                  memory_order_release);
                        } else {
                            while (atomic_load_explicit(
                                       &job->a_state[bi],
                                       memory_order_acquire) != 2) {
                                spin_pause();
                            }
                        }
                    }
                }
                const size_t i0 = b * MR;
                if (take == 2) {
                    const uint32_t rows = (uint32_t)(
                        job->m - i0 < 2 * MR ? job->m - i0 : 2 * MR);
                    rect_panel_pair(sapass + b * MR * pkc,
                                    sapass + (b + 1) * MR * pkc, panel,
                                    job->c + i0 * n + jc, n, rows, nc, pkc, 0,
                                    0);
                } else {
                    const uint32_t rows =
                        (uint32_t)(job->m - i0 < MR ? job->m - i0 : MR);
                    rect_panel(sapass + b * MR * pkc, panel,
                               job->c + i0 * n + jc, n, rows, nc, pkc, 0, 0);
                }
            }
        } else {
            size_t b = 0;
            while (part == 0 ? claim_lo(&job->strip_claim[t], &b)
                             : claim_hi(&job->strip_claim[t], &b)) {
                const size_t i0 = b * MR;
                const uint32_t rows =
                    (uint32_t)(job->m - i0 < MR ? job->m - i0 : MR);
                if (atomic_load_explicit(&job->a_state[b],
                                         memory_order_acquire) != 2) {
                    if (try_claim_a(job->a_state, b)) {
                        pack_a_fast(job->a + i0 * k, k, rows, 0, pkc,
                                    sapass + b * MR * pkc, job->fast_pack_a);
                        atomic_store_explicit(&job->a_state[b], 2,
                                              memory_order_release);
                    } else {
                        while (atomic_load_explicit(&job->a_state[b],
                                                    memory_order_acquire) !=
                               2) {
                            spin_pause();
                        }
                    }
                }
                rect_panel(sapass + b * MR * pkc, panel, job->c + i0 * n + jc,
                           n, rows, nc, pkc, 0, 0);
            }
        }
        atomic_store_explicit(&job->part_done[part].v, t + 1,
                              memory_order_release);
    }
}

// Lock-free two-slot ring buffer pack-ahead for multi-pass or multi-part row
// cuts, alternating a single odd row block across strips.
static void dgemm_panels_ahead(dgemm_job *job, double *ap, uint32_t part,
                               int packer, size_t r0, size_t r1, int wide_ahead)
{
    const size_t n = job->n, k = job->k;
    const size_t strips = dgemm_strips(job);
    const size_t panels = ((k + job->kc - 1) / job->kc) * strips;
    const size_t panel_doubles = job->panel_doubles;
    if (job->parts == 2 && job->k <= job->kc && job->a_pass_base != NULL &&
        strips <= MAX_DYN_STRIPS && job->blocks <= MAX_DYN_BLOCKS) {
        dgemm_panels_ahead_dyn(job, part, strips);
        return;
    }
    if (packer) {
        for (size_t t = 0; t < panels; t++) {
            if (t >= 2) {
                for (uint32_t p = 0; p < job->parts; p++) {
                    wait_ge_size(&job->part_done[p].v, t - 1);
                }
            }
            size_t p0, kc, jc, nc;
            dgemm_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
            pack_b(job->b + p0 * n + jc, n, kc, nc, kc * nc,
                   job->shared_panel + (t & 1) * panel_doubles);
            atomic_store_explicit(&job->panel_ready, t + 1,
                                  memory_order_release);
        }
        return;
    }
    double *apass = job->a_pass_base != NULL
                        ? job->a_pass_base + job->a_pass_stride * part
                        : NULL;
    const size_t q = job->blocks / job->parts;
    const size_t rem = job->blocks - q * job->parts;
    const int bal = (rem == 1 && strips >= 2);
    size_t rem_i0 = 0;
    uint32_t rem_rows = 0;
    if (bal) {
        r0 = (size_t)part * q * MR;
        r1 = (size_t)(part + 1) * q * MR;
        rem_i0 = (job->blocks - 1) * MR;
        rem_rows = (uint32_t)(job->m - rem_i0);
    }
    size_t packed = SIZE_MAX;
    for (size_t t = 0; t < panels; t++) {
        size_t p0, kc, jc, nc;
        dgemm_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
        if (apass != NULL && packed != p0) {
            pack_a_rows(job, r0, r1, p0, kc, apass, wide_ahead);
            if (bal && part < strips) {
                if (wide_ahead) {
                    pack_a_ahead(job->a + rem_i0 * k, k, rem_rows, p0, kc, MR,
                                 apass + (r1 - r0) * kc);
                } else {
                    pack_a_fast(job->a + rem_i0 * k, k, rem_rows, p0, kc,
                                apass + (r1 - r0) * kc, job->fast_pack_a);
                }
            }
            packed = p0;
        }
        while (atomic_load_explicit(&job->panel_ready, memory_order_acquire) <=
               t) {
            spin_pause();
        }
        const double *panel = job->shared_panel + (t & 1) * panel_doubles;
        dgemm_strip(job, ap, r0, r1, p0, kc, jc, nc, panel, apass, 0,
                    wide_ahead);
        if (bal && (t % strips) % job->parts == part) {
            const double *rblk = apass != NULL ? apass + (r1 - r0) * kc : ap;
            if (apass == NULL) {
                if (wide_ahead) {
                    pack_a_ahead(job->a + rem_i0 * k, k, rem_rows, p0, kc, MR,
                                 ap);
                } else {
                    pack_a_fast(job->a + rem_i0 * k, k, rem_rows, p0, kc, ap,
                                job->fast_pack_a);
                }
            }
            rect_panel(rblk, panel, job->c + rem_i0 * n + jc, n, rem_rows, nc,
                       kc, p0 > 0, 0);
        }
        atomic_store_explicit(&job->part_done[part].v, t + 1,
                              memory_order_release);
    }
}

static void pack_a_range_sme(const dgemm_job *job, size_t b_start, size_t b_end,
                             size_t p0, size_t pkc, double *dst)
{
    const size_t k = job->k;
    for (size_t b = b_start; b < b_end; b++) {
        const size_t i0 = b * MR;
        const uint32_t rows = (uint32_t)(job->m - i0 < MR ? job->m - i0 : MR);
        double *out = dst + (b - b_start) * MR * pkc;
        pack_a_fast(job->a + i0 * k, k, rows, p0, pkc, out, job->fast_pack_a);
    }
}

static void pack_a_range_neon(const dgemm_job *job, size_t b_start,
                              size_t b_end, size_t p0, size_t pkc, double *dst)
{
    const size_t k = job->k;
    for (size_t b = b_start; b < b_end; b++) {
        const size_t i0 = b * MR;
        const uint32_t rows = (uint32_t)(job->m - i0 < MR ? job->m - i0 : MR);
        pack_a_neon_block(job->a + i0 * k, k, rows, p0, pkc,
                          dst + (b - b_start) * MR * pkc);
    }
}

static inline void tall_wait_b_strip(dgemm_job *job, size_t bslot, size_t st,
                                     uint32_t gen)
{
    while (atomic_load_explicit(&job->tall_b_ready[bslot][st],
                                memory_order_acquire) < gen) {
        spin_pause();
    }
}

// Two-engine NEON macro-block tall pipeline across outer k passes and 16 MiB
// macro-column groups of B.
static void dgemm_tall_ahead(dgemm_job *job, uint32_t part)
{
    const size_t n = job->n, k = job->k;
    const size_t kc = job->kc;
    const size_t nc = job->nc;
    const size_t ng = job->tall_ng;
    const size_t npasses = (k + kc - 1) / kc;
    const size_t ngroups = (n + ng - 1) / ng;
    const size_t total_outer = npasses * ngroups;
    const size_t mb = job->tall_mb;
    const size_t total_mg = (job->blocks + mb - 1) / mb;
    const size_t slot_doubles = job->tall_slot_doubles;
    const size_t b_stride = job->tall_b_stride;
    const int dbl_b = b_stride != 0;

    if (part >= 2) {
        const uint32_t h = part - 2;
        const size_t gn0 = n < ng ? n : ng;
        const size_t pkc0 = k < kc ? k : kc;
        const size_t nstrips0 = (gn0 + nc - 1) / nc;
        const size_t snc0 = gn0 < nc ? gn0 : nc;
        size_t lo, hi;
        panel0_slice(snc0, h, job->packers, &lo, &hi);
        if (lo < hi) {
            pack_b(job->b + lo, n, pkc0, hi - lo, pkc0 * snc0,
                   job->tall_b_pass + lo * pkc0);
        }
        if (atomic_fetch_add_explicit(&job->b0_done_cnt, 1,
                                      memory_order_acq_rel) +
                1 ==
            job->packers) {
            atomic_store_explicit(&job->tall_b_ready[0][0], 1,
                                  memory_order_release);
        }
        for (size_t st = (h == 0 ? job->packers : h); st < nstrips0;
             st += job->packers) {
            const size_t l_jc = st * nc;
            const size_t snc = gn0 - l_jc < nc ? gn0 - l_jc : nc;
            pack_b(job->b + l_jc, n, pkc0, snc, pkc0 * snc,
                   job->tall_b_pass + l_jc * kc);
            atomic_store_explicit(&job->tall_b_ready[0][st], 1,
                                  memory_order_release);
        }
        const uint32_t ah = job->tall_a_helpers;
        if (h >= ah) {
            return;
        }
        for (size_t outer = 0; outer < total_outer; outer++) {
            const size_t cg = outer / npasses;
            const size_t pass = outer - cg * npasses;
            const size_t jc_grp = cg * ng;
            const size_t gn = n - jc_grp < ng ? n - jc_grp : ng;
            const size_t p0 = pass * kc;
            const size_t pkc = k - p0 < kc ? k - p0 : kc;
            const size_t nstrips = (gn + nc - 1) / nc;
            const size_t g_start = outer == 0 ? 1 : 0;
            for (size_t g = g_start; g < total_mg; g++) {
                const size_t G = outer * total_mg + g;
                if (G >= 2) {
                    wait_ge_size(&job->part_done[0].v, G - 1);
                    wait_ge_size(&job->part_done[1].v, G - 1);
                }
                const size_t slot = G & 1;
                const size_t b0 = g * job->blocks / total_mg;
                const size_t b1 = (g + 1) * job->blocks / total_mg;
                const size_t cnt = b1 - b0;
                const size_t hb0 = b0 + (size_t)h * cnt / ah;
                const size_t hb1 = b0 + (size_t)(h + 1) * cnt / ah;
                if (hb0 < hb1) {
                    pack_a_range_neon(job, hb0, hb1, p0, pkc,
                                      job->tall_a_ring + slot * slot_doubles +
                                          (hb0 - b0) * MR * pkc);
                }
                if (ah == 1 ||
                    atomic_fetch_add_explicit(&job->tall_a_cnt[slot].v, 1,
                                              memory_order_acq_rel) +
                            1 ==
                        ah) {
                    if (ah > 1) {
                        atomic_store_explicit(&job->tall_a_cnt[slot].v, 0,
                                              memory_order_relaxed);
                    }
                    for (size_t st = 0; st < nstrips; st++) {
                        atomic_store_explicit(&job->tall_claim[slot][st],
                                              (uint64_t)cnt << 32,
                                              memory_order_relaxed);
                    }
                    atomic_store_explicit(&job->panel_ready, G + 1,
                                          memory_order_release);
                }
                if (dbl_b && outer + 1 < total_outer && g + 1 == total_mg) {
                    const size_t n_outer = outer + 1;
                    const size_t n_bslot = n_outer & 1;
                    const size_t n_cg = n_outer / npasses;
                    const size_t n_pass = n_outer - n_cg * npasses;
                    const size_t n_jc_grp = n_cg * ng;
                    const size_t n_gn =
                        n - n_jc_grp < ng ? n - n_jc_grp : ng;
                    const size_t n_p0 = n_pass * kc;
                    const size_t n_pkc = k - n_p0 < kc ? k - n_p0 : kc;
                    const size_t n_nstrips = (n_gn + nc - 1) / nc;
                    double *b_dst = job->tall_b_pass + n_bslot * b_stride;
                    for (size_t st = 0; st < n_nstrips; st++) {
                        if (n_outer >= 2) {
                            wait_ge_u32(&job->tall_b_done[0].s[st],
                                        (uint32_t)(n_outer - 1));
                            wait_ge_u32(&job->tall_b_done[1].s[st],
                                        (uint32_t)(n_outer - 1));
                        }
                        const size_t l_jc = st * nc;
                        const size_t snc =
                            n_gn - l_jc < nc ? n_gn - l_jc : nc;
                        size_t blo, bhi;
                        panel0_slice(snc, h, ah, &blo, &bhi);
                        if (blo < bhi) {
                            pack_b(job->b + n_p0 * n + n_jc_grp + l_jc + blo, n,
                                   n_pkc, bhi - blo, n_pkc * snc,
                                   b_dst + l_jc * kc + blo * n_pkc);
                        }
                        if (ah == 1 ||
                            atomic_fetch_add_explicit(
                                &job->tall_b_cnt[n_bslot][st].v, 1,
                                memory_order_acq_rel) +
                                    1 ==
                                ah) {
                            if (ah > 1) {
                                atomic_store_explicit(
                                    &job->tall_b_cnt[n_bslot][st].v, 0,
                                    memory_order_relaxed);
                            }
                            atomic_store_explicit(
                                &job->tall_b_ready[n_bslot][st],
                                (uint32_t)(n_outer + 1), memory_order_release);
                        }
                    }
                }
                if (!dbl_b && outer > 0 && g == 0) {
                    for (size_t st = 0; st < nstrips; st++) {
                        wait_ge_u32(&job->tall_b_done[0].s[st],
                                    (uint32_t)outer);
                        wait_ge_u32(&job->tall_b_done[1].s[st],
                                    (uint32_t)outer);
                        const size_t l_jc = st * nc;
                        const size_t snc = gn - l_jc < nc ? gn - l_jc : nc;
                        size_t blo, bhi;
                        panel0_slice(snc, h, ah, &blo, &bhi);
                        if (blo < bhi) {
                            pack_b(job->b + p0 * n + jc_grp + l_jc + blo, n,
                                   pkc, bhi - blo, pkc * snc,
                                   job->tall_b_pass + l_jc * kc + blo * pkc);
                        }
                        if (ah == 1 ||
                            atomic_fetch_add_explicit(&job->tall_b_cnt[0][st].v,
                                                      1,
                                                      memory_order_acq_rel) +
                                    1 ==
                                ah) {
                            if (ah > 1) {
                                atomic_store_explicit(&job->tall_b_cnt[0][st].v,
                                                      0, memory_order_relaxed);
                            }
                            atomic_store_explicit(&job->tall_b_ready[0][st],
                                                  (uint32_t)(outer + 1),
                                                  memory_order_release);
                        }
                    }
                }
            }
        }
        return;
    }

    for (size_t outer = 0; outer < total_outer; outer++) {
        const size_t cg = outer / npasses;
        const size_t pass = outer - cg * npasses;
        const size_t jc_grp = cg * ng;
        const size_t gn = n - jc_grp < ng ? n - jc_grp : ng;
        const size_t p0 = pass * kc;
        const size_t pkc = k - p0 < kc ? k - p0 : kc;
        const size_t nstrips = (gn + nc - 1) / nc;
        const int add = pass > 0;
        const uint32_t gen = (uint32_t)(outer + 1);
        const int last_outer = outer + 1 == total_outer;
        const size_t bslot = dbl_b ? (outer & 1) : 0;
        const double *b_base = job->tall_b_pass + bslot * b_stride;

        size_t g_start = 0;
        if (outer == 0) {
            const size_t cnt0 = job->blocks / total_mg;
            const size_t half = cnt0 / 2;
            const size_t my_lo = part == 0 ? 0 : half;
            const size_t my_hi = part == 0 ? half : cnt0;
            pack_a_range_sme(job, my_lo, my_hi, p0, pkc,
                             job->tall_a_ring + my_lo * MR * pkc);
            for (size_t st = 0; st < nstrips; st++) {
                tall_wait_b_strip(job, bslot, st, gen);
                const size_t l_jc = st * nc;
                const size_t snc = gn - l_jc < nc ? gn - l_jc : nc;
                const double *panel = b_base + l_jc * kc;
                const size_t rem_c = snc % NR;
                size_t b = my_lo;
                if (rem_c > 0 && rem_c <= TILE) {
                    for (; b + 1 < my_hi; b += 2) {
                        const size_t i0 = b * MR;
                        const uint32_t rows = (uint32_t)(
                            job->m - i0 < 2 * MR ? job->m - i0 : 2 * MR);
                        rect_panel_pair(job->tall_a_ring + b * MR * pkc,
                                        job->tall_a_ring + (b + 1) * MR * pkc,
                                        panel, job->c + i0 * n + jc_grp + l_jc,
                                        n, rows, snc, pkc, 0, 0);
                    }
                }
                for (; b < my_hi; b++) {
                    const size_t i0 = b * MR;
                    const uint32_t rows =
                        (uint32_t)(job->m - i0 < MR ? job->m - i0 : MR);
                    rect_panel(job->tall_a_ring + b * MR * pkc, panel,
                               job->c + i0 * n + jc_grp + l_jc, n, rows, snc,
                               pkc, 0, 0);
                }
            }
            atomic_store_explicit(&job->part_done[part].v, 1,
                                  memory_order_release);
            g_start = 1;
        }

        for (size_t g = g_start; g < total_mg; g++) {
            const size_t G = outer * total_mg + g;
            while (atomic_load_explicit(&job->panel_ready,
                                        memory_order_acquire) <= G) {
                spin_pause();
            }
            const size_t slot = G & 1;
            const size_t b0 = g * job->blocks / total_mg;
            const double *a_slot = job->tall_a_ring + slot * slot_doubles;
            const int mark_b_done = !last_outer && g + 1 == total_mg;
            for (size_t st = 0; st < nstrips; st++) {
                if (g == 0) {
                    tall_wait_b_strip(job, bslot, st, gen);
                }
                const size_t l_jc = st * nc;
                const size_t snc = gn - l_jc < nc ? gn - l_jc : nc;
                const double *panel = b_base + l_jc * kc;
                const size_t rem_c = snc % NR;
                if (rem_c > 0 && rem_c <= TILE && snc <= 128u) {
                    size_t lb = 0, take = 0;
                    while (part == 0
                               ? claim_lo2(&job->tall_claim[slot][st], &lb,
                                           &take)
                               : claim_hi2(&job->tall_claim[slot][st], &lb,
                                           &take)) {
                        const size_t i0 = (b0 + lb) * MR;
                        if (take == 2) {
                            const uint32_t rows = (uint32_t)(
                                job->m - i0 < 2 * MR ? job->m - i0 : 2 * MR);
                            rect_panel_pair(a_slot + lb * MR * pkc,
                                            a_slot + (lb + 1) * MR * pkc, panel,
                                            job->c + i0 * n + jc_grp + l_jc, n,
                                            rows, snc, pkc, add, 0);
                        } else {
                            const uint32_t rows = (uint32_t)(
                                job->m - i0 < MR ? job->m - i0 : MR);
                            rect_panel(a_slot + lb * MR * pkc, panel,
                                       job->c + i0 * n + jc_grp + l_jc, n, rows,
                                       snc, pkc, add, 0);
                        }
                    }
                } else {
                    size_t lb = 0;
                    while (part == 0 ? claim_lo(&job->tall_claim[slot][st], &lb)
                                     : claim_hi(&job->tall_claim[slot][st],
                                                &lb)) {
                        const size_t i0 = (b0 + lb) * MR;
                        const uint32_t rows =
                            (uint32_t)(job->m - i0 < MR ? job->m - i0 : MR);
                        rect_panel(a_slot + lb * MR * pkc, panel,
                                   job->c + i0 * n + jc_grp + l_jc, n, rows,
                                   snc, pkc, add, 0);
                    }
                }
                if (mark_b_done) {
                    atomic_store_explicit(&job->tall_b_done[part].s[st], gen,
                                          memory_order_release);
                }
            }
            atomic_store_explicit(&job->part_done[part].v, G + 1,
                                  memory_order_release);
        }
    }
}

// Two-engine column-cut B pack-ahead for shallow wide shapes (m < 256).
static void dgemm_col_ahead(dgemm_job *job, double *ap, uint32_t part)
{
    const size_t n = job->n, k = job->k;
    const size_t kc = job->kc, nc = job->nc;
    const size_t npasses = (k + kc - 1) / kc;
    const size_t panel_doubles = job->panel_doubles;
    const uint32_t hpe = job->packers / 2;
    const uint32_t eng = part < 2 ? part : (part - 2) / hpe;
    const size_t first = (size_t)eng * job->blocks / 2;
    const size_t last = (size_t)(eng + 1) * job->blocks / 2;
    const size_t col_align = job->m > TILE ? NR : WIDE_COLS;
    const size_t c0 = first * col_align;
    const size_t c1 = last * col_align < n ? last * col_align : n;
    if (c0 >= c1) {
        return;
    }
    const size_t span_c = c1 - c0;
    const size_t estrips = (span_c + nc - 1) / nc;
    const size_t total_t = npasses * estrips;
    double *ring = job->shared_panel + (size_t)eng * 2 * panel_doubles;

    if (part >= 2) {
        const uint32_t slice = (part - 2) % hpe;
        for (size_t t = 0; t < total_t; t++) {
            if (t >= 2) {
                wait_ge_size(&job->part_done[eng].v, t - 1);
            }
            const size_t pass = t / estrips;
            const size_t st = t - pass * estrips;
            const size_t p0 = pass * kc;
            const size_t pkc = k - p0 < kc ? k - p0 : kc;
            const size_t jc = c0 + st * nc;
            const size_t snc = c1 - jc < nc ? c1 - jc : nc;
            const size_t slot = t & 1;
            size_t lo, hi;
            panel0_slice(snc, slice, hpe, &lo, &hi);
            if (lo < hi) {
                pack_b(job->b + p0 * n + jc + lo, n, pkc, hi - lo, pkc * snc,
                       ring + slot * panel_doubles + lo * pkc);
            }
            if (atomic_fetch_add_explicit(&job->col_pack_cnt[eng][slot].v, 1,
                                          memory_order_acq_rel) +
                    1 ==
                hpe) {
                atomic_store_explicit(&job->col_pack_cnt[eng][slot].v, 0,
                                      memory_order_relaxed);
                atomic_store_explicit(&job->col_slot_ready[eng][slot].v, t + 1,
                                      memory_order_release);
            }
        }
        return;
    }

    double *apass = job->a_pass_base != NULL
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
            pack_a_rows(job, 0, job->m, p0, pkc, apass, 0);
            packed = p0;
        }
        const size_t slot = t & 1;
        while (atomic_load_explicit(&job->col_slot_ready[eng][slot].v,
                                    memory_order_acquire) <= t) {
            spin_pause();
        }
        const double *panel = ring + slot * panel_doubles;
        dgemm_strip(job, ap, 0, job->m, p0, pkc, jc, snc, panel, apass, 0, 0);
        atomic_store_explicit(&job->part_done[eng].v, t + 1,
                              memory_order_release);
    }
}

static void dgemm_blocks(dgemm_job *job, double *ap, uint32_t part,
                         uint32_t share, size_t first, size_t last)
{
    const size_t span = job->split_rows ? job->m : job->n;
    const size_t align =
        job->split_rows ? MR : (job->m > TILE ? NR : WIDE_COLS);
    if (first >= last) {
        return;
    }
    const size_t lo = first * align;
    const size_t hi = last * align < span ? last * align : span;
    if (job->split_rows) {
        dgemm_rect(job, ap, part, share, lo, hi, 0, job->n);
    } else {
        dgemm_rect(job, ap, part, share, 0, job->m, lo, hi);
    }
}

static void dgemm_chunk(dgemm_job *job, double *ap, uint32_t part, size_t chunk)
{
    const size_t span = job->split_rows ? job->m : job->n;
    const size_t align =
        job->split_rows ? MR : (job->m > TILE ? NR : WIDE_COLS);
    const size_t lo = chunk * job->chunk_blocks * align;
    if (lo >= span) {
        return;
    }
    const size_t room = span - lo;
    const size_t width = job->chunk_blocks * align;
    const size_t hi = lo + (room < width ? room : width);
    if (job->split_rows) {
        dgemm_rect(job, ap, part, 0, lo, hi, 0, job->n);
    } else {
        dgemm_rect(job, ap, part, 0, 0, job->m, lo, hi);
    }
}

static void dgemm_part(void *ctx, uint32_t index)
{
    dgemm_job *job = ctx;
    double *ap =
        index < job->parts ? job->packs + job->pack_doubles * index : NULL;
    if (job->thin_unpacked) {
        dgemm_thin_unpacked(job, ap);
        return;
    }
    if (job->merge) {
        const size_t first = (size_t)index * job->blocks / job->parts;
        const size_t last = (size_t)(index + 1) * job->blocks / job->parts;
        if (job->packers != 0 && job->at_once == job->parts + job->packers) {
            if (job->tall_ahead) {
                dgemm_tall_ahead(job, index);
                return;
            }
            if (job->col_ahead) {
                dgemm_col_ahead(job, ap, index);
                return;
            }
            const int packer = index >= job->parts;
            const size_t r0 = first * MR;
            const size_t r1 = last * MR < job->m ? last * MR : job->m;
            dgemm_panels_ahead(job, ap, index, packer, r0, r1,
                               narrow_wide(job->m, job->n, job->k));
            return;
        }
        if (index >= job->parts) {
            return;
        }
        const uint32_t share = job->shared_panel != NULL && job->packers == 0 &&
                                       job->at_once == job->parts
                                   ? job->parts
                                   : 0;
        dgemm_blocks(job, ap, index, share, first, last);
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
            dgemm_chunk(job, ap, index,
                        (size_t)owner * job->chunks_per_part + taken);
        }
    }
}

typedef struct dgemv_job {
    size_t m, n, k;
    const double *a, *b;
    double *c;
    double *partials;
    size_t partial_stride;
    uint32_t parts;
} dgemv_job;

// Normal-mode NEON matrix-vector product C[m x 1] = A[m x k] * B[k x 1]:
// streams A directly across performance cores without SME packing overhead.
static void dgemv_n1_part(void *ctx, uint32_t index)
{
    const dgemv_job *job = ctx;
    const size_t m = job->m, k = job->k;
    const size_t blks = (m + MR - 1) / MR;
    const size_t r0 = ((size_t)index * blks / job->parts) * MR;
    size_t r1 = ((size_t)(index + 1) * blks / job->parts) * MR;
    if (r1 > m) {
        r1 = m;
    }
    const double *b = job->b;
    size_t i = r0;
    for (; i + 4 <= r1; i += 4) {
        const double *a0 = job->a + (i + 0) * k;
        const double *a1 = job->a + (i + 1) * k;
        const double *a2 = job->a + (i + 2) * k;
        const double *a3 = job->a + (i + 3) * k;
        float64x2_t s00 = vdupq_n_f64(0.0), s01 = vdupq_n_f64(0.0);
        float64x2_t s10 = vdupq_n_f64(0.0), s11 = vdupq_n_f64(0.0);
        float64x2_t s20 = vdupq_n_f64(0.0), s21 = vdupq_n_f64(0.0);
        float64x2_t s30 = vdupq_n_f64(0.0), s31 = vdupq_n_f64(0.0);
        size_t p = 0;
        for (; p + 4 <= k; p += 4) {
            const float64x2_t b0 = vld1q_f64(b + p);
            const float64x2_t b1 = vld1q_f64(b + p + 2);
            s00 = vfmaq_f64(s00, vld1q_f64(a0 + p), b0);
            s01 = vfmaq_f64(s01, vld1q_f64(a0 + p + 2), b1);
            s10 = vfmaq_f64(s10, vld1q_f64(a1 + p), b0);
            s11 = vfmaq_f64(s11, vld1q_f64(a1 + p + 2), b1);
            s20 = vfmaq_f64(s20, vld1q_f64(a2 + p), b0);
            s21 = vfmaq_f64(s21, vld1q_f64(a2 + p + 2), b1);
            s30 = vfmaq_f64(s30, vld1q_f64(a3 + p), b0);
            s31 = vfmaq_f64(s31, vld1q_f64(a3 + p + 2), b1);
        }
        double d0 = vaddvq_f64(vaddq_f64(s00, s01));
        double d1 = vaddvq_f64(vaddq_f64(s10, s11));
        double d2 = vaddvq_f64(vaddq_f64(s20, s21));
        double d3 = vaddvq_f64(vaddq_f64(s30, s31));
        for (; p < k; p++) {
            const double bv = b[p];
            d0 += a0[p] * bv;
            d1 += a1[p] * bv;
            d2 += a2[p] * bv;
            d3 += a3[p] * bv;
        }
        job->c[i + 0] = d0;
        job->c[i + 1] = d1;
        job->c[i + 2] = d2;
        job->c[i + 3] = d3;
    }
    for (; i < r1; i++) {
        const double *ar = job->a + i * k;
        float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
        float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
        size_t p = 0;
        for (; p + 8 <= k; p += 8) {
            s0 = vfmaq_f64(s0, vld1q_f64(ar + p + 0), vld1q_f64(b + p + 0));
            s1 = vfmaq_f64(s1, vld1q_f64(ar + p + 2), vld1q_f64(b + p + 2));
            s2 = vfmaq_f64(s2, vld1q_f64(ar + p + 4), vld1q_f64(b + p + 4));
            s3 = vfmaq_f64(s3, vld1q_f64(ar + p + 6), vld1q_f64(b + p + 6));
        }
        double d = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
        for (; p < k; p++) {
            d += ar[p] * b[p];
        }
        job->c[i] = d;
    }
}

static inline void dgemv_m1_accum(const double *a, const double *b, size_t n,
                                  size_t p0, size_t p1, size_t j0, size_t j1,
                                  double *dst)
{
    const size_t len = j1 - j0;
    memset(dst, 0, len * sizeof(double));
    size_t p = p0;
    for (; p + 4 <= p1; p += 4) {
        const float64x2_t a0 = vdupq_n_f64(a[p + 0]);
        const float64x2_t a1 = vdupq_n_f64(a[p + 1]);
        const float64x2_t a2 = vdupq_n_f64(a[p + 2]);
        const float64x2_t a3 = vdupq_n_f64(a[p + 3]);
        const double *b0 = b + (p + 0) * n + j0;
        const double *b1 = b + (p + 1) * n + j0;
        const double *b2 = b + (p + 2) * n + j0;
        const double *b3 = b + (p + 3) * n + j0;
        size_t j = 0;
        for (; j + 8 <= len; j += 8) {
            float64x2_t v0 = vld1q_f64(dst + j + 0);
            float64x2_t v1 = vld1q_f64(dst + j + 2);
            float64x2_t v2 = vld1q_f64(dst + j + 4);
            float64x2_t v3 = vld1q_f64(dst + j + 6);
            v0 = vfmaq_f64(v0, a0, vld1q_f64(b0 + j + 0));
            v1 = vfmaq_f64(v1, a0, vld1q_f64(b0 + j + 2));
            v2 = vfmaq_f64(v2, a0, vld1q_f64(b0 + j + 4));
            v3 = vfmaq_f64(v3, a0, vld1q_f64(b0 + j + 6));
            v0 = vfmaq_f64(v0, a1, vld1q_f64(b1 + j + 0));
            v1 = vfmaq_f64(v1, a1, vld1q_f64(b1 + j + 2));
            v2 = vfmaq_f64(v2, a1, vld1q_f64(b1 + j + 4));
            v3 = vfmaq_f64(v3, a1, vld1q_f64(b1 + j + 6));
            v0 = vfmaq_f64(v0, a2, vld1q_f64(b2 + j + 0));
            v1 = vfmaq_f64(v1, a2, vld1q_f64(b2 + j + 2));
            v2 = vfmaq_f64(v2, a2, vld1q_f64(b2 + j + 4));
            v3 = vfmaq_f64(v3, a2, vld1q_f64(b2 + j + 6));
            v0 = vfmaq_f64(v0, a3, vld1q_f64(b3 + j + 0));
            v1 = vfmaq_f64(v1, a3, vld1q_f64(b3 + j + 2));
            v2 = vfmaq_f64(v2, a3, vld1q_f64(b3 + j + 4));
            v3 = vfmaq_f64(v3, a3, vld1q_f64(b3 + j + 6));
            vst1q_f64(dst + j + 0, v0);
            vst1q_f64(dst + j + 2, v1);
            vst1q_f64(dst + j + 4, v2);
            vst1q_f64(dst + j + 6, v3);
        }
        for (; j < len; j++) {
            dst[j] += a[p + 0] * b0[j] + a[p + 1] * b1[j] + a[p + 2] * b2[j] +
                      a[p + 3] * b3[j];
        }
    }
    for (; p < p1; p++) {
        const float64x2_t av = vdupq_n_f64(a[p]);
        const double *bp = b + p * n + j0;
        size_t j = 0;
        for (; j + 2 <= len; j += 2) {
            vst1q_f64(dst + j,
                      vfmaq_f64(vld1q_f64(dst + j), av, vld1q_f64(bp + j)));
        }
        for (; j < len; j++) {
            dst[j] += a[p] * bp[j];
        }
    }
}

// Normal-mode NEON vector-matrix product C[1 x n] = A[1 x k] * B[k x n]:
// when partials is set, each core streams a contiguous row slice of B
// sequentially into an L1D-resident partial vector to avoid power-of-2 row
// stride conflicts and TLB misses; otherwise splits columns directly into C.
static void dgemv_m1_part(void *ctx, uint32_t index)
{
    const dgemv_job *job = ctx;
    const size_t n = job->n, k = job->k;
    if (job->partials != NULL) {
        const size_t p0 = (size_t)index * k / job->parts;
        const size_t p1 = (size_t)(index + 1) * k / job->parts;
        double *dst = job->partials + (size_t)index * job->partial_stride;
        dgemv_m1_accum(job->a, job->b, n, p0, p1, 0, n, dst);
        return;
    }
    const size_t blks = (n + MR - 1) / MR;
    const size_t c0 = ((size_t)index * blks / job->parts) * MR;
    size_t c1 = ((size_t)(index + 1) * blks / job->parts) * MR;
    if (c1 > n) {
        c1 = n;
    }
    for (size_t j0 = c0; j0 < c1; j0 += 256u) {
        const size_t j1 = j0 + 256u < c1 ? j0 + 256u : c1;
        dgemv_m1_accum(job->a, job->b, n, 0, k, j0, j1, job->c + j0);
    }
}

uint32_t bm_sme_dgemm_default_threads(size_t m, size_t n, size_t k)
{
    if (n == 1 || m == 1) {
        const double bytes =
            (double)m * (double)n * (double)k * (double)sizeof(double);
        return bytes < (double)(128u << 10) ? 1u : perf_core_count();
    }
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    if (flops < 3.5e6) {
        return 1;
    }
    if (m > TILE && k > 32) {
        if (narrow_wide(m, n, k)) {
            return perf_core_count();
        }
        if (thin_unpacked_shape(m, n, k)) {
            const uint32_t pcores = perf_core_count();
            const size_t align = thin_unpacked_align(m);
            const size_t blks = (n + align - 1) / align;
            const double b_bytes =
                (double)n * (double)k * (double)sizeof(double);
            const double min_b = m <= THIN_MULTI_WIDE_M
                                     ? (double)THIN_MULTI_MIN_B
                                     : (double)THIN_MULTI_WIDE_B;
            if (b_bytes >= min_b) {
                if (blks >= 3u * pcores) {
                    return pcores;
                }
                if (blks >= 12u && pcores >= 4u) {
                    return 4;
                }
            }
            return 2;
        }
        return 2;
    }
    return perf_core_count();
}

bm_status bm_sme_dgemm(size_t m, size_t n, size_t k, const double *a,
                       const double *b, double *c, uint32_t threads)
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
    if (m > SIZE_MAX / sizeof(double) / n ||
        (k > 0 && (m > SIZE_MAX / sizeof(double) / k ||
                   k > SIZE_MAX / sizeof(double) / n))) {
        return BM_ERR_RANGE;
    }
    if (!bm_sme_f64_present()) {
        return BM_ERR_UNSUPPORTED;
    }
    if (k == 0) {
        memset(c, 0, m * n * sizeof(double));
        return BM_OK;
    }
    if (threads == 0) {
        threads = bm_sme_dgemm_default_threads(m, n, k);
    }
    if (n == 1) {
        const size_t blks = (m + MR - 1) / MR;
        const uint32_t parts = threads < blks ? threads : (uint32_t)blks;
        dgemv_job job = {.m = m, .n = 1, .k = k, .a = a, .b = b, .c = c,
                         .parts = parts};
        if (parts <= 1) {
            dgemv_n1_part(&job, 0);
        } else {
            bm_sme_pool_run(dgemv_n1_part, &job, parts);
        }
        return BM_OK;
    }
    if (m == 1) {
        if (threads > 1 && k >= 64u && n <= 16384u) {
            const size_t kblks = k / 16u;
            const uint32_t parts =
                threads < kblks ? threads : (uint32_t)kblks;
            const size_t stride = (n + MR - 1) / MR * MR;
            size_t cap = 0;
            double *partials =
                dgemm_scratch_acquire(stride * parts, &cap);
            if (partials == NULL) {
                return BM_ERR_MEMORY;
            }
            dgemv_job job = {.m = 1,
                             .n = n,
                             .k = k,
                             .a = a,
                             .b = b,
                             .c = c,
                             .partials = partials,
                             .partial_stride = stride,
                             .parts = parts};
            bm_sme_pool_run(dgemv_m1_part, &job, parts);
            size_t j = 0;
            for (; j + 2 <= n; j += 2) {
                float64x2_t acc = vld1q_f64(partials + j);
                for (uint32_t p = 1; p < parts; p++) {
                    acc = vaddq_f64(acc, vld1q_f64(partials +
                                                   (size_t)p * stride + j));
                }
                vst1q_f64(c + j, acc);
            }
            for (; j < n; j++) {
                double acc = partials[j];
                for (uint32_t p = 1; p < parts; p++) {
                    acc += partials[(size_t)p * stride + j];
                }
                c[j] = acc;
            }
            dgemm_scratch_release(partials, cap);
            return BM_OK;
        }
        const size_t blks = (n + MR - 1) / MR;
        const uint32_t parts = threads < blks ? threads : (uint32_t)blks;
        dgemv_job job = {.m = 1,
                         .n = n,
                         .k = k,
                         .a = a,
                         .b = b,
                         .c = c,
                         .partials = NULL,
                         .partial_stride = 0,
                         .parts = parts};
        if (parts <= 1) {
            dgemv_m1_part(&job, 0);
        } else {
            bm_sme_pool_run(dgemv_m1_part, &job, parts);
        }
        return BM_OK;
    }
    if (thin_unpacked_shape(m, n, k)) {
        const size_t align = thin_unpacked_align(m);
        const size_t blks = (n + align - 1) / align;
        const uint32_t parts = threads < blks ? threads : (uint32_t)blks;
        const size_t m_pad = (m + MR - 1) / MR * MR;
        if (parts == 1 && k <= THIN_UNPACKED_KC &&
            m_pad <= SMALL_1T_DOUBLES / k) {
            size_t cap = 0;
            double *ap_buf = dgemm_scratch_acquire(m_pad * k, &cap);
            if (ap_buf == NULL) {
                return BM_ERR_MEMORY;
            }
            thin_unpacked_small_1t(a, b, c, m, n, k, ap_buf);
            dgemm_scratch_release(ap_buf, cap);
            return BM_OK;
        }
        const int share_a = m_pad <= THIN_A_MAX_DOUBLES / k;
        const size_t pass_kc = k < THIN_UNPACKED_KC ? k : THIN_UNPACKED_KC;
        const size_t local_doubles = m_pad * pass_kc;
        const size_t alloc_doubles =
            share_a ? m_pad * k : local_doubles * parts;
        size_t buf_cap = 0;
        double *buf = dgemm_scratch_acquire(alloc_doubles, &buf_cap);
        if (buf == NULL) {
            return BM_ERR_MEMORY;
        }
        if (share_a) {
            for (size_t p0 = 0; p0 < k; p0 += THIN_UNPACKED_KC) {
                const size_t pkc =
                    k - p0 < THIN_UNPACKED_KC ? k - p0 : THIN_UNPACKED_KC;
                thin_pack_a_pass(a, m, k, p0, pkc, buf + p0 * m_pad);
            }
        }
        const size_t nch = parts == 1 ? 1 : (size_t)parts * CHUNKS_PER_PART;
        const size_t ch_blks = (blks + nch - 1) / nch;
        dgemm_job job = {
            .m = m,
            .n = n,
            .k = k,
            .a = a,
            .b = b,
            .c = c,
            .parts = parts,
            .thin_unpacked = 1,
            .thin_ap_shared = share_a ? buf : NULL,
            .thin_m_pad = m_pad,
            .thin_chunk_cols = ch_blks * align,
            .thin_nchunks = (blks + ch_blks - 1) / ch_blks,
            .packs = buf,
            .pack_doubles = share_a ? 0 : local_doubles,
        };
        atomic_init(&job.thin_next_chunk, 0);
        if (parts == 1) {
            job.at_once = 1;
            dgemm_part(&job, 0);
        } else {
            bm_sme_pool_run_report(dgemm_part, &job, parts, &job.at_once);
        }
        dgemm_scratch_release(buf, buf_cap);
        return BM_OK;
    }

    const int narrow = narrow_wide(m, n, k);
    const int merge = m > TILE && k > 32 && !narrow;
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    const double a_bytes = (double)m * (double)k * (double)sizeof(double);
    const double b_bytes = (double)n * (double)k * (double)sizeof(double);
    const double c_bytes = (double)m * (double)n * (double)sizeof(double);
    const size_t kcmax = narrow ? NARROW_KC
                         : b_bytes <= (double)BIG_B_BYTES ? KCMAX
                                                          : KCMAX_BIG;
    const int multi_panel_b =
        (double)n * (double)(kcmax < k ? kcmax : k) > (double)PANEL_DOUBLES;

    int split_rows = m > TILE && m >= n;
    if (!split_rows && merge && m >= WIDE_ROW_SPLIT_MIN_M &&
        n >= AHEAD_MIN_COLS && flops >= AHEAD_MIN_FLOPS && multi_panel_b) {
        const size_t rblocks = (m + MR - 1) / MR;
        const uint32_t rparts = threads < rblocks ? threads : (uint32_t)rblocks;
        const size_t rtail = m - (size_t)(rparts - 1) * rblocks / rparts * MR;
        const size_t rper = (rblocks + rparts - 1) / rparts;
        if (rparts > 1 && rtail > TILE &&
            ((rparts < BM_SME_MAX_THREADS && rper <= AHEAD_BLOCKS) ||
             rper > AHEAD_BLOCKS)) {
            split_rows = 1;
        }
    }
    if (!split_rows && merge && m >= NARROW_AHEAD_MIN_M &&
        n >= NARROW_AHEAD_MIN_COLS && n < AHEAD_MIN_COLS && k > KCMAX &&
        flops >= NARROW_AHEAD_MIN_FLOPS &&
        (n <= NARROW_WIDE_SMALL_N || m >= NARROW_WIDE_MIN_M)) {
        const size_t rblocks = (m + MR - 1) / MR;
        const uint32_t rparts = threads < rblocks ? threads : (uint32_t)rblocks;
        const size_t rtail = m - (size_t)(rparts - 1) * rblocks / rparts * MR;
        if (rparts == 2 && rblocks >= 4 && rtail > TILE) {
            split_rows = 1;
        }
    }

    dgemm_job job = {
        .m = m,
        .n = n,
        .k = k,
        .a = a,
        .b = b,
        .c = c,
        .split_rows = split_rows,
    };
    const size_t span = job.split_rows ? m : n;
    const size_t align = job.split_rows ? MR : (m > TILE ? NR : WIDE_COLS);
    const size_t blocks = (span + align - 1) / align;
    job.parts = threads < blocks ? threads : (uint32_t)blocks;
    job.blocks = blocks;
    job.chunks_per_part = job.parts == 1 ? 1 : CHUNKS_PER_PART;
    const size_t chunks = (size_t)job.parts * job.chunks_per_part;
    for (uint32_t i = 0; i < BM_SME_MAX_THREADS; i++) {
        atomic_init(&job.claimed[i], 0);
    }
    job.merge = merge;

    size_t kc = kcmax;
    if (!narrow && k > kc) {
        const size_t kc_cap =
            ((n < AHEAD_MIN_COLS && c_bytes <= (double)(16u << 20)) ||
             c_bytes <= (double)(12u << 20))
                ? (size_t)KCMAX
                : (size_t)KC_DEEP;
        const size_t deep = k < kc_cap ? k : kc_cap;
        const size_t passes = (k + deep - 1) / deep;
        kc = (k + passes - 1) / passes;
    }
    job.kc = kc < k ? kc : k;
    job.nc = n < NC ? n : NC;
    job.fast_pack_a = job.kc > KCMAX || a_bytes >= (double)FAST_PACK_A_MIN_BYTES;

    const size_t tail_rows =
        m - (size_t)(job.parts - 1) * blocks / job.parts * MR;
    const size_t blocks_a_part = (blocks + job.parts - 1) / job.parts;
    const int dyn_l2 =
        job.parts == 2 && job.k <= job.kc &&
        blocks_a_part <= AHEAD_WIDE_BLOCKS &&
        (double)m * (double)job.kc * (double)sizeof(double) <=
            (double)FAST_PACK_A_MIN_BYTES;
    job.packers = job.merge && job.split_rows && job.parts > 1 &&
                          job.parts < BM_SME_MAX_THREADS && tail_rows > TILE &&
                          n >= AHEAD_MIN_COLS &&
                          (blocks_a_part <= AHEAD_BLOCKS || dyn_l2) &&
                          flops >= AHEAD_MIN_FLOPS && multi_panel_b
                      ? 1
                      : 0;

    if (job.merge) {
        const double budget = b_bytes <= (double)BIG_B_BYTES
                                  ? (double)PANEL_DOUBLES
                                  : (double)BIG_PANEL_DOUBLES;
        const double flat = (double)(kcmax < k ? kcmax : k);
        size_t strips = (size_t)(((double)n * flat + budget - 1.0) / budget);
        const size_t deep = (size_t)(((double)n * (double)job.kc +
                                      (double)BIG_PANEL_DOUBLES - 1.0) /
                                     (double)BIG_PANEL_DOUBLES);
        if (deep > strips) {
            strips = deep;
        }
        if (strips < 1) {
            strips = 1;
        }
        if (job.packers != 0) {
            const double strip_elems =
                (double)n * (double)job.kc / (double)strips;
            const int keep_strips =
                strip_elems <= (double)PANEL_DOUBLES ||
                flops < AHEAD_DOUBLE_STRIP_FLOPS ||
                (c_bytes >= (double)STREAM_C_BYTES && job.k <= KCMAX &&
                 strips >= 4);
            if (!keep_strips) {
                strips *= 2;
            }
        }
        job.nc = (n + strips - 1) / strips;
        if (job.nc < n) {
            job.nc = (job.nc + NR - 1) / NR * NR;
            if (job.nc > n) {
                job.nc = n;
            }
        }
        if (job.nc < NR) {
            job.nc = n < NR ? n : NR;
        }
        if (job.packers != 0 && job.parts == 2 && job.k <= job.kc &&
            b_bytes <= (double)BIG_B_BYTES && strips >= 3 && job.nc >= 224 &&
            n > RAMP0_COLS) {
            const size_t rem_strips = strips - 1;
            const size_t rem_n = n - RAMP0_COLS;
            size_t nc_rest = (rem_n + rem_strips - 1) / rem_strips;
            nc_rest = (nc_rest + NR - 1) / NR * NR;
            if (nc_rest > rem_n) {
                nc_rest = rem_n;
            }
            if (nc_rest < NR) {
                nc_rest = rem_n < NR ? rem_n : NR;
            }
            job.nc0 = RAMP0_COLS;
            job.nc = nc_rest;
        }
    }

    size_t tall_b_doubles = 0;
    size_t tall_ring_doubles = 0;
    const size_t b_pad_cols = (n + NR - 1) / NR * NR;
    const int narrow_deep =
        job.merge && job.split_rows && job.parts == 2 &&
        job.parts < BM_SME_MAX_THREADS && job.packers == 0 &&
        tail_rows > TILE && n >= NARROW_AHEAD_MIN_COLS &&
        n < AHEAD_MIN_COLS && job.k > job.kc && blocks >= 4 &&
        flops >= NARROW_AHEAD_MIN_FLOPS &&
        (a_bytes >= (double)FAST_PACK_A_MIN_BYTES || n >= 64u);
    if (narrow_deep ||
        (job.merge && job.split_rows && job.parts == 2 &&
         job.parts < BM_SME_MAX_THREADS && job.packers == 0 &&
         tail_rows > TILE && blocks_a_part > AHEAD_BLOCKS &&
         n >= AHEAD_MIN_COLS && multi_panel_b && flops >= AHEAD_MIN_FLOPS)) {
        const size_t max_ng = (TALL_MAX_B_DOUBLES / job.kc) / NR * NR;
        size_t tall_ng = n;
        if (max_ng >= NR && b_pad_cols > max_ng) {
            const size_t ngroups = (n + max_ng - 1) / max_ng;
            tall_ng = ((n + ngroups - 1) / ngroups + NR - 1) / NR * NR;
            if (tall_ng > max_ng) {
                tall_ng = max_ng;
            }
            if (tall_ng > n) {
                tall_ng = n;
            }
        }
        const size_t tall_ng_pad = (tall_ng + NR - 1) / NR * NR;
        size_t tall_mb = TALL_MB;
        if (narrow_deep) {
            tall_mb = NARROW_TALL_MB;
            if (blocks / tall_mb < 3) {
                tall_mb = blocks / 3;
                if (tall_mb < 2) {
                    tall_mb = 2;
                }
            }
        }
        const int tall_multi_outer = job.k > job.kc || tall_ng < n;
        const size_t strip_budget =
            (tall_multi_outer && job.kc > KCMAX_BIG)
                ? (size_t)TALL_STRIP_DEEP_DOUBLES
                : (size_t)TALL_STRIP_DOUBLES;
        const size_t total_mg = (blocks + tall_mb - 1) / tall_mb;
        size_t tstrips =
            (size_t)(((double)tall_ng * (double)job.kc + (double)strip_budget -
                      1.0) /
                     (double)strip_budget);
        if (tstrips < 1) {
            tstrips = 1;
        }
        if (max_ng >= NR && total_mg >= 2 &&
            (double)tall_ng_pad * (double)job.kc <=
                (double)TALL_MAX_B_DOUBLES &&
            tstrips <= TALL_MAX_STRIPS) {
            job.tall_ahead = 1;
            job.tall_ng = tall_ng;
            job.nc = (tall_ng + tstrips - 1) / tstrips;
            if (job.nc < tall_ng) {
                job.nc = (job.nc + NR - 1) / NR * NR;
                if (job.nc > tall_ng) {
                    job.nc = tall_ng;
                }
            }
            if (job.nc < NR) {
                job.nc = tall_ng < NR ? tall_ng : NR;
            }
            job.tall_mb = tall_mb;
            job.tall_slot_doubles = job.tall_mb * MR * job.kc;
            const size_t one_b_doubles = tall_ng_pad * job.kc;
            if (narrow_deep && job.k > job.kc && tstrips == 1 &&
                one_b_doubles <= TALL_STRIP_DEEP_DOUBLES) {
                job.tall_b_stride = one_b_doubles;
                tall_b_doubles = 2 * one_b_doubles;
            } else {
                job.tall_b_stride = 0;
                tall_b_doubles = one_b_doubles;
            }
            tall_ring_doubles = 2 * job.tall_slot_doubles;
            const uint32_t pcores = perf_core_count();
            const uint32_t room = BM_SME_MAX_THREADS > job.parts + 1
                                      ? BM_SME_MAX_THREADS - job.parts - 1
                                      : 0;
            uint32_t burst = pcores > 3 ? pcores - 3 : 0;
            if (burst > MAX_BURST_HELPERS) {
                burst = MAX_BURST_HELPERS;
            }
            if (burst > room) {
                burst = room;
            }
            job.packers = 1 + burst;
            job.tall_a_helpers = 1;
            if (narrow_deep) {
                uint32_t ah = NARROW_A_HELPERS;
                if (ah > job.packers) {
                    ah = job.packers;
                }
                job.tall_a_helpers = ah;
            }
        }
    }

    if (job.merge && !job.split_rows && job.parts == 2 && job.packers == 0 &&
        m < WIDE_ROW_SPLIT_MIN_M && blocks >= 4 && n >= COL_AHEAD_MIN_COLS &&
        b_bytes >= (double)COL_AHEAD_MIN_B) {
        const uint32_t pcores = perf_core_count();
        const uint32_t room = BM_SME_MAX_THREADS > job.parts
                                  ? BM_SME_MAX_THREADS - job.parts
                                  : 0;
        const uint32_t hpe = (pcores >= 6 && room >= 4) ? 2u : 0u;
        if (hpe > 0) {
            const size_t half_cols = ((blocks + 1) / 2) * align;
            const size_t eng_cols = half_cols < n ? half_cols : n;
            size_t estrips =
                (size_t)(((double)eng_cols * (double)job.kc +
                          (double)COL_AHEAD_STRIP_DOUBLES - 1.0) /
                         (double)COL_AHEAD_STRIP_DOUBLES);
            if (estrips < 2) {
                estrips = 2;
            }
            size_t col_nc = (eng_cols + estrips - 1) / estrips;
            col_nc = (col_nc + NR - 1) / NR * NR;
            if (col_nc < 2 * NR && eng_cols >= 2 * NR) {
                col_nc = 2 * NR;
            }
            if (col_nc > eng_cols) {
                col_nc = eng_cols;
            }
            if (col_nc < NR) {
                col_nc = eng_cols < NR ? eng_cols : NR;
            }
            job.col_ahead = 1;
            job.nc = col_nc;
            job.packers = 2u * hpe;
        }
    }

    job.chunk_blocks = job.merge ? (blocks + job.parts - 1) / job.parts
                                 : (blocks + chunks - 1) / chunks;
    const size_t a_pack_kc =
        m <= TILE ? (k < KC_WIDE ? k : KC_WIDE) : job.kc;
    job.pack_doubles = 2 * a_pack_kc * MR;
    size_t panel_doubles = 0;
    if (m > TILE) {
        const size_t cols = job.split_rows ? n : job.chunk_blocks * align;
        const size_t max_nc = job.nc0 > job.nc ? job.nc0 : job.nc;
        const size_t widest = cols < max_nc ? cols : max_nc;
        const size_t panel = (widest + NR - 1) / NR * NR;
        panel_doubles = job.kc * panel;
        job.pack_doubles += panel_doubles;
    }
    job.panel_doubles = panel_doubles;

    size_t pass_doubles = 0;
    const size_t nstrips = dgemm_strips(&job);
    if (job.merge && !job.tall_ahead && nstrips > 1) {
        const size_t row_blocks =
            job.split_rows ? (blocks + job.parts - 1) / job.parts
                           : (m + MR - 1) / MR;
        const size_t pd = row_blocks * MR * job.kc;
        if (pd <= A_PASS_DOUBLES) {
            pass_doubles = pd;
        }
    }
    if (!job.tall_ahead && !job.col_ahead && job.packers == 1 &&
        job.parts == 2 && job.k <= job.kc && pass_doubles != 0 &&
        nstrips <= MAX_DYN_STRIPS && blocks <= MAX_DYN_BLOCKS) {
        const uint32_t pcores = perf_core_count();
        const uint32_t room = BM_SME_MAX_THREADS > job.parts + 1
                                  ? BM_SME_MAX_THREADS - job.parts - 1
                                  : 0;
        uint32_t burst = pcores > 3 ? pcores - 3 : 0;
        if (burst > MAX_BURST_HELPERS) {
            burst = MAX_BURST_HELPERS;
        }
        if (burst > room) {
            burst = room;
        }
        job.packers = 1 + burst;
    }

    const size_t last_rows =
        m - (size_t)(job.parts - 1) * blocks / job.parts * MR;
    const int share = job.merge && job.split_rows && job.parts > 1 &&
                      last_rows > TILE && panel_doubles >= SHARE_DOUBLES;
    const size_t shared_doubles =
        job.tall_ahead
            ? 0
            : (job.col_ahead
                   ? panel_doubles * 4
                   : (job.packers != 0 ? panel_doubles * 2
                                       : (share ? panel_doubles : 0)));
    const size_t apass_total = pass_doubles * job.parts;
    const uint32_t live = job.parts + job.packers;
    const size_t normal_doubles =
        job.pack_doubles * job.parts + apass_total + shared_doubles;
    const size_t tall_doubles = tall_b_doubles + tall_ring_doubles;
    const size_t alloc_doubles =
        tall_doubles > normal_doubles ? tall_doubles : normal_doubles;
    size_t packs_cap = 0;
    job.packs = dgemm_scratch_acquire(alloc_doubles, &packs_cap);
    if (job.packs == NULL) {
        return BM_ERR_MEMORY;
    }
    job.tall_b_pass = job.tall_ahead ? job.packs : NULL;
    job.tall_a_ring = job.tall_ahead ? job.packs + tall_b_doubles : NULL;
    job.a_pass_base =
        pass_doubles != 0 ? job.packs + job.pack_doubles * job.parts : NULL;
    job.a_pass_stride = pass_doubles;
    job.shared_panel =
        shared_doubles != 0
            ? job.packs + job.pack_doubles * job.parts + apass_total
            : NULL;

    atomic_init(&job.panel_ready, 0);
    atomic_init(&job.b0_done_cnt, 0);
    atomic_init(&job.tall_a_cnt[0].v, 0);
    atomic_init(&job.tall_a_cnt[1].v, 0);
    for (uint32_t i = 0; i < TALL_MAX_STRIPS; i++) {
        atomic_init(&job.tall_b_ready[0][i], 0);
        atomic_init(&job.tall_b_ready[1][i], 0);
        atomic_init(&job.tall_b_cnt[0][i].v, 0);
        atomic_init(&job.tall_b_cnt[1][i].v, 0);
        atomic_init(&job.tall_b_done[0].s[i], 0);
        atomic_init(&job.tall_b_done[1].s[i], 0);
        atomic_init(&job.tall_claim[0][i], 0);
        atomic_init(&job.tall_claim[1][i], 0);
    }
    for (uint32_t e = 0; e < 2; e++) {
        for (uint32_t s = 0; s < 2; s++) {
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
    if (live == 1) {
        job.at_once = 1;
        dgemm_part(&job, 0);
    } else {
        bm_sme_barrier_init(&job.bar, live);
        bm_sme_pool_run_report(dgemm_part, &job, live, &job.at_once);
    }
    dgemm_scratch_release(job.packs, packs_cap);
    return BM_OK;
}
