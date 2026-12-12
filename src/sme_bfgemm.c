// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <arm_sme.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>

#include "sme_pool.h"

// One ZA32 tile holds 16 x 16 float32 sums at a 512-bit vector length.
// Widening BFMOPA (svmopa_za32_bf16_m) consumes two consecutive bfloat16
// k-steps per 32-bit element and accumulates into float32 ZA tiles:
//   wide:   one A vector against four B vectors, 16 rows x 64 columns of C;
//   square: two A vectors against two B vectors, 32 x 32.
#define TILE 16u
#define WIDE_COLS 64u
#define SQUARE 32u

// k-steps per pass for the wide (m <= 16) arrangement and the narrow-B path.
#define KC_WIDE 2048u
#define WIDE_STRIP_COLS 512u
#define NARROW_COLS 32u
#define NARROW_KC 2048u

// Prefetch lookahead in bfloat16 elements (128 elements = 256 bytes = 2 lines).
#define PACK_AHEAD_ELEMS 128u

// Panel and pass budgets in bfloat16 elements (2 bytes each, so the same byte
// footprint holds twice the k depth of float32).
#define KCMAX 2048u
#define KCMAX_BIG 4096u
#define KC_DEEP 8192u
#define NC 2048u
#define PANEL_ELEMS 1048576u
#define BIG_PANEL_ELEMS 4194304u
#define BIG_B_BYTES (32u << 20)
#define STREAM_C_BYTES (48u << 20)
#define A_PASS_ELEMS 33554432u
#define FAST_PACK_A_MIN_BYTES (32u << 20)
#define SHARE_ELEMS 131072u

// Maximum whole-C float32 accumulator buffer for multi-pass shapes (k > kc).
// Shapes past this cap fall back to bounded per-part float32 strip buffers so
// intermediate k passes never convert to bfloat16 and scratch stays bounded.
#define C_ACC_MAX_FLOATS 16777216u
#define C_ACC_PART_FLOATS 1048576u

#define CHUNKS_PER_PART 4u

// Pack-ahead and macro-block pipeline thresholds.
#define AHEAD_MIN_FLOPS 2.0e9
#define AHEAD_BLOCKS 48u
#define AHEAD_WIDE_BLOCKS 64u
#define AHEAD_MIN_COLS 768u
#define WIDE_ROW_SPLIT_MIN_M 256u

#define MAX_DYN_STRIPS 64u
#define MAX_DYN_BLOCKS 128u
#define MAX_BURST_HELPERS 3u
#define RAMP0_COLS 128u

#define TALL_MAX_B_ELEMS 8388608u
#define TALL_STRIP_ELEMS 1048576u
#define TALL_STRIP_DEEP_ELEMS 2097152u
#define TALL_MAX_STRIPS 16u
#define TALL_MB 16u

#define COL_AHEAD_MIN_COLS 1024u
#define COL_AHEAD_MIN_B (4u << 20)
#define COL_AHEAD_STRIP_ELEMS 262144u

#define PACK_B_GROUP 4u

typedef struct {
    _Alignas(128) _Atomic size_t v;
} padded_atomic_size;

typedef struct {
    _Alignas(128) _Atomic uint32_t v;
} padded_atomic_u32;

typedef struct {
    _Alignas(128) _Atomic uint32_t s[TALL_MAX_STRIPS];
} padded_strip_done;

typedef struct bfgemm_job {
    size_t m, n, k;
    const uint16_t *a, *b;
    uint16_t *c;
    // Whole-C float32 accumulator when k > kc and m * n <= C_ACC_MAX_FLOATS.
    float *c_acc;
    // Per-part bounded float32 accumulator when k > kc and c_acc is null.
    float *c_acc_parts;
    size_t c_acc_part_floats;
    size_t c_acc_chunk_rows;
    uint32_t parts;
    int split_rows;
    int fast_pack_a;
    int tall_ahead;
    int col_ahead;
    size_t tall_mb;
    size_t tall_ng;
    size_t tall_slot_elems;
    uint16_t *tall_a_ring;
    uint16_t *tall_b_pass;
    _Alignas(128) _Atomic uint32_t tall_b_ready[TALL_MAX_STRIPS];
    padded_strip_done tall_b_done[2];
    _Alignas(128) _Atomic uint64_t tall_claim[2][TALL_MAX_STRIPS];
    padded_atomic_size col_slot_ready[2][2];
    padded_atomic_u32 col_pack_cnt[2][2];
    uint32_t chunks_per_part;
    size_t chunk_blocks;
    size_t blocks;
    _Atomic uint32_t claimed[BM_SME_MAX_THREADS];
    size_t kc, nc, nc0;
    uint16_t *packs;
    size_t pack_elems;
    uint16_t *a_pass_base;
    size_t a_pass_stride;
    int merge;
    uint32_t at_once;
    uint16_t *shared_panel;
    size_t panel_elems;
    uint32_t packers;
    bm_sme_barrier bar;
    _Atomic size_t panel_ready;
    padded_atomic_size part_done[BM_SME_MAX_THREADS];
    _Atomic uint32_t b0_done_cnt;
    _Atomic uint8_t a_state[MAX_DYN_BLOCKS];
    _Atomic uint64_t strip_claim[MAX_DYN_STRIPS];
} bfgemm_job;

static int sysctl_int(const char *name)
{
    int value = 0;
    size_t size = sizeof value;
    if (sysctlbyname(name, &value, &size, NULL, 0) != 0) {
        return 0;
    }
    return value;
}

int bm_sme_bf16_present(void)
{
    static _Atomic int known;
    int value = atomic_load_explicit(&known, memory_order_relaxed);
    if (value == 0) {
        int ok = bm_sme_present() &&
                 (sysctl_int("hw.optional.arm.SME_B16F32") == 1 ||
                  sysctl_int("hw.optional.arm.FEAT_SME_B16F32") == 1);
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

static inline size_t pad_even(size_t k)
{
    return (k + 1u) & ~(size_t)1u;
}

// Packs rows [0, rows) of A's complete k-pairs [p0, p0 + 2 * kcp_even) into
// width 32-bit element-pairs per k-pair, zero-padding rows past rows.
__arm_locally_streaming __arm_new("za")
static void pack_a_pairs(const uint16_t *a, size_t lda, uint32_t rows,
                         size_t p0, size_t kcp_even, uint32_t width,
                         uint16_t *out)
{
    const svbool_t all = svptrue_b32();
    for (uint32_t g = 0; g < width; g += TILE) {
        for (size_t q = 0; q < kcp_even; q += TILE) {
            const svbool_t cols = svwhilelt_b32_u64(q, kcp_even);
            for (uint32_t r = 0; r < TILE; r++) {
                const uint32_t row = g + r;
                if (row < rows) {
                    svld1_hor_za32(0, r, cols,
                                   a + (size_t)row * lda + p0 + 2 * q);
                } else {
                    svld1_hor_za32(0, r, svpfalse_b(), a);
                }
            }
            const size_t steps = kcp_even - q < TILE ? kcp_even - q : TILE;
            for (uint32_t c = 0; c < steps; c++) {
                svst1_ver_za32(0, c, all,
                               out + (q + c) * (2 * width) + 2 * g);
            }
        }
    }
}

static void pack_a_tail(const uint16_t *a, size_t lda, uint32_t rows, size_t p0,
                        size_t kc, uint32_t width, uint16_t *out)
{
    uint16_t *tail = out + (kc / 2) * (2 * width);
    for (uint32_t r = 0; r < width; r++) {
        tail[2 * r] = r < rows ? a[(size_t)r * lda + p0 + kc - 1] : 0;
        tail[2 * r + 1] = 0;
    }
}

static void pack_a(const uint16_t *a, size_t lda, uint32_t rows, size_t p0,
                   size_t kc, uint32_t width, uint16_t *out)
{
    if (kc >= 2) {
        pack_a_pairs(a, lda, rows, p0, kc / 2, width, out);
    }
    if ((kc & 1u) != 0) {
        pack_a_tail(a, lda, rows, p0, kc, width, out);
    }
}

// Four-tile full-line transpose for 32 rows across a multiple of 32 k-pairs
// (64 elements = 128 bytes per row).
__arm_locally_streaming __arm_new("za")
static void pack_a_32(const uint16_t *a, size_t lda, size_t p0, size_t kcp32,
                      uint16_t *out)
{
    const svbool_t all = svptrue_b32();
    const uint16_t *base = a + p0;
    for (size_t q = 0; q < kcp32; q += SQUARE) {
        const int pf = 2 * q + PACK_AHEAD_ELEMS < 2 * kcp32;
        for (uint32_t r = 0; r < TILE; r++) {
            const uint16_t *row = base + (size_t)r * lda + 2 * q;
            if (pf) {
                __builtin_prefetch(row + PACK_AHEAD_ELEMS);
            }
            svld1_hor_za32(0, r, all, row);
            svld1_hor_za32(1, r, all, row + 2 * TILE);
        }
        for (uint32_t r = 0; r < TILE; r++) {
            const uint16_t *row = base + (size_t)(r + TILE) * lda + 2 * q;
            if (pf) {
                __builtin_prefetch(row + PACK_AHEAD_ELEMS);
            }
            svld1_hor_za32(2, r, all, row);
            svld1_hor_za32(3, r, all, row + 2 * TILE);
        }
        uint16_t *dst0 = out + q * (2 * SQUARE);
        for (uint32_t c = 0; c < TILE; c++) {
            svst1_ver_za32(0, c, all, dst0 + c * (2 * SQUARE));
            svst1_ver_za32(2, c, all, dst0 + c * (2 * SQUARE) + 2 * TILE);
        }
        uint16_t *dst1 = out + (q + TILE) * (2 * SQUARE);
        for (uint32_t c = 0; c < TILE; c++) {
            svst1_ver_za32(1, c, all, dst1 + c * (2 * SQUARE));
            svst1_ver_za32(3, c, all, dst1 + c * (2 * SQUARE) + 2 * TILE);
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void pack_a_ahead_pairs(const uint16_t *a, size_t lda, uint32_t rows,
                               size_t p0, size_t kcp_even, uint32_t width,
                               uint16_t *out)
{
    const svbool_t all = svptrue_b32();
    const size_t kc_even = 2 * kcp_even;
    for (uint32_t g = 0; g < width; g += TILE) {
        for (size_t q = 0; q < kcp_even; q += TILE) {
            const svbool_t cols = svwhilelt_b32_u64(q, kcp_even);
            for (uint32_t r = 0; r < TILE; r++) {
                const uint32_t row = g + r;
                if (row < rows) {
                    const uint16_t *src = a + (size_t)row * lda + p0 + 2 * q;
                    if (2 * q + PACK_AHEAD_ELEMS < kc_even) {
                        __builtin_prefetch(src + PACK_AHEAD_ELEMS);
                    }
                    svld1_hor_za32(0, r, cols, src);
                } else {
                    svld1_hor_za32(0, r, svpfalse_b(), a);
                }
            }
            const size_t steps = kcp_even - q < TILE ? kcp_even - q : TILE;
            for (uint32_t c = 0; c < steps; c++) {
                svst1_ver_za32(0, c, all,
                               out + (q + c) * (2 * width) + 2 * g);
            }
        }
    }
}

static void pack_a_ahead(const uint16_t *a, size_t lda, uint32_t rows,
                         size_t p0, size_t kc, uint32_t width, uint16_t *out)
{
    if (kc >= 2) {
        pack_a_ahead_pairs(a, lda, rows, p0, kc / 2, width, out);
    }
    if ((kc & 1u) != 0) {
        pack_a_tail(a, lda, rows, p0, kc, width, out);
    }
}

static inline void pack_a_block(const uint16_t *a, size_t lda, uint32_t rows,
                                size_t p0, size_t kc, uint16_t *out)
{
    if (rows == SQUARE) {
        const size_t kcp32 = (kc / 2) & ~(size_t)(SQUARE - 1);
        if (kcp32 > 0) {
            pack_a_32(a, lda, p0, kcp32, out);
        }
        const size_t done = 2 * kcp32;
        if (kc > done) {
            pack_a(a, lda, SQUARE, p0 + done, kc - done, SQUARE,
                   out + done * SQUARE);
        }
    } else {
        pack_a(a, lda, rows, p0, kc, SQUARE, out);
    }
}

// Normal-mode NEON 4x4 transpose of 32-bit element-pairs for helper threads so
// they never enter streaming mode or contend for the matrix engines.
static inline void neon_trn4x4_u32(uint32x4_t r0, uint32x4_t r1, uint32x4_t r2,
                                   uint32x4_t r3, uint16_t *out, size_t g)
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
    vst1q_u16(out + 0 * (2 * SQUARE) + 2 * g, vreinterpretq_u16_u32(c0));
    vst1q_u16(out + 1 * (2 * SQUARE) + 2 * g, vreinterpretq_u16_u32(c1));
    vst1q_u16(out + 2 * (2 * SQUARE) + 2 * g, vreinterpretq_u16_u32(c2));
    vst1q_u16(out + 3 * (2 * SQUARE) + 2 * g, vreinterpretq_u16_u32(c3));
}

static inline uint32x4_t load_pairs4(const uint16_t *src)
{
    return vreinterpretq_u32_u16(vld1q_u16(src));
}

static void pack_a_neon_block(const uint16_t *a, size_t lda, uint32_t rows,
                              size_t p0, size_t kc, uint16_t *out)
{
    const uint16_t *base = a + p0;
    const size_t kcp_even = kc / 2;
    size_t q = 0;
    if (rows == SQUARE) {
        for (; q + 16 <= kcp_even; q += 16) {
            const int pf = 2 * q + PACK_AHEAD_ELEMS < kc;
            uint16_t *dst = out + q * (2 * SQUARE);
            for (uint32_t g = 0; g < SQUARE; g += 4) {
                const uint16_t *s0 = base + (size_t)(g + 0) * lda + 2 * q;
                const uint16_t *s1 = base + (size_t)(g + 1) * lda + 2 * q;
                const uint16_t *s2 = base + (size_t)(g + 2) * lda + 2 * q;
                const uint16_t *s3 = base + (size_t)(g + 3) * lda + 2 * q;
                if (pf) {
                    __builtin_prefetch(s0 + PACK_AHEAD_ELEMS);
                    __builtin_prefetch(s1 + PACK_AHEAD_ELEMS);
                    __builtin_prefetch(s2 + PACK_AHEAD_ELEMS);
                    __builtin_prefetch(s3 + PACK_AHEAD_ELEMS);
                }
                neon_trn4x4_u32(load_pairs4(s0 + 0), load_pairs4(s1 + 0),
                                load_pairs4(s2 + 0), load_pairs4(s3 + 0),
                                dst + 0 * (2 * SQUARE), g);
                neon_trn4x4_u32(load_pairs4(s0 + 8), load_pairs4(s1 + 8),
                                load_pairs4(s2 + 8), load_pairs4(s3 + 8),
                                dst + 4 * (2 * SQUARE), g);
                neon_trn4x4_u32(load_pairs4(s0 + 16), load_pairs4(s1 + 16),
                                load_pairs4(s2 + 16), load_pairs4(s3 + 16),
                                dst + 8 * (2 * SQUARE), g);
                neon_trn4x4_u32(load_pairs4(s0 + 24), load_pairs4(s1 + 24),
                                load_pairs4(s2 + 24), load_pairs4(s3 + 24),
                                dst + 12 * (2 * SQUARE), g);
            }
        }
        for (; q < kcp_even; q++) {
            uint16_t *dst = out + q * (2 * SQUARE);
            for (uint32_t r = 0; r < SQUARE; r++) {
                dst[2 * r] = base[(size_t)r * lda + 2 * q];
                dst[2 * r + 1] = base[(size_t)r * lda + 2 * q + 1];
            }
        }
    } else {
        for (; q + 4 <= kcp_even; q += 4) {
            uint32_t g = 0;
            for (; g + 4 <= rows; g += 4) {
                const uint16_t *s0 = base + (size_t)(g + 0) * lda + 2 * q;
                const uint16_t *s1 = base + (size_t)(g + 1) * lda + 2 * q;
                const uint16_t *s2 = base + (size_t)(g + 2) * lda + 2 * q;
                const uint16_t *s3 = base + (size_t)(g + 3) * lda + 2 * q;
                neon_trn4x4_u32(load_pairs4(s0), load_pairs4(s1),
                                load_pairs4(s2), load_pairs4(s3),
                                out + q * (2 * SQUARE), g);
            }
            for (size_t c = 0; c < 4; c++) {
                uint16_t *dst = out + (q + c) * (2 * SQUARE);
                for (uint32_t r = g; r < rows; r++) {
                    dst[2 * r] = base[(size_t)r * lda + 2 * (q + c)];
                    dst[2 * r + 1] = base[(size_t)r * lda + 2 * (q + c) + 1];
                }
                for (uint32_t r = rows; r < SQUARE; r++) {
                    dst[2 * r] = 0;
                    dst[2 * r + 1] = 0;
                }
            }
        }
        for (; q < kcp_even; q++) {
            uint16_t *dst = out + q * (2 * SQUARE);
            for (uint32_t r = 0; r < rows; r++) {
                dst[2 * r] = base[(size_t)r * lda + 2 * q];
                dst[2 * r + 1] = base[(size_t)r * lda + 2 * q + 1];
            }
            for (uint32_t r = rows; r < SQUARE; r++) {
                dst[2 * r] = 0;
                dst[2 * r + 1] = 0;
            }
        }
    }
    if ((kc & 1u) != 0) {
        uint16_t *tail = out + kcp_even * (2 * SQUARE);
        for (uint32_t r = 0; r < rows; r++) {
            tail[2 * r] = base[(size_t)r * lda + kc - 1];
            tail[2 * r + 1] = 0;
        }
        for (uint32_t r = rows; r < SQUARE; r++) {
            tail[2 * r] = 0;
            tail[2 * r + 1] = 0;
        }
    }
}

static inline void pack_b_pair32_cached(uint16_t *dst, const uint16_t *r0,
                                        const uint16_t *r1)
{
    const uint16x8_t a0 = vld1q_u16(r0 + 0);
    const uint16x8_t a1 = vld1q_u16(r0 + 8);
    const uint16x8_t a2 = vld1q_u16(r0 + 16);
    const uint16x8_t a3 = vld1q_u16(r0 + 24);
    const uint16x8_t b0 = vld1q_u16(r1 + 0);
    const uint16x8_t b1 = vld1q_u16(r1 + 8);
    const uint16x8_t b2 = vld1q_u16(r1 + 16);
    const uint16x8_t b3 = vld1q_u16(r1 + 24);
    vst1q_u16(dst + 0, vzip1q_u16(a0, b0));
    vst1q_u16(dst + 8, vzip2q_u16(a0, b0));
    vst1q_u16(dst + 16, vzip1q_u16(a1, b1));
    vst1q_u16(dst + 24, vzip2q_u16(a1, b1));
    vst1q_u16(dst + 32, vzip1q_u16(a2, b2));
    vst1q_u16(dst + 40, vzip2q_u16(a2, b2));
    vst1q_u16(dst + 48, vzip1q_u16(a3, b3));
    vst1q_u16(dst + 56, vzip2q_u16(a3, b3));
}

static inline void pack_b_pair32_nt(uint16_t *dst, const uint16_t *r0,
                                    const uint16_t *r1)
{
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    pack_b_pair32_cached(dst, r0, r1);
    return;
#endif
#endif
    const uint16x8_t a0 = vld1q_u16(r0 + 0);
    const uint16x8_t a1 = vld1q_u16(r0 + 8);
    const uint16x8_t a2 = vld1q_u16(r0 + 16);
    const uint16x8_t a3 = vld1q_u16(r0 + 24);
    const uint16x8_t b0 = vld1q_u16(r1 + 0);
    const uint16x8_t b1 = vld1q_u16(r1 + 8);
    const uint16x8_t b2 = vld1q_u16(r1 + 16);
    const uint16x8_t b3 = vld1q_u16(r1 + 24);
    const uint16x8_t z0 = vzip1q_u16(a0, b0);
    const uint16x8_t z1 = vzip2q_u16(a0, b0);
    const uint16x8_t z2 = vzip1q_u16(a1, b1);
    const uint16x8_t z3 = vzip2q_u16(a1, b1);
    const uint16x8_t z4 = vzip1q_u16(a2, b2);
    const uint16x8_t z5 = vzip2q_u16(a2, b2);
    const uint16x8_t z6 = vzip1q_u16(a3, b3);
    const uint16x8_t z7 = vzip2q_u16(a3, b3);
    __asm__ volatile("stnp %q0, %q1, [%8]\n\t"
                     "stnp %q2, %q3, [%8, #32]\n\t"
                     "stnp %q4, %q5, [%8, #64]\n\t"
                     "stnp %q6, %q7, [%8, #96]"
                     :
                     : "w"(z0), "w"(z1), "w"(z2), "w"(z3), "w"(z4), "w"(z5),
                       "w"(z6), "w"(z7), "r"(dst)
                     : "memory");
}

// Packs columns [0, cols) of rows [0, kc) of B (row stride ldb) into 32-column
// blocks where each k-pair holds 64 interleaved elements [b(2q,c), b(2q+1,c)].
static void pack_b(const uint16_t *b, size_t ldb, size_t kc, size_t cols,
                   size_t panel_elems, uint16_t *out)
{
    static const uint16_t zero32[SQUARE] = {0};
    const size_t kcp_even = kc / 2;
    const size_t kc_pad = pad_even(kc);
    const size_t groups = PACK_B_GROUP * SQUARE;
    if (panel_elems >= BIG_PANEL_ELEMS && cols % groups == 0 &&
        ldb % (2 * SQUARE) == 0 &&
        ((uintptr_t)b & (2 * SQUARE * sizeof(uint16_t) - 1)) == 0) {
        for (size_t j0 = 0; j0 < cols; j0 += groups) {
            for (size_t q = 0; q < kcp_even; q++) {
                const uint16_t *s0 = b + (2 * q) * ldb + j0;
                const uint16_t *s1 = s0 + ldb;
                uint16_t *dst = out + j0 * kc_pad + q * (2 * SQUARE);
                for (unsigned g = 0; g < PACK_B_GROUP; g++) {
                    pack_b_pair32_nt(dst, s0, s1);
                    dst += kc_pad * SQUARE;
                    s0 += SQUARE;
                    s1 += SQUARE;
                }
            }
            if ((kc & 1u) != 0) {
                const uint16_t *s0 = b + (kc - 1) * ldb + j0;
                uint16_t *dst = out + j0 * kc_pad + kcp_even * (2 * SQUARE);
                for (unsigned g = 0; g < PACK_B_GROUP; g++) {
                    pack_b_pair32_nt(dst, s0, zero32);
                    dst += kc_pad * SQUARE;
                    s0 += SQUARE;
                }
            }
        }
        return;
    }
    // Two 32-column blocks read one full 128-byte cache line per row of B.
    size_t j0 = 0;
    for (; j0 + 2 * SQUARE <= cols; j0 += 2 * SQUARE) {
        uint16_t *dst0 = out + j0 * kc_pad;
        uint16_t *dst1 = dst0 + kc_pad * SQUARE;
        for (size_t q = 0; q < kcp_even; q++) {
            const uint16_t *s0 = b + (2 * q) * ldb + j0;
            const uint16_t *s1 = s0 + ldb;
            pack_b_pair32_cached(dst0 + q * (2 * SQUARE), s0, s1);
            pack_b_pair32_cached(dst1 + q * (2 * SQUARE), s0 + SQUARE,
                                 s1 + SQUARE);
        }
        if ((kc & 1u) != 0) {
            const uint16_t *s0 = b + (kc - 1) * ldb + j0;
            pack_b_pair32_cached(dst0 + kcp_even * (2 * SQUARE), s0, zero32);
            pack_b_pair32_cached(dst1 + kcp_even * (2 * SQUARE), s0 + SQUARE,
                                 zero32);
        }
    }
    for (; j0 < cols; j0 += SQUARE) {
        const size_t width = cols - j0 < SQUARE ? cols - j0 : SQUARE;
        uint16_t *dst = out + j0 * kc_pad;
        if (width == SQUARE) {
            for (size_t q = 0; q < kcp_even; q++) {
                const uint16_t *s0 = b + (2 * q) * ldb + j0;
                pack_b_pair32_cached(dst + q * (2 * SQUARE), s0, s0 + ldb);
            }
            if ((kc & 1u) != 0) {
                pack_b_pair32_cached(dst + kcp_even * (2 * SQUARE),
                                     b + (kc - 1) * ldb + j0, zero32);
            }
        } else {
            uint16_t tmp0[SQUARE] = {0};
            uint16_t tmp1[SQUARE] = {0};
            for (size_t q = 0; q < kcp_even; q++) {
                const uint16_t *s0 = b + (2 * q) * ldb + j0;
                memcpy(tmp0, s0, width * sizeof(uint16_t));
                memcpy(tmp1, s0 + ldb, width * sizeof(uint16_t));
                pack_b_pair32_cached(dst + q * (2 * SQUARE), tmp0, tmp1);
            }
            if ((kc & 1u) != 0) {
                memcpy(tmp0, b + (kc - 1) * ldb + j0, width * sizeof(uint16_t));
                pack_b_pair32_cached(dst + kcp_even * (2 * SQUARE), tmp0,
                                     zero32);
            }
        }
    }
}

#define WIDE_STEP(zn, zm0, zm1, zm2, zm3)                                      \
    do {                                                                       \
        svmopa_za32_bf16_m(0, all16, all16, zn, zm0);                          \
        svmopa_za32_bf16_m(1, all16, all16, zn, zm1);                          \
        svmopa_za32_bf16_m(2, all16, all16, zn, zm2);                          \
        svmopa_za32_bf16_m(3, all16, all16, zn, zm3);                          \
    } while (0)

// C[0..rows) x [0..64) (+)= Ap * B for kc steps, four tiles side by side.
// Reads two rows of B in place and interleaves them with svzip1/svzip2.
static inline __attribute__((always_inline)) void
wide_block(const uint16_t *ap, const uint16_t *b, size_t ldb, float *c_f32,
           size_t ldc_f32, uint16_t *c_bf16, size_t ldc_bf16, uint32_t rows,
           size_t cols, size_t kc, int load_acc, int store_bf16)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svbool_t all32 = svptrue_b32();
    const svcount_t live16 = svwhilelt_c16_u64(0, cols, 2);
    const svbool_t on0 = svwhilelt_b32_u64(0, cols);
    const svbool_t on1 = svwhilelt_b32_u64(TILE, cols);
    const svbool_t on2 = svwhilelt_b32_u64(2 * TILE, cols);
    const svbool_t on3 = svwhilelt_b32_u64(3 * TILE, cols);
    if (load_acc) {
        if (rows < TILE) {
            svzero_za();
        }
        for (uint32_t r = 0; r < rows; r++) {
            const float *row = c_f32 + (size_t)r * ldc_f32;
            svld1_hor_za32(0, r, on0, row);
            svld1_hor_za32(1, r, on1, row + TILE);
            svld1_hor_za32(2, r, on2, row + 2 * TILE);
            svld1_hor_za32(3, r, on3, row + 3 * TILE);
        }
    } else {
        svzero_za();
    }
    const size_t kcp_even = kc / 2;
    for (size_t q = 0; q < kcp_even; q++) {
        const svbfloat16_t zn =
            svreinterpret_bf16_u16(svld1_u16(all16, ap + q * (2 * TILE)));
        const svuint16x2_t r0 = svld1_u16_x2(live16, b + (2 * q) * ldb);
        const svuint16x2_t r1 = svld1_u16_x2(live16, b + (2 * q + 1) * ldb);
        const svbfloat16_t a0 = svreinterpret_bf16_u16(svget2(r0, 0));
        const svbfloat16_t a1 = svreinterpret_bf16_u16(svget2(r0, 1));
        const svbfloat16_t b0 = svreinterpret_bf16_u16(svget2(r1, 0));
        const svbfloat16_t b1 = svreinterpret_bf16_u16(svget2(r1, 1));
        WIDE_STEP(zn, svzip1_bf16(a0, b0), svzip2_bf16(a0, b0),
                  svzip1_bf16(a1, b1), svzip2_bf16(a1, b1));
    }
    if ((kc & 1u) != 0) {
        const svbfloat16_t zn =
            svreinterpret_bf16_u16(svld1_u16(all16, ap + kcp_even * (2 * TILE)));
        const svuint16x2_t r0 = svld1_u16_x2(live16, b + (kc - 1) * ldb);
        const svbfloat16_t a0 = svreinterpret_bf16_u16(svget2(r0, 0));
        const svbfloat16_t a1 = svreinterpret_bf16_u16(svget2(r0, 1));
        const svbfloat16_t z = svreinterpret_bf16_u16(svdup_u16(0));
        WIDE_STEP(zn, svzip1_bf16(a0, z), svzip2_bf16(a0, z),
                  svzip1_bf16(a1, z), svzip2_bf16(a1, z));
    }
    if (store_bf16) {
        const svbool_t on01 = svwhilelt_b16_u64(0, cols);
        const svbool_t on23 = svwhilelt_b16_u64(SQUARE, cols);
        const svfloat32_t none = svundef_f32();
        for (uint32_t r = 0; r < rows; r++) {
            uint16_t *row = c_bf16 + (size_t)r * ldc_bf16;
            const svfloat32x2_t lo =
                svcreate2(svread_hor_za32_f32_m(none, all32, 0, r),
                          svread_hor_za32_f32_m(none, all32, 1, r));
            const svfloat32x2_t hi =
                svcreate2(svread_hor_za32_f32_m(none, all32, 2, r),
                          svread_hor_za32_f32_m(none, all32, 3, r));
            svst1_u16(on01, row, svreinterpret_u16_bf16(svcvt_bf16_f32_x2(lo)));
            svst1_u16(on23, row + SQUARE,
                      svreinterpret_u16_bf16(svcvt_bf16_f32_x2(hi)));
        }
    } else {
        for (uint32_t r = 0; r < rows; r++) {
            float *row = c_f32 + (size_t)r * ldc_f32;
            svst1_hor_za32(0, r, on0, row);
            svst1_hor_za32(1, r, on1, row + TILE);
            svst1_hor_za32(2, r, on2, row + 2 * TILE);
            svst1_hor_za32(3, r, on3, row + 3 * TILE);
        }
    }
}

#define SQUARE_STEP(zn0, zn1, zm0, zm1)                                        \
    do {                                                                       \
        svmopa_za32_bf16_m(0, all16, all16, zn0, zm0);                         \
        svmopa_za32_bf16_m(1, all16, all16, zn0, zm1);                         \
        svmopa_za32_bf16_m(2, all16, all16, zn1, zm0);                         \
        svmopa_za32_bf16_m(3, all16, all16, zn1, zm1);                         \
    } while (0)

#define SQUARE_PAIR(zn, zm)                                                    \
    do {                                                                       \
        SQUARE_STEP(svreinterpret_bf16_u16(svget4(zn, 0)),                     \
                    svreinterpret_bf16_u16(svget4(zn, 1)),                     \
                    svreinterpret_bf16_u16(svget4(zm, 0)),                     \
                    svreinterpret_bf16_u16(svget4(zm, 1)));                    \
        SQUARE_STEP(svreinterpret_bf16_u16(svget4(zn, 2)),                     \
                    svreinterpret_bf16_u16(svget4(zn, 3)),                     \
                    svreinterpret_bf16_u16(svget4(zm, 2)),                     \
                    svreinterpret_bf16_u16(svget4(zm, 3)));                    \
    } while (0)

// C[0..rows) x [0..32) (+)= Ap * Bp for kcp k-pairs in a 2 x 2 ZA32 square.
// Accumulates strictly in float32: intermediate passes load/store c_f32, and
// only the final pass converts ZA32 directly to bfloat16 via svcvt_bf16_f32_x2.
static inline __attribute__((always_inline)) void
square_block(const uint16_t *ap, const uint16_t *bp, float *c_f32,
             size_t ldc_f32, uint16_t *c_bf16, size_t ldc_bf16, uint32_t rows,
             size_t cols, size_t kcp, int load_acc, int store_bf16,
             int stream_c)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svbool_t all32 = svptrue_b32();
    const svbool_t left = svwhilelt_b32_u64(0, cols);
    const svbool_t right = svwhilelt_b32_u64(TILE, cols);
    if (load_acc) {
        if (rows < SQUARE) {
            svzero_za();
        }
        const uint32_t top_rows = rows < TILE ? rows : TILE;
        const float *row = c_f32;
        for (uint32_t r = 0; r < top_rows; r++) {
            svld1_hor_za32(0, r, left, row);
            svld1_hor_za32(1, r, right, row + TILE);
            row += ldc_f32;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svld1_hor_za32(2, r, left, row);
            svld1_hor_za32(3, r, right, row + TILE);
            row += ldc_f32;
        }
    } else {
        svzero_za();
    }
    const svcount_t full16 = svptrue_c16();
    size_t q = 0;
    if (kcp >= 4) {
        svuint16x4_t zn0 = svld1_u16_x4(full16, ap);
        svuint16x4_t zm0 = svld1_u16_x4(full16, bp);
        for (; q + 6 <= kcp; q += 4) {
            const svuint16x4_t zn1 =
                svld1_u16_x4(full16, ap + (q + 2) * (2 * SQUARE));
            const svuint16x4_t zm1 =
                svld1_u16_x4(full16, bp + (q + 2) * (2 * SQUARE));
            SQUARE_PAIR(zn0, zm0);
            zn0 = svld1_u16_x4(full16, ap + (q + 4) * (2 * SQUARE));
            zm0 = svld1_u16_x4(full16, bp + (q + 4) * (2 * SQUARE));
            SQUARE_PAIR(zn1, zm1);
        }
        SQUARE_PAIR(zn0, zm0);
        q += 2;
    }
    for (; q < kcp; q++) {
        const svuint16x2_t zn = svld1_u16_x2(full16, ap + q * (2 * SQUARE));
        const svuint16x2_t zm = svld1_u16_x2(full16, bp + q * (2 * SQUARE));
        SQUARE_STEP(svreinterpret_bf16_u16(svget2(zn, 0)),
                    svreinterpret_bf16_u16(svget2(zn, 1)),
                    svreinterpret_bf16_u16(svget2(zm, 0)),
                    svreinterpret_bf16_u16(svget2(zm, 1)));
    }
    const uint32_t top_rows = rows < TILE ? rows : TILE;
    if (store_bf16) {
        const svfloat32_t none = svundef_f32();
        uint16_t *row = c_bf16;
        if (cols >= SQUARE && rows == SQUARE && !stream_c) {
            for (uint32_t r = 0; r < TILE; r += 4) {
                const svfloat32x2_t z0 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 0, r + 0),
                              svread_hor_za32_f32_m(none, all32, 1, r + 0));
                const svfloat32x2_t z1 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 0, r + 1),
                              svread_hor_za32_f32_m(none, all32, 1, r + 1));
                const svfloat32x2_t z2 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 0, r + 2),
                              svread_hor_za32_f32_m(none, all32, 1, r + 2));
                const svfloat32x2_t z3 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 0, r + 3),
                              svread_hor_za32_f32_m(none, all32, 1, r + 3));
                const svuint16_t h0 =
                    svreinterpret_u16_bf16(svcvt_bf16_f32_x2(z0));
                const svuint16_t h1 =
                    svreinterpret_u16_bf16(svcvt_bf16_f32_x2(z1));
                const svuint16_t h2 =
                    svreinterpret_u16_bf16(svcvt_bf16_f32_x2(z2));
                const svuint16_t h3 =
                    svreinterpret_u16_bf16(svcvt_bf16_f32_x2(z3));
                svst1_u16(all16, row + 0 * ldc_bf16, h0);
                svst1_u16(all16, row + 1 * ldc_bf16, h1);
                svst1_u16(all16, row + 2 * ldc_bf16, h2);
                svst1_u16(all16, row + 3 * ldc_bf16, h3);
                row += 4 * ldc_bf16;
            }
            for (uint32_t r = 0; r < TILE; r += 4) {
                const svfloat32x2_t z0 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 2, r + 0),
                              svread_hor_za32_f32_m(none, all32, 3, r + 0));
                const svfloat32x2_t z1 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 2, r + 1),
                              svread_hor_za32_f32_m(none, all32, 3, r + 1));
                const svfloat32x2_t z2 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 2, r + 2),
                              svread_hor_za32_f32_m(none, all32, 3, r + 2));
                const svfloat32x2_t z3 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 2, r + 3),
                              svread_hor_za32_f32_m(none, all32, 3, r + 3));
                const svuint16_t h0 =
                    svreinterpret_u16_bf16(svcvt_bf16_f32_x2(z0));
                const svuint16_t h1 =
                    svreinterpret_u16_bf16(svcvt_bf16_f32_x2(z1));
                const svuint16_t h2 =
                    svreinterpret_u16_bf16(svcvt_bf16_f32_x2(z2));
                const svuint16_t h3 =
                    svreinterpret_u16_bf16(svcvt_bf16_f32_x2(z3));
                svst1_u16(all16, row + 0 * ldc_bf16, h0);
                svst1_u16(all16, row + 1 * ldc_bf16, h1);
                svst1_u16(all16, row + 2 * ldc_bf16, h2);
                svst1_u16(all16, row + 3 * ldc_bf16, h3);
                row += 4 * ldc_bf16;
            }
        } else if (stream_c && cols >= SQUARE) {
            for (uint32_t r = 0; r < top_rows; r++) {
                const svfloat32x2_t z =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 0, r),
                              svread_hor_za32_f32_m(none, all32, 1, r));
                svstnt1_u16(all16, row,
                            svreinterpret_u16_bf16(svcvt_bf16_f32_x2(z)));
                row += ldc_bf16;
            }
            for (uint32_t r = 0; r + TILE < rows; r++) {
                const svfloat32x2_t z =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 2, r),
                              svread_hor_za32_f32_m(none, all32, 3, r));
                svstnt1_u16(all16, row,
                            svreinterpret_u16_bf16(svcvt_bf16_f32_x2(z)));
                row += ldc_bf16;
            }
        } else {
            const svbool_t cols16 = svwhilelt_b16_u64(0, cols);
            for (uint32_t r = 0; r < top_rows; r++) {
                const svfloat32x2_t z =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 0, r),
                              svread_hor_za32_f32_m(none, all32, 1, r));
                svst1_u16(cols16, row,
                          svreinterpret_u16_bf16(svcvt_bf16_f32_x2(z)));
                row += ldc_bf16;
            }
            for (uint32_t r = 0; r + TILE < rows; r++) {
                const svfloat32x2_t z =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 2, r),
                              svread_hor_za32_f32_m(none, all32, 3, r));
                svst1_u16(cols16, row,
                          svreinterpret_u16_bf16(svcvt_bf16_f32_x2(z)));
                row += ldc_bf16;
            }
        }
    } else {
        float *row = c_f32;
        for (uint32_t r = 0; r < top_rows; r++) {
            svst1_hor_za32(0, r, left, row);
            svst1_hor_za32(1, r, right, row + TILE);
            row += ldc_f32;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svst1_hor_za32(2, r, left, row);
            svst1_hor_za32(3, r, right, row + TILE);
            row += ldc_f32;
        }
    }
}

static inline __attribute__((always_inline)) void
narrow_k_rows_impl(const uint16_t *a, size_t lda, const uint16_t *b, size_t ldb,
                   uint16_t *c, size_t ldc, uint32_t rows, size_t cols,
                   size_t k, uint16_t *ap, int odd)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const size_t kcp_even = k / 2;
    const svbool_t on = svwhilelt_b32_u64(0, kcp_even);
    for (uint32_t i0 = 0; i0 < rows; i0 += TILE) {
        const uint32_t block = rows - i0 < TILE ? rows - i0 : TILE;
        for (uint32_t r = 0; r < TILE; r++) {
            if (r < block) {
                svld1_hor_za32(0, r, on, a + (size_t)(i0 + r) * lda);
            } else {
                svld1_hor_za32(0, r, svpfalse_b(), a);
            }
        }
        for (size_t t = 0; t < kcp_even; t++) {
            svst1_ver_za32(0, t, all, ap + t * (2 * TILE));
        }
        if (odd) {
            uint16_t *tail = ap + kcp_even * (2 * TILE);
            for (uint32_t r = 0; r < TILE; r++) {
                tail[2 * r] = r < block ? a[(size_t)(i0 + r) * lda + k - 1] : 0;
                tail[2 * r + 1] = 0;
            }
        }
        for (size_t j = 0; j < cols; j += WIDE_COLS) {
            wide_block(ap, b + j, ldb, NULL, 0, c + (size_t)i0 * ldc + j, ldc,
                       block, cols - j, k, 0, 1);
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void narrow_k_rows_even(const uint16_t *a, size_t lda, const uint16_t *b,
                               size_t ldb, uint16_t *c, size_t ldc,
                               uint32_t rows, size_t cols, size_t k,
                               uint16_t *ap)
{
    narrow_k_rows_impl(a, lda, b, ldb, c, ldc, rows, cols, k, ap, 0);
}

__arm_locally_streaming __arm_new("za")
static void narrow_k_rows_odd(const uint16_t *a, size_t lda, const uint16_t *b,
                              size_t ldb, uint16_t *c, size_t ldc,
                              uint32_t rows, size_t cols, size_t k,
                              uint16_t *ap)
{
    narrow_k_rows_impl(a, lda, b, ldb, c, ldc, rows, cols, k, ap, 1);
}

// Rows of C for k <= 32 (at most 16 k-pairs, fitting one ZA32 tile): transposes
// 16 rows of A once and reads B in place with no B packing.
static void narrow_k_rows(const uint16_t *a, size_t lda, const uint16_t *b,
                          size_t ldb, uint16_t *c, size_t ldc, uint32_t rows,
                          size_t cols, size_t k, uint16_t *ap)
{
    if ((k & 1u) != 0) {
        narrow_k_rows_odd(a, lda, b, ldb, c, ldc, rows, cols, k, ap);
    } else {
        narrow_k_rows_even(a, lda, b, ldb, c, ldc, rows, cols, k, ap);
    }
}

__arm_locally_streaming __arm_new("za")
static void wide_panel(const uint16_t *ap, const uint16_t *b, size_t ldb,
                       float *c_f32, size_t ldc_f32, uint16_t *c_bf16,
                       size_t ldc_bf16, uint32_t rows, size_t cols, size_t kc,
                       int load_acc, int store_bf16)
{
    for (size_t j = 0; j < cols; j += WIDE_COLS) {
        wide_block(ap, b + j, ldb, c_f32 != NULL ? c_f32 + j : NULL, ldc_f32,
                   c_bf16 + j, ldc_bf16, rows, cols - j, kc, load_acc,
                   store_bf16);
    }
}

__arm_locally_streaming __arm_new("za")
static void square_panel(const uint16_t *ap, const uint16_t *bp, float *c_f32,
                         size_t ldc_f32, uint16_t *c_bf16, size_t ldc_bf16,
                         uint32_t rows, size_t cols, size_t kc, int load_acc,
                         int store_bf16, int stream_c)
{
    const size_t kcp = (kc + 1u) / 2u;
    const size_t kc_pad = 2 * kcp;
    for (size_t j = 0; j < cols; j += SQUARE) {
        square_block(ap, bp + j * kc_pad, c_f32 != NULL ? c_f32 + j : NULL,
                     ldc_f32, c_bf16 + j, ldc_bf16, rows, cols - j, kcp,
                     load_acc, store_bf16, stream_c);
    }
}

static int narrow_wide(size_t m, size_t n, size_t k)
{
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    return m > TILE && k > 32 && n <= NARROW_COLS && flops >= 5.0e8;
}

static void gemm_strip(const bfgemm_job *job, uint16_t *ap, size_t r0,
                       size_t r1, size_t p0, size_t kc, size_t jc, size_t nc,
                       const uint16_t *panel, const uint16_t *apass,
                       float *c_f32_base, size_t ldc_f32, size_t c_f32_r0,
                       size_t c_f32_c0, int last, int wide_ahead)
{
    const size_t n = job->n, k = job->k;
    const size_t kc_pad = pad_even(kc);
    const int load_acc = p0 > 0;
    const int store_bf16 = p0 + kc == k;
    for (size_t i0 = r0; i0 < r1; i0 += SQUARE) {
        const uint32_t rows =
            (uint32_t)(r1 - i0 < SQUARE ? r1 - i0 : SQUARE);
        const uint16_t *block =
            apass != NULL ? apass + (i0 - r0) * kc_pad : ap;
        if (apass == NULL) {
            if (wide_ahead) {
                pack_a_ahead(job->a + i0 * k, k, rows, p0, kc, SQUARE, ap);
            } else if (job->fast_pack_a) {
                pack_a_block(job->a + i0 * k, k, rows, p0, kc, ap);
            } else {
                pack_a(job->a + i0 * k, k, rows, p0, kc, SQUARE, ap);
            }
        }
        float *cf = c_f32_base != NULL
                        ? c_f32_base + (i0 - c_f32_r0) * ldc_f32 + c_f32_c0
                        : NULL;
        square_panel(block, panel, cf, ldc_f32, job->c + i0 * n + jc, n, rows,
                     nc, kc, load_acc, store_bf16, last && store_bf16);
    }
}

// Multi-pass fallback for huge m * n > C_ACC_MAX_FLOATS when k > kc: keeps a
// bounded per-part float32 accumulator over [rb, rb_end) x [jc, jc + nc) so C
// is accumulated strictly in float32 across all k passes before converting to
// bfloat16 once.
static void gemm_rect_multipass(const bfgemm_job *job, uint16_t *ap,
                                uint32_t part, size_t r0, size_t r1, size_t c0,
                                size_t c1)
{
    const size_t n = job->n, k = job->k;
    const size_t kcmax = job->kc;
    const size_t ncmax = job->nc;
    const size_t kcmax_pad = pad_even(kcmax);
    uint16_t *panel = ap + kcmax_pad * SQUARE;
    float *c_part = job->c_acc_parts + job->c_acc_part_floats * part;
    const size_t chunk = job->c_acc_chunk_rows;
    for (size_t jc = c0; jc < c1; jc += ncmax) {
        const size_t nc = c1 - jc < ncmax ? c1 - jc : ncmax;
        for (size_t rb = r0; rb < r1; rb += chunk) {
            const size_t rb_end = r1 - rb < chunk ? r1 : rb + chunk;
            for (size_t p0 = 0; p0 < k; p0 += kcmax) {
                const size_t kc = k - p0 < kcmax ? k - p0 : kcmax;
                pack_b(job->b + p0 * n + jc, n, kc, nc, kc * nc, panel);
                gemm_strip(job, ap, rb, rb_end, p0, kc, jc, nc, panel, NULL,
                           c_part, nc, rb, 0, 0, 0);
            }
        }
    }
}

static void gemm_rect(bfgemm_job *job, uint16_t *ap, uint32_t part,
                      uint32_t share, size_t r0, size_t r1, size_t c0,
                      size_t c1)
{
    const size_t n = job->n, k = job->k;
    if (r0 >= r1 || c0 >= c1) {
        return;
    }
    if (k == 0) {
        for (size_t r = r0; r < r1; r++) {
            memset(job->c + r * n + c0, 0, (c1 - c0) * sizeof(uint16_t));
        }
        return;
    }
    if (k <= SQUARE && r1 - r0 > TILE) {
        narrow_k_rows(job->a + r0 * k, k, job->b + c0, n,
                      job->c + r0 * n + c0, n, (uint32_t)(r1 - r0), c1 - c0, k,
                      ap);
        return;
    }
    if (r1 - r0 <= TILE) {
        const uint32_t rows = (uint32_t)(r1 - r0);
        if (k <= KC_WIDE) {
            pack_a(job->a + r0 * k, k, rows, 0, k, TILE, ap);
            wide_panel(ap, job->b + c0, n, NULL, 0, job->c + r0 * n + c0, n,
                       rows, c1 - c0, k, 0, 1);
            return;
        }
        float c_buf[TILE * WIDE_STRIP_COLS];
        for (size_t jc = c0; jc < c1; jc += WIDE_STRIP_COLS) {
            const size_t nc =
                c1 - jc < WIDE_STRIP_COLS ? c1 - jc : WIDE_STRIP_COLS;
            for (size_t p0 = 0; p0 < k; p0 += KC_WIDE) {
                const size_t kc = k - p0 < KC_WIDE ? k - p0 : KC_WIDE;
                pack_a(job->a + r0 * k, k, rows, p0, kc, TILE, ap);
                wide_panel(ap, job->b + p0 * n + jc, n, c_buf, nc,
                           job->c + r0 * n + jc, n, rows, nc, kc, p0 > 0,
                           p0 + kc == k);
            }
        }
        return;
    }
    const int ahead = narrow_wide(job->m, n, k);
    if (ahead && c1 - c0 <= SQUARE) {
        // Narrow B (<= 32 cols): pack B per k pass and accumulate each 32-row
        // block across all k passes in an L1-resident 4 KiB float32 tile.
        const size_t kcmax = job->kc;
        const size_t kcmax_pad = pad_even(kcmax);
        uint16_t *panel = ap + kcmax_pad * SQUARE;
        if (k <= kcmax) {
            pack_b(job->b + c0, n, k, c1 - c0, k * (c1 - c0), panel);
            gemm_strip(job, ap, r0, r1, 0, k, c0, c1 - c0, panel, NULL, NULL, 0,
                       0, 0, 0, 1);
            return;
        }
        float c_blk[SQUARE * SQUARE];
        const size_t nc = c1 - c0;
        for (size_t i0 = r0; i0 < r1; i0 += SQUARE) {
            const uint32_t rows =
                (uint32_t)(r1 - i0 < SQUARE ? r1 - i0 : SQUARE);
            for (size_t p0 = 0; p0 < k; p0 += kcmax) {
                const size_t kc = k - p0 < kcmax ? k - p0 : kcmax;
                pack_a_ahead(job->a + i0 * k, k, rows, p0, kc, SQUARE, ap);
                pack_b(job->b + p0 * n + c0, n, kc, nc, kc * nc, panel);
                square_panel(ap, panel, c_blk, SQUARE, job->c + i0 * n + c0, n,
                             rows, nc, kc, p0 > 0, p0 + kc == k, 0);
            }
        }
        return;
    }
    if (k > job->kc && job->c_acc == NULL) {
        gemm_rect_multipass(job, ap, part, r0, r1, c0, c1);
        return;
    }
    const int stream_c =
        !job->merge &&
        (double)job->m * (double)n * (double)sizeof(uint16_t) >=
            (double)STREAM_C_BYTES;
    const size_t kcmax = job->kc;
    const size_t ncmax = job->nc;
    const size_t kcmax_pad = pad_even(kcmax);
    const size_t share_cols =
        share != 0
            ? ((ncmax + share - 1) / share + SQUARE - 1) / SQUARE * SQUARE
            : 0;
    uint16_t *panel = share != 0 ? job->shared_panel : ap + kcmax_pad * SQUARE;
    uint16_t *apass = job->a_pass_base != NULL
                          ? job->a_pass_base + job->a_pass_stride * part
                          : NULL;
    for (size_t p0 = 0; p0 < k; p0 += kcmax) {
        const size_t kc = k - p0 < kcmax ? k - p0 : kcmax;
        const size_t kc_pad = pad_even(kc);
        if (apass != NULL) {
            for (size_t i0 = r0; i0 < r1; i0 += SQUARE) {
                const uint32_t rows =
                    (uint32_t)(r1 - i0 < SQUARE ? r1 - i0 : SQUARE);
                if (ahead) {
                    pack_a_ahead(job->a + i0 * k, k, rows, p0, kc, SQUARE,
                                 apass + (i0 - r0) * kc_pad);
                } else if (job->fast_pack_a) {
                    pack_a_block(job->a + i0 * k, k, rows, p0, kc,
                                 apass + (i0 - r0) * kc_pad);
                } else {
                    pack_a(job->a + i0 * k, k, rows, p0, kc, SQUARE,
                           apass + (i0 - r0) * kc_pad);
                }
            }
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
                           panel + lo * kc_pad);
                }
                bm_sme_barrier_wait(&job->bar);
            }
            gemm_strip(job, ap, r0, r1, p0, kc, jc, nc, panel, apass,
                       job->c_acc, n, 0, jc, stream_c && p0 + kc == k, ahead);
            if (share != 0) {
                bm_sme_barrier_wait(&job->bar);
            }
        }
    }
}

static size_t gemm_strips(const bfgemm_job *job)
{
    if (job->nc0 != 0) {
        return 1 + (job->n - job->nc0 + job->nc - 1) / job->nc;
    }
    return (job->n + job->nc - 1) / job->nc;
}

static void gemm_panel_at(const bfgemm_job *job, size_t t, size_t strips,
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

static inline int try_claim_a(_Atomic uint8_t *a_state, size_t b)
{
    uint8_t zero = 0;
    return atomic_load_explicit(&a_state[b], memory_order_relaxed) == 0 &&
           atomic_compare_exchange_strong_explicit(
               &a_state[b], &zero, 1, memory_order_relaxed,
               memory_order_relaxed);
}

static inline int b0_done(const bfgemm_job *job)
{
    return atomic_load_explicit(&job->b0_done_cnt, memory_order_acquire) >=
           job->packers;
}

static inline void panel0_slice(size_t nc, uint32_t p, uint32_t total,
                                size_t *lo_out, size_t *hi_out)
{
    const size_t nblks = (nc + SQUARE - 1) / SQUARE;
    size_t lo = ((size_t)p * nblks / total) * SQUARE;
    size_t hi = ((size_t)(p + 1) * nblks / total) * SQUARE;
    if (lo > nc) {
        lo = nc;
    }
    if (hi > nc) {
        hi = nc;
    }
    *lo_out = lo;
    *hi_out = hi;
}

static void pack_a_rows(const bfgemm_job *job, size_t r0, size_t r1, size_t p0,
                        size_t kc, uint16_t *apass, int wide_ahead)
{
    const size_t k = job->k;
    const size_t kc_pad = pad_even(kc);
    for (size_t i0 = r0; i0 < r1; i0 += SQUARE) {
        const uint32_t rows =
            (uint32_t)(r1 - i0 < SQUARE ? r1 - i0 : SQUARE);
        if (wide_ahead) {
            pack_a_ahead(job->a + i0 * k, k, rows, p0, kc, SQUARE,
                         apass + (i0 - r0) * kc_pad);
        } else if (job->fast_pack_a) {
            pack_a_block(job->a + i0 * k, k, rows, p0, kc,
                         apass + (i0 - r0) * kc_pad);
        } else {
            pack_a(job->a + i0 * k, k, rows, p0, kc, SQUARE,
                   apass + (i0 - r0) * kc_pad);
        }
    }
}

static inline void pack_a_neon_claim(bfgemm_job *job, size_t b,
                                     uint16_t *sapass)
{
    if (!try_claim_a(job->a_state, b)) {
        return;
    }
    const size_t i0 = b * SQUARE;
    const uint32_t rows =
        (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
    const size_t k_pad = pad_even(job->k);
    pack_a_neon_block(job->a + i0 * job->k, job->k, rows, 0, job->k,
                      sapass + b * SQUARE * k_pad);
    atomic_store_explicit(&job->a_state[b], 2, memory_order_release);
}

static inline void pack_a_sme_claim(bfgemm_job *job, size_t b, uint16_t *sapass)
{
    if (!try_claim_a(job->a_state, b)) {
        return;
    }
    const size_t i0 = b * SQUARE;
    const uint32_t rows =
        (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
    const size_t k_pad = pad_even(job->k);
    if (job->fast_pack_a) {
        pack_a_block(job->a + i0 * job->k, job->k, rows, 0, job->k,
                     sapass + b * SQUARE * k_pad);
    } else {
        pack_a(job->a + i0 * job->k, job->k, rows, 0, job->k, SQUARE,
               sapass + b * SQUARE * k_pad);
    }
    atomic_store_explicit(&job->a_state[b], 2, memory_order_release);
}

static inline void wait_ge_size(_Atomic size_t *addr, size_t want)
{
    while (atomic_load_explicit(addr, memory_order_acquire) < want) {
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
        __asm__ volatile("yield");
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
        __asm__ volatile("yield");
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

// Single-pass two-engine pack-ahead with two-ended dynamic row-block claiming.
static void gemm_panels_ahead_dyn(bfgemm_job *job, uint32_t part, size_t strips)
{
    const size_t n = job->n, k = job->k;
    const size_t k_pad = pad_even(k);
    const size_t panel_elems = job->panel_elems;
    uint16_t *sapass = job->a_pass_base;
    if (part == 2) {
        for (size_t t = 0; t < strips; t++) {
            if (t >= 2) {
                wait_ge_size(&job->part_done[0].v, t - 1);
                wait_ge_size(&job->part_done[1].v, t - 1);
            }
            size_t p0, pkc, jc, nc;
            gemm_panel_at(job, t, strips, &p0, &pkc, &jc, &nc);
            if (t == 0) {
                size_t lo, hi;
                panel0_slice(nc, 0, job->packers, &lo, &hi);
                if (lo < hi) {
                    pack_b(job->b + jc + lo, n, pkc, hi - lo, pkc * nc,
                           job->shared_panel + lo * k_pad);
                }
                atomic_fetch_add_explicit(&job->b0_done_cnt, 1,
                                          memory_order_release);
                atomic_store_explicit(&job->panel_ready, 1,
                                      memory_order_release);
            } else {
                pack_b(job->b + jc, n, pkc, nc, pkc * nc,
                       job->shared_panel + (t & 1) * panel_elems);
                atomic_store_explicit(&job->panel_ready, t + 1,
                                      memory_order_release);
            }
        }
        return;
    }
    if (part >= 3) {
        size_t p0, pkc, jc, nc;
        gemm_panel_at(job, 0, strips, &p0, &pkc, &jc, &nc);
        size_t lo, hi;
        panel0_slice(nc, part - 2, job->packers, &lo, &hi);
        if (lo < hi) {
            pack_b(job->b + jc + lo, n, pkc, hi - lo, pkc * nc,
                   job->shared_panel + lo * k_pad);
        }
        atomic_fetch_add_explicit(&job->b0_done_cnt, 1, memory_order_release);
        if (part == 3 && job->packers >= 3) {
            for (size_t idx = job->blocks; idx > 0; idx--) {
                pack_a_neon_claim(job, idx - 1, sapass);
            }
        } else if (part == 4) {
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
            pack_a_sme_claim(job, idx - 1, sapass);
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
        gemm_panel_at(job, t, strips, &p0, &pkc, &jc, &nc);
        const uint16_t *panel = job->shared_panel + (t & 1) * panel_elems;
        size_t b = 0;
        while (part == 0 ? claim_lo(&job->strip_claim[t], &b)
                         : claim_hi(&job->strip_claim[t], &b)) {
            const size_t i0 = b * SQUARE;
            const uint32_t rows =
                (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
            if (atomic_load_explicit(&job->a_state[b], memory_order_acquire) !=
                2) {
                if (try_claim_a(job->a_state, b)) {
                    if (job->fast_pack_a) {
                        pack_a_block(job->a + i0 * k, k, rows, 0, pkc,
                                     sapass + b * SQUARE * k_pad);
                    } else {
                        pack_a(job->a + i0 * k, k, rows, 0, pkc, SQUARE,
                               sapass + b * SQUARE * k_pad);
                    }
                    atomic_store_explicit(&job->a_state[b], 2,
                                          memory_order_release);
                } else {
                    while (atomic_load_explicit(&job->a_state[b],
                                                memory_order_acquire) != 2) {
                        __asm__ volatile("yield");
                    }
                }
            }
            square_panel(sapass + b * SQUARE * k_pad, panel, NULL, 0,
                         job->c + i0 * n + jc, n, rows, nc, pkc, 0, 1, 0);
        }
        atomic_store_explicit(&job->part_done[part].v, t + 1,
                              memory_order_release);
    }
}

// Lock-free two-slot ring buffer pack-ahead across row-cut parts.
static void gemm_panels_ahead(bfgemm_job *job, uint16_t *ap, uint32_t part,
                              int packer, size_t r0, size_t r1, int wide_ahead)
{
    const size_t n = job->n, k = job->k;
    const size_t strips = gemm_strips(job);
    const size_t panels = ((k + job->kc - 1) / job->kc) * strips;
    const size_t panel_elems = job->panel_elems;
    if (job->parts == 2 && job->k <= job->kc && job->a_pass_base != NULL &&
        strips <= MAX_DYN_STRIPS && job->blocks <= MAX_DYN_BLOCKS) {
        gemm_panels_ahead_dyn(job, part, strips);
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
            gemm_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
            pack_b(job->b + p0 * n + jc, n, kc, nc, kc * nc,
                   job->shared_panel + (t & 1) * panel_elems);
            atomic_store_explicit(&job->panel_ready, t + 1,
                                  memory_order_release);
        }
        return;
    }
    uint16_t *apass = job->a_pass_base != NULL
                          ? job->a_pass_base + job->a_pass_stride * part
                          : NULL;
    const size_t q = job->blocks / job->parts;
    const size_t rem = job->blocks - q * job->parts;
    const int bal = (rem == 1 && strips >= 2);
    size_t rem_i0 = 0;
    uint32_t rem_rows = 0;
    if (bal) {
        r0 = (size_t)part * q * SQUARE;
        r1 = (size_t)(part + 1) * q * SQUARE;
        rem_i0 = (job->blocks - 1) * SQUARE;
        rem_rows = (uint32_t)(job->m - rem_i0);
    }
    size_t packed = SIZE_MAX;
    for (size_t t = 0; t < panels; t++) {
        size_t p0, kc, jc, nc;
        gemm_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
        const size_t kc_pad = pad_even(kc);
        if (apass != NULL && packed != p0) {
            pack_a_rows(job, r0, r1, p0, kc, apass, wide_ahead);
            if (bal && part < strips) {
                if (wide_ahead) {
                    pack_a_ahead(job->a + rem_i0 * k, k, rem_rows, p0, kc,
                                 SQUARE, apass + (r1 - r0) * kc_pad);
                } else if (job->fast_pack_a) {
                    pack_a_block(job->a + rem_i0 * k, k, rem_rows, p0, kc,
                                 apass + (r1 - r0) * kc_pad);
                } else {
                    pack_a(job->a + rem_i0 * k, k, rem_rows, p0, kc, SQUARE,
                           apass + (r1 - r0) * kc_pad);
                }
            }
            packed = p0;
        }
        while (atomic_load_explicit(&job->panel_ready, memory_order_acquire) <=
               t) {
            __asm__ volatile("yield");
        }
        const uint16_t *panel = job->shared_panel + (t & 1) * panel_elems;
        gemm_strip(job, ap, r0, r1, p0, kc, jc, nc, panel, apass, job->c_acc, n,
                   0, jc, 0, wide_ahead);
        if (bal && (t % strips) % job->parts == part) {
            const uint16_t *rblk =
                apass != NULL ? apass + (r1 - r0) * kc_pad : ap;
            if (apass == NULL) {
                if (wide_ahead) {
                    pack_a_ahead(job->a + rem_i0 * k, k, rem_rows, p0, kc,
                                 SQUARE, ap);
                } else if (job->fast_pack_a) {
                    pack_a_block(job->a + rem_i0 * k, k, rem_rows, p0, kc, ap);
                } else {
                    pack_a(job->a + rem_i0 * k, k, rem_rows, p0, kc, SQUARE,
                           ap);
                }
            }
            float *cf = job->c_acc != NULL ? job->c_acc + rem_i0 * n + jc
                                           : NULL;
            square_panel(rblk, panel, cf, n, job->c + rem_i0 * n + jc, n,
                         rem_rows, nc, kc, p0 > 0, p0 + kc == k, 0);
        }
        atomic_store_explicit(&job->part_done[part].v, t + 1,
                              memory_order_release);
    }
}

static void pack_a_range_sme(const bfgemm_job *job, size_t b_start,
                             size_t b_end, size_t p0, size_t pkc,
                             uint16_t *dst)
{
    const size_t k = job->k;
    const size_t pkc_pad = pad_even(pkc);
    for (size_t b = b_start; b < b_end; b++) {
        const size_t i0 = b * SQUARE;
        const uint32_t rows =
            (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
        uint16_t *out = dst + (b - b_start) * SQUARE * pkc_pad;
        if (job->fast_pack_a) {
            pack_a_block(job->a + i0 * k, k, rows, p0, pkc, out);
        } else {
            pack_a(job->a + i0 * k, k, rows, p0, pkc, SQUARE, out);
        }
    }
}

static void pack_a_range_neon(const bfgemm_job *job, size_t b_start,
                              size_t b_end, size_t p0, size_t pkc,
                              uint16_t *dst)
{
    const size_t k = job->k;
    const size_t pkc_pad = pad_even(pkc);
    for (size_t b = b_start; b < b_end; b++) {
        const size_t i0 = b * SQUARE;
        const uint32_t rows =
            (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
        pack_a_neon_block(job->a + i0 * k, k, rows, p0, pkc,
                          dst + (b - b_start) * SQUARE * pkc_pad);
    }
}

static inline void tall_wait_b_strip(bfgemm_job *job, size_t st, uint32_t gen)
{
    while (atomic_load_explicit(&job->tall_b_ready[st], memory_order_acquire) <
           gen) {
        __asm__ volatile("yield");
    }
}

// Two-engine tall macro-block pipeline across outer column groups and k passes.
static void gemm_tall_ahead(bfgemm_job *job, uint32_t part)
{
    const size_t n = job->n, k = job->k;
    const size_t kc = job->kc;
    const size_t kc_pad = pad_even(kc);
    const size_t nc = job->nc;
    const size_t ng = job->tall_ng;
    const size_t npasses = (k + kc - 1) / kc;
    const size_t ngroups = (n + ng - 1) / ng;
    const size_t total_outer = npasses * ngroups;
    const size_t mb = job->tall_mb;
    const size_t total_mg = (job->blocks + mb - 1) / mb;
    const size_t slot_elems = job->tall_slot_elems;

    if (part >= 2) {
        const uint32_t h = part - 2;
        const size_t gn0 = n < ng ? n : ng;
        const size_t pkc0 = k < kc ? k : kc;
        const size_t pkc0_pad = pad_even(pkc0);
        const size_t nstrips0 = (gn0 + nc - 1) / nc;
        const size_t snc0 = gn0 < nc ? gn0 : nc;
        size_t lo, hi;
        panel0_slice(snc0, h, job->packers, &lo, &hi);
        if (lo < hi) {
            pack_b(job->b + lo, n, pkc0, hi - lo, pkc0 * snc0,
                   job->tall_b_pass + lo * pkc0_pad);
        }
        if (atomic_fetch_add_explicit(&job->b0_done_cnt, 1,
                                      memory_order_acq_rel) +
                1 ==
            job->packers) {
            atomic_store_explicit(&job->tall_b_ready[0], 1,
                                  memory_order_release);
        }
        for (size_t st = (h == 0 ? job->packers : h); st < nstrips0;
             st += job->packers) {
            const size_t l_jc = st * nc;
            const size_t snc = gn0 - l_jc < nc ? gn0 - l_jc : nc;
            pack_b(job->b + l_jc, n, pkc0, snc, pkc0 * snc,
                   job->tall_b_pass + l_jc * kc_pad);
            atomic_store_explicit(&job->tall_b_ready[st], 1,
                                  memory_order_release);
        }
        if (h > 0) {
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
                pack_a_range_neon(job, b0, b1, p0, pkc,
                                  job->tall_a_ring + slot * slot_elems);
                for (size_t st = 0; st < nstrips; st++) {
                    atomic_store_explicit(&job->tall_claim[slot][st],
                                          (uint64_t)cnt << 32,
                                          memory_order_relaxed);
                }
                atomic_store_explicit(&job->panel_ready, G + 1,
                                      memory_order_release);
                if (outer > 0 && g == 0) {
                    for (size_t st = 0; st < nstrips; st++) {
                        wait_ge_u32(&job->tall_b_done[0].s[st],
                                    (uint32_t)outer);
                        wait_ge_u32(&job->tall_b_done[1].s[st],
                                    (uint32_t)outer);
                        const size_t l_jc = st * nc;
                        const size_t snc = gn - l_jc < nc ? gn - l_jc : nc;
                        pack_b(job->b + p0 * n + jc_grp + l_jc, n, pkc, snc,
                               pkc * snc, job->tall_b_pass + l_jc * kc_pad);
                        atomic_store_explicit(&job->tall_b_ready[st],
                                              (uint32_t)(outer + 1),
                                              memory_order_release);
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
        const size_t pkc_pad = pad_even(pkc);
        const size_t nstrips = (gn + nc - 1) / nc;
        const int load_acc = pass > 0;
        const int store_bf16 = p0 + pkc == k;
        const uint32_t gen = (uint32_t)(outer + 1);
        const int last_outer = outer + 1 == total_outer;

        size_t g_start = 0;
        if (outer == 0) {
            const size_t cnt0 = job->blocks / total_mg;
            const size_t half = cnt0 / 2;
            const size_t my_lo = part == 0 ? 0 : half;
            const size_t my_hi = part == 0 ? half : cnt0;
            pack_a_range_sme(job, my_lo, my_hi, p0, pkc,
                             job->tall_a_ring + my_lo * SQUARE * pkc_pad);
            for (size_t st = 0; st < nstrips; st++) {
                tall_wait_b_strip(job, st, gen);
                const size_t l_jc = st * nc;
                const size_t snc = gn - l_jc < nc ? gn - l_jc : nc;
                const uint16_t *panel = job->tall_b_pass + l_jc * kc_pad;
                for (size_t b = my_lo; b < my_hi; b++) {
                    const size_t i0 = b * SQUARE;
                    const uint32_t rows =
                        (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
                    float *cf = job->c_acc != NULL
                                    ? job->c_acc + i0 * n + jc_grp + l_jc
                                    : NULL;
                    square_panel(job->tall_a_ring + b * SQUARE * pkc_pad, panel,
                                 cf, n, job->c + i0 * n + jc_grp + l_jc, n,
                                 rows, snc, pkc, load_acc, store_bf16, 0);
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
                __asm__ volatile("yield");
            }
            const size_t slot = G & 1;
            const size_t b0 = g * job->blocks / total_mg;
            const uint16_t *a_slot = job->tall_a_ring + slot * slot_elems;
            const int mark_b_done = !last_outer && g + 1 == total_mg;
            for (size_t st = 0; st < nstrips; st++) {
                if (g == 0) {
                    tall_wait_b_strip(job, st, gen);
                }
                const size_t l_jc = st * nc;
                const size_t snc = gn - l_jc < nc ? gn - l_jc : nc;
                const uint16_t *panel = job->tall_b_pass + l_jc * kc_pad;
                size_t lb = 0;
                while (part == 0 ? claim_lo(&job->tall_claim[slot][st], &lb)
                                 : claim_hi(&job->tall_claim[slot][st], &lb)) {
                    const size_t i0 = (b0 + lb) * SQUARE;
                    const uint32_t rows =
                        (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
                    float *cf = job->c_acc != NULL
                                    ? job->c_acc + i0 * n + jc_grp + l_jc
                                    : NULL;
                    square_panel(a_slot + lb * SQUARE * pkc_pad, panel, cf, n,
                                 job->c + i0 * n + jc_grp + l_jc, n, rows, snc,
                                 pkc, load_acc, store_bf16, 0);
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

// Two-engine column-cut B pack-ahead for shallow wide shapes (m in 17..255).
static void gemm_col_ahead(bfgemm_job *job, uint16_t *ap, uint32_t part)
{
    const size_t n = job->n, k = job->k;
    const size_t kc = job->kc, nc = job->nc;
    const size_t npasses = (k + kc - 1) / kc;
    const size_t panel_elems = job->panel_elems;
    const uint32_t hpe = job->packers / 2;
    const uint32_t eng = part < 2 ? part : (part - 2) / hpe;
    const size_t first = (size_t)eng * job->blocks / 2;
    const size_t last = (size_t)(eng + 1) * job->blocks / 2;
    const size_t c0 = first * WIDE_COLS;
    const size_t c1 = last * WIDE_COLS < n ? last * WIDE_COLS : n;
    if (c0 >= c1) {
        return;
    }
    const size_t span_c = c1 - c0;
    const size_t estrips = (span_c + nc - 1) / nc;
    const size_t total_t = npasses * estrips;
    uint16_t *ring = job->shared_panel + (size_t)eng * 2 * panel_elems;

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
            const size_t pkc_pad = pad_even(pkc);
            const size_t jc = c0 + st * nc;
            const size_t snc = c1 - jc < nc ? c1 - jc : nc;
            const size_t slot = t & 1;
            size_t lo, hi;
            panel0_slice(snc, slice, hpe, &lo, &hi);
            if (lo < hi) {
                pack_b(job->b + p0 * n + jc + lo, n, pkc, hi - lo, pkc * snc,
                       ring + slot * panel_elems + lo * pkc_pad);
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

    uint16_t *apass = job->a_pass_base != NULL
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
            __asm__ volatile("yield");
        }
        const uint16_t *panel = ring + slot * panel_elems;
        gemm_strip(job, ap, 0, job->m, p0, pkc, jc, snc, panel, apass,
                   job->c_acc, n, 0, jc, 0, 0);
        atomic_store_explicit(&job->part_done[eng].v, t + 1,
                              memory_order_release);
    }
}

static void gemm_blocks(bfgemm_job *job, uint16_t *ap, uint32_t part,
                        uint32_t share, size_t first, size_t last)
{
    const size_t span = job->split_rows ? job->m : job->n;
    const size_t align = job->split_rows ? SQUARE : WIDE_COLS;
    if (first >= last) {
        return;
    }
    const size_t lo = first * align;
    const size_t hi = last * align < span ? last * align : span;
    if (job->split_rows) {
        gemm_rect(job, ap, part, share, lo, hi, 0, job->n);
    } else {
        gemm_rect(job, ap, part, share, 0, job->m, lo, hi);
    }
}

static void gemm_chunk(bfgemm_job *job, uint16_t *ap, uint32_t part,
                       size_t chunk)
{
    const size_t span = job->split_rows ? job->m : job->n;
    const size_t align = job->split_rows ? SQUARE : WIDE_COLS;
    const size_t lo = chunk * job->chunk_blocks * align;
    if (lo >= span) {
        return;
    }
    const size_t room = span - lo;
    const size_t width = job->chunk_blocks * align;
    const size_t hi = lo + (room < width ? room : width);
    if (job->split_rows) {
        gemm_rect(job, ap, part, 0, lo, hi, 0, job->n);
    } else {
        gemm_rect(job, ap, part, 0, 0, job->m, lo, hi);
    }
}

static void bfgemm_part(void *ctx, uint32_t index)
{
    bfgemm_job *job = ctx;
    uint16_t *ap =
        index < job->parts ? job->packs + job->pack_elems * index : NULL;
    if (job->merge) {
        const size_t first = (size_t)index * job->blocks / job->parts;
        const size_t last = (size_t)(index + 1) * job->blocks / job->parts;
        if (job->packers != 0 && job->at_once == job->parts + job->packers) {
            if (job->tall_ahead) {
                gemm_tall_ahead(job, index);
                return;
            }
            if (job->col_ahead) {
                gemm_col_ahead(job, ap, index);
                return;
            }
            const int packer = index >= job->parts;
            const size_t r0 = first * SQUARE;
            const size_t r1 = last * SQUARE < job->m ? last * SQUARE : job->m;
            gemm_panels_ahead(job, ap, index, packer, r0, r1,
                              narrow_wide(job->m, job->n, job->k));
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
        gemm_blocks(job, ap, index, share, first, last);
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
            gemm_chunk(job, ap, index,
                       (size_t)owner * job->chunks_per_part + taken);
        }
    }
}

uint32_t bm_sme_bfgemm_default_threads(size_t m, size_t n, size_t k)
{
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    if (flops < 4.0e6) {
        return 1;
    }
    if (m > TILE && k > 32) {
        if (narrow_wide(m, n, k)) {
            return perf_core_count();
        }
        return 2;
    }
    return perf_core_count();
}

bm_status bm_sme_bfgemm(size_t m, size_t n, size_t k, const uint16_t *a,
                        const uint16_t *b, uint16_t *c, uint32_t threads)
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
    if (m > SIZE_MAX / sizeof(uint16_t) / n ||
        (k > 0 && (m > SIZE_MAX / sizeof(uint16_t) / k ||
                   k > SIZE_MAX / sizeof(uint16_t) / n))) {
        return BM_ERR_RANGE;
    }
    if (!bm_sme_bf16_present()) {
        return BM_ERR_UNSUPPORTED;
    }
    if (threads == 0) {
        threads = bm_sme_bfgemm_default_threads(m, n, k);
    }
    const int narrow = narrow_wide(m, n, k);
    const int merge = m > TILE && k > 32 && !narrow;
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    const double b_bytes = (double)n * (double)k * (double)sizeof(uint16_t);
    const size_t kcmax = narrow ? NARROW_KC
                         : b_bytes <= (double)BIG_B_BYTES ? KCMAX
                                                          : KCMAX_BIG;
    const int multi_panel_b =
        (double)n * (double)(kcmax < k ? kcmax : k) > (double)PANEL_ELEMS;

    size_t kc = kcmax;
    if (!narrow && k > kc) {
        const size_t deep = k < KC_DEEP ? k : KC_DEEP;
        const size_t passes = (k + deep - 1) / deep;
        kc = (k + passes - 1) / passes;
    }
    if (kc < k) {
        kc = pad_even(kc);
        if (kc > k) {
            kc = k;
        }
    } else {
        kc = k;
    }
    const int huge_multipass =
        m > TILE && !narrow && k > kc &&
        (double)m * (double)n > (double)C_ACC_MAX_FLOATS;

    int split_rows = m > TILE && m >= n;
    if (!split_rows && merge && !huge_multipass && m >= WIDE_ROW_SPLIT_MIN_M &&
        n >= AHEAD_MIN_COLS && flops >= AHEAD_MIN_FLOPS && multi_panel_b) {
        const size_t rblocks = (m + SQUARE - 1) / SQUARE;
        const uint32_t rparts = threads < rblocks ? threads : (uint32_t)rblocks;
        const size_t rtail =
            m - (size_t)(rparts - 1) * rblocks / rparts * SQUARE;
        const size_t rper = (rblocks + rparts - 1) / rparts;
        if (rparts > 1 && rtail > TILE &&
            ((rparts < BM_SME_MAX_THREADS && rper <= AHEAD_BLOCKS) ||
             rper > AHEAD_BLOCKS)) {
            split_rows = 1;
        }
    }

    bfgemm_job job = {
        .m = m,
        .n = n,
        .k = k,
        .a = a,
        .b = b,
        .c = c,
        .split_rows = split_rows,
    };
    const size_t span = job.split_rows ? m : n;
    const size_t align = job.split_rows ? SQUARE : WIDE_COLS;
    const size_t blocks = (span + align - 1) / align;
    job.parts = threads < blocks ? threads : (uint32_t)blocks;
    job.blocks = blocks;
    job.chunks_per_part = job.parts == 1 ? 1 : CHUNKS_PER_PART;
    const size_t chunks = (size_t)job.parts * job.chunks_per_part;
    for (uint32_t i = 0; i < BM_SME_MAX_THREADS; i++) {
        atomic_init(&job.claimed[i], 0);
    }
    job.merge = merge;
    job.kc = kc;
    job.nc = n < NC ? n : NC;
    job.fast_pack_a =
        job.kc > KCMAX ||
        (double)m * (double)k * (double)sizeof(uint16_t) >=
            (double)FAST_PACK_A_MIN_BYTES;

    const size_t tail_rows =
        m - (size_t)(job.parts - 1) * blocks / job.parts * SQUARE;
    const size_t blocks_a_part = (blocks + job.parts - 1) / job.parts;
    const int dyn_wide_l2 =
        job.parts == 2 && job.k <= job.kc && m < n &&
        blocks_a_part <= AHEAD_WIDE_BLOCKS &&
        (double)m * (double)job.kc * (double)sizeof(uint16_t) <=
            (double)FAST_PACK_A_MIN_BYTES;
    job.packers = !huge_multipass && job.merge && job.split_rows &&
                          job.parts > 1 && job.parts < BM_SME_MAX_THREADS &&
                          tail_rows > TILE && n >= AHEAD_MIN_COLS &&
                          (blocks_a_part <= AHEAD_BLOCKS || dyn_wide_l2) &&
                          flops >= AHEAD_MIN_FLOPS && multi_panel_b
                      ? 1
                      : 0;

    if (job.merge) {
        const double budget = b_bytes <= (double)BIG_B_BYTES
                                  ? (double)PANEL_ELEMS
                                  : (double)BIG_PANEL_ELEMS;
        const double flat = (double)(kcmax < k ? kcmax : k);
        size_t strips = (size_t)(((double)n * flat + budget - 1.0) / budget);
        const size_t deep =
            (size_t)(((double)n * (double)job.kc +
                      (double)BIG_PANEL_ELEMS - 1.0) /
                     (double)BIG_PANEL_ELEMS);
        if (deep > strips) {
            strips = deep;
        }
        if (strips < 1) {
            strips = 1;
        }
        if (job.packers != 0) {
            strips *= 2;
        }
        job.nc = (n + strips - 1) / strips;
        if (job.nc < n) {
            job.nc = (job.nc + SQUARE - 1) / SQUARE * SQUARE;
            if (job.nc > n) {
                job.nc = n;
            }
        }
        if (job.nc < SQUARE) {
            job.nc = n < SQUARE ? n : SQUARE;
        }
        if (job.packers != 0 && job.parts == 2 && job.k <= job.kc &&
            b_bytes <= (double)BIG_B_BYTES && strips >= 6 && job.nc >= 224 &&
            n > RAMP0_COLS) {
            const size_t rem_strips = strips - 1;
            const size_t rem_n = n - RAMP0_COLS;
            size_t nc_rest = (rem_n + rem_strips - 1) / rem_strips;
            nc_rest = (nc_rest + SQUARE - 1) / SQUARE * SQUARE;
            if (nc_rest > rem_n) {
                nc_rest = rem_n;
            }
            if (nc_rest < SQUARE) {
                nc_rest = rem_n < SQUARE ? rem_n : SQUARE;
            }
            job.nc0 = RAMP0_COLS;
            job.nc = nc_rest;
        }
    }

    const size_t kc_pad = pad_even(job.kc);
    size_t tall_b_elems = 0;
    size_t tall_ring_elems = 0;
    const size_t b_pad_cols = (n + SQUARE - 1) / SQUARE * SQUARE;
    if (!huge_multipass && job.merge && job.split_rows && job.parts == 2 &&
        job.parts < BM_SME_MAX_THREADS && job.packers == 0 &&
        tail_rows > TILE && blocks_a_part > AHEAD_BLOCKS &&
        n >= AHEAD_MIN_COLS && multi_panel_b && flops >= AHEAD_MIN_FLOPS) {
        const size_t max_ng =
            (TALL_MAX_B_ELEMS / kc_pad) / SQUARE * SQUARE;
        size_t tall_ng = n;
        if (max_ng >= SQUARE && b_pad_cols > max_ng) {
            const size_t ngroups = (n + max_ng - 1) / max_ng;
            tall_ng =
                ((n + ngroups - 1) / ngroups + SQUARE - 1) / SQUARE * SQUARE;
            if (tall_ng > max_ng) {
                tall_ng = max_ng;
            }
            if (tall_ng > n) {
                tall_ng = n;
            }
        }
        const size_t tall_ng_pad = (tall_ng + SQUARE - 1) / SQUARE * SQUARE;
        const size_t tall_mb = TALL_MB;
        const int tall_multi_outer = job.k > job.kc || tall_ng < n;
        const size_t strip_budget =
            (tall_multi_outer && job.kc > KCMAX_BIG)
                ? (size_t)TALL_STRIP_DEEP_ELEMS
                : (size_t)TALL_STRIP_ELEMS;
        const size_t total_mg = (blocks + tall_mb - 1) / tall_mb;
        size_t tstrips =
            (size_t)(((double)tall_ng * (double)job.kc + (double)strip_budget -
                      1.0) /
                     (double)strip_budget);
        if (tstrips < 1) {
            tstrips = 1;
        }
        if (max_ng >= SQUARE && total_mg >= 2 &&
            (double)tall_ng_pad * (double)kc_pad <= (double)TALL_MAX_B_ELEMS &&
            tstrips <= TALL_MAX_STRIPS) {
            job.tall_ahead = 1;
            job.tall_ng = tall_ng;
            job.nc = (tall_ng + tstrips - 1) / tstrips;
            if (job.nc < tall_ng) {
                job.nc = (job.nc + SQUARE - 1) / SQUARE * SQUARE;
                if (job.nc > tall_ng) {
                    job.nc = tall_ng;
                }
            }
            if (job.nc < SQUARE) {
                job.nc = tall_ng < SQUARE ? tall_ng : SQUARE;
            }
            job.tall_mb = tall_mb;
            job.tall_slot_elems = job.tall_mb * SQUARE * kc_pad;
            tall_b_elems = tall_ng_pad * kc_pad;
            tall_ring_elems = 2 * job.tall_slot_elems;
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
    }

    if (!huge_multipass && job.merge && !job.split_rows && job.parts == 2 &&
        job.packers == 0 && m < WIDE_ROW_SPLIT_MIN_M && blocks >= 4 &&
        n >= COL_AHEAD_MIN_COLS && b_bytes >= (double)COL_AHEAD_MIN_B) {
        const uint32_t pcores = perf_core_count();
        const uint32_t room = BM_SME_MAX_THREADS > job.parts
                                  ? BM_SME_MAX_THREADS - job.parts
                                  : 0;
        const uint32_t hpe = (pcores >= 6 && room >= 4) ? 2u : 0u;
        if (hpe > 0) {
            const size_t half_cols = ((blocks + 1) / 2) * WIDE_COLS;
            const size_t eng_cols = half_cols < n ? half_cols : n;
            size_t estrips =
                (size_t)(((double)eng_cols * (double)job.kc +
                          (double)COL_AHEAD_STRIP_ELEMS - 1.0) /
                         (double)COL_AHEAD_STRIP_ELEMS);
            if (estrips < 2) {
                estrips = 2;
            }
            size_t col_nc = (eng_cols + estrips - 1) / estrips;
            col_nc = (col_nc + SQUARE - 1) / SQUARE * SQUARE;
            if (col_nc < 2 * SQUARE && eng_cols >= 2 * SQUARE) {
                col_nc = 2 * SQUARE;
            }
            if (col_nc > eng_cols) {
                col_nc = eng_cols;
            }
            if (col_nc < SQUARE) {
                col_nc = eng_cols < SQUARE ? eng_cols : SQUARE;
            }
            job.col_ahead = 1;
            job.nc = col_nc;
            job.packers = 2u * hpe;
        }
    }

    job.chunk_blocks =
        job.merge ? (blocks + job.parts - 1) / job.parts
                  : (blocks + chunks - 1) / chunks;
    const size_t wide_kc = k < KC_WIDE ? k : KC_WIDE;
    const size_t ap_kc_pad =
        m <= TILE ? pad_even(wide_kc) : kc_pad;
    job.pack_elems = ap_kc_pad * SQUARE;
    size_t panel_elems = 0;
    if (m > TILE) {
        const size_t cols = job.split_rows ? n : job.chunk_blocks * align;
        const size_t max_nc = job.nc0 > job.nc ? job.nc0 : job.nc;
        const size_t widest = cols < max_nc ? cols : max_nc;
        const size_t panel = (widest + SQUARE - 1) / SQUARE * SQUARE;
        panel_elems = kc_pad * panel;
        job.pack_elems += panel_elems;
    }
    job.panel_elems = panel_elems;

    size_t pass_elems = 0;
    const size_t nstrips = gemm_strips(&job);
    if (!huge_multipass && job.merge && !job.tall_ahead && nstrips > 1) {
        const size_t row_blocks =
            job.split_rows ? (blocks + job.parts - 1) / job.parts
                           : (m + SQUARE - 1) / SQUARE;
        const size_t ph = row_blocks * SQUARE * kc_pad;
        if (ph <= A_PASS_ELEMS) {
            pass_elems = ph;
        }
    }

    if (!job.tall_ahead && !job.col_ahead && job.packers == 1 &&
        job.parts == 2 && job.k <= job.kc && pass_elems != 0 &&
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
        m - (size_t)(job.parts - 1) * blocks / job.parts * SQUARE;
    const int share = !huge_multipass && job.merge && job.split_rows &&
                      job.parts > 1 && last_rows > TILE &&
                      panel_elems >= SHARE_ELEMS;
    const size_t shared_elems =
        job.tall_ahead
            ? 0
            : (job.col_ahead
                   ? panel_elems * 4
                   : (job.packers != 0 ? panel_elems * 2
                                       : (share ? panel_elems : 0)));
    const size_t apass_total = pass_elems * job.parts;
    const uint32_t live = job.parts + job.packers;
    const size_t normal_elems =
        job.pack_elems * job.parts + apass_total + shared_elems;
    const size_t tall_elems = tall_b_elems + tall_ring_elems;
    const size_t alloc_elems =
        tall_elems > normal_elems ? tall_elems : normal_elems;

    if (m > TILE && !narrow && k > job.kc) {
        if (!huge_multipass) {
            job.c_acc = malloc(m * n * sizeof(float));
            if (job.c_acc == NULL) {
                return BM_ERR_MEMORY;
            }
        } else {
            const size_t nc_alloc = job.nc > 0 ? job.nc : 1;
            size_t chunk_rows = (C_ACC_PART_FLOATS / nc_alloc) & ~(size_t)31u;
            if (chunk_rows < SQUARE) {
                chunk_rows = SQUARE;
            }
            if (chunk_rows > m) {
                chunk_rows = m;
            }
            job.c_acc_chunk_rows = chunk_rows;
            job.c_acc_part_floats = chunk_rows * nc_alloc;
            job.c_acc_parts =
                malloc(job.c_acc_part_floats * job.parts * sizeof(float));
            if (job.c_acc_parts == NULL) {
                return BM_ERR_MEMORY;
            }
        }
    }

    job.packs = malloc((alloc_elems + 1) * sizeof(uint16_t));
    if (job.packs == NULL) {
        free(job.c_acc);
        free(job.c_acc_parts);
        return BM_ERR_MEMORY;
    }
    job.tall_b_pass = job.tall_ahead ? job.packs : NULL;
    job.tall_a_ring = job.tall_ahead ? job.packs + tall_b_elems : NULL;
    job.a_pass_base =
        pass_elems != 0 ? job.packs + job.pack_elems * job.parts : NULL;
    job.a_pass_stride = pass_elems;
    job.shared_panel =
        shared_elems != 0
            ? job.packs + job.pack_elems * job.parts + apass_total
            : NULL;

    atomic_init(&job.panel_ready, 0);
    atomic_init(&job.b0_done_cnt, 0);
    for (uint32_t i = 0; i < TALL_MAX_STRIPS; i++) {
        atomic_init(&job.tall_b_ready[i], 0);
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
    bm_sme_barrier_init(&job.bar, live);
    bm_sme_pool_run_report(bfgemm_part, &job, live, &job.at_once);
    free(job.packs);
    free(job.c_acc);
    free(job.c_acc_parts);
    return BM_OK;
}
