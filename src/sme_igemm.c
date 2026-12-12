// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <arm_sme.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>

#include "sme_pool.h"

// One ZA32 tile holds 16 x 16 int32 sums at a 512-bit vector length.
// Signed 8-bit SMOPA (svmopa_za32_s8_m) consumes four consecutive int8 k-steps
// per 32-bit element and accumulates exact int32 sums into ZA32 tiles:
//   wide:   one A vector against four B vectors, 16 rows x 64 columns of C;
//   square: two A vectors against two B vectors, 32 x 32.
#define TILE 16u
#define WIDE_COLS 64u
#define SQUARE 32u

// k-steps per pass for the wide (m <= 16), narrow-B, and thin-m unpacked paths.
#define KC_WIDE 4096u
#define WIDE_STRIP_COLS 512u
#define NARROW_COLS 32u
#define NARROW_KC 4096u
#define NARROW_K_MAX 64u

#define THIN_UNPACKED_MAX_M 64u
#define THIN_UNPACKED_KC 1536u
#define THIN_A_MAX_BYTES (16u << 20)

// Prefetch lookahead in int8 elements (256 bytes = 2 cache lines).
#define PACK_AHEAD_BYTES 256u

// Panel and pass budgets in int8 elements (1 byte each).
#define KCMAX 4096u
#define KCMAX_BIG 8192u
#define KC_DEEP 16384u
#define NC 2048u
#define PANEL_BYTES (2u << 20)
#define BIG_PANEL_BYTES (8u << 20)
#define BIG_B_BYTES (32u << 20)
#define STREAM_C_BYTES (48u << 20)
#define A_PASS_BYTES (64u << 20)
#define FAST_PACK_A_MIN_BYTES (16u << 20)
#define SHARE_BYTES (256u << 10)

// Maximum whole-C int32 accumulator for multi-pass float32 output (k > kc).
// Shapes past this cap fall back to bounded per-part int32 strip buffers so
// intermediate k passes never cast to float32 and scratch stays bounded.
#define C_ACC_MAX_ELEMS 16777216u
#define C_ACC_PART_ELEMS 1048576u

#define CHUNKS_PER_PART 4u

// Pack-ahead and macro-block pipeline thresholds.
#define AHEAD_MIN_OPS 0.75e9
#define AHEAD_MIN_B_BYTES (512u << 10)
#define AHEAD_BLOCKS 64u
#define AHEAD_WIDE_BLOCKS 128u
#define AHEAD_MIN_COLS 768u
#define WIDE_ROW_SPLIT_MIN_M 128u

#define MAX_DYN_STRIPS 64u
#define MAX_DYN_BLOCKS 256u
#define MAX_BURST_HELPERS 3u
#define RAMP0_COLS 128u

#define TALL_MAX_B_BYTES (16u << 20)
#define TALL_STRIP_BYTES (2u << 20)
#define TALL_STRIP_DEEP_BYTES (4u << 20)
#define TALL_MAX_STRIPS 16u
#define TALL_MB 16u

#define COL_AHEAD_MIN_COLS 1024u
#define COL_AHEAD_MIN_B (2u << 20)
#define COL_AHEAD_STRIP_BYTES (1u << 20)

// Four 32-column blocks read one full 128-byte cache line per row of B.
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

typedef struct igemm_job {
    size_t m, n, k;
    const int8_t *a, *b;
    int32_t *c_i32;
    float *c_f32;
    int to_f32;
    // Exact int32 accumulator for multi-pass (k > kc). For bm_sme_igemm this
    // aliases c_i32; for bm_sme_igemm_f32 it is heap-allocated when
    // m * n <= C_ACC_MAX_ELEMS, else NULL and c_acc_parts is used instead.
    int32_t *c_acc;
    int32_t *c_acc_parts;
    size_t c_acc_part_elems;
    size_t c_acc_chunk_rows;
    uint32_t parts;
    int split_rows;
    int fast_pack_a;
    int tall_ahead;
    int col_ahead;
    int thin_unpacked;
    size_t thin_m_pad;
    size_t thin_chunk_cols;
    uint32_t thin_nchunks;
    int8_t *thin_ap_shared;
    _Alignas(128) _Atomic uint32_t thin_next_chunk;
    size_t tall_mb;
    size_t tall_ng;
    size_t tall_slot_bytes;
    int8_t *tall_a_ring;
    int8_t *tall_b_pass;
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
    int8_t *packs;
    size_t pack_bytes;
    int8_t *a_pass_base;
    size_t a_pass_stride;
    int merge;
    uint32_t at_once;
    int8_t *shared_panel;
    size_t panel_bytes;
    uint32_t packers;
    bm_sme_barrier bar;
    _Atomic size_t panel_ready;
    padded_atomic_size part_done[BM_SME_MAX_THREADS];
    _Atomic uint32_t b0_done_cnt;
    _Atomic uint8_t a_state[MAX_DYN_BLOCKS];
    _Atomic uint64_t strip_claim[MAX_DYN_STRIPS];
} igemm_job;

static int sysctl_int(const char *name)
{
    int value = 0;
    size_t size = sizeof value;
    if (sysctlbyname(name, &value, &size, NULL, 0) != 0) {
        return 0;
    }
    return value;
}

int bm_sme_i8_present(void)
{
    static _Atomic int known;
    int value = atomic_load_explicit(&known, memory_order_relaxed);
    if (value == 0) {
        int ok = bm_sme_present() &&
                 (sysctl_int("hw.optional.arm.SME_I8I32") == 1 ||
                  sysctl_int("hw.optional.arm.FEAT_SME_I8I32") == 1);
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

static inline size_t pad_quad(size_t k)
{
    return (k + 3u) & ~(size_t)3u;
}

// Packs rows [0, rows) of A's complete k-quads [p0, p0 + 4 * kq_full) into
// width 32-bit int8x4 quads per k-quad, zero-padding rows past rows.
__arm_locally_streaming __arm_new("za")
static void pack_a_quads(const int8_t *a, size_t lda, uint32_t rows, size_t p0,
                         size_t kq_full, uint32_t width, int8_t *out)
{
    const svbool_t all = svptrue_b32();
    for (uint32_t g = 0; g < width; g += TILE) {
        for (size_t q = 0; q < kq_full; q += TILE) {
            const svbool_t cols = svwhilelt_b32_u64(q, kq_full);
            for (uint32_t r = 0; r < TILE; r++) {
                const uint32_t row = g + r;
                if (row < rows) {
                    svld1_hor_za32(0, r, cols,
                                   a + (size_t)row * lda + p0 + 4 * q);
                } else {
                    svld1_hor_za32(0, r, svpfalse_b(), a);
                }
            }
            const size_t steps = kq_full - q < TILE ? kq_full - q : TILE;
            for (uint32_t c = 0; c < steps; c++) {
                svst1_ver_za32(0, c, all,
                               out + (q + c) * (4 * width) + 4 * g);
            }
        }
    }
}

static void pack_a_tail(const int8_t *a, size_t lda, uint32_t rows, size_t p0,
                        size_t kc, uint32_t width, int8_t *out)
{
    const size_t kq_full = kc / 4u;
    const size_t rem = kc & 3u;
    int8_t *tail = out + kq_full * (4u * width);
    for (uint32_t r = 0; r < rows; r++) {
        const int8_t *src = a + (size_t)r * lda + p0 + 4u * kq_full;
        tail[4u * r + 0] = src[0];
        tail[4u * r + 1] = rem > 1u ? src[1] : 0;
        tail[4u * r + 2] = rem > 2u ? src[2] : 0;
        tail[4u * r + 3] = 0;
    }
    if (rows < width) {
        memset(tail + 4u * rows, 0, 4u * (width - rows));
    }
}

static void pack_a(const int8_t *a, size_t lda, uint32_t rows, size_t p0,
                   size_t kc, uint32_t width, int8_t *out)
{
    if (kc >= 4u) {
        pack_a_quads(a, lda, rows, p0, kc / 4u, width, out);
    }
    if ((kc & 3u) != 0) {
        pack_a_tail(a, lda, rows, p0, kc, width, out);
    }
}

// Four-tile full-line transpose for 32 rows across a multiple of 32 k-quads
// (128 bytes = one full cache line per row).
__arm_locally_streaming __arm_new("za")
static void pack_a_32(const int8_t *a, size_t lda, size_t p0, size_t kq32,
                      int8_t *out)
{
    const svbool_t all = svptrue_b32();
    const int8_t *base = a + p0;
    for (size_t q = 0; q < kq32; q += SQUARE) {
        const int pf = 4 * q + PACK_AHEAD_BYTES < 4 * kq32;
        for (uint32_t r = 0; r < TILE; r++) {
            const int8_t *row = base + (size_t)r * lda + 4 * q;
            if (pf) {
                __builtin_prefetch(row + PACK_AHEAD_BYTES);
            }
            svld1_hor_za32(0, r, all, row);
            svld1_hor_za32(1, r, all, row + 4 * TILE);
        }
        for (uint32_t r = 0; r < TILE; r++) {
            const int8_t *row = base + (size_t)(r + TILE) * lda + 4 * q;
            if (pf) {
                __builtin_prefetch(row + PACK_AHEAD_BYTES);
            }
            svld1_hor_za32(2, r, all, row);
            svld1_hor_za32(3, r, all, row + 4 * TILE);
        }
        int8_t *dst0 = out + q * (4 * SQUARE);
        for (uint32_t c = 0; c < TILE; c++) {
            svst1_ver_za32(0, c, all, dst0 + c * (4 * SQUARE));
            svst1_ver_za32(2, c, all, dst0 + c * (4 * SQUARE) + 4 * TILE);
        }
        int8_t *dst1 = out + (q + TILE) * (4 * SQUARE);
        for (uint32_t c = 0; c < TILE; c++) {
            svst1_ver_za32(1, c, all, dst1 + c * (4 * SQUARE));
            svst1_ver_za32(3, c, all, dst1 + c * (4 * SQUARE) + 4 * TILE);
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void pack_a_ahead_quads(const int8_t *a, size_t lda, uint32_t rows,
                               size_t p0, size_t kq_full, uint32_t width,
                               int8_t *out)
{
    const svbool_t all = svptrue_b32();
    const size_t kc_full = 4 * kq_full;
    for (uint32_t g = 0; g < width; g += TILE) {
        for (size_t q = 0; q < kq_full; q += TILE) {
            const svbool_t cols = svwhilelt_b32_u64(q, kq_full);
            for (uint32_t r = 0; r < TILE; r++) {
                const uint32_t row = g + r;
                if (row < rows) {
                    const int8_t *src = a + (size_t)row * lda + p0 + 4 * q;
                    if (4 * q + PACK_AHEAD_BYTES < kc_full) {
                        __builtin_prefetch(src + PACK_AHEAD_BYTES);
                    }
                    svld1_hor_za32(0, r, cols, src);
                } else {
                    svld1_hor_za32(0, r, svpfalse_b(), a);
                }
            }
            const size_t steps = kq_full - q < TILE ? kq_full - q : TILE;
            for (uint32_t c = 0; c < steps; c++) {
                svst1_ver_za32(0, c, all,
                               out + (q + c) * (4 * width) + 4 * g);
            }
        }
    }
}

static void pack_a_ahead(const int8_t *a, size_t lda, uint32_t rows, size_t p0,
                         size_t kc, uint32_t width, int8_t *out)
{
    if (kc >= 4u) {
        pack_a_ahead_quads(a, lda, rows, p0, kc / 4u, width, out);
    }
    if ((kc & 3u) != 0) {
        pack_a_tail(a, lda, rows, p0, kc, width, out);
    }
}

static inline void pack_a_block(const int8_t *a, size_t lda, uint32_t rows,
                                size_t p0, size_t kc, int8_t *out)
{
    if (rows == SQUARE) {
        const size_t kq32 = (kc / 4u) & ~(size_t)(SQUARE - 1);
        if (kq32 > 0) {
            pack_a_32(a, lda, p0, kq32, out);
        }
        const size_t done = 4 * kq32;
        if (kc > done) {
            pack_a(a, lda, SQUARE, p0 + done, kc - done, SQUARE,
                   out + done * SQUARE);
        }
    } else {
        pack_a(a, lda, rows, p0, kc, SQUARE, out);
    }
}

// Normal-mode NEON 4x4 transpose of 32-bit int8x4 quads for helper threads so
// they never enter streaming mode or contend for the matrix engines.
static inline void neon_trn4x4_u32(uint32x4_t r0, uint32x4_t r1, uint32x4_t r2,
                                   uint32x4_t r3, int8_t *out, size_t g)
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
    vst1q_s8(out + 0 * (4 * SQUARE) + 4 * g, vreinterpretq_s8_u32(c0));
    vst1q_s8(out + 1 * (4 * SQUARE) + 4 * g, vreinterpretq_s8_u32(c1));
    vst1q_s8(out + 2 * (4 * SQUARE) + 4 * g, vreinterpretq_s8_u32(c2));
    vst1q_s8(out + 3 * (4 * SQUARE) + 4 * g, vreinterpretq_s8_u32(c3));
}

static inline uint32x4_t load_quads4(const int8_t *src)
{
    return vreinterpretq_u32_s8(vld1q_s8(src));
}

static void pack_a_neon_block(const int8_t *a, size_t lda, uint32_t rows,
                              size_t p0, size_t kc, int8_t *out)
{
    const int8_t *base = a + p0;
    const size_t kq_full = kc / 4u;
    size_t q = 0;
    if (rows == SQUARE) {
        for (; q + 16 <= kq_full; q += 16) {
            const int pf = 4 * q + PACK_AHEAD_BYTES < kc;
            int8_t *dst = out + q * (4 * SQUARE);
            for (uint32_t g = 0; g < SQUARE; g += 4) {
                const int8_t *s0 = base + (size_t)(g + 0) * lda + 4 * q;
                const int8_t *s1 = base + (size_t)(g + 1) * lda + 4 * q;
                const int8_t *s2 = base + (size_t)(g + 2) * lda + 4 * q;
                const int8_t *s3 = base + (size_t)(g + 3) * lda + 4 * q;
                if (pf) {
                    __builtin_prefetch(s0 + PACK_AHEAD_BYTES);
                    __builtin_prefetch(s1 + PACK_AHEAD_BYTES);
                    __builtin_prefetch(s2 + PACK_AHEAD_BYTES);
                    __builtin_prefetch(s3 + PACK_AHEAD_BYTES);
                }
                neon_trn4x4_u32(load_quads4(s0 + 0), load_quads4(s1 + 0),
                                load_quads4(s2 + 0), load_quads4(s3 + 0),
                                dst + 0 * (4 * SQUARE), g);
                neon_trn4x4_u32(load_quads4(s0 + 16), load_quads4(s1 + 16),
                                load_quads4(s2 + 16), load_quads4(s3 + 16),
                                dst + 4 * (4 * SQUARE), g);
                neon_trn4x4_u32(load_quads4(s0 + 32), load_quads4(s1 + 32),
                                load_quads4(s2 + 32), load_quads4(s3 + 32),
                                dst + 8 * (4 * SQUARE), g);
                neon_trn4x4_u32(load_quads4(s0 + 48), load_quads4(s1 + 48),
                                load_quads4(s2 + 48), load_quads4(s3 + 48),
                                dst + 12 * (4 * SQUARE), g);
            }
        }
        for (; q < kq_full; q++) {
            int8_t *dst = out + q * (4 * SQUARE);
            for (uint32_t r = 0; r < SQUARE; r++) {
                memcpy(dst + 4 * r, base + (size_t)r * lda + 4 * q, 4);
            }
        }
    } else {
        for (; q + 4 <= kq_full; q += 4) {
            uint32_t g = 0;
            for (; g + 4 <= rows; g += 4) {
                const int8_t *s0 = base + (size_t)(g + 0) * lda + 4 * q;
                const int8_t *s1 = base + (size_t)(g + 1) * lda + 4 * q;
                const int8_t *s2 = base + (size_t)(g + 2) * lda + 4 * q;
                const int8_t *s3 = base + (size_t)(g + 3) * lda + 4 * q;
                neon_trn4x4_u32(load_quads4(s0), load_quads4(s1),
                                load_quads4(s2), load_quads4(s3),
                                out + q * (4 * SQUARE), g);
            }
            for (size_t c = 0; c < 4; c++) {
                int8_t *dst = out + (q + c) * (4 * SQUARE);
                for (uint32_t r = g; r < rows; r++) {
                    memcpy(dst + 4 * r, base + (size_t)r * lda + 4 * (q + c),
                           4);
                }
                if (rows < SQUARE) {
                    memset(dst + 4 * rows, 0, 4 * (SQUARE - rows));
                }
            }
        }
        for (; q < kq_full; q++) {
            int8_t *dst = out + q * (4 * SQUARE);
            for (uint32_t r = 0; r < rows; r++) {
                memcpy(dst + 4 * r, base + (size_t)r * lda + 4 * q, 4);
            }
            if (rows < SQUARE) {
                memset(dst + 4 * rows, 0, 4 * (SQUARE - rows));
            }
        }
    }
    if ((kc & 3u) != 0) {
        pack_a_tail(a, lda, rows, p0, kc, SQUARE, out);
    }
}

// Interleaves 4 rows x 32 columns of B into 32 int8x4 quads (128 bytes).
static inline void pack_b_quad32_cached(int8_t *dst, const int8_t *r0,
                                        const int8_t *r1, const int8_t *r2,
                                        const int8_t *r3)
{
    const int8x16_t a0 = vld1q_s8(r0);
    const int8x16_t b0 = vld1q_s8(r1);
    const int8x16_t c0 = vld1q_s8(r2);
    const int8x16_t d0 = vld1q_s8(r3);
    const int16x8_t ab0 = vreinterpretq_s16_s8(vzip1q_s8(a0, b0));
    const int16x8_t ab1 = vreinterpretq_s16_s8(vzip2q_s8(a0, b0));
    const int16x8_t cd0 = vreinterpretq_s16_s8(vzip1q_s8(c0, d0));
    const int16x8_t cd1 = vreinterpretq_s16_s8(vzip2q_s8(c0, d0));
    vst1q_s8(dst + 0, vreinterpretq_s8_s16(vzip1q_s16(ab0, cd0)));
    vst1q_s8(dst + 16, vreinterpretq_s8_s16(vzip2q_s16(ab0, cd0)));
    vst1q_s8(dst + 32, vreinterpretq_s8_s16(vzip1q_s16(ab1, cd1)));
    vst1q_s8(dst + 48, vreinterpretq_s8_s16(vzip2q_s16(ab1, cd1)));

    const int8x16_t a1 = vld1q_s8(r0 + 16);
    const int8x16_t b1 = vld1q_s8(r1 + 16);
    const int8x16_t c1 = vld1q_s8(r2 + 16);
    const int8x16_t d1 = vld1q_s8(r3 + 16);
    const int16x8_t ab2 = vreinterpretq_s16_s8(vzip1q_s8(a1, b1));
    const int16x8_t ab3 = vreinterpretq_s16_s8(vzip2q_s8(a1, b1));
    const int16x8_t cd2 = vreinterpretq_s16_s8(vzip1q_s8(c1, d1));
    const int16x8_t cd3 = vreinterpretq_s16_s8(vzip2q_s8(c1, d1));
    vst1q_s8(dst + 64, vreinterpretq_s8_s16(vzip1q_s16(ab2, cd2)));
    vst1q_s8(dst + 80, vreinterpretq_s8_s16(vzip2q_s16(ab2, cd2)));
    vst1q_s8(dst + 96, vreinterpretq_s8_s16(vzip1q_s16(ab3, cd3)));
    vst1q_s8(dst + 112, vreinterpretq_s8_s16(vzip2q_s16(ab3, cd3)));
}

static inline void pack_b_quad32_nt(int8_t *dst, const int8_t *r0,
                                    const int8_t *r1, const int8_t *r2,
                                    const int8_t *r3)
{
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    pack_b_quad32_cached(dst, r0, r1, r2, r3);
    return;
#endif
#endif
    const int8x16_t a0 = vld1q_s8(r0);
    const int8x16_t b0 = vld1q_s8(r1);
    const int8x16_t c0 = vld1q_s8(r2);
    const int8x16_t d0 = vld1q_s8(r3);
    const int16x8_t ab0 = vreinterpretq_s16_s8(vzip1q_s8(a0, b0));
    const int16x8_t ab1 = vreinterpretq_s16_s8(vzip2q_s8(a0, b0));
    const int16x8_t cd0 = vreinterpretq_s16_s8(vzip1q_s8(c0, d0));
    const int16x8_t cd1 = vreinterpretq_s16_s8(vzip2q_s8(c0, d0));
    const int8x16_t z0 = vreinterpretq_s8_s16(vzip1q_s16(ab0, cd0));
    const int8x16_t z1 = vreinterpretq_s8_s16(vzip2q_s16(ab0, cd0));
    const int8x16_t z2 = vreinterpretq_s8_s16(vzip1q_s16(ab1, cd1));
    const int8x16_t z3 = vreinterpretq_s8_s16(vzip2q_s16(ab1, cd1));

    const int8x16_t a1 = vld1q_s8(r0 + 16);
    const int8x16_t b1 = vld1q_s8(r1 + 16);
    const int8x16_t c1 = vld1q_s8(r2 + 16);
    const int8x16_t d1 = vld1q_s8(r3 + 16);
    const int16x8_t ab2 = vreinterpretq_s16_s8(vzip1q_s8(a1, b1));
    const int16x8_t ab3 = vreinterpretq_s16_s8(vzip2q_s8(a1, b1));
    const int16x8_t cd2 = vreinterpretq_s16_s8(vzip1q_s8(c1, d1));
    const int16x8_t cd3 = vreinterpretq_s16_s8(vzip2q_s8(c1, d1));
    const int8x16_t z4 = vreinterpretq_s8_s16(vzip1q_s16(ab2, cd2));
    const int8x16_t z5 = vreinterpretq_s8_s16(vzip2q_s16(ab2, cd2));
    const int8x16_t z6 = vreinterpretq_s8_s16(vzip1q_s16(ab3, cd3));
    const int8x16_t z7 = vreinterpretq_s8_s16(vzip2q_s16(ab3, cd3));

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
// blocks where each k-quad holds 128 interleaved int8s [b(4q..4q+3, c)].
static void pack_b(const int8_t *b, size_t ldb, size_t kc, size_t cols,
                   size_t panel_bytes, int8_t *out)
{
    static const int8_t zero32[SQUARE] = {0};
    const size_t kq_full = kc / 4u;
    const size_t rem = kc & 3u;
    const size_t kc_pad = pad_quad(kc);
    const size_t groups = PACK_B_GROUP * SQUARE;
    if (panel_bytes >= BIG_PANEL_BYTES && cols % groups == 0 &&
        ldb % groups == 0 && ((uintptr_t)b & (groups - 1)) == 0) {
        for (size_t j0 = 0; j0 < cols; j0 += groups) {
            for (size_t q = 0; q < kq_full; q++) {
                const int8_t *s0 = b + (4 * q) * ldb + j0;
                const int8_t *s1 = s0 + ldb;
                const int8_t *s2 = s1 + ldb;
                const int8_t *s3 = s2 + ldb;
                int8_t *dst = out + j0 * kc_pad + q * (4 * SQUARE);
                for (unsigned g = 0; g < PACK_B_GROUP; g++) {
                    pack_b_quad32_nt(dst, s0, s1, s2, s3);
                    dst += kc_pad * SQUARE;
                    s0 += SQUARE;
                    s1 += SQUARE;
                    s2 += SQUARE;
                    s3 += SQUARE;
                }
            }
            if (rem != 0) {
                const int8_t *s0 = b + (4 * kq_full) * ldb + j0;
                const int8_t *s1 = rem > 1u ? s0 + ldb : NULL;
                const int8_t *s2 = rem > 2u ? s0 + 2 * ldb : NULL;
                int8_t *dst = out + j0 * kc_pad + kq_full * (4 * SQUARE);
                for (unsigned g = 0; g < PACK_B_GROUP; g++) {
                    pack_b_quad32_nt(dst, s0, s1 != NULL ? s1 : zero32,
                                     s2 != NULL ? s2 : zero32, zero32);
                    dst += kc_pad * SQUARE;
                    s0 += SQUARE;
                    if (s1 != NULL) {
                        s1 += SQUARE;
                    }
                    if (s2 != NULL) {
                        s2 += SQUARE;
                    }
                }
            }
        }
        return;
    }
    // Four 32-column blocks read one full 128-byte cache line per row of B.
    size_t j0 = 0;
    for (; j0 + groups <= cols; j0 += groups) {
        int8_t *d0 = out + j0 * kc_pad;
        int8_t *d1 = d0 + kc_pad * SQUARE;
        int8_t *d2 = d1 + kc_pad * SQUARE;
        int8_t *d3 = d2 + kc_pad * SQUARE;
        for (size_t q = 0; q < kq_full; q++) {
            const int8_t *s0 = b + (4 * q) * ldb + j0;
            const int8_t *s1 = s0 + ldb;
            const int8_t *s2 = s1 + ldb;
            const int8_t *s3 = s2 + ldb;
            const size_t off = q * (4 * SQUARE);
            pack_b_quad32_cached(d0 + off, s0 + 0 * SQUARE, s1 + 0 * SQUARE,
                                 s2 + 0 * SQUARE, s3 + 0 * SQUARE);
            pack_b_quad32_cached(d1 + off, s0 + 1 * SQUARE, s1 + 1 * SQUARE,
                                 s2 + 1 * SQUARE, s3 + 1 * SQUARE);
            pack_b_quad32_cached(d2 + off, s0 + 2 * SQUARE, s1 + 2 * SQUARE,
                                 s2 + 2 * SQUARE, s3 + 2 * SQUARE);
            pack_b_quad32_cached(d3 + off, s0 + 3 * SQUARE, s1 + 3 * SQUARE,
                                 s2 + 3 * SQUARE, s3 + 3 * SQUARE);
        }
        if (rem != 0) {
            const int8_t *s0 = b + (4 * kq_full) * ldb + j0;
            const int8_t *s1 = rem > 1u ? s0 + ldb : NULL;
            const int8_t *s2 = rem > 2u ? s0 + 2 * ldb : NULL;
            const size_t off = kq_full * (4 * SQUARE);
            pack_b_quad32_cached(d0 + off, s0 + 0 * SQUARE,
                                 s1 != NULL ? s1 + 0 * SQUARE : zero32,
                                 s2 != NULL ? s2 + 0 * SQUARE : zero32, zero32);
            pack_b_quad32_cached(d1 + off, s0 + 1 * SQUARE,
                                 s1 != NULL ? s1 + 1 * SQUARE : zero32,
                                 s2 != NULL ? s2 + 1 * SQUARE : zero32, zero32);
            pack_b_quad32_cached(d2 + off, s0 + 2 * SQUARE,
                                 s1 != NULL ? s1 + 2 * SQUARE : zero32,
                                 s2 != NULL ? s2 + 2 * SQUARE : zero32, zero32);
            pack_b_quad32_cached(d3 + off, s0 + 3 * SQUARE,
                                 s1 != NULL ? s1 + 3 * SQUARE : zero32,
                                 s2 != NULL ? s2 + 3 * SQUARE : zero32, zero32);
        }
    }
    for (; j0 + 2 * SQUARE <= cols; j0 += 2 * SQUARE) {
        int8_t *d0 = out + j0 * kc_pad;
        int8_t *d1 = d0 + kc_pad * SQUARE;
        for (size_t q = 0; q < kq_full; q++) {
            const int8_t *s0 = b + (4 * q) * ldb + j0;
            const int8_t *s1 = s0 + ldb;
            const int8_t *s2 = s1 + ldb;
            const int8_t *s3 = s2 + ldb;
            const size_t off = q * (4 * SQUARE);
            pack_b_quad32_cached(d0 + off, s0 + 0 * SQUARE, s1 + 0 * SQUARE,
                                 s2 + 0 * SQUARE, s3 + 0 * SQUARE);
            pack_b_quad32_cached(d1 + off, s0 + 1 * SQUARE, s1 + 1 * SQUARE,
                                 s2 + 1 * SQUARE, s3 + 1 * SQUARE);
        }
        if (rem != 0) {
            const int8_t *s0 = b + (4 * kq_full) * ldb + j0;
            const int8_t *s1 = rem > 1u ? s0 + ldb : NULL;
            const int8_t *s2 = rem > 2u ? s0 + 2 * ldb : NULL;
            const size_t off = kq_full * (4 * SQUARE);
            pack_b_quad32_cached(d0 + off, s0 + 0 * SQUARE,
                                 s1 != NULL ? s1 + 0 * SQUARE : zero32,
                                 s2 != NULL ? s2 + 0 * SQUARE : zero32, zero32);
            pack_b_quad32_cached(d1 + off, s0 + 1 * SQUARE,
                                 s1 != NULL ? s1 + 1 * SQUARE : zero32,
                                 s2 != NULL ? s2 + 1 * SQUARE : zero32, zero32);
        }
    }
    for (; j0 < cols; j0 += SQUARE) {
        const size_t width = cols - j0 < SQUARE ? cols - j0 : SQUARE;
        int8_t *dst = out + j0 * kc_pad;
        if (width == SQUARE) {
            for (size_t q = 0; q < kq_full; q++) {
                const int8_t *s0 = b + (4 * q) * ldb + j0;
                const int8_t *s1 = s0 + ldb;
                const int8_t *s2 = s1 + ldb;
                const int8_t *s3 = s2 + ldb;
                pack_b_quad32_cached(dst + q * (4 * SQUARE), s0, s1, s2, s3);
            }
            if (rem != 0) {
                const int8_t *s0 = b + (4 * kq_full) * ldb + j0;
                pack_b_quad32_cached(dst + kq_full * (4 * SQUARE), s0,
                                     rem > 1u ? s0 + ldb : zero32,
                                     rem > 2u ? s0 + 2 * ldb : zero32, zero32);
            }
        } else {
            int8_t tmp0[SQUARE] = {0};
            int8_t tmp1[SQUARE] = {0};
            int8_t tmp2[SQUARE] = {0};
            int8_t tmp3[SQUARE] = {0};
            for (size_t q = 0; q < kq_full; q++) {
                const int8_t *s0 = b + (4 * q) * ldb + j0;
                memcpy(tmp0, s0, width);
                memcpy(tmp1, s0 + ldb, width);
                memcpy(tmp2, s0 + 2 * ldb, width);
                memcpy(tmp3, s0 + 3 * ldb, width);
                pack_b_quad32_cached(dst + q * (4 * SQUARE), tmp0, tmp1, tmp2,
                                     tmp3);
            }
            if (rem != 0) {
                const int8_t *s0 = b + (4 * kq_full) * ldb + j0;
                memcpy(tmp0, s0, width);
                if (rem > 1u) {
                    memcpy(tmp1, s0 + ldb, width);
                } else {
                    memset(tmp1, 0, SQUARE);
                }
                if (rem > 2u) {
                    memcpy(tmp2, s0 + 2 * ldb, width);
                } else {
                    memset(tmp2, 0, SQUARE);
                }
                pack_b_quad32_cached(dst + kq_full * (4 * SQUARE), tmp0, tmp1,
                                     tmp2, zero32);
            }
        }
    }
}

#define WIDE_STEP(zn, zm0, zm1, zm2, zm3)                                      \
    do {                                                                       \
        svmopa_za32_s8_m(0, all8, all8, zn, zm0);                              \
        svmopa_za32_s8_m(1, all8, all8, zn, zm1);                              \
        svmopa_za32_s8_m(2, all8, all8, zn, zm2);                              \
        svmopa_za32_s8_m(3, all8, all8, zn, zm3);                              \
    } while (0)

// C[0..rows) x [0..64) (+)= Ap * B for kc steps, four tiles side by side.
// Reads four 64-byte rows of B in place and interleaves into 4 int8x4 vectors.
static inline __attribute__((always_inline)) void
wide_block(const int8_t *ap, const int8_t *b, size_t ldb, int32_t *c_i32,
           size_t ldc_i32, float *c_f32, size_t ldc_f32, uint32_t rows,
           size_t cols, size_t kc, int load_acc, int store_f32)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all8 = svptrue_b8();
    const svbool_t all32 = svptrue_b32();
    const svbool_t live8 = svwhilelt_b8_u64(0, cols);
    const svbool_t on0 = svwhilelt_b32_u64(0, cols);
    const svbool_t on1 = svwhilelt_b32_u64(TILE, cols);
    const svbool_t on2 = svwhilelt_b32_u64(2 * TILE, cols);
    const svbool_t on3 = svwhilelt_b32_u64(3 * TILE, cols);
    if (load_acc) {
        if (rows < TILE) {
            svzero_za();
        }
        for (uint32_t r = 0; r < rows; r++) {
            const int32_t *row = c_i32 + (size_t)r * ldc_i32;
            svld1_hor_za32(0, r, on0, row);
            svld1_hor_za32(1, r, on1, row + TILE);
            svld1_hor_za32(2, r, on2, row + 2 * TILE);
            svld1_hor_za32(3, r, on3, row + 3 * TILE);
        }
    } else {
        svzero_za();
    }
    const size_t kq_full = kc / 4u;
    for (size_t q = 0; q < kq_full; q++) {
        const svint8_t zn = svld1_s8(all8, ap + q * (4 * TILE));
        const int8_t *brow = b + (4 * q) * ldb;
        const svint8_t r0 = svld1_s8(live8, brow);
        const svint8_t r1 = svld1_s8(live8, brow + ldb);
        const svint8_t r2 = svld1_s8(live8, brow + 2 * ldb);
        const svint8_t r3 = svld1_s8(live8, brow + 3 * ldb);
        const svint16_t ab0 = svreinterpret_s16_s8(svzip1_s8(r0, r1));
        const svint16_t ab1 = svreinterpret_s16_s8(svzip2_s8(r0, r1));
        const svint16_t cd0 = svreinterpret_s16_s8(svzip1_s8(r2, r3));
        const svint16_t cd1 = svreinterpret_s16_s8(svzip2_s8(r2, r3));
        WIDE_STEP(zn, svreinterpret_s8_s16(svzip1_s16(ab0, cd0)),
                  svreinterpret_s8_s16(svzip2_s16(ab0, cd0)),
                  svreinterpret_s8_s16(svzip1_s16(ab1, cd1)),
                  svreinterpret_s8_s16(svzip2_s16(ab1, cd1)));
    }
    const size_t rem = kc & 3u;
    if (rem != 0) {
        const svint8_t zn = svld1_s8(all8, ap + kq_full * (4 * TILE));
        const svint8_t z = svdup_s8(0);
        const int8_t *brow = b + (4 * kq_full) * ldb;
        const svint8_t r0 = svld1_s8(live8, brow);
        const svint8_t r1 = rem > 1u ? svld1_s8(live8, brow + ldb) : z;
        const svint8_t r2 = rem > 2u ? svld1_s8(live8, brow + 2 * ldb) : z;
        const svint16_t ab0 = svreinterpret_s16_s8(svzip1_s8(r0, r1));
        const svint16_t ab1 = svreinterpret_s16_s8(svzip2_s8(r0, r1));
        const svint16_t cd0 = svreinterpret_s16_s8(svzip1_s8(r2, z));
        const svint16_t cd1 = svreinterpret_s16_s8(svzip2_s8(r2, z));
        WIDE_STEP(zn, svreinterpret_s8_s16(svzip1_s16(ab0, cd0)),
                  svreinterpret_s8_s16(svzip2_s16(ab0, cd0)),
                  svreinterpret_s8_s16(svzip1_s16(ab1, cd1)),
                  svreinterpret_s8_s16(svzip2_s16(ab1, cd1)));
    }
    if (store_f32) {
        const svint32_t none = svundef_s32();
        for (uint32_t r = 0; r < rows; r++) {
            float *row = c_f32 + (size_t)r * ldc_f32;
            const svfloat32_t f0 =
                svcvt_f32_s32_x(all32, svread_hor_za32_s32_m(none, all32, 0, r));
            const svfloat32_t f1 =
                svcvt_f32_s32_x(all32, svread_hor_za32_s32_m(none, all32, 1, r));
            const svfloat32_t f2 =
                svcvt_f32_s32_x(all32, svread_hor_za32_s32_m(none, all32, 2, r));
            const svfloat32_t f3 =
                svcvt_f32_s32_x(all32, svread_hor_za32_s32_m(none, all32, 3, r));
            svst1_f32(on0, row, f0);
            svst1_f32(on1, row + TILE, f1);
            svst1_f32(on2, row + 2 * TILE, f2);
            svst1_f32(on3, row + 3 * TILE, f3);
        }
    } else {
        for (uint32_t r = 0; r < rows; r++) {
            int32_t *row = c_i32 + (size_t)r * ldc_i32;
            svst1_hor_za32(0, r, on0, row);
            svst1_hor_za32(1, r, on1, row + TILE);
            svst1_hor_za32(2, r, on2, row + 2 * TILE);
            svst1_hor_za32(3, r, on3, row + 3 * TILE);
        }
    }
}

#define SQUARE_STEP(zn0, zn1, zm0, zm1)                                        \
    do {                                                                       \
        svmopa_za32_s8_m(0, all8, all8, zn0, zm0);                             \
        svmopa_za32_s8_m(1, all8, all8, zn0, zm1);                             \
        svmopa_za32_s8_m(2, all8, all8, zn1, zm0);                             \
        svmopa_za32_s8_m(3, all8, all8, zn1, zm1);                             \
    } while (0)

#define SQUARE_PAIR(zn, zm)                                                    \
    do {                                                                       \
        SQUARE_STEP(svget4(zn, 0), svget4(zn, 1), svget4(zm, 0),               \
                    svget4(zm, 1));                                            \
        SQUARE_STEP(svget4(zn, 2), svget4(zn, 3), svget4(zm, 2),               \
                    svget4(zm, 3));                                            \
    } while (0)

// C[0..rows) x [0..32) (+)= Ap * Bp for kq k-quads in a 2 x 2 ZA32 square.
// Accumulates strictly in int32: intermediate passes load/store c_i32, and
// bm_sme_igemm_f32 converts ZA32 directly to float32 once on the final pass.
static inline __attribute__((always_inline)) void
square_block(const int8_t *ap, const int8_t *bp, int32_t *c_i32, size_t ldc_i32,
             float *c_f32, size_t ldc_f32, uint32_t rows, size_t cols,
             size_t kq, int load_acc, int store_f32, int stream_c)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all8 = svptrue_b8();
    const svbool_t all32 = svptrue_b32();
    const svbool_t left = svwhilelt_b32_u64(0, cols);
    const svbool_t right = svwhilelt_b32_u64(TILE, cols);
    if (load_acc) {
        if (rows < SQUARE) {
            svzero_za();
        }
        const uint32_t top_rows = rows < TILE ? rows : TILE;
        const int32_t *row = c_i32;
        for (uint32_t r = 0; r < top_rows; r++) {
            svld1_hor_za32(0, r, left, row);
            svld1_hor_za32(1, r, right, row + TILE);
            row += ldc_i32;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svld1_hor_za32(2, r, left, row);
            svld1_hor_za32(3, r, right, row + TILE);
            row += ldc_i32;
        }
    } else {
        svzero_za();
    }
    const svcount_t full8 = svptrue_c8();
    size_t q = 0;
    if (kq >= 4) {
        svint8x4_t zn0 = svld1_s8_x4(full8, ap);
        svint8x4_t zm0 = svld1_s8_x4(full8, bp);
        for (; q + 6 <= kq; q += 4) {
            const svint8x4_t zn1 =
                svld1_s8_x4(full8, ap + (q + 2) * (4 * SQUARE));
            const svint8x4_t zm1 =
                svld1_s8_x4(full8, bp + (q + 2) * (4 * SQUARE));
            SQUARE_PAIR(zn0, zm0);
            zn0 = svld1_s8_x4(full8, ap + (q + 4) * (4 * SQUARE));
            zm0 = svld1_s8_x4(full8, bp + (q + 4) * (4 * SQUARE));
            SQUARE_PAIR(zn1, zm1);
        }
        SQUARE_PAIR(zn0, zm0);
        q += 2;
    }
    for (; q < kq; q++) {
        const svint8x2_t zn = svld1_s8_x2(full8, ap + q * (4 * SQUARE));
        const svint8x2_t zm = svld1_s8_x2(full8, bp + q * (4 * SQUARE));
        SQUARE_STEP(svget2(zn, 0), svget2(zn, 1), svget2(zm, 0), svget2(zm, 1));
    }
    const uint32_t top_rows = rows < TILE ? rows : TILE;
    if (store_f32) {
        const svint32_t none = svundef_s32();
        const svcount_t full32 = svptrue_c32();
        float *row = c_f32;
        if (cols >= SQUARE && rows == SQUARE && !stream_c) {
            for (uint32_t r = 0; r < TILE; r += 4) {
                const svfloat32_t a0 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 0, r + 0));
                const svfloat32_t b0 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 1, r + 0));
                const svfloat32_t a1 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 0, r + 1));
                const svfloat32_t b1 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 1, r + 1));
                const svfloat32_t a2 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 0, r + 2));
                const svfloat32_t b2 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 1, r + 2));
                const svfloat32_t a3 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 0, r + 3));
                const svfloat32_t b3 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 1, r + 3));
                svst1_f32_x2(full32, row + 0 * ldc_f32, svcreate2(a0, b0));
                svst1_f32_x2(full32, row + 1 * ldc_f32, svcreate2(a1, b1));
                svst1_f32_x2(full32, row + 2 * ldc_f32, svcreate2(a2, b2));
                svst1_f32_x2(full32, row + 3 * ldc_f32, svcreate2(a3, b3));
                row += 4 * ldc_f32;
            }
            for (uint32_t r = 0; r < TILE; r += 4) {
                const svfloat32_t a0 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 2, r + 0));
                const svfloat32_t b0 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 3, r + 0));
                const svfloat32_t a1 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 2, r + 1));
                const svfloat32_t b1 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 3, r + 1));
                const svfloat32_t a2 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 2, r + 2));
                const svfloat32_t b2 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 3, r + 2));
                const svfloat32_t a3 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 2, r + 3));
                const svfloat32_t b3 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 3, r + 3));
                svst1_f32_x2(full32, row + 0 * ldc_f32, svcreate2(a0, b0));
                svst1_f32_x2(full32, row + 1 * ldc_f32, svcreate2(a1, b1));
                svst1_f32_x2(full32, row + 2 * ldc_f32, svcreate2(a2, b2));
                svst1_f32_x2(full32, row + 3 * ldc_f32, svcreate2(a3, b3));
                row += 4 * ldc_f32;
            }
        } else if (stream_c && cols >= SQUARE) {
            for (uint32_t r = 0; r < top_rows; r++) {
                const svfloat32_t a0 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 0, r));
                const svfloat32_t b0 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 1, r));
                svstnt1_f32_x2(full32, row, svcreate2(a0, b0));
                row += ldc_f32;
            }
            for (uint32_t r = 0; r + TILE < rows; r++) {
                const svfloat32_t a0 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 2, r));
                const svfloat32_t b0 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 3, r));
                svstnt1_f32_x2(full32, row, svcreate2(a0, b0));
                row += ldc_f32;
            }
        } else {
            for (uint32_t r = 0; r < top_rows; r++) {
                const svfloat32_t a0 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 0, r));
                const svfloat32_t b0 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 1, r));
                svst1_f32(left, row, a0);
                svst1_f32(right, row + TILE, b0);
                row += ldc_f32;
            }
            for (uint32_t r = 0; r + TILE < rows; r++) {
                const svfloat32_t a0 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 2, r));
                const svfloat32_t b0 = svcvt_f32_s32_x(
                    all32, svread_hor_za32_s32_m(none, all32, 3, r));
                svst1_f32(left, row, a0);
                svst1_f32(right, row + TILE, b0);
                row += ldc_f32;
            }
        }
    } else if (stream_c && cols >= SQUARE) {
        const svint32_t none = svundef_s32();
        const svcount_t full32 = svptrue_c32();
        int32_t *row = c_i32;
        for (uint32_t r = 0; r < top_rows; r++) {
            svstnt1_s32_x2(
                full32, row,
                svcreate2(svread_hor_za32_s32_m(none, all32, 0, r),
                          svread_hor_za32_s32_m(none, all32, 1, r)));
            row += ldc_i32;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svstnt1_s32_x2(
                full32, row,
                svcreate2(svread_hor_za32_s32_m(none, all32, 2, r),
                          svread_hor_za32_s32_m(none, all32, 3, r)));
            row += ldc_i32;
        }
    } else {
        int32_t *row = c_i32;
        for (uint32_t r = 0; r < top_rows; r++) {
            svst1_hor_za32(0, r, left, row);
            svst1_hor_za32(1, r, right, row + TILE);
            row += ldc_i32;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svst1_hor_za32(2, r, left, row);
            svst1_hor_za32(3, r, right, row + TILE);
            row += ldc_i32;
        }
    }
}

// C[0..rows) x [0..32) (+)= Ap * B[0..kc, 0..32) reading B unpacked in place
// with 2x2 outer products and 4 svzip instructions per k-quad.
static inline __attribute__((always_inline)) void
square_unpacked_block(const int8_t *ap, const int8_t *b, size_t ldb,
                      int32_t *c_i32, size_t ldc_i32, float *c_f32,
                      size_t ldc_f32, uint32_t rows, size_t cols, size_t kc,
                      int load_acc, int store_f32, int pf)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all8 = svptrue_b8();
    const svbool_t all32 = svptrue_b32();
    const svcount_t full8 = svptrue_c8();
    const svbool_t live8 = svwhilelt_b8_u64(0, cols < SQUARE ? cols : SQUARE);
    const svbool_t left = svwhilelt_b32_u64(0, cols);
    const svbool_t right = svwhilelt_b32_u64(TILE, cols);
    if (load_acc) {
        if (rows < SQUARE) {
            svzero_za();
        }
        const uint32_t top = rows < TILE ? rows : TILE;
        const int32_t *row = c_i32;
        for (uint32_t r = 0; r < top; r++) {
            svld1_hor_za32(0, r, left, row);
            svld1_hor_za32(1, r, right, row + TILE);
            row += ldc_i32;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svld1_hor_za32(2, r, left, row);
            svld1_hor_za32(3, r, right, row + TILE);
            row += ldc_i32;
        }
    } else {
        svzero_za();
    }
    const size_t kq_full = kc / 4u;
    for (size_t q = 0; q < kq_full; q++) {
        const int8_t *brow = b + (4 * q) * ldb;
        if (pf && q + 4 < kq_full) {
            const int8_t *pfb = brow + 16 * ldb;
            __builtin_prefetch(pfb);
            __builtin_prefetch(pfb + ldb);
            __builtin_prefetch(pfb + 2 * ldb);
            __builtin_prefetch(pfb + 3 * ldb);
        }
        const svint8x2_t zn = svld1_s8_x2(full8, ap + q * (4 * SQUARE));
        const svint8_t r0 = svld1_s8(live8, brow);
        const svint8_t r1 = svld1_s8(live8, brow + ldb);
        const svint8_t r2 = svld1_s8(live8, brow + 2 * ldb);
        const svint8_t r3 = svld1_s8(live8, brow + 3 * ldb);
        const svint16_t ab0 = svreinterpret_s16_s8(svzip1_s8(r0, r1));
        const svint16_t cd0 = svreinterpret_s16_s8(svzip1_s8(r2, r3));
        const svint8_t zm0 = svreinterpret_s8_s16(svzip1_s16(ab0, cd0));
        const svint8_t zm1 = svreinterpret_s8_s16(svzip2_s16(ab0, cd0));
        SQUARE_STEP(svget2(zn, 0), svget2(zn, 1), zm0, zm1);
    }
    const size_t rem = kc & 3u;
    if (rem != 0) {
        const svint8x2_t zn = svld1_s8_x2(full8, ap + kq_full * (4 * SQUARE));
        const svint8_t z = svdup_s8(0);
        const int8_t *brow = b + (4 * kq_full) * ldb;
        const svint8_t r0 = svld1_s8(live8, brow);
        const svint8_t r1 = rem > 1u ? svld1_s8(live8, brow + ldb) : z;
        const svint8_t r2 = rem > 2u ? svld1_s8(live8, brow + 2 * ldb) : z;
        const svint16_t ab0 = svreinterpret_s16_s8(svzip1_s8(r0, r1));
        const svint16_t cd0 = svreinterpret_s16_s8(svzip1_s8(r2, z));
        const svint8_t zm0 = svreinterpret_s8_s16(svzip1_s16(ab0, cd0));
        const svint8_t zm1 = svreinterpret_s8_s16(svzip2_s16(ab0, cd0));
        SQUARE_STEP(svget2(zn, 0), svget2(zn, 1), zm0, zm1);
    }
    const uint32_t top = rows < TILE ? rows : TILE;
    if (store_f32) {
        const svint32_t none = svundef_s32();
        float *row = c_f32;
        for (uint32_t r = 0; r < top; r++) {
            const svfloat32_t a0 = svcvt_f32_s32_x(
                all32, svread_hor_za32_s32_m(none, all32, 0, r));
            const svfloat32_t b0 = svcvt_f32_s32_x(
                all32, svread_hor_za32_s32_m(none, all32, 1, r));
            svst1_f32(left, row, a0);
            svst1_f32(right, row + TILE, b0);
            row += ldc_f32;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            const svfloat32_t a0 = svcvt_f32_s32_x(
                all32, svread_hor_za32_s32_m(none, all32, 2, r));
            const svfloat32_t b0 = svcvt_f32_s32_x(
                all32, svread_hor_za32_s32_m(none, all32, 3, r));
            svst1_f32(left, row, a0);
            svst1_f32(right, row + TILE, b0);
            row += ldc_f32;
        }
    } else {
        int32_t *row = c_i32;
        for (uint32_t r = 0; r < top; r++) {
            svst1_hor_za32(0, r, left, row);
            svst1_hor_za32(1, r, right, row + TILE);
            row += ldc_i32;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svst1_hor_za32(2, r, left, row);
            svst1_hor_za32(3, r, right, row + TILE);
            row += ldc_i32;
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void thin_unpacked_strip(const int8_t *ap_all, size_t m,
                                const int8_t *b, size_t ldb, int32_t *c_i32,
                                size_t ldc_i32, float *c_f32, size_t ldc_f32,
                                size_t cols, size_t kc, int load_acc,
                                int store_f32)
{
    const size_t kc_pad = pad_quad(kc);
    const size_t full32 = (m / SQUARE) * SQUARE;
    const uint32_t tail = (uint32_t)(m - full32);
    if (tail == 0 || tail > TILE) {
        for (size_t j = 0; j < cols; j += SQUARE) {
            for (size_t i0 = 0; i0 < m; i0 += SQUARE) {
                const uint32_t rows =
                    (uint32_t)(m - i0 < SQUARE ? m - i0 : SQUARE);
                square_unpacked_block(
                    ap_all + i0 * kc_pad, b + j, ldb,
                    c_i32 != NULL ? c_i32 + i0 * ldc_i32 + j : NULL, ldc_i32,
                    c_f32 != NULL ? c_f32 + i0 * ldc_f32 + j : NULL, ldc_f32,
                    rows, cols - j, kc, load_acc, store_f32, i0 == 0);
            }
        }
        return;
    }
    for (size_t j = 0; j < cols; j += WIDE_COLS) {
        const size_t rem_cols = cols - j;
        for (size_t i0 = 0; i0 < full32; i0 += SQUARE) {
            square_unpacked_block(
                ap_all + i0 * kc_pad, b + j, ldb,
                c_i32 != NULL ? c_i32 + i0 * ldc_i32 + j : NULL, ldc_i32,
                c_f32 != NULL ? c_f32 + i0 * ldc_f32 + j : NULL, ldc_f32,
                SQUARE, rem_cols, kc, load_acc, store_f32, i0 == 0);
            if (rem_cols > SQUARE) {
                square_unpacked_block(
                    ap_all + i0 * kc_pad, b + j + SQUARE, ldb,
                    c_i32 != NULL ? c_i32 + i0 * ldc_i32 + j + SQUARE : NULL,
                    ldc_i32,
                    c_f32 != NULL ? c_f32 + i0 * ldc_f32 + j + SQUARE : NULL,
                    ldc_f32, SQUARE, rem_cols - SQUARE, kc, load_acc, store_f32,
                    i0 == 0);
            }
        }
        wide_block(ap_all + full32 * kc_pad, b + j, ldb,
                   c_i32 != NULL ? c_i32 + full32 * ldc_i32 + j : NULL, ldc_i32,
                   c_f32 != NULL ? c_f32 + full32 * ldc_f32 + j : NULL, ldc_f32,
                   tail, rem_cols, kc, load_acc, store_f32);
    }
}

static void thin_pack_a_pass(const int8_t *a, size_t m, size_t k, size_t p0,
                             size_t pkc, int8_t *dst)
{
    const size_t pkc_pad = pad_quad(pkc);
    const size_t full32 = (m / SQUARE) * SQUARE;
    const uint32_t tail = (uint32_t)(m - full32);
    for (size_t i0 = 0; i0 < full32; i0 += SQUARE) {
        pack_a(a + i0 * k, k, SQUARE, p0, pkc, SQUARE, dst + i0 * pkc_pad);
    }
    if (tail > TILE) {
        pack_a(a + full32 * k, k, tail, p0, pkc, SQUARE,
               dst + full32 * pkc_pad);
    } else if (tail > 0) {
        pack_a(a + full32 * k, k, tail, p0, pkc, TILE, dst + full32 * pkc_pad);
    }
}

// Rows of C for k <= 64 (at most 16 k-quads, fitting one ZA32 tile): transposes
// 16 rows of A once and reads B in place with no B packing.
__arm_locally_streaming __arm_new("za")
static void narrow_k_rows(const int8_t *a, size_t lda, const int8_t *b,
                          size_t ldb, int32_t *c_i32, float *c_f32, size_t ldc,
                          uint32_t rows, size_t cols, size_t k, int8_t *ap,
                          int store_f32)
{
    const svbool_t all = svptrue_b32();
    const size_t kq_full = k / 4u;
    const size_t rem = k & 3u;
    const svbool_t on = svwhilelt_b32_u64(0, kq_full);
    for (uint32_t i0 = 0; i0 < rows; i0 += TILE) {
        const uint32_t block = rows - i0 < TILE ? rows - i0 : TILE;
        if (kq_full > 0) {
            for (uint32_t r = 0; r < TILE; r++) {
                if (r < block) {
                    svld1_hor_za32(0, r, on, a + (size_t)(i0 + r) * lda);
                } else {
                    svld1_hor_za32(0, r, svpfalse_b(), a);
                }
            }
            for (size_t t = 0; t < kq_full; t++) {
                svst1_ver_za32(0, t, all, ap + t * (4 * TILE));
            }
        }
        if (rem != 0) {
            int8_t *tail = ap + kq_full * (4 * TILE);
            for (uint32_t r = 0; r < TILE; r++) {
                if (r < block) {
                    const int8_t *src =
                        a + (size_t)(i0 + r) * lda + 4u * kq_full;
                    tail[4u * r + 0] = src[0];
                    tail[4u * r + 1] = rem > 1u ? src[1] : 0;
                    tail[4u * r + 2] = rem > 2u ? src[2] : 0;
                    tail[4u * r + 3] = 0;
                } else {
                    tail[4u * r + 0] = 0;
                    tail[4u * r + 1] = 0;
                    tail[4u * r + 2] = 0;
                    tail[4u * r + 3] = 0;
                }
            }
        }
        for (size_t j = 0; j < cols; j += WIDE_COLS) {
            wide_block(ap, b + j, ldb,
                       c_i32 != NULL ? c_i32 + (size_t)i0 * ldc + j : NULL, ldc,
                       c_f32 != NULL ? c_f32 + (size_t)i0 * ldc + j : NULL, ldc,
                       block, cols - j, k, 0, store_f32);
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void wide_panel(const int8_t *ap, const int8_t *b, size_t ldb,
                       int32_t *c_i32, size_t ldc_i32, float *c_f32,
                       size_t ldc_f32, uint32_t rows, size_t cols, size_t kc,
                       int load_acc, int store_f32)
{
    for (size_t j = 0; j < cols; j += WIDE_COLS) {
        wide_block(ap, b + j, ldb, c_i32 != NULL ? c_i32 + j : NULL, ldc_i32,
                   c_f32 != NULL ? c_f32 + j : NULL, ldc_f32, rows, cols - j,
                   kc, load_acc, store_f32);
    }
}

__arm_locally_streaming __arm_new("za")
static void square_panel(const int8_t *ap, const int8_t *bp, int32_t *c_i32,
                         size_t ldc_i32, float *c_f32, size_t ldc_f32,
                         uint32_t rows, size_t cols, size_t kc, int load_acc,
                         int store_f32, int stream_c)
{
    const size_t kq = (kc + 3u) / 4u;
    const size_t kc_pad = 4u * kq;
    for (size_t j = 0; j < cols; j += SQUARE) {
        square_block(ap, bp + j * kc_pad, c_i32 != NULL ? c_i32 + j : NULL,
                     ldc_i32, c_f32 != NULL ? c_f32 + j : NULL, ldc_f32, rows,
                     cols - j, kq, load_acc, store_f32, stream_c);
    }
}

static int narrow_wide(size_t m, size_t n, size_t k)
{
    const double ops = 2.0 * (double)m * (double)n * (double)k;
    return m > TILE && k > NARROW_K_MAX && n <= NARROW_COLS && ops >= 5.0e8;
}

static inline int thin_unpacked_shape(size_t m, size_t n, size_t k)
{
    return m > TILE && m <= THIN_UNPACKED_MAX_M && k > NARROW_K_MAX &&
           n > NARROW_COLS;
}

static void gemm_thin_unpacked(igemm_job *job, int8_t *ap_local)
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
        if (k <= THIN_UNPACKED_KC) {
            const int8_t *ap = job->thin_ap_shared;
            if (ap == NULL) {
                thin_pack_a_pass(job->a, m, k, 0, k, ap_local);
                ap = ap_local;
            }
            thin_unpacked_strip(ap, m, job->b + c0, n,
                                job->c_i32 != NULL ? job->c_i32 + c0 : NULL, n,
                                job->c_f32 != NULL ? job->c_f32 + c0 : NULL, n,
                                c1 - c0, k, 0, job->to_f32);
        } else if (!job->to_f32) {
            size_t pass = 0;
            for (size_t p0 = 0; p0 < k; p0 += THIN_UNPACKED_KC, pass++) {
                const size_t pkc =
                    k - p0 < THIN_UNPACKED_KC ? k - p0 : THIN_UNPACKED_KC;
                const int8_t *ap;
                if (job->thin_ap_shared != NULL) {
                    ap = job->thin_ap_shared +
                         pass * THIN_UNPACKED_KC * m_pad;
                } else {
                    thin_pack_a_pass(job->a, m, k, p0, pkc, ap_local);
                    ap = ap_local;
                }
                thin_unpacked_strip(ap, m, job->b + p0 * n + c0, n,
                                    job->c_i32 + c0, n, NULL, 0, c1 - c0, pkc,
                                    p0 > 0, 0);
            }
        } else {
            // Exact int32 accumulation in a 16 KiB L1-resident stack tile across
            // all k passes, converting once to float32 on the final pass.
            int32_t c_buf[THIN_UNPACKED_MAX_M * WIDE_COLS];
            for (size_t jc = c0; jc < c1; jc += WIDE_COLS) {
                const size_t sc = c1 - jc < WIDE_COLS ? c1 - jc : WIDE_COLS;
                size_t pass = 0;
                for (size_t p0 = 0; p0 < k; p0 += THIN_UNPACKED_KC, pass++) {
                    const size_t pkc =
                        k - p0 < THIN_UNPACKED_KC ? k - p0 : THIN_UNPACKED_KC;
                    const int8_t *ap;
                    if (job->thin_ap_shared != NULL) {
                        ap = job->thin_ap_shared +
                             pass * THIN_UNPACKED_KC * m_pad;
                    } else {
                        thin_pack_a_pass(job->a, m, k, p0, pkc, ap_local);
                        ap = ap_local;
                    }
                    thin_unpacked_strip(ap, m, job->b + p0 * n + jc, n, c_buf,
                                        sc, job->c_f32 + jc, n, sc, pkc, p0 > 0,
                                        p0 + pkc == k);
                }
            }
        }
    }
}

static void gemm_strip(const igemm_job *job, int8_t *ap, size_t r0, size_t r1,
                       size_t p0, size_t kc, size_t jc, size_t nc,
                       const int8_t *panel, const int8_t *apass,
                       int32_t *c_i32_base, size_t ldc_i32, size_t c_i32_r0,
                       size_t c_i32_c0, int last, int wide_ahead)
{
    const size_t n = job->n, k = job->k;
    const size_t kc_pad = pad_quad(kc);
    const int load_acc = p0 > 0;
    const int store_f32 = job->to_f32 && p0 + kc == k;
    for (size_t i0 = r0; i0 < r1; i0 += SQUARE) {
        const uint32_t rows =
            (uint32_t)(r1 - i0 < SQUARE ? r1 - i0 : SQUARE);
        const int8_t *block =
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
        int32_t *ci = c_i32_base != NULL
                          ? c_i32_base + (i0 - c_i32_r0) * ldc_i32 + c_i32_c0
                          : NULL;
        float *cf = job->c_f32 != NULL ? job->c_f32 + i0 * n + jc : NULL;
        square_panel(block, panel, ci, ldc_i32, cf, n, rows, nc, kc, load_acc,
                     store_f32, last && p0 + kc == k);
    }
}

// Multi-pass fallback for huge m * n > C_ACC_MAX_ELEMS with float32 output when
// k > kc: keeps a bounded per-part int32 accumulator over [rb, rb_end) x
// [jc, jc + nc) so C accumulates exact int32 across all k passes before one
// final cast to float32.
static void gemm_rect_multipass(const igemm_job *job, int8_t *ap, uint32_t part,
                                size_t r0, size_t r1, size_t c0, size_t c1)
{
    const size_t n = job->n, k = job->k;
    const size_t kcmax = job->kc;
    const size_t ncmax = job->nc;
    const size_t kcmax_pad = pad_quad(kcmax);
    int8_t *panel = ap + kcmax_pad * SQUARE;
    int32_t *c_part = job->c_acc_parts + job->c_acc_part_elems * part;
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

static void gemm_rect(igemm_job *job, int8_t *ap, uint32_t part, uint32_t share,
                      size_t r0, size_t r1, size_t c0, size_t c1)
{
    const size_t n = job->n, k = job->k;
    if (r0 >= r1 || c0 >= c1) {
        return;
    }
    if (k <= NARROW_K_MAX && r1 - r0 > TILE) {
        narrow_k_rows(job->a + r0 * k, k, job->b + c0, n,
                      job->c_i32 != NULL ? job->c_i32 + r0 * n + c0 : NULL,
                      job->c_f32 != NULL ? job->c_f32 + r0 * n + c0 : NULL, n,
                      (uint32_t)(r1 - r0), c1 - c0, k, ap, job->to_f32);
        return;
    }
    if (r1 - r0 <= TILE) {
        const uint32_t rows = (uint32_t)(r1 - r0);
        if (k <= KC_WIDE) {
            pack_a(job->a + r0 * k, k, rows, 0, k, TILE, ap);
            wide_panel(ap, job->b + c0, n,
                       job->c_i32 != NULL ? job->c_i32 + r0 * n + c0 : NULL, n,
                       job->c_f32 != NULL ? job->c_f32 + r0 * n + c0 : NULL, n,
                       rows, c1 - c0, k, 0, job->to_f32);
            return;
        }
        if (!job->to_f32) {
            for (size_t p0 = 0; p0 < k; p0 += KC_WIDE) {
                const size_t kc = k - p0 < KC_WIDE ? k - p0 : KC_WIDE;
                pack_a(job->a + r0 * k, k, rows, p0, kc, TILE, ap);
                wide_panel(ap, job->b + p0 * n + c0, n,
                           job->c_i32 + r0 * n + c0, n, NULL, 0, rows, c1 - c0,
                           kc, p0 > 0, 0);
            }
            return;
        }
        int32_t c_buf[TILE * WIDE_STRIP_COLS];
        for (size_t jc = c0; jc < c1; jc += WIDE_STRIP_COLS) {
            const size_t nc =
                c1 - jc < WIDE_STRIP_COLS ? c1 - jc : WIDE_STRIP_COLS;
            for (size_t p0 = 0; p0 < k; p0 += KC_WIDE) {
                const size_t kc = k - p0 < KC_WIDE ? k - p0 : KC_WIDE;
                pack_a(job->a + r0 * k, k, rows, p0, kc, TILE, ap);
                wide_panel(ap, job->b + p0 * n + jc, n, c_buf, nc,
                           job->c_f32 + r0 * n + jc, n, rows, nc, kc, p0 > 0,
                           p0 + kc == k);
            }
        }
        return;
    }
    const int ahead = narrow_wide(job->m, n, k);
    if (ahead && c1 - c0 <= SQUARE) {
        const size_t kcmax = job->kc;
        const size_t kcmax_pad = pad_quad(kcmax);
        int8_t *panel = ap + kcmax_pad * SQUARE;
        if (k <= kcmax) {
            pack_b(job->b + c0, n, k, c1 - c0, k * (c1 - c0), panel);
            gemm_strip(job, ap, r0, r1, 0, k, c0, c1 - c0, panel, NULL,
                       job->c_i32, n, 0, c0, 0, 1);
            return;
        }
        const size_t nc = c1 - c0;
        if (!job->to_f32) {
            for (size_t p0 = 0; p0 < k; p0 += kcmax) {
                const size_t kc = k - p0 < kcmax ? k - p0 : kcmax;
                pack_b(job->b + p0 * n + c0, n, kc, nc, kc * nc, panel);
                gemm_strip(job, ap, r0, r1, p0, kc, c0, nc, panel, NULL,
                           job->c_i32, n, 0, c0, 0, 1);
            }
            return;
        }
        int32_t c_blk[SQUARE * SQUARE];
        for (size_t i0 = r0; i0 < r1; i0 += SQUARE) {
            const uint32_t rows =
                (uint32_t)(r1 - i0 < SQUARE ? r1 - i0 : SQUARE);
            for (size_t p0 = 0; p0 < k; p0 += kcmax) {
                const size_t kc = k - p0 < kcmax ? k - p0 : kcmax;
                pack_a_ahead(job->a + i0 * k, k, rows, p0, kc, SQUARE, ap);
                pack_b(job->b + p0 * n + c0, n, kc, nc, kc * nc, panel);
                square_panel(ap, panel, c_blk, SQUARE, job->c_f32 + i0 * n + c0,
                             n, rows, nc, kc, p0 > 0, p0 + kc == k, 0);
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
        (double)job->m * (double)n * (double)sizeof(int32_t) >=
            (double)STREAM_C_BYTES;
    const size_t kcmax = job->kc;
    const size_t ncmax = job->nc;
    const size_t kcmax_pad = pad_quad(kcmax);
    const size_t share_cols =
        share != 0
            ? ((ncmax + share - 1) / share + SQUARE - 1) / SQUARE * SQUARE
            : 0;
    int8_t *panel = share != 0 ? job->shared_panel : ap + kcmax_pad * SQUARE;
    int8_t *apass = job->a_pass_base != NULL
                        ? job->a_pass_base + job->a_pass_stride * part
                        : NULL;
    int32_t *ci_base = job->c_acc != NULL ? job->c_acc : job->c_i32;
    for (size_t p0 = 0; p0 < k; p0 += kcmax) {
        const size_t kc = k - p0 < kcmax ? k - p0 : kcmax;
        const size_t kc_pad = pad_quad(kc);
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
            gemm_strip(job, ap, r0, r1, p0, kc, jc, nc, panel, apass, ci_base,
                       n, 0, jc, stream_c && p0 + kc == k, ahead);
            if (share != 0) {
                bm_sme_barrier_wait(&job->bar);
            }
        }
    }
}

static size_t gemm_strips(const igemm_job *job)
{
    if (job->nc0 != 0) {
        return 1 + (job->n - job->nc0 + job->nc - 1) / job->nc;
    }
    return (job->n + job->nc - 1) / job->nc;
}

static void gemm_panel_at(const igemm_job *job, size_t t, size_t strips,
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

static inline int b0_done(const igemm_job *job)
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

static void pack_a_rows(const igemm_job *job, size_t r0, size_t r1, size_t p0,
                        size_t kc, int8_t *apass, int wide_ahead)
{
    const size_t k = job->k;
    const size_t kc_pad = pad_quad(kc);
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

static inline void pack_a_neon_claim(igemm_job *job, size_t b, int8_t *sapass)
{
    if (!try_claim_a(job->a_state, b)) {
        return;
    }
    const size_t i0 = b * SQUARE;
    const uint32_t rows =
        (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
    const size_t k_pad = pad_quad(job->k);
    pack_a_neon_block(job->a + i0 * job->k, job->k, rows, 0, job->k,
                      sapass + b * SQUARE * k_pad);
    atomic_store_explicit(&job->a_state[b], 2, memory_order_release);
}

static inline void pack_a_sme_claim(igemm_job *job, size_t b, int8_t *sapass)
{
    if (!try_claim_a(job->a_state, b)) {
        return;
    }
    const size_t i0 = b * SQUARE;
    const uint32_t rows =
        (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
    const size_t k_pad = pad_quad(job->k);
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

// Single-pass two-engine pack-ahead with two-ended dynamic row-block claiming.
static void gemm_panels_ahead_dyn(igemm_job *job, uint32_t part, size_t strips)
{
    const size_t n = job->n, k = job->k;
    const size_t k_pad = pad_quad(k);
    const size_t panel_bytes = job->panel_bytes;
    int8_t *sapass = job->a_pass_base;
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
                       job->shared_panel + (t & 1) * panel_bytes);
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
        const int8_t *panel = job->shared_panel + (t & 1) * panel_bytes;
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
            int32_t *ci =
                job->c_i32 != NULL ? job->c_i32 + i0 * n + jc : NULL;
            float *cf = job->c_f32 != NULL ? job->c_f32 + i0 * n + jc : NULL;
            square_panel(sapass + b * SQUARE * k_pad, panel, ci, n, cf, n, rows,
                         nc, pkc, 0, job->to_f32, 0);
        }
        atomic_store_explicit(&job->part_done[part].v, t + 1,
                              memory_order_release);
    }
}

// Lock-free two-slot ring buffer pack-ahead across row-cut parts.
static void gemm_panels_ahead(igemm_job *job, int8_t *ap, uint32_t part,
                              int packer, size_t r0, size_t r1, int wide_ahead)
{
    const size_t n = job->n, k = job->k;
    const size_t strips = gemm_strips(job);
    const size_t panels = ((k + job->kc - 1) / job->kc) * strips;
    const size_t panel_bytes = job->panel_bytes;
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
                   job->shared_panel + (t & 1) * panel_bytes);
            atomic_store_explicit(&job->panel_ready, t + 1,
                                  memory_order_release);
        }
        return;
    }
    int8_t *apass = job->a_pass_base != NULL
                        ? job->a_pass_base + job->a_pass_stride * part
                        : NULL;
    int32_t *ci_base = job->c_acc != NULL ? job->c_acc : job->c_i32;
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
        const size_t kc_pad = pad_quad(kc);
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
        const int8_t *panel = job->shared_panel + (t & 1) * panel_bytes;
        gemm_strip(job, ap, r0, r1, p0, kc, jc, nc, panel, apass, ci_base, n, 0,
                   jc, 0, wide_ahead);
        if (bal && (t % strips) % job->parts == part) {
            const int8_t *rblk =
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
            int32_t *ci =
                ci_base != NULL ? ci_base + rem_i0 * n + jc : NULL;
            float *cf =
                job->c_f32 != NULL ? job->c_f32 + rem_i0 * n + jc : NULL;
            square_panel(rblk, panel, ci, n, cf, n, rem_rows, nc, kc, p0 > 0,
                         job->to_f32 && p0 + kc == k, 0);
        }
        atomic_store_explicit(&job->part_done[part].v, t + 1,
                              memory_order_release);
    }
}

static void pack_a_range_sme(const igemm_job *job, size_t b_start, size_t b_end,
                             size_t p0, size_t pkc, int8_t *dst)
{
    const size_t k = job->k;
    const size_t pkc_pad = pad_quad(pkc);
    for (size_t b = b_start; b < b_end; b++) {
        const size_t i0 = b * SQUARE;
        const uint32_t rows =
            (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
        int8_t *out = dst + (b - b_start) * SQUARE * pkc_pad;
        if (job->fast_pack_a) {
            pack_a_block(job->a + i0 * k, k, rows, p0, pkc, out);
        } else {
            pack_a(job->a + i0 * k, k, rows, p0, pkc, SQUARE, out);
        }
    }
}

static void pack_a_range_neon(const igemm_job *job, size_t b_start,
                              size_t b_end, size_t p0, size_t pkc, int8_t *dst)
{
    const size_t k = job->k;
    const size_t pkc_pad = pad_quad(pkc);
    for (size_t b = b_start; b < b_end; b++) {
        const size_t i0 = b * SQUARE;
        const uint32_t rows =
            (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
        pack_a_neon_block(job->a + i0 * k, k, rows, p0, pkc,
                          dst + (b - b_start) * SQUARE * pkc_pad);
    }
}

static inline void tall_wait_b_strip(igemm_job *job, size_t st, uint32_t gen)
{
    while (atomic_load_explicit(&job->tall_b_ready[st], memory_order_acquire) <
           gen) {
        __asm__ volatile("yield");
    }
}

// Two-engine tall macro-block pipeline across outer column groups and k passes.
static void gemm_tall_ahead(igemm_job *job, uint32_t part)
{
    const size_t n = job->n, k = job->k;
    const size_t kc = job->kc;
    const size_t kc_pad = pad_quad(kc);
    const size_t nc = job->nc;
    const size_t ng = job->tall_ng;
    const size_t npasses = (k + kc - 1) / kc;
    const size_t ngroups = (n + ng - 1) / ng;
    const size_t total_outer = npasses * ngroups;
    const size_t mb = job->tall_mb;
    const size_t total_mg = (job->blocks + mb - 1) / mb;
    const size_t slot_bytes = job->tall_slot_bytes;
    int32_t *ci_base = job->c_acc != NULL ? job->c_acc : job->c_i32;

    if (part >= 2) {
        const uint32_t h = part - 2;
        const size_t gn0 = n < ng ? n : ng;
        const size_t pkc0 = k < kc ? k : kc;
        const size_t pkc0_pad = pad_quad(pkc0);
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
                                  job->tall_a_ring + slot * slot_bytes);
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
        const size_t pkc_pad = pad_quad(pkc);
        const size_t nstrips = (gn + nc - 1) / nc;
        const int load_acc = pass > 0;
        const int store_f32 = job->to_f32 && p0 + pkc == k;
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
                const int8_t *panel = job->tall_b_pass + l_jc * kc_pad;
                for (size_t b = my_lo; b < my_hi; b++) {
                    const size_t i0 = b * SQUARE;
                    const uint32_t rows =
                        (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
                    int32_t *ci = ci_base != NULL
                                      ? ci_base + i0 * n + jc_grp + l_jc
                                      : NULL;
                    float *cf = job->c_f32 != NULL
                                    ? job->c_f32 + i0 * n + jc_grp + l_jc
                                    : NULL;
                    square_panel(job->tall_a_ring + b * SQUARE * pkc_pad, panel,
                                 ci, n, cf, n, rows, snc, pkc, load_acc,
                                 store_f32, 0);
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
            const int8_t *a_slot = job->tall_a_ring + slot * slot_bytes;
            const int mark_b_done = !last_outer && g + 1 == total_mg;
            for (size_t st = 0; st < nstrips; st++) {
                if (g == 0) {
                    tall_wait_b_strip(job, st, gen);
                }
                const size_t l_jc = st * nc;
                const size_t snc = gn - l_jc < nc ? gn - l_jc : nc;
                const int8_t *panel = job->tall_b_pass + l_jc * kc_pad;
                size_t lb = 0;
                while (part == 0 ? claim_lo(&job->tall_claim[slot][st], &lb)
                                 : claim_hi(&job->tall_claim[slot][st], &lb)) {
                    const size_t i0 = (b0 + lb) * SQUARE;
                    const uint32_t rows =
                        (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
                    int32_t *ci = ci_base != NULL
                                      ? ci_base + i0 * n + jc_grp + l_jc
                                      : NULL;
                    float *cf = job->c_f32 != NULL
                                    ? job->c_f32 + i0 * n + jc_grp + l_jc
                                    : NULL;
                    square_panel(a_slot + lb * SQUARE * pkc_pad, panel, ci, n,
                                 cf, n, rows, snc, pkc, load_acc, store_f32, 0);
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

// Two-engine column-cut B pack-ahead for shallow wide shapes (m in 65..255).
static void gemm_col_ahead(igemm_job *job, int8_t *ap, uint32_t part)
{
    const size_t n = job->n, k = job->k;
    const size_t kc = job->kc, nc = job->nc;
    const size_t npasses = (k + kc - 1) / kc;
    const size_t panel_bytes = job->panel_bytes;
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
    int8_t *ring = job->shared_panel + (size_t)eng * 2 * panel_bytes;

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
            const size_t pkc_pad = pad_quad(pkc);
            const size_t jc = c0 + st * nc;
            const size_t snc = c1 - jc < nc ? c1 - jc : nc;
            const size_t slot = t & 1;
            size_t lo, hi;
            panel0_slice(snc, slice, hpe, &lo, &hi);
            if (lo < hi) {
                pack_b(job->b + p0 * n + jc + lo, n, pkc, hi - lo, pkc * snc,
                       ring + slot * panel_bytes + lo * pkc_pad);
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

    int8_t *apass = job->a_pass_base != NULL
                        ? job->a_pass_base + job->a_pass_stride * eng
                        : NULL;
    int32_t *ci_base = job->c_acc != NULL ? job->c_acc : job->c_i32;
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
        const int8_t *panel = ring + slot * panel_bytes;
        gemm_strip(job, ap, 0, job->m, p0, pkc, jc, snc, panel, apass, ci_base,
                   n, 0, jc, 0, 0);
        atomic_store_explicit(&job->part_done[eng].v, t + 1,
                              memory_order_release);
    }
}

static void gemm_blocks(igemm_job *job, int8_t *ap, uint32_t part,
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

static void gemm_chunk(igemm_job *job, int8_t *ap, uint32_t part, size_t chunk)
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

static void igemm_part(void *ctx, uint32_t index)
{
    igemm_job *job = ctx;
    if (job->thin_unpacked) {
        int8_t *ap_local =
            job->thin_ap_shared == NULL
                ? job->packs + job->pack_bytes * index
                : NULL;
        gemm_thin_unpacked(job, ap_local);
        return;
    }
    int8_t *ap =
        index < job->parts ? job->packs + job->pack_bytes * index : NULL;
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

uint32_t bm_sme_igemm_default_threads(size_t m, size_t n, size_t k)
{
    const double ops = 2.0 * (double)m * (double)n * (double)k;
    if (ops < 8.0e6) {
        return 1;
    }
    const uint32_t pcores = perf_core_count();
    const uint32_t wide_t = pcores > 8u ? 8u : pcores;
    if (m <= TILE || k <= NARROW_K_MAX) {
        return wide_t;
    }
    if (ops < 40.0e6 && (double)k * (double)n < (double)(1u << 20)) {
        return 1;
    }
    if (narrow_wide(m, n, k)) {
        return wide_t;
    }
    if (thin_unpacked_shape(m, n, k)) {
        const size_t align = (m % SQUARE > 0 && m % SQUARE <= TILE)
                                 ? WIDE_COLS
                                 : SQUARE;
        const size_t blks = (n + align - 1) / align;
        const double b_bytes = (double)k * (double)n;
        if (blks >= (size_t)wide_t * 3u &&
            b_bytes >= (m <= 48u ? (double)(1u << 20) : (double)(4u << 20))) {
            return wide_t;
        }
        if (blks >= 12u && pcores >= 4u) {
            return 4u;
        }
        return 2u;
    }
    return 2u;
}

static bm_status igemm_run(size_t m, size_t n, size_t k, const int8_t *a,
                           const int8_t *b, int32_t *c_i32, float *c_f32,
                           int to_f32, uint32_t threads)
{
    if (threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (m == 0 || n == 0) {
        return BM_OK;
    }
    if ((to_f32 ? (void *)c_f32 : (void *)c_i32) == NULL ||
        (k > 0 && (a == NULL || b == NULL))) {
        return BM_ERR_ARG;
    }
    if (m > SIZE_MAX / sizeof(int32_t) / n ||
        (k > 0 && (k > SIZE_MAX / 4u || m > SIZE_MAX / k || k > SIZE_MAX / n))) {
        return BM_ERR_RANGE;
    }
    if (!bm_sme_i8_present()) {
        return BM_ERR_UNSUPPORTED;
    }
    if (k == 0) {
        if (to_f32) {
            memset(c_f32, 0, m * n * sizeof(float));
        } else {
            memset(c_i32, 0, m * n * sizeof(int32_t));
        }
        return BM_OK;
    }
    if (threads == 0) {
        threads = bm_sme_igemm_default_threads(m, n, k);
    }

    // Unpacked-B thin-m path (m = 17..64, k > 64, n > 32): reads B in place
    // with zero B-packing overhead and scales across performance cores.
    if (thin_unpacked_shape(m, n, k)) {
        const size_t align = (m % SQUARE > 0 && m % SQUARE <= TILE)
                                 ? WIDE_COLS
                                 : SQUARE;
        const size_t col_blks = (n + align - 1) / align;
        const uint32_t parts =
            threads < col_blks ? threads : (uint32_t)col_blks;
        const size_t m_pad =
            (m / SQUARE) * SQUARE +
            (m % SQUARE == 0 ? 0 : (m % SQUARE <= TILE ? TILE : SQUARE));
        const size_t npasses = (k + THIN_UNPACKED_KC - 1) / THIN_UNPACKED_KC;
        const size_t pass_kc = k < THIN_UNPACKED_KC ? k : THIN_UNPACKED_KC;
        const size_t pass_kc_pad = pad_quad(pass_kc);
        const size_t shared_bytes =
            npasses == 1
                ? m_pad * pass_kc_pad
                : (npasses - 1) * THIN_UNPACKED_KC * m_pad +
                      m_pad * pad_quad(k - (npasses - 1) * THIN_UNPACKED_KC);
        const int share_a = parts > 1 && shared_bytes <= THIN_A_MAX_BYTES;
        const size_t alloc_bytes =
            share_a ? shared_bytes : (size_t)parts * m_pad * pass_kc_pad;
        int8_t *packs = malloc(alloc_bytes + 1);
        if (packs == NULL) {
            return BM_ERR_MEMORY;
        }
        if (share_a) {
            size_t pass = 0;
            for (size_t p0 = 0; p0 < k; p0 += THIN_UNPACKED_KC, pass++) {
                const size_t pkc =
                    k - p0 < THIN_UNPACKED_KC ? k - p0 : THIN_UNPACKED_KC;
                thin_pack_a_pass(a, m, k, p0, pkc,
                                 packs + pass * THIN_UNPACKED_KC * m_pad);
            }
        }
        size_t target_chunks = (size_t)parts * 2u;
        if (target_chunks > col_blks) {
            target_chunks = col_blks;
        }
        size_t chunk_blks = (col_blks + target_chunks - 1) / target_chunks;
        size_t chunk_cols = chunk_blks * align;
        uint32_t nchunks = (uint32_t)((n + chunk_cols - 1) / chunk_cols);
        igemm_job job = {
            .m = m,
            .n = n,
            .k = k,
            .a = a,
            .b = b,
            .c_i32 = c_i32,
            .c_f32 = c_f32,
            .to_f32 = to_f32,
            .parts = parts,
            .thin_unpacked = 1,
            .thin_m_pad = m_pad,
            .thin_chunk_cols = chunk_cols,
            .thin_nchunks = nchunks,
            .thin_ap_shared = share_a ? packs : NULL,
            .packs = packs,
            .pack_bytes = m_pad * pass_kc_pad,
        };
        atomic_init(&job.thin_next_chunk, 0);
        bm_sme_pool_run(igemm_part, &job, parts);
        free(packs);
        return BM_OK;
    }

    const int narrow = narrow_wide(m, n, k);
    const int merge = m > TILE && k > NARROW_K_MAX && !narrow;
    const double ops = 2.0 * (double)m * (double)n * (double)k;
    const double b_bytes = (double)n * (double)k;
    const size_t kcmax = narrow ? NARROW_KC
                         : b_bytes <= (double)BIG_B_BYTES ? KCMAX
                                                          : KCMAX_BIG;
    const int multi_panel_b =
        (double)n * (double)(kcmax < k ? kcmax : k) > (double)AHEAD_MIN_B_BYTES;

    size_t kc = kcmax;
    if (!narrow && k > kc) {
        const size_t deep = k < KC_DEEP ? k : KC_DEEP;
        const size_t passes = (k + deep - 1) / deep;
        kc = (k + passes - 1) / passes;
    }
    if (kc < k) {
        kc = pad_quad(kc);
        if (kc > k) {
            kc = k;
        }
    } else {
        kc = k;
    }
    const int huge_multipass =
        to_f32 && m > TILE && !narrow && k > kc &&
        (double)m * (double)n > (double)C_ACC_MAX_ELEMS;

    int split_rows = m > TILE && m >= n;
    if (!split_rows && merge && !huge_multipass && m >= WIDE_ROW_SPLIT_MIN_M &&
        n >= AHEAD_MIN_COLS && ops >= AHEAD_MIN_OPS && multi_panel_b) {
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

    igemm_job job = {
        .m = m,
        .n = n,
        .k = k,
        .a = a,
        .b = b,
        .c_i32 = c_i32,
        .c_f32 = c_f32,
        .to_f32 = to_f32,
        .c_acc = to_f32 ? NULL : c_i32,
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
        job.kc > KCMAX || (double)m * (double)k >= (double)FAST_PACK_A_MIN_BYTES;

    const size_t tail_rows =
        m - (size_t)(job.parts - 1) * blocks / job.parts * SQUARE;
    const size_t blocks_a_part = (blocks + job.parts - 1) / job.parts;
    const int dyn_wide_l2 =
        job.parts == 2 && job.k <= job.kc && m < n &&
        blocks_a_part <= AHEAD_WIDE_BLOCKS &&
        (double)m * (double)job.kc <= (double)(32u << 20);
    job.packers = !huge_multipass && job.merge && job.split_rows &&
                          job.parts > 1 && job.parts < BM_SME_MAX_THREADS &&
                          tail_rows > TILE && n >= AHEAD_MIN_COLS &&
                          (blocks_a_part <= AHEAD_BLOCKS || dyn_wide_l2) &&
                          ops >= AHEAD_MIN_OPS && multi_panel_b
                      ? 1
                      : 0;

    if (job.merge) {
        const double budget = b_bytes <= (double)BIG_B_BYTES
                                  ? (double)PANEL_BYTES
                                  : (double)BIG_PANEL_BYTES;
        const double flat = (double)(kcmax < k ? kcmax : k);
        size_t strips = (size_t)(((double)n * flat + budget - 1.0) / budget);
        const size_t deep =
            (size_t)(((double)n * (double)job.kc +
                      (double)BIG_PANEL_BYTES - 1.0) /
                     (double)BIG_PANEL_BYTES);
        if (deep > strips) {
            strips = deep;
        }
        if (strips < 1) {
            strips = 1;
        }
        if (job.packers != 0 && strips < 4) {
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

    const size_t kc_pad = pad_quad(job.kc);
    size_t tall_b_bytes = 0;
    size_t tall_ring_bytes = 0;
    const size_t b_pad_cols = (n + SQUARE - 1) / SQUARE * SQUARE;
    if (!huge_multipass && job.merge && job.split_rows && job.parts == 2 &&
        job.parts < BM_SME_MAX_THREADS && job.packers == 0 &&
        tail_rows > TILE && blocks_a_part > AHEAD_BLOCKS &&
        n >= AHEAD_MIN_COLS && multi_panel_b && ops >= AHEAD_MIN_OPS) {
        const size_t max_ng = (TALL_MAX_B_BYTES / kc_pad) / SQUARE * SQUARE;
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
                ? (size_t)TALL_STRIP_DEEP_BYTES
                : (size_t)TALL_STRIP_BYTES;
        const size_t total_mg = (blocks + tall_mb - 1) / tall_mb;
        size_t tstrips =
            (size_t)(((double)tall_ng * (double)job.kc + (double)strip_budget -
                      1.0) /
                     (double)strip_budget);
        if (tstrips < 1) {
            tstrips = 1;
        }
        if (max_ng >= SQUARE && total_mg >= 2 &&
            (double)tall_ng_pad * (double)kc_pad <= (double)TALL_MAX_B_BYTES &&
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
            job.tall_slot_bytes = job.tall_mb * SQUARE * kc_pad;
            tall_b_bytes = tall_ng_pad * kc_pad;
            tall_ring_bytes = 2 * job.tall_slot_bytes;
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
                          (double)COL_AHEAD_STRIP_BYTES - 1.0) /
                         (double)COL_AHEAD_STRIP_BYTES);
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
    const size_t ap_kc_pad = m <= TILE ? pad_quad(wide_kc) : kc_pad;
    job.pack_bytes = ap_kc_pad * SQUARE;
    size_t panel_bytes = 0;
    if (m > TILE) {
        const size_t cols = job.split_rows ? n : job.chunk_blocks * align;
        const size_t max_nc = job.nc0 > job.nc ? job.nc0 : job.nc;
        const size_t widest = cols < max_nc ? cols : max_nc;
        const size_t panel = (widest + SQUARE - 1) / SQUARE * SQUARE;
        panel_bytes = kc_pad * panel;
        job.pack_bytes += panel_bytes;
    }
    job.panel_bytes = panel_bytes;

    size_t pass_bytes = 0;
    const size_t nstrips = gemm_strips(&job);
    if (!huge_multipass && job.merge && !job.tall_ahead && nstrips > 1) {
        const size_t row_blocks =
            job.split_rows ? (blocks + job.parts - 1) / job.parts
                           : (m + SQUARE - 1) / SQUARE;
        const size_t pb = row_blocks * SQUARE * kc_pad;
        if (pb <= A_PASS_BYTES) {
            pass_bytes = pb;
        }
    }

    if (!job.tall_ahead && !job.col_ahead && job.packers == 1 &&
        job.parts == 2 && job.k <= job.kc && pass_bytes != 0 &&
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
                      panel_bytes >= SHARE_BYTES;
    const size_t shared_bytes =
        job.tall_ahead
            ? 0
            : (job.col_ahead
                   ? panel_bytes * 4
                   : (job.packers != 0 ? panel_bytes * 2
                                       : (share ? panel_bytes : 0)));
    const size_t apass_total = pass_bytes * job.parts;
    const uint32_t live = job.parts + job.packers;
    const size_t normal_bytes =
        job.pack_bytes * job.parts + apass_total + shared_bytes;
    const size_t tall_bytes = tall_b_bytes + tall_ring_bytes;
    const size_t alloc_bytes =
        tall_bytes > normal_bytes ? tall_bytes : normal_bytes;

    int32_t *c_acc_alloc = NULL;
    if (to_f32 && m > TILE && !narrow && k > job.kc) {
        if (!huge_multipass) {
            c_acc_alloc = malloc(m * n * sizeof(int32_t));
            if (c_acc_alloc == NULL) {
                return BM_ERR_MEMORY;
            }
            job.c_acc = c_acc_alloc;
        } else {
            const size_t nc_alloc = job.nc > 0 ? job.nc : 1;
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
                malloc(job.c_acc_part_elems * job.parts * sizeof(int32_t));
            if (job.c_acc_parts == NULL) {
                return BM_ERR_MEMORY;
            }
        }
    }

    job.packs = malloc(alloc_bytes + 1);
    if (job.packs == NULL) {
        free(c_acc_alloc);
        free(job.c_acc_parts);
        return BM_ERR_MEMORY;
    }
    job.tall_b_pass = job.tall_ahead ? job.packs : NULL;
    job.tall_a_ring = job.tall_ahead ? job.packs + tall_b_bytes : NULL;
    job.a_pass_base =
        pass_bytes != 0 ? job.packs + job.pack_bytes * job.parts : NULL;
    job.a_pass_stride = pass_bytes;
    job.shared_panel =
        shared_bytes != 0
            ? job.packs + job.pack_bytes * job.parts + apass_total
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
    bm_sme_pool_run_report(igemm_part, &job, live, &job.at_once);
    free(job.packs);
    free(c_acc_alloc);
    free(job.c_acc_parts);
    return BM_OK;
}

bm_status bm_sme_igemm(size_t m, size_t n, size_t k, const int8_t *a,
                       const int8_t *b, int32_t *c, uint32_t threads)
{
    return igemm_run(m, n, k, a, b, c, NULL, 0, threads);
}

bm_status bm_sme_igemm_f32(size_t m, size_t n, size_t k, const int8_t *a,
                           const int8_t *b, float *c, uint32_t threads)
{
    return igemm_run(m, n, k, a, b, NULL, c, 1, threads);
}
