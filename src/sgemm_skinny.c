// SPDX-License-Identifier: Apache-2.0
#include <baremetal/linalg.h>
#include <baremetal/sme.h>

#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"

#define SKINNY BM_SGEMM_SKINNY_MAX
#define LINE_FLOATS 32
// C is written once and not read back, so the small-k path stores it around
// the cache: a plain store reads each line of C in before overwriting it,
// which doubles the traffic of a product whose output is its largest operand.
// Only rows that start on 16 bytes do; an unaligned vector would straddle
// 16-byte halves shared with the next row, which another thread may own.
static inline void store_tile(float *const crow[4], size_t rows, size_t col,
                              float32x4_t acc[4][4], int around_cache)
{
    if (around_cache) {
        for (size_t r = 0; r < rows; r++) {
            for (int q = 0; q < 4; q++) {
                __builtin_nontemporal_store(
                    acc[r][q], (float32x4_t *)(crow[r] + col + 4 * q));
            }
        }
        return;
    }
    for (size_t r = 0; r < rows; r++) {
        for (int q = 0; q < 4; q++) {
            vst1q_f32(crow[r] + col + 4 * q, acc[r][q]);
        }
    }
}

typedef struct gemm_job {
    size_t m;
    size_t n;
    size_t k;
    const float *a;
    const float *b;
    float *c;
    // B transposed (n rows of k) for the dot path, A transposed and padded to
    // padded_m columns for the streaming path.
    const float *packed;
    size_t padded_m;
} gemm_job;

static size_t min_size(size_t x, size_t y)
{
    return x < y ? x : y;
}

// The small-k path: rows r0 to r0 + rows of C, rows at most 4, every column.
// The four rows' factors are packed side by side so one load gives a factor
// for each row, and a 4-row by 16-column tile of C stays in registers across
// all of k.
static void rows_block(const gemm_job *job, size_t r0, size_t rows)
{
    const size_t k = job->k;
    const size_t n = job->n;
    float ap[SKINNY * 4];
    for (size_t kk = 0; kk < k; kk++) {
        for (size_t r = 0; r < 4; r++) {
            ap[kk * 4 + r] = r < rows ? job->a[(r0 + r) * k + kk] : 0.0f;
        }
    }
    float *crow[4];
    uintptr_t starts = 0;
    for (size_t r = 0; r < 4; r++) {
        crow[r] = job->c + (r0 + (r < rows ? r : 0)) * n;
        starts |= (uintptr_t)crow[r];
    }
    int around_cache = (starts & 15) == 0;
    size_t col = 0;
    for (; col + 16 <= n; col += 16) {
        float32x4_t acc[4][4];
        for (int r = 0; r < 4; r++) {
            for (int q = 0; q < 4; q++) {
                acc[r][q] = vdupq_n_f32(0.0f);
            }
        }
        for (size_t kk = 0; kk < k; kk++) {
            float32x4x4_t bv = vld1q_f32_x4(job->b + kk * n + col);
            float32x4_t av = vld1q_f32(ap + kk * 4);
            for (int q = 0; q < 4; q++) {
                acc[0][q] = vfmaq_laneq_f32(acc[0][q], bv.val[q], av, 0);
                acc[1][q] = vfmaq_laneq_f32(acc[1][q], bv.val[q], av, 1);
                acc[2][q] = vfmaq_laneq_f32(acc[2][q], bv.val[q], av, 2);
                acc[3][q] = vfmaq_laneq_f32(acc[3][q], bv.val[q], av, 3);
            }
        }
        store_tile(crow, rows, col, acc, around_cache);
    }
    for (; col + 4 <= n; col += 4) {
        float32x4_t acc[4];
        for (int r = 0; r < 4; r++) {
            acc[r] = vdupq_n_f32(0.0f);
        }
        for (size_t kk = 0; kk < k; kk++) {
            float32x4_t bv = vld1q_f32(job->b + kk * n + col);
            float32x4_t av = vld1q_f32(ap + kk * 4);
            acc[0] = vfmaq_laneq_f32(acc[0], bv, av, 0);
            acc[1] = vfmaq_laneq_f32(acc[1], bv, av, 1);
            acc[2] = vfmaq_laneq_f32(acc[2], bv, av, 2);
            acc[3] = vfmaq_laneq_f32(acc[3], bv, av, 3);
        }
        for (size_t r = 0; r < rows; r++) {
            vst1q_f32(crow[r] + col, acc[r]);
        }
    }
    for (; col < n; col++) {
        for (size_t r = 0; r < rows; r++) {
            float sum = 0.0f;
            for (size_t kk = 0; kk < k; kk++) {
                sum = fmaf(ap[kk * 4 + r], job->b[kk * n + col], sum);
            }
            crow[r][col] = sum;
        }
    }
}

static void rows_part(void *ctx, uint32_t index, uint32_t parts)
{
    const gemm_job *job = ctx;
    size_t lo, hi;
    bm_linalg_range(job->m, parts, index, 4, &lo, &hi);
    for (size_t r0 = lo; r0 < hi; r0 += 4) {
        rows_block(job, r0, min_size(4, hi - r0));
    }
}

// The small-n path: cols entries of one row of C, each the dot product of the
// row of A with a row of the transposed B, two partial sums per entry.
static inline __attribute__((always_inline)) void
dot_cols(const float *arow, const float *bt, size_t k, int cols, float *out)
{
    float32x4_t acc[4][2];
    for (int q = 0; q < cols; q++) {
        acc[q][0] = vdupq_n_f32(0.0f);
        acc[q][1] = vdupq_n_f32(0.0f);
    }
    size_t kk = 0;
    for (; kk + 8 <= k; kk += 8) {
        float32x4_t a0 = vld1q_f32(arow + kk);
        float32x4_t a1 = vld1q_f32(arow + kk + 4);
        for (int q = 0; q < cols; q++) {
            const float *bq = bt + q * k + kk;
            acc[q][0] = vfmaq_f32(acc[q][0], a0, vld1q_f32(bq));
            acc[q][1] = vfmaq_f32(acc[q][1], a1, vld1q_f32(bq + 4));
        }
    }
    for (int q = 0; q < cols; q++) {
        float sum = vaddvq_f32(vaddq_f32(acc[q][0], acc[q][1]));
        for (size_t t = kk; t < k; t++) {
            sum = fmaf(arow[t], bt[q * k + t], sum);
        }
        out[q] = sum;
    }
}

static void dots_part(void *ctx, uint32_t index, uint32_t parts)
{
    const gemm_job *job = ctx;
    const size_t k = job->k;
    const size_t n = job->n;
    size_t lo, hi;
    bm_linalg_range(job->m, parts, index, 1, &lo, &hi);
    for (size_t i = lo; i < hi; i++) {
        const float *arow = job->a + i * k;
        float *crow = job->c + i * n;
        for (size_t c0 = 0; c0 < n; c0 += 4) {
            const float *bt = job->packed + c0 * k;
            switch (min_size(4, n - c0)) {
            case 4:
                dot_cols(arow, bt, k, 4, crow + c0);
                break;
            case 3:
                dot_cols(arow, bt, k, 3, crow + c0);
                break;
            case 2:
                dot_cols(arow, bt, k, 2, crow + c0);
                break;
            default:
                dot_cols(arow, bt, k, 1, crow + c0);
                break;
            }
        }
    }
}

// The small-m path: B is read once, a block of depth rows at a time, and each
// block is added into the part's columns of every row of C. The rows of A are
// transposed so one load gives four rows' factors for one k.
static inline __attribute__((always_inline)) void
stream_block(const gemm_job *job, size_t kk, size_t c0, size_t c1, int depth)
{
    const size_t n = job->n;
    const size_t padded_m = job->padded_m;
    for (size_t g = 0; g < job->m; g += 4) {
        size_t rows = min_size(4, job->m - g);
        float *crow[4];
        for (size_t r = 0; r < 4; r++) {
            crow[r] = job->c + (g + (r < rows ? r : 0)) * n;
        }
        float32x4_t av[8];
        for (int q = 0; q < depth; q++) {
            av[q] = vld1q_f32(job->packed + (kk + q) * padded_m + g);
        }
        size_t col = c0;
        for (; col + 4 <= c1; col += 4) {
            float32x4_t bq[8];
            for (int q = 0; q < depth; q++) {
                bq[q] = vld1q_f32(job->b + (kk + q) * n + col);
            }
#define STREAM_ROW(r)                                                          \
    if (rows > (r)) {                                                          \
        float32x4_t cv = vld1q_f32(crow[r] + col);                             \
        for (int q = 0; q < depth; q++) {                                      \
            cv = vfmaq_laneq_f32(cv, bq[q], av[q], r);                         \
        }                                                                      \
        vst1q_f32(crow[r] + col, cv);                                          \
    }
            STREAM_ROW(0)
            STREAM_ROW(1)
            STREAM_ROW(2)
            STREAM_ROW(3)
#undef STREAM_ROW
        }
        for (; col < c1; col++) {
            for (size_t r = 0; r < rows; r++) {
                float sum = crow[r][col];
                for (int q = 0; q < depth; q++) {
                    sum = fmaf(job->packed[(kk + q) * padded_m + g + r],
                               job->b[(kk + q) * n + col], sum);
                }
                crow[r][col] = sum;
            }
        }
    }
}

static void stream_part(void *ctx, uint32_t index, uint32_t parts)
{
    const gemm_job *job = ctx;
    size_t c0, c1;
    bm_linalg_range(job->n, parts, index, LINE_FLOATS, &c0, &c1);
    if (c0 == c1) {
        return;
    }
    for (size_t r = 0; r < job->m; r++) {
        memset(job->c + r * job->n + c0, 0, (c1 - c0) * sizeof(float));
    }
    size_t kk = 0;
    for (; kk + 8 <= job->k; kk += 8) {
        for (size_t q = kk + 16; q < kk + 24 && q < job->k; q++) {
            for (size_t col = c0; col < c1; col += LINE_FLOATS) {
                __builtin_prefetch(job->b + q * job->n + col);
            }
        }
        stream_block(job, kk, c0, c1, 8);
    }
    for (; kk < job->k; kk++) {
        stream_block(job, kk, c0, c1, 1);
    }
}

static int product(size_t x, size_t y, size_t *out)
{
    return !__builtin_mul_overflow(x, y, out);
}

bm_status bm_neon_sgemm_skinny(size_t m, size_t n, size_t k, const float *a,
                               const float *b, float *c)
{
    if (m == 0 || n == 0) {
        return BM_OK;
    }
    size_t mk, kn, mn, floats, bytes;
    if (!product(m, k, &mk) || !product(k, n, &kn) || !product(m, n, &mn) ||
        __builtin_add_overflow(mk, kn, &floats) ||
        __builtin_add_overflow(floats, mn, &floats) ||
        !product(floats, sizeof(float), &bytes)) {
        return BM_ERR_RANGE;
    }
    if (c == NULL || (k > 0 && (a == NULL || b == NULL))) {
        return BM_ERR_ARG;
    }
    if (m > SKINNY && n > SKINNY && k > SKINNY) {
        return BM_ERR_UNSUPPORTED;
    }
    if (k == 0) {
        memset(c, 0, mn * sizeof(float));
        return BM_OK;
    }
    gemm_job job = {.m = m, .n = n, .k = k, .a = a, .b = b, .c = c};
    size_t parts = bm_linalg_parts_for(bytes);
    if (k <= SKINNY) {
        uint32_t chunks = (uint32_t)min_size(parts, (m + 3) / 4);
        bm_pool_run(rows_part, &job, chunks, chunks);
        return BM_OK;
    }
    if (n <= SKINNY) {
        float *bt = malloc(kn * sizeof(float));
        if (bt == NULL) {
            return BM_ERR_MEMORY;
        }
        for (size_t kk = 0; kk < k; kk++) {
            for (size_t col = 0; col < n; col++) {
                bt[col * k + kk] = b[kk * n + col];
            }
        }
        job.packed = bt;
        uint32_t chunks = (uint32_t)min_size(parts, m);
        bm_pool_run(dots_part, &job, chunks, chunks);
        free(bt);
        return BM_OK;
    }
    job.padded_m = (m + 3) / 4 * 4;
    float *at = calloc(k * job.padded_m, sizeof(float));
    if (at == NULL) {
        return BM_ERR_MEMORY;
    }
    for (size_t r = 0; r < m; r++) {
        for (size_t kk = 0; kk < k; kk++) {
            at[kk * job.padded_m + r] = a[r * k + kk];
        }
    }
    job.packed = at;
    uint32_t chunks =
        (uint32_t)min_size(parts, (n + LINE_FLOATS - 1) / LINE_FLOATS);
    bm_pool_run(stream_part, &job, chunks, chunks);
    free(at);
    return BM_OK;
}

// The shapes the streaming-mode product wins, from a sweep of 64x3x64 to
// 4096x3x4096 against Accelerate's fastest call. Comparisons only, so no
// dimension can overflow on the way in.
static int sme_product_wins(size_t m, size_t n, size_t k)
{
    if (m >= 1 && m <= BM_SGEMM_SME_WIDE_ROWS && n >= BM_SGEMM_SME_WIDE_SIDE &&
        k >= BM_SGEMM_SME_WIDE_SIDE) {
        return 1;
    }
    if (m >= BM_SGEMM_SME_K_ROWS && n >= BM_SGEMM_SME_K_COLS &&
        k >= BM_SGEMM_SME_K_FIRST && k <= BM_SGEMM_SME_K_LAST) {
        return 1;
    }
    // A k no deeper than one tile row: the streaming product's wide
    // arrangement reads B where it lies and transposes only the block of A it
    // is working on, where these loops read a quarter of B per four rows of C.
    // The sweep behind the bounds is in linalg.h.
    if (k <= BM_SGEMM_SME_K_SMALL_LAST && m >= BM_SGEMM_SME_K_SMALL_SIDE &&
        n >= BM_SGEMM_SME_K_SMALL_SIDE) {
        return 1;
    }
    // A narrow B over many rows and a long k: the transposed-copy path the
    // loops take there does a dot product per entry, which the streaming
    // kernel's square arrangement beats. Measured from 16 to 32 columns:
    // 4096x16x4096 ran 1.55 ms on the loops and 1.83 ms on the streaming
    // kernel until it was given every performance core instead of two, which
    // took it to 1.10 ms; 4096x24x4096 went from 2.42 ms to 1.74 ms the same
    // way. At 8 columns the square arrangement leaves three quarters of each
    // tile empty and was not measured.
    return n >= BM_SGEMM_SME_NARROW_FIRST && n <= BM_SGEMM_SKINNY_MAX &&
           m >= BM_SGEMM_SME_K_ROWS && k >= BM_SGEMM_SME_K_COLS;
}

bm_status bm_sgemm_skinny(size_t m, size_t n, size_t k, const float *a,
                          const float *b, float *c)
{
    if (sme_product_wins(m, n, k) && bm_sme_present()) {
        return bm_sme_sgemm(m, n, k, a, b, c, 0);
    }
    return bm_neon_sgemm_skinny(m, n, k, a, b, c);
}
