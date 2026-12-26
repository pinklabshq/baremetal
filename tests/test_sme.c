// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <baremetal/sme.h>
#include <baremetal/timing.h>

#include "sme_pool.h"

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

#define U_F32 (1.0 / 16777216.0)
#define CANARY 8
#define CANARY_BITS 0x7fc0dead

static uint32_t rng = 12345;

static uint32_t next_random_state(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static uint32_t next_random(void)
{
    return next_random_state(&rng);
}

// Values in [-1, 1) using all 24 bits of the significand, so a product is not
// exact in float32 and an unfused multiply-add gives a different answer.
static float full_mantissa_state(uint32_t *state)
{
    return (float)(next_random_state(state) >> 8) * (1.0f / 8388608.0f) - 1.0f;
}

static float full_mantissa(void)
{
    return full_mantissa_state(&rng);
}

// A buffer of n floats starting offset floats into an allocation, with
// CANARY words on both sides.
typedef struct guarded {
    float *base;
    float *p;
    size_t n;
} guarded;

static guarded guarded_alloc(size_t n, size_t offset)
{
    guarded g;
    g.n = n;
    g.base = malloc((n + 2 * CANARY + offset) * sizeof(float));
    g.p = g.base + CANARY + offset;
    for (size_t i = 0; i < CANARY; i++) {
        uint32_t bits = CANARY_BITS;
        memcpy(&g.p[-1 - (ptrdiff_t)i], &bits, sizeof bits);
        memcpy(&g.p[n + i], &bits, sizeof bits);
    }
    return g;
}

static int guarded_intact(const guarded *g)
{
    for (size_t i = 0; i < CANARY; i++) {
        uint32_t lo, hi;
        memcpy(&lo, &g->p[-1 - (ptrdiff_t)i], sizeof lo);
        memcpy(&hi, &g->p[g->n + i], sizeof hi);
        if (lo != CANARY_BITS || hi != CANARY_BITS) {
            return 0;
        }
    }
    return 1;
}

static const size_t sizes[] = {0,   1,   2,   3,   15,  16,  17,  63,  64,
                               65,  127, 128, 129, 511, 512, 513, 1000, 1023,
                               1024, 1025, 4099, 65537, 262147};

static void test_streams(size_t n, size_t offset)
{
    guarded x = guarded_alloc(n, offset);
    guarded y = guarded_alloc(n, (offset + 1) % 4);
    guarded z = guarded_alloc(n, (offset + 3) % 4);
    for (size_t i = 0; i < n; i++) {
        x.p[i] = full_mantissa();
        y.p[i] = full_mantissa();
    }

    bm_sme_vadd(x.p, y.p, z.p, n);
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        bad += z.p[i] != x.p[i] + y.p[i];
    }
    CHECK(bad == 0);
    CHECK(guarded_intact(&z));

    float *copy = malloc((n + 1) * sizeof(float));
    memcpy(copy, x.p, n * sizeof(float));
    bm_sme_vadd(copy, y.p, copy, n);
    bad = 0;
    for (size_t i = 0; i < n; i++) {
        bad += copy[i] != x.p[i] + y.p[i];
    }
    CHECK(bad == 0);

    memcpy(z.p, y.p, n * sizeof(float));
    bm_sme_saxpy(n, 0.7f, x.p, z.p);
    size_t fused = 0, separate = 0;
    for (size_t i = 0; i < n; i++) {
        const volatile float product = 0.7f * x.p[i];
        fused += z.p[i] == fmaf(0.7f, x.p[i], y.p[i]);
        separate += z.p[i] == product + y.p[i];
    }
    CHECK(fused == n);
    if (n >= 64) {
        CHECK(separate < n);
    }
    CHECK(guarded_intact(&z));

    double reference = 0.0, magnitude = 0.0;
    for (size_t i = 0; i < n; i++) {
        reference += (double)x.p[i] * y.p[i];
        magnitude += fabs((double)x.p[i] * y.p[i]);
    }
    const float dot = bm_sme_sdot(x.p, y.p, n);
    CHECK(fabs(dot - reference) <=
          (double)n * U_F32 * magnitude + U_F32 * fabs(reference));
    const float again = bm_sme_sdot(x.p, y.p, n);
    CHECK(memcmp(&dot, &again, sizeof dot) == 0);
    CHECK(guarded_intact(&x) && guarded_intact(&y));

    free(copy);
    free(x.base);
    free(y.base);
    free(z.base);
}

// The one place saxpy is not fmaf bit for bit: -0 + -0 inside a block of
// 128 comes out +0. Past the last whole block it is -0, as fmaf gives.
static void test_saxpy_negative_zero(void)
{
    const size_t n = 200;
    float *x = malloc(n * sizeof(float));
    float *y = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        x[i] = -0.0f;
        y[i] = -0.0f;
    }
    bm_sme_saxpy(n, 0.5f, x, y);
    CHECK(y[0] == 0.0f && !signbit(y[0]));
    CHECK(y[127] == 0.0f && !signbit(y[127]));
    CHECK(y[128] == 0.0f && signbit(y[128]));
    CHECK(y[199] == 0.0f && signbit(y[199]));
    CHECK(signbit(fmaf(0.5f, -0.0f, -0.0f)));
    free(x);
    free(y);
}

// A sum whose terms cancel: every partial sum in any order is an integer of
// at most 2^24, so the result must be exact.
static void test_sdot_exact(void)
{
    const size_t n = 100003;
    float *x = malloc(n * sizeof(float));
    float *y = malloc(n * sizeof(float));
    double reference = 0.0;
    for (size_t i = 0; i < n; i++) {
        x[i] = (float)((int)(next_random() % 64) - 32);
        y[i] = (float)((int)(next_random() % 5) - 2);
        reference += (double)x[i] * y[i];
    }
    CHECK(bm_sme_sdot(x, y, n) == (float)reference);
    free(x);
    free(y);
}

static int check_gemm(size_t m, size_t n, size_t k, uint32_t threads)
{
    guarded a = guarded_alloc(m * k, 1);
    guarded b = guarded_alloc(k * n, 2);
    guarded c = guarded_alloc(m * n, 3);
    for (size_t i = 0; i < m * k; i++) {
        a.p[i] = full_mantissa();
    }
    for (size_t i = 0; i < k * n; i++) {
        b.p[i] = full_mantissa();
    }
    for (size_t i = 0; i < m * n; i++) {
        c.p[i] = NAN;
    }
    int failed = bm_sme_sgemm(m, n, k, a.p, b.p, c.p, threads) != BM_OK;
    for (size_t i = 0; i < m && !failed; i++) {
        for (size_t j = 0; j < n; j++) {
            double reference = 0.0, magnitude = 0.0;
            for (size_t p = 0; p < k; p++) {
                const double t = (double)a.p[i * k + p] * b.p[p * n + j];
                reference += t;
                magnitude += fabs(t);
            }
            const double got = c.p[i * n + j];
            if (!(fabs(got - reference) <=
                  (double)k * U_F32 * magnitude + U_F32 * fabs(reference))) {
                fprintf(stderr, "sgemm %zux%zux%zu threads %u: C[%zu][%zu] = "
                        "%.9g, want %.9g\n", m, n, k, threads, i, j, got,
                        reference);
                failed = 1;
                break;
            }
        }
    }
    failed |= !guarded_intact(&c);
    free(a.base);
    free(b.base);
    free(c.base);
    return failed;
}

// A product too large to give every entry of C a reference: sampled rows at
// the first block, across the middle part cut and at the last block, crossed
// with sampled columns at the start, middle and end of C, stand for the whole
// so an uncomputed block stays NAN and a misaligned strip or cut fails.
static int check_gemm_sampled_seeded(size_t m, size_t n, size_t k,
                                     uint32_t threads, uint32_t seed)
{
    guarded a = guarded_alloc(m * k, 1);
    guarded b = guarded_alloc(k * n, 2);
    guarded c = guarded_alloc(m * n, 3);
    for (size_t i = 0; i < m * k; i++) {
        a.p[i] = full_mantissa_state(&seed);
    }
    for (size_t i = 0; i < k * n; i++) {
        b.p[i] = full_mantissa_state(&seed);
    }
    for (size_t i = 0; i < m * n; i++) {
        c.p[i] = NAN;
    }
    int failed = bm_sme_sgemm(m, n, k, a.p, b.p, c.p, threads) != BM_OK;
    const size_t rows[] = {0,
                           1 < m ? 1 : m - 1,
                           16 < m ? 16 : m - 1,
                           31 < m ? 31 : m - 1,
                           32 < m ? 32 : m - 1,
                           m / 2 > 0 ? m / 2 - 1 : 0,
                           m / 2,
                           m > 33 ? m - 33 : 0,
                           m > 32 ? m - 32 : 0,
                           m > 17 ? m - 17 : 0,
                           m > 2 ? m - 2 : 0,
                           m - 1};
    const size_t cols[] = {0,      1,      16,     31,     32,
                           127 < n ? 127 : n - 1,
                           128 < n ? 128 : n - 1,
                           n / 2 - 1, n / 2, n - 33, n - 32, n - 17,
                           n - 2,  n - 1};
    for (size_t r = 0; r < sizeof rows / sizeof rows[0] && !failed; r++) {
        const size_t i = rows[r];
        for (size_t s = 0; s < sizeof cols / sizeof cols[0]; s++) {
            const size_t j = cols[s];
            double reference = 0.0, magnitude = 0.0;
            for (size_t p = 0; p < k; p++) {
                const double t = (double)a.p[i * k + p] * b.p[p * n + j];
                reference += t;
                magnitude += fabs(t);
            }
            const double got = c.p[i * n + j];
            if (!(fabs(got - reference) <=
                  (double)k * U_F32 * magnitude + U_F32 * fabs(reference))) {
                fprintf(stderr,
                        "sgemm %zux%zux%zu threads %u: C[%zu][%zu] = "
                        "%.9g, want %.9g\n",
                        m, n, k, threads, i, j, got, reference);
                failed = 1;
                break;
            }
        }
    }
    failed |= !guarded_intact(&c);
    free(a.base);
    free(b.base);
    free(c.base);
    return failed;
}

static int check_gemm_sampled(size_t m, size_t n, size_t k, uint32_t threads)
{
    return check_gemm_sampled_seeded(m, n, k, threads, next_random());
}

static void test_gemm(void)
{
    static const size_t dims[] = {1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65};
    const size_t count = sizeof dims / sizeof dims[0];
    int failed = 0;
    for (size_t i = 0; i < count; i++) {
        for (size_t j = 0; j < count; j++) {
            for (size_t l = 0; l < count; l += 2) {
                failed += check_gemm(dims[i], dims[j], dims[l], 1);
            }
        }
    }
    CHECK(failed == 0);

    // k past one accumulation pass, so C is reloaded into ZA; and splits
    // across threads by rows and by columns, more threads than blocks, and
    // more threads than the pool has helpers for.
    static const size_t shapes[][4] = {
        {33, 47, 257, 1},  {33, 47, 600, 2},   {8, 300, 513, 2},
        {300, 8, 513, 3},  {130, 140, 700, 4}, {16, 1024, 129, 2},
        {200, 77, 17, 16}, {3, 5, 7, 16},      {97, 1, 1025, 2},
        {1, 97, 1025, 2},  {100, 100, 1, 0},   {64, 2000, 3, 0},
        {2048, 24, 5120, 0},
        {300, 200, 9, 4},  {77, 130, 16, 3},
        // Partial bottom row blocks (16, 17, 31) across multiple k passes
        // (k > KC_DEEP=4096) with non-multiple-of-32 k to exercise accumulate
        // C load/store and pack_a_32 + tail composition.
        {48, 65, 4101, 1}, {49, 65, 4101, 1}, {63, 65, 4101, 2},
    };
    failed = 0;
    for (size_t s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
        failed += check_gemm(shapes[s][0], shapes[s][1], shapes[s][2],
                             (uint32_t)shapes[s][3]);
    }
    CHECK(failed == 0);

    // A whole product whose B is small enough for the call to run a part's
    // blocks as one range, so a panel of B is packed once for all of them. The
    // ranges are cut from the block count, which leaves parts of one row block
    // more than others, a last block of rows past the end, and blocks split
    // across ten threads; every entry is checked, so a block claimed twice
    // fails on its values and a block nobody computed stays NAN. The last of
    // these splits the columns instead, since m is under n.
    static const size_t merged[][4] = {
        {1000, 1000, 1000, 0}, {1100, 900, 700, 0}, {1100, 900, 700, 3},
        {1100, 900, 700, 7},   {1100, 900, 700, 10}, {900, 1100, 700, 0},
        // Columns cut into strips of unequal width, and a k that goes in more
        // than one pass, with the last block of rows and columns past the end.
        {700, 700, 900, 0},    {512, 1024, 700, 2},  {96, 1600, 1200, 3},
        // A last part of 16 rows or fewer, which takes the wide path, so the
        // parts must not meet over a shared panel of B.
        {48, 48, 1000, 0},     {48, 48, 1000, 2},    {40, 40, 600, 2},
        {304, 304, 1000, 10},
        // Panels of B packed a whole panel ahead of the multiply: an n that
        // takes whole panels, one whose last panel is narrower than the rest,
        // a k that goes in one pass and one that goes in two, and more threads
        // than there are engines to meet at the panels.
        {2048, 1024, 2048, 0}, {1100, 1100, 2100, 0}, {512, 1024, 8192, 0},
        {2048, 1024, 2048, 5}, {2048, 1024, 2048, BM_SME_MAX_THREADS},
        // A B too narrow for the panel ahead.
        {2048, 512, 2048, 0},
    };
    failed = 0;
    for (size_t s = 0; s < sizeof merged / sizeof merged[0]; s++) {
        failed += check_gemm(merged[s][0], merged[s][1], merged[s][2],
                             (uint32_t)merged[s][3]);
    }
    CHECK(failed == 0);

    // A cut by rows whose blocks do not divide evenly between the parts, which
    // gives one part a block more than another: at a last part of one block or
    // two, and with a k that goes in one pass and one that goes in two.
    static const size_t shared[][4] = {
        {96, 96, 64, 2},    {1500, 96, 64, 2},  {1500, 96, 64, 3},
        {1500, 64, 64, 16}, {97, 96, 65, 2},    {150, 64, 5200, 2},
    };
    failed = 0;
    for (size_t s = 0; s < sizeof shared / sizeof shared[0]; s++) {
        failed += check_gemm(shared[s][0], shared[s][1], shared[s][2],
                             (uint32_t)shared[s][3]);
    }
    CHECK(failed == 0);

    // A B past 32 MiB, where the panels of B are packed a whole panel ahead of
    // the multiply as well, at both ends of the thread count: too large to give
    // every entry of C a reference, so a few rows and columns are checked.
    failed = 0;
    failed += check_gemm_sampled(1024, 1024, 8256, 2);
    failed += check_gemm_sampled(1024, 1024, 8256, BM_SME_MAX_THREADS - 1);
    failed += check_gemm_sampled(1024, 1024, 8256, BM_SME_MAX_THREADS);
    // Single-pass two-engine dynamic row claiming with startup helpers: even
    // and odd dimensions with and without the 128-column initial ramp-up strip,
    // plus upper thread-count bounds (BM_SME_MAX_THREADS - 1 uses the multi-
    // part ring buffer; BM_SME_MAX_THREADS leaves no thread for a packer).
    failed += check_gemm_sampled(1500, 1500, 1500, 2);
    failed += check_gemm_sampled(1501, 1503, 1501, 2);
    failed += check_gemm_sampled(1536, 1536, 1536, 2);
    failed += check_gemm_sampled(2000, 1024, 1500, 2);
    failed += check_gemm_sampled(1500, 1500, 1500, BM_SME_MAX_THREADS - 1);
    failed += check_gemm_sampled(1500, 1500, 1500, BM_SME_MAX_THREADS);
    // Multi-pass and multi-part ring-buffer pack-ahead with one odd row block
    // (31 blocks = 15*2 + 1 and 10*3 + 1), alternating the remainder block
    // across strips.
    failed += check_gemm_sampled(991, 1025, 4100, 2);
    failed += check_gemm_sampled(991, 1025, 4100, 3);
    failed += check_gemm_sampled(991, 1025, 2050, 3);
    // Wide rectangular shapes (m < n) reaching row-split pack-ahead, lowered
    // column/flop thresholds, small-m column-cut guards, multi-pass wide, and
    // upper thread-count bounds (including a tail <= TILE fallback).
    failed += check_gemm_sampled(257, 2051, 2049, 0);
    failed += check_gemm_sampled(257, 2051, 2049, 9);
    failed += check_gemm_sampled(513, 2053, 1027, 2);
    failed += check_gemm_sampled(1003, 1501, 1005, 2);
    failed += check_gemm_sampled(1003, 1501, 1005, BM_SME_MAX_THREADS - 1);
    failed += check_gemm_sampled(1003, 1501, 1005, BM_SME_MAX_THREADS);
    failed += check_gemm_sampled(1001, 771, 1401, 2);
    failed += check_gemm_sampled(129, 2051, 1027, 2);
    failed += check_gemm_sampled(129, 2051, 1027, BM_SME_MAX_THREADS - 1);
    failed += check_gemm_sampled(129, 2051, 1027, BM_SME_MAX_THREADS);
    failed += check_gemm(17, 1027, 1025, 2);
    failed += check_gemm_sampled(129, 1027, 4101, 2);
    failed += check_gemm_sampled(255, 2051, 2049, 2);
    failed += check_gemm_sampled(257, 1025, 4100, 2);
    // Tall rectangular shapes reaching the two-slot NEON macro-block pipeline:
    // odd m/n/k with partial bottom macro-blocks and partial tail strips, near
    // AHEAD_MIN_COLS, multi-strip 2049x2047 B, multi-pass k > kc (2 and 3
    // passes), large-B multi-column-group (B > 16 MiB), combined multi-pass
    // plus multi-column-group, and upper thread-count bounds.
    failed += check_gemm_sampled(3105, 1027, 1029, 0);
    failed += check_gemm_sampled(4097, 1025, 1027, 2);
    failed += check_gemm_sampled(4097, 1025, 1027, BM_SME_MAX_THREADS - 1);
    failed += check_gemm_sampled(4097, 1025, 1027, BM_SME_MAX_THREADS);
    failed += check_gemm_sampled(4112, 769, 1025, 2);
    failed += check_gemm_sampled(4097, 769, 513, 2);
    failed += check_gemm_sampled(3201, 2049, 2001, 2);
    failed += check_gemm_sampled(3105, 771, 4101, 2);
    failed += check_gemm_sampled(3105, 771, 8203, 2);
    failed += check_gemm_sampled(3105, 2203, 2049, 2);
    failed += check_gemm_sampled(3105, 2203, 2049, BM_SME_MAX_THREADS - 1);
    failed += check_gemm_sampled(3105, 2203, 2049, BM_SME_MAX_THREADS);
    failed += check_gemm_sampled(3105, 2103, 4101, 2);
    failed += check_gemm_sampled(3105, 771, 4101, BM_SME_MAX_THREADS - 1);
    failed += check_gemm_sampled(3105, 771, 4101, BM_SME_MAX_THREADS);
    // Wide single-pass L2-resident A above AHEAD_BLOCKS (dyn_wide_l2) and
    // wide large-A large-B falling onto tall column groups.
    failed += check_gemm_sampled(3105, 3137, 1029, 2);
    failed += check_gemm_sampled(3105, 3137, 1029, BM_SME_MAX_THREADS - 1);
    failed += check_gemm_sampled(3105, 3137, 1029, BM_SME_MAX_THREADS);
    failed += check_gemm_sampled(3105, 3137, 2753, 2);
    // Unpacked-B thin-m shapes covering 2x2-only (tail == 0 or 17..31), mixed
    // 2x2 + 1x4 wide tail (tail 1..16), wide m = 65..80, multi-k passes
    // across THIN_UNPACKED_KC = 512, small-n 2-thread, large-B all-P-core,
    // explicit 1/2/max threads, and per-thread fallback past THIN_A_MAX_FLOATS.
    failed += check_gemm(17, 131, 515, 0);
    failed += check_gemm(23, 195, 513, 1);
    failed += check_gemm(32, 97, 520, 2);
    failed += check_gemm(33, 133, 517, 0);
    failed += check_gemm(40, 199, 600, 0);
    failed += check_gemm(48, 129, 513, 2);
    failed += check_gemm(49, 131, 515, 0);
    failed += check_gemm(64, 133, 513, 0);
    failed += check_gemm(70, 199, 517, 0);
    failed += check_gemm(79, 135, 515, 0);
    failed += check_gemm(80, 193, 513, BM_SME_MAX_THREADS);
    failed += check_gemm_sampled(23, 2051, 1029, 0);
    failed += check_gemm_sampled(23, 2051, 1029, BM_SME_MAX_THREADS);
    failed += check_gemm_sampled(40, 2053, 1027, 0);
    failed += check_gemm_sampled(40, 2053, 1027, BM_SME_MAX_THREADS);
    failed += check_gemm_sampled(64, 1539, 1025, 0);
    failed += check_gemm_sampled(70, 2051, 785, 0);
    failed += check_gemm_sampled(23, 67, 131100, 2);
    // Narrow-n multi-pass macro-block pipeline (n in 128..767, k > kc):
    // single-strip double-buffered B (2 and 3 passes, including m < n wide
    // split and small 4-5 block counts), multi-strip single-buffered B, and
    // explicit upper thread counts.
    failed += check_gemm_sampled(791, 186, 7494, 2);
    failed += check_gemm_sampled(129, 131, 4101, 2);
    failed += check_gemm_sampled(152, 300, 4486, 2);
    failed += check_gemm_sampled(513, 161, 8203, 2);
    failed += check_gemm_sampled(1201, 401, 7326, 2);
    failed += check_gemm_sampled(1029, 280, 7953, 2);
    failed += check_gemm_sampled(513, 515, 8203, 2);
    failed += check_gemm_sampled(791, 186, 7494, BM_SME_MAX_THREADS - 1);
    failed += check_gemm_sampled(791, 186, 7494, BM_SME_MAX_THREADS);
    failed += check_gemm_sampled(152, 300, 4486, BM_SME_MAX_THREADS);
    failed += check_gemm_sampled(80, 1024, 1024, 0);
    failed += check_gemm_sampled(80, 1280, 1024, 0);
    failed += check_gemm_sampled(195, 364, 5803, 0);
    failed += check_gemm_sampled(200, 767, 4100, 0);
    failed += check_gemm_sampled(384, 767, 4100, 0);
    // Sub-2 Gflop dynamic pack-ahead with un-doubled strips (0.75..2 Gflop)
    // and widened dyn_wide_l2 (> 64 blocks/part, C >= STREAM_C, k <= KCMAX).
    failed += check_gemm_sampled(769, 771, 767, 0);
    failed += check_gemm_sampled(558, 1417, 556, 0);
    failed += check_gemm_sampled(900, 1100, 700, 2);
    failed += check_gemm_sampled(1100, 900, 700, BM_SME_MAX_THREADS);
    failed += check_gemm_sampled(4129, 4161, 513, 2);
    failed += check_gemm_sampled(4129, 4161, 513, BM_SME_MAX_THREADS);
    CHECK(failed == 0);

    float c[6] = {1, 2, 3, 4, 5, 6};
    CHECK(bm_sme_sgemm(2, 3, 0, NULL, NULL, c, 1) == BM_OK);
    for (int i = 0; i < 6; i++) {
        CHECK(c[i] == 0.0f);
    }
    float a[4] = {1, 2, 3, 4}, b[4] = {1, 0, 0, 1};
    c[0] = 9.0f;
    CHECK(bm_sme_sgemm(0, 2, 2, a, b, c, 1) == BM_OK);
    CHECK(bm_sme_sgemm(2, 0, 2, a, b, c, 1) == BM_OK);
    CHECK(c[0] == 9.0f);
    CHECK(bm_sme_sgemm(2, 2, 2, NULL, b, c, 1) == BM_ERR_ARG);
    CHECK(bm_sme_sgemm(2, 2, 2, a, NULL, c, 1) == BM_ERR_ARG);
    CHECK(bm_sme_sgemm(2, 2, 2, a, b, NULL, 1) == BM_ERR_ARG);
    CHECK(bm_sme_sgemm(2, 2, 2, a, b, c, BM_SME_MAX_THREADS + 1) ==
          BM_ERR_RANGE);
    CHECK(bm_sme_sgemm(SIZE_MAX / 2, 4, 4, a, b, c, 1) == BM_ERR_RANGE);
    CHECK(c[0] == 9.0f);
    CHECK(bm_sme_sgemm(2, 2, 2, a, b, c, 1) == BM_OK);
    CHECK(c[0] == 1.0f && c[1] == 2.0f && c[2] == 3.0f && c[3] == 4.0f);

    CHECK(bm_sme_sgemm_default_threads(16, 16, 16) == 1);
    CHECK(bm_sme_sgemm_default_threads(4096, 4096, 4096) >= 1);
    CHECK(bm_sme_sgemm_default_threads(4096, 4096, 4096) <= BM_SME_MAX_THREADS);
    // A narrow B over many rows is bound by transposing A and takes more than
    // one thread per engine.
    CHECK(bm_sme_sgemm_default_threads(2048, 24, 5120) > 2);
    // Unpacked-B thin-m shapes with large B and enough column blocks take all
    // performance cores; narrow n stays on two threads.
    CHECK(bm_sme_sgemm_default_threads(23, 7109, 7126) > 2);
    CHECK(bm_sme_sgemm_default_threads(40, 4045, 2253) > 2);
    CHECK(bm_sme_sgemm_default_threads(48, 512, 1024) == 2);
    CHECK(bm_sme_sgemm_default_threads(80, 1024, 1024) == 2);
    CHECK(bm_sme_sgemm_default_threads(80, 1280, 1024) > 2);
}

// Every product of 1..17 on every side: the range the NEON loops take at one
// tile or less, and the shapes just past it that go back to the packed engine,
// each against a float64 reference.
static void test_gemm_tiny(void)
{
    int failed = 0;
    for (size_t m = 1; m <= 17 && !failed; m++) {
        for (size_t n = 1; n <= 17 && !failed; n++) {
            for (size_t k = 1; k <= 17; k++) {
                failed += check_gemm(m, n, k, 1);
            }
        }
    }
    CHECK(failed == 0);
    // The route is picked by shape, so a thread count either side of the
    // boundary has to give the same product and the same error rules.
    CHECK(check_gemm(16, 16, 16, 0) == 0);
    CHECK(check_gemm(16, 16, 16, 2) == 0);
    CHECK(check_gemm(16, 16, 16, BM_SME_MAX_THREADS) == 0);
    CHECK(check_gemm(17, 17, 17, 0) == 0);
    CHECK(check_gemm(17, 17, 17, 2) == 0);
    CHECK(check_gemm(1, 1, 16, 1) == 0);
    CHECK(check_gemm(16, 1, 1, 1) == 0);
    CHECK(check_gemm(1, 16, 1, 1) == 0);
    // A k of 0 on the same route, and an m or n of 0, still write zeros and
    // nothing.
    CHECK(check_gemm(16, 16, 0, 1) == 0);
    CHECK(check_gemm(1, 1, 0, 1) == 0);
    CHECK(check_gemm(0, 16, 16, 1) == 0);
    CHECK(check_gemm(16, 0, 16, 1) == 0);
}

// One part of a pool call: long enough that no helper can have finished by the
// time a call that does not wait for them returns.
typedef struct pool_probe {
    uint32_t runs;
    unsigned char written[BM_SME_MAX_THREADS];
} pool_probe;

static void pool_part(void *ctx, uint32_t index)
{
    pool_probe *probe = ctx;
    const uint64_t until = bm_cpu_now_ns() + 200000;
    while (bm_cpu_now_ns() < until) {
    }
    probe->written[index] = 1;
    __atomic_fetch_add(&probe->runs, 1, __ATOMIC_RELEASE);
}

// A pool call returns only once every part it started has finished. A caller
// that stopped waiting would give back a product whose rows are still being
// written and free the buffers the helpers are reading.
static void test_pool_join(void)
{
    for (uint32_t parts = 2; parts <= 5; parts++) {
        pool_probe probe;
        memset(&probe, 0, sizeof probe);
        bm_sme_pool_run(pool_part, &probe, parts);
        CHECK(__atomic_load_n(&probe.runs, __ATOMIC_ACQUIRE) == parts);
        uint32_t written = 0;
        for (uint32_t i = 0; i < parts; i++) {
            written += probe.written[i];
        }
        CHECK(written == parts);
    }
}

// What a part saw the pool report about its own run, and what it did with it.
typedef struct barrier_probe {
    bm_sme_barrier bar;
    uint32_t parts;   // the part count the run was asked for
    uint32_t at_once; // the report the run gave, read by every part
    uint32_t rounds;
    uint32_t met;     // waits on the barrier, all parts together
    uint32_t skipped; // parts that found the run serial and packed alone
} barrier_probe;

// A part that meets the others between rounds, as the parts of a product that
// share one panel of B do. It only ever waits on the barrier when the run
// reported every part running: a part the run walked after the others would
// wait for somebody who has already finished.
static void barrier_part(void *ctx, uint32_t index)
{
    barrier_probe *probe = ctx;
    (void)index;
    if (probe->at_once != probe->parts) {
        __atomic_fetch_add(&probe->skipped, 1, __ATOMIC_RELAXED);
        return;
    }
    for (uint32_t r = 0; r < probe->rounds; r++) {
        bm_sme_barrier_wait(&probe->bar);
        __atomic_fetch_add(&probe->met, 1, __ATOMIC_RELAXED);
        bm_sme_barrier_wait(&probe->bar);
    }
}

// The same run started from inside a part of another: the pool's parts all
// belong to the outer call, so the inner one reports itself serial, and its
// parts must pack alone rather than wait for a part that will never run.
static void nested_barrier_part(void *ctx, uint32_t index)
{
    barrier_probe *probe = ctx;
    if (index == 0) {
        bm_sme_pool_run_report(barrier_part, probe, probe->parts,
                               &probe->at_once);
    }
}

// A run of parts that all run at once reports that, and the parts meet at the
// barrier without losing each other. A run started from inside a part of it
// reports itself serial instead of waiting for threads it cannot have, and its
// parts pack alone, which is what keeps a barrier from deadlocking.
static void test_pool_barrier(void)
{
    for (uint32_t parts = 2; parts <= 5; parts++) {
        barrier_probe probe = {.parts = parts, .rounds = 4};
        bm_sme_barrier_init(&probe.bar, parts);
        bm_sme_pool_run_report(barrier_part, &probe, parts, &probe.at_once);
        CHECK(probe.at_once == parts);
        // One count each round, and two waits: a part left behind at any of
        // the waits would change the count or never return.
        CHECK(probe.met == parts * probe.rounds);
        CHECK(probe.bar.state >> BM_SME_BARRIER_ROUND_SHIFT ==
              (uint64_t)probe.rounds * 2);
        CHECK(probe.skipped == 0);

        barrier_probe nested = {.parts = parts, .rounds = 4};
        bm_sme_barrier_init(&nested.bar, parts);
        bm_sme_pool_run(nested_barrier_part, &nested, 2);
        CHECK(nested.at_once == 1);
        CHECK(nested.met == 0);
        CHECK(nested.skipped == parts);
    }
}

// A product the pool runs on the calling thread alone, one part after another,
// packs its own panel of B for each part. That is the path a call takes when
// the helpers belong to another caller, and it must neither deadlock on the
// barrier the parts meet at when they share a panel nor change an entry of C.
typedef struct nested_gemm {
    size_t m, n, k;
    uint32_t threads;
    int long_k;
    int failed;
} nested_gemm;

static void nested_gemm_part(void *ctx, uint32_t index)
{
    nested_gemm *job = ctx;
    if (index == 0) {
        // This part holds the pool, so the product here has no helpers of its
        // own and runs its parts in order.
        job->failed = job->long_k
                          ? check_gemm_sampled(job->m, job->n, job->k,
                                               job->threads)
                          : check_gemm(job->m, job->n, job->k, job->threads);
    }
}

static void test_gemm_pool_busy(void)
{
    nested_gemm runs = {.m = 1000, .n = 1000, .k = 1000, .threads = 2};
    bm_sme_pool_run(nested_gemm_part, &runs, 2);
    CHECK(runs.failed == 0);
    // The same at sizes whose pack of B has a thread of its own (single-pass
    // ramp-up with startup helpers, multi-pass odd-block ring buffer, and
    // BM_SME_MAX_THREADS - 1), which the serial run must fall back cleanly on.
    nested_gemm ahead = {.m = 1500,
                         .n = 1500,
                         .k = 1500,
                         .threads = 2,
                         .long_k = 1};
    bm_sme_pool_run(nested_gemm_part, &ahead, 2);
    CHECK(ahead.failed == 0);
    nested_gemm multipass = {.m = 991,
                             .n = 1025,
                             .k = 4100,
                             .threads = 2,
                             .long_k = 1};
    bm_sme_pool_run(nested_gemm_part, &multipass, 2);
    CHECK(multipass.failed == 0);
    nested_gemm maxm1 = {.m = 1500,
                         .n = 1500,
                         .k = 1500,
                         .threads = BM_SME_MAX_THREADS - 1,
                         .long_k = 1};
    bm_sme_pool_run(nested_gemm_part, &maxm1, 2);
    CHECK(maxm1.failed == 0);
    nested_gemm wide = {.m = 513,
                        .n = 2053,
                        .k = 1027,
                        .threads = 2,
                        .long_k = 1};
    bm_sme_pool_run(nested_gemm_part, &wide, 2);
    CHECK(wide.failed == 0);
    nested_gemm tall = {.m = 3105,
                        .n = 1027,
                        .k = 1029,
                        .threads = 2,
                        .long_k = 1};
    bm_sme_pool_run(nested_gemm_part, &tall, 2);
    CHECK(tall.failed == 0);
    nested_gemm tall_mp = {.m = 3105,
                           .n = 771,
                           .k = 4101,
                           .threads = 2,
                           .long_k = 1};
    bm_sme_pool_run(nested_gemm_part, &tall_mp, 2);
    CHECK(tall_mp.failed == 0);
    nested_gemm tall_bigb = {.m = 3105,
                             .n = 2203,
                             .k = 2049,
                             .threads = 2,
                             .long_k = 1};
    bm_sme_pool_run(nested_gemm_part, &tall_bigb, 2);
    CHECK(tall_bigb.failed == 0);
    nested_gemm wide_l2 = {.m = 3105,
                           .n = 3137,
                           .k = 1029,
                           .threads = 2,
                           .long_k = 1};
    bm_sme_pool_run(nested_gemm_part, &wide_l2, 2);
    CHECK(wide_l2.failed == 0);
    nested_gemm col_wide = {.m = 129,
                            .n = 2051,
                            .k = 1027,
                            .threads = 2,
                            .long_k = 1};
    bm_sme_pool_run(nested_gemm_part, &col_wide, 2);
    CHECK(col_wide.failed == 0);
    nested_gemm thin_unp = {.m = 40,
                            .n = 2053,
                            .k = 1027,
                            .threads = 0,
                            .long_k = 1};
    bm_sme_pool_run(nested_gemm_part, &thin_unp, 2);
    CHECK(thin_unp.failed == 0);
    nested_gemm narrow_2b = {.m = 791,
                             .n = 186,
                             .k = 7494,
                             .threads = 2,
                             .long_k = 1};
    bm_sme_pool_run(nested_gemm_part, &narrow_2b, 2);
    CHECK(narrow_2b.failed == 0);
    nested_gemm narrow_ms = {.m = 1201,
                             .n = 401,
                             .k = 7326,
                             .threads = 2,
                             .long_k = 1};
    bm_sme_pool_run(nested_gemm_part, &narrow_ms, 2);
    CHECK(narrow_ms.failed == 0);
    nested_gemm wide_hugec = {.m = 4129,
                              .n = 4161,
                              .k = 513,
                              .threads = 2,
                              .long_k = 1};
    bm_sme_pool_run(nested_gemm_part, &wide_hugec, 2);
    CHECK(wide_hugec.failed == 0);
}

typedef struct concurrent_gemm {
    size_t m, n, k;
    uint32_t threads;
    uint32_t seed;
    int failed;
} concurrent_gemm;

static void *concurrent_gemm_main(void *arg)
{
    concurrent_gemm *job = arg;
    job->failed =
        check_gemm_sampled_seeded(job->m, job->n, job->k, job->threads,
                                  job->seed);
    return NULL;
}

static void test_gemm_concurrent(void)
{
    concurrent_gemm jobs[12] = {
        {.m = 1500, .n = 1500, .k = 1500, .threads = 2, .seed = 101},
        {.m = 1501, .n = 1503, .k = 1501, .threads = 2, .seed = 202},
        {.m = 991, .n = 1025, .k = 4100, .threads = 2, .seed = 303},
        {.m = 513, .n = 2053, .k = 1027, .threads = 2, .seed = 404},
        {.m = 3105, .n = 1027, .k = 1029, .threads = 2, .seed = 505},
        {.m = 3105, .n = 771, .k = 4101, .threads = 2, .seed = 606},
        {.m = 3105, .n = 2203, .k = 2049, .threads = 2, .seed = 707},
        {.m = 129, .n = 2051, .k = 1027, .threads = 2, .seed = 808},
        {.m = 40, .n = 2053, .k = 1027, .threads = 0, .seed = 909},
        {.m = 791, .n = 186, .k = 7494, .threads = 2, .seed = 1010},
        {.m = 1201, .n = 401, .k = 7326, .threads = 2, .seed = 1111},
        {.m = 4129, .n = 4161, .k = 513, .threads = 2, .seed = 1212},
    };
    pthread_t threads[12];
    for (size_t i = 0; i < 12; i++) {
        CHECK(pthread_create(&threads[i], NULL, concurrent_gemm_main,
                             &jobs[i]) == 0);
    }
    for (size_t i = 0; i < 12; i++) {
        CHECK(pthread_join(threads[i], NULL) == 0);
        CHECK(jobs[i].failed == 0);
    }
}

int main(void)
{
    if (!bm_sme_present()) {
        fprintf(stderr, "no SME2 on this CPU\n");
        return 77;
    }
    CHECK(bm_sme_vector_bytes() == 64);
    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
        for (size_t offset = 0; offset < 4; offset++) {
            test_streams(sizes[s], offset);
        }
    }
    test_saxpy_negative_zero();
    test_sdot_exact();
    test_gemm();
    test_gemm_tiny();
    test_pool_join();
    test_pool_barrier();
    test_gemm_pool_busy();
    test_gemm_concurrent();
    if (failures != 0) {
        fprintf(stderr, "%d checks failed\n", failures);
        return 1;
    }
    printf("sme: all checks passed\n");
    return 0;
}
