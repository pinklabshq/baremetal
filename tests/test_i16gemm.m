// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/sme.h>

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

#define CANARY 32
#define CANARY_I16 ((int16_t)0x5a5a)
#define CANARY_I32 ((int32_t)0x5a5a5a5a)
#define CANARY_I64 ((int64_t)0x5a5a5a5a5a5a5a5aLL)
#define POISON_I32 ((int32_t)0xdeadbeef)
#define POISON_I64 ((int64_t)0xdeadbeefcafebabeULL)

static uint32_t next_word(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static int16_t rand_full_i16(uint32_t *state)
{
    return (int16_t)(next_word(state) & 0xffffu);
}

static int16_t rand_bounded_i16(uint32_t *state, int max_abs)
{
    const uint32_t span = (uint32_t)(2 * max_abs + 1);
    return (int16_t)((int)(next_word(state) % span) - max_abs);
}

static int max_abs_for_f32_exact(size_t k)
{
    if (k == 0) {
        return 127;
    }
    const double lim = floor(sqrt(16777215.0 / (double)k));
    int v = (int)lim;
    if (v < 1) {
        v = 1;
    }
    if (v > 127) {
        v = 127;
    }
    return v;
}

typedef struct guarded_i16 {
    int16_t *base;
    int16_t *p;
    size_t n;
} guarded_i16;

static guarded_i16 guarded_alloc_i16(size_t n, size_t offset)
{
    guarded_i16 g;
    g.n = n;
    g.base = malloc((n + 2 * CANARY + offset) * sizeof(int16_t));
    g.p = g.base + CANARY + offset;
    for (size_t i = 0; i < CANARY; i++) {
        g.p[-1 - (ptrdiff_t)i] = CANARY_I16;
        g.p[n + i] = CANARY_I16;
    }
    return g;
}

static int guarded_intact_i16(const guarded_i16 *g)
{
    for (size_t i = 0; i < CANARY; i++) {
        if (g->p[-1 - (ptrdiff_t)i] != CANARY_I16 ||
            g->p[g->n + i] != CANARY_I16) {
            return 0;
        }
    }
    return 1;
}

typedef struct guarded_i32 {
    int32_t *base;
    int32_t *p;
    size_t n;
} guarded_i32;

static guarded_i32 guarded_alloc_i32(size_t n, size_t offset)
{
    guarded_i32 g;
    g.n = n;
    g.base = malloc((n + 2 * CANARY + offset) * sizeof(int32_t));
    g.p = g.base + CANARY + offset;
    for (size_t i = 0; i < CANARY; i++) {
        g.p[-1 - (ptrdiff_t)i] = CANARY_I32;
        g.p[n + i] = CANARY_I32;
    }
    return g;
}

static int guarded_intact_i32(const guarded_i32 *g)
{
    for (size_t i = 0; i < CANARY; i++) {
        if (g->p[-1 - (ptrdiff_t)i] != CANARY_I32 ||
            g->p[g->n + i] != CANARY_I32) {
            return 0;
        }
    }
    return 1;
}

typedef struct guarded_i64 {
    int64_t *base;
    int64_t *p;
    size_t n;
} guarded_i64;

static guarded_i64 guarded_alloc_i64(size_t n, size_t offset)
{
    guarded_i64 g;
    g.n = n;
    g.base = malloc((n + 2 * CANARY + offset) * sizeof(int64_t));
    g.p = g.base + CANARY + offset;
    for (size_t i = 0; i < CANARY; i++) {
        g.p[-1 - (ptrdiff_t)i] = CANARY_I64;
        g.p[n + i] = CANARY_I64;
    }
    return g;
}

static int guarded_intact_i64(const guarded_i64 *g)
{
    for (size_t i = 0; i < CANARY; i++) {
        if (g->p[-1 - (ptrdiff_t)i] != CANARY_I64 ||
            g->p[g->n + i] != CANARY_I64) {
            return 0;
        }
    }
    return 1;
}

static int64_t ref_dot_i64(const int16_t *a_row, const int16_t *b_col,
                           size_t ldb, size_t k)
{
    int64_t sum = 0;
    for (size_t p = 0; p < k; p++) {
        sum += (int64_t)a_row[p] * (int64_t)b_col[p * ldb];
    }
    return sum;
}

static int32_t wrap_i32_from_i64(int64_t v)
{
    return (int32_t)(uint32_t)(uint64_t)v;
}

static int check_both_full(size_t m, size_t n, size_t k, uint32_t threads,
                           uint32_t seed)
{
    guarded_i16 a = guarded_alloc_i16(m * k, 1);
    guarded_i16 b = guarded_alloc_i16(k * n, 3);
    guarded_i32 c32 = guarded_alloc_i32(m * n, 1);
    guarded_i64 c64 = guarded_alloc_i64(m * n, 1);
    for (size_t i = 0; i < m * k; i++) {
        a.p[i] = rand_full_i16(&seed);
    }
    for (size_t i = 0; i < k * n; i++) {
        b.p[i] = rand_full_i16(&seed);
    }
    for (size_t i = 0; i < m * n; i++) {
        c32.p[i] = POISON_I32;
        c64.p[i] = POISON_I64;
    }
    int failed = bm_sme_i16gemm_i32(m, n, k, a.p, b.p, c32.p, threads) != BM_OK;
    failed |= bm_sme_i16gemm_i64(m, n, k, a.p, b.p, c64.p, threads) != BM_OK;
    for (size_t i = 0; i < m && !failed; i++) {
        for (size_t j = 0; j < n; j++) {
            const int64_t want64 = ref_dot_i64(a.p + i * k, b.p + j, n, k);
            const int32_t want32 = wrap_i32_from_i64(want64);
            if (c32.p[i * n + j] != want32) {
                fprintf(stderr,
                        "i16gemm_i32 %zux%zux%zu t=%u: C[%zu][%zu]=%d want=%d\n",
                        m, n, k, threads, i, j, c32.p[i * n + j], want32);
                failed = 1;
                break;
            }
            if (c64.p[i * n + j] != want64) {
                fprintf(
                    stderr,
                    "i16gemm_i64 %zux%zux%zu t=%u: C[%zu][%zu]=%lld want=%lld\n",
                    m, n, k, threads, i, j, (long long)c64.p[i * n + j],
                    (long long)want64);
                failed = 1;
                break;
            }
        }
    }
    failed |= !guarded_intact_i16(&a) || !guarded_intact_i16(&b) ||
              !guarded_intact_i32(&c32) || !guarded_intact_i64(&c64);
    free(a.base);
    free(b.base);
    free(c32.base);
    free(c64.base);
    return failed;
}

static int check_both_sampled(size_t m, size_t n, size_t k, uint32_t threads,
                              uint32_t seed)
{
    guarded_i16 a = guarded_alloc_i16(m * k, 1);
    guarded_i16 b = guarded_alloc_i16(k * n, 3);
    guarded_i32 c32 = guarded_alloc_i32(m * n, 1);
    guarded_i64 c64 = guarded_alloc_i64(m * n, 1);
    for (size_t i = 0; i < m * k; i++) {
        a.p[i] = rand_full_i16(&seed);
    }
    for (size_t i = 0; i < k * n; i++) {
        b.p[i] = rand_full_i16(&seed);
    }
    for (size_t i = 0; i < m * n; i++) {
        c32.p[i] = POISON_I32;
        c64.p[i] = POISON_I64;
    }
    int failed = bm_sme_i16gemm_i32(m, n, k, a.p, b.p, c32.p, threads) != BM_OK;
    failed |= bm_sme_i16gemm_i64(m, n, k, a.p, b.p, c64.p, threads) != BM_OK;
    const size_t rows[] = {
        0,
        1,
        7 < m ? 7 : m - 1,
        8 < m ? 8 : m - 1,
        15 < m ? 15 : m - 1,
        16 < m ? 16 : m - 1,
        31 < m ? 31 : m - 1,
        32 < m ? 32 : m - 1,
        m / 2 > 0 ? m / 2 - 1 : 0,
        m / 2,
        m > 33 ? m - 33 : 0,
        m > 17 ? m - 17 : 0,
        m > 2 ? m - 2 : 0,
        m - 1,
    };
    const size_t cols[] = {
        0,
        1,
        7 < n ? 7 : n - 1,
        8 < n ? 8 : n - 1,
        15 < n ? 15 : n - 1,
        16 < n ? 16 : n - 1,
        31 < n ? 31 : n - 1,
        32 < n ? 32 : n - 1,
        63 < n ? 63 : n - 1,
        64 < n ? 64 : n - 1,
        127 < n ? 127 : n - 1,
        128 < n ? 128 : n - 1,
        n / 2 > 0 ? n / 2 - 1 : 0,
        n / 2,
        n > 65 ? n - 65 : 0,
        n > 33 ? n - 33 : 0,
        n > 17 ? n - 17 : 0,
        n > 2 ? n - 2 : 0,
        n - 1,
    };
    for (size_t r = 0; r < sizeof rows / sizeof rows[0] && !failed; r++) {
        const size_t i = rows[r] < m ? rows[r] : m - 1;
        for (size_t s = 0; s < sizeof cols / sizeof cols[0]; s++) {
            const size_t j = cols[s] < n ? cols[s] : n - 1;
            const int64_t want64 = ref_dot_i64(a.p + i * k, b.p + j, n, k);
            const int32_t want32 = wrap_i32_from_i64(want64);
            if (c32.p[i * n + j] != want32 || c64.p[i * n + j] != want64) {
                fprintf(stderr,
                        "i16gemm sampled %zux%zux%zu t=%u: C[%zu][%zu] "
                        "i32=%d (want %d) i64=%lld (want %lld)\n",
                        m, n, k, threads, i, j, c32.p[i * n + j], want32,
                        (long long)c64.p[i * n + j], (long long)want64);
                failed = 1;
                break;
            }
        }
    }
    failed |= !guarded_intact_i16(&a) || !guarded_intact_i16(&b) ||
              !guarded_intact_i32(&c32) || !guarded_intact_i64(&c64);
    free(a.base);
    free(b.base);
    free(c32.base);
    free(c64.base);
    return failed;
}

static void test_arguments(void)
{
    int32_t c32[6] = {1, 2, 3, 4, 5, 6};
    int64_t c64[6] = {1, 2, 3, 4, 5, 6};
    CHECK(bm_sme_i16gemm_i32(2, 3, 0, NULL, NULL, c32, 1) == BM_OK);
    CHECK(bm_sme_i16gemm_i64(2, 3, 0, NULL, NULL, c64, 1) == BM_OK);
    for (int i = 0; i < 6; i++) {
        CHECK(c32[i] == 0);
        CHECK(c64[i] == 0);
    }
    for (int i = 0; i < 6; i++) {
        c32[i] = 77;
        c64[i] = 77;
    }
    CHECK(bm_sme_i16gemm_i32(2, 3, 0, NULL, NULL, c32, 4) == BM_OK);
    CHECK(bm_sme_i16gemm_i64(2, 3, 0, NULL, NULL, c64, 4) == BM_OK);
    for (int i = 0; i < 6; i++) {
        CHECK(c32[i] == 0);
        CHECK(c64[i] == 0);
    }

    int16_t a[4] = {-32768, 2, 3, 32767};
    int16_t b[4] = {1, 0, 0, 1};
    c32[0] = 999;
    c64[0] = 999;
    CHECK(bm_sme_i16gemm_i32(0, 2, 2, a, b, c32, 1) == BM_OK);
    CHECK(bm_sme_i16gemm_i32(2, 0, 2, a, b, c32, 1) == BM_OK);
    CHECK(bm_sme_i16gemm_i64(0, 2, 2, a, b, c64, 1) == BM_OK);
    CHECK(bm_sme_i16gemm_i64(2, 0, 2, a, b, c64, 1) == BM_OK);
    CHECK(bm_sme_i16gemm_i32(0, 2, 2, NULL, NULL, NULL, 1) == BM_OK);
    CHECK(bm_sme_i16gemm_i64(2, 0, 2, NULL, NULL, NULL, 1) == BM_OK);
    CHECK(c32[0] == 999 && c64[0] == 999);

    CHECK(bm_sme_i16gemm_i32(2, 2, 2, NULL, b, c32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_i16gemm_i32(2, 2, 2, a, NULL, c32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_i16gemm_i32(2, 2, 2, a, b, NULL, 1) == BM_ERR_ARG);
    CHECK(bm_sme_i16gemm_i32(2, 2, 0, NULL, NULL, NULL, 1) == BM_ERR_ARG);
    CHECK(bm_sme_i16gemm_i64(2, 2, 2, NULL, b, c64, 1) == BM_ERR_ARG);
    CHECK(bm_sme_i16gemm_i64(2, 2, 2, a, NULL, c64, 1) == BM_ERR_ARG);
    CHECK(bm_sme_i16gemm_i64(2, 2, 2, a, b, NULL, 1) == BM_ERR_ARG);
    CHECK(bm_sme_i16gemm_i64(2, 2, 0, NULL, NULL, NULL, 1) == BM_ERR_ARG);
    CHECK(bm_sme_i16gemm_i32(2, 2, 2, a, b, c32, BM_SME_MAX_THREADS + 1) ==
          BM_ERR_RANGE);
    CHECK(bm_sme_i16gemm_i64(2, 2, 2, a, b, c64, BM_SME_MAX_THREADS + 1) ==
          BM_ERR_RANGE);
    CHECK(bm_sme_i16gemm_i32(SIZE_MAX / 2, 4, 4, a, b, c32, 1) == BM_ERR_RANGE);
    CHECK(bm_sme_i16gemm_i64(SIZE_MAX / 2, 4, 4, a, b, c64, 1) == BM_ERR_RANGE);
    CHECK(bm_sme_i16gemm_i32(1, 1, SIZE_MAX, a, b, c32, 1) == BM_ERR_RANGE);
    CHECK(bm_sme_i16gemm_i64(1, 1, SIZE_MAX, a, b, c64, 1) == BM_ERR_RANGE);
    CHECK(bm_sme_i16gemm_i32(1, 1, SIZE_MAX / 4 + 1, a, b, c32, 1) ==
          BM_ERR_RANGE);
    CHECK(bm_sme_i16gemm_i64(1, 1, SIZE_MAX / 4 + 1, a, b, c64, 1) ==
          BM_ERR_RANGE);
    CHECK(c32[0] == 999 && c64[0] == 999);

    CHECK(bm_sme_i16gemm_i32(2, 2, 2, a, b, c32, 1) == BM_OK);
    CHECK(bm_sme_i16gemm_i64(2, 2, 2, a, b, c64, 1) == BM_OK);
    CHECK(c32[0] == -32768 && c32[1] == 2 && c32[2] == 3 && c32[3] == 32767);
    CHECK(c64[0] == -32768 && c64[1] == 2 && c64[2] == 3 && c64[3] == 32767);

    const uint32_t t32_small = bm_sme_i16gemm_default_threads(16, 16, 16);
    const uint32_t t64_small = bm_sme_i16gemm_i64_default_threads(16, 16, 16);
    CHECK(t32_small == 1u && t64_small == 1u);
    const uint32_t t32_big = bm_sme_i16gemm_default_threads(4096, 4096, 4096);
    const uint32_t t64_big =
        bm_sme_i16gemm_i64_default_threads(4096, 4096, 4096);
    CHECK(t32_big >= 1u && t32_big <= BM_SME_MAX_THREADS);
    CHECK(t64_big >= 1u && t64_big <= BM_SME_MAX_THREADS);
    CHECK(bm_sme_i16gemm_default_threads(1, 4096, 4096) >= 1u);
    CHECK(bm_sme_i16gemm_default_threads(4096, 1, 4096) >= 1u);
    CHECK(bm_sme_i16gemm_default_threads(4096, 4096, 1) >= 1u);
    CHECK(bm_sme_i16gemm_i64_default_threads(1, 4096, 4096) >= 1u);
    CHECK(bm_sme_i16gemm_i64_default_threads(4096, 1, 4096) >= 1u);
    CHECK(bm_sme_i16gemm_i64_default_threads(4096, 4096, 1) >= 1u);
}

// Adversarial int16 extremes:
// 1. All-(-32768 * -32768) across k in {1,2,3,4,5,7,15,16,17,65,2049,4097,8193}
//    proves exact 64-bit accumulation past INT32_MAX AND exact modular
//    two's-complement wrap in int32 with zero UBSan issues across SME and NEON.
// 2. Mixed extreme values {-32768,-32767,-1,0,1,32766,32767} across k % 4.
static void test_extremes_and_overflow(void)
{
    static const size_t max_k = 8193;
    static const size_t extreme_ks[] = {1,  2,  3,  4,    5,    7,   15,
                                        16, 17, 63, 64,   65,   2049,
                                        4097, 8193};
    static const size_t extreme_mn[][2] = {
        {1, 1},   {1, 67},  {67, 1},  {13, 67},
        {35, 67}, {37, 69},
    };
    const size_t max_m = 67, max_n = 69;
    int16_t *a = malloc(max_m * max_k * sizeof(int16_t));
    int16_t *b = malloc(max_k * max_n * sizeof(int16_t));
    int32_t *c32 = malloc(max_m * max_n * sizeof(int32_t));
    int64_t *c64 = malloc(max_m * max_n * sizeof(int64_t));
    CHECK(a != NULL && b != NULL && c32 != NULL && c64 != NULL);
    if (a == NULL || b == NULL || c32 == NULL || c64 == NULL) {
        free(a);
        free(b);
        free(c32);
        free(c64);
        return;
    }
    for (size_t i = 0; i < max_m * max_k; i++) {
        a[i] = INT16_MIN;
    }
    for (size_t i = 0; i < max_k * max_n; i++) {
        b[i] = INT16_MIN;
    }
    for (size_t si = 0; si < sizeof extreme_mn / sizeof extreme_mn[0]; si++) {
        const size_t m = extreme_mn[si][0];
        const size_t n = extreme_mn[si][1];
        for (size_t ki = 0; ki < sizeof extreme_ks / sizeof extreme_ks[0];
             ki++) {
            const size_t k = extreme_ks[ki];
            const int64_t want64 = (int64_t)k * 1073741824LL;
            const int32_t want32 = wrap_i32_from_i64(want64);
            for (size_t i = 0; i < m * n; i++) {
                c32[i] = POISON_I32;
                c64[i] = POISON_I64;
            }
            CHECK(bm_sme_i16gemm_i32(m, n, k, a, b, c32, 4) == BM_OK);
            CHECK(bm_sme_i16gemm_i64(m, n, k, a, b, c64, 4) == BM_OK);
            uint64_t wrong32 = 0, wrong64 = 0;
            for (size_t i = 0; i < m * n; i++) {
                wrong32 += c32[i] != want32;
                wrong64 += c64[i] != want64;
            }
            if (wrong32 != 0 || wrong64 != 0) {
                fprintf(stderr,
                        "extreme -32768*-32768 %zux%zux%zu: wrong32=%llu "
                        "(got %d want %d) wrong64=%llu (got %lld want %lld)\n",
                        m, n, k, (unsigned long long)wrong32, c32[0], want32,
                        (unsigned long long)wrong64, (long long)c64[0],
                        (long long)want64);
            }
            CHECK(wrong32 == 0);
            CHECK(wrong64 == 0);
        }
    }

    static const int16_t vals[] = {-32768, -32767, -1, 0, 1, 32766, 32767};
    static const size_t mix_ks[] = {1,  2,  3,  4,  5,  7,  15,
                                    16, 17, 31, 32, 33, 63, 64,
                                    65, 131};
    const size_t m = 37, n = 69;
    for (size_t ki = 0; ki < sizeof mix_ks / sizeof mix_ks[0]; ki++) {
        const size_t k = mix_ks[ki];
        for (size_t i = 0; i < m; i++) {
            for (size_t p = 0; p < k; p++) {
                a[i * k + p] = vals[(i * 5 + p) % (sizeof vals / sizeof vals[0])];
            }
        }
        for (size_t p = 0; p < k; p++) {
            for (size_t j = 0; j < n; j++) {
                b[p * n + j] = vals[(p * 3 + j) % (sizeof vals / sizeof vals[0])];
            }
        }
        CHECK(bm_sme_i16gemm_i32(m, n, k, a, b, c32, 2) == BM_OK);
        CHECK(bm_sme_i16gemm_i64(m, n, k, a, b, c64, 2) == BM_OK);
        uint64_t wrong = 0;
        for (size_t i = 0; i < m; i++) {
            for (size_t j = 0; j < n; j++) {
                const int64_t w64 = ref_dot_i64(a + i * k, b + j, n, k);
                const int32_t w32 = wrap_i32_from_i64(w64);
                wrong += c32[i * n + j] != w32 || c64[i * n + j] != w64;
            }
        }
        CHECK(wrong == 0);
    }

    free(a);
    free(b);
    free(c32);
    free(c64);
}

// Multi-pass canceling proof across every pipeline path:
// Pass 0 sums 1024 * (-32767 * -32767) + 1 = +1,099,444,519,937 (far beyond
// INT32_MAX and float32 exact range); pass 1 cancels -1024 * (-32767 * -32767),
// leaving exact +1 in both int64 and int32 (confirming lossless multi-pass
// accumulation across KC boundaries).
static void check_multipass_canceling(size_t m, size_t n, size_t k,
                                      size_t pass1_start, uint32_t threads,
                                      const char *label)
{
    int16_t *a = calloc(m * k, sizeof(int16_t));
    int16_t *b = calloc(k * n, sizeof(int16_t));
    int32_t *c32 = malloc(m * n * sizeof(int32_t));
    int64_t *c64 = malloc(m * n * sizeof(int64_t));
    CHECK(a != NULL && b != NULL && c32 != NULL && c64 != NULL);
    if (a == NULL || b == NULL || c32 == NULL || c64 == NULL) {
        free(a);
        free(b);
        free(c32);
        free(c64);
        return;
    }
    const size_t terms = 1000;
    CHECK(pass1_start >= terms && pass1_start + terms < k);
    for (size_t i = 0; i < m; i++) {
        int16_t *arow = a + i * k;
        for (size_t p = 0; p < terms; p++) {
            arow[p] = -32767;
            arow[pass1_start + p] = -32767;
        }
        arow[k - 1u] = 1;
    }
    for (size_t p = 0; p < terms; p++) {
        int16_t *b0 = b + p * n;
        int16_t *b1 = b + (pass1_start + p) * n;
        for (size_t j = 0; j < n; j++) {
            b0[j] = -32767;
            b1[j] = 32767;
        }
    }
    for (size_t j = 0; j < n; j++) {
        b[(k - 1u) * n + j] = 1;
    }
    for (size_t i = 0; i < m * n; i++) {
        c32[i] = POISON_I32;
        c64[i] = POISON_I64;
    }
    CHECK(bm_sme_i16gemm_i32(m, n, k, a, b, c32, threads) == BM_OK);
    CHECK(bm_sme_i16gemm_i64(m, n, k, a, b, c64, threads) == BM_OK);
    uint64_t wrong32 = 0, wrong64 = 0;
    for (size_t i = 0; i < m * n; i++) {
        wrong32 += c32[i] != 1;
        wrong64 += c64[i] != 1;
    }
    if (wrong32 != 0 || wrong64 != 0) {
        fprintf(stderr,
                "multipass %s (%zux%zux%zu): wrong32=%llu (got[0]=%d) "
                "wrong64=%llu (got[0]=%lld)\n",
                label, m, n, k, (unsigned long long)wrong32, c32[0],
                (unsigned long long)wrong64, (long long)c64[0]);
    }
    CHECK(wrong32 == 0);
    CHECK(wrong64 == 0);
    free(a);
    free(b);
    free(c32);
    free(c64);
}

static void test_multipass(void)
{
    // Wide path (m <= 8 / 16, k > KC_WIDE = 2048)
    check_multipass_canceling(7, 67, 3201, 2048, 2, "wide_m7");
    check_multipass_canceling(13, 67, 3201, 2048, 2, "wide_m13");
    // Thin unpacked path (m in 17..64, k > THIN_KC = 1024)
    check_multipass_canceling(35, 67, 2403, 1024, 2, "thin_unpacked");
    // Narrow-B path (n <= 32, ops >= 5e8, k > NARROW_KC = 2048)
    check_multipass_canceling(1601, 27, 6001, 2048, 4, "narrow_b");
    // Main rect/ahead multi-pass past KC_DEEP = 8192 -> 2 passes
    check_multipass_canceling(65, 67, 8193, 4096, 2, "rect_deep");
    check_multipass_canceling(257, 769, 8193, 4096, 2, "ahead_deep");
    // Column-cut pack-ahead multi-pass
    check_multipass_canceling(97, 1027, 8193, 4096, 2, "col_ahead_deep");
    // Tall macro-block multi-pass (single-group and unequal-strip multi-group)
    check_multipass_canceling(2100, 769, 8193, 4096, 2, "tall_ahead_deep");
    check_multipass_canceling(2100, 2179, 8193, 4096, 2, "tall_ahead_mg");
}

typedef struct busy_holder {
    _Atomic int running;
    _Atomic int stop;
    int failed;
} busy_holder;

static void *busy_holder_main(void *arg)
{
    busy_holder *h = arg;
    const size_t n = 1024;
    int16_t *a = calloc(n * n, sizeof(int16_t));
    int16_t *b = calloc(n * n, sizeof(int16_t));
    int64_t *c = calloc(n * n, sizeof(int64_t));
    if (a == NULL || b == NULL || c == NULL) {
        h->failed = 1;
        atomic_store_explicit(&h->running, 1, memory_order_release);
        free(a);
        free(b);
        free(c);
        return NULL;
    }
    a[0] = 1;
    b[0] = 1;
    atomic_store_explicit(&h->running, 1, memory_order_release);
    while (!atomic_load_explicit(&h->stop, memory_order_acquire)) {
        if (bm_sme_i16gemm_i64(n, n, n, a, b, c, 2) != BM_OK) {
            h->failed = 1;
            break;
        }
    }
    free(a);
    free(b);
    free(c);
    return NULL;
}

static void test_pool_busy(void)
{
    busy_holder holder;
    atomic_init(&holder.running, 0);
    atomic_init(&holder.stop, 0);
    holder.failed = 0;
    pthread_t th;
    CHECK(pthread_create(&th, NULL, busy_holder_main, &holder) == 0);
    while (!atomic_load_explicit(&holder.running, memory_order_acquire)) {
    }
    static const size_t cases[][4] = {
        {512, 512, 512, 2},
        {1000, 1000, 1000, 2},
        {257, 1025, 1027, 2},
        {97, 1027, 1025, 2},
        {2065, 769, 517, 2},
        {23, 1027, 1029, 0},
        {513, 27, 4099, 4},
        {1000, 1000, 1000, BM_SME_MAX_THREADS - 1},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        CHECK(check_both_sampled(cases[i][0], cases[i][1], cases[i][2],
                                 (uint32_t)cases[i][3],
                                 (uint32_t)(7000 + i * 31)) == 0);
    }
    atomic_store_explicit(&holder.stop, 1, memory_order_release);
    CHECK(pthread_join(th, NULL) == 0);
    CHECK(holder.failed == 0);
}

typedef struct concurrent_job {
    size_t m, n, k;
    uint32_t threads;
    uint32_t seed;
    int iters;
    int failed;
} concurrent_job;

static void *concurrent_main(void *arg)
{
    concurrent_job *job = arg;
    int bad = 0;
    for (int i = 0; i < job->iters && !bad; i++) {
        bad += check_both_sampled(job->m, job->n, job->k, job->threads,
                                  job->seed + (uint32_t)i * 17u);
    }
    job->failed = bad;
    return NULL;
}

static void test_concurrent(void)
{
    concurrent_job jobs[6] = {
        {.m = 1025, .n = 1027, .k = 1029, .threads = 2, .seed = 101, .iters = 2},
        {.m = 1501, .n = 1503, .k = 1501, .threads = 2, .seed = 202, .iters = 2},
        {.m = 513, .n = 2053, .k = 2049, .threads = 2, .seed = 303, .iters = 2},
        {.m = 2113, .n = 1027, .k = 2049, .threads = 2, .seed = 404, .iters = 2},
        {.m = 97, .n = 2051, .k = 2049, .threads = 2, .seed = 505, .iters = 2},
        {.m = 47, .n = 2051, .k = 2053, .threads = 4, .seed = 606, .iters = 2},
    };
    pthread_t tids[6];
    for (size_t i = 0; i < 6; i++) {
        CHECK(pthread_create(&tids[i], NULL, concurrent_main, &jobs[i]) == 0);
    }
    for (size_t i = 0; i < 6; i++) {
        CHECK(pthread_join(tids[i], NULL) == 0);
        CHECK(jobs[i].failed == 0);
    }
}

static void test_cpu(void)
{
    test_arguments();
    test_extremes_and_overflow();
    test_multipass();

    // Non-multiple m, n, k covering k % 4 in {0,1,2,3}, ZA32 1x4/1x3/1x2/2x1/1x1
    // and ZA64 2x4/2x3/2x2/4x1/1x8/1x4 tile edges.
    static const size_t dims[] = {1,  2,  3,  7,  8,  9,  15, 16, 17,
                                  31, 32, 33, 47, 48, 49, 63, 64, 65, 67};
    static const size_t ks[] = {1,  2,  3,  4,  5,  7,  8,  9,   15,
                                16, 17, 31, 32, 33, 63, 64, 65, 129, 257};
    int failed = 0;
    for (size_t i = 0; i < sizeof dims / sizeof dims[0]; i++) {
        for (size_t j = 0; j < sizeof dims / sizeof dims[0]; j++) {
            const size_t k = ks[(i * 7 + j * 3) % (sizeof ks / sizeof ks[0])];
            failed += check_both_full(dims[i], dims[j], k, 1,
                                      (uint32_t)(i * 131 + j * 37 + k + 1));
        }
    }
    CHECK(failed == 0);

    static const size_t shapes[][4] = {
        {33, 47, 1, 1},      {33, 47, 2, 2},      {33, 47, 3, 2},
        {33, 47, 4, 2},      {33, 47, 5, 2},      {33, 47, 7, 2},
        {33, 47, 15, 2},     {33, 47, 16, 2},     {33, 47, 17, 2},
        {33, 47, 31, 2},     {33, 47, 32, 2},     {33, 47, 33, 2},
        {33, 47, 63, 2},     {33, 47, 64, 2},     {33, 47, 65, 2},
        {33, 47, 255, 1},    {33, 47, 257, 2},    {8, 300, 513, 2},
        {9, 300, 513, 2},    {16, 300, 513, 2},   {17, 300, 513, 2},
        {23, 300, 513, 2},   {31, 300, 513, 2},   {32, 300, 513, 2},
        {300, 8, 513, 3},    {300, 17, 513, 3},   {130, 140, 700, 4},
        {16, 1024, 129, 2},  {200, 77, 17, 16},   {3, 5, 7, 16},
        {97, 1, 1025, 2},    {97, 1, 1025, 8},    {1, 97, 1025, 2},
        {1, 97, 1025, 8},    {1, 300, 33, 4},     {100, 100, 1, 0},
        {100, 100, 1, 8},    {64, 2000, 3, 0},    {300, 200, 9, 4},
        {77, 130, 16, 3},    {77, 130, 63, 2},    {77, 130, 64, 2},
        {77, 130, 65, 2},    {48, 48, 1000, 2},   {48, 65, 2049, 2},
        {49, 65, 4097, 2},   {63, 65, 2051, 2},   {16, 600, 2049, 2},
        {8, 600, 2049, 2},   {129, 31, 2049, 4},  {96, 96, 64, 2},
        {97, 96, 65, 2},     {17, 1027, 1025, 2}, {65, 67, 2049, 2},
        {65, 67, 4097, 2},   {97, 131, 257, 0},   {97, 131, 257, 3},
        {97, 131, 257, 8},
    };
    failed = 0;
    for (size_t s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
        failed += check_both_full(shapes[s][0], shapes[s][1], shapes[s][2],
                                  (uint32_t)shapes[s][3],
                                  (uint32_t)(1000 + s * 19));
    }
    CHECK(failed == 0);

    static const size_t large[][4] = {
        {256, 256, 256, 0},
        {512, 512, 512, 0},
        {513, 515, 517, 0},
        {1000, 1000, 1000, 0},
        {1024, 1024, 1024, 0},
        {1025, 257, 2051, 0},
        {1500, 1500, 1500, 2},
        {1501, 1503, 1501, 2},
        {1500, 1500, 1500, BM_SME_MAX_THREADS - 1},
        {1500, 1500, 1500, BM_SME_MAX_THREADS},
        {2048, 2048, 2048, 0},
        {257, 2051, 2049, 0},
        {513, 2053, 2049, 2},
        {97, 2051, 2049, 2},
        {129, 2051, 2049, 2},
        {129, 2051, 2049, BM_SME_MAX_THREADS - 1},
        {129, 2051, 2049, BM_SME_MAX_THREADS},
        {2113, 1027, 2049, 0},
        {3105, 1027, 2049, 2},
        {3105, 2203, 4097, 2},
        {4097, 257, 129, 0},
        {4097, 4097, 17, 0},
        {2048, 24, 5120, 0},
        {33, 2051, 4097, 0},
        {1, 4096, 4096, 0},
        {4096, 1, 4096, 0},
        {4096, 4096, 1, 0},
    };
    failed = 0;
    for (size_t s = 0; s < sizeof large / sizeof large[0]; s++) {
        failed += check_both_sampled(large[s][0], large[s][1], large[s][2],
                                     (uint32_t)large[s][3],
                                     (uint32_t)(2000 + s * 29));
    }
    CHECK(failed == 0);

    test_pool_busy();
    test_concurrent();
}

// Full-range bit-for-bit parity between bm_sme_i16gemm_i64 and Apple
// Accelerate cblas_dgemm (exact in IEEE-754 double whenever K <= 2^23).
static void check_dgemm_parity(size_t m, size_t n, size_t k, uint32_t seed)
{
    int16_t *a = malloc(m * k * sizeof(int16_t));
    int16_t *b = malloc(k * n * sizeof(int16_t));
    int64_t *ours64 = malloc(m * n * sizeof(int64_t));
    double *ad = malloc(m * k * sizeof(double));
    double *bd = malloc(k * n * sizeof(double));
    double *cd = malloc(m * n * sizeof(double));
    CHECK(a != NULL && b != NULL && ours64 != NULL && ad != NULL &&
          bd != NULL && cd != NULL);
    if (a == NULL || b == NULL || ours64 == NULL || ad == NULL || bd == NULL ||
        cd == NULL) {
        free(a);
        free(b);
        free(ours64);
        free(ad);
        free(bd);
        free(cd);
        return;
    }
    for (size_t i = 0; i < m * k; i++) {
        a[i] = rand_full_i16(&seed);
    }
    for (size_t i = 0; i < k * n; i++) {
        b[i] = rand_full_i16(&seed);
    }
    CHECK(bm_sme_i16gemm_i64(m, n, k, a, b, ours64, 0) == BM_OK);
    vDSP_vflt16D(a, 1, ad, 1, (vDSP_Length)(m * k));
    vDSP_vflt16D(b, 1, bd, 1, (vDSP_Length)(k * n));
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n,
                (int)k, 1.0, ad, (int)k, bd, (int)n, 0.0, cd, (int)n);
    uint64_t diff = 0;
    for (size_t i = 0; i < m * n; i++) {
        if ((int64_t)cd[i] != ours64[i]) {
            diff++;
        }
    }
    if (diff != 0) {
        fprintf(stderr, "cblas_dgemm parity %zux%zux%zu: diff=%llu\n", m, n, k,
                (unsigned long long)diff);
    }
    CHECK(diff == 0);
    free(a);
    free(b);
    free(ours64);
    free(ad);
    free(bd);
    free(cd);
}

// Bounded bit-for-bit parity between bm_sme_i16gemm_i32, Accelerate
// cblas_sgemm, MPSMatrixMultiplication (Int16 -> Float32), and MPSGraph
// (cast(Int16 -> Float32) -> matmul -> cast(Int32)).
static void check_apple_i32_parity(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                   uint32_t m, uint32_t n, uint32_t k,
                                   uint32_t seed)
{
    @autoreleasepool {
        const int max_abs = max_abs_for_f32_exact(k);
        const NSUInteger ra =
            [MPSMatrixDescriptor rowBytesForColumns:k
                                           dataType:MPSDataTypeInt16];
        const NSUInteger rb =
            [MPSMatrixDescriptor rowBytesForColumns:n
                                           dataType:MPSDataTypeInt16];
        const NSUInteger rc =
            [MPSMatrixDescriptor rowBytesForColumns:n
                                           dataType:MPSDataTypeFloat32];
        int16_t *a = malloc((size_t)m * k * sizeof(int16_t));
        int16_t *b = malloc((size_t)k * n * sizeof(int16_t));
        int32_t *ours32 = malloc((size_t)m * n * sizeof(int32_t));
        float *af = malloc((size_t)m * k * sizeof(float));
        float *bf = malloc((size_t)k * n * sizeof(float));
        float *cf = malloc((size_t)m * n * sizeof(float));
        id<MTLBuffer> ba = [dev newBufferWithLength:(size_t)m * ra
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:(size_t)k * rb
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [dev newBufferWithLength:(size_t)m * rc
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> ga =
            [dev newBufferWithLength:(size_t)m * k * sizeof(int16_t)
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> gb =
            [dev newBufferWithLength:(size_t)k * n * sizeof(int16_t)
                             options:MTLResourceStorageModeShared];
        CHECK(a != NULL && b != NULL && ours32 != NULL && af != NULL &&
              bf != NULL && cf != NULL && ba != nil && bb != nil && bc != nil &&
              ga != nil && gb != nil);
        if (a == NULL || b == NULL || ours32 == NULL || af == NULL ||
            bf == NULL || cf == NULL || ba == nil || bb == nil || bc == nil ||
            ga == nil || gb == nil) {
            free(a);
            free(b);
            free(ours32);
            free(af);
            free(bf);
            free(cf);
            return;
        }
        memset(ba.contents, 0, (size_t)m * ra);
        memset(bb.contents, 0, (size_t)k * rb);
        memset(bc.contents, 0, (size_t)m * rc);
        for (size_t i = 0; i < (size_t)m * k; i++) {
            a[i] = rand_bounded_i16(&seed, max_abs);
        }
        for (size_t i = 0; i < (size_t)k * n; i++) {
            b[i] = rand_bounded_i16(&seed, max_abs);
        }
        for (uint32_t r = 0; r < m; r++) {
            memcpy((uint8_t *)ba.contents + (size_t)r * ra, a + (size_t)r * k,
                   (size_t)k * sizeof(int16_t));
        }
        for (uint32_t r = 0; r < k; r++) {
            memcpy((uint8_t *)bb.contents + (size_t)r * rb, b + (size_t)r * n,
                   (size_t)n * sizeof(int16_t));
        }
        memcpy(ga.contents, a, (size_t)m * k * sizeof(int16_t));
        memcpy(gb.contents, b, (size_t)k * n * sizeof(int16_t));

        CHECK(bm_sme_i16gemm_i32(m, n, k, a, b, ours32, 0) == BM_OK);

        // 1. Accelerate cblas_sgemm parity.
        vDSP_vflt16(a, 1, af, 1, (vDSP_Length)((size_t)m * k));
        vDSP_vflt16(b, 1, bf, 1, (vDSP_Length)((size_t)k * n));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n,
                    (int)k, 1.0f, af, (int)k, bf, (int)n, 0.0f, cf, (int)n);
        uint64_t sgemm_diff = 0;
        for (size_t i = 0; i < (size_t)m * n; i++) {
            if ((int32_t)cf[i] != ours32[i]) {
                sgemm_diff++;
            }
        }
        CHECK(sgemm_diff == 0);

        // 2. MPSMatrixMultiplication (Int16 -> Float32) parity.
        MPSMatrixDescriptor *da =
            [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                  columns:k
                                                 rowBytes:ra
                                                 dataType:MPSDataTypeInt16];
        MPSMatrixDescriptor *db =
            [MPSMatrixDescriptor matrixDescriptorWithRows:k
                                                  columns:n
                                                 rowBytes:rb
                                                 dataType:MPSDataTypeInt16];
        MPSMatrixDescriptor *dc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                  columns:n
                                                 rowBytes:rc
                                                 dataType:MPSDataTypeFloat32];
        MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:ba descriptor:da];
        MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:bb descriptor:db];
        MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:bc descriptor:dc];
        MPSMatrixMultiplication *mm =
            [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                              transposeLeft:NO
                                             transposeRight:NO
                                                 resultRows:m
                                              resultColumns:n
                                            interiorColumns:k
                                                      alpha:1.0
                                                       beta:0.0];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        [mm encodeToCommandBuffer:cb
                       leftMatrix:ma
                      rightMatrix:mb
                     resultMatrix:mc];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);

        uint64_t mps_diff = 0;
        for (uint32_t r = 0; r < m; r++) {
            const float *mps_row =
                (const float *)((const uint8_t *)bc.contents + (size_t)r * rc);
            for (uint32_t c = 0; c < n; c++) {
                if ((int32_t)mps_row[c] != ours32[(size_t)r * n + c]) {
                    mps_diff++;
                }
            }
        }
        CHECK(mps_diff == 0);

        // 3. MPSGraph cast(Int16->Float32) -> matmul -> cast(Int32) parity.
        MPSGraph *graph = [[MPSGraph alloc] init];
        MPSGraphTensor *tA = [graph placeholderWithShape:@[ @(m), @(k) ]
                                                dataType:MPSDataTypeInt16
                                                    name:@"A"];
        MPSGraphTensor *tB = [graph placeholderWithShape:@[ @(k), @(n) ]
                                                dataType:MPSDataTypeInt16
                                                    name:@"B"];
        MPSGraphTensor *tAf = [graph castTensor:tA
                                         toType:MPSDataTypeFloat32
                                           name:@"Af"];
        MPSGraphTensor *tBf = [graph castTensor:tB
                                         toType:MPSDataTypeFloat32
                                           name:@"Bf"];
        MPSGraphTensor *tCf = [graph matrixMultiplicationWithPrimaryTensor:tAf
                                                           secondaryTensor:tBf
                                                                      name:@"C"];
        MPSGraphTensor *tCi = [graph castTensor:tCf
                                         toType:MPSDataTypeInt32
                                           name:@"Ci"];
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:dev];
        MPSGraphCompilationDescriptor *cdesc =
            [[MPSGraphCompilationDescriptor alloc] init];
        cdesc.optimizationLevel = MPSGraphOptimizationLevel1;
        MPSGraphShapedType *stA =
            [[MPSGraphShapedType alloc] initWithShape:@[ @(m), @(k) ]
                                             dataType:MPSDataTypeInt16];
        MPSGraphShapedType *stB =
            [[MPSGraphShapedType alloc] initWithShape:@[ @(k), @(n) ]
                                             dataType:MPSDataTypeInt16];
        MPSGraphExecutable *exec =
            [graph compileWithDevice:gdev
                               feeds:@{tA : stA, tB : stB}
                       targetTensors:@[ tCi ]
                    targetOperations:nil
               compilationDescriptor:cdesc];
        CHECK(exec != nil);
        if (exec != nil) {
            MPSGraphTensorData *tdA =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:ga
                                                        shape:@[ @(m), @(k) ]
                                                     dataType:MPSDataTypeInt16];
            MPSGraphTensorData *tdB =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:gb
                                                        shape:@[ @(k), @(n) ]
                                                     dataType:MPSDataTypeInt16];
            NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feed_map =
                @{tA : tdA, tB : tdB};
            NSMutableArray<MPSGraphTensorData *> *inputs =
                [NSMutableArray arrayWithCapacity:exec.feedTensors.count];
            for (MPSGraphTensor *ft in exec.feedTensors) {
                MPSGraphTensorData *td = feed_map[ft];
                CHECK(td != nil);
                if (td != nil) {
                    [inputs addObject:td];
                }
            }
            NSArray<MPSGraphTensorData *> *outs =
                [exec runWithMTLCommandQueue:q
                                 inputsArray:inputs
                                resultsArray:nil
                         executionDescriptor:nil];
            CHECK(outs.count == 1);
            if (outs.count == 1) {
                int32_t *gout = malloc((size_t)m * n * sizeof(int32_t));
                CHECK(gout != NULL);
                if (gout != NULL) {
                    [outs[0].mpsndarray readBytes:gout strideBytes:NULL];
                    uint64_t graph_diff = 0;
                    for (size_t i = 0; i < (size_t)m * n; i++) {
                        if (gout[i] != ours32[i]) {
                            graph_diff++;
                        }
                    }
                    CHECK(graph_diff == 0);
                    free(gout);
                }
            }
        }

        if (sgemm_diff != 0 || mps_diff != 0) {
            fprintf(stderr,
                    "Apple i32 parity %ux%ux%u: sgemm_diff=%llu mps_diff=%llu\n",
                    m, n, k, (unsigned long long)sgemm_diff,
                    (unsigned long long)mps_diff);
        }
        free(a);
        free(b);
        free(ours32);
        free(af);
        free(bf);
        free(cf);
    }
}

static void test_hw(void)
{
    // 1. Full-range bit-exact parity vs Accelerate cblas_dgemm.
    static const size_t dgemm_shapes[][3] = {
        {65, 67, 129},
        {257, 259, 261},
        {512, 512, 512},
        {1024, 1024, 1024},
    };
    for (size_t i = 0; i < sizeof dgemm_shapes / sizeof dgemm_shapes[0]; i++) {
        check_dgemm_parity(dgemm_shapes[i][0], dgemm_shapes[i][1],
                           dgemm_shapes[i][2], (uint32_t)(5000 + i * 41));
    }

    // 2. Bounded exact parity vs cblas_sgemm, MPSMatrixMultiplication, and
    // MPSGraph on Metal GPU.
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);
        if (dev != nil && q != nil) {
            static const uint32_t gpu_shapes[][3] = {
                {65, 67, 129},
                {257, 259, 261},
                {512, 512, 512},
                {1024, 1024, 1024},
            };
            for (size_t i = 0; i < sizeof gpu_shapes / sizeof gpu_shapes[0];
                 i++) {
                check_apple_i32_parity(dev, q, gpu_shapes[i][0],
                                       gpu_shapes[i][1], gpu_shapes[i][2],
                                       (uint32_t)(6000 + i * 53));
            }
        }
    }

    // 3. Large exact sampled hardware shapes.
    static const size_t hw_shapes[][4] = {
        {2048, 1024, 2048, 0},
        {4097, 257, 129, 0},
        {1024, 4096, 2048, 0},
        {16, 4096, 4096, 0},
    };
    for (size_t i = 0; i < sizeof hw_shapes / sizeof hw_shapes[0]; i++) {
        CHECK(check_both_sampled(hw_shapes[i][0], hw_shapes[i][1],
                                 hw_shapes[i][2], (uint32_t)hw_shapes[i][3],
                                 (uint32_t)(9000 + i * 71)) == 0);
    }
}

int main(int argc, char **argv)
{
    if (!bm_sme_i16i32_present() || !bm_sme_i16i64_present()) {
        int16_t a = 3, b = 5;
        int32_t c32 = 99;
        int64_t c64 = 99;
        if (!bm_sme_i16i32_present()) {
            CHECK(bm_sme_i16gemm_i32(1, 1, 1, &a, &b, &c32, 1) ==
                  BM_ERR_UNSUPPORTED);
            CHECK(c32 == 99);
        }
        if (!bm_sme_i16i64_present()) {
            CHECK(bm_sme_i16gemm_i64(1, 1, 1, &a, &b, &c64, 1) ==
                  BM_ERR_UNSUPPORTED);
            CHECK(c64 == 99);
        }
        return failures == 0 ? 77 : EXIT_FAILURE;
    }

    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        test_hw();
    } else {
        test_cpu();
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
