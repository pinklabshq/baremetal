// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <math.h>
#include <pthread.h>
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
#define CANARY_I8 ((int8_t)0x5a)
#define CANARY_I32 ((int32_t)0x5a5a5a5a)
#define POISON_I32 ((int32_t)0xdeadbeef)

static uint32_t next_word(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static int8_t rand_full_i8(uint32_t *state)
{
    return (int8_t)(next_word(state) & 0xffu);
}

static int8_t rand_exact_i8(uint32_t *state)
{
    return (int8_t)((int)(next_word(state) & 31u) - 16);
}

typedef struct guarded_i8 {
    int8_t *base;
    int8_t *p;
    size_t n;
} guarded_i8;

static guarded_i8 guarded_alloc_i8(size_t n, size_t offset)
{
    guarded_i8 g;
    g.n = n;
    g.base = malloc(n + 2 * CANARY + offset);
    g.p = g.base + CANARY + offset;
    for (size_t i = 0; i < CANARY; i++) {
        g.p[-1 - (ptrdiff_t)i] = CANARY_I8;
        g.p[n + i] = CANARY_I8;
    }
    return g;
}

static int guarded_intact_i8(const guarded_i8 *g)
{
    for (size_t i = 0; i < CANARY; i++) {
        if (g->p[-1 - (ptrdiff_t)i] != CANARY_I8 || g->p[g->n + i] != CANARY_I8) {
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

typedef struct guarded_f32 {
    float *base;
    float *p;
    size_t n;
} guarded_f32;

static guarded_f32 guarded_alloc_f32(size_t n, size_t offset)
{
    guarded_f32 g;
    g.n = n;
    g.base = malloc((n + 2 * CANARY + offset) * sizeof(float));
    g.p = g.base + CANARY + offset;
    for (size_t i = 0; i < CANARY; i++) {
        g.p[-1 - (ptrdiff_t)i] = 12345.5f;
        g.p[n + i] = 12345.5f;
    }
    return g;
}

static int guarded_intact_f32(const guarded_f32 *g)
{
    for (size_t i = 0; i < CANARY; i++) {
        if (g->p[-1 - (ptrdiff_t)i] != 12345.5f || g->p[g->n + i] != 12345.5f) {
            return 0;
        }
    }
    return 1;
}

static int check_igemm_full(size_t m, size_t n, size_t k, uint32_t threads,
                            uint32_t seed)
{
    guarded_i8 a = guarded_alloc_i8(m * k, 1);
    guarded_i8 b = guarded_alloc_i8(k * n, 3);
    guarded_i32 ci = guarded_alloc_i32(m * n, 1);
    guarded_f32 cf = guarded_alloc_f32(m * n, 2);
    for (size_t i = 0; i < m * k; i++) {
        a.p[i] = rand_full_i8(&seed);
    }
    for (size_t i = 0; i < k * n; i++) {
        b.p[i] = rand_full_i8(&seed);
    }
    for (size_t i = 0; i < m * n; i++) {
        ci.p[i] = POISON_I32;
        cf.p[i] = NAN;
    }
    int failed = bm_sme_igemm(m, n, k, a.p, b.p, ci.p, threads) != BM_OK;
    failed |= bm_sme_igemm_f32(m, n, k, a.p, b.p, cf.p, threads) != BM_OK;
    for (size_t i = 0; i < m && !failed; i++) {
        for (size_t j = 0; j < n; j++) {
            int64_t sum = 0;
            for (size_t p = 0; p < k; p++) {
                sum += (int64_t)a.p[i * k + p] * (int64_t)b.p[p * n + j];
            }
            int32_t want_i = (int32_t)sum;
            float want_f = (float)want_i;
            if (ci.p[i * n + j] != want_i) {
                fprintf(stderr,
                        "igemm %zux%zux%zu t=%u: C[%zu][%zu]=%d want=%d\n", m,
                        n, k, threads, i, j, ci.p[i * n + j], want_i);
                failed = 1;
                break;
            }
            if (memcmp(&cf.p[i * n + j], &want_f, sizeof(float)) != 0) {
                fprintf(stderr,
                        "igemm_f32 %zux%zux%zu t=%u: C[%zu][%zu]=%.9g "
                        "want=%.9g (i32=%d)\n",
                        m, n, k, threads, i, j, (double)cf.p[i * n + j],
                        (double)want_f, want_i);
                failed = 1;
                break;
            }
        }
    }
    failed |= !guarded_intact_i8(&a) || !guarded_intact_i8(&b) ||
              !guarded_intact_i32(&ci) || !guarded_intact_f32(&cf);
    free(a.base);
    free(b.base);
    free(ci.base);
    free(cf.base);
    return failed;
}

static int check_igemm_sampled(size_t m, size_t n, size_t k, uint32_t threads,
                               uint32_t seed)
{
    guarded_i8 a = guarded_alloc_i8(m * k, 1);
    guarded_i8 b = guarded_alloc_i8(k * n, 3);
    guarded_i32 ci = guarded_alloc_i32(m * n, 1);
    guarded_f32 cf = guarded_alloc_f32(m * n, 2);
    for (size_t i = 0; i < m * k; i++) {
        a.p[i] = rand_full_i8(&seed);
    }
    for (size_t i = 0; i < k * n; i++) {
        b.p[i] = rand_full_i8(&seed);
    }
    for (size_t i = 0; i < m * n; i++) {
        ci.p[i] = POISON_I32;
        cf.p[i] = NAN;
    }
    int failed = bm_sme_igemm(m, n, k, a.p, b.p, ci.p, threads) != BM_OK;
    failed |= bm_sme_igemm_f32(m, n, k, a.p, b.p, cf.p, threads) != BM_OK;
    const size_t rows[] = {0,      1,      15,     16,     31,
                           32,     m / 2 - 1, m / 2, m - 33, m - 32,
                           m - 17, m - 2,  m - 1};
    const size_t cols[] = {0,      1,      15,     16,     31,
                           32,     127 < n ? 127 : n - 1,
                           128 < n ? 128 : n - 1,
                           n / 2 - 1, n / 2, n - 33, n - 32, n - 17,
                           n - 2,  n - 1};
    for (size_t r = 0; r < sizeof rows / sizeof rows[0] && !failed; r++) {
        const size_t i = rows[r] < m ? rows[r] : m - 1;
        for (size_t s = 0; s < sizeof cols / sizeof cols[0]; s++) {
            const size_t j = cols[s] < n ? cols[s] : n - 1;
            int64_t sum = 0;
            for (size_t p = 0; p < k; p++) {
                sum += (int64_t)a.p[i * k + p] * (int64_t)b.p[p * n + j];
            }
            int32_t want_i = (int32_t)sum;
            float want_f = (float)want_i;
            if (ci.p[i * n + j] != want_i ||
                memcmp(&cf.p[i * n + j], &want_f, sizeof(float)) != 0) {
                fprintf(stderr,
                        "igemm sampled %zux%zux%zu t=%u: C[%zu][%zu] "
                        "i32=%d (want %d) f32=%.9g (want %.9g)\n",
                        m, n, k, threads, i, j, ci.p[i * n + j], want_i,
                        (double)cf.p[i * n + j], (double)want_f);
                failed = 1;
                break;
            }
        }
    }
    failed |= !guarded_intact_i8(&a) || !guarded_intact_i8(&b) ||
              !guarded_intact_i32(&ci) || !guarded_intact_f32(&cf);
    free(a.base);
    free(b.base);
    free(ci.base);
    free(cf.base);
    return failed;
}

// Signedness and extreme-value proof: exercises -128 * -128 = +16384,
// -128 * 127 = -16256, and 127 * 127 = +16129 across k % 4 in {0,1,2,3}.
static void test_signedness_extremes(void)
{
    static const int8_t vals[] = {-128, -127, -1, 0, 1, 126, 127};
    static const size_t ks[] = {1, 2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 65, 131};
    const size_t m = 37, n = 69;
    int8_t *a = malloc(m * 131);
    int8_t *b = malloc(131 * n);
    int32_t *ci = malloc(m * n * sizeof(int32_t));
    float *cf = malloc(m * n * sizeof(float));
    CHECK(a != NULL && b != NULL && ci != NULL && cf != NULL);
    if (a == NULL || b == NULL || ci == NULL || cf == NULL) {
        free(a);
        free(b);
        free(ci);
        free(cf);
        return;
    }
    for (size_t ki = 0; ki < sizeof ks / sizeof ks[0]; ki++) {
        const size_t k = ks[ki];
        for (size_t i = 0; i < m; i++) {
            for (size_t p = 0; p < k; p++) {
                a[i * k + p] = vals[(i * 5 + p) % (sizeof vals)];
            }
        }
        for (size_t p = 0; p < k; p++) {
            for (size_t j = 0; j < n; j++) {
                b[p * n + j] = vals[(p * 3 + j) % (sizeof vals)];
            }
        }
        CHECK(bm_sme_igemm(m, n, k, a, b, ci, 2) == BM_OK);
        CHECK(bm_sme_igemm_f32(m, n, k, a, b, cf, 2) == BM_OK);
        uint64_t wrong = 0;
        for (size_t i = 0; i < m; i++) {
            for (size_t j = 0; j < n; j++) {
                int64_t sum = 0;
                for (size_t p = 0; p < k; p++) {
                    sum += (int64_t)a[i * k + p] * (int64_t)b[p * n + j];
                }
                int32_t wi = (int32_t)sum;
                float wf = (float)wi;
                wrong += ci[i * n + j] != wi ||
                         memcmp(&cf[i * n + j], &wf, sizeof(float)) != 0;
            }
        }
        CHECK(wrong == 0);
    }
    free(a);
    free(b);
    free(ci);
    free(cf);
}

// Multi-pass exact int32 accumulation proof for bm_sme_igemm_f32:
// Pass 0 builds 1042 * (127 * 127) + 1 = 16,806,419 (> 2^24 and odd, so any
// intermediate cast to float32 drops the +1 and rounds to an even number);
// pass 1 cancels -1042 * (127 * 127) = -16,806,418, leaving exact +1 (1.0f).
static void check_multipass_canceling(size_t m, size_t n, size_t k,
                                      size_t pass1_start, uint32_t threads,
                                      const char *label)
{
    int8_t *a = calloc(m * k, 1);
    int8_t *b = calloc(k * n, 1);
    float *cf = malloc(m * n * sizeof(float));
    int32_t *ci = malloc(m * n * sizeof(int32_t));
    CHECK(a != NULL && b != NULL && cf != NULL && ci != NULL);
    if (a == NULL || b == NULL || cf == NULL || ci == NULL) {
        free(a);
        free(b);
        free(cf);
        free(ci);
        return;
    }
    const size_t terms = 1042;
    for (size_t i = 0; i < m; i++) {
        int8_t *arow = a + i * k;
        memset(arow, 127, terms);
        arow[terms] = 1;
        memset(arow + pass1_start, 127, terms);
    }
    for (size_t p = 0; p < terms; p++) {
        memset(b + p * n, 127, n);
    }
    memset(b + terms * n, 1, n);
    for (size_t p = 0; p < terms; p++) {
        memset(b + (pass1_start + p) * n, (int8_t)(-127), n);
    }
    for (size_t i = 0; i < m * n; i++) {
        cf[i] = NAN;
        ci[i] = POISON_I32;
    }
    CHECK(bm_sme_igemm_f32(m, n, k, a, b, cf, threads) == BM_OK);
    CHECK(bm_sme_igemm(m, n, k, a, b, ci, threads) == BM_OK);
    const float want_f = 1.0f;
    uint64_t wrong_f = 0, wrong_i = 0;
    for (size_t i = 0; i < m * n; i++) {
        wrong_f += memcmp(&cf[i], &want_f, sizeof(float)) != 0;
        wrong_i += ci[i] != 1;
    }
    if (wrong_f != 0 || wrong_i != 0) {
        fprintf(stderr,
                "multipass %s (%zux%zux%zu): wrong_f=%llu (got[0]=%.9g) "
                "wrong_i=%llu (got[0]=%d)\n",
                label, m, n, k, (unsigned long long)wrong_f, (double)cf[0],
                (unsigned long long)wrong_i, ci[0]);
    }
    CHECK(wrong_f == 0);
    CHECK(wrong_i == 0);
    free(a);
    free(b);
    free(cf);
    free(ci);
}

static void test_multipass_exact_i32(void)
{
    // Wide path (m <= 16, k > KC_WIDE = 4096)
    check_multipass_canceling(13, 67, 5201, 4096, 2, "wide");
    // Thin unpacked path (m in 17..64, k > THIN_UNPACKED_KC = 1536)
    check_multipass_canceling(35, 67, 3203, 1536, 2, "thin_unpacked");
    // Narrow-B path (n <= 32, ops >= 5e8, k > NARROW_KC = 4096)
    check_multipass_canceling(1601, 27, 6001, 4096, 4, "narrow_b");
    // Whole c_acc multi-pass (k > KC_DEEP = 16384 -> passes = 2, kc = 8196)
    check_multipass_canceling(65, 67, 16385, 8196, 2, "c_acc_small");
    check_multipass_canceling(257, 769, 16385, 8196, 2, "c_acc_ahead");
    // Huge multi-pass past C_ACC_MAX_ELEMS (4097 * 4097 = 16,785,409 > 2^24)
    check_multipass_canceling(4097, 4097, 16385, 8196, 2, "huge_multipass");
}

static void test_arguments(void)
{
    int32_t ci[6] = {1, 2, 3, 4, 5, 6};
    float cf[6] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    CHECK(bm_sme_igemm(2, 3, 0, NULL, NULL, ci, 1) == BM_OK);
    CHECK(bm_sme_igemm_f32(2, 3, 0, NULL, NULL, cf, 1) == BM_OK);
    for (int i = 0; i < 6; i++) {
        CHECK(ci[i] == 0);
        CHECK(cf[i] == 0.0f);
    }
    for (int i = 0; i < 6; i++) {
        ci[i] = 77;
        cf[i] = 77.0f;
    }
    CHECK(bm_sme_igemm(2, 3, 0, NULL, NULL, ci, 4) == BM_OK);
    CHECK(bm_sme_igemm_f32(2, 3, 0, NULL, NULL, cf, 4) == BM_OK);
    for (int i = 0; i < 6; i++) {
        CHECK(ci[i] == 0);
        CHECK(cf[i] == 0.0f);
    }

    int8_t a[4] = {-128, 2, 3, 127};
    int8_t b[4] = {1, 0, 0, 1};
    ci[0] = 999;
    cf[0] = 999.0f;
    CHECK(bm_sme_igemm(0, 2, 2, a, b, ci, 1) == BM_OK);
    CHECK(bm_sme_igemm(2, 0, 2, a, b, ci, 1) == BM_OK);
    CHECK(bm_sme_igemm_f32(0, 2, 2, a, b, cf, 1) == BM_OK);
    CHECK(bm_sme_igemm_f32(2, 0, 2, a, b, cf, 1) == BM_OK);
    CHECK(ci[0] == 999 && cf[0] == 999.0f);

    CHECK(bm_sme_igemm(2, 2, 2, NULL, b, ci, 1) == BM_ERR_ARG);
    CHECK(bm_sme_igemm(2, 2, 2, a, NULL, ci, 1) == BM_ERR_ARG);
    CHECK(bm_sme_igemm(2, 2, 2, a, b, NULL, 1) == BM_ERR_ARG);
    CHECK(bm_sme_igemm_f32(2, 2, 2, NULL, b, cf, 1) == BM_ERR_ARG);
    CHECK(bm_sme_igemm_f32(2, 2, 2, a, NULL, cf, 1) == BM_ERR_ARG);
    CHECK(bm_sme_igemm_f32(2, 2, 2, a, b, NULL, 1) == BM_ERR_ARG);
    CHECK(bm_sme_igemm(2, 2, 2, a, b, ci, BM_SME_MAX_THREADS + 1) ==
          BM_ERR_RANGE);
    CHECK(bm_sme_igemm_f32(2, 2, 2, a, b, cf, BM_SME_MAX_THREADS + 1) ==
          BM_ERR_RANGE);
    CHECK(bm_sme_igemm(SIZE_MAX / 2, 4, 4, a, b, ci, 1) == BM_ERR_RANGE);
    CHECK(bm_sme_igemm_f32(SIZE_MAX / 2, 4, 4, a, b, cf, 1) == BM_ERR_RANGE);
    CHECK(bm_sme_igemm(1, 1, SIZE_MAX, a, b, ci, 1) == BM_ERR_RANGE);
    CHECK(bm_sme_igemm_f32(1, 1, SIZE_MAX, a, b, cf, 1) == BM_ERR_RANGE);
    CHECK(ci[0] == 999 && cf[0] == 999.0f);

    CHECK(bm_sme_igemm(2, 2, 2, a, b, ci, 1) == BM_OK);
    CHECK(bm_sme_igemm_f32(2, 2, 2, a, b, cf, 1) == BM_OK);
    CHECK(ci[0] == -128 && ci[1] == 2 && ci[2] == 3 && ci[3] == 127);
    CHECK(cf[0] == -128.0f && cf[1] == 2.0f && cf[2] == 3.0f &&
          cf[3] == 127.0f);

    CHECK(bm_sme_igemm_default_threads(16, 16, 16) == 1);
    CHECK(bm_sme_igemm_default_threads(4096, 4096, 4096) >= 1);
    CHECK(bm_sme_igemm_default_threads(4096, 4096, 4096) <= BM_SME_MAX_THREADS);
    CHECK(bm_sme_igemm_default_threads(2048, 24, 5120) > 2);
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
        bad += check_igemm_sampled(job->m, job->n, job->k, job->threads,
                                   job->seed + (uint32_t)i * 17u);
    }
    job->failed = bad;
    return NULL;
}

// Six concurrent callers contending for the shared pool, exercising both
// parallel lock-free pipelines and the busy-pool serial fallback under TSan.
static void test_concurrent(void)
{
    concurrent_job jobs[6] = {
        {.m = 1025, .n = 1027, .k = 1029, .threads = 2, .seed = 101, .iters = 2},
        {.m = 1501, .n = 1503, .k = 1501, .threads = 2, .seed = 202, .iters = 2},
        {.m = 513, .n = 2053, .k = 2049, .threads = 2, .seed = 303, .iters = 2},
        {.m = 3105, .n = 1027, .k = 2049, .threads = 2, .seed = 404, .iters = 2},
        {.m = 129, .n = 2051, .k = 2049, .threads = 2, .seed = 505, .iters = 2},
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
    test_signedness_extremes();
    test_multipass_exact_i32();

    // Non-multiple m, n, k covering k % 4 in {0, 1, 2, 3} and edge boundaries.
    static const size_t dims[] = {1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65};
    static const size_t ks[] = {1, 2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 65, 255,
                                257};
    int failed = 0;
    for (size_t i = 0; i < sizeof dims / sizeof dims[0]; i++) {
        for (size_t j = 0; j < sizeof dims / sizeof dims[0]; j++) {
            const size_t k = ks[(i * 7 + j * 3) % (sizeof ks / sizeof ks[0])];
            failed += check_igemm_full(dims[i], dims[j], k, 1,
                                       (uint32_t)(i * 131 + j * 37 + k + 1));
        }
    }
    CHECK(failed == 0);

    static const size_t shapes[][4] = {
        {33, 47, 1, 1},      {33, 47, 2, 2},      {33, 47, 3, 2},
        {33, 47, 4, 2},      {33, 47, 5, 2},      {33, 47, 7, 2},
        {33, 47, 63, 2},     {33, 47, 64, 2},     {33, 47, 65, 2},
        {33, 47, 255, 1},    {33, 47, 257, 2},    {8, 300, 513, 2},
        {300, 8, 513, 3},    {130, 140, 700, 4},  {16, 1024, 129, 2},
        {200, 77, 17, 16},   {3, 5, 7, 16},       {97, 1, 1025, 2},
        {1, 97, 1025, 2},    {100, 100, 1, 0},    {64, 2000, 3, 0},
        {300, 200, 9, 4},    {77, 130, 16, 3},    {77, 130, 63, 2},
        {77, 130, 64, 2},    {77, 130, 65, 2},    {48, 48, 1000, 2},
        {48, 65, 2049, 2},   {49, 65, 4097, 2},   {63, 65, 8193, 2},
        {16, 600, 4097, 2},  {16, 130, 8193, 2},  {129, 31, 4097, 4},
        {96, 96, 64, 2},     {97, 96, 65, 2},     {17, 1027, 1025, 2},
        {65, 67, 4097, 2},   {65, 67, 8193, 2},
    };
    failed = 0;
    for (size_t s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
        failed += check_igemm_full(shapes[s][0], shapes[s][1], shapes[s][2],
                                   (uint32_t)shapes[s][3],
                                   (uint32_t)(1000 + s * 19));
    }
    CHECK(failed == 0);

    // Larger sampled shapes exercising pack-ahead dyn, odd-block ring, wide
    // row-split, tall macro-block (single-pass, multi-group, multi-pass),
    // column-cut pack-ahead, thin-unpacked, and BM_SME_MAX_THREADS bounds.
    static const size_t large[][4] = {
        {256, 256, 256, 0},
        {512, 512, 512, 0},
        {1000, 1000, 1000, 0},
        {1024, 1024, 1024, 0},
        {1500, 1500, 1500, 2},
        {1501, 1503, 1501, 2},
        {1500, 1500, 1500, BM_SME_MAX_THREADS - 1},
        {1500, 1500, 1500, BM_SME_MAX_THREADS},
        {2048, 2048, 2048, 0},
        {257, 2051, 2049, 0},
        {513, 2053, 2049, 2},
        {129, 2051, 2049, 2},
        {129, 2051, 2049, BM_SME_MAX_THREADS - 1},
        {129, 2051, 2049, BM_SME_MAX_THREADS},
        {3105, 1027, 2049, 0},
        {3105, 2203, 4097, 2},
        {4097, 4097, 67, 0},
        {2048, 24, 5120, 0},
        {33, 2051, 4097, 0},
    };
    failed = 0;
    for (size_t s = 0; s < sizeof large / sizeof large[0]; s++) {
        failed += check_igemm_sampled(large[s][0], large[s][1], large[s][2],
                                      (uint32_t)large[s][3],
                                      (uint32_t)(2000 + s * 29));
    }
    CHECK(failed == 0);

    test_concurrent();
}

// Bit-for-bit parity check between bm_sme_igemm_f32, MPSMatrixMultiplication
// (MPSDataTypeInt8 -> MPSDataTypeFloat32 with padded rowBytes), and exact
// int64 reference on exact-range [-16, 15] inputs.
static void check_mps_parity(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             uint32_t m, uint32_t n, uint32_t k, uint32_t seed)
{
    @autoreleasepool {
        const NSUInteger ra =
            [MPSMatrixDescriptor rowBytesForColumns:k
                                           dataType:MPSDataTypeInt8];
        const NSUInteger rb =
            [MPSMatrixDescriptor rowBytesForColumns:n
                                           dataType:MPSDataTypeInt8];
        const NSUInteger rc =
            [MPSMatrixDescriptor rowBytesForColumns:n
                                           dataType:MPSDataTypeFloat32];
        int8_t *a = malloc((size_t)m * k);
        int8_t *b = malloc((size_t)k * n);
        float *ours = malloc((size_t)m * n * sizeof(float));
        id<MTLBuffer> ba = [dev newBufferWithLength:(size_t)m * ra
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:(size_t)k * rb
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [dev newBufferWithLength:(size_t)m * rc
                                            options:MTLResourceStorageModeShared];
        CHECK(a != NULL && b != NULL && ours != NULL && ba != nil &&
              bb != nil && bc != nil);
        if (a == NULL || b == NULL || ours == NULL || ba == nil || bb == nil ||
            bc == nil) {
            free(a);
            free(b);
            free(ours);
            return;
        }
        memset(ba.contents, 0, (size_t)m * ra);
        memset(bb.contents, 0, (size_t)k * rb);
        memset(bc.contents, 0, (size_t)m * rc);
        for (size_t i = 0; i < (size_t)m * k; i++) {
            a[i] = rand_exact_i8(&seed);
        }
        for (size_t i = 0; i < (size_t)k * n; i++) {
            b[i] = rand_exact_i8(&seed);
        }
        for (uint32_t r = 0; r < m; r++) {
            memcpy((int8_t *)ba.contents + (size_t)r * ra, a + (size_t)r * k, k);
        }
        for (uint32_t r = 0; r < k; r++) {
            memcpy((int8_t *)bb.contents + (size_t)r * rb, b + (size_t)r * n, n);
        }
        CHECK(bm_sme_igemm_f32(m, n, k, a, b, ours, 0) == BM_OK);

        MPSMatrixDescriptor *da =
            [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                  columns:k
                                                 rowBytes:ra
                                                 dataType:MPSDataTypeInt8];
        MPSMatrixDescriptor *db =
            [MPSMatrixDescriptor matrixDescriptorWithRows:k
                                                  columns:n
                                                 rowBytes:rb
                                                 dataType:MPSDataTypeInt8];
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
        uint64_t ref_diff = 0;
        for (uint32_t r = 0; r < m; r++) {
            const float *mps_row =
                (const float *)((const uint8_t *)bc.contents + (size_t)r * rc);
            const float *our_row = ours + (size_t)r * n;
            for (uint32_t j = 0; j < n; j++) {
                if (memcmp(&our_row[j], &mps_row[j], sizeof(float)) != 0) {
                    if (mps_diff == 0) {
                        fprintf(stderr,
                                "igemm_hw %ux%ux%u: (%u,%u) ours=%.9g "
                                "mps=%.9g\n",
                                m, n, k, r, j, (double)our_row[j],
                                (double)mps_row[j]);
                    }
                    mps_diff++;
                }
            }
        }
        // Full exact int64 reference on smaller shapes, sampled on 512^3.
        const uint32_t step = (m >= 512 && n >= 512) ? 17 : 1;
        for (uint32_t r = 0; r < m; r += step) {
            for (uint32_t j = 0; j < n; j += step) {
                int64_t sum = 0;
                for (uint32_t p = 0; p < k; p++) {
                    sum += (int64_t)a[(size_t)r * k + p] *
                           (int64_t)b[(size_t)p * n + j];
                }
                float want = (float)sum;
                if (memcmp(&ours[(size_t)r * n + j], &want, sizeof(float)) !=
                    0) {
                    ref_diff++;
                }
            }
        }
        CHECK(mps_diff == 0);
        CHECK(ref_diff == 0);
        free(a);
        free(b);
        free(ours);
    }
}

static void test_hw(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil);
        if (dev == nil) {
            return;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);
        if (q == nil) {
            return;
        }
        check_mps_parity(dev, q, 64, 64, 64, 0x1001u);
        check_mps_parity(dev, q, 129, 257, 67, 0x2002u);
        check_mps_parity(dev, q, 512, 512, 512, 0x3003u);
        check_mps_parity(dev, q, 17, 131, 65, 0x4004u);
        check_mps_parity(dev, q, 1, 513, 257, 0x5005u);
        check_mps_parity(dev, q, 33, 35, 4097, 0x6006u);
    }
}

int main(int argc, char **argv)
{
    if (!bm_sme_i8_present()) {
        return 77;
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
