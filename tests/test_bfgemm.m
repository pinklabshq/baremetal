// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gemm_plan.h"
#include "gpu_gemm.h"
#include "sgemm_hetero.h"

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

#define U_F32 (1.0 / 16777216.0)
#define U_BF16 (1.0 / 256.0)
#define CANARY 16
#define CANARY_BITS 0x7e57u
#define NAN_BF16 0x7fc0u

static uint32_t next_word(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static uint16_t to_bf16_bits(float v)
{
    uint32_t u;
    memcpy(&u, &v, sizeof u);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

static float from_bf16_bits(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float v;
    memcpy(&v, &u, sizeof v);
    return v;
}

// k / 128 for k in [-128, 128): exact in bfloat16, float32, and double.
static uint16_t rand_bf16(uint32_t *state)
{
    int k = (int)(next_word(state) >> 24) - 128;
    return to_bf16_bits((float)k / 128.0f);
}

typedef struct guarded_bf {
    uint16_t *base;
    uint16_t *p;
    size_t n;
} guarded_bf;

static guarded_bf guarded_alloc(size_t n, size_t offset)
{
    guarded_bf g;
    g.n = n;
    g.base = malloc((n + 2 * CANARY + offset) * sizeof(uint16_t));
    g.p = g.base + CANARY + offset;
    for (size_t i = 0; i < CANARY; i++) {
        g.p[-1 - (ptrdiff_t)i] = CANARY_BITS;
        g.p[n + i] = CANARY_BITS;
    }
    return g;
}

static int guarded_intact(const guarded_bf *g)
{
    for (size_t i = 0; i < CANARY; i++) {
        if (g->p[-1 - (ptrdiff_t)i] != CANARY_BITS ||
            g->p[g->n + i] != CANARY_BITS) {
            return 0;
        }
    }
    return 1;
}

static int check_sme_full(size_t m, size_t n, size_t k, uint32_t threads,
                          uint32_t seed)
{
    guarded_bf a = guarded_alloc(m * k, 1);
    guarded_bf b = guarded_alloc(k * n, 2);
    guarded_bf c = guarded_alloc(m * n, 3);
    for (size_t i = 0; i < m * k; i++) {
        a.p[i] = rand_bf16(&seed);
    }
    for (size_t i = 0; i < k * n; i++) {
        b.p[i] = rand_bf16(&seed);
    }
    for (size_t i = 0; i < m * n; i++) {
        c.p[i] = NAN_BF16;
    }
    int failed = bm_sme_bfgemm(m, n, k, a.p, b.p, c.p, threads) != BM_OK;
    for (size_t i = 0; i < m && !failed; i++) {
        for (size_t j = 0; j < n; j++) {
            double ref = 0.0;
            double mag = 0.0;
            for (size_t p = 0; p < k; p++) {
                double t = (double)from_bf16_bits(a.p[i * k + p]) *
                           (double)from_bf16_bits(b.p[p * n + j]);
                ref += t;
                mag += fabs(t);
            }
            float got = from_bf16_bits(c.p[i * n + j]);
            double tol = (double)k * U_F32 * mag + U_BF16 * fabs(ref);
            if (!isfinite(got) || fabs((double)got - ref) > tol) {
                fprintf(stderr,
                        "bfgemm %zux%zux%zu t=%u: C[%zu][%zu]=%.6g ref=%.9g "
                        "err=%.3g tol=%.3g\n",
                        m, n, k, threads, i, j, (double)got, ref,
                        fabs((double)got - ref), tol);
                failed = 1;
                break;
            }
        }
    }
    failed |= !guarded_intact(&a) || !guarded_intact(&b) || !guarded_intact(&c);
    free(a.base);
    free(b.base);
    free(c.base);
    return failed;
}

static int check_sme_sampled(size_t m, size_t n, size_t k, uint32_t threads,
                             uint32_t seed)
{
    guarded_bf a = guarded_alloc(m * k, 1);
    guarded_bf b = guarded_alloc(k * n, 2);
    guarded_bf c = guarded_alloc(m * n, 3);
    for (size_t i = 0; i < m * k; i++) {
        a.p[i] = rand_bf16(&seed);
    }
    for (size_t i = 0; i < k * n; i++) {
        b.p[i] = rand_bf16(&seed);
    }
    for (size_t i = 0; i < m * n; i++) {
        c.p[i] = NAN_BF16;
    }
    int failed = bm_sme_bfgemm(m, n, k, a.p, b.p, c.p, threads) != BM_OK;
    const size_t rows[] = {0,      1,      16,     31,     32,
                           m / 2 - 1, m / 2, m - 33, m - 32, m - 17,
                           m - 2,  m - 1};
    const size_t cols[] = {0,      1,      16,     31,     32,
                           127 < n ? 127 : n - 1,
                           128 < n ? 128 : n - 1,
                           n / 2 - 1, n / 2, n - 33, n - 32, n - 17,
                           n - 2,  n - 1};
    for (size_t r = 0; r < sizeof rows / sizeof rows[0] && !failed; r++) {
        const size_t i = rows[r] < m ? rows[r] : m - 1;
        for (size_t s = 0; s < sizeof cols / sizeof cols[0]; s++) {
            const size_t j = cols[s] < n ? cols[s] : n - 1;
            double ref = 0.0;
            double mag = 0.0;
            for (size_t p = 0; p < k; p++) {
                double t = (double)from_bf16_bits(a.p[i * k + p]) *
                           (double)from_bf16_bits(b.p[p * n + j]);
                ref += t;
                mag += fabs(t);
            }
            float got = from_bf16_bits(c.p[i * n + j]);
            double tol = (double)k * U_F32 * mag + U_BF16 * fabs(ref);
            if (!isfinite(got) || fabs((double)got - ref) > tol) {
                fprintf(stderr,
                        "bfgemm %zux%zux%zu t=%u: C[%zu][%zu]=%.6g ref=%.9g "
                        "err=%.3g tol=%.3g\n",
                        m, n, k, threads, i, j, (double)got, ref,
                        fabs((double)got - ref), tol);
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

// Exact integer probe: inputs from {-1, 0, 1}. Every partial sum is an exact
// float32 integer regardless of summation order, so the single nearest-even
// conversion on store must match to_bf16_bits((float)sum) bit for bit.
static int check_sme_exact_int(size_t m, size_t n, size_t k, uint32_t threads,
                               uint32_t seed)
{
    uint16_t *a = malloc(m * k * sizeof(uint16_t));
    uint16_t *b = malloc(k * n * sizeof(uint16_t));
    uint16_t *c = malloc(m * n * sizeof(uint16_t));
    if (a == NULL || b == NULL || c == NULL) {
        free(a);
        free(b);
        free(c);
        return 1;
    }
    const size_t stride = k > 2048 ? (k + 2047) / 2048 : 1;
    for (size_t i = 0; i < m; i++) {
        for (size_t p = 0; p < k; p++) {
            float v = (p % stride == 0)
                          ? (float)((int)(next_word(&seed) % 3u) - 1)
                          : 0.0f;
            a[i * k + p] = to_bf16_bits(v);
        }
    }
    for (size_t p = 0; p < k; p++) {
        for (size_t j = 0; j < n; j++) {
            float v = (p % stride == 0)
                          ? (float)((int)(next_word(&seed) % 3u) - 1)
                          : 0.0f;
            b[p * n + j] = to_bf16_bits(v);
        }
    }
    for (size_t i = 0; i < m * n; i++) {
        c[i] = NAN_BF16;
    }
    int failed = bm_sme_bfgemm(m, n, k, a, b, c, threads) != BM_OK;
    for (size_t i = 0; i < m && !failed; i++) {
        for (size_t j = 0; j < n; j++) {
            int32_t sum = 0;
            for (size_t p = 0; p < k; p += stride) {
                sum += (int32_t)from_bf16_bits(a[i * k + p]) *
                       (int32_t)from_bf16_bits(b[p * n + j]);
            }
            uint16_t want = to_bf16_bits((float)sum);
            if (c[i * n + j] != want) {
                fprintf(stderr,
                        "bfgemm exact %zux%zux%zu t=%u: C[%zu][%zu]=0x%04x "
                        "want=0x%04x (%d)\n",
                        m, n, k, threads, i, j, c[i * n + j], want, sum);
                failed = 1;
                break;
            }
        }
    }
    free(a);
    free(b);
    free(c);
    return failed;
}

// Multi-pass canceling-sum helper: pass 0 sums +1024 + 0.0625 (ULP(1024) in
// bfloat16 is 8.0, so intermediate narrowing to bfloat16 drops 0.0625), and the
// final pass cancels -1024. Strict float32 accumulation recovers 0.0625 bit
// for bit on every element.
static void check_multipass_cancel(size_t m, size_t n, size_t k,
                                   uint32_t threads)
{
    uint16_t *a = calloc(m * k, sizeof(uint16_t));
    uint16_t *b = calloc(k * n, sizeof(uint16_t));
    uint16_t *c = malloc(m * n * sizeof(uint16_t));
    CHECK(a != NULL && b != NULL && c != NULL);
    if (a != NULL && b != NULL && c != NULL) {
        const uint16_t one = to_bf16_bits(1.0f);
        const uint16_t big = to_bf16_bits(1024.0f);
        const uint16_t neg_big = to_bf16_bits(-1024.0f);
        const uint16_t small = to_bf16_bits(0.0625f);
        for (size_t i = 0; i < m; i++) {
            a[i * k + 0] = big;
            a[i * k + 1] = small;
            a[i * k + (k - 1)] = neg_big;
        }
        for (size_t j = 0; j < n; j++) {
            b[0 * n + j] = one;
            b[1 * n + j] = one;
            b[(k - 1) * n + j] = one;
        }
        CHECK(bm_sme_bfgemm(m, n, k, a, b, c, threads) == BM_OK);
        uint64_t wrong = 0;
        for (size_t i = 0; i < m * n; i++) {
            wrong += c[i] != small;
        }
        CHECK(wrong == 0);
    }
    free(a);
    free(b);
    free(c);
}

static void test_sme_multipass_f32_acc(void)
{
    // m <= 16 wide stack c_buf path (k > KC_WIDE = 2048).
    check_multipass_cancel(15, 65, 4097, 2);
    // narrow_wide c_blk path (m > 16, n <= 32, k > NARROW_KC = 2048, >= 0.5GF).
    check_multipass_cancel(2048, 24, 5121, 0);
    // Whole c_acc path (m * n <= 16M, k > KC_DEEP = 8192).
    check_multipass_cancel(33, 35, 8193, 2);
    // Bounded per-part c_acc_parts huge_multipass path (m * n > 16M, k > 8192).
    check_multipass_cancel(4097, 4097, 8193, 2);
}

static void test_sme_arguments(void)
{
    CHECK(bm_gemm_dtype_bytes(BM_GEMM_F32) == 4u);
    CHECK(bm_gemm_dtype_bytes(BM_GEMM_F16) == 2u);
    CHECK(bm_gemm_dtype_bytes(BM_GEMM_BF16) == 2u);
    CHECK(bm_gemm_dtype_bytes((bm_gemm_dtype)99) == 0u);

    // Verify k/128 for k in [-128, 128) is lossless in bfloat16.
    for (int k = -128; k < 128; k++) {
        float v = (float)k / 128.0f;
        CHECK(from_bf16_bits(to_bf16_bits(v)) == v);
    }

    uint16_t c[6] = {1, 2, 3, 4, 5, 6};
    CHECK(bm_sme_bfgemm(2, 3, 0, NULL, NULL, c, 1) == BM_OK);
    for (int i = 0; i < 6; i++) {
        CHECK(c[i] == 0);
    }
    for (int i = 0; i < 6; i++) {
        c[i] = 0x3f80u;
    }
    CHECK(bm_sme_bfgemm(2, 3, 0, NULL, NULL, c, 4) == BM_OK);
    for (int i = 0; i < 6; i++) {
        CHECK(c[i] == 0);
    }
    uint16_t a[4] = {to_bf16_bits(1.0f), to_bf16_bits(2.0f), to_bf16_bits(3.0f),
                     to_bf16_bits(4.0f)};
    uint16_t b[4] = {to_bf16_bits(1.0f), 0, 0, to_bf16_bits(1.0f)};
    c[0] = to_bf16_bits(9.0f);
    CHECK(bm_sme_bfgemm(0, 2, 2, a, b, c, 1) == BM_OK);
    CHECK(bm_sme_bfgemm(2, 0, 2, a, b, c, 1) == BM_OK);
    CHECK(c[0] == to_bf16_bits(9.0f));
    CHECK(bm_sme_bfgemm(2, 2, 2, NULL, b, c, 1) == BM_ERR_ARG);
    CHECK(bm_sme_bfgemm(2, 2, 2, a, NULL, c, 1) == BM_ERR_ARG);
    CHECK(bm_sme_bfgemm(2, 2, 2, a, b, NULL, 1) == BM_ERR_ARG);
    CHECK(bm_sme_bfgemm(2, 2, 2, a, b, c, BM_SME_MAX_THREADS + 1) ==
          BM_ERR_RANGE);
    CHECK(bm_sme_bfgemm(SIZE_MAX / 2, 4, 4, a, b, c, 1) == BM_ERR_RANGE);
    CHECK(c[0] == to_bf16_bits(9.0f));
    CHECK(bm_sme_bfgemm(2, 2, 2, a, b, c, 1) == BM_OK);
    CHECK(c[0] == a[0] && c[1] == a[1] && c[2] == a[2] && c[3] == a[3]);

    CHECK(bm_sme_bfgemm_default_threads(16, 16, 16) == 1);
    CHECK(bm_sme_bfgemm_default_threads(4096, 4096, 4096) >= 1);
    CHECK(bm_sme_bfgemm_default_threads(4096, 4096, 4096) <=
          BM_SME_MAX_THREADS);
    CHECK(bm_sme_bfgemm_default_threads(2048, 24, 5120) > 2);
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
        bad += check_sme_sampled(job->m, job->n, job->k, job->threads,
                                 job->seed + (uint32_t)i * 17u);
    }
    job->failed = bad;
    return NULL;
}

// Six callers contending for the shared pool simultaneously, exercising both
// parallel pipelines and the busy-pool serial fallback under TSan.
static void test_sme_concurrent(void)
{
    concurrent_job jobs[6] = {
        {.m = 1025, .n = 1027, .k = 1029, .threads = 2, .seed = 101, .iters = 2},
        {.m = 1501, .n = 1503, .k = 1501, .threads = 2, .seed = 202, .iters = 2},
        {.m = 513, .n = 2053, .k = 1027, .threads = 2, .seed = 303, .iters = 2},
        {.m = 3105, .n = 1027, .k = 1029, .threads = 2, .seed = 404, .iters = 2},
        {.m = 129, .n = 2051, .k = 2049, .threads = 2, .seed = 505, .iters = 2},
        {.m = 991, .n = 1025, .k = 8203, .threads = 2, .seed = 606, .iters = 1},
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

static void test_sme_cpu(void)
{
    test_sme_arguments();
    test_sme_multipass_f32_acc();

    static const size_t dims[] = {1,  2,  7,  15, 16, 17, 31,
                                  32, 33, 49, 63, 64, 65, 97};
    static const size_t ks[] = {1, 2, 3, 17, 31, 32, 33, 65, 513};
    int failed = 0;
    for (size_t i = 0; i < sizeof dims / sizeof dims[0]; i++) {
        for (size_t j = 0; j < sizeof dims / sizeof dims[0]; j++) {
            for (size_t l = 0; l < sizeof ks / sizeof ks[0]; l += 2) {
                failed += check_sme_full(dims[i], dims[j], ks[l], 1,
                                         (uint32_t)(i * 131 + j * 37 + l + 1));
            }
        }
    }
    CHECK(failed == 0);

    static const size_t shapes[][4] = {
        {33, 47, 257, 1},   {33, 47, 600, 2},    {8, 300, 513, 2},
        {300, 8, 513, 3},   {130, 140, 700, 4},  {16, 1024, 129, 2},
        {200, 77, 17, 16},  {3, 5, 7, 16},       {97, 1, 1025, 2},
        {1, 97, 1025, 2},   {100, 100, 1, 0},    {64, 2000, 3, 0},
        {300, 200, 9, 4},   {77, 130, 16, 3},    {77, 130, 31, 2},
        {77, 130, 32, 2},   {77, 130, 33, 2},    {48, 48, 1000, 2},
        {48, 65, 2049, 2},  {49, 65, 4097, 2},   {63, 65, 8193, 2},
        {16, 600, 2049, 2}, {16, 130, 4097, 2},  {129, 31, 4097, 4},
        {96, 96, 64, 2},    {97, 96, 65, 2},     {17, 1027, 1025, 2},
        {255, 255, 255, 2}, {257, 257, 257, 2},
    };
    failed = 0;
    for (size_t s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
        failed += check_sme_full(shapes[s][0], shapes[s][1], shapes[s][2],
                                 (uint32_t)shapes[s][3],
                                 (uint32_t)(1000 + s * 19));
    }
    CHECK(failed == 0);

    // Exact integer probes across single-pass and multi-pass shapes.
    failed = 0;
    failed += check_sme_exact_int(33, 35, 17, 1, 51);
    failed += check_sme_exact_int(65, 67, 32, 2, 52);
    failed += check_sme_exact_int(65, 67, 33, 2, 53);
    failed += check_sme_exact_int(129, 131, 513, 0, 54);
    failed += check_sme_exact_int(17, 65, 2048, 2, 55);
    failed += check_sme_exact_int(49, 65, 8193, 2, 56);
    CHECK(failed == 0);

    // Larger sampled shapes reaching pack-ahead dyn, odd-block ring, wide
    // row-split, tall macro-block (single-pass, multi-group, multi-pass),
    // column-cut pack-ahead, and BM_SME_MAX_THREADS bounds.
    static const size_t large[][4] = {
        {1000, 1000, 1000, 0},
        {1024, 1024, 1024, 0},
        {1500, 1500, 1500, 2},
        {1501, 1503, 1501, 2},
        {1500, 1500, 1500, BM_SME_MAX_THREADS - 1},
        {1500, 1500, 1500, BM_SME_MAX_THREADS},
        {991, 1025, 8203, 2},
        {991, 1025, 8203, 3},
        {257, 2051, 2049, 0},
        {513, 2053, 1027, 2},
        {129, 2051, 2049, 2},
        {129, 2051, 2049, BM_SME_MAX_THREADS - 1},
        {129, 2051, 2049, BM_SME_MAX_THREADS},
        {3105, 1027, 1029, 0},
        {3105, 771, 8203, 2},
        {3105, 2203, 2049, 2},
        {3105, 3137, 2049, 2},
        {2048, 24, 5120, 0},
    };
    failed = 0;
    for (size_t s = 0; s < sizeof large / sizeof large[0]; s++) {
        failed += check_sme_sampled(large[s][0], large[s][1], large[s][2],
                                    (uint32_t)large[s][3],
                                    (uint32_t)(2000 + s * 29));
    }
    CHECK(failed == 0);

    test_sme_concurrent();
}

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;

static void fill_exact_bf16(uint16_t *x, size_t n, uint32_t seed)
{
    uint32_t state = seed | 1u;
    for (size_t i = 0; i < n; i++) {
        x[i] = to_bf16_bits((float)((int)(next_word(&state) % 3u) - 1));
    }
}

static bm_status reference_bfgemm(void *ctx, uint32_t rows, uint32_t n,
                                  uint32_t k, const uint16_t *a,
                                  const uint16_t *b, uint16_t *c)
{
    (void)ctx;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t j = 0; j < n; j++) {
            float sum = 0.0f;
            for (uint32_t t = 0; t < k; t++) {
                sum += from_bf16_bits(a[(size_t)r * k + t]) *
                       from_bf16_bits(b[(size_t)t * n + j]);
            }
            c[(size_t)r * n + j] = to_bf16_bits(sum);
        }
    }
    return BM_OK;
}

typedef struct bfbuffers {
    id<MTLBuffer> a;
    id<MTLBuffer> b;
    id<MTLBuffer> c;
    uint16_t *reference;
    uint32_t m;
    uint32_t n;
    uint32_t k;
} bfbuffers;

static id<MTLBuffer> shared_bf16s(size_t count)
{
    return [device newBufferWithLength:count * sizeof(uint16_t)
                              options:MTLResourceStorageModeShared];
}

static int set_up_bf(bfbuffers *buf, uint32_t m, uint32_t n, uint32_t k)
{
    buf->a = nil;
    buf->b = nil;
    buf->c = nil;
    buf->reference = NULL;
    buf->m = m;
    buf->n = n;
    buf->k = k;
    buf->a = shared_bf16s((size_t)m * k);
    buf->b = shared_bf16s((size_t)k * n);
    buf->c = shared_bf16s((size_t)m * n);
    buf->reference = malloc((size_t)m * n * sizeof(uint16_t));
    if (buf->a == nil || buf->b == nil || buf->c == nil ||
        buf->reference == NULL) {
        return 0;
    }
    fill_exact_bf16(buf->a.contents, (size_t)m * k, 0x9e3779b9u);
    fill_exact_bf16(buf->b.contents, (size_t)k * n, 0x2545f491u);
    return reference_bfgemm(NULL, m, n, k, buf->a.contents, buf->b.contents,
                            buf->reference) == BM_OK;
}

static void tear_down_bf(bfbuffers *buf)
{
    free(buf->reference);
    buf->reference = NULL;
    buf->a = nil;
    buf->b = nil;
    buf->c = nil;
}

static void poison_bf(const bfbuffers *buf)
{
    uint16_t *c = buf->c.contents;
    size_t count = (size_t)buf->m * buf->n;
    for (size_t i = 0; i < count; i++) {
        c[i] = NAN_BF16;
    }
}

static void compare_bf(const bfbuffers *buf, const char *what,
                       uint32_t gpu_rows)
{
    const uint16_t *got = buf->c.contents;
    size_t count = (size_t)buf->m * buf->n;
    uint64_t differ = 0;
    uint64_t first = 0;
    for (size_t i = 0; i < count; i++) {
        if (got[i] != buf->reference[i]) {
            if (differ == 0) {
                first = i;
            }
            differ++;
        }
    }
    CHECK(differ == 0);
    if (differ != 0) {
        fprintf(stderr,
                "%s %ux%ux%u gpu_rows=%u: %llu of %zu elements differ, first "
                "at (%zu, %zu) got=0x%04x want=0x%04x\n",
                what, buf->m, buf->n, buf->k, gpu_rows,
                (unsigned long long)differ, count, (size_t)first / buf->n,
                (size_t)first % buf->n, got[first], buf->reference[first]);
    }
}

// Standalone Metal GPU BM_GEMM_BF16 check (folded, ragged, odd k, multi-pass
// concurrent, and split-K with float32 partials -> bfloat reduce).
static void test_gpu_standalone_bf16(uint32_t m, uint32_t n, uint32_t k,
                                     uint32_t force_splits, const char *label)
{
    bfbuffers buf;
    if (!set_up_bf(&buf, m, n, k)) {
        CHECK(!"cannot allocate standalone GPU buffers");
        tear_down_bf(&buf);
        return;
    }
    poison_bf(&buf);
    uint32_t saved_splits = bm_gemm_splits_get();
    if (force_splits > 0) {
        bm_gemm_splits_set(force_splits);
    }
    bm_gemm_tile tile = bm_gemm_choose(m, n, k, 2);
    bm_gemm_plan plan;
    CHECK(bm_gemm_plan_make(m, n, k, &tile, 2, &plan) == BM_OK);
    if (force_splits > 1) {
        CHECK(plan.splits == force_splits);
    }
    char message[256] = "";
    id<MTLComputePipelineState> pipelines[BM_GEMM_PASS_MAX] = {nil};
    for (uint32_t p = 0; p < plan.pass_count; p++) {
        unsigned variant = bm_gemm_pass_variant(&plan, &plan.passes[p]);
        pipelines[p] = bm_gemm_pipeline_dtype(
            device, &plan.passes[p].tile, BM_GEMM_BF16, variant, message,
            sizeof message);
        CHECK(pipelines[p] != nil);
    }
    id<MTLComputePipelineState> reduce = nil;
    id<MTLBuffer> scratch = nil;
    size_t scratch_bytes = bm_gemm_scratch_bytes(&plan);
    if (scratch_bytes > 0) {
        reduce = bm_gemm_reduce_pipeline_dtype(device, BM_GEMM_BF16, message,
                                               sizeof message);
        CHECK(reduce != nil);
        scratch = [device newBufferWithLength:scratch_bytes
                                      options:MTLResourceStorageModePrivate];
        CHECK(scratch != nil);
    }
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc =
        plan.concurrent
            ? [cb computeCommandEncoderWithDispatchType:
                      MTLDispatchTypeConcurrent]
            : [cb computeCommandEncoder];
    bm_gemm_encode_split(enc, pipelines, reduce, &plan, buf.a, buf.b, buf.c,
                         scratch);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);
    compare_bf(&buf, label, m);
    bm_gemm_splits_set(saved_splits);
    tear_down_bf(&buf);
}

// GPU canceling-sum check proving strict float32 accumulation inside both
// unsplit and split-K Metal bfloat16 kernels.
static void test_gpu_cancel_bf16(uint32_t force_splits)
{
    const uint32_t m = 16, n = 16, k = 1024;
    id<MTLBuffer> a = shared_bf16s((size_t)m * k);
    id<MTLBuffer> b = shared_bf16s((size_t)k * n);
    id<MTLBuffer> c = shared_bf16s((size_t)m * n);
    CHECK(a != nil && b != nil && c != nil);
    if (a == nil || b == nil || c == nil) {
        return;
    }
    memset(a.contents, 0, a.length);
    memset(b.contents, 0, b.length);
    uint16_t *ap = a.contents;
    uint16_t *bp = b.contents;
    uint16_t *cp = c.contents;
    const uint16_t one = to_bf16_bits(1.0f);
    const uint16_t big = to_bf16_bits(1024.0f);
    const uint16_t neg_big = to_bf16_bits(-1024.0f);
    const uint16_t small = to_bf16_bits(0.0625f);
    for (uint32_t i = 0; i < m; i++) {
        ap[(size_t)i * k + 0] = big;
        ap[(size_t)i * k + 1] = small;
        ap[(size_t)i * k + (k - 1)] = neg_big;
    }
    for (uint32_t j = 0; j < n; j++) {
        bp[0 * n + j] = one;
        bp[1 * n + j] = one;
        bp[(size_t)(k - 1) * n + j] = one;
    }
    for (size_t i = 0; i < (size_t)m * n; i++) {
        cp[i] = NAN_BF16;
    }
    uint32_t saved_splits = bm_gemm_splits_get();
    bm_gemm_splits_set(force_splits);
    bm_gemm_tile tile = bm_gemm_choose(m, n, k, 2);
    bm_gemm_plan plan;
    CHECK(bm_gemm_plan_make(m, n, k, &tile, 2, &plan) == BM_OK);
    CHECK(plan.splits == force_splits);
    char message[256] = "";
    id<MTLComputePipelineState> pipelines[BM_GEMM_PASS_MAX] = {nil};
    for (uint32_t p = 0; p < plan.pass_count; p++) {
        unsigned variant = bm_gemm_pass_variant(&plan, &plan.passes[p]);
        pipelines[p] = bm_gemm_pipeline_dtype(
            device, &plan.passes[p].tile, BM_GEMM_BF16, variant, message,
            sizeof message);
        CHECK(pipelines[p] != nil);
    }
    id<MTLComputePipelineState> reduce = nil;
    id<MTLBuffer> scratch = nil;
    size_t scratch_bytes = bm_gemm_scratch_bytes(&plan);
    if (scratch_bytes > 0) {
        reduce = bm_gemm_reduce_pipeline_dtype(device, BM_GEMM_BF16, message,
                                               sizeof message);
        scratch = [device newBufferWithLength:scratch_bytes
                                      options:MTLResourceStorageModePrivate];
        CHECK(reduce != nil && scratch != nil);
    }
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    bm_gemm_encode_split(enc, pipelines, reduce, &plan, a, b, c, scratch);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);
    uint64_t wrong = 0;
    for (size_t i = 0; i < (size_t)m * n; i++) {
        wrong += cp[i] != small;
    }
    CHECK(wrong == 0);
    bm_gemm_splits_set(saved_splits);
}

static void call_and_compare_bf(bfbuffers *buf, bm_hetero *hetero,
                                uint32_t gpu_rows, const char *what)
{
    poison_bf(buf);
    bm_hetero_call call = {0};
    bm_status status =
        bm_bfgemm_hetero(hetero, buf->a, buf->b, buf->c, gpu_rows, &call);
    CHECK(status == BM_OK);
    CHECK(call.gpu_rows + call.cpu_rows == buf->m);
    if (status == BM_OK) {
        compare_bf(buf, what, call.gpu_rows);
    }
}

static void test_hetero_shape(uint32_t m, uint32_t n, uint32_t k,
                              const bm_gemm_tile *tile,
                              bm_hetero_cpu_bfgemm cpu, void *ctx,
                              const char *label)
{
    bfbuffers buf;
    if (!set_up_bf(&buf, m, n, k)) {
        CHECK(!"cannot allocate the buffers");
        tear_down_bf(&buf);
        return;
    }
    bm_hetero *hetero = NULL;
    char message[256] = "";
    bm_status status =
        bm_hetero_create_bf16(device, queue, m, n, k, tile, cpu, ctx, &hetero,
                              message, sizeof message);
    if (status != BM_OK) {
        CHECK(!"cannot build the bf16 engine");
        fprintf(stderr, "%s %ux%ux%u: %s\n", label, m, n, k, message);
        tear_down_bf(&buf);
        return;
    }
    bm_gemm_tile active = bm_hetero_tile(hetero);
    if (tile != NULL) {
        CHECK(memcmp(&active, tile, sizeof active) == 0);
    }
    uint32_t whole = (m / active.bm) * active.bm;
    call_and_compare_bf(&buf, hetero, m, label);
    call_and_compare_bf(&buf, hetero, 0, label);
    if (whole > 0 && whole < m) {
        call_and_compare_bf(&buf, hetero, whole, label);
    }
    if (whole >= 2 * active.bm) {
        call_and_compare_bf(&buf, hetero, active.bm, label);
    }
    if (m > 19) {
        call_and_compare_bf(&buf, hetero, 17, label);
        call_and_compare_bf(&buf, hetero, m - 1, label);
    }
    for (int i = 0; i < 6; i++) {
        uint32_t split = bm_hetero_split(hetero);
        CHECK(split <= m);
        CHECK(split % active.bm == 0 || split == m);
        call_and_compare_bf(&buf, hetero, BM_HETERO_BALANCE, label);
    }
    CHECK(bm_hetero_gpu_rate(hetero) > 0.0);
    CHECK(bm_hetero_cpu_rate(hetero) > 0.0);
    bm_hetero_free(hetero);
    tear_down_bf(&buf);
}

static void test_hetero_bound_bf16(uint32_t m, uint32_t n, uint32_t k)
{
    id<MTLBuffer> a = shared_bf16s((size_t)m * k);
    id<MTLBuffer> b = shared_bf16s((size_t)k * n);
    id<MTLBuffer> c = shared_bf16s((size_t)m * n);
    CHECK(a != nil && b != nil && c != nil);
    if (a == nil || b == nil || c == nil) {
        return;
    }
    uint32_t seed = 0x51a7c3u;
    uint16_t *ap = a.contents;
    uint16_t *bp = b.contents;
    for (size_t i = 0; i < (size_t)m * k; i++) {
        ap[i] = rand_bf16(&seed);
    }
    for (size_t i = 0; i < (size_t)k * n; i++) {
        bp[i] = rand_bf16(&seed);
    }
    bm_hetero *hetero = NULL;
    char message[256] = "";
    CHECK(bm_hetero_create_bf16(device, queue, m, n, k, NULL,
                                bm_hetero_cpu_sme_bf16, NULL, &hetero, message,
                                sizeof message) == BM_OK);
    if (hetero == NULL) {
        return;
    }
    const uint32_t splits[] = {m, 0, BM_HETERO_BALANCE, m / 2 + 1};
    for (size_t s = 0; s < sizeof splits / sizeof splits[0]; s++) {
        uint16_t *cp = c.contents;
        for (size_t i = 0; i < (size_t)m * n; i++) {
            cp[i] = NAN_BF16;
        }
        CHECK(bm_bfgemm_hetero(hetero, a, b, c, splits[s], NULL) == BM_OK);
        uint64_t bad = 0;
        for (uint32_t r = 0; r < m; r += 37) {
            for (uint32_t col = 0; col < n; col += 41) {
                double ref = 0.0, mag = 0.0;
                for (uint32_t t = 0; t < k; t++) {
                    double term =
                        (double)from_bf16_bits(ap[(size_t)r * k + t]) *
                        (double)from_bf16_bits(bp[(size_t)t * n + col]);
                    ref += term;
                    mag += fabs(term);
                }
                float got = from_bf16_bits(cp[(size_t)r * n + col]);
                double tol = (double)k * U_F32 * mag + U_BF16 * fabs(ref);
                if (!isfinite(got) || fabs((double)got - ref) > tol) {
                    bad++;
                }
            }
        }
        CHECK(bad == 0);
    }
    bm_hetero_free(hetero);
}

static void test_hetero_arguments_bf16(void)
{
    bfbuffers buf;
    if (!set_up_bf(&buf, 128, 128, 64)) {
        CHECK(!"cannot allocate the buffers");
        tear_down_bf(&buf);
        return;
    }
    bm_hetero *hetero = NULL;
    char message[256] = "";
    CHECK(bm_hetero_create_bf16(device, queue, 128, 128, 64, NULL,
                                reference_bfgemm, NULL, NULL, message,
                                sizeof message) == BM_ERR_ARG);
    CHECK(bm_hetero_create_bf16(nil, queue, 128, 128, 64, NULL,
                                reference_bfgemm, NULL, &hetero, message,
                                sizeof message) == BM_ERR_ARG);
    CHECK(bm_hetero_create_bf16(device, queue, 128, 0, 64, NULL,
                                reference_bfgemm, NULL, &hetero, message,
                                sizeof message) == BM_ERR_ARG);
    // Reject pad == 8 when k or n is not a multiple of 8.
    bm_gemm_tile pad8 = {64, 64, 16, 2, 2, 8, 1, 2};
    CHECK(bm_hetero_create_bf16(device, queue, 128, 129, 64, &pad8,
                                reference_bfgemm, NULL, &hetero, message,
                                sizeof message) == BM_ERR_ARG);
    CHECK(bm_hetero_create_bf16(device, queue, 128, 128, 65, &pad8,
                                reference_bfgemm, NULL, &hetero, message,
                                sizeof message) == BM_ERR_ARG);

    CHECK(bm_hetero_create_bf16(device, queue, 128, 128, 64, NULL,
                                reference_bfgemm, NULL, &hetero, message,
                                sizeof message) == BM_OK);
    // Type mismatch: calling f32 or f16 runner on a bf16 engine fails.
    CHECK(bm_sgemm_hetero(hetero, buf.a, buf.b, buf.c, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_hgemm_hetero(hetero, buf.a, buf.b, buf.c, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_bfgemm_hetero(NULL, buf.a, buf.b, buf.c, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_bfgemm_hetero(hetero, nil, buf.b, buf.c, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_bfgemm_hetero(hetero, buf.a, buf.b, buf.c, 129, NULL) ==
          BM_ERR_ARG);

    // Private-buffer rejection across all three operands and all splits.
    id<MTLBuffer> priv_a =
        [device newBufferWithLength:(size_t)128 * 64 * sizeof(uint16_t)
                            options:MTLResourceStorageModePrivate];
    id<MTLBuffer> priv_b =
        [device newBufferWithLength:(size_t)64 * 128 * sizeof(uint16_t)
                            options:MTLResourceStorageModePrivate];
    id<MTLBuffer> priv_c =
        [device newBufferWithLength:(size_t)128 * 128 * sizeof(uint16_t)
                            options:MTLResourceStorageModePrivate];
    CHECK(priv_a != nil && priv_b != nil && priv_c != nil);
    if (priv_a != nil && priv_b != nil && priv_c != nil) {
        const uint32_t splits[] = {0, 64, 128, BM_HETERO_BALANCE};
        for (size_t i = 0; i < sizeof splits / sizeof splits[0]; i++) {
            CHECK(bm_bfgemm_hetero(hetero, priv_a, buf.b, buf.c, splits[i],
                                   NULL) == BM_ERR_ARG);
            CHECK(bm_bfgemm_hetero(hetero, buf.a, priv_b, buf.c, splits[i],
                                   NULL) == BM_ERR_ARG);
            CHECK(bm_bfgemm_hetero(hetero, buf.a, buf.b, priv_c, splits[i],
                                   NULL) == BM_ERR_ARG);
        }
    }
    bm_hetero_free(hetero);

    // Type mismatch in opposite directions: bf16 runner on f32 and f16 engines.
    bm_hetero *f32_engine = NULL;
    CHECK(bm_hetero_create(device, queue, 128, 128, 64, NULL, NULL, NULL,
                           &f32_engine, message, sizeof message) == BM_OK);
    CHECK(bm_bfgemm_hetero(f32_engine, buf.a, buf.b, buf.c, 128, NULL) ==
          BM_ERR_ARG);
    bm_hetero_free(f32_engine);

    bm_hetero *f16_engine = NULL;
    CHECK(bm_hetero_create_f16(device, queue, 128, 128, 64, NULL, NULL, NULL,
                               &f16_engine, message, sizeof message) == BM_OK);
    CHECK(bm_bfgemm_hetero(f16_engine, buf.a, buf.b, buf.c, 128, NULL) ==
          BM_ERR_ARG);
    bm_hetero_free(f16_engine);

    // Engine with null CPU half runs GPU-only and refuses splits until set.
    CHECK(bm_hetero_create_bf16(device, queue, 128, 128, 64, NULL, NULL, NULL,
                                &hetero, message, sizeof message) == BM_OK);
    poison_bf(&buf);
    CHECK(bm_bfgemm_hetero(hetero, buf.a, buf.b, buf.c, 128, NULL) == BM_OK);
    compare_bf(&buf, "no CPU half", 128);
    CHECK(bm_bfgemm_hetero(hetero, buf.a, buf.b, buf.c, BM_HETERO_BALANCE,
                           NULL) == BM_ERR_ARG);
    bm_hetero_set_cpu_f16(hetero, reference_bfgemm, NULL);
    CHECK(bm_bfgemm_hetero(hetero, buf.a, buf.b, buf.c, BM_HETERO_BALANCE,
                           NULL) == BM_ERR_ARG);
    bm_hetero_set_cpu_bf16(hetero, reference_bfgemm, NULL);
    call_and_compare_bf(&buf, hetero, BM_HETERO_BALANCE, "CPU half added");
    bm_hetero_free(hetero);
    tear_down_bf(&buf);
}

static void test_hetero_hw(void)
{
    device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        fprintf(stderr, "this machine has no Metal device\n");
        failures++;
        return;
    }
    queue = [device newCommandQueue];
    if (queue == nil) {
        fprintf(stderr, "this machine has no Metal command queue\n");
        failures++;
        return;
    }
    @autoreleasepool {
        // Standalone Metal GPU bfloat16 kernel verification.
        test_gpu_standalone_bf16(64, 64, 64, 0, "gpu bf16 aligned");
        test_gpu_standalone_bf16(256, 256, 256, 0, "gpu bf16 aligned");
        test_gpu_standalone_bf16(257, 257, 257, 0, "gpu bf16 ragged");
        test_gpu_standalone_bf16(260, 251, 257, 0, "gpu bf16 ragged");
        test_gpu_standalone_bf16(128, 128, 17, 0, "gpu bf16 odd k");
        test_gpu_standalone_bf16(65, 67, 33, 0, "gpu bf16 odd k");
        test_gpu_standalone_bf16(513, 513, 17, 0, "gpu bf16 tiny odd k");
        test_gpu_standalone_bf16(552, 808, 552, 0, "gpu bf16 multipass");
        test_gpu_standalone_bf16(128, 128, 512, 4, "gpu bf16 split-k");
        test_gpu_standalone_bf16(33, 35, 600, 4, "gpu bf16 split-k ragged");
        test_gpu_cancel_bf16(1);
        test_gpu_cancel_bf16(4);

        // Whole-machine hetero bfloat16 verification.
        test_hetero_arguments_bf16();
        test_hetero_shape(64, 64, 64, NULL, reference_bfgemm, NULL, "ref");
        test_hetero_shape(260, 251, 257, NULL, reference_bfgemm, NULL, "ref");
        if (bm_sme_bf16_present()) {
            test_hetero_shape(64, 64, 64, NULL, bm_hetero_cpu_sme_bf16, NULL,
                              "sme bf16 aligned");
            test_hetero_shape(256, 256, 256, NULL, bm_hetero_cpu_sme_bf16, NULL,
                              "sme bf16 aligned");
            test_hetero_shape(257, 257, 257, NULL, bm_hetero_cpu_sme_bf16, NULL,
                              "sme bf16 ragged");
            test_hetero_shape(260, 251, 257, NULL, bm_hetero_cpu_sme_bf16, NULL,
                              "sme bf16 ragged");
            test_hetero_shape(515, 513, 129, NULL, bm_hetero_cpu_sme_bf16, NULL,
                              "sme bf16 ragged");

            bm_gemm_tile coarse = {64, 64, 16, 2, 2, 8, 2, 2};
            bm_gemm_plan plan;
            CHECK(bm_gemm_plan_make(648, 648, 256, &coarse, 2, &plan) == BM_OK);
            CHECK(plan.pass_count > 1 && plan.concurrent);
            test_hetero_shape(648, 648, 256, &coarse, bm_hetero_cpu_sme_bf16,
                              NULL, "sme bf16 multi-pass");

            bm_gemm_tile medium = {32, 32, 32, 2, 2, 8, 1, 2};
            CHECK(bm_gemm_plan_make(128, 128, 512, &medium, 2, &plan) == BM_OK);
            CHECK(plan.splits > 1);
            test_hetero_shape(128, 128, 512, &medium, bm_hetero_cpu_sme_bf16,
                              NULL, "sme bf16 split-k");

            uint32_t one_thread = 1;
            test_hetero_shape(257, 257, 129, NULL, bm_hetero_cpu_sme_bf16,
                              &one_thread, "sme bf16 1-thread");
            uint32_t too_many = BM_SME_MAX_THREADS + 1;
            bfbuffers buf;
            if (set_up_bf(&buf, 128, 128, 64)) {
                bm_hetero *hetero = NULL;
                char message[256] = "";
                CHECK(bm_hetero_create_bf16(device, queue, 128, 128, 64, NULL,
                                            bm_hetero_cpu_sme_bf16, &too_many,
                                            &hetero, message,
                                            sizeof message) == BM_OK);
                CHECK(bm_bfgemm_hetero(hetero, buf.a, buf.b, buf.c, 0, NULL) ==
                      BM_ERR_RANGE);
                bm_hetero_free(hetero);
                tear_down_bf(&buf);
            }
            test_hetero_bound_bf16(512, 512, 512);
            test_hetero_bound_bf16(513, 517, 515);
        }
    }
    queue = nil;
    device = nil;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        test_hetero_hw();
    } else {
        if (!bm_sme_bf16_present()) {
            fprintf(stderr, "no widening bfloat16 SME2 on this CPU\n");
            return 77;
        }
        test_sme_cpu();
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    printf("bfgemm: all checks passed\n");
    return EXIT_SUCCESS;
}
