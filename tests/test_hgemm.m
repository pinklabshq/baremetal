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
#define U_F16 (1.0 / 2048.0)
#define CANARY 16
#define CANARY_BITS 0x7e57u
#define NAN_F16 0x7e00u

static uint32_t next_word(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static uint16_t to_f16_bits(float v)
{
    _Float16 h = (_Float16)v;
    uint16_t u;
    memcpy(&u, &h, sizeof u);
    return u;
}

static float from_f16_bits(uint16_t u)
{
    _Float16 h;
    memcpy(&h, &u, sizeof h);
    return (float)h;
}

static uint16_t rand_f16(uint32_t *state)
{
    int k = (int)(next_word(state) >> 21) - 1024;
    return to_f16_bits((float)k / 1024.0f);
}

typedef struct guarded_h {
    uint16_t *base;
    uint16_t *p;
    size_t n;
} guarded_h;

static guarded_h guarded_alloc(size_t n, size_t offset)
{
    guarded_h g;
    g.n = n;
    g.base = malloc((n + 2 * CANARY + offset) * sizeof(uint16_t));
    g.p = g.base + CANARY + offset;
    for (size_t i = 0; i < CANARY; i++) {
        g.p[-1 - (ptrdiff_t)i] = CANARY_BITS;
        g.p[n + i] = CANARY_BITS;
    }
    return g;
}

static int guarded_intact(const guarded_h *g)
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
    guarded_h a = guarded_alloc(m * k, 1);
    guarded_h b = guarded_alloc(k * n, 2);
    guarded_h c = guarded_alloc(m * n, 3);
    for (size_t i = 0; i < m * k; i++) {
        a.p[i] = rand_f16(&seed);
    }
    for (size_t i = 0; i < k * n; i++) {
        b.p[i] = rand_f16(&seed);
    }
    for (size_t i = 0; i < m * n; i++) {
        c.p[i] = NAN_F16;
    }
    int failed = bm_sme_hgemm(m, n, k, a.p, b.p, c.p, threads) != BM_OK;
    for (size_t i = 0; i < m && !failed; i++) {
        for (size_t j = 0; j < n; j++) {
            double ref = 0.0;
            double mag = 0.0;
            for (size_t p = 0; p < k; p++) {
                double t = (double)from_f16_bits(a.p[i * k + p]) *
                           (double)from_f16_bits(b.p[p * n + j]);
                ref += t;
                mag += fabs(t);
            }
            float got = from_f16_bits(c.p[i * n + j]);
            double tol = (double)k * U_F32 * mag + U_F16 * fabs(ref);
            if (!isfinite(got) || fabs((double)got - ref) > tol) {
                fprintf(stderr,
                        "hgemm %zux%zux%zu t=%u: C[%zu][%zu]=%.6g ref=%.9g "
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
    guarded_h a = guarded_alloc(m * k, 1);
    guarded_h b = guarded_alloc(k * n, 2);
    guarded_h c = guarded_alloc(m * n, 3);
    for (size_t i = 0; i < m * k; i++) {
        a.p[i] = rand_f16(&seed);
    }
    for (size_t i = 0; i < k * n; i++) {
        b.p[i] = rand_f16(&seed);
    }
    for (size_t i = 0; i < m * n; i++) {
        c.p[i] = NAN_F16;
    }
    int failed = bm_sme_hgemm(m, n, k, a.p, b.p, c.p, threads) != BM_OK;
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
                double t = (double)from_f16_bits(a.p[i * k + p]) *
                           (double)from_f16_bits(b.p[p * n + j]);
                ref += t;
                mag += fabs(t);
            }
            float got = from_f16_bits(c.p[i * n + j]);
            double tol = (double)k * U_F32 * mag + U_F16 * fabs(ref);
            if (!isfinite(got) || fabs((double)got - ref) > tol) {
                fprintf(stderr,
                        "hgemm %zux%zux%zu t=%u: C[%zu][%zu]=%.6g ref=%.9g "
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

// Exact integer probe: inputs from {-1, 0, 1} with step-sparse entries when
// k > 2048 so every partial sum stays inside [-2048, 2048] and both float32
// and binary16 hold the exact answer bit for bit.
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
            a[i * k + p] = to_f16_bits(v);
        }
    }
    for (size_t p = 0; p < k; p++) {
        for (size_t j = 0; j < n; j++) {
            float v = (p % stride == 0)
                          ? (float)((int)(next_word(&seed) % 3u) - 1)
                          : 0.0f;
            b[p * n + j] = to_f16_bits(v);
        }
    }
    for (size_t i = 0; i < m * n; i++) {
        c[i] = NAN_F16;
    }
    int failed = bm_sme_hgemm(m, n, k, a, b, c, threads) != BM_OK;
    for (size_t i = 0; i < m && !failed; i++) {
        for (size_t j = 0; j < n; j++) {
            int32_t sum = 0;
            for (size_t p = 0; p < k; p += stride) {
                sum += (int32_t)from_f16_bits(a[i * k + p]) *
                       (int32_t)from_f16_bits(b[p * n + j]);
            }
            uint16_t want = to_f16_bits((float)sum);
            if (c[i * n + j] != want) {
                fprintf(stderr,
                        "hgemm exact %zux%zux%zu t=%u: C[%zu][%zu]=0x%04x "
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

// Multi-pass accumulation proof: large canceling values in passes 0 and 1 so
// intermediate rounding to binary16 would lose the small values in pass 2,
// while strict float32 accumulation recovers the exact residual.
static void test_sme_multipass_f32_acc(void)
{
    const size_t m = 33, n = 35, k = 8193;
    uint16_t *a = calloc(m * k, sizeof(uint16_t));
    uint16_t *b = calloc(k * n, sizeof(uint16_t));
    uint16_t *c = malloc(m * n * sizeof(uint16_t));
    CHECK(a != NULL && b != NULL && c != NULL);
    if (a == NULL || b == NULL || c == NULL) {
        free(a);
        free(b);
        free(c);
        return;
    }
    // Pass 0 sums +1024 + 0.0625 (which would drop 0.0625 if rounded to f16 at
    // pass boundary since ULP(1024) in f16 is 1.0); pass 1 cancels -1024.
    const uint16_t one = to_f16_bits(1.0f);
    const uint16_t big = to_f16_bits(1024.0f);
    const uint16_t neg_big = to_f16_bits(-1024.0f);
    const uint16_t small = to_f16_bits(0.0625f);
    for (size_t i = 0; i < m; i++) {
        a[i * k + 0] = big;
        a[i * k + 1] = small;
        a[i * k + 8192] = neg_big;
    }
    for (size_t j = 0; j < n; j++) {
        b[0 * n + j] = one;
        b[1 * n + j] = one;
        b[8192 * n + j] = one;
    }
    CHECK(bm_sme_hgemm(m, n, k, a, b, c, 2) == BM_OK);
    uint64_t wrong = 0;
    for (size_t i = 0; i < m * n; i++) {
        wrong += c[i] != small;
    }
    CHECK(wrong == 0);
    free(a);
    free(b);
    free(c);

    // Same canceling-sum check past C_ACC_MAX_FLOATS (16,777,216) so the
    // bounded per-part accumulator path (gemm_rect_multipass) is exercised.
    const size_t hm = 4097, hn = 4097, hk = 8193;
    uint16_t *ha = calloc(hm * hk, sizeof(uint16_t));
    uint16_t *hb = calloc(hk * hn, sizeof(uint16_t));
    uint16_t *hc = malloc(hm * hn * sizeof(uint16_t));
    CHECK(ha != NULL && hb != NULL && hc != NULL);
    if (ha != NULL && hb != NULL && hc != NULL) {
        for (size_t i = 0; i < hm; i++) {
            ha[i * hk + 0] = big;
            ha[i * hk + 1] = small;
            ha[i * hk + 8192] = neg_big;
        }
        for (size_t j = 0; j < hn; j++) {
            hb[0 * hn + j] = one;
            hb[1 * hn + j] = one;
            hb[8192 * hn + j] = one;
        }
        CHECK(bm_sme_hgemm(hm, hn, hk, ha, hb, hc, 2) == BM_OK);
        uint64_t hwrong = 0;
        for (size_t i = 0; i < hm * hn; i++) {
            hwrong += hc[i] != small;
        }
        CHECK(hwrong == 0);
    }
    free(ha);
    free(hb);
    free(hc);
}

static void test_sme_arguments(void)
{
    uint16_t c[6] = {1, 2, 3, 4, 5, 6};
    CHECK(bm_sme_hgemm(2, 3, 0, NULL, NULL, c, 1) == BM_OK);
    for (int i = 0; i < 6; i++) {
        CHECK(c[i] == 0);
    }
    for (int i = 0; i < 6; i++) {
        c[i] = 0x3c00u;
    }
    CHECK(bm_sme_hgemm(2, 3, 0, NULL, NULL, c, 4) == BM_OK);
    for (int i = 0; i < 6; i++) {
        CHECK(c[i] == 0);
    }
    uint16_t a[4] = {to_f16_bits(1.0f), to_f16_bits(2.0f), to_f16_bits(3.0f),
                     to_f16_bits(4.0f)};
    uint16_t b[4] = {to_f16_bits(1.0f), 0, 0, to_f16_bits(1.0f)};
    c[0] = to_f16_bits(9.0f);
    CHECK(bm_sme_hgemm(0, 2, 2, a, b, c, 1) == BM_OK);
    CHECK(bm_sme_hgemm(2, 0, 2, a, b, c, 1) == BM_OK);
    CHECK(c[0] == to_f16_bits(9.0f));
    CHECK(bm_sme_hgemm(2, 2, 2, NULL, b, c, 1) == BM_ERR_ARG);
    CHECK(bm_sme_hgemm(2, 2, 2, a, NULL, c, 1) == BM_ERR_ARG);
    CHECK(bm_sme_hgemm(2, 2, 2, a, b, NULL, 1) == BM_ERR_ARG);
    CHECK(bm_sme_hgemm(2, 2, 2, a, b, c, BM_SME_MAX_THREADS + 1) ==
          BM_ERR_RANGE);
    CHECK(bm_sme_hgemm(SIZE_MAX / 2, 4, 4, a, b, c, 1) == BM_ERR_RANGE);
    CHECK(c[0] == to_f16_bits(9.0f));
    CHECK(bm_sme_hgemm(2, 2, 2, a, b, c, 1) == BM_OK);
    CHECK(c[0] == a[0] && c[1] == a[1] && c[2] == a[2] && c[3] == a[3]);

    CHECK(bm_sme_hgemm_default_threads(16, 16, 16) == 1);
    CHECK(bm_sme_hgemm_default_threads(4096, 4096, 4096) >= 1);
    CHECK(bm_sme_hgemm_default_threads(4096, 4096, 4096) <= BM_SME_MAX_THREADS);
    CHECK(bm_sme_hgemm_default_threads(2048, 24, 5120) > 2);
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

// Multiple callers contending for the shared pool simultaneously, exercising
// both parallel pipelines and the busy-pool serial fallback under TSan.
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

    static const size_t dims[] = {1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65};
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

static void fill_exact_half(uint16_t *x, size_t n, uint32_t seed)
{
    uint32_t state = seed | 1u;
    for (size_t i = 0; i < n; i++) {
        x[i] = to_f16_bits((float)((int)(next_word(&state) % 3u) - 1));
    }
}

static bm_status reference_hgemm(void *ctx, uint32_t rows, uint32_t n,
                                 uint32_t k, const uint16_t *a,
                                 const uint16_t *b, uint16_t *c)
{
    (void)ctx;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t j = 0; j < n; j++) {
            float sum = 0.0f;
            for (uint32_t t = 0; t < k; t++) {
                sum += from_f16_bits(a[(size_t)r * k + t]) *
                       from_f16_bits(b[(size_t)t * n + j]);
            }
            c[(size_t)r * n + j] = to_f16_bits(sum);
        }
    }
    return BM_OK;
}

typedef struct hbuffers {
    id<MTLBuffer> a;
    id<MTLBuffer> b;
    id<MTLBuffer> c;
    uint16_t *reference;
    uint32_t m;
    uint32_t n;
    uint32_t k;
} hbuffers;

static id<MTLBuffer> shared_halfs(size_t count)
{
    return [device newBufferWithLength:count * sizeof(uint16_t)
                              options:MTLResourceStorageModeShared];
}

static int set_up_h(hbuffers *buf, uint32_t m, uint32_t n, uint32_t k)
{
    buf->a = nil;
    buf->b = nil;
    buf->c = nil;
    buf->reference = NULL;
    buf->m = m;
    buf->n = n;
    buf->k = k;
    buf->a = shared_halfs((size_t)m * k);
    buf->b = shared_halfs((size_t)k * n);
    buf->c = shared_halfs((size_t)m * n);
    buf->reference = malloc((size_t)m * n * sizeof(uint16_t));
    if (buf->a == nil || buf->b == nil || buf->c == nil ||
        buf->reference == NULL) {
        return 0;
    }
    fill_exact_half(buf->a.contents, (size_t)m * k, 0x9e3779b9u);
    fill_exact_half(buf->b.contents, (size_t)k * n, 0x2545f491u);
    return reference_hgemm(NULL, m, n, k, buf->a.contents, buf->b.contents,
                           buf->reference) == BM_OK;
}

static void tear_down_h(hbuffers *buf)
{
    free(buf->reference);
    buf->reference = NULL;
    buf->a = nil;
    buf->b = nil;
    buf->c = nil;
}

static void poison_h(const hbuffers *buf)
{
    uint16_t *c = buf->c.contents;
    size_t count = (size_t)buf->m * buf->n;
    for (size_t i = 0; i < count; i++) {
        c[i] = NAN_F16;
    }
}

static void compare_h(const hbuffers *buf, const char *what, uint32_t gpu_rows)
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

static void call_and_compare_h(hbuffers *buf, bm_hetero *hetero,
                               uint32_t gpu_rows, const char *what)
{
    poison_h(buf);
    bm_hetero_call call = {0};
    bm_status status =
        bm_hgemm_hetero(hetero, buf->a, buf->b, buf->c, gpu_rows, &call);
    CHECK(status == BM_OK);
    CHECK(call.gpu_rows + call.cpu_rows == buf->m);
    if (status == BM_OK) {
        compare_h(buf, what, call.gpu_rows);
    }
}

static void test_hetero_shape(uint32_t m, uint32_t n, uint32_t k,
                              const bm_gemm_tile *tile, bm_hetero_cpu_hgemm cpu,
                              void *ctx, const char *label)
{
    hbuffers buf;
    if (!set_up_h(&buf, m, n, k)) {
        CHECK(!"cannot allocate the buffers");
        tear_down_h(&buf);
        return;
    }
    bm_hetero *hetero = NULL;
    char message[256] = "";
    bm_status status =
        bm_hetero_create_f16(device, queue, m, n, k, tile, cpu, ctx, &hetero,
                             message, sizeof message);
    if (status != BM_OK) {
        CHECK(!"cannot build the f16 engine");
        fprintf(stderr, "%s %ux%ux%u: %s\n", label, m, n, k, message);
        tear_down_h(&buf);
        return;
    }
    bm_gemm_tile active = bm_hetero_tile(hetero);
    if (tile != NULL) {
        CHECK(memcmp(&active, tile, sizeof active) == 0);
    }
    uint32_t whole = (m / active.bm) * active.bm;
    call_and_compare_h(&buf, hetero, m, label);
    call_and_compare_h(&buf, hetero, 0, label);
    if (whole > 0 && whole < m) {
        call_and_compare_h(&buf, hetero, whole, label);
    }
    if (whole >= 2 * active.bm) {
        call_and_compare_h(&buf, hetero, active.bm, label);
    }
    if (m > 19) {
        call_and_compare_h(&buf, hetero, 17, label);
        call_and_compare_h(&buf, hetero, m - 1, label);
    }
    for (int i = 0; i < 6; i++) {
        uint32_t split = bm_hetero_split(hetero);
        CHECK(split <= m);
        CHECK(split % active.bm == 0 || split == m);
        call_and_compare_h(&buf, hetero, BM_HETERO_BALANCE, label);
    }
    CHECK(bm_hetero_gpu_rate(hetero) > 0.0);
    CHECK(bm_hetero_cpu_rate(hetero) > 0.0);
    bm_hetero_free(hetero);
    tear_down_h(&buf);
}

static void test_hetero_bound_f16(uint32_t m, uint32_t n, uint32_t k)
{
    id<MTLBuffer> a = shared_halfs((size_t)m * k);
    id<MTLBuffer> b = shared_halfs((size_t)k * n);
    id<MTLBuffer> c = shared_halfs((size_t)m * n);
    CHECK(a != nil && b != nil && c != nil);
    if (a == nil || b == nil || c == nil) {
        return;
    }
    uint32_t seed = 0x51a7c3u;
    uint16_t *ap = a.contents;
    uint16_t *bp = b.contents;
    for (size_t i = 0; i < (size_t)m * k; i++) {
        ap[i] = rand_f16(&seed);
    }
    for (size_t i = 0; i < (size_t)k * n; i++) {
        bp[i] = rand_f16(&seed);
    }
    bm_hetero *hetero = NULL;
    char message[256] = "";
    CHECK(bm_hetero_create_f16(device, queue, m, n, k, NULL,
                               bm_hetero_cpu_sme_f16, NULL, &hetero, message,
                               sizeof message) == BM_OK);
    if (hetero == NULL) {
        return;
    }
    const uint32_t splits[] = {m, 0, BM_HETERO_BALANCE, m / 2 + 1};
    for (size_t s = 0; s < sizeof splits / sizeof splits[0]; s++) {
        uint16_t *cp = c.contents;
        for (size_t i = 0; i < (size_t)m * n; i++) {
            cp[i] = NAN_F16;
        }
        CHECK(bm_hgemm_hetero(hetero, a, b, c, splits[s], NULL) == BM_OK);
        uint64_t bad = 0;
        for (uint32_t r = 0; r < m; r += 37) {
            for (uint32_t col = 0; col < n; col += 41) {
                double ref = 0.0, mag = 0.0;
                for (uint32_t t = 0; t < k; t++) {
                    double term = (double)from_f16_bits(ap[(size_t)r * k + t]) *
                                  (double)from_f16_bits(bp[(size_t)t * n + col]);
                    ref += term;
                    mag += fabs(term);
                }
                float got = from_f16_bits(cp[(size_t)r * n + col]);
                double tol = (double)k * U_F32 * mag + U_F16 * fabs(ref);
                if (!isfinite(got) || fabs((double)got - ref) > tol) {
                    bad++;
                }
            }
        }
        CHECK(bad == 0);
    }
    bm_hetero_free(hetero);
}

static void test_hetero_arguments_f16(void)
{
    hbuffers buf;
    if (!set_up_h(&buf, 128, 128, 64)) {
        CHECK(!"cannot allocate the buffers");
        tear_down_h(&buf);
        return;
    }
    bm_hetero *hetero = NULL;
    char message[256] = "";
    CHECK(bm_hetero_create_f16(device, queue, 128, 128, 64, NULL,
                               reference_hgemm, NULL, NULL, message,
                               sizeof message) == BM_ERR_ARG);
    CHECK(bm_hetero_create_f16(nil, queue, 128, 128, 64, NULL, reference_hgemm,
                               NULL, &hetero, message,
                               sizeof message) == BM_ERR_ARG);
    CHECK(bm_hetero_create_f16(device, queue, 128, 0, 64, NULL, reference_hgemm,
                               NULL, &hetero, message,
                               sizeof message) == BM_ERR_ARG);
    // Reject pad == 8 when k or n is not a multiple of 8.
    bm_gemm_tile pad8 = {64, 64, 16, 2, 2, 8, 1, 2};
    CHECK(bm_hetero_create_f16(device, queue, 128, 129, 64, &pad8,
                               reference_hgemm, NULL, &hetero, message,
                               sizeof message) == BM_ERR_ARG);
    CHECK(bm_hetero_create_f16(device, queue, 128, 128, 65, &pad8,
                               reference_hgemm, NULL, &hetero, message,
                               sizeof message) == BM_ERR_ARG);

    CHECK(bm_hetero_create_f16(device, queue, 128, 128, 64, NULL,
                               reference_hgemm, NULL, &hetero, message,
                               sizeof message) == BM_OK);
    // Type mismatch: calling f32 runner on an f16 engine fails with BM_ERR_ARG.
    CHECK(bm_sgemm_hetero(hetero, buf.a, buf.b, buf.c, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_hgemm_hetero(NULL, buf.a, buf.b, buf.c, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_hgemm_hetero(hetero, nil, buf.b, buf.c, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_hgemm_hetero(hetero, buf.a, buf.b, buf.c, 129, NULL) ==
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
            CHECK(bm_hgemm_hetero(hetero, priv_a, buf.b, buf.c, splits[i],
                                  NULL) == BM_ERR_ARG);
            CHECK(bm_hgemm_hetero(hetero, buf.a, priv_b, buf.c, splits[i],
                                  NULL) == BM_ERR_ARG);
            CHECK(bm_hgemm_hetero(hetero, buf.a, buf.b, priv_c, splits[i],
                                  NULL) == BM_ERR_ARG);
        }
    }
    bm_hetero_free(hetero);

    // Type mismatch in the opposite direction: f16 runner on an f32 engine.
    bm_hetero *f32_engine = NULL;
    CHECK(bm_hetero_create(device, queue, 128, 128, 64, NULL, NULL, NULL,
                           &f32_engine, message, sizeof message) == BM_OK);
    CHECK(bm_hgemm_hetero(f32_engine, buf.a, buf.b, buf.c, 128, NULL) ==
          BM_ERR_ARG);
    bm_hetero_free(f32_engine);

    // Engine with null CPU half runs GPU-only and refuses splits until set.
    CHECK(bm_hetero_create_f16(device, queue, 128, 128, 64, NULL, NULL, NULL,
                               &hetero, message, sizeof message) == BM_OK);
    poison_h(&buf);
    CHECK(bm_hgemm_hetero(hetero, buf.a, buf.b, buf.c, 128, NULL) == BM_OK);
    compare_h(&buf, "no CPU half", 128);
    CHECK(bm_hgemm_hetero(hetero, buf.a, buf.b, buf.c, BM_HETERO_BALANCE,
                          NULL) == BM_ERR_ARG);
    bm_hetero_set_cpu_f16(hetero, reference_hgemm, NULL);
    call_and_compare_h(&buf, hetero, BM_HETERO_BALANCE, "CPU half added");
    bm_hetero_free(hetero);
    tear_down_h(&buf);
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
        test_hetero_arguments_f16();
        test_hetero_shape(64, 64, 64, NULL, reference_hgemm, NULL, "ref");
        test_hetero_shape(260, 251, 257, NULL, reference_hgemm, NULL, "ref");
        if (bm_sme_f16_present()) {
            test_hetero_shape(64, 64, 64, NULL, bm_hetero_cpu_sme_f16, NULL,
                              "sme f16 aligned");
            test_hetero_shape(256, 256, 256, NULL, bm_hetero_cpu_sme_f16, NULL,
                              "sme f16 aligned");
            test_hetero_shape(257, 257, 257, NULL, bm_hetero_cpu_sme_f16, NULL,
                              "sme f16 ragged");
            test_hetero_shape(260, 251, 257, NULL, bm_hetero_cpu_sme_f16, NULL,
                              "sme f16 ragged");
            test_hetero_shape(515, 513, 129, NULL, bm_hetero_cpu_sme_f16, NULL,
                              "sme f16 ragged");

            bm_gemm_tile coarse = {64, 64, 16, 2, 2, 8, 2, 2};
            bm_gemm_plan plan;
            CHECK(bm_gemm_plan_make(648, 648, 256, &coarse, 2, &plan) == BM_OK);
            CHECK(plan.pass_count > 1 && plan.concurrent);
            test_hetero_shape(648, 648, 256, &coarse, bm_hetero_cpu_sme_f16,
                              NULL, "sme f16 multi-pass");

            bm_gemm_tile medium = {32, 32, 32, 2, 2, 8, 1, 2};
            CHECK(bm_gemm_plan_make(128, 128, 512, &medium, 2, &plan) == BM_OK);
            CHECK(plan.splits > 1);
            test_hetero_shape(128, 128, 512, &medium, bm_hetero_cpu_sme_f16,
                              NULL, "sme f16 split-k");

            uint32_t one_thread = 1;
            test_hetero_shape(257, 257, 129, NULL, bm_hetero_cpu_sme_f16,
                              &one_thread, "sme f16 1-thread");
            uint32_t too_many = BM_SME_MAX_THREADS + 1;
            hbuffers buf;
            if (set_up_h(&buf, 128, 128, 64)) {
                bm_hetero *hetero = NULL;
                char message[256] = "";
                CHECK(bm_hetero_create_f16(device, queue, 128, 128, 64, NULL,
                                           bm_hetero_cpu_sme_f16, &too_many,
                                           &hetero, message,
                                           sizeof message) == BM_OK);
                CHECK(bm_hgemm_hetero(hetero, buf.a, buf.b, buf.c, 0, NULL) ==
                      BM_ERR_RANGE);
                bm_hetero_free(hetero);
                tear_down_h(&buf);
            }
            test_hetero_bound_f16(512, 512, 512);
            test_hetero_bound_f16(513, 517, 515);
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
        if (!bm_sme_f16_present()) {
            fprintf(stderr, "no widening float16 SME2 on this CPU\n");
            return 77;
        }
        test_sme_cpu();
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    printf("hgemm: all checks passed\n");
    return EXIT_SUCCESS;
}
