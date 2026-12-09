// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "apple_gap.h"
#include "linalg_pool.h"

#include <baremetal/linalg.h>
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

// Sizes around every unroll and split boundary: empty, one, the vector and
// unrolled widths and their neighbours, and a length no split divides evenly.
static const size_t sizes[] = {0,  1,  3,  4,    5,    15,     16,
                               17, 31, 32, 33,   63,   64,     65,
                               1000, 4099, 100003, 2100003};

// The configurations every routine runs under: one thread, the default, and a
// split forced at every size, including one into more parts than the pool
// has threads.
static const bm_linalg_config configs[] = {
    {1, 0}, {0, BM_LINALG_PARALLEL_BYTES}, {0, 0}, {3, 0}, {16, 0}};
#define CONFIG_COUNT (sizeof configs / sizeof configs[0])

static uint32_t bits(float value)
{
    uint32_t out;
    memcpy(&out, &value, sizeof out);
    return out;
}

static void test_parts(void)
{
    CHECK(bm_linalg_parts(0, 10, 100) == 1);
    CHECK(bm_linalg_parts(99, 10, 100) == 1);
    CHECK(bm_linalg_parts(100, 10, 100) == 10);
    CHECK(bm_linalg_parts(1u << 30, 10, 100) == 10);
    CHECK(bm_linalg_parts(1u << 30, 1, 100) == 1);
    CHECK(bm_linalg_parts(1u << 30, 0, 100) == 1);
    CHECK(bm_linalg_parts(0, 4, 0) == 4);
}

static void test_range(void)
{
    const size_t aligns[] = {1, 4, 32};
    for (size_t n = 0; n < 300; n++) {
        for (uint32_t parts = 1; parts <= 17; parts++) {
            for (size_t a = 0; a < 3; a++) {
                size_t expect = 0;
                for (uint32_t i = 0; i < parts; i++) {
                    size_t lo, hi;
                    bm_linalg_range(n, parts, i, aligns[a], &lo, &hi);
                    CHECK(lo == expect);
                    CHECK(lo <= hi && hi <= n);
                    CHECK(lo % aligns[a] == 0);
                    CHECK(i + 1 == parts ? hi == n : hi % aligns[a] == 0);
                    expect = hi;
                }
                CHECK(expect == n);
            }
        }
    }
    size_t lo, hi;
    bm_linalg_range((size_t)1 << 62, 10, 9, 32, &lo, &hi);
    CHECK(hi == (size_t)1 << 62 && lo < hi && lo % 32 == 0);
    bm_linalg_range(1000, 3, 1, 32, &lo, &hi);
    CHECK(lo == 320 && hi == 640);
}

static void test_chunks(void)
{
    const size_t mib = (size_t)1 << 20;
    CHECK(bm_linalg_chunks_for(0, 10) == 10);
    CHECK(bm_linalg_chunks_for(10 * 8 * mib - 1, 10) == 10);
    CHECK(bm_linalg_chunks_for(10 * 8 * mib, 10) == 20);
    CHECK(bm_linalg_chunks_for(10 * 16 * mib, 10) == 40);
    CHECK(bm_linalg_chunks_for((size_t)1 << 40, 16) == 64);
    CHECK(bm_linalg_chunks_for((size_t)1 << 40, 1) == 4);
}

static void test_config(void)
{
    bm_linalg_config config;
    CHECK(bm_linalg_configure(NULL) == BM_OK);
    bm_linalg_config_get(&config);
    CHECK(config.threads >= 1 && config.threads <= BM_LINALG_MAX_THREADS);
    CHECK(config.parallel_bytes == BM_LINALG_PARALLEL_BYTES);
    bm_linalg_config bad = {BM_LINALG_MAX_THREADS + 1, 0};
    CHECK(bm_linalg_configure(&bad) == BM_ERR_RANGE);
    bm_linalg_config_get(&config);
    CHECK(config.parallel_bytes == BM_LINALG_PARALLEL_BYTES);
    bm_linalg_config three = {3, 12345};
    CHECK(bm_linalg_configure(&three) == BM_OK);
    bm_linalg_config_get(&config);
    CHECK(config.threads == 3 && config.parallel_bytes == 12345);
    CHECK(bm_linalg_parts_for(12344) == 1);
    CHECK(bm_linalg_parts_for(12345) == 3);
    bm_linalg_configure(NULL);
}

// Inputs offset by one float from malloc's alignment, so no load is aligned
// to 16 bytes.
typedef struct vectors {
    float *x;
    float *y;
    float *z;
    float *want;
    float *base[4];
} vectors;

static int vectors_make(vectors *v, size_t n)
{
    for (int i = 0; i < 4; i++) {
        v->base[i] = malloc((n + 1) * sizeof(float));
        if (v->base[i] == NULL) {
            return 0;
        }
    }
    v->x = v->base[0] + 1;
    v->y = v->base[1] + 1;
    v->z = v->base[2] + 1;
    v->want = v->base[3] + 1;
    bm_apple_fill(v->x, n, 0x9e3779b9u);
    bm_apple_fill(v->y, n, 0x2545f491u);
    return 1;
}

static void vectors_free(vectors *v)
{
    for (int i = 0; i < 4; i++) {
        free(v->base[i]);
    }
}

static void test_streams(void)
{
    for (size_t c = 0; c < CONFIG_COUNT; c++) {
        CHECK(bm_linalg_configure(&configs[c]) == BM_OK);
        for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
            size_t n = sizes[s];
            vectors v;
            if (!vectors_make(&v, n)) {
                CHECK(!"out of memory");
                vectors_free(&v);
                return;
            }
            for (size_t i = 0; i < n; i++) {
                v.want[i] = v.x[i] + v.y[i];
            }
            bm_vadd(v.x, v.y, v.z, n);
            CHECK(bm_apple_count_differ((const uint32_t *)v.z,
                                        (const uint32_t *)v.want, n) == 0);
            memcpy(v.z, v.x, n * sizeof(float));
            bm_vadd(v.z, v.y, v.z, n);
            CHECK(bm_apple_count_differ((const uint32_t *)v.z,
                                        (const uint32_t *)v.want, n) == 0);

            const float a = 0.5f;
            memcpy(v.z, v.y, n * sizeof(float));
            bm_saxpy(n, a, v.x, v.z);
            bm_apple_axpy_check axpy;
            bm_apple_check_axpy(a, v.x, v.y, v.z, n, &axpy);
            CHECK(axpy.mismatches == 0 && axpy.fused == n);
            uint64_t unfused = 0;
            for (size_t i = 0; i < n; i++) {
                unfused += bits(v.z[i]) != bits(fmaf(a, v.x[i], v.y[i]));
            }
            CHECK(unfused == 0);

            float dot = bm_sdot(v.x, v.y, n);
            bm_apple_float_check check;
            bm_apple_check_dot(v.x, 1, v.y, 1, n, dot, BM_APPLE_U_F32,
                               BM_APPLE_U_F32, &check);
            CHECK(check.pass);
            CHECK(bits(bm_sdot(v.x, v.y, n)) == bits(dot));
            vectors_free(&v);
        }
    }
    bm_linalg_configure(NULL);
}

// A sum the rounding error of a float32 accumulator shows in: large terms
// that cancel around small ones.
// Inputs whose products a * x need more than 24 bits, so a * x + y rounded
// once and rounded twice differ on most elements and only a fused loop passes.
// Keeps x in [-1, 1) and y in [-2, 2) with every mantissa bit drawn.
static void fill_full(float *x, size_t n, uint32_t seed, float scale)
{
    uint32_t state = seed;
    for (size_t i = 0; i < n; i++) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        x[i] = scale * ((float)(int32_t)state / 2147483648.0f);
    }
}

static float rounded_twice(float a, float x, float y)
{
#pragma STDC FP_CONTRACT OFF
    float product = a * x;
    return product + y;
}

// The one place bm_saxpy leaves fmaf: inside the streaming window a -0 sum in
// a whole block of 512 comes out +0, and outside it the sign stays.
static void test_saxpy_zero_sign(void)
{
    size_t sizes_zero[] = {BM_SAXPY_SME_FIRST - 1, BM_SAXPY_SME_FIRST,
                           BM_SAXPY_SME_LAST, BM_SAXPY_SME_LAST + 1};
    for (size_t s = 0; s < 4; s++) {
        size_t n = sizes_zero[s];
        float *x = malloc(n * sizeof(float));
        float *y = malloc(n * sizeof(float));
        if (x == NULL || y == NULL) {
            CHECK(!"out of memory");
            free(x);
            free(y);
            return;
        }
        for (size_t i = 0; i < n; i++) {
            x[i] = -0.0f;
            y[i] = -0.0f;
        }
        bm_saxpy(n, 0.5f, x, y);
        int window = n >= BM_SAXPY_SME_FIRST && n <= BM_SAXPY_SME_LAST &&
                     bm_sme_present();
        CHECK(y[0] == 0.0f && signbit(y[0]) == !window);
        CHECK(signbit(y[n - 1]) == !(window && n % 512 == 0));
        free(x);
        free(y);
    }
}

static void test_saxpy_fused(void)
{
    const float a = 0.7f;
    for (size_t c = 0; c < CONFIG_COUNT; c++) {
        CHECK(bm_linalg_configure(&configs[c]) == BM_OK);
        for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
            size_t n = sizes[s];
            vectors v;
            if (!vectors_make(&v, n)) {
                CHECK(!"out of memory");
                vectors_free(&v);
                return;
            }
            fill_full(v.x, n, 0x9e3779b9u + (uint32_t)n, 1.0f);
            fill_full(v.y, n, 0x2545f491u + (uint32_t)n, 2.0f);
            memcpy(v.z, v.y, n * sizeof(float));
            bm_saxpy(n, a, v.x, v.z);
            uint64_t unfused = 0;
            uint64_t discriminating = 0;
            for (size_t i = 0; i < n; i++) {
                float fused = fmaf(a, v.x[i], v.y[i]);
                unfused += bits(v.z[i]) != bits(fused);
                discriminating +=
                    bits(fused) != bits(rounded_twice(a, v.x[i], v.y[i]));
            }
            CHECK(unfused == 0);
            CHECK(n < 64 || discriminating * 8 > n);
            vectors_free(&v);
        }
    }
    bm_linalg_configure(NULL);
}

static void test_sdot_cancellation(void)
{
    size_t n = 4099;
    float *x = malloc(n * sizeof(float));
    float *y = malloc(n * sizeof(float));
    if (x == NULL || y == NULL) {
        CHECK(!"out of memory");
        free(x);
        free(y);
        return;
    }
    for (size_t i = 0; i < n; i++) {
        x[i] = i % 2 == 0 ? 16777216.0f : -16777216.0f;
        y[i] = 1.0f + (float)(i % 7) / 1024.0f;
    }
    for (size_t c = 0; c < CONFIG_COUNT; c++) {
        bm_linalg_configure(&configs[c]);
        bm_apple_float_check check;
        bm_apple_check_dot(x, 1, y, 1, n, bm_sdot(x, y, n), BM_APPLE_U_F32,
                           BM_APPLE_U_F32, &check);
        CHECK(check.pass);
    }
    bm_linalg_configure(NULL);
    free(x);
    free(y);
}

static void check_gemm(size_t m, size_t n, size_t k, const float *a,
                       const float *b, const float *c)
{
    uint64_t failed = 0;
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            bm_apple_float_check check;
            bm_apple_check_dot(a + i * k, 1, b + j, n, k, c[i * n + j],
                               BM_APPLE_U_F32, BM_APPLE_U_F32, &check);
            failed += !check.pass;
        }
    }
    if (failed != 0) {
        fprintf(stderr, "sgemm %zux%zux%zu: %llu entries out of bound\n", m, n,
                k, (unsigned long long)failed);
    }
    CHECK(failed == 0);
}

static void test_sgemm(void)
{
    // Each path with every remainder: rows of 4, columns of 16 and 4, depth
    // blocks of 8, and parts that do not divide the split dimension.
    static const size_t shapes[][3] = {
        {1, 1, 1},    {1, 1, 40},  {1, 40, 1},  {40, 1, 1},  {5, 17, 3},
        {17, 33, 5},  {4, 16, 32}, {130, 70, 17}, {37, 3, 100}, {64, 1, 64},
        {9, 32, 33},  {100, 31, 1000}, {5, 100, 77}, {1, 64, 64}, {8, 200, 300},
        {32, 33, 33}, {3, 1000, 41}, {33, 33, 32}, {5, 101, 77},
    };
    for (size_t c = 0; c < CONFIG_COUNT; c++) {
        bm_linalg_configure(&configs[c]);
        for (size_t s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
            size_t m = shapes[s][0];
            size_t n = shapes[s][1];
            size_t k = shapes[s][2];
            float *a = malloc((m * k + 1) * sizeof(float));
            float *b = malloc((k * n + 1) * sizeof(float));
            float *out = malloc((m * n + 1) * sizeof(float));
            if (a == NULL || b == NULL || out == NULL) {
                CHECK(!"out of memory");
            } else {
                bm_apple_fill(a + 1, m * k, 0x9e3779b9u);
                bm_apple_fill(b + 1, k * n, 0x2545f491u);
                memset(out, 0xff, (m * n + 1) * sizeof(float));
                CHECK(bm_sgemm_skinny(m, n, k, a + 1, b + 1, out + 1) == BM_OK);
                check_gemm(m, n, k, a + 1, b + 1, out + 1);
                CHECK(bits(out[0]) == 0xffffffffu);
            }
            free(a);
            free(b);
            free(out);
        }
    }
    bm_linalg_configure(NULL);

    float a[4] = {1, 2, 3, 4};
    float c[4] = {7, 7, 7, 7};
    CHECK(bm_sgemm_skinny(2, 2, 0, NULL, NULL, c) == BM_OK);
    CHECK(c[0] == 0 && c[1] == 0 && c[2] == 0 && c[3] == 0);
    CHECK(bm_sgemm_skinny(0, 2, 2, NULL, NULL, NULL) == BM_OK);
    CHECK(bm_sgemm_skinny(2, 0, 2, NULL, NULL, NULL) == BM_OK);
    CHECK(bm_sgemm_skinny(2, 2, 2, a, NULL, c) == BM_ERR_ARG);
    CHECK(bm_sgemm_skinny(2, 2, 2, a, a, NULL) == BM_ERR_ARG);
    CHECK(bm_sgemm_skinny(SIZE_MAX / 2, 4, 4, a, a, c) == BM_ERR_RANGE);
    c[0] = 7;
    CHECK(bm_sgemm_skinny(33, 33, 33, a, a, c) == BM_ERR_UNSUPPORTED);
    CHECK(c[0] == 7);
}

static void test_pool_used(void)
{
    size_t n = 4096;
    vectors v;
    if (!vectors_make(&v, n)) {
        CHECK(!"out of memory");
        vectors_free(&v);
        return;
    }
    bm_linalg_config one = {1, 0};
    bm_linalg_configure(&one);
    uint64_t before = bm_pool_parts_run();
    bm_neon_vadd(v.x, v.y, v.z, n);
    CHECK(bm_pool_parts_run() == before);

    // The caller may take a chunk before a pool thread wakes, so a split call
    // runs at most three chunks on the pool, and some of many calls run one.
    bm_linalg_config split = {4, 0};
    bm_linalg_configure(&split);
    bm_neon_vadd(v.x, v.y, v.z, n);
    CHECK(bm_pool_parts_run() <= before + 3);
    for (int i = 0; i < 1000; i++) {
        bm_neon_vadd(v.x, v.y, v.z, n);
    }
    uint64_t pooled = bm_pool_parts_run();
    CHECK(pooled > before);

    bm_linalg_config high = {4, 12 * n + 1};
    bm_linalg_configure(&high);
    bm_neon_vadd(v.x, v.y, v.z, n);
    CHECK(bm_pool_parts_run() == pooled);
    bm_linalg_configure(NULL);
    vectors_free(&v);
}

// Several threads calling at once: one holds the pool and the others run
// their parts on their own threads, and every result stays the same. Odd calls
// take the dispatched routines, so four callers enter streaming mode at once
// as well.
typedef struct caller {
    pthread_t thread;
    vectors v;
    size_t n;
    // One per engine: the two sum in different orders, so a dot product is
    // held to the bits its own engine gave, not to the other's.
    float dot;
    float neon_dot;
    int bad;
} caller;

static void *caller_main(void *arg)
{
    caller *c = arg;
    for (int call = 0; call < 200; call++) {
        int dispatched = call % 2 == 1;
        if (dispatched) {
            bm_vadd(c->v.x, c->v.y, c->v.z, c->n);
        } else {
            bm_neon_vadd(c->v.x, c->v.y, c->v.z, c->n);
        }
        c->bad += bm_apple_count_differ((const uint32_t *)c->v.z,
                                        (const uint32_t *)c->v.want,
                                        c->n) != 0;
        float dot = dispatched ? bm_sdot(c->v.x, c->v.y, c->n)
                               : bm_neon_sdot(c->v.x, c->v.y, c->n);
        c->bad += bits(dot) != bits(dispatched ? c->dot : c->neon_dot);
    }
    return NULL;
}

static void test_threads(void)
{
    enum { CALLERS = 4 };
    caller callers[CALLERS];
    bm_linalg_config split = {0, 0};
    bm_linalg_configure(&split);
    int made = 0;
    for (; made < CALLERS; made++) {
        caller *c = &callers[made];
        memset(c, 0, sizeof *c);
        c->n = 10007 + 31 * (size_t)made;
        if (!vectors_make(&c->v, c->n)) {
            vectors_free(&c->v);
            CHECK(!"out of memory");
            break;
        }
        for (size_t i = 0; i < c->n; i++) {
            c->v.want[i] = c->v.x[i] + c->v.y[i];
        }
        c->dot = bm_sdot(c->v.x, c->v.y, c->n);
        c->neon_dot = bm_neon_sdot(c->v.x, c->v.y, c->n);
    }
    int started = 0;
    for (; started < made; started++) {
        if (pthread_create(&callers[started].thread, NULL, caller_main,
                           &callers[started]) != 0) {
            CHECK(!"pthread_create failed");
            break;
        }
    }
    for (int i = 0; i < started; i++) {
        pthread_join(callers[i].thread, NULL);
        CHECK(callers[i].bad == 0);
    }
    for (int i = 0; i < made; i++) {
        vectors_free(&callers[i].v);
    }
    bm_linalg_configure(NULL);
}

static double process_cpu_s(void)
{
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return 0.0;
    }
    return (double)usage.ru_utime.tv_sec + usage.ru_utime.tv_usec / 1e6 +
           (double)usage.ru_stime.tv_sec + usage.ru_stime.tv_usec / 1e6;
}

// After a burst of split calls the pool's threads spin for BM_LINALG_SPIN_NS
// and then sleep, so a second with no calls costs the process almost no CPU.
// A pool that kept spinning would cost about a second per thread.
static void test_pool_idle(void)
{
    bm_linalg_config split = {0, 0};
    bm_linalg_configure(&split);
    vectors v;
    size_t n = 100000;
    if (!vectors_make(&v, n)) {
        CHECK(!"out of memory");
        vectors_free(&v);
        return;
    }
    for (int i = 0; i < 1000; i++) {
        bm_neon_vadd(v.x, v.y, v.z, n);
    }
    struct timespec settle = {0, 10 * 1000000};
    nanosleep(&settle, NULL);
    double before = process_cpu_s();
    struct timespec second = {1, 0};
    nanosleep(&second, NULL);
    double idle = process_cpu_s() - before;
    fprintf(stderr, "pool idle: %.6f s of CPU over 1 s\n", idle);
    CHECK(idle < 0.02);
    vectors_free(&v);
    bm_linalg_configure(NULL);
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "threads") == 0) {
        test_threads();
        test_pool_idle();
    } else {
        test_parts();
        test_range();
        test_chunks();
        test_config();
        test_streams();
        test_saxpy_fused();
        test_saxpy_zero_sign();
        test_sdot_cancellation();
        test_sgemm();
        test_pool_used();
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
