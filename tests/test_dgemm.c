// SPDX-License-Identifier: Apache-2.0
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

#define U_F64 0x1p-53
#define CANARY 8u
#define CANARY_BITS 0x7ff8deadbeefcafeULL

static uint64_t rng = 0x123456789abcdef1ULL;

static uint64_t next_u64(uint64_t *state)
{
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

// Full 53-bit significand doubles in [-1, 1), proving FP64 accumulation cannot
// silently truncate to float32.
static double full_mantissa_f64(uint64_t *state)
{
    return (double)(next_u64(state) >> 11) * 0x1p-52 - 1.0;
}

// Exact k / 1024 values in [-1, 1): every product is an exact multiple of
// 2^-20, so every dot product up to k <= 2^33 is bit-for-bit exact in double
// regardless of summation order.
static double exact_frac_f64(uint64_t *state)
{
    const int k = (int)(next_u64(state) >> 53) - 1024;
    return (double)k / 1024.0;
}

typedef struct guarded {
    double *base;
    double *p;
    size_t n;
} guarded;

static guarded guarded_alloc(size_t n, size_t offset)
{
    guarded g;
    g.n = n;
    g.base = malloc((n + 2 * CANARY + offset) * sizeof(double));
    g.p = g.base + CANARY + offset;
    for (size_t i = 0; i < CANARY; i++) {
        const uint64_t bits = CANARY_BITS;
        memcpy(&g.p[-1 - (ptrdiff_t)i], &bits, sizeof bits);
        memcpy(&g.p[n + i], &bits, sizeof bits);
    }
    return g;
}

static int guarded_intact(const guarded *g)
{
    for (size_t i = 0; i < CANARY; i++) {
        uint64_t lo = 0, hi = 0;
        memcpy(&lo, &g->p[-1 - (ptrdiff_t)i], sizeof lo);
        memcpy(&hi, &g->p[g->n + i], sizeof hi);
        if (lo != CANARY_BITS || hi != CANARY_BITS) {
            return 0;
        }
    }
    return 1;
}

// Double-double (106-bit) reference dot product using Dekker TwoSum and FMA
// TwoProd, since long double is 64-bit on arm64 macOS.
static void dd_dot(const double *a_row, const double *b_col, size_t ldb,
                   size_t k, double *ref_out, double *mag_out)
{
    double hi = 0.0;
    double lo = 0.0;
    double mag = 0.0;
    for (size_t p = 0; p < k; p++) {
        const double x = a_row[p];
        const double y = b_col[p * ldb];
        const double prod = x * y;
        const double err = fma(x, y, -prod);
        const double s = hi + prod;
        const double bb = s - hi;
        const double e = (hi - (s - bb)) + (prod - bb);
        hi = s;
        lo += e + err;
        mag += fabs(prod);
    }
    *ref_out = hi + lo;
    *mag_out = mag;
}

static int check_dgemm_full(size_t m, size_t n, size_t k, uint32_t threads,
                            int exact, size_t off_a, size_t off_b, size_t off_c)
{
    guarded a = guarded_alloc(m * k, off_a);
    guarded b = guarded_alloc(k * n, off_b);
    guarded c = guarded_alloc(m * n, off_c);
    for (size_t i = 0; i < m * k; i++) {
        a.p[i] = exact ? exact_frac_f64(&rng) : full_mantissa_f64(&rng);
    }
    for (size_t i = 0; i < k * n; i++) {
        b.p[i] = exact ? exact_frac_f64(&rng) : full_mantissa_f64(&rng);
    }
    for (size_t i = 0; i < m * n; i++) {
        c.p[i] = NAN;
    }
    int failed = bm_sme_dgemm(m, n, k, a.p, b.p, c.p, threads) != BM_OK;
    for (size_t i = 0; i < m && !failed; i++) {
        for (size_t j = 0; j < n; j++) {
            double ref = 0.0, mag = 0.0;
            dd_dot(a.p + i * k, b.p + j, n, k, &ref, &mag);
            const double got = c.p[i * n + j];
            if (exact) {
                if (!(got == ref)) {
                    fprintf(stderr,
                            "dgemm exact %zux%zux%zu threads %u: C[%zu][%zu] = "
                            "%.17g, want %.17g\n",
                            m, n, k, threads, i, j, got, ref);
                    failed = 1;
                    break;
                }
            } else {
                const double tol = (double)k * U_F64 * mag + U_F64 * fabs(ref);
                if (!isfinite(got) || !(fabs(got - ref) <= tol)) {
                    fprintf(stderr,
                            "dgemm fp64 %zux%zux%zu threads %u: C[%zu][%zu] = "
                            "%.17g, want %.17g (err=%.3g tol=%.3g)\n",
                            m, n, k, threads, i, j, got, ref, fabs(got - ref),
                            tol);
                    failed = 1;
                    break;
                }
            }
        }
    }
    failed |= !guarded_intact(&a) || !guarded_intact(&b) || !guarded_intact(&c);
    free(a.base);
    free(b.base);
    free(c.base);
    return failed;
}

static int check_dgemm_sampled_seeded(size_t m, size_t n, size_t k,
                                      uint32_t threads, int exact,
                                      uint64_t seed)
{
    guarded a = guarded_alloc(m * k, 1);
    guarded b = guarded_alloc(k * n, 2);
    guarded c = guarded_alloc(m * n, 3);
    for (size_t i = 0; i < m * k; i++) {
        a.p[i] = exact ? exact_frac_f64(&seed) : full_mantissa_f64(&seed);
    }
    for (size_t i = 0; i < k * n; i++) {
        b.p[i] = exact ? exact_frac_f64(&seed) : full_mantissa_f64(&seed);
    }
    for (size_t i = 0; i < m * n; i++) {
        c.p[i] = NAN;
    }
    int failed = bm_sme_dgemm(m, n, k, a.p, b.p, c.p, threads) != BM_OK;
    const size_t rows[] = {0,
                           1 < m ? 1 : m - 1,
                           7 < m ? 7 : m - 1,
                           8 < m ? 8 : m - 1,
                           15 < m ? 15 : m - 1,
                           16 < m ? 16 : m - 1,
                           m / 2 > 0 ? m / 2 - 1 : 0,
                           m / 2,
                           m > 17 ? m - 17 : 0,
                           m > 16 ? m - 16 : 0,
                           m > 9 ? m - 9 : 0,
                           m > 2 ? m - 2 : 0,
                           m - 1};
    const size_t cols[] = {0,
                           1 < n ? 1 : n - 1,
                           8 < n ? 8 : n - 1,
                           31 < n ? 31 : n - 1,
                           32 < n ? 32 : n - 1,
                           63 < n ? 63 : n - 1,
                           64 < n ? 64 : n - 1,
                           127 < n ? 127 : n - 1,
                           128 < n ? 128 : n - 1,
                           n / 2 > 0 ? n / 2 - 1 : 0,
                           n / 2,
                           n > 33 ? n - 33 : 0,
                           n > 32 ? n - 32 : 0,
                           n > 2 ? n - 2 : 0,
                           n - 1};
    for (size_t r = 0; r < sizeof rows / sizeof rows[0] && !failed; r++) {
        const size_t i = rows[r];
        for (size_t s = 0; s < sizeof cols / sizeof cols[0]; s++) {
            const size_t j = cols[s];
            double ref = 0.0, mag = 0.0;
            dd_dot(a.p + i * k, b.p + j, n, k, &ref, &mag);
            const double got = c.p[i * n + j];
            if (exact) {
                if (!(got == ref)) {
                    fprintf(stderr,
                            "dgemm sampled exact %zux%zux%zu threads %u: "
                            "C[%zu][%zu] = %.17g, want %.17g\n",
                            m, n, k, threads, i, j, got, ref);
                    failed = 1;
                    break;
                }
            } else {
                const double tol = (double)k * U_F64 * mag + U_F64 * fabs(ref);
                if (!isfinite(got) || !(fabs(got - ref) <= tol)) {
                    fprintf(stderr,
                            "dgemm sampled fp64 %zux%zux%zu threads %u: "
                            "C[%zu][%zu] = %.17g, want %.17g (err=%.3g "
                            "tol=%.3g)\n",
                            m, n, k, threads, i, j, got, ref, fabs(got - ref),
                            tol);
                    failed = 1;
                    break;
                }
            }
        }
    }
    failed |= !guarded_intact(&a) || !guarded_intact(&b) || !guarded_intact(&c);
    free(a.base);
    free(b.base);
    free(c.base);
    return failed;
}

static int check_dgemm_sampled(size_t m, size_t n, size_t k, uint32_t threads,
                               int exact)
{
    return check_dgemm_sampled_seeded(m, n, k, threads, exact, next_u64(&rng));
}

// Canceling terms beyond float32 precision: 1.0 + 1e-12 - 1.0 must survive
// intact across a multi-pass k depth, proving strict binary64 accumulation.
static void test_fp64_precision_cancel(void)
{
    const size_t m = 19, n = 37, k = 4101;
    double *a = calloc(m * k, sizeof(double));
    double *b = calloc(k * n, sizeof(double));
    double *c = malloc(m * n * sizeof(double));
    for (size_t i = 0; i < m; i++) {
        a[i * k + 0] = 1.0;
        a[i * k + 1] = 1.0e-12 * (double)(i + 1);
        a[i * k + k - 1] = -1.0;
    }
    for (size_t j = 0; j < n; j++) {
        b[0 * n + j] = 1.0;
        b[1 * n + j] = (double)(j + 1);
        b[(k - 1) * n + j] = 1.0;
    }
    CHECK(bm_sme_dgemm(m, n, k, a, b, c, 2) == BM_OK);
    int bad = 0;
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            const double want = 1.0e-12 * (double)(i + 1) * (double)(j + 1);
            if (!(fabs(c[i * n + j] - want) <= 1e-15)) {
                bad++;
            }
        }
    }
    CHECK(bad == 0);
    free(a);
    free(b);
    free(c);
}

static void test_args_and_defaults(void)
{
    double c[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    CHECK(bm_sme_dgemm(2, 3, 0, NULL, NULL, c, 1) == BM_OK);
    for (int i = 0; i < 6; i++) {
        CHECK(c[i] == 0.0);
    }
    double a[4] = {1.0, 2.0, 3.0, 4.0};
    double b[4] = {1.0, 0.0, 0.0, 1.0};
    c[0] = 9.0;
    CHECK(bm_sme_dgemm(0, 2, 2, a, b, c, 1) == BM_OK);
    CHECK(bm_sme_dgemm(2, 0, 2, a, b, c, 1) == BM_OK);
    CHECK(c[0] == 9.0);
    CHECK(bm_sme_dgemm(2, 2, 2, NULL, b, c, 1) == BM_ERR_ARG);
    CHECK(bm_sme_dgemm(2, 2, 2, a, NULL, c, 1) == BM_ERR_ARG);
    CHECK(bm_sme_dgemm(2, 2, 2, a, b, NULL, 1) == BM_ERR_ARG);
    CHECK(bm_sme_dgemm(2, 2, 0, NULL, NULL, NULL, 1) == BM_ERR_ARG);
    CHECK(bm_sme_dgemm(2, 2, 2, a, b, c, BM_SME_MAX_THREADS + 1) ==
          BM_ERR_RANGE);
    CHECK(bm_sme_dgemm(SIZE_MAX / 2, 4, 4, a, b, c, 1) == BM_ERR_RANGE);
    CHECK(bm_sme_dgemm(4, SIZE_MAX / 2, 4, a, b, c, 1) == BM_ERR_RANGE);
    CHECK(bm_sme_dgemm(4, 4, SIZE_MAX / 2, a, b, c, 1) == BM_ERR_RANGE);
    CHECK(c[0] == 9.0);
    CHECK(bm_sme_dgemm(2, 2, 2, a, b, c, 1) == BM_OK);
    CHECK(c[0] == 1.0 && c[1] == 2.0 && c[2] == 3.0 && c[3] == 4.0);

    CHECK(bm_sme_f64_present() == 1);
    CHECK(bm_sme_dgemm_default_threads(16, 16, 16) == 1);
    CHECK(bm_sme_dgemm_default_threads(4096, 4096, 4096) >= 1);
    CHECK(bm_sme_dgemm_default_threads(4096, 4096, 4096) <= BM_SME_MAX_THREADS);
    CHECK(bm_sme_dgemm_default_threads(2048, 24, 5120) > 2);
    CHECK(bm_sme_dgemm_default_threads(23, 4096, 4096) > 2);
    CHECK(bm_sme_dgemm_default_threads(32, 256, 512) == 2);
    CHECK(bm_sme_dgemm_default_threads(4096, 1, 4096) > 2);
    CHECK(bm_sme_dgemm_default_threads(1, 4096, 4096) > 2);
    CHECK(bm_sme_dgemm_default_threads(32, 1, 32) == 1);
    CHECK(bm_sme_dgemm_default_threads(1, 32, 32) == 1);
}

static void test_shapes(void)
{
    static const size_t dims[] = {1,  2,  3,  7,  8,  9,  15, 16, 17, 24,
                                  31, 32, 33, 48, 63, 64, 65};
    const size_t count = sizeof dims / sizeof dims[0];
    int failed = 0;
    for (size_t i = 0; i < count; i++) {
        for (size_t j = 0; j < count; j += 2) {
            for (size_t l = 0; l < count; l += 3) {
                const int exact = (int)((i + j + l) & 1);
                failed += check_dgemm_full(dims[i], dims[j], dims[l], 1, exact,
                                           (i + 1) % 4, (j + 2) % 4,
                                           (l + 3) % 4);
            }
        }
    }
    CHECK(failed == 0);

    // Extra non-multiple dimensions up to 97, 255, 257 with misaligned offsets.
    static const size_t extras[][5] = {
        {97, 97, 97, 2, 0},       {97, 97, 97, 2, 1},
        {255, 65, 257, 2, 0},     {257, 255, 65, 2, 1},
        {17, 33, 257, 1, 0},      {33, 47, 600, 2, 0},
        {8, 300, 513, 2, 1},      {300, 8, 513, 3, 0},
        {130, 140, 700, 4, 0},    {8, 1024, 129, 2, 0},
        {200, 77, 17, 16, 0},     {3, 5, 7, 16, 1},
        {97, 1, 1025, 2, 0},      {1, 97, 1025, 2, 0},
        {100, 100, 1, 0, 0},      {64, 1000, 3, 0, 1},
        {300, 200, 7, 4, 0},      {77, 130, 8, 3, 0},
        {24, 65, 4101, 1, 0},     {25, 65, 4101, 1, 1},
        {31, 65, 4101, 2, 0},     {1024, 24, 5120, 0, 0},
        {24, 24, 1000, 2, 0},     {20, 20, 600, 2, 1},
        {79, 33, 565, 0, 0},      {79, 33, 565, 1, 1},
        {33, 44, 53, 0, 0},       {42, 73, 161, 0, 1},
        {313, 1, 519, 0, 0},      {313, 1, 519, 4, 1},
        {1, 313, 519, 0, 0},      {1, 313, 519, 4, 1},
    };
    failed = 0;
    for (size_t s = 0; s < sizeof extras / sizeof extras[0]; s++) {
        failed += check_dgemm_full(extras[s][0], extras[s][1], extras[s][2],
                                   (uint32_t)extras[s][3], (int)extras[s][4],
                                   1, 2, 3);
    }
    CHECK(failed == 0);

    // Merged, shared-B, lock-free pack-ahead (single-pass dyn + multi-pass),
    // tall macro-block (single/multi-pass + large-B macro-column groups),
    // shallow-wide col_ahead, unpacked-B thin-m, narrow-n multi-pass, and
    // upper thread-count bounds.
    static const size_t large[][5] = {
        {512, 512, 512, 0, 1},
        {513, 515, 517, 2, 0},
        {768, 768, 768, 0, 0},
        {768, 768, 768, 2, 1},
        {1000, 1000, 1000, 0, 1},
        {1000, 1000, 1000, 2, 0},
        {1000, 1000, 1000, 3, 0},
        {1000, 1000, 1000, BM_SME_MAX_THREADS - 1, 0},
        {1000, 1000, 1000, BM_SME_MAX_THREADS, 0},
        {1025, 1027, 1029, 2, 0},
        // Multi-pass ring buffer with odd row block alternation (31 blocks = 15*2+1).
        {495, 513, 4100, 2, 0},
        {495, 513, 4100, 3, 1},
        {513, 1025, 4101, 2, 0},
        // Wide row-split pack-ahead and col_ahead.
        {257, 1025, 1027, 0, 0},
        {257, 1025, 1027, BM_SME_MAX_THREADS, 1},
        {129, 1027, 1025, 2, 0},
        {129, 1027, 1025, BM_SME_MAX_THREADS - 1, 0},
        {129, 1027, 1025, BM_SME_MAX_THREADS, 0},
        {129, 1027, 4101, 2, 1},
        // Tall macro-block pipeline (> 64 blocks/part = m > 2048): single-pass,
        // multi-pass, large-B macro-column groups, and combined.
        {2065, 515, 517, 0, 0},
        {2065, 515, 517, BM_SME_MAX_THREADS - 1, 0},
        {2065, 515, 517, BM_SME_MAX_THREADS, 0},
        {2065, 515, 4101, 2, 1},
        {2065, 1203, 2049, 2, 0},
        {2065, 1203, 4101, 2, 0},
        // dyn_wide_l2 (wide single-pass L2-resident A past AHEAD_BLOCKS).
        {2065, 2113, 513, 2, 0},
        {2065, 2113, 513, BM_SME_MAX_THREADS, 0},
        // Unpacked-B thin-m shapes: 2x4-only, mixed 2x4 + 1x8 tail, wide 49..64,
        // multi-k across 512, and fallback past THIN_A_MAX_DOUBLES.
        {9, 131, 515, 0, 0},
        {16, 195, 513, 1, 1},
        {17, 133, 517, 0, 0},
        {23, 1027, 1029, 0, 1},
        {23, 1027, 1029, BM_SME_MAX_THREADS, 0},
        {32, 1029, 515, 0, 0},
        {40, 1025, 1027, 0, 0},
        {48, 1027, 513, 2, 0},
        {55, 1029, 517, 0, 0},
        {64, 1027, 513, 0, 1},
        {23, 67, 70000, 2, 0},
        // Narrow-n deep-k multi-pass macro-block (single-strip dbl_b and
        // multi-strip) plus wide narrow-n split.
        {513, 161, 5123, 2, 0},
        {513, 161, 5123, BM_SME_MAX_THREADS - 1, 0},
        {513, 161, 5123, BM_SME_MAX_THREADS, 0},
        {152, 240, 4486, 2, 1},
        {601, 401, 5201, 2, 0},
        {1790, 37, 1601, 0, 0},
        {136, 721, 507, 0, 1},
    };
    failed = 0;
    for (size_t s = 0; s < sizeof large / sizeof large[0]; s++) {
        failed += check_dgemm_sampled(large[s][0], large[s][1], large[s][2],
                                      (uint32_t)large[s][3], (int)large[s][4]);
    }
    CHECK(failed == 0);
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
    double *a = calloc(n * n, sizeof(double));
    double *b = calloc(n * n, sizeof(double));
    double *c = calloc(n * n, sizeof(double));
    if (a == NULL || b == NULL || c == NULL) {
        h->failed = 1;
        atomic_store_explicit(&h->running, 1, memory_order_release);
        free(a);
        free(b);
        free(c);
        return NULL;
    }
    a[0] = 1.0;
    b[0] = 1.0;
    atomic_store_explicit(&h->running, 1, memory_order_release);
    while (!atomic_load_explicit(&h->stop, memory_order_acquire)) {
        if (bm_sme_dgemm(n, n, n, a, b, c, 2) != BM_OK) {
            h->failed = 1;
            break;
        }
    }
    free(a);
    free(b);
    free(c);
    return NULL;
}

// Exercises the library pool's busy-pool serial fallback across every pipeline
// path while a background caller continuously holds the real pool.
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
    static const size_t cases[][5] = {
        {512, 512, 512, 2, 1},
        {1000, 1000, 1000, 2, 0},
        {495, 513, 4100, 2, 0},
        {1000, 1000, 1000, BM_SME_MAX_THREADS - 1, 0},
        {257, 1025, 1027, 2, 0},
        {129, 1027, 1025, 2, 0},
        {2065, 515, 517, 2, 0},
        {2065, 515, 4101, 2, 0},
        {2065, 1203, 2049, 2, 0},
        {2065, 2113, 513, 2, 0},
        {23, 1027, 1029, 0, 1},
        {513, 161, 5123, 2, 0},
        {601, 401, 5201, 2, 0},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        CHECK(check_dgemm_sampled(cases[i][0], cases[i][1], cases[i][2],
                                  (uint32_t)cases[i][3], (int)cases[i][4]) ==
              0);
    }
    atomic_store_explicit(&holder.stop, 1, memory_order_release);
    CHECK(pthread_join(th, NULL) == 0);
    CHECK(holder.failed == 0);
}

typedef struct concurrent_job {
    size_t m, n, k;
    uint32_t threads;
    int exact;
    uint64_t seed;
    int failed;
} concurrent_job;

static void *concurrent_main(void *arg)
{
    concurrent_job *job = arg;
    job->failed = check_dgemm_sampled_seeded(job->m, job->n, job->k,
                                             job->threads, job->exact,
                                             job->seed);
    return NULL;
}

// 6-thread concurrent pool contention across every pipeline path (TSan stress).
static void test_concurrent_stress(void)
{
    concurrent_job jobs[6] = {
        {.m = 1000, .n = 1000, .k = 1000, .threads = 2, .exact = 1, .seed = 11},
        {.m = 495, .n = 513, .k = 4100, .threads = 2, .exact = 0, .seed = 22},
        {.m = 129, .n = 1027, .k = 1025, .threads = 2, .exact = 0, .seed = 33},
        {.m = 2065, .n = 515, .k = 517, .threads = 2, .exact = 0, .seed = 44},
        {.m = 23, .n = 1027, .k = 1029, .threads = 0, .exact = 1, .seed = 55},
        {.m = 513, .n = 161, .k = 5123, .threads = 2, .exact = 0, .seed = 66},
    };
    pthread_t th[6];
    for (int i = 0; i < 6; i++) {
        CHECK(pthread_create(&th[i], NULL, concurrent_main, &jobs[i]) == 0);
    }
    for (int i = 0; i < 6; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(jobs[i].failed == 0);
    }
}

int main(void)
{
    if (!bm_sme_f64_present()) {
        double a = 1.0, b = 1.0, c = 9.0;
        CHECK(bm_sme_dgemm(1, 1, 1, &a, &b, &c, 1) == BM_ERR_UNSUPPORTED);
        CHECK(c == 9.0);
        return failures == 0 ? 77 : EXIT_FAILURE;
    }
    test_args_and_defaults();
    test_fp64_precision_cancel();
    test_shapes();
    test_pool_busy();
    test_concurrent_stress();
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
