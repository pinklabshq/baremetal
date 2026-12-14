// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>

static int g_failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint32_t xorshift32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static uint32_t ref_to_ord(uint32_t bits, bm_sort_dtype dt, int desc)
{
    uint32_t u = bits;
    if (dt == BM_SORT_I32) {
        u = bits ^ 0x80000000u;
    } else if (dt == BM_SORT_F32) {
        u = (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
    }
    return desc ? ~u : u;
}

typedef struct ref_item {
    uint32_t ord;
    uint32_t orig_idx;
    uint32_t raw_key;
    uint32_t val;
} ref_item;

static int cmp_ref_item(const void *a, const void *b)
{
    const ref_item *x = (const ref_item *)a;
    const ref_item *y = (const ref_item *)b;
    if (x->ord != y->ord) {
        return (x->ord < y->ord) ? -1 : 1;
    }
    return (x->orig_idx < y->orig_idx) ? -1 : ((x->orig_idx > y->orig_idx) ? 1 : 0);
}

static void ref_sort_row(const uint32_t *in_k, const uint32_t *in_v,
                         uint32_t *out_k, uint32_t *out_v, uint32_t n,
                         bm_sort_dtype dt, int desc, int gen_idx)
{
    ref_item *items = (ref_item *)malloc((size_t)n * sizeof *items);
    CHECK(items != NULL);
    if (items == NULL) {
        return;
    }
    for (uint32_t i = 0u; i < n; i++) {
        items[i].ord = ref_to_ord(in_k[i], dt, desc);
        items[i].orig_idx = i;
        items[i].raw_key = in_k[i];
        items[i].val = gen_idx ? i : (in_v != NULL ? in_v[i] : i);
    }
    qsort(items, n, sizeof *items, cmp_ref_item);
    for (uint32_t i = 0u; i < n; i++) {
        if (out_k != NULL) {
            out_k[i] = items[i].raw_key;
        }
        if (out_v != NULL) {
            out_v[i] = items[i].val;
        }
    }
    free(items);
}

typedef enum test_dist {
    DIST_RANDOM = 0,
    DIST_SORTED = 1,
    DIST_REVERSE = 2,
    DIST_ALL_EQUAL = 3,
    DIST_HEAVY_DUP = 4,
    DIST_EXTREMES = 5,
    DIST_SAME_TOP_BYTE = 6,
} test_dist;

static void fill_dist(uint32_t *dst, uint32_t n, bm_sort_dtype dt,
                      test_dist dist, uint32_t seed)
{
    uint32_t s = seed | 1u;
    if (dt == BM_SORT_U32) {
        for (uint32_t i = 0u; i < n; i++) {
            switch (dist) {
            case DIST_RANDOM: dst[i] = xorshift32(&s); break;
            case DIST_SORTED: dst[i] = i * 3u; break;
            case DIST_REVERSE: dst[i] = (n - 1u - i) * 3u; break;
            case DIST_ALL_EQUAL: dst[i] = 0xFFFFFFFFu; break;
            case DIST_HEAVY_DUP: dst[i] = (xorshift32(&s) % 10u) * 100000000u; break;
            case DIST_EXTREMES: {
                const uint32_t ex[8] = {0u, 1u, 2u, 0x7FFFFFFFu, 0x80000000u,
                                        0xFFFFFFFDu, 0xFFFFFFFEu, 0xFFFFFFFFu};
                dst[i] = ex[xorshift32(&s) & 7u];
                break;
            }
            case DIST_SAME_TOP_BYTE:
                dst[i] = 0x5A000000u | (xorshift32(&s) & 0x00FFFFFFu);
                break;
            }
        }
    } else if (dt == BM_SORT_I32) {
        int32_t *idst = (int32_t *)dst;
        for (uint32_t i = 0u; i < n; i++) {
            switch (dist) {
            case DIST_RANDOM: idst[i] = (int32_t)xorshift32(&s); break;
            case DIST_SORTED: idst[i] = (int32_t)i - (int32_t)(n / 2u); break;
            case DIST_REVERSE: idst[i] = (int32_t)(n / 2u) - (int32_t)i; break;
            case DIST_ALL_EQUAL: idst[i] = INT32_MIN; break;
            case DIST_HEAVY_DUP: idst[i] = (int32_t)(xorshift32(&s) % 10u) - 5; break;
            case DIST_EXTREMES: {
                const int32_t ex[8] = {INT32_MIN, INT32_MIN + 1, -100, -1,
                                       0, 1, INT32_MAX - 1, INT32_MAX};
                idst[i] = ex[xorshift32(&s) & 7u];
                break;
            }
            case DIST_SAME_TOP_BYTE:
                dst[i] = 0x7F000000u | (xorshift32(&s) & 0x00FFFFFFu);
                break;
            }
        }
    } else {
        float *fdst = (float *)dst;
        for (uint32_t i = 0u; i < n; i++) {
            switch (dist) {
            case DIST_RANDOM: {
                int32_t sv = (int32_t)xorshift32(&s);
                fdst[i] = (float)((double)sv * (1000.0 / 2147483648.0));
                break;
            }
            case DIST_SORTED: fdst[i] = (float)i - (float)(n / 2u); break;
            case DIST_REVERSE: fdst[i] = (float)(n / 2u) - (float)i; break;
            case DIST_ALL_EQUAL: fdst[i] = -0.0f; break;
            case DIST_HEAVY_DUP:
                fdst[i] = (float)((int32_t)(xorshift32(&s) % 10u) - 5) * 0.25f;
                break;
            case DIST_EXTREMES: {
                const uint32_t ex[12] = {
                    0xFF800000u, // -Inf
                    0xFF7FFFFFu, // -FLT_MAX
                    0xBF800000u, // -1.0f
                    0x80800000u, // -FLT_MIN
                    0x80000001u, // -subnormal min
                    0x80000000u, // -0.0f
                    0x00000000u, // +0.0f
                    0x00000001u, // +subnormal min
                    0x00800000u, // +FLT_MIN
                    0x3F800000u, // +1.0f
                    0x7F7FFFFFu, // +FLT_MAX
                    0x7F800000u, // +Inf
                };
                dst[i] = ex[xorshift32(&s) % 12u];
                break;
            }
            case DIST_SAME_TOP_BYTE:
                // All finite floats in [1.0, 2.0) share top byte 0x3F (ord 0xBF)!
                dst[i] = 0x3F800000u | (xorshift32(&s) & 0x007FFFFFu);
                break;
            }
        }
    }
}

static void fill_scan_inputs(uint32_t *dst, uint32_t n, bm_sort_dtype dt,
                             uint32_t seed)
{
    uint32_t s = seed | 1u;
    if (dt == BM_SORT_F32) {
        float *f = (float *)dst;
        for (uint32_t i = 0u; i < n; i++) {
            int32_t v = (int32_t)(xorshift32(&s) >> 24) - 128;
            f[i] = (float)v * 0.015625f; // exact dyadic floats
        }
    } else if (dt == BM_SORT_U32) {
        for (uint32_t i = 0u; i < n; i++) {
            dst[i] = xorshift32(&s); // deliberately wraps mod 2^32!
        }
    } else {
        for (uint32_t i = 0u; i < n; i++) {
            dst[i] = xorshift32(&s); // signed wrap mod 2^32!
        }
    }
}

static void verify_scan_row(const uint32_t *in_u, const uint32_t *out_u,
                            uint32_t n, bm_sort_dtype dt, int exclusive)
{
    if (dt != BM_SORT_F32) {
        uint32_t acc = 0u;
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t want = exclusive ? acc : (acc + in_u[i]);
            acc += in_u[i];
            if (out_u[i] != want) {
                CHECK(out_u[i] == want);
                return;
            }
        }
        return;
    }
    const float *in_f = (const float *)in_u;
    const float *out_f = (const float *)out_u;
    double acc = 0.0;
    double abs_acc = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double want = exclusive ? acc : (acc + (double)in_f[i]);
        acc += (double)in_f[i];
        abs_acc += fabs((double)in_f[i]);
        double tol = 1e-4 * (abs_acc + 1.0);
        if (!isfinite(out_f[i]) || fabs((double)out_f[i] - want) > tol) {
            fprintf(stderr, "scan f32 mismatch at %u/%u: got=%g want=%g tol=%g\n",
                    i, n, out_f[i], want, tol);
            CHECK(!"scan f32 mismatch");
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// Non-HW tests (CPU API validation, parity, stability, guard canaries, TSan)
// ---------------------------------------------------------------------------

static void test_desc_validation(void)
{
    CHECK(bm_sort_desc_check(NULL) == BM_ERR_ARG);
    CHECK(bm_sort_keys_in_bytes(NULL) == 0u);
    CHECK(bm_sort_keys_out_bytes(NULL) == 0u);
    CHECK(bm_sort_vals_out_bytes(NULL) == 0u);

    bm_sort_desc ok = {BM_SORT_OP_KEYS, BM_SORT_F32, 1u, 1024u, 0u, 0};
    CHECK(bm_sort_desc_check(&ok) == BM_OK);
    CHECK(bm_sort_keys_in_bytes(&ok) == 4096u);
    CHECK(bm_sort_keys_out_bytes(&ok) == 4096u);
    CHECK(bm_sort_vals_out_bytes(&ok) == 0u);

    bm_sort_desc bad = ok;
    bad.batch = 0u;
    CHECK(bm_sort_desc_check(&bad) == BM_ERR_ARG);
    bad = ok; bad.n = 0u;
    CHECK(bm_sort_desc_check(&bad) == BM_ERR_ARG);
    bad = ok; bad.n = (1u << 30) + 1u;
    CHECK(bm_sort_desc_check(&bad) == BM_ERR_ARG);
    bad = ok; bad.op = (bm_sort_op)99;
    CHECK(bm_sort_desc_check(&bad) == BM_ERR_ARG);
    bad = ok; bad.dtype = (bm_sort_dtype)99;
    CHECK(bm_sort_desc_check(&bad) == BM_ERR_ARG);
    bad = ok; bad.descending = 2;
    CHECK(bm_sort_desc_check(&bad) == BM_ERR_ARG);
    bad = ok; bad.descending = -1;
    CHECK(bm_sort_desc_check(&bad) == BM_ERR_ARG);

    // Overflow checks (batch * n * 4 > 4 GiB / SIZE_MAX)
    bad = ok; bad.batch = 0x10000000u; bad.n = 0x100u;
    CHECK(bm_sort_desc_check(&bad) == BM_ERR_ARG);
    bad = ok; bad.batch = 1025u; bad.n = 1u << 20;
    CHECK(bm_sort_desc_check(&bad) == BM_ERR_ARG);

    // TOPK k validation
    bm_sort_desc tk = {BM_SORT_OP_TOPK, BM_SORT_F32, 4u, 100u, 16u, 1};
    CHECK(bm_sort_desc_check(&tk) == BM_OK);
    CHECK(bm_sort_keys_in_bytes(&tk) == 4u * 100u * 4u);
    CHECK(bm_sort_keys_out_bytes(&tk) == 4u * 16u * 4u);
    CHECK(bm_sort_vals_out_bytes(&tk) == 4u * 16u * 4u);
    bad = tk; bad.k = 0u;
    CHECK(bm_sort_desc_check(&bad) == BM_ERR_ARG);
    bad = tk; bad.k = 101u;
    CHECK(bm_sort_desc_check(&bad) == BM_ERR_ARG);
    bad = tk; bad.n = 1000u; bad.k = 257u;
    CHECK(bm_sort_desc_check(&bad) == BM_ERR_ARG);
    bad = tk; bad.n = 1000u; bad.k = 256u;
    CHECK(bm_sort_desc_check(&bad) == BM_OK);

    // CPU create & run argument checks
    bm_cpu_sort *plan = NULL;
    CHECK(bm_cpu_sort_create(NULL, 0u, &plan) == BM_ERR_ARG);
    CHECK(bm_cpu_sort_create(&ok, 0u, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_sort_create(&ok, BM_SORT_MAX_THREADS + 1u, &plan) == BM_ERR_ARG);
    CHECK(bm_cpu_sort_create(&ok, 0u, &plan) == BM_OK);
    uint32_t dummy[16] = {0};
    CHECK(bm_cpu_sort_run(NULL, dummy, NULL, dummy, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_sort_run(plan, NULL, NULL, dummy, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_sort_run(plan, dummy, NULL, NULL, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_sort_run_range(plan, dummy, NULL, dummy, NULL, 2u, 1u) == BM_ERR_ARG);
    CHECK(bm_cpu_sort_run_range(plan, dummy, NULL, dummy, NULL, 1u, 1u) == BM_ERR_ARG);
    CHECK(bm_cpu_sort_run_range(plan, dummy, NULL, dummy, NULL, 1u, 0u) == BM_OK);
    bm_cpu_sort_free(plan);
    bm_cpu_sort_free(NULL);
}

static void test_cpu_parity_matrix(void)
{
    const uint32_t edge_ns[] = {
        1u, 2u, 3u, 7u, 15u, 16u, 31u, 32u, 33u, 255u, 256u, 257u,
        1024u, 4095u, 4096u, 4097u, 65536u, 131072u
    };
    const bm_sort_dtype dtypes[3] = {BM_SORT_U32, BM_SORT_I32, BM_SORT_F32};

    for (size_t ni = 0; ni < sizeof(edge_ns) / sizeof(edge_ns[0]); ni++) {
        uint32_t n = edge_ns[ni];
        uint32_t *in_k = (uint32_t *)malloc((size_t)n * 4u);
        uint32_t *in_v = (uint32_t *)malloc((size_t)n * 4u);
        uint32_t *out_k = (uint32_t *)malloc((size_t)n * 4u);
        uint32_t *out_v = (uint32_t *)malloc((size_t)n * 4u);
        uint32_t *ref_k = (uint32_t *)malloc((size_t)n * 4u);
        uint32_t *ref_v = (uint32_t *)malloc((size_t)n * 4u);
        for (uint32_t i = 0u; i < n; i++) {
            in_v[i] = 0x10000000u ^ (i * 7u);
        }

        for (int di = 0; di < 3; di++) {
            bm_sort_dtype dt = dtypes[di];
            for (int desc = 0; desc <= 1; desc++) {
                // Skip redundant combos at 131072 to keep non-hw test fast
                if (n >= 65536u && desc == 1 && di == 1) {
                    continue;
                }
                test_dist dist = (ni % 3u == 0u) ? DIST_EXTREMES :
                                 (ni % 3u == 1u) ? DIST_HEAVY_DUP : DIST_RANDOM;
                fill_dist(in_k, n, dt, dist, 0x100u + (uint32_t)ni * 17u + (uint32_t)di);

                // 1. KEYS (out-of-place + in-place)
                ref_sort_row(in_k, in_v, ref_k, ref_v, n, dt, desc, 0);
                bm_sort_desc d = {BM_SORT_OP_KEYS, dt, 1u, n, 0u, desc};
                bm_cpu_sort *p = NULL;
                CHECK(bm_cpu_sort_create(&d, 0u, &p) == BM_OK);
                CHECK(bm_cpu_sort_run(p, in_k, NULL, out_k, NULL) == BM_OK);
                CHECK(memcmp(out_k, ref_k, (size_t)n * 4u) == 0);
                memcpy(out_k, in_k, (size_t)n * 4u);
                CHECK(bm_cpu_sort_run(p, out_k, NULL, out_k, NULL) == BM_OK);
                CHECK(memcmp(out_k, ref_k, (size_t)n * 4u) == 0);
                bm_cpu_sort_free(p);

                // 2. KV (out-of-place + in-place, verifying exact stability!)
                d.op = BM_SORT_OP_KV;
                CHECK(bm_cpu_sort_create(&d, 0u, &p) == BM_OK);
                CHECK(bm_cpu_sort_run(p, in_k, in_v, out_k, out_v) == BM_OK);
                CHECK(memcmp(out_k, ref_k, (size_t)n * 4u) == 0);
                CHECK(memcmp(out_v, ref_v, (size_t)n * 4u) == 0);
                memcpy(out_k, in_k, (size_t)n * 4u);
                memcpy(out_v, in_v, (size_t)n * 4u);
                CHECK(bm_cpu_sort_run(p, out_k, out_v, out_k, out_v) == BM_OK);
                CHECK(memcmp(out_k, ref_k, (size_t)n * 4u) == 0);
                CHECK(memcmp(out_v, ref_v, (size_t)n * 4u) == 0);
                bm_cpu_sort_free(p);

                // 3. ARGSORT (with keys_out == NULL and keys_out != NULL)
                ref_sort_row(in_k, NULL, ref_k, ref_v, n, dt, desc, 1);
                d.op = BM_SORT_OP_ARGSORT;
                CHECK(bm_cpu_sort_create(&d, 0u, &p) == BM_OK);
                memset(out_v, 0xCC, (size_t)n * 4u);
                CHECK(bm_cpu_sort_run(p, in_k, NULL, NULL, out_v) == BM_OK);
                CHECK(memcmp(out_v, ref_v, (size_t)n * 4u) == 0);
                CHECK(bm_cpu_sort_run(p, in_k, NULL, out_k, out_v) == BM_OK);
                CHECK(memcmp(out_k, ref_k, (size_t)n * 4u) == 0);
                CHECK(memcmp(out_v, ref_v, (size_t)n * 4u) == 0);
                bm_cpu_sort_free(p);

                // 4. TOPK (k = min(n, 17) & min(n, 256))
                uint32_t ks[2] = {n < 17u ? n : 17u, n < 256u ? n : 256u};
                for (int ki = 0; ki < 2; ki++) {
                    if (ki == 1 && ks[1] == ks[0]) {
                        continue;
                    }
                    d.op = BM_SORT_OP_TOPK;
                    d.k = ks[ki];
                    CHECK(bm_cpu_sort_create(&d, 0u, &p) == BM_OK);
                    CHECK(bm_cpu_sort_run(p, in_k, NULL, out_k, out_v) == BM_OK);
                    CHECK(memcmp(out_k, ref_k, (size_t)d.k * 4u) == 0);
                    CHECK(memcmp(out_v, ref_v, (size_t)d.k * 4u) == 0);
                    bm_cpu_sort_free(p);
                }
            }

            // 5. SCAN_INC & SCAN_EXC (out-of-place + in-place)
            fill_scan_inputs(in_k, n, dt, 0x300u + (uint32_t)ni + (uint32_t)di);
            for (int exc = 0; exc <= 1; exc++) {
                bm_sort_desc sd = {exc ? BM_SORT_OP_SCAN_EXC : BM_SORT_OP_SCAN_INC,
                                   dt, 1u, n, 0u, 0};
                bm_cpu_sort *p = NULL;
                CHECK(bm_cpu_sort_create(&sd, 0u, &p) == BM_OK);
                CHECK(bm_cpu_sort_run(p, in_k, NULL, out_k, NULL) == BM_OK);
                verify_scan_row(in_k, out_k, n, dt, exc);
                memcpy(out_k, in_k, (size_t)n * 4u);
                CHECK(bm_cpu_sort_run(p, out_k, NULL, out_k, NULL) == BM_OK);
                verify_scan_row(in_k, out_k, n, dt, exc);
                bm_cpu_sort_free(p);
            }
        }
        free(in_k); free(in_v); free(out_k); free(out_v); free(ref_k); free(ref_v);
    }
}

static void test_cpu_adversarial_and_batched(void)
{
    // All distributions including ALL_EQUAL (stability & lowest-index Top-K)
    const test_dist dists[] = {
        DIST_SORTED, DIST_REVERSE, DIST_ALL_EQUAL, DIST_HEAVY_DUP,
        DIST_EXTREMES, DIST_SAME_TOP_BYTE
    };
    const uint32_t n = 4097u;
    uint32_t *in_k = (uint32_t *)malloc((size_t)n * 4u);
    uint32_t *out_k = (uint32_t *)malloc((size_t)n * 4u);
    uint32_t *out_v = (uint32_t *)malloc((size_t)n * 4u);
    uint32_t *ref_k = (uint32_t *)malloc((size_t)n * 4u);
    uint32_t *ref_v = (uint32_t *)malloc((size_t)n * 4u);

    for (size_t di = 0; di < sizeof(dists) / sizeof(dists[0]); di++) {
        for (int dt_i = 0; dt_i < 3; dt_i++) {
            bm_sort_dtype dt = (bm_sort_dtype)dt_i;
            fill_dist(in_k, n, dt, dists[di], 0x555u + (uint32_t)di);
            for (int desc = 0; desc <= 1; desc++) {
                ref_sort_row(in_k, NULL, ref_k, ref_v, n, dt, desc, 1);
                bm_sort_desc d = {BM_SORT_OP_ARGSORT, dt, 1u, n, 0u, desc};
                bm_cpu_sort *p = NULL;
                CHECK(bm_cpu_sort_create(&d, 0u, &p) == BM_OK);
                CHECK(bm_cpu_sort_run(p, in_k, NULL, out_k, out_v) == BM_OK);
                CHECK(memcmp(out_k, ref_k, (size_t)n * 4u) == 0);
                CHECK(memcmp(out_v, ref_v, (size_t)n * 4u) == 0);
                bm_cpu_sort_free(p);

                d.op = BM_SORT_OP_TOPK;
                d.k = 64u;
                CHECK(bm_cpu_sort_create(&d, 0u, &p) == BM_OK);
                CHECK(bm_cpu_sort_run(p, in_k, NULL, out_k, out_v) == BM_OK);
                CHECK(memcmp(out_k, ref_k, 64u * 4u) == 0);
                CHECK(memcmp(out_v, ref_v, 64u * 4u) == 0);
                bm_cpu_sort_free(p);
            }
        }
    }
    free(in_k); free(out_k); free(out_v); free(ref_k); free(ref_v);

    // Batched tests + run_range with 0xA5 guard bytes outside [start, end)
    const uint32_t batches[] = {1u, 3u, 17u, 64u};
    for (size_t bi = 0; bi < sizeof(batches) / sizeof(batches[0]); bi++) {
        uint32_t B = batches[bi];
        uint32_t bn = 513u;
        size_t tot = (size_t)B * bn;
        uint32_t *bk_in = (uint32_t *)malloc(tot * 4u);
        uint32_t *bk_out = (uint32_t *)malloc(tot * 4u);
        uint32_t *bv_out = (uint32_t *)malloc(tot * 4u);
        uint32_t *rk = (uint32_t *)malloc((size_t)bn * 4u);
        uint32_t *rv = (uint32_t *)malloc((size_t)bn * 4u);
        fill_dist(bk_in, (uint32_t)tot, BM_SORT_F32, DIST_EXTREMES, 0x777u + B);

        // Full batch ARGSORT
        bm_sort_desc d = {BM_SORT_OP_ARGSORT, BM_SORT_F32, B, bn, 0u, 1};
        bm_cpu_sort *p = NULL;
        CHECK(bm_cpu_sort_create(&d, 0u, &p) == BM_OK);
        CHECK(bm_cpu_sort_run(p, bk_in, NULL, bk_out, bv_out) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            ref_sort_row(bk_in + (size_t)b * bn, NULL, rk, rv, bn, BM_SORT_F32, 1, 1);
            CHECK(memcmp(bk_out + (size_t)b * bn, rk, (size_t)bn * 4u) == 0);
            CHECK(memcmp(bv_out + (size_t)b * bn, rv, (size_t)bn * 4u) == 0);
        }

        // Partial batch range with 0xA5 sentinel guards
        if (B >= 3u) {
            uint32_t bs = 1u;
            uint32_t bc = B - 2u;
            memset(bk_out, 0xA5, tot * 4u);
            memset(bv_out, 0xA5, tot * 4u);
            CHECK(bm_cpu_sort_run_range(p, bk_in, NULL, bk_out, bv_out, bs, bc) == BM_OK);
            const unsigned char *ko_b = (const unsigned char *)bk_out;
            const unsigned char *vo_b = (const unsigned char *)bv_out;
            for (size_t i = 0u; i < (size_t)bs * bn * 4u; i++) {
                CHECK(ko_b[i] == 0xA5 && vo_b[i] == 0xA5);
            }
            for (size_t i = (size_t)(bs + bc) * bn * 4u; i < tot * 4u; i++) {
                CHECK(ko_b[i] == 0xA5 && vo_b[i] == 0xA5);
            }
            for (uint32_t b = bs; b < bs + bc; b++) {
                ref_sort_row(bk_in + (size_t)b * bn, NULL, rk, rv, bn, BM_SORT_F32, 1, 1);
                CHECK(memcmp(bk_out + (size_t)b * bn, rk, (size_t)bn * 4u) == 0);
                CHECK(memcmp(bv_out + (size_t)b * bn, rv, (size_t)bn * 4u) == 0);
            }
        }
        bm_cpu_sort_free(p);
        free(bk_in); free(bk_out); free(bv_out); free(rk); free(rv);
    }
}

typedef struct cpu_tsan_arg {
    bm_cpu_sort *plan;
    const uint32_t *in_k;
    const uint32_t *ref_k;
    const uint32_t *ref_v;
    uint32_t n;
    int bad;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *vp)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)vp;
    uint32_t *ok = (uint32_t *)malloc((size_t)a->n * 4u);
    uint32_t *ov = (uint32_t *)malloc((size_t)a->n * 4u);
    for (int it = 0; it < 6; it++) {
        bm_status st = bm_cpu_sort_run(a->plan, a->in_k, NULL, ok, ov);
        if (st != BM_OK || memcmp(ok, a->ref_k, (size_t)a->n * 4u) != 0 ||
            memcmp(ov, a->ref_v, (size_t)a->n * 4u) != 0) {
            a->bad = 1;
            break;
        }
    }
    free(ok);
    free(ov);
    return NULL;
}

static void test_cpu_concurrency_tsan(void)
{
    const uint32_t n = 16384u;
    uint32_t *in_k = (uint32_t *)malloc((size_t)n * 4u);
    uint32_t *ref_k = (uint32_t *)malloc((size_t)n * 4u);
    uint32_t *ref_v = (uint32_t *)malloc((size_t)n * 4u);
    fill_dist(in_k, n, BM_SORT_F32, DIST_HEAVY_DUP, 0x999u);
    ref_sort_row(in_k, NULL, ref_k, ref_v, n, BM_SORT_F32, 0, 1);

    bm_sort_desc d = {BM_SORT_OP_ARGSORT, BM_SORT_F32, 1u, n, 0u, 0};
    bm_cpu_sort *plan = NULL;
    CHECK(bm_cpu_sort_create(&d, 4u, &plan) == BM_OK);

    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int t = 0; t < 4; t++) {
        args[t] = (cpu_tsan_arg){plan, in_k, ref_k, ref_v, n, 0};
        CHECK(pthread_create(&th[t], NULL, cpu_tsan_worker, &args[t]) == 0);
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].bad == 0);
    }
    bm_cpu_sort_free(plan);
    free(in_k); free(ref_k); free(ref_v);
}

// ---------------------------------------------------------------------------
// HW tests (GPU parity, large 1M-16M, non-zero offsets + canaries, MPSGraph,
// hetero/auto, strict private buffer rejection, 4-caller shared-handle TSan)
// ---------------------------------------------------------------------------

static void test_gpu_parity_small_and_medium(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q)
{
    const uint32_t ns[] = {1u, 2u, 3u, 7u, 16u, 33u, 255u, 256u, 257u, 1024u,
                           2048u, 4095u, 4096u, 4097u, 65536u};
    const bm_sort_dtype dts[3] = {BM_SORT_U32, BM_SORT_I32, BM_SORT_F32};

    for (size_t ni = 0; ni < sizeof(ns) / sizeof(ns[0]); ni++) {
        uint32_t n = ns[ni];
        size_t bytes = (size_t)n * 4u;
        id<MTLBuffer> b_ki = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vi = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ko = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vo = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        uint32_t *ref_k = (uint32_t *)malloc(bytes);
        uint32_t *ref_v = (uint32_t *)malloc(bytes);
        uint32_t *vip = (uint32_t *)b_vi.contents;
        for (uint32_t i = 0u; i < n; i++) {
            vip[i] = 0x20000000u ^ (i * 13u);
        }

        for (int di = 0; di < 3; di++) {
            bm_sort_dtype dt = dts[di];
            test_dist dist = (ni % 4u == 0u) ? DIST_EXTREMES :
                             (ni % 4u == 1u) ? DIST_ALL_EQUAL :
                             (ni % 4u == 2u) ? DIST_HEAVY_DUP : DIST_RANDOM;
            fill_dist((uint32_t *)b_ki.contents, n, dt, dist,
                      0x200u + (uint32_t)ni * 29u + (uint32_t)di);

            for (int desc = 0; desc <= 1; desc++) {
                if (n >= 65536u && desc == 1 && di != 2) {
                    continue;
                }
                char msg[128] = "";
                ref_sort_row((const uint32_t *)b_ki.contents, vip, ref_k, ref_v,
                             n, dt, desc, 0);

                // KEYS (out-of-place + in-place)
                bm_sort_desc d = {BM_SORT_OP_KEYS, dt, 1u, n, 0u, desc};
                bm_gpu_sort *gp = NULL;
                CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q,
                                         &d, &gp, msg, sizeof msg) == BM_OK);
                CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_ki, NULL,
                                      (__bridge void *)b_ko, NULL, BM_SORT_GPU,
                                      NULL) == BM_OK);
                CHECK(memcmp(b_ko.contents, ref_k, bytes) == 0);
                memcpy(b_ko.contents, b_ki.contents, bytes);
                CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_ko, NULL,
                                      (__bridge void *)b_ko, NULL, BM_SORT_GPU,
                                      NULL) == BM_OK);
                CHECK(memcmp(b_ko.contents, ref_k, bytes) == 0);
                bm_gpu_sort_free(gp);

                // KV (out-of-place + in-place, verifying exact stability!)
                d.op = BM_SORT_OP_KV;
                CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q,
                                         &d, &gp, msg, sizeof msg) == BM_OK);
                CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_ki,
                                      (__bridge void *)b_vi,
                                      (__bridge void *)b_ko,
                                      (__bridge void *)b_vo, BM_SORT_GPU,
                                      NULL) == BM_OK);
                CHECK(memcmp(b_ko.contents, ref_k, bytes) == 0);
                CHECK(memcmp(b_vo.contents, ref_v, bytes) == 0);
                memcpy(b_ko.contents, b_ki.contents, bytes);
                memcpy(b_vo.contents, b_vi.contents, bytes);
                CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_ko,
                                      (__bridge void *)b_vo,
                                      (__bridge void *)b_ko,
                                      (__bridge void *)b_vo, BM_SORT_GPU,
                                      NULL) == BM_OK);
                CHECK(memcmp(b_ko.contents, ref_k, bytes) == 0);
                CHECK(memcmp(b_vo.contents, ref_v, bytes) == 0);
                bm_gpu_sort_free(gp);

                // ARGSORT (keys_out == NULL and keys_out != NULL)
                ref_sort_row((const uint32_t *)b_ki.contents, NULL, ref_k, ref_v,
                             n, dt, desc, 1);
                d.op = BM_SORT_OP_ARGSORT;
                CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q,
                                         &d, &gp, msg, sizeof msg) == BM_OK);
                memset(b_vo.contents, 0xCC, bytes);
                CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_ki, NULL, NULL,
                                      (__bridge void *)b_vo, BM_SORT_GPU,
                                      NULL) == BM_OK);
                CHECK(memcmp(b_vo.contents, ref_v, bytes) == 0);
                CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_ki, NULL,
                                      (__bridge void *)b_ko,
                                      (__bridge void *)b_vo, BM_SORT_GPU,
                                      NULL) == BM_OK);
                CHECK(memcmp(b_ko.contents, ref_k, bytes) == 0);
                CHECK(memcmp(b_vo.contents, ref_v, bytes) == 0);
                bm_gpu_sort_free(gp);

                // TOPK (k = 1, min(n, 33), min(n, 256))
                uint32_t ks[3] = {1u, n < 33u ? n : 33u, n < 256u ? n : 256u};
                for (int ki = 0; ki < 3; ki++) {
                    if ((ki == 1 && ks[1] == ks[0]) ||
                        (ki == 2 && (ks[2] == ks[1] || ks[2] == ks[0]))) {
                        continue;
                    }
                    d.op = BM_SORT_OP_TOPK;
                    d.k = ks[ki];
                    CHECK(bm_gpu_sort_create((__bridge void *)dev,
                                             (__bridge void *)q, &d, &gp, msg,
                                             sizeof msg) == BM_OK);
                    CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_ki, NULL,
                                          (__bridge void *)b_ko,
                                          (__bridge void *)b_vo, BM_SORT_GPU,
                                          NULL) == BM_OK);
                    CHECK(memcmp(b_ko.contents, ref_k, (size_t)d.k * 4u) == 0);
                    CHECK(memcmp(b_vo.contents, ref_v, (size_t)d.k * 4u) == 0);
                    bm_gpu_sort_free(gp);
                }
            }

            // SCAN_INC & SCAN_EXC (out-of-place + in-place)
            fill_scan_inputs((uint32_t *)b_ki.contents, n, dt,
                             0x400u + (uint32_t)ni + (uint32_t)di);
            for (int exc = 0; exc <= 1; exc++) {
                bm_sort_desc sd = {exc ? BM_SORT_OP_SCAN_EXC : BM_SORT_OP_SCAN_INC,
                                   dt, 1u, n, 0u, 0};
                bm_gpu_sort *gp = NULL;
                CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q,
                                         &sd, &gp, NULL, 0u) == BM_OK);
                CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_ki, NULL,
                                      (__bridge void *)b_ko, NULL, BM_SORT_GPU,
                                      NULL) == BM_OK);
                verify_scan_row((const uint32_t *)b_ki.contents,
                                (const uint32_t *)b_ko.contents, n, dt, exc);
                memcpy(b_ko.contents, b_ki.contents, bytes);
                CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_ko, NULL,
                                      (__bridge void *)b_ko, NULL, BM_SORT_GPU,
                                      NULL) == BM_OK);
                verify_scan_row((const uint32_t *)b_ki.contents,
                                (const uint32_t *)b_ko.contents, n, dt, exc);
                bm_gpu_sort_free(gp);
            }
        }
        free(ref_k);
        free(ref_v);
    }
}

static void test_gpu_offsets_and_canaries(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    const size_t offs[3] = {4u, 16u, 64u};
    const uint32_t n = 4097u; // crosses 4096 boundary + odd size!
    const size_t trail = 64u;

    const bm_sort_op ops[] = {BM_SORT_OP_KEYS, BM_SORT_OP_KV, BM_SORT_OP_ARGSORT,
                              BM_SORT_OP_SCAN_INC, BM_SORT_OP_SCAN_EXC,
                              BM_SORT_OP_TOPK};
    for (size_t oi = 0; oi < 3; oi++) {
        size_t off = offs[oi];
        for (size_t opi = 0; opi < sizeof(ops) / sizeof(ops[0]); opi++) {
            bm_sort_desc d = {ops[opi], BM_SORT_F32, 2u, n,
                              ops[opi] == BM_SORT_OP_TOPK ? 32u : 0u, 1};
            size_t kin_b = bm_sort_keys_in_bytes(&d);
            size_t kout_b = bm_sort_keys_out_bytes(&d);
            size_t vout_b = bm_sort_vals_out_bytes(&d);

            id<MTLBuffer> b_ki = [dev newBufferWithLength:off + kin_b + trail options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vi = [dev newBufferWithLength:off + kin_b + trail options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ko = [dev newBufferWithLength:off + kout_b + trail options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vo = [dev newBufferWithLength:off + (vout_b ? vout_b : 16u) + trail options:MTLResourceStorageModeShared];
            memset(b_ki.contents, 0xA5, b_ki.length);
            memset(b_vi.contents, 0xA5, b_vi.length);
            memset(b_ko.contents, 0xA5, b_ko.length);
            memset(b_vo.contents, 0xA5, b_vo.length);

            uint32_t *ki_p = (uint32_t *)((unsigned char *)b_ki.contents + off);
            uint32_t *vi_p = (uint32_t *)((unsigned char *)b_vi.contents + off);
            if (d.op == BM_SORT_OP_SCAN_INC || d.op == BM_SORT_OP_SCAN_EXC) {
                fill_scan_inputs(ki_p, d.batch * n, BM_SORT_F32, 0x610u + (uint32_t)oi);
            } else {
                fill_dist(ki_p, d.batch * n, BM_SORT_F32, DIST_HEAVY_DUP, 0x620u + (uint32_t)oi);
            }
            for (uint32_t i = 0u; i < d.batch * n; i++) {
                vi_p[i] = i ^ 0x5555u;
            }

            bm_gpu_sort *gp = NULL;
            CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q,
                                     &d, &gp, NULL, 0u) == BM_OK);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_sort_encode(gp, (__bridge void *)cb,
                                     (__bridge void *)b_ki, off,
                                     d.op == BM_SORT_OP_KV ? (__bridge void *)b_vi : NULL,
                                     d.op == BM_SORT_OP_KV ? off : 0u,
                                     (__bridge void *)b_ko, off,
                                     vout_b ? (__bridge void *)b_vo : NULL,
                                     vout_b ? off : 0u) == BM_OK);
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted);

            // Verify leading & trailing 0xA5 guard canaries 100% untouched!
            const unsigned char *ko_raw = (const unsigned char *)b_ko.contents;
            const unsigned char *vo_raw = (const unsigned char *)b_vo.contents;
            for (size_t i = 0u; i < off; i++) {
                CHECK(ko_raw[i] == 0xA5);
                if (vout_b) CHECK(vo_raw[i] == 0xA5);
            }
            for (size_t i = off + kout_b; i < off + kout_b + trail; i++) {
                CHECK(ko_raw[i] == 0xA5);
            }
            if (vout_b) {
                for (size_t i = off + vout_b; i < off + vout_b + trail; i++) {
                    CHECK(vo_raw[i] == 0xA5);
                }
            }

            // Verify parity against CPU plan on exact same slice!
            bm_cpu_sort *cp = NULL;
            CHECK(bm_cpu_sort_create(&d, 0u, &cp) == BM_OK);
            uint32_t *ck = (uint32_t *)malloc(kout_b);
            uint32_t *cv = vout_b ? (uint32_t *)malloc(vout_b) : NULL;
            CHECK(bm_cpu_sort_run(cp, ki_p, d.op == BM_SORT_OP_KV ? vi_p : NULL,
                                  ck, cv) == BM_OK);
            const uint32_t *ko_p = (const uint32_t *)(ko_raw + off);
            const uint32_t *vo_p = (const uint32_t *)(vo_raw + off);
            if (d.op == BM_SORT_OP_SCAN_INC || d.op == BM_SORT_OP_SCAN_EXC) {
                for (uint32_t r = 0u; r < d.batch; r++) {
                    verify_scan_row(ki_p + (size_t)r * n, ko_p + (size_t)r * n,
                                    n, BM_SORT_F32, d.op == BM_SORT_OP_SCAN_EXC);
                }
            } else {
                CHECK(memcmp(ko_p, ck, kout_b) == 0);
                if (vout_b) {
                    CHECK(memcmp(vo_p, cv, vout_b) == 0);
                }
            }
            free(ck);
            free(cv);
            bm_cpu_sort_free(cp);
            bm_gpu_sort_free(gp);
        }
    }
}

static void test_gpu_large_hetero_and_mpsgraph(id<MTLDevice> dev,
                                               id<MTLCommandQueue> q)
{
    // 1. Large 1D 1M, 4M, and 16M (GPU vs HETERO vs CPU parity, plus skewed same-top-byte!)
    const uint32_t large_ns[3] = {1048576u, 4194304u, 16777216u};
    for (int i = 0; i < 3; i++) {
        uint32_t n = large_ns[i];
        size_t bytes = (size_t)n * 4u;
        id<MTLBuffer> b_in = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gpu = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_het = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vgpu = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vhet = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        fill_dist((uint32_t *)b_in.contents, n, BM_SORT_F32,
                  (i == 1) ? DIST_SAME_TOP_BYTE : DIST_RANDOM, 0x800u + (uint32_t)i);

        // KEYS GPU vs HETERO vs AUTO + CPU check at 1M/4M
        bm_sort_desc d = {BM_SORT_OP_KEYS, BM_SORT_F32, 1u, n, 0u, 0};
        bm_gpu_sort *gp = NULL;
        CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q, &d,
                                 &gp, NULL, 0u) == BM_OK);
        double gns = 0.0;
        CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                              (__bridge void *)b_gpu, NULL, BM_SORT_GPU,
                              &gns) == BM_OK);
        CHECK(gns > 0.0);
        // Run HETERO twice to exercise calibration path too
        CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                              (__bridge void *)b_het, NULL, BM_SORT_HETERO,
                              NULL) == BM_OK);
        CHECK(memcmp(b_gpu.contents, b_het.contents, bytes) == 0);
        memset(b_het.contents, 0, bytes);
        CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                              (__bridge void *)b_het, NULL, BM_SORT_AUTO,
                              NULL) == BM_OK);
        CHECK(memcmp(b_gpu.contents, b_het.contents, bytes) == 0);
        // Verify sorted order across all elements
        const float *fg = (const float *)b_gpu.contents;
        for (uint32_t j = 1u; j < n; j++) {
            if (!(fg[j - 1u] <= fg[j])) {
                CHECK(fg[j - 1u] <= fg[j]);
                break;
            }
        }
        if (n <= 4194304u) {
            CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                                  (__bridge void *)b_het, NULL, BM_SORT_CPU,
                                  NULL) == BM_OK);
            CHECK(memcmp(b_gpu.contents, b_het.contents, bytes) == 0);
        }
        bm_gpu_sort_free(gp);

        // ARGSORT 1D HETERO vs GPU on 4M (exercising KV MSB-256 hetero!)
        if (n == 4194304u) {
            fill_dist((uint32_t *)b_in.contents, n, BM_SORT_F32, DIST_HEAVY_DUP, 0x812u);
            bm_sort_desc da = {BM_SORT_OP_ARGSORT, BM_SORT_F32, 1u, n, 0u, 1};
            CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q,
                                     &da, &gp, NULL, 0u) == BM_OK);
            CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                                  (__bridge void *)b_gpu,
                                  (__bridge void *)b_vgpu, BM_SORT_GPU,
                                  NULL) == BM_OK);
            CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                                  (__bridge void *)b_het,
                                  (__bridge void *)b_vhet, BM_SORT_HETERO,
                                  NULL) == BM_OK);
            CHECK(memcmp(b_gpu.contents, b_het.contents, bytes) == 0);
            CHECK(memcmp(b_vgpu.contents, b_vhet.contents, bytes) == 0);
            // Also indices-only (keys_out == NULL) in HETERO!
            memset(b_vhet.contents, 0, bytes);
            CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL, NULL,
                                  (__bridge void *)b_vhet, BM_SORT_HETERO,
                                  NULL) == BM_OK);
            CHECK(memcmp(b_vgpu.contents, b_vhet.contents, bytes) == 0);
            bm_gpu_sort_free(gp);
        }
    }

    // 2. Large Batched Top-K (32 x 128256, k = 1, 16, 64, 128, 256): GPU vs HETERO vs CPU
    {
        const uint32_t B = 32u, N = 128256u;
        id<MTLBuffer> b_in = [dev newBufferWithLength:(size_t)B * N * 4u options:MTLResourceStorageModeShared];
        fill_dist((uint32_t *)b_in.contents, B * N, BM_SORT_F32, DIST_HEAVY_DUP, 0x830u);
        const uint32_t ks[5] = {1u, 16u, 64u, 128u, 256u};
        for (int ki = 0; ki < 5; ki++) {
            uint32_t K = ks[ki];
            size_t ob = (size_t)B * K * 4u;
            id<MTLBuffer> b_kg = [dev newBufferWithLength:ob options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ig = [dev newBufferWithLength:ob options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kh = [dev newBufferWithLength:ob options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ih = [dev newBufferWithLength:ob options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kc = [dev newBufferWithLength:ob options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ic = [dev newBufferWithLength:ob options:MTLResourceStorageModeShared];

            bm_sort_desc d = {BM_SORT_OP_TOPK, BM_SORT_F32, B, N, K, 1};
            bm_gpu_sort *gp = NULL;
            CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q,
                                     &d, &gp, NULL, 0u) == BM_OK);
            CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                                  (__bridge void *)b_kg, (__bridge void *)b_ig,
                                  BM_SORT_GPU, NULL) == BM_OK);
            CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                                  (__bridge void *)b_kh, (__bridge void *)b_ih,
                                  BM_SORT_HETERO, NULL) == BM_OK);
            CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                                  (__bridge void *)b_kc, (__bridge void *)b_ic,
                                  BM_SORT_CPU, NULL) == BM_OK);
            CHECK(memcmp(b_kg.contents, b_kc.contents, ob) == 0);
            CHECK(memcmp(b_ig.contents, b_ic.contents, ob) == 0);
            CHECK(memcmp(b_kh.contents, b_kc.contents, ob) == 0);
            CHECK(memcmp(b_ih.contents, b_ic.contents, ob) == 0);
            bm_gpu_sort_free(gp);
        }
    }

    // 2b. Multi-wave SLC GPU scan & L2 CPU scan (n = 5,242,883 > 2M GPU wave & > 5M CPU wave!)
    {
        const uint32_t sn = 5242883u;
        const size_t sb = (size_t)sn * 4u;
        id<MTLBuffer> b_in = [dev newBufferWithLength:sb options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gpu = [dev newBufferWithLength:sb options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cpu = [dev newBufferWithLength:sb options:MTLResourceStorageModeShared];
        const bm_sort_dtype sdts[2] = {BM_SORT_U32, BM_SORT_F32};
        for (int di = 0; di < 2; di++) {
            fill_scan_inputs((uint32_t *)b_in.contents, sn, sdts[di], 0x840u + (uint32_t)di);
            for (int exc = 0; exc <= 1; exc++) {
                bm_sort_desc sd = {exc ? BM_SORT_OP_SCAN_EXC : BM_SORT_OP_SCAN_INC,
                                   sdts[di], 1u, sn, 0u, 0};
                bm_gpu_sort *gp = NULL;
                CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q,
                                         &sd, &gp, NULL, 0u) == BM_OK);
                CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                                      (__bridge void *)b_gpu, NULL, BM_SORT_GPU,
                                      NULL) == BM_OK);
                CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                                      (__bridge void *)b_cpu, NULL, BM_SORT_CPU,
                                      NULL) == BM_OK);
                if (sdts[di] == BM_SORT_U32) {
                    CHECK(memcmp(b_gpu.contents, b_cpu.contents, sb) == 0);
                }
                verify_scan_row((const uint32_t *)b_in.contents,
                                (const uint32_t *)b_gpu.contents, sn, sdts[di], exc);
                verify_scan_row((const uint32_t *)b_in.contents,
                                (const uint32_t *)b_cpu.contents, sn, sdts[di], exc);
                bm_gpu_sort_free(gp);
            }
        }
    }

    // 2c. Batched HETERO sort (batch=17, n=8192, extremes) + calibration repeat
    {
        const uint32_t B = 17u, N = 8192u;
        const size_t sb = (size_t)B * N * 4u;
        id<MTLBuffer> b_in = [dev newBufferWithLength:sb options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gpu = [dev newBufferWithLength:sb options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_het = [dev newBufferWithLength:sb options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cpu = [dev newBufferWithLength:sb options:MTLResourceStorageModeShared];
        fill_dist((uint32_t *)b_in.contents, B * N, BM_SORT_F32, DIST_EXTREMES, 0x850u);
        bm_sort_desc bd = {BM_SORT_OP_KEYS, BM_SORT_F32, B, N, 0u, 0};
        bm_gpu_sort *gp = NULL;
        CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q,
                                 &bd, &gp, NULL, 0u) == BM_OK);
        CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                              (__bridge void *)b_gpu, NULL, BM_SORT_GPU, NULL) == BM_OK);
        CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                              (__bridge void *)b_cpu, NULL, BM_SORT_CPU, NULL) == BM_OK);
        CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                              (__bridge void *)b_het, NULL, BM_SORT_HETERO, NULL) == BM_OK);
        CHECK(memcmp(b_gpu.contents, b_cpu.contents, sb) == 0);
        CHECK(memcmp(b_het.contents, b_cpu.contents, sb) == 0);
        memset(b_het.contents, 0, sb);
        CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL,
                              (__bridge void *)b_het, NULL, BM_SORT_HETERO, NULL) == BM_OK);
        CHECK(memcmp(b_het.contents, b_cpu.contents, sb) == 0);
        bm_gpu_sort_free(gp);
    }

    // 3. Direct Apple MPSGraph parity (sort, argSort, cumulativeSum, topK)
    @autoreleasepool {
        const uint32_t N = 65536u;
        id<MTLBuffer> b_in = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ours = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vours = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_apple = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vapple = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
        // Distinct random floats for unambiguous tie-free argSort/topK parity
        float *fin = (float *)b_in.contents;
        uint32_t sd = 0x8842u;
        for (uint32_t i = 0u; i < N; i++) {
            fin[i] = (float)((double)(int32_t)xorshift32(&sd) * (1000.0 / 2147483648.0));
        }

        // 3a. MPSGraph sortWithTensor
        {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *x = [g placeholderWithShape:@[@(N)] dataType:MPSDataTypeFloat32 name:@"x"];
            MPSGraphTensor *y = [g sortWithTensor:x axis:0 descending:NO name:@"s"];
            MPSGraphTensorData *ti = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_in shape:@[@(N)] dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *to = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_apple shape:@[@(N)] dataType:MPSDataTypeFloat32];
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
            [g encodeToCommandBuffer:mcb feeds:@{x:ti} targetOperations:nil resultsDictionary:@{y:to} executionDescriptor:nil];
            [mcb commit]; [mcb waitUntilCompleted];

            bm_sort_desc d = {BM_SORT_OP_KEYS, BM_SORT_F32, 1u, N, 0u, 0};
            bm_gpu_sort *gp = NULL;
            CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q, &d, &gp, NULL, 0u) == BM_OK);
            CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL, (__bridge void *)b_ours, NULL, BM_SORT_GPU, NULL) == BM_OK);
            CHECK(memcmp(b_ours.contents, b_apple.contents, (size_t)N * 4u) == 0);
            bm_gpu_sort_free(gp);
        }

        // 3b. MPSGraph argSortWithTensor
        {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *x = [g placeholderWithShape:@[@(N)] dataType:MPSDataTypeFloat32 name:@"x"];
            MPSGraphTensor *y = [g argSortWithTensor:x axis:0 descending:NO name:@"as"];
            MPSGraphTensorData *ti = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_in shape:@[@(N)] dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *to = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_vapple shape:@[@(N)] dataType:y.dataType];
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
            [g encodeToCommandBuffer:mcb feeds:@{x:ti} targetOperations:nil resultsDictionary:@{y:to} executionDescriptor:nil];
            [mcb commit]; [mcb waitUntilCompleted];

            bm_sort_desc d = {BM_SORT_OP_ARGSORT, BM_SORT_F32, 1u, N, 0u, 0};
            bm_gpu_sort *gp = NULL;
            CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q, &d, &gp, NULL, 0u) == BM_OK);
            CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL, (__bridge void *)b_ours, (__bridge void *)b_vours, BM_SORT_GPU, NULL) == BM_OK);
            const uint32_t *vo = (const uint32_t *)b_vours.contents;
            const int32_t *va = (const int32_t *)b_vapple.contents;
            for (uint32_t i = 0u; i < N; i++) {
                CHECK(va[i] >= 0 && (uint32_t)va[i] < N);
                if (fin[vo[i]] != fin[va[i]]) {
                    CHECK(fin[vo[i]] == fin[va[i]]);
                    break;
                }
            }
            bm_gpu_sort_free(gp);
        }

        // 3c. MPSGraph cumulativeSumWithTensor
        {
            fill_scan_inputs((uint32_t *)b_in.contents, N, BM_SORT_F32, 0x8843u);
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *x = [g placeholderWithShape:@[@(N)] dataType:MPSDataTypeFloat32 name:@"x"];
            MPSGraphTensor *y = [g cumulativeSumWithTensor:x axis:0 exclusive:NO reverse:NO name:@"cs"];
            MPSGraphTensorData *ti = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_in shape:@[@(N)] dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *to = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_apple shape:@[@(N)] dataType:MPSDataTypeFloat32];
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
            [g encodeToCommandBuffer:mcb feeds:@{x:ti} targetOperations:nil resultsDictionary:@{y:to} executionDescriptor:nil];
            [mcb commit]; [mcb waitUntilCompleted];

            bm_sort_desc d = {BM_SORT_OP_SCAN_INC, BM_SORT_F32, 1u, N, 0u, 0};
            bm_gpu_sort *gp = NULL;
            CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q, &d, &gp, NULL, 0u) == BM_OK);
            CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL, (__bridge void *)b_ours, NULL, BM_SORT_GPU, NULL) == BM_OK);
            const float *fo = (const float *)b_ours.contents;
            const float *fa = (const float *)b_apple.contents;
            for (uint32_t i = 0u; i < N; i++) {
                if (fabsf(fo[i] - fa[i]) > 1e-2f * (fabsf(fa[i]) + 1.0f)) {
                    CHECK(!"MPSGraph scan parity mismatch");
                    break;
                }
            }
            bm_gpu_sort_free(gp);
        }

        // 3d. MPSGraph topKWithSourceTensor (B=4, N=16384, K=64)
        {
            const uint32_t B = 4u, TN = 16384u, K = 64u;
            for (uint32_t i = 0u; i < B * TN; i++) {
                fin[i] = (float)((double)(int32_t)xorshift32(&sd) * (1000.0 / 2147483648.0));
            }
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *x = [g placeholderWithShape:@[@(B), @(TN)] dataType:MPSDataTypeFloat32 name:@"x"];
            NSArray<MPSGraphTensor *> *res = [g topKWithSourceTensor:x axis:1 k:K name:@"tk"];
            MPSGraphTensorData *ti = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_in shape:@[@(B), @(TN)] dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *tv = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_apple shape:@[@(B), @(K)] dataType:res[0].dataType];
            MPSGraphTensorData *tx = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_vapple shape:@[@(B), @(K)] dataType:res[1].dataType];
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
            [g encodeToCommandBuffer:mcb feeds:@{x:ti} targetOperations:nil resultsDictionary:@{res[0]:tv, res[1]:tx} executionDescriptor:nil];
            [mcb commit]; [mcb waitUntilCompleted];

            bm_sort_desc d = {BM_SORT_OP_TOPK, BM_SORT_F32, B, TN, K, 1};
            bm_gpu_sort *gp = NULL;
            CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q, &d, &gp, NULL, 0u) == BM_OK);
            CHECK(bm_gpu_sort_run(gp, (__bridge void *)b_in, NULL, (__bridge void *)b_ours, (__bridge void *)b_vours, BM_SORT_GPU, NULL) == BM_OK);
            CHECK(memcmp(b_ours.contents, b_apple.contents, (size_t)B * K * 4u) == 0);
            const uint32_t *vo = (const uint32_t *)b_vours.contents;
            const int32_t *va = (const int32_t *)b_vapple.contents;
            for (uint32_t b = 0u; b < B; b++) {
                const float *row = fin + (size_t)b * TN;
                for (uint32_t j = 0u; j < K; j++) {
                    uint32_t oi = vo[b * K + j];
                    int32_t ai = va[b * K + j];
                    CHECK(ai >= 0 && (uint32_t)ai < TN && row[oi] == row[ai]);
                }
            }
            bm_gpu_sort_free(gp);
        }
    }
}

static void test_gpu_private_and_bounds(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    // Test EVERY active buffer slot for KV (4 slots: ki, vi, ko, vo) + TOPK (3 slots)
    // and KEYS (2 slots): private rejection on CPU/HETERO, acceptance on GPU/AUTO!
    const uint32_t B = 4u, N = 1024u;
    const size_t bytes = (size_t)B * N * 4u;

    id<MTLBuffer> s_ki = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_vi = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_ko = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_vo = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> p_ki = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> p_vi = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> p_ko = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> p_vo = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> tiny = [dev newBufferWithLength:bytes - 4u options:MTLResourceStorageModeShared];

    fill_dist((uint32_t *)s_ki.contents, B * N, BM_SORT_U32, DIST_RANDOM, 0x900u);
    for (uint32_t i = 0u; i < B * N; i++) {
        ((uint32_t *)s_vi.contents)[i] = i;
    }

    // Blit shared -> private inputs
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:s_ki sourceOffset:0 toBuffer:p_ki destinationOffset:0 size:bytes];
        [bl copyFromBuffer:s_vi sourceOffset:0 toBuffer:p_vi destinationOffset:0 size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    bm_sort_desc d = {BM_SORT_OP_KV, BM_SORT_U32, B, N, 0u, 0};
    bm_gpu_sort *gp = NULL;
    CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q, &d, &gp, NULL, 0u) == BM_OK);

    // Every single one of the 4 active slots being private MUST fail on CPU & HETERO!
    id<MTLBuffer> slots[4][4] = {
        {p_ki, s_vi, s_ko, s_vo},
        {s_ki, p_vi, s_ko, s_vo},
        {s_ki, s_vi, p_ko, s_vo},
        {s_ki, s_vi, s_ko, p_vo},
    };
    for (int s = 0; s < 4; s++) {
        CHECK(bm_gpu_sort_run(gp, (__bridge void *)slots[s][0], (__bridge void *)slots[s][1],
                              (__bridge void *)slots[s][2], (__bridge void *)slots[s][3],
                              BM_SORT_CPU, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_sort_run(gp, (__bridge void *)slots[s][0], (__bridge void *)slots[s][1],
                              (__bridge void *)slots[s][2], (__bridge void *)slots[s][3],
                              BM_SORT_HETERO, NULL) == BM_ERR_ARG);
    }

    // Undersized buffer & misaligned offset checks
    CHECK(bm_gpu_sort_run(gp, (__bridge void *)tiny, (__bridge void *)s_vi,
                          (__bridge void *)s_ko, (__bridge void *)s_vo,
                          BM_SORT_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_sort_run(gp, (__bridge void *)s_ki, (__bridge void *)s_vi,
                          (__bridge void *)tiny, (__bridge void *)s_vo,
                          BM_SORT_GPU, NULL) == BM_ERR_ARG);
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_sort_encode(gp, (__bridge void *)cb, (__bridge void *)s_ki, 2u,
                                 (__bridge void *)s_vi, 0u, (__bridge void *)s_ko, 0u,
                                 (__bridge void *)s_vo, 0u) == BM_ERR_ARG);
    }

    // Full MTLStorageModePrivate execution on GPU and AUTO + blit readback check!
    CHECK(bm_gpu_sort_run(gp, (__bridge void *)s_ki, (__bridge void *)s_vi,
                          (__bridge void *)s_ko, (__bridge void *)s_vo,
                          BM_SORT_CPU, NULL) == BM_OK);
    CHECK(bm_gpu_sort_run(gp, (__bridge void *)p_ki, (__bridge void *)p_vi,
                          (__bridge void *)p_ko, (__bridge void *)p_vo,
                          BM_SORT_GPU, NULL) == BM_OK);

    id<MTLBuffer> rb_k = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> rb_v = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:p_ko sourceOffset:0 toBuffer:rb_k destinationOffset:0 size:bytes];
        [bl copyFromBuffer:p_vo sourceOffset:0 toBuffer:rb_v destinationOffset:0 size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    CHECK(memcmp(rb_k.contents, s_ko.contents, bytes) == 0);
    CHECK(memcmp(rb_v.contents, s_vo.contents, bytes) == 0);

    // AUTO gracefully falls back to GPU on private buffers!
    memset(rb_k.contents, 0, bytes);
    memset(rb_v.contents, 0, bytes);
    CHECK(bm_gpu_sort_run(gp, (__bridge void *)p_ki, (__bridge void *)p_vi,
                          (__bridge void *)p_ko, (__bridge void *)p_vo,
                          BM_SORT_AUTO, NULL) == BM_OK);
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:p_ko sourceOffset:0 toBuffer:rb_k destinationOffset:0 size:bytes];
        [bl copyFromBuffer:p_vo sourceOffset:0 toBuffer:rb_v destinationOffset:0 size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    CHECK(memcmp(rb_k.contents, s_ko.contents, bytes) == 0);
    CHECK(memcmp(rb_v.contents, s_vo.contents, bytes) == 0);
    bm_gpu_sort_free(gp);

    // Also test TOPK private rejection on all 3 active slots
    bm_sort_desc td = {BM_SORT_OP_TOPK, BM_SORT_F32, B, N, 16u, 1};
    CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q, &td, &gp, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_sort_run(gp, (__bridge void *)p_ki, NULL, (__bridge void *)s_ko, (__bridge void *)s_vo, BM_SORT_CPU, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_sort_run(gp, (__bridge void *)s_ki, NULL, (__bridge void *)p_ko, (__bridge void *)s_vo, BM_SORT_CPU, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_sort_run(gp, (__bridge void *)s_ki, NULL, (__bridge void *)s_ko, (__bridge void *)p_vo, BM_SORT_CPU, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_sort_run(gp, (__bridge void *)p_ki, NULL, (__bridge void *)s_ko, (__bridge void *)s_vo, BM_SORT_HETERO, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_sort_run(gp, (__bridge void *)s_ki, NULL, (__bridge void *)p_ko, (__bridge void *)s_vo, BM_SORT_HETERO, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_sort_run(gp, (__bridge void *)s_ki, NULL, (__bridge void *)s_ko, (__bridge void *)p_vo, BM_SORT_HETERO, NULL) == BM_ERR_ARG);
    bm_gpu_sort_free(gp);
}

typedef struct gpu_tsan_arg {
    bm_gpu_sort *plan;
    id<MTLDevice> dev;
    id<MTLBuffer> b_in;
    const uint32_t *ref_k;
    const uint32_t *ref_v;
    size_t bytes;
    bm_sort_mode mode;
    int bad;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *vp)
{
    gpu_tsan_arg *a = (gpu_tsan_arg *)vp;
    @autoreleasepool {
        id<MTLBuffer> b_ko = [a->dev newBufferWithLength:a->bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vo = [a->dev newBufferWithLength:a->bytes options:MTLResourceStorageModeShared];
        for (int it = 0; it < 5; it++) {
            bm_status st = bm_gpu_sort_run(a->plan, (__bridge void *)a->b_in,
                                           NULL, (__bridge void *)b_ko,
                                           (__bridge void *)b_vo, a->mode, NULL);
            if (st != BM_OK || memcmp(b_ko.contents, a->ref_k, a->bytes) != 0 ||
                memcmp(b_vo.contents, a->ref_v, a->bytes) != 0) {
                a->bad = 1;
                break;
            }
        }
    }
    return NULL;
}

static void test_gpu_concurrency_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const uint32_t B = 8u, N = 8192u;
    const size_t bytes = (size_t)B * N * 4u;
    id<MTLBuffer> b_in = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    fill_dist((uint32_t *)b_in.contents, B * N, BM_SORT_F32, DIST_HEAVY_DUP, 0x950u);

    uint32_t *ref_k = (uint32_t *)malloc(bytes);
    uint32_t *ref_v = (uint32_t *)malloc(bytes);
    for (uint32_t b = 0u; b < B; b++) {
        ref_sort_row(((const uint32_t *)b_in.contents) + (size_t)b * N, NULL,
                     ref_k + (size_t)b * N, ref_v + (size_t)b * N, N,
                     BM_SORT_F32, 1, 1);
    }

    bm_sort_desc d = {BM_SORT_OP_ARGSORT, BM_SORT_F32, B, N, 0u, 1};
    bm_gpu_sort *gp = NULL;
    CHECK(bm_gpu_sort_create((__bridge void *)dev, (__bridge void *)q, &d, &gp,
                             NULL, 0u) == BM_OK);
    CHECK(bm_gpu_sort_prepare(gp, BM_SORT_HETERO, NULL, 0u) == BM_OK);

    const bm_sort_mode modes[4] = {BM_SORT_GPU, BM_SORT_CPU, BM_SORT_HETERO,
                                   BM_SORT_AUTO};
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (int t = 0; t < 4; t++) {
        args[t] = (gpu_tsan_arg){gp, dev, b_in, ref_k, ref_v, bytes, modes[t], 0};
        CHECK(pthread_create(&th[t], NULL, gpu_tsan_worker, &args[t]) == 0);
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].bad == 0);
    }
    bm_gpu_sort_free(gp);
    free(ref_k);
    free(ref_v);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            CHECK(dev != nil);
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (dev != nil && q != nil) {
                test_gpu_parity_small_and_medium(dev, q);
                test_gpu_offsets_and_canaries(dev, q);
                test_gpu_large_hetero_and_mpsgraph(dev, q);
                test_gpu_private_and_bounds(dev, q);
                test_gpu_concurrency_tsan(dev, q);
            }
        } else {
            test_desc_validation();
            test_cpu_parity_matrix();
            test_cpu_adversarial_and_batched();
            test_cpu_concurrency_tsan();
        }
    }
    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
