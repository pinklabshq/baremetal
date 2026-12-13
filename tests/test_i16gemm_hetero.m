// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/i16gemm.h>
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

static uint32_t next_rng(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void fill_bounded(int16_t *dst, size_t n, uint32_t seed, int lo, int hi)
{
    uint32_t s = seed != 0 ? seed : 1u;
    const uint32_t span = (uint32_t)(hi - lo + 1);
    for (size_t i = 0; i < n; i++) {
        dst[i] = (int16_t)((int)(next_rng(&s) % span) + lo);
    }
}

static void fill_full(int16_t *dst, size_t n, uint32_t seed)
{
    uint32_t s = seed != 0 ? seed : 1u;
    for (size_t i = 0; i < n; i++) {
        dst[i] = (int16_t)(next_rng(&s) & 0xffffu);
    }
}

static void fill_const(int16_t *dst, size_t n, int16_t val)
{
    for (size_t i = 0; i < n; i++) {
        dst[i] = val;
    }
}

static int64_t ref_dot_i64(const int16_t *a, const int16_t *b, uint32_t n,
                           uint32_t k, uint32_t r, uint32_t c)
{
    int64_t sum = 0;
    const int16_t *ar = a + (size_t)r * k;
    const int16_t *bc = b + c;
    for (uint32_t p = 0; p < k; p++) {
        sum += (int64_t)ar[p] * (int64_t)bc[(size_t)p * n];
    }
    return sum;
}

static void ref_gemm_exact(uint32_t m, uint32_t n, uint32_t k,
                           const int16_t *a, const int16_t *b, int32_t *c32,
                           int64_t *c64)
{
    if (bm_sme_i16i32_present() && c32 != NULL &&
        (uint64_t)m * n * k >= 65536ull) {
        CHECK(bm_sme_i16gemm_i32(m, n, k, a, b, c32, 0u) == BM_OK);
        if (c64 != NULL && bm_sme_i16i64_present()) {
            CHECK(bm_sme_i16gemm_i64(m, n, k, a, b, c64, 0u) == BM_OK);
            return;
        }
        if (c64 == NULL) {
            return;
        }
    }
    if (bm_sme_i16i64_present() && c64 != NULL && c32 == NULL &&
        (uint64_t)m * n * k >= 65536ull) {
        CHECK(bm_sme_i16gemm_i64(m, n, k, a, b, c64, 0u) == BM_OK);
        return;
    }
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < n; j++) {
            const int64_t s = ref_dot_i64(a, b, n, k, i, j);
            if (c32 != NULL) {
                c32[(size_t)i * n + j] = (int32_t)(uint32_t)(uint64_t)s;
            }
            if (c64 != NULL) {
                c64[(size_t)i * n + j] = s;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Non-hardware tests: Karatsuba algebra proof across all 65,536 int16 values
// and NULL/argument boundary validation.
// ---------------------------------------------------------------------------
static void test_karatsuba_math_exhaustive(void)
{
    for (int32_t v = -32768; v <= 32767; v++) {
        const int16_t x = (int16_t)v;
        const int8_t xl = (int8_t)(uint8_t)(uint16_t)x;
        const int32_t xh = ((int32_t)x + 128) >> 8;
        const int32_t xs = xh + (int32_t)xl;
        CHECK(256 * xh + (int32_t)xl == (int32_t)x);
        CHECK(xh >= -128 && xh <= 128);
        CHECK(xl >= -128 && xl <= 127);
        CHECK(xs >= -255 && xs <= 254);
    }
    // Verify 65280*H + 256*S - 255*L identity across extreme pairs & chunks.
    const int16_t vals[9] = {-32768, -32767, -32640, -128, 0,
                             127,    128,    32766,  32767};
    for (int ia = 0; ia < 9; ia++) {
        for (int ib = 0; ib < 9; ib++) {
            const int16_t a = vals[ia], b = vals[ib];
            const int32_t al = (int8_t)(uint8_t)(uint16_t)a;
            const int32_t ah = ((int32_t)a + 128) >> 8;
            const int32_t as = ah + al;
            const int32_t bl = (int8_t)(uint8_t)(uint16_t)b;
            const int32_t bh = ((int32_t)b + 128) >> 8;
            const int32_t bs = bh + bl;
            const int32_t h = ah * bh * 256;
            const int32_t l = al * bl * 256;
            const int32_t s = as * bs * 256;
            CHECK(h >= -16777216 && h <= 16777216);
            CHECK(l >= -16777216 && l <= 16777216);
            CHECK(s >= -16777216 && s <= 16777216);
            const uint64_t uh = (uint64_t)(int64_t)h;
            const uint64_t ul = (uint64_t)(int64_t)l;
            const uint64_t us = (uint64_t)(int64_t)s;
            const uint64_t got64 =
                ((uh << 16) - (uh << 8)) + (ul - (ul << 8)) + (us << 8);
            const int64_t want64 = (int64_t)a * (int64_t)b * 256LL;
            CHECK((int64_t)got64 == want64);

            const uint32_t u32h = (uint32_t)h;
            const uint32_t u32l = (uint32_t)l;
            const uint32_t u32s = (uint32_t)s;
            const uint32_t got32 =
                ((u32h << 16) - (u32h << 8)) + (u32l - (u32l << 8)) +
                (u32s << 8);
            CHECK((int32_t)got32 == (int32_t)(uint32_t)(uint64_t)want64);
        }
    }
}

static void test_null_api_validation(void)
{
    CHECK(bm_gpu_i16gemm_create(NULL, NULL, NULL, NULL, 0) == BM_ERR_ARG);
    CHECK(bm_i16gemm_hetero_create(NULL, NULL, NULL, NULL, 0) == BM_ERR_ARG);
    bm_gpu_i16gemm_free(NULL);
    bm_i16gemm_hetero_free(NULL);
    CHECK(bm_gpu_i16gemm_prepare(NULL, 16, 16, 16, BM_I16GEMM_OUT_I32, NULL,
                                 0) == BM_ERR_ARG);
    CHECK(bm_i16gemm_hetero_prepare(NULL, 16, 16, 16, BM_I16GEMM_OUT_I32, NULL,
                                    0) == BM_ERR_ARG);
    CHECK(bm_i16gemm_hetero_last_split(NULL) == 0u);
    bm_i16gemm_hetero_set_split(NULL, 64u);
    CHECK(bm_gpu_i16gemm_encode(NULL, NULL, 16, 16, 16, NULL, 0, NULL, 0, NULL,
                                0, BM_I16GEMM_OUT_I32) == BM_ERR_ARG);
    CHECK(bm_gpu_i16gemm_run(NULL, 16, 16, 16, NULL, 0, NULL, 0, NULL, 0,
                             BM_I16GEMM_OUT_I32, NULL) == BM_ERR_ARG);
    CHECK(bm_i16gemm_hetero_run(NULL, 16, 16, 16, NULL, 0, NULL, 0, NULL, 0,
                                BM_I16GEMM_OUT_I32, NULL) == BM_ERR_ARG);
}

// ---------------------------------------------------------------------------
// Hardware tests (GPU + Whole-Machine Hetero + Apple Parity + TSan Stress)
// ---------------------------------------------------------------------------

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 0 ? bytes : 16u)
                            options:MTLResourceStorageModeShared];
}

static void verify_gpu_and_hetero(id<MTLDevice> dev, bm_gpu_i16gemm *gpu,
                                  bm_i16gemm_hetero *het, uint32_t m,
                                  uint32_t n, uint32_t k, const int16_t *a_data,
                                  const int16_t *b_data, int test_hetero)
{
    const size_t mk = (size_t)m * k;
    const size_t kn = (size_t)k * n;
    const size_t mn = (size_t)m * n;

    id<MTLBuffer> ba = alloc_shared(dev, mk * sizeof(int16_t));
    id<MTLBuffer> bb = alloc_shared(dev, kn * sizeof(int16_t));
    id<MTLBuffer> bc32 = alloc_shared(dev, mn * sizeof(int32_t));
    id<MTLBuffer> bc64 = alloc_shared(dev, mn * sizeof(int64_t));
    CHECK(ba != nil && bb != nil && bc32 != nil && bc64 != nil);
    if (!ba || !bb || !bc32 || !bc64) {
        return;
    }
    memcpy(ba.contents, a_data, mk * sizeof(int16_t));
    memcpy(bb.contents, b_data, kn * sizeof(int16_t));

    int32_t *ref32 = malloc(mn * sizeof(int32_t));
    int64_t *ref64 = malloc(mn * sizeof(int64_t));
    CHECK(ref32 != NULL && ref64 != NULL);
    ref_gemm_exact(m, n, k, a_data, b_data, ref32, ref64);

    // GPU I32
    memset(bc32.contents, 0xa5, mn * sizeof(int32_t));
    double gns = -1.0;
    CHECK(bm_gpu_i16gemm_run(gpu, m, n, k, (__bridge void *)ba, 0u,
                             (__bridge void *)bb, 0u, (__bridge void *)bc32, 0u,
                             BM_I16GEMM_OUT_I32, &gns) == BM_OK);
    CHECK(memcmp(bc32.contents, ref32, mn * sizeof(int32_t)) == 0);

    // GPU I64
    memset(bc64.contents, 0xa5, mn * sizeof(int64_t));
    gns = -1.0;
    CHECK(bm_gpu_i16gemm_run(gpu, m, n, k, (__bridge void *)ba, 0u,
                             (__bridge void *)bb, 0u, (__bridge void *)bc64, 0u,
                             BM_I16GEMM_OUT_I64, &gns) == BM_OK);
    CHECK(memcmp(bc64.contents, ref64, mn * sizeof(int64_t)) == 0);

    if (test_hetero && bm_sme_i16i32_present() && bm_sme_i16i64_present()) {
        // Hetero AUTO I32 & I64
        bm_i16gemm_hetero_set_split(het, BM_I16GEMM_HETERO_AUTO);
        memset(bc32.contents, 0xa5, mn * sizeof(int32_t));
        bm_i16gemm_hetero_call c32 = {0};
        CHECK(bm_i16gemm_hetero_run(het, m, n, k, (__bridge void *)ba, 0u,
                                    (__bridge void *)bb, 0u,
                                    (__bridge void *)bc32, 0u,
                                    BM_I16GEMM_OUT_I32, &c32) == BM_OK);
        CHECK(c32.gpu_rows + c32.cpu_rows == m);
        CHECK(memcmp(bc32.contents, ref32, mn * sizeof(int32_t)) == 0);

        memset(bc64.contents, 0xa5, mn * sizeof(int64_t));
        bm_i16gemm_hetero_call c64 = {0};
        CHECK(bm_i16gemm_hetero_run(het, m, n, k, (__bridge void *)ba, 0u,
                                    (__bridge void *)bb, 0u,
                                    (__bridge void *)bc64, 0u,
                                    BM_I16GEMM_OUT_I64, &c64) == BM_OK);
        CHECK(c64.gpu_rows + c64.cpu_rows == m);
        CHECK(memcmp(bc64.contents, ref64, mn * sizeof(int64_t)) == 0);
    }

    free(ref32);
    free(ref64);
}

static void test_bounded_tiers_and_boundaries(id<MTLDevice> dev,
                                              bm_gpu_i16gemm *gpu,
                                              bm_i16gemm_hetero *het)
{
    const struct {
        int lo, hi;
    } ranges[] = {
        {0, 0},       {-40, 40},    {-128, 127}, {-256, 255},
        {-512, 511},  {-1024, 1024}, {-2048, 2048},
    };
    // Shapes hitting 16x32, 32x32, and 64x64 tiles across chunk_k boundaries.
    const uint32_t shapes[][3] = {
        {16, 64, 65},
        {48, 48, 1025},
        {64, 64, 1024},
        {64, 64, 2049},
        {576, 576, 1025},
    };
    for (size_t ri = 0; ri < sizeof ranges / sizeof ranges[0]; ri++) {
        for (size_t si = 0; si < sizeof shapes / sizeof shapes[0]; si++) {
            // Keep runtime crisp: run 576x576x1025 on representative tiers.
            if (si == 4 && ri != 1 && ri != 2 && ri != 5 && ri != 6) {
                continue;
            }
            uint32_t m = shapes[si][0], n = shapes[si][1], k = shapes[si][2];
            int16_t *a = malloc((size_t)m * k * sizeof(int16_t));
            int16_t *b = malloc((size_t)k * n * sizeof(int16_t));
            fill_bounded(a, (size_t)m * k, 0x7701u + (uint32_t)(ri * 13 + si),
                         ranges[ri].lo, ranges[ri].hi);
            fill_bounded(b, (size_t)k * n, 0x7799u + (uint32_t)(ri * 17 + si),
                         ranges[ri].lo, ranges[ri].hi);
            verify_gpu_and_hetero(dev, gpu, het, m, n, k, a, b, 1);
            free(a);
            free(b);
        }
    }

    // Chunk-flush k boundaries: 1024, 1025, 2048, 2049, 4096, 4097 on [-128,127]
    const uint32_t k_bounds[] = {1024, 1025, 2048, 2049, 4096, 4097};
    for (size_t ki = 0; ki < sizeof k_bounds / sizeof k_bounds[0]; ki++) {
        uint32_t m = 64, n = 64, k = k_bounds[ki];
        int16_t *a = malloc((size_t)m * k * sizeof(int16_t));
        int16_t *b = malloc((size_t)k * n * sizeof(int16_t));
        fill_bounded(a, (size_t)m * k, 0x100u + (uint32_t)ki, -128, 127);
        fill_bounded(b, (size_t)k * n, 0x200u + (uint32_t)ki, -128, 127);
        verify_gpu_and_hetero(dev, gpu, het, m, n, k, a, b, 1);
        free(a);
        free(b);
    }

    // Asymmetric bounded range: A in [-2048, 2048], B in [-64, 64] (ck = 128).
    {
        uint32_t m = 96, n = 96, k = 300;
        int16_t *a = malloc((size_t)m * k * sizeof(int16_t));
        int16_t *b = malloc((size_t)k * n * sizeof(int16_t));
        fill_bounded(a, (size_t)m * k, 0x3141u, -2048, 2048);
        fill_bounded(b, (size_t)k * n, 0x2718u, -64, 64);
        verify_gpu_and_hetero(dev, gpu, het, m, n, k, a, b, 1);
        free(a);
        free(b);
    }
}

static void test_full_range_and_adversarial(id<MTLDevice> dev,
                                            bm_gpu_i16gemm *gpu,
                                            bm_i16gemm_hetero *het)
{
    // Adversarial all -32768 x -32768 across every k boundary up to k=16385.
    const uint32_t adv_ks[] = {1,   2,   3,    15,   16,   17,   255,
                               256, 257, 1024, 1025, 4097, 16385};
    for (size_t ki = 0; ki < sizeof adv_ks / sizeof adv_ks[0]; ki++) {
        uint32_t k = adv_ks[ki];
        uint32_t m = (k <= 1025) ? 64u : 33u;
        uint32_t n = (k <= 1025) ? 64u : 35u;
        int16_t *a = malloc((size_t)m * k * sizeof(int16_t));
        int16_t *b = malloc((size_t)k * n * sizeof(int16_t));
        fill_const(a, (size_t)m * k, -32768);
        fill_const(b, (size_t)k * n, -32768);

        id<MTLBuffer> ba = alloc_shared(dev, (size_t)m * k * sizeof(int16_t));
        id<MTLBuffer> bb = alloc_shared(dev, (size_t)k * n * sizeof(int16_t));
        id<MTLBuffer> bc32 = alloc_shared(dev, (size_t)m * n * sizeof(int32_t));
        id<MTLBuffer> bc64 = alloc_shared(dev, (size_t)m * n * sizeof(int64_t));
        memcpy(ba.contents, a, (size_t)m * k * sizeof(int16_t));
        memcpy(bb.contents, b, (size_t)k * n * sizeof(int16_t));

        const int64_t want64 = (int64_t)k * 1073741824LL; // k * 2^30
        const int32_t want32 = (int32_t)(uint32_t)(uint64_t)want64;

        CHECK(bm_gpu_i16gemm_run(gpu, m, n, k, (__bridge void *)ba, 0u,
                                 (__bridge void *)bb, 0u, (__bridge void *)bc32,
                                 0u, BM_I16GEMM_OUT_I32, NULL) == BM_OK);
        CHECK(bm_gpu_i16gemm_run(gpu, m, n, k, (__bridge void *)ba, 0u,
                                 (__bridge void *)bb, 0u, (__bridge void *)bc64,
                                 0u, BM_I16GEMM_OUT_I64, NULL) == BM_OK);
        const int32_t *g32 = bc32.contents;
        const int64_t *g64 = bc64.contents;
        uint64_t bad = 0;
        for (size_t i = 0; i < (size_t)m * n; i++) {
            bad += (g32[i] != want32) + (g64[i] != want64);
        }
        CHECK(bad == 0);

        if (bm_sme_i16i32_present() && bm_sme_i16i64_present()) {
            bm_i16gemm_hetero_set_split(het, m / 2u);
            memset(bc32.contents, 0, (size_t)m * n * sizeof(int32_t));
            memset(bc64.contents, 0, (size_t)m * n * sizeof(int64_t));
            CHECK(bm_i16gemm_hetero_run(het, m, n, k, (__bridge void *)ba, 0u,
                                        (__bridge void *)bb, 0u,
                                        (__bridge void *)bc32, 0u,
                                        BM_I16GEMM_OUT_I32, NULL) == BM_OK);
            CHECK(bm_i16gemm_hetero_run(het, m, n, k, (__bridge void *)ba, 0u,
                                        (__bridge void *)bb, 0u,
                                        (__bridge void *)bc64, 0u,
                                        BM_I16GEMM_OUT_I64, NULL) == BM_OK);
            for (size_t i = 0; i < (size_t)m * n; i++) {
                bad += (g32[i] != want32) + (g64[i] != want64);
            }
            CHECK(bad == 0);
            bm_i16gemm_hetero_set_split(het, BM_I16GEMM_HETERO_AUTO);
        }
        free(a);
        free(b);
    }

    // Adversarial all -32768 on 64x64 tile (576x576x257, 81 blocks >= 80).
    {
        uint32_t m = 576, n = 576, k = 257;
        id<MTLBuffer> ba = alloc_shared(dev, (size_t)m * k * sizeof(int16_t));
        id<MTLBuffer> bb = alloc_shared(dev, (size_t)k * n * sizeof(int16_t));
        id<MTLBuffer> bc32 = alloc_shared(dev, (size_t)m * n * sizeof(int32_t));
        id<MTLBuffer> bc64 = alloc_shared(dev, (size_t)m * n * sizeof(int64_t));
        fill_const(ba.contents, (size_t)m * k, -32768);
        fill_const(bb.contents, (size_t)k * n, -32768);
        const int64_t want64 = (int64_t)k * 1073741824LL;
        const int32_t want32 = (int32_t)(uint32_t)(uint64_t)want64;
        CHECK(bm_gpu_i16gemm_run(gpu, m, n, k, (__bridge void *)ba, 0u,
                                 (__bridge void *)bb, 0u, (__bridge void *)bc32,
                                 0u, BM_I16GEMM_OUT_I32, NULL) == BM_OK);
        CHECK(bm_gpu_i16gemm_run(gpu, m, n, k, (__bridge void *)ba, 0u,
                                 (__bridge void *)bb, 0u, (__bridge void *)bc64,
                                 0u, BM_I16GEMM_OUT_I64, NULL) == BM_OK);
        const int32_t *g32 = bc32.contents;
        const int64_t *g64 = bc64.contents;
        uint64_t bad = 0;
        for (size_t i = 0; i < (size_t)m * n; i++) {
            bad += (g32[i] != want32) + (g64[i] != want64);
        }
        CHECK(bad == 0);
    }
}

static void test_sparse_outlier_traps(id<MTLDevice> dev, bm_gpu_i16gemm *gpu,
                                      bm_i16gemm_hetero *het)
{
    // Trap 1: 256x256x256 (32x32 tile) all 1s except A[255,255] = B[255,255] = -32768
    // Trap 2: 576x576x256 (64x64 tile) all 1s except A[575,255] = B[255,575] = -32768
    // Trap 3: 256x256x256 all 1s except A[0,0] = 2049, B[0,0] = 2049 (half boundary!)
    // Trap 4: 256x256x256 all 1s except A[255,255] = 1025, B[255,255] = 1024 (16*prod > 2^24!)
    const struct {
        uint32_t m, n, k;
        uint32_t ar, ac, br, bc;
        int16_t av, bv;
    } traps[] = {
        {256, 256, 256, 255, 255, 255, 255, -32768, -32768},
        {576, 576, 256, 575, 255, 255, 575, -32768, -32768},
        {256, 256, 256, 0, 0, 0, 0, 2049, 2049},
        {256, 256, 256, 255, 255, 255, 255, 1025, 1024},
        {577, 577, 259, 576, 258, 258, 576, -32768, 32767},
    };
    for (size_t ti = 0; ti < sizeof traps / sizeof traps[0]; ti++) {
        uint32_t m = traps[ti].m, n = traps[ti].n, k = traps[ti].k;
        int16_t *a = malloc((size_t)m * k * sizeof(int16_t));
        int16_t *b = malloc((size_t)k * n * sizeof(int16_t));
        fill_const(a, (size_t)m * k, 1);
        fill_const(b, (size_t)k * n, 1);
        a[(size_t)traps[ti].ar * k + traps[ti].ac] = traps[ti].av;
        b[(size_t)traps[ti].br * n + traps[ti].bc] = traps[ti].bv;
        verify_gpu_and_hetero(dev, gpu, het, m, n, k, a, b, 1);
        free(a);
        free(b);
    }
}

static void test_odd_prime_and_one_wide(id<MTLDevice> dev, bm_gpu_i16gemm *gpu,
                                        bm_i16gemm_hetero *het)
{
    const uint32_t shapes[][3] = {
        {1, 1, 1},       {1, 4096, 4096}, {4096, 1, 4096}, {4096, 4096, 1},
        {1, 33, 129},    {33, 1, 129},    {16, 4096, 129}, {17, 33, 65},
        {63, 65, 129},   {576, 576, 1025}, {577, 577, 1025}, {1025, 1027, 1031},
    };
    for (size_t si = 0; si < sizeof shapes / sizeof shapes[0]; si++) {
        uint32_t m = shapes[si][0], n = shapes[si][1], k = shapes[si][2];
        int16_t *a = malloc((size_t)m * k * sizeof(int16_t));
        int16_t *b = malloc((size_t)k * n * sizeof(int16_t));
        // Test full-range on every shape
        fill_full(a, (size_t)m * k, 0x9001u + (uint32_t)si);
        fill_full(b, (size_t)k * n, 0x9077u + (uint32_t)si);
        verify_gpu_and_hetero(dev, gpu, het, m, n, k, a, b, 1);
        // Also test bounded [-40, 40] on representative odd/prime shapes
        if (si >= 6) {
            fill_bounded(a, (size_t)m * k, 0xa001u + (uint32_t)si, -40, 40);
            fill_bounded(b, (size_t)k * n, 0xa077u + (uint32_t)si, -40, 40);
            verify_gpu_and_hetero(dev, gpu, het, m, n, k, a, b, 1);
        }
        free(a);
        free(b);
    }
}

static void test_offsets_canaries_zero_and_private(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q,
                                                   bm_gpu_i16gemm *gpu,
                                                   bm_i16gemm_hetero *het)
{
    // 1. Non-zero byte offsets (both aligned and 2-byte/4-byte/8-byte unaligned)
    //    with canary guard bytes around A, B, and C.
    const size_t offsets[][3] = {
        {64, 128, 256}, // 16-byte aligned
        {2, 6, 4},      // minimal alignment for I32 (I64 uses c_off = 8)
        {18, 34, 24},   // odd non-16B offsets valid for both I32 & I64
    };
    const uint32_t m = 67, n = 71, k = 73;
    const size_t mk = (size_t)m * k, kn = (size_t)k * n, mn = (size_t)m * n;
    int16_t *a_ref = malloc(mk * sizeof(int16_t));
    int16_t *b_ref = malloc(kn * sizeof(int16_t));
    int32_t *c32_ref = malloc(mn * sizeof(int32_t));
    int64_t *c64_ref = malloc(mn * sizeof(int64_t));
    fill_full(a_ref, mk, 0x5511u);
    fill_full(b_ref, kn, 0x5522u);
    ref_gemm_exact(m, n, k, a_ref, b_ref, c32_ref, c64_ref);

    for (size_t oi = 0; oi < 3; oi++) {
        const size_t ao = offsets[oi][0];
        const size_t bo = offsets[oi][1];
        const size_t co32 = offsets[oi][2];
        const size_t co64 = (co32 & 7u) == 0u ? co32 : co32 + 4u;
        const size_t pad = 256u;

        id<MTLBuffer> ba = alloc_shared(dev, ao + mk * 2u + pad);
        id<MTLBuffer> bb = alloc_shared(dev, bo + kn * 2u + pad);
        id<MTLBuffer> bc32 = alloc_shared(dev, co32 + mn * 4u + pad);
        id<MTLBuffer> bc64 = alloc_shared(dev, co64 + mn * 8u + pad);
        memset(ba.contents, 0x5a, ba.length);
        memset(bb.contents, 0x5a, bb.length);
        memset(bc32.contents, 0x5a, bc32.length);
        memset(bc64.contents, 0x5a, bc64.length);
        memcpy((uint8_t *)ba.contents + ao, a_ref, mk * 2u);
        memcpy((uint8_t *)bb.contents + bo, b_ref, kn * 2u);

        CHECK(bm_gpu_i16gemm_run(gpu, m, n, k, (__bridge void *)ba, ao,
                                 (__bridge void *)bb, bo, (__bridge void *)bc32,
                                 co32, BM_I16GEMM_OUT_I32, NULL) == BM_OK);
        CHECK(bm_gpu_i16gemm_run(gpu, m, n, k, (__bridge void *)ba, ao,
                                 (__bridge void *)bb, bo, (__bridge void *)bc64,
                                 co64, BM_I16GEMM_OUT_I64, NULL) == BM_OK);
        CHECK(memcmp((uint8_t *)bc32.contents + co32, c32_ref, mn * 4u) == 0);
        CHECK(memcmp((uint8_t *)bc64.contents + co64, c64_ref, mn * 8u) == 0);
        // Check leading and trailing canary bytes
        const uint8_t *p32 = bc32.contents;
        const uint8_t *p64 = bc64.contents;
        for (size_t i = 0; i < co32; i++) CHECK(p32[i] == 0x5a);
        for (size_t i = co32 + mn * 4u; i < bc32.length; i++) CHECK(p32[i] == 0x5a);
        for (size_t i = 0; i < co64; i++) CHECK(p64[i] == 0x5a);
        for (size_t i = co64 + mn * 8u; i < bc64.length; i++) CHECK(p64[i] == 0x5a);

        // Hetero with same non-zero offsets & split
        if (bm_sme_i16i32_present() && bm_sme_i16i64_present()) {
            memset(bc32.contents, 0x5a, bc32.length);
            memset(bc64.contents, 0x5a, bc64.length);
            bm_i16gemm_hetero_set_split(het, 32u);
            CHECK(bm_i16gemm_hetero_run(het, m, n, k, (__bridge void *)ba, ao,
                                        (__bridge void *)bb, bo,
                                        (__bridge void *)bc32, co32,
                                        BM_I16GEMM_OUT_I32, NULL) == BM_OK);
            CHECK(bm_i16gemm_hetero_run(het, m, n, k, (__bridge void *)ba, ao,
                                        (__bridge void *)bb, bo,
                                        (__bridge void *)bc64, co64,
                                        BM_I16GEMM_OUT_I64, NULL) == BM_OK);
            CHECK(memcmp((uint8_t *)bc32.contents + co32, c32_ref, mn * 4u) == 0);
            CHECK(memcmp((uint8_t *)bc64.contents + co64, c64_ref, mn * 8u) == 0);
            for (size_t i = 0; i < co32; i++) CHECK(p32[i] == 0x5a);
            for (size_t i = co32 + mn * 4u; i < bc32.length; i++) CHECK(p32[i] == 0x5a);
            for (size_t i = 0; i < co64; i++) CHECK(p64[i] == 0x5a);
            for (size_t i = co64 + mn * 8u; i < bc64.length; i++) CHECK(p64[i] == 0x5a);
            bm_i16gemm_hetero_set_split(het, BM_I16GEMM_HETERO_AUTO);
        }
    }

    // 2. k == 0 zero-fill and m == 0 / n == 0 no-op
    {
        id<MTLBuffer> ba = alloc_shared(dev, 4096);
        id<MTLBuffer> bb = alloc_shared(dev, 4096);
        id<MTLBuffer> bc = alloc_shared(dev, 4096);
        memset(bc.contents, 0x77, 4096);
        CHECK(bm_gpu_i16gemm_run(gpu, 0, 16, 16, (__bridge void *)ba, 0,
                                 (__bridge void *)bb, 0, (__bridge void *)bc, 0,
                                 BM_I16GEMM_OUT_I32, NULL) == BM_OK);
        CHECK(bm_gpu_i16gemm_run(gpu, 16, 0, 16, (__bridge void *)ba, 0,
                                 (__bridge void *)bb, 0, (__bridge void *)bc, 0,
                                 BM_I16GEMM_OUT_I64, NULL) == BM_OK);
        CHECK(((const uint8_t *)bc.contents)[0] == 0x77);
        CHECK(bm_i16gemm_hetero_run(het, 0, 16, 16, (__bridge void *)ba, 0,
                                    (__bridge void *)bb, 0, (__bridge void *)bc,
                                    0, BM_I16GEMM_OUT_I32, NULL) == BM_OK);
        CHECK(((const uint8_t *)bc.contents)[0] == 0x77);

        // k == 0 zeros C[16, 16] at offset 64 while preserving surrounding 0x77
        CHECK(bm_gpu_i16gemm_run(gpu, 16, 16, 0, NULL, 0, NULL, 0,
                                 (__bridge void *)bc, 64, BM_I16GEMM_OUT_I32,
                                 NULL) == BM_OK);
        const uint8_t *p = bc.contents;
        for (size_t i = 0; i < 64; i++) CHECK(p[i] == 0x77);
        for (size_t i = 64; i < 64 + 16 * 16 * 4; i++) CHECK(p[i] == 0);
        for (size_t i = 64 + 16 * 16 * 4; i < 4096; i++) CHECK(p[i] == 0x77);

        memset(bc.contents, 0x77, 4096);
        CHECK(bm_i16gemm_hetero_run(het, 16, 16, 0, NULL, 0, NULL, 0,
                                    (__bridge void *)bc, 64, BM_I16GEMM_OUT_I64,
                                    NULL) == BM_OK);
        for (size_t i = 0; i < 64; i++) CHECK(p[i] == 0x77);
        for (size_t i = 64; i < 64 + 16 * 16 * 8; i++) CHECK(p[i] == 0);
        for (size_t i = 64 + 16 * 16 * 8; i < 4096; i++) CHECK(p[i] == 0x77);
    }

    // 3. MTLStorageModePrivate: accepted by bm_gpu_i16gemm, rejected by hetero
    //    across ALL operands (A, B, C), ALL splits (0, m/2, m), and <16 KiB!
    {
        const uint32_t pm = 32, pn = 32, pk = 32; // 2 KiB (< 16 KiB quirk!)
        id<MTLBuffer> sa = alloc_shared(dev, pm * pk * 2u);
        id<MTLBuffer> sb = alloc_shared(dev, pk * pn * 2u);
        id<MTLBuffer> sc32 = alloc_shared(dev, pm * pn * 4u);
        id<MTLBuffer> sc64 = alloc_shared(dev, pm * pn * 8u);
        id<MTLBuffer> pa = [dev newBufferWithLength:pm * pk * 2u
                                            options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pb = [dev newBufferWithLength:pk * pn * 2u
                                            options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pc32 = [dev newBufferWithLength:pm * pn * 4u
                                              options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pc64 = [dev newBufferWithLength:pm * pn * 8u
                                              options:MTLResourceStorageModePrivate];
        fill_full(sa.contents, pm * pk, 0x77aa);
        fill_full(sb.contents, pk * pn, 0x77bb);

        // Copy A, B to private, run GPU on private A, B, C, blit back to verify!
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:sa sourceOffset:0 toBuffer:pa destinationOffset:0 size:pm * pk * 2u];
        [bl copyFromBuffer:sb sourceOffset:0 toBuffer:pb destinationOffset:0 size:pk * pn * 2u];
        [bl endEncoding];
        CHECK(bm_gpu_i16gemm_encode(gpu, (__bridge void *)cb, pm, pn, pk,
                                    (__bridge void *)pa, 0, (__bridge void *)pb,
                                    0, (__bridge void *)pc32, 0,
                                    BM_I16GEMM_OUT_I32) == BM_OK);
        CHECK(bm_gpu_i16gemm_encode(gpu, (__bridge void *)cb, pm, pn, pk,
                                    (__bridge void *)pa, 0, (__bridge void *)pb,
                                    0, (__bridge void *)pc64, 0,
                                    BM_I16GEMM_OUT_I64) == BM_OK);
        id<MTLBlitCommandEncoder> bl2 = [cb blitCommandEncoder];
        [bl2 copyFromBuffer:pc32 sourceOffset:0 toBuffer:sc32 destinationOffset:0 size:pm * pn * 4u];
        [bl2 copyFromBuffer:pc64 sourceOffset:0 toBuffer:sc64 destinationOffset:0 size:pm * pn * 8u];
        [bl2 endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);

        int32_t r32[32 * 32];
        int64_t r64[32 * 32];
        ref_gemm_exact(pm, pn, pk, sa.contents, sb.contents, r32, r64);
        CHECK(memcmp(sc32.contents, r32, sizeof r32) == 0);
        CHECK(memcmp(sc64.contents, r64, sizeof r64) == 0);

        // Hetero MUST reject private on A, B, or C for EVERY split (0, 16, 32)
        const uint32_t splits[3] = {0u, 16u, 32u};
        for (int sp = 0; sp < 3; sp++) {
            bm_i16gemm_hetero_set_split(het, splits[sp]);
            CHECK(bm_i16gemm_hetero_run(het, pm, pn, pk, (__bridge void *)pa, 0,
                                        (__bridge void *)sb, 0,
                                        (__bridge void *)sc32, 0,
                                        BM_I16GEMM_OUT_I32, NULL) == BM_ERR_ARG);
            CHECK(bm_i16gemm_hetero_run(het, pm, pn, pk, (__bridge void *)sa, 0,
                                        (__bridge void *)pb, 0,
                                        (__bridge void *)sc32, 0,
                                        BM_I16GEMM_OUT_I32, NULL) == BM_ERR_ARG);
            CHECK(bm_i16gemm_hetero_run(het, pm, pn, pk, (__bridge void *)sa, 0,
                                        (__bridge void *)sb, 0,
                                        (__bridge void *)pc32, 0,
                                        BM_I16GEMM_OUT_I32, NULL) == BM_ERR_ARG);
            CHECK(bm_i16gemm_hetero_run(het, pm, pn, pk, (__bridge void *)sa, 0,
                                        (__bridge void *)sb, 0,
                                        (__bridge void *)pc64, 0,
                                        BM_I16GEMM_OUT_I64, NULL) == BM_ERR_ARG);
        }
        // Also reject private on k == 0 and m == 0!
        CHECK(bm_i16gemm_hetero_run(het, pm, pn, 0, (__bridge void *)pa, 0,
                                    (__bridge void *)sb, 0,
                                    (__bridge void *)sc32, 0,
                                    BM_I16GEMM_OUT_I32, NULL) == BM_ERR_ARG);
        CHECK(bm_i16gemm_hetero_run(het, 0, pn, pk, (__bridge void *)pa, 0,
                                    (__bridge void *)sb, 0,
                                    (__bridge void *)sc32, 0,
                                    BM_I16GEMM_OUT_I32, NULL) == BM_ERR_ARG);
        bm_i16gemm_hetero_set_split(het, BM_I16GEMM_HETERO_AUTO);
    }

    // 4. Exhaustive invalid arguments: misaligned, undersized, overflow, bad mode
    {
        id<MTLBuffer> sa = alloc_shared(dev, 4096);
        id<MTLBuffer> sb = alloc_shared(dev, 4096);
        id<MTLBuffer> sc = alloc_shared(dev, 4096);
        CHECK(bm_gpu_i16gemm_run(gpu, 16, 16, 16, (__bridge void *)sa, 1,
                                 (__bridge void *)sb, 0, (__bridge void *)sc, 0,
                                 BM_I16GEMM_OUT_I32, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_i16gemm_run(gpu, 16, 16, 16, (__bridge void *)sa, 0,
                                 (__bridge void *)sb, 3, (__bridge void *)sc, 0,
                                 BM_I16GEMM_OUT_I32, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_i16gemm_run(gpu, 16, 16, 16, (__bridge void *)sa, 0,
                                 (__bridge void *)sb, 0, (__bridge void *)sc, 2,
                                 BM_I16GEMM_OUT_I32, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_i16gemm_run(gpu, 16, 16, 16, (__bridge void *)sa, 0,
                                 (__bridge void *)sb, 0, (__bridge void *)sc, 4,
                                 BM_I16GEMM_OUT_I64, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_i16gemm_run(gpu, 16, 16, 16, (__bridge void *)sa, 0,
                                 (__bridge void *)sb, 0, (__bridge void *)sc, 0,
                                 (bm_i16gemm_out_mode)7, NULL) == BM_ERR_ARG);
        // Undersized C buffer
        CHECK(bm_gpu_i16gemm_run(gpu, 64, 64, 16, (__bridge void *)sa, 0,
                                 (__bridge void *)sb, 0, (__bridge void *)sc, 0,
                                 BM_I16GEMM_OUT_I32, NULL) == BM_ERR_ARG);
        // Overflow: m * n * 8 > UINT64_MAX
        CHECK(bm_gpu_i16gemm_run(gpu, 0x80000000u, 0x80000000u, 1,
                                 (__bridge void *)sa, 0, (__bridge void *)sb, 0,
                                 (__bridge void *)sc, 0, BM_I16GEMM_OUT_I64,
                                 NULL) == BM_ERR_RANGE);
        CHECK(bm_gpu_i16gemm_run(gpu, UINT32_MAX, 1, 1, (__bridge void *)sa, 0,
                                 (__bridge void *)sb, 0, (__bridge void *)sc, 0,
                                 BM_I16GEMM_OUT_I32, NULL) == BM_ERR_RANGE);
        // Hetero invalid mode, misaligned, overflow, gpu_rows > m
        CHECK(bm_i16gemm_hetero_run(het, 16, 16, 16, (__bridge void *)sa, 0,
                                    (__bridge void *)sb, 0, (__bridge void *)sc,
                                    0, (bm_i16gemm_out_mode)3,
                                    NULL) == BM_ERR_ARG);
        CHECK(bm_i16gemm_hetero_run(het, 16, 16, 16, (__bridge void *)sa, 0,
                                    (__bridge void *)sb, 0, (__bridge void *)sc,
                                    4, BM_I16GEMM_OUT_I64,
                                    NULL) == BM_ERR_ARG);
        CHECK(bm_i16gemm_hetero_run(het, 0x80000000u, 0x80000000u, 1,
                                    (__bridge void *)sa, 0, (__bridge void *)sb,
                                    0, (__bridge void *)sc, 0,
                                    BM_I16GEMM_OUT_I64, NULL) == BM_ERR_RANGE);
        bm_i16gemm_hetero_set_split(het, 17u);
        CHECK(bm_i16gemm_hetero_run(het, 16, 16, 16, (__bridge void *)sa, 0,
                                    (__bridge void *)sb, 0, (__bridge void *)sc,
                                    0, BM_I16GEMM_OUT_I32,
                                    NULL) == BM_ERR_ARG);
        bm_i16gemm_hetero_set_split(het, BM_I16GEMM_HETERO_AUTO);
    }

    // 5. Back-to-back multi-encode into ONE MTLCommandBuffer
    {
        id<MTLBuffer> ba = alloc_shared(dev, mk * 2u);
        id<MTLBuffer> bb = alloc_shared(dev, kn * 2u);
        id<MTLBuffer> bc32a = alloc_shared(dev, mn * 4u);
        id<MTLBuffer> bc64a = alloc_shared(dev, mn * 8u);
        id<MTLBuffer> ba_b = alloc_shared(dev, mk * 2u);
        id<MTLBuffer> bb_b = alloc_shared(dev, kn * 2u);
        id<MTLBuffer> bc32b = alloc_shared(dev, mn * 4u);
        id<MTLBuffer> bc64b = alloc_shared(dev, mn * 8u);
        memcpy(ba.contents, a_ref, mk * 2u);
        memcpy(bb.contents, b_ref, kn * 2u);
        fill_bounded(ba_b.contents, mk, 0x1234u, -40, 40);
        fill_bounded(bb_b.contents, kn, 0x5678u, -40, 40);
        int32_t *rb32 = malloc(mn * 4u);
        int64_t *rb64 = malloc(mn * 8u);
        ref_gemm_exact(m, n, k, ba_b.contents, bb_b.contents, rb32, rb64);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_i16gemm_encode(gpu, (__bridge void *)cb, m, n, k,
                                    (__bridge void *)ba, 0, (__bridge void *)bb,
                                    0, (__bridge void *)bc32a, 0,
                                    BM_I16GEMM_OUT_I32) == BM_OK);
        CHECK(bm_gpu_i16gemm_encode(gpu, (__bridge void *)cb, m, n, k,
                                    (__bridge void *)ba_b, 0,
                                    (__bridge void *)bb_b, 0,
                                    (__bridge void *)bc32b, 0,
                                    BM_I16GEMM_OUT_I32) == BM_OK);
        CHECK(bm_gpu_i16gemm_encode(gpu, (__bridge void *)cb, m, n, k,
                                    (__bridge void *)ba, 0, (__bridge void *)bb,
                                    0, (__bridge void *)bc64a, 0,
                                    BM_I16GEMM_OUT_I64) == BM_OK);
        CHECK(bm_gpu_i16gemm_encode(gpu, (__bridge void *)cb, m, n, k,
                                    (__bridge void *)ba_b, 0,
                                    (__bridge void *)bb_b, 0,
                                    (__bridge void *)bc64b, 0,
                                    BM_I16GEMM_OUT_I64) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
        CHECK(memcmp(bc32a.contents, c32_ref, mn * 4u) == 0);
        CHECK(memcmp(bc64a.contents, c64_ref, mn * 8u) == 0);
        CHECK(memcmp(bc32b.contents, rb32, mn * 4u) == 0);
        CHECK(memcmp(bc64b.contents, rb64, mn * 8u) == 0);
        free(rb32);
        free(rb64);
    }

    free(a_ref);
    free(b_ref);
    free(c32_ref);
    free(c64_ref);
}

static void test_three_split_2048_and_regime_snap(id<MTLDevice> dev,
                                                  bm_i16gemm_hetero *het)
{
    if (!bm_sme_i16i32_present() || !bm_sme_i16i64_present()) {
        return;
    }
    // 1. Full 2048^3 (4,194,304 elements) 3-split invariance (0, 1024, 2048, 777)
    //    for both I32 (bounded & full-range) and I64 (full-range).
    const uint32_t S = 2048u;
    const size_t elems = (size_t)S * S;
    id<MTLBuffer> ba = alloc_shared(dev, elems * sizeof(int16_t));
    id<MTLBuffer> bb = alloc_shared(dev, elems * sizeof(int16_t));
    id<MTLBuffer> bc32 = alloc_shared(dev, elems * sizeof(int32_t));
    id<MTLBuffer> bc64 = alloc_shared(dev, elems * sizeof(int64_t));
    int32_t *ref32 = malloc(elems * sizeof(int32_t));
    int64_t *ref64 = malloc(elems * sizeof(int64_t));
    CHECK(ba && bb && bc32 && bc64 && ref32 && ref64);

    // Full-range [-32768, 32767] 2048^3
    fill_full(ba.contents, elems, 0x2048a1u);
    fill_full(bb.contents, elems, 0x2048b2u);
    CHECK(bm_sme_i16gemm_i32(S, S, S, ba.contents, bb.contents, ref32, 0u) == BM_OK);
    CHECK(bm_sme_i16gemm_i64(S, S, S, ba.contents, bb.contents, ref64, 0u) == BM_OK);

    const uint32_t splits[4] = {0u, S / 2u, S, 777u};
    for (int sp = 0; sp < 4; sp++) {
        bm_i16gemm_hetero_set_split(het, splits[sp]);
        memset(bc32.contents, 0, elems * sizeof(int32_t));
        memset(bc64.contents, 0, elems * sizeof(int64_t));
        CHECK(bm_i16gemm_hetero_run(het, S, S, S, (__bridge void *)ba, 0,
                                    (__bridge void *)bb, 0,
                                    (__bridge void *)bc32, 0,
                                    BM_I16GEMM_OUT_I32, NULL) == BM_OK);
        CHECK(bm_i16gemm_hetero_run(het, S, S, S, (__bridge void *)ba, 0,
                                    (__bridge void *)bb, 0,
                                    (__bridge void *)bc64, 0,
                                    BM_I16GEMM_OUT_I64, NULL) == BM_OK);
        CHECK(memcmp(bc32.contents, ref32, elems * sizeof(int32_t)) == 0);
        CHECK(memcmp(bc64.contents, ref64, elems * sizeof(int64_t)) == 0);
    }

    // Bounded [-40, 40] 2048^3 (3 splits)
    fill_bounded(ba.contents, elems, 0x2048c3u, -40, 40);
    fill_bounded(bb.contents, elems, 0x2048d4u, -40, 40);
    CHECK(bm_sme_i16gemm_i32(S, S, S, ba.contents, bb.contents, ref32, 0u) == BM_OK);
    CHECK(bm_sme_i16gemm_i64(S, S, S, ba.contents, bb.contents, ref64, 0u) == BM_OK);
    for (int sp = 0; sp < 3; sp++) {
        bm_i16gemm_hetero_set_split(het, splits[sp]);
        memset(bc32.contents, 0, elems * sizeof(int32_t));
        memset(bc64.contents, 0, elems * sizeof(int64_t));
        CHECK(bm_i16gemm_hetero_run(het, S, S, S, (__bridge void *)ba, 0,
                                    (__bridge void *)bb, 0,
                                    (__bridge void *)bc32, 0,
                                    BM_I16GEMM_OUT_I32, NULL) == BM_OK);
        CHECK(bm_i16gemm_hetero_run(het, S, S, S, (__bridge void *)ba, 0,
                                    (__bridge void *)bb, 0,
                                    (__bridge void *)bc64, 0,
                                    BM_I16GEMM_OUT_I64, NULL) == BM_OK);
        CHECK(memcmp(bc32.contents, ref32, elems * sizeof(int32_t)) == 0);
        CHECK(memcmp(bc64.contents, ref64, elems * sizeof(int64_t)) == 0);
    }

    // 2. Regime-switch fast-snap check on auto mode (bounded -> full -> bounded)
    bm_i16gemm_hetero_set_split(het, BM_I16GEMM_HETERO_AUTO);
    bm_i16gemm_hetero_call call = {0};
    for (int i = 0; i < 3; i++) {
        CHECK(bm_i16gemm_hetero_run(het, S, S, S, (__bridge void *)ba, 0,
                                    (__bridge void *)bb, 0,
                                    (__bridge void *)bc32, 0,
                                    BM_I16GEMM_OUT_I32, &call) == BM_OK);
    }
    const uint32_t bounded_split = bm_i16gemm_hetero_last_split(het);
    fill_full(ba.contents, elems, 0x2048a1u);
    fill_full(bb.contents, elems, 0x2048b2u);
    for (int i = 0; i < 3; i++) {
        CHECK(bm_i16gemm_hetero_run(het, S, S, S, (__bridge void *)ba, 0,
                                    (__bridge void *)bb, 0,
                                    (__bridge void *)bc32, 0,
                                    BM_I16GEMM_OUT_I32, &call) == BM_OK);
    }
    const uint32_t full_split = bm_i16gemm_hetero_last_split(het);
#if defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
    CHECK(bounded_split >= full_split);
#else
    CHECK(bounded_split > full_split);
#endif
#else
    CHECK(bounded_split > full_split);
#endif
    CHECK(bm_sme_i16gemm_i32(S, S, S, ba.contents, bb.contents, ref32, 0u) == BM_OK);
    CHECK(memcmp(bc32.contents, ref32, elems * sizeof(int32_t)) == 0);

    free(ref32);
    free(ref64);
}

static void test_apple_parity(id<MTLDevice> dev, id<MTLCommandQueue> q,
                              bm_gpu_i16gemm *gpu, bm_i16gemm_hetero *het)
{
    const uint32_t shapes[2][3] = {{256, 256, 256}, {577, 577, 257}};
    for (int si = 0; si < 2; si++) {
        const uint32_t m = shapes[si][0], n = shapes[si][1], k = shapes[si][2];
        const size_t mk = (size_t)m * k, kn = (size_t)k * n, mn = (size_t)m * n;
        id<MTLBuffer> ba = alloc_shared(dev, mk * sizeof(int16_t));
        id<MTLBuffer> bb = alloc_shared(dev, kn * sizeof(int16_t));
        id<MTLBuffer> bc32 = alloc_shared(dev, mn * sizeof(int32_t));
        id<MTLBuffer> bg32 = alloc_shared(dev, mn * sizeof(int32_t));
        id<MTLBuffer> bc64 = alloc_shared(dev, mn * sizeof(int64_t));

        // 1. Bounded I32 parity vs MPSGraph (cast i16->f32 -> matmul -> cast i32)
        fill_bounded(ba.contents, mk, 0xa991u + (uint32_t)si, -120, 120);
        fill_bounded(bb.contents, kn, 0xa992u + (uint32_t)si, -120, 120);
        @autoreleasepool {
            MPSGraph *g = [[MPSGraph alloc] init];
            NSArray<NSNumber *> *sa = @[ @(m), @(k) ];
            NSArray<NSNumber *> *sb = @[ @(k), @(n) ];
            NSArray<NSNumber *> *sc = @[ @(m), @(n) ];
            MPSGraphTensor *ta = [g placeholderWithShape:sa
                                                dataType:MPSDataTypeInt16
                                                    name:@"A"];
            MPSGraphTensor *tb = [g placeholderWithShape:sb
                                                dataType:MPSDataTypeInt16
                                                    name:@"B"];
            MPSGraphTensor *tcf = [g
                matrixMultiplicationWithPrimaryTensor:
                    [g castTensor:ta toType:MPSDataTypeFloat32 name:@"Af"]
                                      secondaryTensor:
                                          [g castTensor:tb
                                                 toType:MPSDataTypeFloat32
                                                   name:@"Bf"]
                                                 name:@"Cf"];
            MPSGraphTensor *tci = [g castTensor:tcf
                                         toType:MPSDataTypeInt32
                                           name:@"Ci"];
            MPSGraphTensorData *tda =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:ba
                                                        shape:sa
                                                     dataType:MPSDataTypeInt16];
            MPSGraphTensorData *tdb =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:bb
                                                        shape:sb
                                                     dataType:MPSDataTypeInt16];
            MPSGraphTensorData *tdc =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:bg32
                                                        shape:sc
                                                     dataType:MPSDataTypeInt32];
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:q];
            [g encodeToCommandBuffer:mcb
                               feeds:@{ta : tda, tb : tdb}
                    targetOperations:nil
                   resultsDictionary:@{tci : tdc}
                 executionDescriptor:nil];
            [mcb commit];
            [mcb waitUntilCompleted];
            CHECK(mcb.status == MTLCommandBufferStatusCompleted);
        }
        CHECK(bm_gpu_i16gemm_run(gpu, m, n, k, (__bridge void *)ba, 0,
                                 (__bridge void *)bb, 0, (__bridge void *)bc32,
                                 0, BM_I16GEMM_OUT_I32, NULL) == BM_OK);
        CHECK(memcmp(bc32.contents, bg32.contents, mn * sizeof(int32_t)) == 0);
        if (bm_sme_i16i32_present()) {
            memset(bc32.contents, 0, mn * sizeof(int32_t));
            CHECK(bm_i16gemm_hetero_run(het, m, n, k, (__bridge void *)ba, 0,
                                        (__bridge void *)bb, 0,
                                        (__bridge void *)bc32, 0,
                                        BM_I16GEMM_OUT_I32, NULL) == BM_OK);
            CHECK(memcmp(bc32.contents, bg32.contents, mn * sizeof(int32_t)) ==
                  0);
        }

        // 2. Full-range I64 parity vs Accelerate cblas_dgemm
        fill_full(ba.contents, mk, 0xd991u + (uint32_t)si);
        fill_full(bb.contents, kn, 0xd992u + (uint32_t)si);
        double *ad = malloc(mk * sizeof(double));
        double *bd = malloc(kn * sizeof(double));
        double *cd = malloc(mn * sizeof(double));
        vDSP_vflt16D(ba.contents, 1, ad, 1, (vDSP_Length)mk);
        vDSP_vflt16D(bb.contents, 1, bd, 1, (vDSP_Length)kn);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n,
                    (int)k, 1.0, ad, (int)k, bd, (int)n, 0.0, cd, (int)n);
        CHECK(bm_gpu_i16gemm_run(gpu, m, n, k, (__bridge void *)ba, 0,
                                 (__bridge void *)bb, 0, (__bridge void *)bc64,
                                 0, BM_I16GEMM_OUT_I64, NULL) == BM_OK);
        const int64_t *got64 = bc64.contents;
        uint64_t bad = 0;
        for (size_t i = 0; i < mn; i++) {
            bad += (got64[i] != (int64_t)cd[i]);
        }
        CHECK(bad == 0);
        if (bm_sme_i16i64_present()) {
            memset(bc64.contents, 0, mn * sizeof(int64_t));
            CHECK(bm_i16gemm_hetero_run(het, m, n, k, (__bridge void *)ba, 0,
                                        (__bridge void *)bb, 0,
                                        (__bridge void *)bc64, 0,
                                        BM_I16GEMM_OUT_I64, NULL) == BM_OK);
            for (size_t i = 0; i < mn; i++) {
                bad += (got64[i] != (int64_t)cd[i]);
            }
            CHECK(bad == 0);
        }
        free(ad);
        free(bd);
        free(cd);
    }
}

typedef struct stress_ctx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_i16gemm *shared_gpu;
    bm_i16gemm_hetero *shared_het;
    uint32_t tid;
    _Atomic int *err_cnt;
} stress_ctx;

static void *stress_worker(void *arg)
{
    stress_ctx *sc = arg;
    @autoreleasepool {
        const uint32_t m = 65u + (sc->tid & 1u) * 32u;
        const uint32_t n = 67u;
        const uint32_t k = 129u + (sc->tid % 3u) * 32u;
        const size_t mk = (size_t)m * k, kn = (size_t)k * n, mn = (size_t)m * n;

        id<MTLBuffer> ba = alloc_shared(sc->dev, mk * 2u);
        id<MTLBuffer> bb = alloc_shared(sc->dev, kn * 2u);
        id<MTLBuffer> bc32 = alloc_shared(sc->dev, mn * 4u);
        id<MTLBuffer> bc64 = alloc_shared(sc->dev, mn * 8u);
        if (sc->tid & 1u) {
            fill_full(ba.contents, mk, 0x7001u + sc->tid);
            fill_full(bb.contents, kn, 0x7099u + sc->tid);
        } else {
            fill_bounded(ba.contents, mk, 0x8001u + sc->tid, -200, 200);
            fill_bounded(bb.contents, kn, 0x8099u + sc->tid, -200, 200);
        }

        int32_t *r32 = malloc(mn * 4u);
        int64_t *r64 = malloc(mn * 8u);
        for (uint32_t i = 0; i < m; i++) {
            for (uint32_t j = 0; j < n; j++) {
                int64_t s = ref_dot_i64(ba.contents, bb.contents, n, k, i, j);
                r32[(size_t)i * n + j] = (int32_t)(uint32_t)(uint64_t)s;
                r64[(size_t)i * n + j] = s;
            }
        }

        // Independent handles
        bm_gpu_i16gemm *own_gpu = NULL;
        bm_i16gemm_hetero *own_het = NULL;
        if (bm_gpu_i16gemm_create((__bridge void *)sc->dev,
                                  (__bridge void *)sc->q, &own_gpu, NULL,
                                  0) != BM_OK ||
            bm_i16gemm_hetero_create((__bridge void *)sc->dev,
                                     (__bridge void *)sc->q, &own_het, NULL,
                                     0) != BM_OK) {
            atomic_fetch_add(sc->err_cnt, 1);
            free(r32);
            free(r64);
            bm_gpu_i16gemm_free(own_gpu);
            bm_i16gemm_hetero_free(own_het);
            return NULL;
        }

        for (int iter = 0; iter < 4; iter++) {
            bm_gpu_i16gemm *g = (iter & 1) ? own_gpu : sc->shared_gpu;
            bm_i16gemm_hetero *h = (iter & 1) ? own_het : sc->shared_het;

            memset(bc32.contents, 0, mn * 4u);
            memset(bc64.contents, 0, mn * 8u);
            if (bm_gpu_i16gemm_run(g, m, n, k, (__bridge void *)ba, 0,
                                   (__bridge void *)bb, 0,
                                   (__bridge void *)bc32, 0,
                                   BM_I16GEMM_OUT_I32, NULL) != BM_OK ||
                memcmp(bc32.contents, r32, mn * 4u) != 0) {
                atomic_fetch_add(sc->err_cnt, 1);
            }
            if (bm_gpu_i16gemm_run(g, m, n, k, (__bridge void *)ba, 0,
                                   (__bridge void *)bb, 0,
                                   (__bridge void *)bc64, 0,
                                   BM_I16GEMM_OUT_I64, NULL) != BM_OK ||
                memcmp(bc64.contents, r64, mn * 8u) != 0) {
                atomic_fetch_add(sc->err_cnt, 1);
            }
            if (bm_sme_i16i32_present() && bm_sme_i16i64_present()) {
                memset(bc32.contents, 0, mn * 4u);
                memset(bc64.contents, 0, mn * 8u);
                if (iter == 1) {
                    bm_i16gemm_hetero_set_split(own_het, 32u);
                    (void)bm_i16gemm_hetero_last_split(h);
                }
                if (bm_i16gemm_hetero_run(h, m, n, k, (__bridge void *)ba, 0,
                                          (__bridge void *)bb, 0,
                                          (__bridge void *)bc32, 0,
                                          BM_I16GEMM_OUT_I32, NULL) != BM_OK ||
                    memcmp(bc32.contents, r32, mn * 4u) != 0) {
                    atomic_fetch_add(sc->err_cnt, 1);
                }
                if (bm_i16gemm_hetero_run(h, m, n, k, (__bridge void *)ba, 0,
                                          (__bridge void *)bb, 0,
                                          (__bridge void *)bc64, 0,
                                          BM_I16GEMM_OUT_I64, NULL) != BM_OK ||
                    memcmp(bc64.contents, r64, mn * 8u) != 0) {
                    atomic_fetch_add(sc->err_cnt, 1);
                }
            }
        }

        bm_gpu_i16gemm_free(own_gpu);
        bm_i16gemm_hetero_free(own_het);
        free(r32);
        free(r64);
    }
    return NULL;
}

static void test_six_caller_concurrency(id<MTLDevice> dev,
                                        id<MTLCommandQueue> q,
                                        bm_gpu_i16gemm *gpu,
                                        bm_i16gemm_hetero *het)
{
    bm_i16gemm_hetero_set_split(het, BM_I16GEMM_HETERO_AUTO);
    _Atomic int err_cnt;
    atomic_init(&err_cnt, 0);
    pthread_t tids[6];
    stress_ctx ctx[6];
    for (uint32_t i = 0; i < 6; i++) {
        ctx[i] = (stress_ctx){
            .dev = dev,
            .q = q,
            .shared_gpu = gpu,
            .shared_het = het,
            .tid = i,
            .err_cnt = &err_cnt,
        };
        CHECK(pthread_create(&tids[i], NULL, stress_worker, &ctx[i]) == 0);
    }
    for (uint32_t i = 0; i < 6; i++) {
        pthread_join(tids[i], NULL);
    }
    CHECK(atomic_load(&err_cnt) == 0);
}

static int run_hw(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "no Metal device\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);

        bm_gpu_i16gemm *gpu = NULL;
        bm_i16gemm_hetero *het = NULL;
        char msg[256] = "";
        CHECK(bm_gpu_i16gemm_create((__bridge void *)dev, (__bridge void *)q,
                                    &gpu, msg, sizeof msg) == BM_OK);
        CHECK(bm_i16gemm_hetero_create((__bridge void *)dev, (__bridge void *)q,
                                       &het, msg, sizeof msg) == BM_OK);
        CHECK(bm_gpu_i16gemm_prepare(gpu, 1024, 1024, 1024, BM_I16GEMM_OUT_I32,
                                     msg, sizeof msg) == BM_OK);
        CHECK(bm_gpu_i16gemm_prepare(gpu, 1024, 1024, 1024, BM_I16GEMM_OUT_I64,
                                     msg, sizeof msg) == BM_OK);
        CHECK(bm_i16gemm_hetero_prepare(het, 1024, 1024, 1024,
                                        BM_I16GEMM_OUT_I32, msg,
                                        sizeof msg) == BM_OK);
        CHECK(bm_i16gemm_hetero_prepare(het, 1024, 1024, 1024,
                                        BM_I16GEMM_OUT_I64, msg,
                                        sizeof msg) == BM_OK);

        test_bounded_tiers_and_boundaries(dev, gpu, het);
        test_full_range_and_adversarial(dev, gpu, het);
        test_sparse_outlier_traps(dev, gpu, het);
        test_odd_prime_and_one_wide(dev, gpu, het);
        test_offsets_canaries_zero_and_private(dev, q, gpu, het);
        test_three_split_2048_and_regime_snap(dev, het);
        test_apple_parity(dev, q, gpu, het);
        test_six_caller_concurrency(dev, q, gpu, het);

        bm_gpu_i16gemm_free(gpu);
        bm_i16gemm_hetero_free(het);
    }
    return failures == 0 ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        return run_hw();
    }
    test_karatsuba_math_exhaustive();
    test_null_api_validation();
    return failures == 0 ? 0 : 1;
}
