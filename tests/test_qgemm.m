// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/qgemm.h>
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

static inline uint16_t f32_to_f16_bits(float v)
{
    _Float16 h = (_Float16)v;
    uint16_t bits;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}

static inline float f16_bits_to_f32(uint16_t bits)
{
    _Float16 h;
    memcpy(&h, &bits, sizeof h);
    return (float)h;
}

static uint32_t next_u32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void fill_frac_f16(uint16_t *dst, size_t count, uint32_t seed)
{
    uint32_t s = seed | 1u;
    for (size_t i = 0; i < count; i++) {
        int v = (int)(next_u32(&s) >> 21) - 1024;
        dst[i] = f32_to_f16_bits((float)v / 1024.0f);
    }
}

static void fill_random_w4(uint8_t *w_u4, uint16_t *scales_f16,
                           uint8_t *zeros_u4, uint32_t n, uint32_t k,
                           uint32_t gs, uint32_t seed)
{
    uint32_t s = seed | 1u;
    size_t wb = bm_qgemm_w_bytes(n, k);
    for (size_t i = 0; i < wb; i++) {
        w_u4[i] = (uint8_t)(next_u32(&s) & 0xFFu);
    }
    size_t sc = bm_qgemm_scales_count(n, k, gs);
    for (size_t i = 0; i < sc; i++) {
        int v = (int)(next_u32(&s) & 63u) + 1;
        scales_f16[i] = f32_to_f16_bits((float)v / 256.0f);
    }
    if (zeros_u4 != NULL) {
        size_t zb = bm_qgemm_zeros_bytes(n, k, gs);
        for (size_t i = 0; i < zb; i++) {
            zeros_u4[i] = (uint8_t)(next_u32(&s) & 0xFFu);
        }
    }
}

// Checks every element (or sampled subset when m*n > 4096) against exact double
// accumulation of dequantized FP16 weights under strict acc_f32 bound.
static void verify_w4a16(const uint16_t *a, const uint8_t *w,
                         const uint16_t *scales, const uint8_t *zeros,
                         const uint16_t *got, uint32_t m, uint32_t n,
                         uint32_t k, uint32_t gs, int exact, const char *tag)
{
    const uint32_t ng = k / gs;
    const size_t total = (size_t)m * n;
    const size_t step = total > 4096u ? total / 512u : 1u;
    uint64_t bad = 0;
    double worst = 0.0;
    double worst_tol = 0.0;
    for (size_t idx = 0; idx < total; idx += step) {
        uint32_t r = (uint32_t)(idx / n);
        uint32_t c = (uint32_t)(idx % n);
        double ref = 0.0;
        double mag = 0.0;
        for (uint32_t p = 0; p < k; p++) {
            float av = f16_bits_to_f32(a[(size_t)r * k + p]);
            uint8_t wb = w[(size_t)c * (k / 2u) + (p / 2u)];
            int q = (p & 1u) ? ((wb >> 4) & 0x0F) : (wb & 0x0F);
            uint32_t grp = p / gs;
            size_t zi = (size_t)c * ng + grp;
            int z = zeros != NULL
                        ? ((zi & 1u) ? ((zeros[zi >> 1] >> 4) & 0x0F)
                                     : (zeros[zi >> 1] & 0x0F))
                        : 0;
            _Float16 sc;
            memcpy(&sc, &scales[zi], sizeof sc);
            _Float16 w16 = sc * (_Float16)(q - z);
            double term = (double)av * (double)w16;
            ref += term;
            mag += fabs(term);
        }
        float gv = f16_bits_to_f32(got[idx]);
        double err = fabs((double)gv - ref);
        double tol =
            exact ? 0.0 : ((double)k * U_F32 * mag + U_F16 * fabs(ref));
        if (!isfinite(gv) || err > tol) {
            bad++;
        }
        if (err > worst) {
            worst = err;
            worst_tol = tol;
        }
    }
    if (bad != 0) {
        fprintf(stderr,
                "verify_w4a16 [%s] %ux%ux%u gs=%u zeros=%d: bad=%llu "
                "worst=%.4g tol=%.4g\n",
                tag, m, n, k, gs, zeros != NULL, (unsigned long long)bad, worst,
                worst_tol);
    }
    CHECK(bad == 0);
}

// ============================================================================
// Non-HW CPU Tests
// ============================================================================

static void test_args_and_helpers(void)
{
    CHECK(bm_qgemm_group_size_valid(32u) == 1);
    CHECK(bm_qgemm_group_size_valid(64u) == 1);
    CHECK(bm_qgemm_group_size_valid(128u) == 1);
    CHECK(bm_qgemm_group_size_valid(0u) == 0);
    CHECK(bm_qgemm_group_size_valid(16u) == 0);
    CHECK(bm_qgemm_group_size_valid(48u) == 0);
    CHECK(bm_qgemm_group_size_valid(256u) == 0);

    CHECK(bm_qgemm_w_bytes(4u, 64u) == 128u);
    CHECK(bm_qgemm_w_bytes(4u, 63u) == 0u);
    CHECK(bm_qgemm_w_bytes(SIZE_MAX, 4u) == 0u);
    CHECK(bm_qgemm_scales_count(7u, 192u, 64u) == 21u);
    CHECK(bm_qgemm_zeros_bytes(7u, 192u, 64u) == 11u);
    CHECK(bm_qgemm_scales_count(4u, 96u, 64u) == 0u);
    CHECK(bm_qgemm_scales_count(SIZE_MAX, 64u, 32u) == 0u);
    CHECK(bm_qgemm_zeros_bytes(SIZE_MAX, 64u, 32u) == 0u);

    uint16_t a[64] = {0};
    uint8_t w[32] = {0};
    uint16_t sc[2] = {0};
    uint8_t z[1] = {0};
    uint16_t c[4] = {0x1234u, 0x5678u, 0x9abcu, 0xdef0u};
    uint16_t saved[4];
    memcpy(saved, c, sizeof saved);

    // Invalid group_size, k % gs != 0, null pointers, excessive threads must
    // return errors without modifying c.
    CHECK(bm_sme_qgemm_w4a16(2, 2, 64, 16, a, w, sc, z, c, 0) == BM_ERR_ARG);
    CHECK(bm_sme_qgemm_w4a16(2, 2, 96, 64, a, w, sc, z, c, 0) == BM_ERR_ARG);
    CHECK(bm_sme_qgemm_w4a16(2, 2, 64, 64, NULL, w, sc, z, c, 0) == BM_ERR_ARG);
    CHECK(bm_sme_qgemm_w4a16(2, 2, 64, 64, a, NULL, sc, z, c, 0) == BM_ERR_ARG);
    CHECK(bm_sme_qgemm_w4a16(2, 2, 64, 64, a, w, NULL, z, c, 0) == BM_ERR_ARG);
    CHECK(bm_sme_qgemm_w4a16(2, 2, 64, 64, a, w, sc, z, NULL, 0) == BM_ERR_ARG);
    CHECK(bm_sme_qgemm_w4a16(2, 2, 64, 64, a, w, sc, z, c,
                             BM_SME_MAX_THREADS + 1u) == BM_ERR_RANGE);
    CHECK(memcmp(c, saved, sizeof saved) == 0);

    // Zero m/n is a no-op; zero k zeroes c.
    CHECK(bm_sme_qgemm_w4a16(0, 2, 64, 64, NULL, NULL, NULL, NULL, c, 0) ==
          BM_OK);
    CHECK(bm_sme_qgemm_w4a16(2, 0, 64, 64, NULL, NULL, NULL, NULL, c, 0) ==
          BM_OK);
    CHECK(memcmp(c, saved, sizeof saved) == 0);
    CHECK(bm_sme_qgemm_w4a16(2, 2, 0, 64, NULL, NULL, NULL, NULL, c, 0) ==
          BM_OK);
    CHECK(c[0] == 0 && c[1] == 0 && c[2] == 0 && c[3] == 0);

    // Quantize / dequantize error validation and sanity.
    float wf[3 * 192];
    uint8_t wq[3 * 96];
    uint16_t sq[3 * 3];
    uint8_t zq[5];
    uint16_t deq[3 * 192];
    CHECK(bm_qgemm_quantize_w4a16(3, 192, 48, wf, wq, sq, zq) == BM_ERR_ARG);
    CHECK(bm_qgemm_quantize_w4a16(3, 192, 64, NULL, wq, sq, zq) == BM_ERR_ARG);
    CHECK(bm_qgemm_dequantize_w4a16(3, 192, 64, NULL, sq, zq, deq) ==
          BM_ERR_ARG);

    uint32_t rng = 0x1234567u;
    for (size_t i = 0; i < 3u * 192u; i++) {
        wf[i] = ((float)(int)(next_u32(&rng) % 31u) - 15.0f) * 0.25f;
    }
    CHECK(bm_qgemm_quantize_w4a16(3, 192, 64, wf, wq, sq, zq) == BM_OK);
    CHECK(bm_qgemm_dequantize_w4a16(3, 192, 64, wq, sq, zq, deq) == BM_OK);
    for (size_t i = 0; i < 3u * 192u; i++) {
        float got = f16_bits_to_f32(deq[i]);
        CHECK(isfinite(got) && fabsf(got - wf[i]) <= 0.6f);
    }

    // Symmetric quantization on non-negative weights.
    for (size_t i = 0; i < 3u * 192u; i++) {
        wf[i] = (float)(i % 16u) * 0.5f;
    }
    CHECK(bm_qgemm_quantize_w4a16(3, 192, 64, wf, wq, sq, NULL) == BM_OK);
    CHECK(bm_qgemm_dequantize_w4a16(3, 192, 64, wq, sq, NULL, deq) == BM_OK);
    for (size_t i = 0; i < 3u * 192u; i++) {
        CHECK(fabsf(f16_bits_to_f32(deq[i]) - wf[i]) <= 1e-3f);
    }
}

static void test_cpu_shapes_and_exact(void)
{
    // Exact integer weights (every intermediate sum exact in float32).
    const uint32_t exact_shapes[][4] = {
        {1, 17, 64, 64},   {3, 33, 96, 32},   {7, 65, 128, 128},
        {16, 65, 192, 64}, {33, 67, 256, 64}, {65, 129, 128, 32},
    };
    for (size_t s = 0; s < sizeof exact_shapes / sizeof exact_shapes[0]; s++) {
        uint32_t m = exact_shapes[s][0];
        uint32_t n = exact_shapes[s][1];
        uint32_t k = exact_shapes[s][2];
        uint32_t gs = exact_shapes[s][3];
        uint16_t *a = malloc((size_t)m * k * 2u);
        uint8_t *w = malloc(bm_qgemm_w_bytes(n, k));
        uint16_t *sc = malloc(bm_qgemm_scales_count(n, k, gs) * 2u);
        uint8_t *z = malloc(bm_qgemm_zeros_bytes(n, k, gs));
        uint16_t *c = malloc((size_t)m * n * 2u);
        CHECK(a && w && sc && z && c);
        uint32_t rng = 0xabcdefu ^ (uint32_t)s;
        for (size_t i = 0; i < (size_t)m * k; i++) {
            int v = (int)(next_u32(&rng) % 3u) - 1;
            a[i] = f32_to_f16_bits((float)v);
        }
        for (size_t i = 0; i < bm_qgemm_w_bytes(n, k); i++) {
            uint8_t q0 = (uint8_t)(next_u32(&rng) & 3u);
            uint8_t q1 = (uint8_t)(next_u32(&rng) & 3u);
            w[i] = (uint8_t)(q0 | (q1 << 4));
        }
        for (size_t i = 0; i < bm_qgemm_scales_count(n, k, gs); i++) {
            sc[i] = f32_to_f16_bits(1.0f);
        }
        for (size_t i = 0; i < bm_qgemm_zeros_bytes(n, k, gs); i++) {
            z[i] = 0x22u;
        }
        for (int aff = 0; aff < 2; aff++) {
            memset(c, 0xFF, (size_t)m * n * 2u);
            CHECK(bm_sme_qgemm_w4a16(m, n, k, gs, a, w, sc, aff ? z : NULL, c,
                                     0u) == BM_OK);
            verify_w4a16(a, w, sc, aff ? z : NULL, c, m, n, k, gs, 1,
                         "cpu_exact");
        }
        free(a);
        free(w);
        free(sc);
        free(z);
        free(c);
    }

    // Odd M/N coverage across gs=32, 64, 128, symmetric & affine, threads=0/1/2/6.
    const uint32_t odd_shapes[][4] = {
        {1, 1, 32, 32},      {1, 3, 64, 64},      {1, 65, 192, 64},
        {3, 7, 128, 128},    {4, 33, 96, 32},     {7, 15, 64, 64},
        {15, 31, 128, 64},   {16, 33, 192, 64},   {17, 65, 256, 128},
        {31, 129, 96, 32},   {33, 65, 128, 64},   {65, 129, 256, 64},
        {129, 131, 128, 32}, {129, 131, 256, 128},
    };
    for (size_t s = 0; s < sizeof odd_shapes / sizeof odd_shapes[0]; s++) {
        uint32_t m = odd_shapes[s][0];
        uint32_t n = odd_shapes[s][1];
        uint32_t k = odd_shapes[s][2];
        uint32_t gs = odd_shapes[s][3];
        uint16_t *a = malloc((size_t)m * k * 2u);
        uint8_t *w = malloc(bm_qgemm_w_bytes(n, k));
        uint16_t *sc = malloc(bm_qgemm_scales_count(n, k, gs) * 2u);
        uint8_t *z = malloc(bm_qgemm_zeros_bytes(n, k, gs));
        uint16_t *c = malloc((size_t)m * n * 2u);
        CHECK(a && w && sc && z && c);
        fill_frac_f16(a, (size_t)m * k, 0x101u + (uint32_t)s);
        fill_random_w4(w, sc, z, n, k, gs, 0x202u + (uint32_t)s);
        const uint32_t tlist[3] = {0u, 1u, 6u};
        for (int ti = 0; ti < 3; ti++) {
            for (int aff = 0; aff < 2; aff++) {
                CHECK(bm_sme_qgemm_w4a16(m, n, k, gs, a, w, sc, aff ? z : NULL,
                                         c, tlist[ti]) == BM_OK);
                verify_w4a16(a, w, sc, aff ? z : NULL, c, m, n, k, gs, 0,
                             "cpu_odd");
            }
        }
        free(a);
        free(w);
        free(sc);
        free(z);
        free(c);
    }

    // Multi-pass K (2048, 4096, 8192, 8320) including canceling sums across the
    // 4096 pass boundary to prove strict float32 accumulation (never f16!).
    const uint32_t deep_ks[4] = {2048u, 4096u, 8192u, 8320u};
    for (int ki = 0; ki < 4; ki++) {
        uint32_t m = 65u, n = 67u, k = deep_ks[ki], gs = 64u;
        uint16_t *a = malloc((size_t)m * k * 2u);
        uint8_t *w = malloc(bm_qgemm_w_bytes(n, k));
        uint16_t *sc = malloc(bm_qgemm_scales_count(n, k, gs) * 2u);
        uint8_t *z = malloc(bm_qgemm_zeros_bytes(n, k, gs));
        uint16_t *c = malloc((size_t)m * n * 2u);
        CHECK(a && w && sc && z && c);
        fill_frac_f16(a, (size_t)m * k, 0x777u + (uint32_t)ki);
        fill_random_w4(w, sc, z, n, k, gs, 0x888u + (uint32_t)ki);
        // Row 0 canceling sum across pass 0 (k < 4096) and pass 1 (k >= 4096):
        // first 4096 terms = +16.0 each (= 65536 -> overflows f16!), next 4096
        // terms = -16.0 each -> true sum = 0 (or small exact value)!
        if (k >= 8192u) {
            for (uint32_t p = 0; p < 4096u; p++) {
                a[p] = f32_to_f16_bits(2.0f);
            }
            for (uint32_t p = 4096u; p < 8192u; p++) {
                a[p] = f32_to_f16_bits(-2.0f);
            }
            for (uint32_t p = 8192u; p < k; p++) {
                a[p] = f32_to_f16_bits(0.0f);
            }
            // Col 0 weights all q = 8, z = 0, scale = 1.0 -> term = +/-16.0!
            memset(w, 0x88u, k / 2u);
            for (uint32_t g = 0; g < k / gs; g++) {
                sc[g] = f32_to_f16_bits(1.0f);
            }
            memset(z, 0x00u, (k / gs + 1u) / 2u);
            a[0] = f32_to_f16_bits(2.25f); // exact net sum = +2.0!
        }
        CHECK(bm_sme_qgemm_w4a16(m, n, k, gs, a, w, sc, z, c, 0u) == BM_OK);
        if (k >= 8192u) {
            float got00 = f16_bits_to_f32(c[0]);
            CHECK(isfinite(got00) && fabsf(got00 - 2.0f) == 0.0f);
        }
        verify_w4a16(a, w, sc, z, c, m, n, k, gs, 0, "cpu_deep_k");
        free(a);
        free(w);
        free(sc);
        free(z);
        free(c);
    }
}

typedef struct tsan_worker_ctx {
    uint32_t id;
    uint32_t m, n, k, gs;
    int affine;
    int ok;
} tsan_worker_ctx;

static void *tsan_worker_fn(void *arg)
{
    tsan_worker_ctx *ctx = arg;
    const uint32_t m = ctx->m, n = ctx->n, k = ctx->k, gs = ctx->gs;
    uint16_t *a = malloc((size_t)m * k * 2u);
    uint8_t *w = malloc(bm_qgemm_w_bytes(n, k));
    uint16_t *sc = malloc(bm_qgemm_scales_count(n, k, gs) * 2u);
    uint8_t *z = ctx->affine ? malloc(bm_qgemm_zeros_bytes(n, k, gs)) : NULL;
    uint16_t *c = malloc((size_t)m * n * 2u);
    if (!a || !w || !sc || (ctx->affine && !z) || !c) {
        free(a);
        free(w);
        free(sc);
        free(z);
        free(c);
        ctx->ok = 0;
        return NULL;
    }
    fill_frac_f16(a, (size_t)m * k, 0x333u + ctx->id * 17u);
    fill_random_w4(w, sc, z, n, k, gs, 0x444u + ctx->id * 31u);
    ctx->ok = 1;
    for (int iter = 0; iter < 4; iter++) {
        bm_status st = bm_sme_qgemm_w4a16(m, n, k, gs, a, w, sc, z, c, 0u);
        if (st != BM_OK) {
            ctx->ok = 0;
            break;
        }
        // Check corners and 8 interior entries without touching shared global
        // failures counter (checked on main thread after join for zero TSan noise).
        const uint32_t ng = k / gs;
        for (uint32_t s = 0; s < 8; s++) {
            uint32_t r = (s == 0) ? 0u : ((s == 1) ? m - 1u : (s * 19u) % m);
            uint32_t col = (s == 0) ? 0u : ((s == 2) ? n - 1u : (s * 37u) % n);
            double ref = 0.0, mag = 0.0;
            for (uint32_t p = 0; p < k; p++) {
                float av = f16_bits_to_f32(a[(size_t)r * k + p]);
                uint8_t wb = w[(size_t)col * (k / 2u) + (p / 2u)];
                int q = (p & 1u) ? ((wb >> 4) & 0x0F) : (wb & 0x0F);
                size_t zi = (size_t)col * ng + (p / gs);
                int zv = z != NULL
                             ? ((zi & 1u) ? ((z[zi >> 1] >> 4) & 0x0F)
                                          : (z[zi >> 1] & 0x0F))
                             : 0;
                _Float16 sv;
                memcpy(&sv, &sc[zi], sizeof sv);
                double term = (double)av * (double)(sv * (_Float16)(q - zv));
                ref += term;
                mag += fabs(term);
            }
            float got = f16_bits_to_f32(c[(size_t)r * n + col]);
            double tol = (double)k * U_F32 * mag + U_F16 * fabs(ref);
            if (!isfinite(got) || fabs((double)got - ref) > tol) {
                ctx->ok = 0;
                break;
            }
        }
    }
    free(a);
    free(w);
    free(sc);
    free(z);
    free(c);
    return NULL;
}

static void test_concurrent_tsan_stress(void)
{
    // 6 concurrent callers hitting decode, skinny, prefill, multi-pass, and
    // busy-pool fallback simultaneously.
    tsan_worker_ctx ctxs[6] = {
        {0, 1, 257, 256, 64, 1, 0},    {1, 4, 129, 192, 32, 0, 0},
        {2, 16, 259, 512, 128, 1, 0},  {3, 65, 257, 256, 64, 1, 0},
        {4, 129, 259, 512, 64, 0, 0},  {5, 65, 67, 8192, 64, 1, 0},
    };
    pthread_t th[6];
    for (int i = 0; i < 6; i++) {
        CHECK(pthread_create(&th[i], NULL, tsan_worker_fn, &ctxs[i]) == 0);
    }
    for (int i = 0; i < 6; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(ctxs[i].ok == 1);
    }
}

// ============================================================================
// Hardware Tests (GPU, Whole-Machine Hetero, Private Rejection, MPSGraph Parity)
// ============================================================================

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 0 ? bytes : 16u
                            options:MTLResourceStorageModeShared];
}

static void test_hw_mpsgraph_dequant_parity(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    const uint32_t cases[][3] = {
        {4, 64, 32},   {7, 96, 32},   {4, 128, 64},
        {7, 192, 64},  {5, 384, 128}, {17, 256, 64},
    };
    for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
        uint32_t n = cases[ci][0];
        uint32_t k = cases[ci][1];
        uint32_t gs = cases[ci][2];
        uint32_t ng = k / gs;
        id<MTLBuffer> wbuf = alloc_shared(dev, bm_qgemm_w_bytes(n, k));
        id<MTLBuffer> sbuf =
            alloc_shared(dev, bm_qgemm_scales_count(n, k, gs) * 2u);
        id<MTLBuffer> zbuf = alloc_shared(dev, bm_qgemm_zeros_bytes(n, k, gs));
        id<MTLBuffer> obuf = alloc_shared(dev, (size_t)n * k * 2u);
        uint16_t *cpu_deq = malloc((size_t)n * k * 2u);
        CHECK(wbuf && sbuf && zbuf && obuf && cpu_deq);
        fill_random_w4(wbuf.contents, sbuf.contents, zbuf.contents, n, k, gs,
                       0x505u + (uint32_t)ci);

        for (int aff = 0; aff < 2; aff++) {
            CHECK(bm_qgemm_dequantize_w4a16(
                      n, k, gs, wbuf.contents, sbuf.contents,
                      aff ? zbuf.contents : NULL, cpu_deq) == BM_OK);
            @autoreleasepool {
                MPSGraph *g = [MPSGraph new];
                MPSGraphTensor *wt =
                    [g placeholderWithShape:@[ @(n), @(k) ]
                                   dataType:MPSDataTypeUInt4
                                       name:nil];
                MPSGraphTensor *st =
                    [g placeholderWithShape:@[ @(n), @(ng) ]
                                   dataType:MPSDataTypeFloat16
                                       name:nil];
                MPSGraphTensor *out = nil;
                NSMutableDictionary *feeds = [NSMutableDictionary dictionary];
                feeds[wt] = [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:wbuf
                                shape:@[ @(n), @(k) ]
                             dataType:MPSDataTypeUInt4];
                feeds[st] = [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:sbuf
                                shape:@[ @(n), @(ng) ]
                             dataType:MPSDataTypeFloat16];
                if (aff) {
                    MPSGraphTensor *zt =
                        [g placeholderWithShape:@[ @(n), @(ng) ]
                                       dataType:MPSDataTypeUInt4
                                           name:nil];
                    feeds[zt] = [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:zbuf
                                    shape:@[ @(n), @(ng) ]
                                 dataType:MPSDataTypeUInt4];
                    out = [g dequantizeTensor:wt
                                  scaleTensor:st
                              zeroPointTensor:zt
                                     dataType:MPSDataTypeFloat16
                                         name:nil];
                } else {
                    out = [g dequantizeTensor:wt
                                  scaleTensor:st
                                     dataType:MPSDataTypeFloat16
                                         name:nil];
                }
                id<MTLCommandBuffer> raw = [q commandBuffer];
                MPSCommandBuffer *cb =
                    [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
                [g encodeToCommandBuffer:cb
                                   feeds:feeds
                        targetOperations:nil
                       resultsDictionary:@{
                           out : [[MPSGraphTensorData alloc]
                               initWithMTLBuffer:obuf
                                           shape:@[ @(n), @(k) ]
                                        dataType:MPSDataTypeFloat16]
                       }
                     executionDescriptor:nil];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.status == MTLCommandBufferStatusCompleted);
            }
            const uint16_t *mps_deq = obuf.contents;
            uint64_t diff = 0;
            for (size_t i = 0; i < (size_t)n * k; i++) {
                diff += (mps_deq[i] != cpu_deq[i]);
            }
            if (diff != 0) {
                fprintf(stderr,
                        "MPSGraph dequant parity mismatch %ux%u gs=%u aff=%d "
                        "diff=%llu\n",
                        n, k, gs, aff, (unsigned long long)diff);
            }
            CHECK(diff == 0);
        }
        free(cpu_deq);
    }
}

static void test_hw_gpu_and_mps_matmul_parity(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    bm_gpu_qgemm *gpu = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_qgemm_create(dev, q, &gpu, msg, sizeof msg) == BM_OK);
    CHECK(gpu != NULL);

    // Covers M=1 (4r and mbatch), M=2..4, M=5..8 (8x32), M=9..64 (32x32), and
    // M>64 (64x64) across gs=32/64/128, symmetric & affine, and ragged M/N.
    const uint32_t shapes[][4] = {
        {1, 17, 64, 64},      {1, 600, 128, 64},   {1, 1025, 192, 64},
        {2, 65, 96, 32},      {4, 129, 256, 128},  {5, 33, 64, 64},
        {8, 513, 192, 64},    {9, 65, 96, 32},     {17, 129, 256, 128},
        {33, 65, 128, 64},    {65, 129, 256, 64},  {128, 512, 256, 64},
        {257, 259, 512, 64},  {513, 515, 256, 32}, {2049, 257, 256, 128},
    };
    for (size_t s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
        uint32_t m = shapes[s][0];
        uint32_t n = shapes[s][1];
        uint32_t k = shapes[s][2];
        uint32_t gs = shapes[s][3];
        id<MTLBuffer> ab = alloc_shared(dev, (size_t)m * k * 2u);
        id<MTLBuffer> wb = alloc_shared(dev, bm_qgemm_w_bytes(n, k));
        id<MTLBuffer> sb =
            alloc_shared(dev, bm_qgemm_scales_count(n, k, gs) * 2u);
        id<MTLBuffer> zb = alloc_shared(dev, bm_qgemm_zeros_bytes(n, k, gs));
        id<MTLBuffer> cb = alloc_shared(dev, (size_t)m * n * 2u);
        CHECK(ab && wb && sb && zb && cb);
        fill_frac_f16(ab.contents, (size_t)m * k, 0x601u + (uint32_t)s);
        fill_random_w4(wb.contents, sb.contents, zb.contents, n, k, gs,
                       0x701u + (uint32_t)s);

        for (int aff = 0; aff < 2; aff++) {
            memset(cb.contents, 0xFF, (size_t)m * n * 2u);
            uint64_t gns = 0;
            CHECK(bm_gpu_qgemm_run(gpu, m, n, k, gs, ab, wb, sb,
                                   aff ? zb : nil, cb, &gns) == BM_OK);
            verify_w4a16(ab.contents, wb.contents, sb.contents,
                         aff ? zb.contents : NULL, cb.contents, m, n, k, gs, 0,
                         "gpu_standalone");
        }
    }

    // Direct MPSGraph matmul parity on decode and prefill shapes.
    const uint32_t mps_shapes[][4] = {
        {1, 512, 256, 64},
        {8, 512, 256, 64},
        {65, 129, 256, 64},
        {257, 259, 512, 64},
    };
    for (size_t s = 0; s < sizeof mps_shapes / sizeof mps_shapes[0]; s++) {
        uint32_t m = mps_shapes[s][0];
        uint32_t n = mps_shapes[s][1];
        uint32_t k = mps_shapes[s][2];
        uint32_t gs = mps_shapes[s][3];
        uint32_t ng = k / gs;
        id<MTLBuffer> ab = alloc_shared(dev, (size_t)m * k * 2u);
        id<MTLBuffer> wb = alloc_shared(dev, bm_qgemm_w_bytes(n, k));
        id<MTLBuffer> sb =
            alloc_shared(dev, bm_qgemm_scales_count(n, k, gs) * 2u);
        id<MTLBuffer> zb = alloc_shared(dev, bm_qgemm_zeros_bytes(n, k, gs));
        id<MTLBuffer> cb_ours = alloc_shared(dev, (size_t)m * n * 2u);
        id<MTLBuffer> cb_mps = alloc_shared(dev, (size_t)m * n * 2u);
        fill_frac_f16(ab.contents, (size_t)m * k, 0x901u + (uint32_t)s);
        fill_random_w4(wb.contents, sb.contents, zb.contents, n, k, gs,
                       0x951u + (uint32_t)s);

        CHECK(bm_gpu_qgemm_run(gpu, m, n, k, gs, ab, wb, sb, zb, cb_ours,
                               NULL) == BM_OK);
        @autoreleasepool {
            MPSGraph *g = [MPSGraph new];
            MPSGraphTensor *at = [g placeholderWithShape:@[ @(m), @(k) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *wt = [g placeholderWithShape:@[ @(n), @(k) ]
                                                dataType:MPSDataTypeUInt4
                                                    name:nil];
            MPSGraphTensor *st = [g placeholderWithShape:@[ @(n), @(ng) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *zt = [g placeholderWithShape:@[ @(n), @(ng) ]
                                                dataType:MPSDataTypeUInt4
                                                    name:nil];
            MPSGraphTensor *wd = [g dequantizeTensor:wt
                                         scaleTensor:st
                                     zeroPointTensor:zt
                                            dataType:MPSDataTypeFloat16
                                                name:nil];
            MPSGraphTensor *wtr = [g transposeTensor:wd
                                           dimension:0
                                       withDimension:1
                                                name:nil];
            MPSGraphTensor *ct =
                [g matrixMultiplicationWithPrimaryTensor:at
                                         secondaryTensor:wtr
                                                    name:nil];
            id<MTLCommandBuffer> raw = [q commandBuffer];
            MPSCommandBuffer *cb =
                [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
            [g encodeToCommandBuffer:cb
                               feeds:@{
                                   at : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:ab
                                                   shape:@[ @(m), @(k) ]
                                                dataType:MPSDataTypeFloat16],
                                   wt : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:wb
                                                   shape:@[ @(n), @(k) ]
                                                dataType:MPSDataTypeUInt4],
                                   st : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:sb
                                                   shape:@[ @(n), @(ng) ]
                                                dataType:MPSDataTypeFloat16],
                                   zt : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:zb
                                                   shape:@[ @(n), @(ng) ]
                                                dataType:MPSDataTypeUInt4],
                               }
                    targetOperations:nil
                   resultsDictionary:@{
                       ct : [[MPSGraphTensorData alloc]
                           initWithMTLBuffer:cb_mps
                                       shape:@[ @(m), @(n) ]
                                    dataType:MPSDataTypeFloat16]
                   }
                 executionDescriptor:nil];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted);
        }
        verify_w4a16(ab.contents, wb.contents, sb.contents, zb.contents,
                     cb_ours.contents, m, n, k, gs, 0, "gpu_vs_mps");
        verify_w4a16(ab.contents, wb.contents, sb.contents, zb.contents,
                     cb_mps.contents, m, n, k, gs, 0, "mps_ref");
    }

    // Exhaustive exact (tol = 0.0) and acc_f32 coverage across EVERY dispatch
    // tier and boundary: M = 1..65, odd/edge N = 1..4097, K = 32..2048,
    // gs = 32/64/128, symmetric & affine.
    const uint32_t exact_gpu_shapes[][4] = {
        {1, 1, 32, 32},      {1, 7, 64, 64},      {1, 15, 96, 32},
        {1, 513, 128, 128},  {1, 513, 2048, 64},  {2, 17, 32, 32},
        {3, 31, 64, 64},     {4, 33, 96, 32},     {4, 4097, 128, 128},
        {5, 63, 32, 32},     {6, 65, 96, 32},     {7, 127, 192, 64},
        {8, 513, 128, 128},  {9, 1, 32, 32},      {12, 33, 96, 32},
        {15, 65, 192, 64},   {16, 127, 256, 128}, {17, 15, 64, 64},
        {24, 63, 96, 32},    {31, 65, 192, 64},   {32, 513, 256, 128},
        {33, 17, 64, 64},    {64, 65, 128, 64},   {65, 513, 256, 32},
    };
    for (size_t s = 0; s < sizeof exact_gpu_shapes / sizeof exact_gpu_shapes[0];
         s++) {
        uint32_t m = exact_gpu_shapes[s][0];
        uint32_t n = exact_gpu_shapes[s][1];
        uint32_t k = exact_gpu_shapes[s][2];
        uint32_t gs = exact_gpu_shapes[s][3];
        id<MTLBuffer> ab = alloc_shared(dev, (size_t)m * k * 2u);
        id<MTLBuffer> wb = alloc_shared(dev, bm_qgemm_w_bytes(n, k));
        id<MTLBuffer> sb =
            alloc_shared(dev, bm_qgemm_scales_count(n, k, gs) * 2u);
        id<MTLBuffer> zb = alloc_shared(dev, bm_qgemm_zeros_bytes(n, k, gs));
        id<MTLBuffer> cb = alloc_shared(dev, (size_t)m * n * 2u);
        CHECK(ab && wb && sb && zb && cb);

        // Exact integer inputs (every dot sum exact in float32 & binary16)
        uint32_t rng = 0xe100u ^ (uint32_t)(s * 97u);
        uint16_t *ap = ab.contents;
        uint8_t *wp = wb.contents;
        uint16_t *sp = sb.contents;
        uint8_t *zp = zb.contents;
        for (size_t i = 0; i < (size_t)m * k; i++) {
            int v = (int)(next_u32(&rng) % 3u) - 1;
            ap[i] = f32_to_f16_bits((float)v);
        }
        size_t wbytes = bm_qgemm_w_bytes(n, k);
        for (size_t i = 0; i < wbytes; i++) {
            uint8_t q0 = (uint8_t)(next_u32(&rng) & 3u);
            uint8_t q1 = (uint8_t)(next_u32(&rng) & 3u);
            wp[i] = (uint8_t)(q0 | (q1 << 4));
        }
        size_t scnt = bm_qgemm_scales_count(n, k, gs);
        for (size_t i = 0; i < scnt; i++) {
            sp[i] = f32_to_f16_bits(1.0f);
        }
        size_t zbytes = bm_qgemm_zeros_bytes(n, k, gs);
        for (size_t i = 0; i < zbytes; i++) {
            uint8_t z0 = (uint8_t)(next_u32(&rng) & 3u);
            uint8_t z1 = (uint8_t)(next_u32(&rng) & 3u);
            zp[i] = (uint8_t)(z0 | (z1 << 4));
        }
        for (int aff = 0; aff < 2; aff++) {
            memset(cb.contents, 0xFF, (size_t)m * n * 2u);
            CHECK(bm_gpu_qgemm_run(gpu, m, n, k, gs, ab, wb, sb,
                                   aff ? zb : nil, cb, NULL) == BM_OK);
            verify_w4a16(ab.contents, wb.contents, sb.contents,
                         aff ? zb.contents : NULL, cb.contents, m, n, k, gs,
                         k <= 1024u ? 1 : 0, "gpu_tier_exact");
        }

        // Fractional acc_f32 pass on the same boundary shape
        fill_frac_f16(ab.contents, (size_t)m * k, 0xf100u + (uint32_t)s);
        fill_random_w4(wb.contents, sb.contents, zb.contents, n, k, gs,
                       0xf200u + (uint32_t)s);
        for (int aff = 0; aff < 2; aff++) {
            memset(cb.contents, 0xFF, (size_t)m * n * 2u);
            CHECK(bm_gpu_qgemm_run(gpu, m, n, k, gs, ab, wb, sb,
                                   aff ? zb : nil, cb, NULL) == BM_OK);
            verify_w4a16(ab.contents, wb.contents, sb.contents,
                         aff ? zb.contents : NULL, cb.contents, m, n, k, gs, 0,
                         "gpu_tier_frac");
        }
    }

    // Strict float32 canceling-sum test across all GPU tiers (M = 1,4,8,16,32,64)
    // plus M=1 K=4096 (tg=128) and M=16 N=32769 (1-sg wide-N tier):
    // First 2048 products = +32.0 (sum = +65536 > FP16 max 65504), next 2048 =
    // -32.0, with a[0] = 4.25 -> exact net sum = +2.0 (overflows if half acc!).
    const uint32_t cancel_ms[6] = {1u, 4u, 8u, 16u, 32u, 64u};
    for (int ci = 0; ci < 6; ci++) {
        uint32_t m = cancel_ms[ci];
        uint32_t n = (m == 1u) ? 513u : 65u;
        uint32_t k = 4096u;
        uint32_t gs = 64u;
        id<MTLBuffer> ab = alloc_shared(dev, (size_t)m * k * 2u);
        id<MTLBuffer> wb = alloc_shared(dev, bm_qgemm_w_bytes(n, k));
        id<MTLBuffer> sb =
            alloc_shared(dev, bm_qgemm_scales_count(n, k, gs) * 2u);
        id<MTLBuffer> zb = alloc_shared(dev, bm_qgemm_zeros_bytes(n, k, gs));
        id<MTLBuffer> cb = alloc_shared(dev, (size_t)m * n * 2u);
        uint16_t *ap = ab.contents;
        for (uint32_t r = 0; r < m; r++) {
            for (uint32_t p = 0; p < 2048u; p++) {
                ap[(size_t)r * k + p] = f32_to_f16_bits(4.0f);
            }
            for (uint32_t p = 2048u; p < k; p++) {
                ap[(size_t)r * k + p] = f32_to_f16_bits(-4.0f);
            }
            ap[(size_t)r * k] = f32_to_f16_bits(4.25f);
        }
        memset(wb.contents, 0x88u, bm_qgemm_w_bytes(n, k));
        uint16_t *sp = sb.contents;
        for (size_t i = 0; i < bm_qgemm_scales_count(n, k, gs); i++) {
            sp[i] = f32_to_f16_bits(1.0f);
        }
        memset(zb.contents, 0x00u, bm_qgemm_zeros_bytes(n, k, gs));
        memset(cb.contents, 0xFF, (size_t)m * n * 2u);
        CHECK(bm_gpu_qgemm_run(gpu, m, n, k, gs, ab, wb, sb, zb, cb, NULL) ==
              BM_OK);
        const uint16_t *cp = cb.contents;
        for (uint32_t r = 0; r < m; r++) {
            float g0 = f16_bits_to_f32(cp[(size_t)r * n]);
            float gl = f16_bits_to_f32(cp[(size_t)r * n + (n - 1u)]);
            CHECK(isfinite(g0) && fabsf(g0 - 2.0f) == 0.0f);
            CHECK(isfinite(gl) && fabsf(gl - 2.0f) == 0.0f);
        }
    }

    // Large-N 128k LM-head sanity & MPSGraph parity (M = 1, 8, 16), plus
    // odd N = 32769 exercising the 1-sg wide-N 16x32 tier & 64-bit indexing.
    const uint32_t lm_shapes[][4] = {
        {1, 128256, 2048, 64},
        {8, 128256, 2048, 64},
        {16, 32769, 128, 64},
    };
    for (size_t s = 0; s < sizeof lm_shapes / sizeof lm_shapes[0]; s++) {
        uint32_t m = lm_shapes[s][0];
        uint32_t n = lm_shapes[s][1];
        uint32_t k = lm_shapes[s][2];
        uint32_t gs = lm_shapes[s][3];
        uint32_t ng = k / gs;
        id<MTLBuffer> ab = alloc_shared(dev, (size_t)m * k * 2u);
        id<MTLBuffer> wb = alloc_shared(dev, bm_qgemm_w_bytes(n, k));
        id<MTLBuffer> sb =
            alloc_shared(dev, bm_qgemm_scales_count(n, k, gs) * 2u);
        id<MTLBuffer> zb = alloc_shared(dev, bm_qgemm_zeros_bytes(n, k, gs));
        id<MTLBuffer> cb_ours = alloc_shared(dev, (size_t)m * n * 2u);
        id<MTLBuffer> cb_mps = alloc_shared(dev, (size_t)m * n * 2u);
        CHECK(ab && wb && sb && zb && cb_ours && cb_mps);

        fill_frac_f16(ab.contents, (size_t)m * k, 0xa100u + (uint32_t)s);
        // Fast word-granularity deterministic fill for large 125 MiB weight matrices
        uint32_t rng = 0xa200u + (uint32_t)s;
        size_t wbytes = bm_qgemm_w_bytes(n, k);
        uint32_t *w32 = wb.contents;
        for (size_t i = 0; i < wbytes / 4u; i++) {
            w32[i] = next_u32(&rng);
        }
        uint8_t *w8 = wb.contents;
        for (size_t i = (wbytes / 4u) * 4u; i < wbytes; i++) {
            w8[i] = (uint8_t)(next_u32(&rng) & 0xFFu);
        }
        uint16_t *sp = sb.contents;
        size_t scnt = bm_qgemm_scales_count(n, k, gs);
        for (size_t i = 0; i < scnt; i++) {
            sp[i] = f32_to_f16_bits((float)((next_u32(&rng) & 31u) + 1u) / 256.0f);
        }
        uint8_t *zp = zb.contents;
        size_t zbytes = bm_qgemm_zeros_bytes(n, k, gs);
        for (size_t i = 0; i < zbytes; i++) {
            zp[i] = (uint8_t)(next_u32(&rng) & 0xFFu);
        }

        memset(cb_ours.contents, 0xFF, (size_t)m * n * 2u);
        CHECK(bm_gpu_qgemm_run(gpu, m, n, k, gs, ab, wb, sb, zb, cb_ours,
                               NULL) == BM_OK);
        verify_w4a16(ab.contents, wb.contents, sb.contents, zb.contents,
                     cb_ours.contents, m, n, k, gs, 0, "gpu_lm_head");

        // Explicitly verify tail columns (n-1, n-2, n/2) and MPSGraph parity
        @autoreleasepool {
            MPSGraph *g = [MPSGraph new];
            MPSGraphTensor *at = [g placeholderWithShape:@[ @(m), @(k) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *wt = [g placeholderWithShape:@[ @(n), @(k) ]
                                                dataType:MPSDataTypeUInt4
                                                    name:nil];
            MPSGraphTensor *st = [g placeholderWithShape:@[ @(n), @(ng) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *zt = [g placeholderWithShape:@[ @(n), @(ng) ]
                                                dataType:MPSDataTypeUInt4
                                                    name:nil];
            MPSGraphTensor *wd = [g dequantizeTensor:wt
                                         scaleTensor:st
                                     zeroPointTensor:zt
                                            dataType:MPSDataTypeFloat16
                                                name:nil];
            MPSGraphTensor *wtr = [g transposeTensor:wd
                                           dimension:0
                                       withDimension:1
                                                name:nil];
            MPSGraphTensor *ct =
                [g matrixMultiplicationWithPrimaryTensor:at
                                         secondaryTensor:wtr
                                                    name:nil];
            id<MTLCommandBuffer> raw = [q commandBuffer];
            MPSCommandBuffer *cb =
                [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
            [g encodeToCommandBuffer:cb
                               feeds:@{
                                   at : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:ab
                                                   shape:@[ @(m), @(k) ]
                                                dataType:MPSDataTypeFloat16],
                                   wt : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:wb
                                                   shape:@[ @(n), @(k) ]
                                                dataType:MPSDataTypeUInt4],
                                   st : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:sb
                                                   shape:@[ @(n), @(ng) ]
                                                dataType:MPSDataTypeFloat16],
                                   zt : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:zb
                                                   shape:@[ @(n), @(ng) ]
                                                dataType:MPSDataTypeUInt4],
                               }
                    targetOperations:nil
                   resultsDictionary:@{
                       ct : [[MPSGraphTensorData alloc]
                           initWithMTLBuffer:cb_mps
                                       shape:@[ @(m), @(n) ]
                                    dataType:MPSDataTypeFloat16]
                   }
                 executionDescriptor:nil];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted);
        }
        const uint16_t *go = cb_ours.contents;
        const uint16_t *gm = cb_mps.contents;
        const uint32_t probe_cols[6] = {0u, 1u, n / 2u, n - 33u, n - 2u, n - 1u};
        for (uint32_t r = 0; r < m; r++) {
            for (int pi = 0; pi < 6; pi++) {
                size_t idx = (size_t)r * n + probe_cols[pi];
                float vo = f16_bits_to_f32(go[idx]);
                float vm = f16_bits_to_f32(gm[idx]);
                CHECK(isfinite(vo) && isfinite(vm));
                CHECK(fabsf(vo - vm) <= 1e-2f + 1e-2f * fabsf(vm));
            }
        }
    }

    bm_gpu_qgemm_free(gpu);
}

typedef struct gpu_tsan_gate {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int arrived;
    int total;
} gpu_tsan_gate;

static void gpu_gate_wait(gpu_tsan_gate *g)
{
    pthread_mutex_lock(&g->mu);
    g->arrived++;
    if (g->arrived >= g->total) {
        pthread_cond_broadcast(&g->cv);
    } else {
        while (g->arrived < g->total) {
            pthread_cond_wait(&g->cv, &g->mu);
        }
    }
    pthread_mutex_unlock(&g->mu);
}

typedef struct gpu_tsan_worker_ctx {
    uint32_t id;
    bm_gpu_qgemm *gpu;
    id<MTLDevice> __unsafe_unretained dev;
    id<MTLCommandQueue> __unsafe_unretained q;
    gpu_tsan_gate *gate;
    uint32_t m, n, k, gs;
    int affine;
    int ok;
} gpu_tsan_worker_ctx;

static void *gpu_tsan_worker_fn(void *arg)
{
    gpu_tsan_worker_ctx *ctx = arg;
    @autoreleasepool {
        const uint32_t m = ctx->m, n = ctx->n, k = ctx->k, gs = ctx->gs;
        id<MTLBuffer> ab = alloc_shared(ctx->dev, (size_t)m * k * 2u);
        id<MTLBuffer> wb = alloc_shared(ctx->dev, bm_qgemm_w_bytes(n, k));
        id<MTLBuffer> sb =
            alloc_shared(ctx->dev, bm_qgemm_scales_count(n, k, gs) * 2u);
        id<MTLBuffer> zb =
            ctx->affine ? alloc_shared(ctx->dev, bm_qgemm_zeros_bytes(n, k, gs))
                        : nil;
        id<MTLBuffer> cb = alloc_shared(ctx->dev, (size_t)m * n * 2u);
        if (!ab || !wb || !sb || (ctx->affine && !zb) || !cb) {
            ctx->ok = 0;
            return NULL;
        }
        fill_frac_f16(ab.contents, (size_t)m * k, 0xd100u + ctx->id * 13u);
        fill_random_w4(wb.contents, sb.contents,
                       ctx->affine ? zb.contents : NULL, n, k, gs,
                       0xd200u + ctx->id * 29u);

        // Synchronize all threads so they race into lazy build_pipeline_set
        // simultaneously without any prior bm_gpu_qgemm_prepare call.
        gpu_gate_wait(ctx->gate);

        ctx->ok = 1;
        for (int iter = 0; iter < 4; iter++) {
            id<MTLCommandBuffer> cmd = [ctx->q commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cmd != nil ? [cmd computeCommandEncoder] : nil;
            if (enc == nil) {
                ctx->ok = 0;
                break;
            }
            bm_status st = bm_gpu_qgemm_encode(ctx->gpu, enc, m, n, k, gs, ab,
                                               wb, sb, zb, cb);
            [enc endEncoding];
            if (st != BM_OK) {
                ctx->ok = 0;
                break;
            }
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                ctx->ok = 0;
                break;
            }
            // Spot-check corners locally without touching shared failure state.
            const uint16_t *ap = ab.contents;
            const uint8_t *wp = wb.contents;
            const uint16_t *sp = sb.contents;
            const uint8_t *zp = ctx->affine ? zb.contents : NULL;
            const uint16_t *cp = cb.contents;
            const uint32_t ng = k / gs;
            for (uint32_t s = 0; s < 4u; s++) {
                uint32_t r = (s & 1u) ? (m - 1u) : 0u;
                uint32_t col = (s & 2u) ? (n - 1u) : 0u;
                double ref = 0.0, mag = 0.0;
                for (uint32_t p = 0; p < k; p++) {
                    float av = f16_bits_to_f32(ap[(size_t)r * k + p]);
                    uint8_t wbv = wp[(size_t)col * (k / 2u) + (p / 2u)];
                    int qv = (p & 1u) ? ((wbv >> 4) & 0x0F) : (wbv & 0x0F);
                    size_t zi = (size_t)col * ng + (p / gs);
                    int zv = zp != NULL
                                 ? ((zi & 1u) ? ((zp[zi >> 1] >> 4) & 0x0F)
                                              : (zp[zi >> 1] & 0x0F))
                                 : 0;
                    _Float16 sv;
                    memcpy(&sv, &sp[zi], sizeof sv);
                    double term = (double)av * (double)(sv * (_Float16)(qv - zv));
                    ref += term;
                    mag += fabs(term);
                }
                float got = f16_bits_to_f32(cp[(size_t)r * n + col]);
                double tol = (double)k * U_F32 * mag + U_F16 * fabs(ref);
                if (!isfinite(got) || fabs((double)got - ref) > tol) {
                    ctx->ok = 0;
                    break;
                }
            }
            if (!ctx->ok) {
                break;
            }
        }
    }
    return NULL;
}

static void test_hw_gpu_concurrent_shared_handle(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    // Wave 1: 6 threads race simultaneously into the exact same cold
    // (gs=64, has_zeros=1) pipeline set WITHOUT any prior bm_gpu_qgemm_prepare.
    for (int wave = 0; wave < 2; wave++) {
        bm_gpu_qgemm *gpu = NULL;
        CHECK(bm_gpu_qgemm_create(dev, q, &gpu, NULL, 0) == BM_OK);
        CHECK(gpu != NULL);

        gpu_tsan_gate gate = {PTHREAD_MUTEX_INITIALIZER,
                              PTHREAD_COND_INITIALIZER, 0, 6};
        gpu_tsan_worker_ctx ctxs[6] = {
            {0, gpu, dev, q, &gate, 1, 65, 128, wave == 0 ? 64u : 32u,
             wave == 0 ? 1 : 0, 0},
            {1, gpu, dev, q, &gate, 3, 67, 192, wave == 0 ? 64u : 32u, 1, 0},
            {2, gpu, dev, q, &gate, 7, 129, 128, 64u, wave == 0 ? 1 : 0, 0},
            {3, gpu, dev, q, &gate, 13, 131, 192, 64u, 1, 0},
            {4, gpu, dev, q, &gate, 29, 137, 256, wave == 0 ? 64u : 128u,
             wave == 0 ? 1 : 0, 0},
            {5, gpu, dev, q, &gate, 65, 131, 256, wave == 0 ? 64u : 128u, 1, 0},
        };
        pthread_t th[6];
        for (int i = 0; i < 6; i++) {
            CHECK(pthread_create(&th[i], NULL, gpu_tsan_worker_fn, &ctxs[i]) ==
                  0);
        }
        for (int i = 0; i < 6; i++) {
            CHECK(pthread_join(th[i], NULL) == 0);
            CHECK(ctxs[i].ok == 1);
        }
        pthread_mutex_destroy(&gate.mu);
        pthread_cond_destroy(&gate.cv);
        bm_gpu_qgemm_free(gpu);
    }
}

static void test_hw_hetero_and_private_rejection(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    // 1. Accuracy across splits (0, m, balanced, odd partial, aligned partial),
    // gs=32/64/128, symmetric & affine.
    const uint32_t shapes[][4] = {
        {129, 131, 192, 64},
        {257, 259, 256, 32},
        {513, 515, 256, 128},
    };
    for (size_t s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
        uint32_t m = shapes[s][0];
        uint32_t n = shapes[s][1];
        uint32_t k = shapes[s][2];
        uint32_t gs = shapes[s][3];
        id<MTLBuffer> ab = alloc_shared(dev, (size_t)m * k * 2u);
        id<MTLBuffer> wb = alloc_shared(dev, bm_qgemm_w_bytes(n, k));
        id<MTLBuffer> sb =
            alloc_shared(dev, bm_qgemm_scales_count(n, k, gs) * 2u);
        id<MTLBuffer> zb = alloc_shared(dev, bm_qgemm_zeros_bytes(n, k, gs));
        id<MTLBuffer> cb = alloc_shared(dev, (size_t)m * n * 2u);
        fill_frac_f16(ab.contents, (size_t)m * k, 0xb01u + (uint32_t)s);
        fill_random_w4(wb.contents, sb.contents, zb.contents, n, k, gs,
                       0xc01u + (uint32_t)s);

        for (int aff = 0; aff < 2; aff++) {
            bm_qgemm_hetero *het = NULL;
            char msg[256] = "";
            CHECK(bm_qgemm_hetero_create(dev, q, m, n, k, gs, aff, &het, msg,
                                         sizeof msg) == BM_OK);
            CHECK(het != NULL);
            const uint32_t splits[5] = {
                0u, m, BM_QGEMM_HETERO_BALANCE, 64u, 33u,
            };
            for (int si = 0; si < 5; si++) {
                memset(cb.contents, 0xFF, (size_t)m * n * 2u);
                bm_qgemm_hetero_call call = {0};
                CHECK(bm_qgemm_hetero_run(het, ab, wb, sb, aff ? zb : nil, cb,
                                          splits[si], &call) == BM_OK);
                CHECK(call.gpu_rows + call.cpu_rows == m);
                verify_w4a16(ab.contents, wb.contents, sb.contents,
                             aff ? zb.contents : NULL, cb.contents, m, n, k, gs,
                             0, "hetero_split");
            }
            CHECK(bm_qgemm_hetero_gpu_rate(het) > 0.0);
            CHECK(bm_qgemm_hetero_cpu_rate(het) > 0.0);
            CHECK(bm_qgemm_hetero_split(het) <= m);
            // Out-of-range gpu_rows rejected.
            CHECK(bm_qgemm_hetero_run(het, ab, wb, sb, aff ? zb : nil, cb,
                                      m + 1u, NULL) == BM_ERR_ARG);
            bm_qgemm_hetero_free(het);
        }
    }

    // 2. Explicit MTLResourceStorageModePrivate rejection on EVERY operand
    // (A, W_q, scales, zeros, C), for BOTH tiny (< 16 KiB) and large buffers,
    // and across ALL splits (including CPU-only gpu_rows=0!).
    const uint32_t priv_shapes[2][4] = {
        {16, 32, 64, 64},   // < 16 KiB buffers (A=2KiB, W=1KiB, S=64B, Z=16B, C=1KiB)
        {128, 128, 256, 64}, // > 16 KiB buffers
    };
    for (int ps = 0; ps < 2; ps++) {
        uint32_t m = priv_shapes[ps][0];
        uint32_t n = priv_shapes[ps][1];
        uint32_t k = priv_shapes[ps][2];
        uint32_t gs = priv_shapes[ps][3];
        id<MTLBuffer> sa = alloc_shared(dev, (size_t)m * k * 2u);
        id<MTLBuffer> sw = alloc_shared(dev, bm_qgemm_w_bytes(n, k));
        id<MTLBuffer> ss =
            alloc_shared(dev, bm_qgemm_scales_count(n, k, gs) * 2u);
        id<MTLBuffer> sz = alloc_shared(dev, bm_qgemm_zeros_bytes(n, k, gs));
        id<MTLBuffer> sc = alloc_shared(dev, (size_t)m * n * 2u);

        id<MTLBuffer> pa =
            [dev newBufferWithLength:(size_t)m * k * 2u
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pw =
            [dev newBufferWithLength:bm_qgemm_w_bytes(n, k)
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> ps_buf =
            [dev newBufferWithLength:bm_qgemm_scales_count(n, k, gs) * 2u
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pz =
            [dev newBufferWithLength:bm_qgemm_zeros_bytes(n, k, gs)
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pc =
            [dev newBufferWithLength:(size_t)m * n * 2u
                             options:MTLResourceStorageModePrivate];

        bm_qgemm_hetero *het = NULL;
        CHECK(bm_qgemm_hetero_create(dev, q, m, n, k, gs, 1, &het, NULL, 0) ==
              BM_OK);
        const uint32_t splits[4] = {0u, m, BM_QGEMM_HETERO_BALANCE, m / 2u};
        for (int si = 0; si < 4; si++) {
            uint32_t sp = splits[si];
            CHECK(bm_qgemm_hetero_run(het, pa, sw, ss, sz, sc, sp, NULL) ==
                  BM_ERR_ARG);
            CHECK(bm_qgemm_hetero_run(het, sa, pw, ss, sz, sc, sp, NULL) ==
                  BM_ERR_ARG);
            CHECK(bm_qgemm_hetero_run(het, sa, sw, ps_buf, sz, sc, sp, NULL) ==
                  BM_ERR_ARG);
            CHECK(bm_qgemm_hetero_run(het, sa, sw, ss, pz, sc, sp, NULL) ==
                  BM_ERR_ARG);
            CHECK(bm_qgemm_hetero_run(het, sa, sw, ss, sz, pc, sp, NULL) ==
                  BM_ERR_ARG);
            CHECK(bm_qgemm_hetero_run(het, sa, sw, ss, nil, sc, sp, NULL) ==
                  BM_ERR_ARG);
        }
        bm_qgemm_hetero_free(het);

        // Symmetric engine must also reject a private non-nil zeros buffer.
        bm_qgemm_hetero *het_sym = NULL;
        CHECK(bm_qgemm_hetero_create(dev, q, m, n, k, gs, 0, &het_sym, NULL,
                                     0) == BM_OK);
        CHECK(bm_qgemm_hetero_run(het_sym, sa, sw, ss, pz, sc, 0u, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_qgemm_hetero_run(het_sym, sa, sw, ss, nil, sc, 0u, NULL) ==
              BM_OK);
        bm_qgemm_hetero_free(het_sym);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (dev == nil || q == nil) {
                return 77;
            }
            test_hw_mpsgraph_dequant_parity(dev, q);
            test_hw_gpu_and_mps_matmul_parity(dev, q);
            test_hw_gpu_concurrent_shared_handle(dev, q);
            test_hw_hetero_and_private_rejection(dev, q);
        }
        return failures == 0 ? 0 : 1;
    }
    test_args_and_helpers();
    test_cpu_shapes_and_exact();
    test_concurrent_tsan_stress();
    return failures == 0 ? 0 : 1;
}
