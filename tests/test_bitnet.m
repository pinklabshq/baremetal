// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <arm_sme.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/bitnet.h>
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

#define CANARY 32u
#define CANARY_I32 ((int32_t)0x5a5a5a5a)
#define CANARY_F32_BITS 0x7fc01234u
#define DIRTY_TAIL 0xdeadbeefu

static uint32_t rng_next(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void fill_a8(int8_t *a, size_t n, uint32_t *rng)
{
    for (size_t i = 0; i < n; i++) {
        a[i] = (int8_t)((int)(rng_next(rng) & 255u) - 128);
    }
}

static void fill_a4(int8_t *a, size_t n, uint32_t *rng)
{
    for (size_t i = 0; i < n; i++) {
        a[i] = (int8_t)((int)(rng_next(rng) & 15u) - 8);
    }
}

static void fill_ternary(int8_t *w, size_t n, uint32_t *rng)
{
    for (size_t i = 0; i < n; i++) {
        w[i] = (int8_t)((int)(rng_next(rng) % 3u) - 1);
    }
}

static void poison_tail_bits(uint32_t *w_pos, uint32_t *w_neg, uint32_t n,
                             uint32_t k, uint32_t ldw)
{
    const uint32_t rem = k & 31u;
    if (rem == 0u || k == 0u) {
        return;
    }
    const size_t last = bm_bitnet_k_words(k) - 1u;
    const uint32_t hi_mask = ~((1u << rem) - 1u);
    for (uint32_t j = 0; j < n; j++) {
        w_pos[(size_t)j * ldw + last] |= (DIRTY_TAIL & hi_mask);
        w_neg[(size_t)j * ldw + last] |= ((~DIRTY_TAIL) & hi_mask);
    }
}

static int32_t ref_dot_i64(const int8_t *a_row, const int8_t *w_row, uint32_t k)
{
    int64_t acc = 0;
    for (uint32_t p = 0; p < k; p++) {
        acc += (int64_t)a_row[p] * (int64_t)w_row[p];
    }
    return (int32_t)acc;
}

// ============================================================================
// 1. Direct hardware verification of 4-tile-in-ZA BMOPA/BMOPS W1.58A4 identity
// ============================================================================

__arm_locally_streaming __arm_new("za")
static void hw_probe_4tile_bmopa(const uint32_t ap[4][16],
                                 const uint32_t wp[16], const uint32_t wn[16],
                                 const int32_t wsum[16], int32_t out[16][16])
{
    const svbool_t all = svptrue_b32();
    const svint32_t none = svundef_s32();
    svzero_za();
    const svuint32_t va0 = svld1_u32(all, ap[0]);
    const svuint32_t va1 = svld1_u32(all, ap[1]);
    const svuint32_t va2 = svld1_u32(all, ap[2]);
    const svuint32_t va3 = svld1_u32(all, ap[3]);
    const svuint32_t vwp = svld1_u32(all, wp);
    const svuint32_t vwn = svld1_u32(all, wn);
    svbmopa_za32_u32_m(0, all, all, va0, vwp);
    svbmopa_za32_u32_m(1, all, all, va1, vwp);
    svbmopa_za32_u32_m(2, all, all, va2, vwp);
    svbmopa_za32_u32_m(3, all, all, va3, vwp);
    svbmops_za32_u32_m(0, all, all, va0, vwn);
    svbmops_za32_u32_m(1, all, all, va1, vwn);
    svbmops_za32_u32_m(2, all, all, va2, vwn);
    svbmops_za32_u32_m(3, all, all, va3, vwn);
    const svint32_t vs = svld1_s32(all, wsum);
    for (uint32_t r = 0; r < 16u; r++) {
        const svint32_t d0 = svread_hor_za32_s32_m(none, all, 0, r);
        const svint32_t d1 = svread_hor_za32_s32_m(none, all, 1, r);
        const svint32_t d2 = svread_hor_za32_s32_m(none, all, 2, r);
        const svint32_t d3 = svread_hor_za32_s32_m(none, all, 3, r);
        svint32_t s = svadd_s32_x(all, d0, svlsl_n_s32_x(all, d1, 1));
        s = svadd_s32_x(all, s, svlsl_n_s32_x(all, d2, 2));
        s = svsub_s32_x(all, s, svlsl_n_s32_x(all, d3, 3));
        s = svasr_n_s32_x(all, svsub_s32_x(all, s, vs), 1);
        svst1_s32(all, out[r], s);
    }
}

static void test_hw_4tile_algebra(void)
{
    if (!bm_sme_bi32_present()) {
        return;
    }
    // Exhaustively cover all 16 values of a in [-8, +7] across rows 0..15
    // and all 3 values of w in {-1, 0, +1} + mixed patterns across cols 0..15.
    uint32_t ap[4][16] = {{0}};
    uint32_t wp[16] = {0}, wn[16] = {0};
    int32_t wsum[16] = {0};
    int8_t a_val[16][32];
    int8_t w_val[16][32];
    uint32_t rng = 0x71a1u;

    for (uint32_t i = 0; i < 16u; i++) {
        for (uint32_t k = 0; k < 32u; k++) {
            const int8_t av = (k < 16u) ? (int8_t)((int)i - 8)
                                        : (int8_t)((int)(rng_next(&rng) & 15u) - 8);
            a_val[i][k] = av;
            const uint32_t u = (uint32_t)(uint8_t)av;
            for (uint32_t b = 0; b < 4u; b++) {
                ap[b][i] |= ((u >> b) & 1u) << k;
            }
        }
    }
    for (uint32_t j = 0; j < 16u; j++) {
        int32_t sum = 0;
        for (uint32_t k = 0; k < 32u; k++) {
            int8_t wv;
            if (j == 0u) {
                wv = 1;
            } else if (j == 1u) {
                wv = -1;
            } else if (j == 2u) {
                wv = 0;
            } else if (k >= 25u) {
                // Verify padded zero tail bits contribute identically 0.
                wv = 0;
            } else {
                wv = (int8_t)((int)(rng_next(&rng) % 3u) - 1);
            }
            w_val[j][k] = wv;
            if (wv == 1) {
                wp[j] |= (1u << k);
            } else if (wv == -1) {
                wn[j] |= (1u << k);
            }
            sum += wv;
        }
        wsum[j] = sum;
    }

    int32_t out[16][16];
    memset(out, 0x55, sizeof out);
    hw_probe_4tile_bmopa(ap, wp, wn, wsum, out);
    for (uint32_t i = 0; i < 16u; i++) {
        for (uint32_t j = 0; j < 16u; j++) {
            const int32_t want = ref_dot_i64(a_val[i], w_val[j], 32u);
            CHECK(out[i][j] == want);
        }
    }
}

// ============================================================================
// 2. Pack / unpack & argument validation tests
// ============================================================================

static void test_pack_unpack_and_validation(void)
{
    CHECK(bm_bitnet_k_words(0u) == 0u);
    CHECK(bm_bitnet_k_words(1u) == 1u);
    CHECK(bm_bitnet_k_words(31u) == 1u);
    CHECK(bm_bitnet_k_words(32u) == 1u);
    CHECK(bm_bitnet_k_words(33u) == 2u);
    CHECK(bm_bitnet_k_words(4096u) == 128u);

    const uint32_t ks[] = {1u, 7u, 31u, 32u, 33u, 63u, 64u, 65u, 129u};
    uint32_t rng = 0x7102u;
    for (size_t ki = 0; ki < sizeof ks / sizeof ks[0]; ki++) {
        const uint32_t n = 19u;
        const uint32_t k = ks[ki];
        const uint32_t ldw_i8 = k + 5u;
        const uint32_t kw = (uint32_t)bm_bitnet_k_words(k);
        const uint32_t ldw_w = kw + 2u;
        int8_t *src = calloc((size_t)n * ldw_i8, 1);
        int8_t *dst = calloc((size_t)n * ldw_i8, 1);
        uint32_t *wp = malloc((size_t)n * ldw_w * sizeof(uint32_t));
        uint32_t *wn = malloc((size_t)n * ldw_w * sizeof(uint32_t));
        int32_t *ws = calloc(n, sizeof(int32_t));
        CHECK(src && dst && wp && wn && ws);
        memset(wp, 0xFF, (size_t)n * ldw_w * sizeof(uint32_t));
        memset(wn, 0xFF, (size_t)n * ldw_w * sizeof(uint32_t));
        for (uint32_t j = 0; j < n; j++) {
            fill_ternary(src + (size_t)j * ldw_i8, k, &rng);
        }
        CHECK(bm_bitnet_pack_ternary(n, k, src, ldw_i8, wp, wn, ldw_w, ws) ==
              BM_OK);
        // Check unused tail bits were strictly zeroed.
        if ((k & 31u) != 0u) {
            const uint32_t hi = ~((1u << (k & 31u)) - 1u);
            for (uint32_t j = 0; j < n; j++) {
                CHECK((wp[(size_t)j * ldw_w + kw - 1u] & hi) == 0u);
                CHECK((wn[(size_t)j * ldw_w + kw - 1u] & hi) == 0u);
            }
        }
        // Check w_sum matches exact sum.
        for (uint32_t j = 0; j < n; j++) {
            int32_t s = 0;
            for (uint32_t p = 0; p < k; p++) {
                s += src[(size_t)j * ldw_i8 + p];
            }
            CHECK(ws[j] == s);
        }
        // Poison unused tail bits before unpack to verify defensive masking.
        poison_tail_bits(wp, wn, n, k, ldw_w);
        CHECK(bm_bitnet_unpack_ternary(n, k, wp, wn, ldw_w, dst, ldw_i8) ==
              BM_OK);
        for (uint32_t j = 0; j < n; j++) {
            CHECK(memcmp(src + (size_t)j * ldw_i8, dst + (size_t)j * ldw_i8,
                         k) == 0);
        }
        // Overlapping active bit must fail BM_ERR_ARG without writing dst.
        uint32_t saved_p = wp[0];
        uint32_t saved_n = wn[0];
        wp[0] |= 1u;
        wn[0] |= 1u;
        memset(dst, 0x33, (size_t)n * ldw_i8);
        CHECK(bm_bitnet_unpack_ternary(n, k, wp, wn, ldw_w, dst, ldw_i8) ==
              BM_ERR_ARG);
        CHECK(dst[0] == 0x33);
        wp[0] = saved_p;
        wn[0] = saved_n;

        // Invalid ternary input (+2, -2) must fail BM_ERR_ARG leaving outputs untouched.
        int8_t saved_v = src[k - 1u];
        src[k - 1u] = 2;
        uint32_t before = wp[0];
        CHECK(bm_bitnet_pack_ternary(n, k, src, ldw_i8, wp, wn, ldw_w, ws) ==
              BM_ERR_ARG);
        CHECK(wp[0] == before);
        src[k - 1u] = -2;
        CHECK(bm_bitnet_pack_ternary(n, k, src, ldw_i8, wp, wn, ldw_w, ws) ==
              BM_ERR_ARG);
        src[k - 1u] = saved_v;

        // A4 plane pack + range validation.
        const uint32_t m = 13u;
        const uint32_t lda = k + 3u;
        int8_t *a = calloc((size_t)m * lda, 1);
        uint32_t *ap = calloc(4u * (size_t)m * ldw_w, sizeof(uint32_t));
        for (uint32_t i = 0; i < m; i++) {
            fill_a4(a + (size_t)i * lda, k, &rng);
        }
        CHECK(bm_bitnet_pack_a4_planes(m, k, a, lda, ap, ldw_w) == BM_OK);
        for (uint32_t i = 0; i < m; i++) {
            for (uint32_t p = 0; p < k; p++) {
                const size_t w = p >> 5;
                const uint32_t b = p & 31u;
                int v = 0;
                for (uint32_t pl = 0; pl < 4u; pl++) {
                    const uint32_t bit =
                        (ap[((size_t)pl * m + i) * ldw_w + w] >> b) & 1u;
                    v += (pl == 3u) ? -(int)(bit << 3) : (int)(bit << pl);
                }
                CHECK(v == (int)a[(size_t)i * lda + p]);
            }
        }
        // Out-of-range +8 and -9 must fail BM_ERR_ARG leaving ap untouched.
        const uint32_t ap0 = ap[0];
        a[k - 1u] = 8;
        CHECK(bm_bitnet_pack_a4_planes(m, k, a, lda, ap, ldw_w) == BM_ERR_ARG);
        CHECK(ap[0] == ap0);
        a[k - 1u] = -9;
        CHECK(bm_bitnet_pack_a4_planes(m, k, a, lda, ap, ldw_w) == BM_ERR_ARG);
        free(src);
        free(dst);
        free(wp);
        free(wn);
        free(ws);
        free(a);
        free(ap);
    }

    // CPU API validation (null pointers, bad strides, bad thread count, k=0, m=0).
    int8_t a1[4] = {1, -1, 0, 1};
    uint32_t w1[1] = {1u}, wn1[1] = {2u};
    int32_t c1[4] = {CANARY_I32, CANARY_I32, CANARY_I32, CANARY_I32};
    float cf1[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    CHECK(bm_sme_bitnet_w158a8_i32(1, 1, 4, NULL, 4, w1, wn1, 1, c1, 1, 0) ==
          BM_ERR_ARG);
    CHECK(bm_sme_bitnet_w158a8_i32(1, 1, 4, a1, 3, w1, wn1, 1, c1, 1, 0) ==
          BM_ERR_ARG);
    CHECK(bm_sme_bitnet_w158a8_i32(1, 1, 4, a1, 4, w1, wn1, 0, c1, 1, 0) ==
          BM_ERR_ARG);
    CHECK(bm_sme_bitnet_w158a8_i32(1, 1, 4, a1, 4, w1, wn1, 1, c1, 0, 0) ==
          BM_ERR_ARG);
    CHECK(bm_sme_bitnet_w158a8_i32(1, 1, 4, a1, 4, w1, wn1, 1, c1, 1,
                                   BM_BITNET_MAX_THREADS + 1u) == BM_ERR_RANGE);
    CHECK(c1[0] == CANARY_I32);
    CHECK(bm_sme_bitnet_w158a4_i32(1, 1, 4, NULL, 4, w1, wn1, 1, NULL, c1, 1,
                                   0) == BM_ERR_ARG);
    CHECK(bm_sme_bitnet_w158a4_f32(1, 1, 4, a1, 4, w1, wn1, 1, NULL, NULL, 1.0f,
                                   NULL, 1, 0) == BM_ERR_ARG);
    CHECK(bm_sme_bitnet_w158a8_i32(0, 4, 4, NULL, 4, NULL, NULL, 1, NULL, 4,
                                   0) == BM_OK);
    CHECK(bm_sme_bitnet_w158a8_i32(2, 2, 0, NULL, 0, NULL, NULL, 0, c1, 2, 0) ==
          BM_OK);
    CHECK(c1[0] == 0 && c1[1] == 0 && c1[2] == 0 && c1[3] == 0);
    CHECK(bm_sme_bitnet_w158a4_f32(2, 2, 0, NULL, 0, NULL, NULL, 0, NULL, NULL,
                                   2.5f, cf1, 2, 0) == BM_OK);
    CHECK(cf1[0] == 0.0f && cf1[3] == 0.0f);
}

// ============================================================================
// 3. Exhaustive CPU SME2 + NEON accuracy, dirty tail, strides, canaries, extremes
// ============================================================================

static void check_cpu_case(uint32_t m, uint32_t n, uint32_t k, uint32_t extra_a,
                           uint32_t extra_w, uint32_t extra_c, int extreme_mode,
                           uint32_t threads, uint32_t *rng)
{
    const uint32_t lda = k + extra_a;
    const uint32_t kw = (uint32_t)bm_bitnet_k_words(k);
    const uint32_t ldw = kw + extra_w;
    const uint32_t ldc = n + extra_c;

    int8_t *a8 = calloc((size_t)m * lda + 64u, 1);
    int8_t *a4 = calloc((size_t)m * lda + 64u, 1);
    int8_t *w_i8 = calloc((size_t)n * k + 64u, 1);
    uint32_t *wp = calloc((size_t)n * ldw + 16u, sizeof(uint32_t));
    uint32_t *wn = calloc((size_t)n * ldw + 16u, sizeof(uint32_t));
    int32_t *wsum = calloc(n, sizeof(int32_t));
    float *rscales = malloc(m * sizeof(float));

    const size_t c_elems = (size_t)m * ldc;
    int32_t *c_raw = malloc((c_elems + 2u * CANARY) * sizeof(int32_t));
    float *cf_raw = malloc((c_elems + 2u * CANARY) * sizeof(float));
    int32_t *ref8 = malloc((size_t)m * n * sizeof(int32_t));
    int32_t *ref4 = malloc((size_t)m * n * sizeof(int32_t));
    CHECK(a8 && a4 && w_i8 && wp && wn && wsum && rscales && c_raw && cf_raw &&
          ref8 && ref4);

    for (uint32_t i = 0; i < m; i++) {
        if (extreme_mode == 1) {
            memset(a8 + (size_t)i * lda, 127, k);
            memset(a4 + (size_t)i * lda, 7, k);
        } else if (extreme_mode == 2) {
            memset(a8 + (size_t)i * lda, (uint8_t)(int8_t)-128, k);
            memset(a4 + (size_t)i * lda, (uint8_t)(int8_t)-8, k);
        } else {
            fill_a8(a8 + (size_t)i * lda, k, rng);
            fill_a4(a4 + (size_t)i * lda, k, rng);
        }
        rscales[i] = ((float)((int)(rng_next(rng) & 31u) - 16)) / 8.0f + 0.125f;
    }
    if (extreme_mode == 1) {
        memset(w_i8, 1, (size_t)n * k);
    } else if (extreme_mode == 2) {
        memset(w_i8, (uint8_t)(int8_t)-1, (size_t)n * k);
    } else if (extreme_mode == 3) {
        memset(w_i8, 0, (size_t)n * k);
    } else {
        fill_ternary(w_i8, (size_t)n * k, rng);
    }
    CHECK(bm_bitnet_pack_ternary(n, k, w_i8, k, wp, wn, ldw, wsum) == BM_OK);
    // Inject dirty high bits into unused tail positions of BOTH w_pos & w_neg!
    poison_tail_bits(wp, wn, n, k, ldw);

    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < n; j++) {
            ref8[(size_t)i * n + j] =
                ref_dot_i64(a8 + (size_t)i * lda, w_i8 + (size_t)j * k, k);
            ref4[(size_t)i * n + j] =
                ref_dot_i64(a4 + (size_t)i * lda, w_i8 + (size_t)j * k, k);
        }
    }

    int32_t *c_i32 = c_raw + CANARY;
    float *c_f32 = cf_raw + CANARY;
    const float w_scale = 0.375f;

    // 1. W1.58A8 exact int32
    for (size_t i = 0; i < c_elems + 2u * CANARY; i++) {
        c_raw[i] = CANARY_I32;
    }
    CHECK(bm_sme_bitnet_w158a8_i32(m, n, k, a8, lda, wp, wn, ldw, c_i32, ldc,
                                   threads) == BM_OK);
    for (uint32_t g = 0; g < CANARY; g++) {
        CHECK(c_raw[g] == CANARY_I32);
        CHECK(c_raw[CANARY + c_elems + g] == CANARY_I32);
    }
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < n; j++) {
            CHECK(c_i32[(size_t)i * ldc + j] == ref8[(size_t)i * n + j]);
        }
        for (uint32_t j = n; j < ldc; j++) {
            CHECK(c_i32[(size_t)i * ldc + j] == CANARY_I32);
        }
    }

    // 2. W1.58A8 scaled float32 (with row_scales and with NULL row_scales)
    uint32_t nan_bits = CANARY_F32_BITS;
    for (size_t i = 0; i < c_elems + 2u * CANARY; i++) {
        memcpy(&cf_raw[i], &nan_bits, 4);
    }
    CHECK(bm_sme_bitnet_w158a8_f32(m, n, k, a8, lda, wp, wn, ldw, rscales,
                                   w_scale, c_f32, ldc, threads) == BM_OK);
    for (uint32_t i = 0; i < m; i++) {
        const float sc = rscales[i] * w_scale;
        for (uint32_t j = 0; j < n; j++) {
            const float want = (float)ref8[(size_t)i * n + j] * sc;
            CHECK(memcmp(&c_f32[(size_t)i * ldc + j], &want, 4) == 0);
        }
    }
    CHECK(bm_sme_bitnet_w158a8_f32(m, n, k, a8, lda, wp, wn, ldw, NULL, w_scale,
                                   c_f32, ldc, threads) == BM_OK);
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < n; j++) {
            const float want = (float)ref8[(size_t)i * n + j] * w_scale;
            CHECK(memcmp(&c_f32[(size_t)i * ldc + j], &want, 4) == 0);
        }
    }

    // 3. W1.58A4 exact int32 (both precomputed w_sum and auto w_sum == NULL)
    for (int auto_ws = 0; auto_ws < 2; auto_ws++) {
        for (size_t i = 0; i < c_elems + 2u * CANARY; i++) {
            c_raw[i] = CANARY_I32;
        }
        CHECK(bm_sme_bitnet_w158a4_i32(m, n, k, a4, lda, wp, wn, ldw,
                                       auto_ws ? NULL : wsum, c_i32, ldc,
                                       threads) == BM_OK);
        for (uint32_t g = 0; g < CANARY; g++) {
            CHECK(c_raw[g] == CANARY_I32);
            CHECK(c_raw[CANARY + c_elems + g] == CANARY_I32);
        }
        for (uint32_t i = 0; i < m; i++) {
            for (uint32_t j = 0; j < n; j++) {
                CHECK(c_i32[(size_t)i * ldc + j] == ref4[(size_t)i * n + j]);
            }
            for (uint32_t j = n; j < ldc; j++) {
                CHECK(c_i32[(size_t)i * ldc + j] == CANARY_I32);
            }
        }
    }

    // 4. W1.58A4 scaled float32
    CHECK(bm_sme_bitnet_w158a4_f32(m, n, k, a4, lda, wp, wn, ldw, wsum, rscales,
                                   w_scale, c_f32, ldc, threads) == BM_OK);
    for (uint32_t i = 0; i < m; i++) {
        const float sc = rscales[i] * w_scale;
        for (uint32_t j = 0; j < n; j++) {
            const float want = (float)ref4[(size_t)i * n + j] * sc;
            CHECK(memcmp(&c_f32[(size_t)i * ldc + j], &want, 4) == 0);
        }
    }

    free(a8);
    free(a4);
    free(w_i8);
    free(wp);
    free(wn);
    free(wsum);
    free(rscales);
    free(c_raw);
    free(cf_raw);
    free(ref8);
    free(ref4);
}

static void test_cpu_shapes_and_multipass(void)
{
    uint32_t rng = 0x7103u;
    const struct {
        uint32_t m, n, k, ea, ew, ec, thr;
    } shapes[] = {
        {1, 1, 1, 0, 0, 0, 0},
        {1, 17, 7, 3, 1, 5, 0},
        {1, 65, 31, 0, 0, 0, 0},
        {1, 129, 32, 0, 0, 0, 0},
        {1, 257, 33, 7, 2, 3, 0},
        {4, 33, 63, 1, 1, 1, 0},
        {8, 73, 64, 0, 0, 0, 0},
        {9, 17, 65, 5, 1, 4, 0},
        {15, 31, 127, 0, 0, 0, 1},
        {16, 64, 129, 0, 0, 0, 2},
        {17, 33, 257, 3, 2, 5, 0},
        {31, 65, 511, 0, 0, 0, 0},
        {32, 256, 1025, 0, 0, 0, 0},
        {33, 257, 1025, 2, 1, 3, 4},
        {64, 256, 128, 0, 0, 0, 0},
        {65, 300, 131, 1, 1, 2, 0},
        {129, 257, 259, 0, 0, 0, 0},
        // Multi-pass SMOPA (k > 4096) with non-32-bit K!
        {35, 67, 4129, 0, 0, 0, 0},
        {70, 270, 4129, 0, 0, 0, 0},
    };
    for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; i++) {
        check_cpu_case(shapes[i].m, shapes[i].n, shapes[i].k, shapes[i].ea,
                       shapes[i].ew, shapes[i].ec, 0, shapes[i].thr, &rng);
    }
    // Extremes: all +1, all -1, all 0 on both decode and SME prefill.
    for (int ex = 1; ex <= 3; ex++) {
        check_cpu_case(1, 37, 129, 0, 0, 0, ex, 0, &rng);
        check_cpu_case(35, 67, 131, 0, 0, 0, ex, 0, &rng);
    }
    // Multi-pass 4-tile BMOPA (k > 65,536!) with dirty tail bits!
    {
        const uint32_t m = 33u, n = 35u, k = 65569u;
        const uint32_t kw = (uint32_t)bm_bitnet_k_words(k);
        int8_t *a4 = malloc((size_t)m * k);
        int8_t *w_i8 = malloc((size_t)n * k);
        uint32_t *wp = calloc((size_t)n * kw, sizeof(uint32_t));
        uint32_t *wn = calloc((size_t)n * kw, sizeof(uint32_t));
        int32_t *ws = calloc(n, sizeof(int32_t));
        int32_t *ci = calloc((size_t)m * n, sizeof(int32_t));
        float *cf = calloc((size_t)m * n, sizeof(float));
        fill_a4(a4, (size_t)m * k, &rng);
        fill_ternary(w_i8, (size_t)n * k, &rng);
        CHECK(bm_bitnet_pack_ternary(n, k, w_i8, k, wp, wn, kw, ws) == BM_OK);
        poison_tail_bits(wp, wn, n, k, kw);
        CHECK(bm_sme_bitnet_w158a4_i32(m, n, k, a4, k, wp, wn, kw, ws, ci, n,
                                       0) == BM_OK);
        CHECK(bm_sme_bitnet_w158a4_f32(m, n, k, a4, k, wp, wn, kw, NULL, NULL,
                                       0.5f, cf, n, 0) == BM_OK);
        for (uint32_t i = 0; i < m; i++) {
            for (uint32_t j = 0; j < n; j++) {
                const int32_t want =
                    ref_dot_i64(a4 + (size_t)i * k, w_i8 + (size_t)j * k, k);
                CHECK(ci[(size_t)i * n + j] == want);
                const float wantf = (float)want * 0.5f;
                CHECK(memcmp(&cf[(size_t)i * n + j], &wantf, 4) == 0);
            }
        }
        free(a4);
        free(w_i8);
        free(wp);
        free(wn);
        free(ws);
        free(ci);
        free(cf);
    }
}

// ============================================================================
// 4. 6-Caller Concurrent CPU Stress (TSan race detector target)
// ============================================================================

typedef struct cpu_stress_arg {
    uint32_t tid;
    int bad;
} cpu_stress_arg;

static void *cpu_stress_worker(void *raw)
{
    cpu_stress_arg *arg = raw;
    uint32_t rng = 0x710600u + arg->tid * 97u;
    const uint32_t shapes[4][3] = {
        {1, 131, 257},
        {35, 133, 259},
        {71, 265, 513},
        {133, 261, 129},
    };
    for (int it = 0; it < 4; it++) {
        const uint32_t m = shapes[it][0];
        const uint32_t n = shapes[it][1];
        const uint32_t k = shapes[it][2];
        const uint32_t kw = (uint32_t)bm_bitnet_k_words(k);
        int8_t *a = malloc((size_t)m * k);
        int8_t *w = malloc((size_t)n * k);
        uint32_t *wp = calloc((size_t)n * kw, sizeof(uint32_t));
        uint32_t *wn = calloc((size_t)n * kw, sizeof(uint32_t));
        int32_t *ws = calloc(n, sizeof(int32_t));
        int32_t *ci = calloc((size_t)m * n, sizeof(int32_t));
        float *cf = calloc((size_t)m * n, sizeof(float));
        if ((arg->tid & 1u) != 0u) {
            fill_a4(a, (size_t)m * k, &rng);
        } else {
            fill_a8(a, (size_t)m * k, &rng);
        }
        fill_ternary(w, (size_t)n * k, &rng);
        bm_bitnet_pack_ternary(n, k, w, k, wp, wn, kw, ws);
        poison_tail_bits(wp, wn, n, k, kw);

        bm_status st;
        if ((arg->tid & 1u) != 0u) {
            st = bm_sme_bitnet_w158a4_i32(m, n, k, a, k, wp, wn, kw,
                                          (it & 1) ? NULL : ws, ci, n, 0);
            if (st == BM_OK) {
                st = bm_sme_bitnet_w158a4_f32(m, n, k, a, k, wp, wn, kw, ws,
                                              NULL, 0.25f, cf, n, 0);
            }
        } else {
            st = bm_sme_bitnet_w158a8_i32(m, n, k, a, k, wp, wn, kw, ci, n, 0);
            if (st == BM_OK) {
                st = bm_sme_bitnet_w158a8_f32(m, n, k, a, k, wp, wn, kw, NULL,
                                              0.25f, cf, n, 0);
            }
        }
        if (st != BM_OK) {
            arg->bad++;
        } else {
            for (uint32_t i = 0; i < m; i += 7u) {
                for (uint32_t j = 0; j < n; j += 11u) {
                    const int32_t want =
                        ref_dot_i64(a + (size_t)i * k, w + (size_t)j * k, k);
                    if (ci[(size_t)i * n + j] != want) {
                        arg->bad++;
                    }
                    const float wf = (float)want * 0.25f;
                    if (memcmp(&cf[(size_t)i * n + j], &wf, 4) != 0) {
                        arg->bad++;
                    }
                }
            }
        }
        free(a);
        free(w);
        free(wp);
        free(wn);
        free(ws);
        free(ci);
        free(cf);
    }
    return NULL;
}

static void test_cpu_concurrency_6(void)
{
    pthread_t tids[6];
    cpu_stress_arg args[6];
    for (uint32_t t = 0; t < 6u; t++) {
        args[t] = (cpu_stress_arg){.tid = t, .bad = 0};
        CHECK(pthread_create(&tids[t], NULL, cpu_stress_worker, &args[t]) == 0);
    }
    for (uint32_t t = 0; t < 6u; t++) {
        CHECK(pthread_join(tids[t], NULL) == 0);
        CHECK(args[t].bad == 0);
    }
}

// ============================================================================
// 5. Hardware tests (GPU, Chunk-Flush K > 131072, Hetero, Private-Buffer,
//    6-caller GPU/Hetero Concurrency, Accelerate/MPS/MPSGraph Parity)
// ============================================================================

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t len)
{
    return [dev newBufferWithLength:len > 0 ? len : 16u
                            options:MTLResourceStorageModeShared];
}

static void test_gpu_and_hetero_shapes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_bitnet *gpu = NULL;
    bm_bitnet_hetero *het = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_bitnet_create((__bridge void *)dev, (__bridge void *)q, &gpu,
                               msg, sizeof msg) == BM_OK);
    CHECK(bm_bitnet_hetero_create((__bridge void *)dev, (__bridge void *)q,
                                  &het, msg, sizeof msg) == BM_OK);
    if (gpu == NULL || het == NULL) {
        bm_gpu_bitnet_free(gpu);
        bm_bitnet_hetero_free(het);
        return;
    }

    uint32_t rng = 0x7105u;
    const uint32_t shapes[][3] = {
        {1, 13, 7},      // M=1, N<16 (dec_mbatch), K<32
        {1, 65, 33},     // M=1, N>=16 (dec_m1_4r), non-32 K
        {1, 257, 129},   // M=1, ragged N & K
        {3, 67, 65},     // dec_mbatch M=3
        {5, 65, 63},     // gemm_8x32 M=5
        {8, 129, 129},   // gemm_8x32 M=8
        {16, 65, 97},    // gemm_8x32 M=16
        {17, 65, 131},   // gemm_32x32
        {65, 129, 257},  // gemm_32x32
        {193, 257, 129}, // gemm_32x32 unaligned K & ragged M,N
        {256, 256, 256}, // gemm_32x32 aligned
        {576, 576, 256}, // gemm_64x64 aligned fast path (9x9=81 >= 80 tiles)
        {577, 577, 129}, // gemm_64x64 ragged M,N & unaligned K (10x10=100 tiles)
    };

    for (size_t si = 0; si < sizeof shapes / sizeof shapes[0]; si++) {
        const uint32_t m = shapes[si][0];
        const uint32_t n = shapes[si][1];
        const uint32_t k = shapes[si][2];
        const uint32_t kw = (uint32_t)bm_bitnet_k_words(k);

        // Test non-zero byte offsets into larger arena buffers too!
        const size_t a_off = (si & 1u) ? 16u : 0u;
        const size_t w_off = (si & 1u) ? 64u : 0u;
        const size_t c_off = (si & 1u) ? 32u : 0u;
        const size_t rs_off = (si & 1u) ? 16u : 0u;

        id<MTLBuffer> ba8 = alloc_shared(dev, a_off + (size_t)m * k + 64u);
        id<MTLBuffer> ba4 = alloc_shared(dev, a_off + (size_t)m * k + 64u);
        id<MTLBuffer> bwp =
            alloc_shared(dev, w_off + (size_t)n * kw * 4u + 64u);
        id<MTLBuffer> bwn =
            alloc_shared(dev, w_off + (size_t)n * kw * 4u + 64u);
        id<MTLBuffer> brs = alloc_shared(dev, rs_off + (size_t)m * 4u + 64u);
        id<MTLBuffer> bc = alloc_shared(dev, c_off + (size_t)m * n * 4u + 64u);

        int8_t *a8 = (int8_t *)ba8.contents + a_off;
        int8_t *a4 = (int8_t *)ba4.contents + a_off;
        uint32_t *wp = (uint32_t *)((uint8_t *)bwp.contents + w_off);
        uint32_t *wn = (uint32_t *)((uint8_t *)bwn.contents + w_off);
        float *rs = (float *)((uint8_t *)brs.contents + rs_off);
        int8_t *w_i8 = malloc((size_t)n * k);
        int32_t *wsum = calloc(n, sizeof(int32_t));
        int32_t *ref8 = malloc((size_t)m * n * sizeof(int32_t));
        int32_t *ref4 = malloc((size_t)m * n * sizeof(int32_t));

        fill_a8(a8, (size_t)m * k, &rng);
        fill_a4(a4, (size_t)m * k, &rng);
        fill_ternary(w_i8, (size_t)n * k, &rng);
        CHECK(bm_bitnet_pack_ternary(n, k, w_i8, k, wp, wn, kw, wsum) == BM_OK);
        poison_tail_bits(wp, wn, n, k, kw);
        for (uint32_t i = 0; i < m; i++) {
            rs[i] = ((float)((int)(rng_next(&rng) & 15u) - 8)) * 0.25f + 0.5f;
        }
        for (uint32_t i = 0; i < m; i++) {
            for (uint32_t j = 0; j < n; j++) {
                ref8[(size_t)i * n + j] =
                    ref_dot_i64(a8 + (size_t)i * k, w_i8 + (size_t)j * k, k);
                ref4[(size_t)i * n + j] =
                    ref_dot_i64(a4 + (size_t)i * k, w_i8 + (size_t)j * k, k);
            }
        }
        const float w_scale = 0.75f;

        // GPU int32 & float32 (with row_scales and NULL)
        CHECK(bm_gpu_bitnet_prepare(gpu, m, n, k, 0, msg, sizeof msg) == BM_OK);
        CHECK(bm_gpu_bitnet_prepare(gpu, m, n, k, 1, msg, sizeof msg) == BM_OK);
        memset(bc.contents, 0x5A, bc.length);
        double gns = 0.0;
        CHECK(bm_gpu_bitnet_run(gpu, m, n, k, (__bridge void *)ba8, a_off,
                                (__bridge void *)bwp, w_off,
                                (__bridge void *)bwn, w_off, NULL, 0, 1.0f,
                                (__bridge void *)bc, c_off, 0, &gns) == BM_OK);
        const int32_t *got_i32 = (const int32_t *)((uint8_t *)bc.contents + c_off);
        for (size_t e = 0; e < (size_t)m * n; e++) {
            CHECK(got_i32[e] == ref8[e]);
        }

        CHECK(bm_gpu_bitnet_run(gpu, m, n, k, (__bridge void *)ba8, a_off,
                                (__bridge void *)bwp, w_off,
                                (__bridge void *)bwn, w_off,
                                (__bridge void *)brs, rs_off, w_scale,
                                (__bridge void *)bc, c_off, 1, NULL) == BM_OK);
        const float *got_f32 = (const float *)((uint8_t *)bc.contents + c_off);
        for (uint32_t i = 0; i < m; i++) {
            const float sc = rs[i] * w_scale;
            for (uint32_t j = 0; j < n; j++) {
                const float want = (float)ref8[(size_t)i * n + j] * sc;
                CHECK(memcmp(&got_f32[(size_t)i * n + j], &want, 4) == 0);
            }
        }

        // Hetero A8 & A4 across multiple explicit splits (0, mid, m) + AUTO!
        const uint32_t splits[4] = {0u, m / 2u, m, BM_BITNET_HETERO_AUTO};
        for (int sp = 0; sp < 4; sp++) {
            bm_bitnet_hetero_set_split(het, splits[sp]);
            bm_bitnet_hetero_call call = {0};
            // A8 i32
            memset(bc.contents, 0x5A, bc.length);
            CHECK(bm_bitnet_hetero_run(
                      het, m, n, k, BM_BITNET_A8, (__bridge void *)ba8, a_off,
                      (__bridge void *)bwp, w_off, (__bridge void *)bwn, w_off,
                      NULL, NULL, 0, 1.0f, (__bridge void *)bc, c_off, 0,
                      &call) == BM_OK);
            CHECK(call.gpu_rows + call.cpu_rows == m);
            for (size_t e = 0; e < (size_t)m * n; e++) {
                CHECK(got_i32[e] == ref8[e]);
            }
            // A4 f32 with row_scales
            memset(bc.contents, 0x5A, bc.length);
            CHECK(bm_bitnet_hetero_run(
                      het, m, n, k, BM_BITNET_A4, (__bridge void *)ba4, a_off,
                      (__bridge void *)bwp, w_off, (__bridge void *)bwn, w_off,
                      (sp & 1) ? NULL : wsum, (__bridge void *)brs, rs_off,
                      w_scale, (__bridge void *)bc, c_off, 1, &call) == BM_OK);
            for (uint32_t i = 0; i < m; i++) {
                const float sc = rs[i] * w_scale;
                for (uint32_t j = 0; j < n; j++) {
                    const float want = (float)ref4[(size_t)i * n + j] * sc;
                    CHECK(memcmp(&got_f32[(size_t)i * n + j], &want, 4) == 0);
                }
            }
        }

        free(w_i8);
        free(wsum);
        free(ref8);
        free(ref4);
    }

    // Exhaustive GPU M=1 decode, M=2..16 batched decode, and 32x32 prefill
    // sweep covering odd M/N/K, dirty tail bits, unaligned a_off (1, 3, 5),
    // A8, A4 (dynamic 4-plane fast path), and mixed A4/A8 rows & blocks!
    {
        const struct {
            uint32_t m, n, k;
            size_t a_off;
            int mixed;
        } sweep[] = {
            {1, 1, 1, 1, 0},       // dec_m1_pop: minimal N=1, K=1, unaligned
            {1, 7, 15, 3, 0},      // dec_m1_pop: N<8, K<32, unaligned
            {1, 15, 31, 5, 0},     // dec_m1_pop: N<16, rem=31
            {1, 16, 32, 0, 0},     // dec_m1_pop: exact 1 word, aligned
            {1, 17, 1024, 0, 0},   // dec_m1_pop: exact 32-word uniform loop
            {1, 33, 1025, 3, 0},   // dec_m1_pop: uniform loop + rem=1, unaligned
            {1, 65, 2081, 0, 1},   // dec_m1_pop: mixed A4/A8 blocks + tail + rem
            {2, 17, 17, 1, 0},     // dec_mb_pop_4r: M=2, K<32, unaligned
            {3, 33, 1057, 3, 1},   // dec_mb_pop_4r: M=3, mixed A4/A8 rows
            {4, 65, 1024, 0, 1},   // dec_mb_pop_4r: M=4, aligned, mixed A4/A8
            {4, 8201, 65, 3, 1},   // dec_mb_pop_8r: M=4, N>8192, unaligned
            {5, 19, 33, 5, 1},     // dec_mb_pop_4r: M=5 (2 M-tiles), N<=3072
            {7, 3072, 65, 1, 0},   // dec_mb_pop_4r: M=7, N==3072 boundary
            {7, 3073, 65, 3, 0},   // gemm_8x32x32: M=7, N>3072, K<2N
            {8, 257, 1057, 0, 1},  // dec_mb_pop_4r: M=8, N<=3072, mixed A4/A8
            {8, 4097, 129, 5, 0},  // gemm_8x32x32: M=8, N>3072, K<2N, unaligned
            {9, 65, 33, 3, 0},     // gemm_8x32x32: M=9, N<8192
            {9, 8192, 65, 0, 0},   // gemm_16x32x32: M=9, N==8192 boundary
            {12, 8193, 97, 3, 0},  // gemm_16x32x32: M=12, ragged N & K
            {15, 257, 97, 1, 0},   // gemm_8x32x32: M=15, N<8192
            {16, 8201, 65, 0, 0},  // gemm_16x32x32: M=16, aligned
            {17, 65, 65, 3, 0},    // gemm_32x32x32: M=17, unaligned
            {31, 63, 64, 0, 0},    // gemm_32x32x32: M=31, aligned K=64
            {33, 65, 129, 5, 0},   // gemm_32x32x32: M=33, unaligned
        };
        for (size_t si = 0; si < sizeof sweep / sizeof sweep[0]; si++) {
            const uint32_t m = sweep[si].m;
            const uint32_t n = sweep[si].n;
            const uint32_t k = sweep[si].k;
            const size_t a_off = sweep[si].a_off;
            const uint32_t kw = (uint32_t)bm_bitnet_k_words(k);

            id<MTLBuffer> ba = alloc_shared(dev, a_off + (size_t)m * k + 64u);
            id<MTLBuffer> bwp = alloc_shared(dev, (size_t)n * kw * 4u + 64u);
            id<MTLBuffer> bwn = alloc_shared(dev, (size_t)n * kw * 4u + 64u);
            id<MTLBuffer> brs = alloc_shared(dev, (size_t)m * 4u + 64u);
            id<MTLBuffer> bc = alloc_shared(dev, (size_t)m * n * 4u + 64u);

            int8_t *w_i8 = malloc((size_t)n * k);
            int32_t *ref = malloc((size_t)m * n * sizeof(int32_t));
            CHECK(w_i8 && ref);
            fill_ternary(w_i8, (size_t)n * k, &rng);
            CHECK(bm_bitnet_pack_ternary(n, k, w_i8, k, bwp.contents,
                                         bwn.contents, kw, NULL) == BM_OK);
            poison_tail_bits(bwp.contents, bwn.contents, n, k, kw);
            float *rs = brs.contents;
            for (uint32_t i = 0; i < m; i++) {
                rs[i] = ((float)((int)(rng_next(&rng) & 15u) - 8)) * 0.25f +
                        0.375f;
            }

            // Test A8 (mode=0), A4 (mode=1), and mixed A4/A8 (mode=2 if enabled).
            const int n_modes = sweep[si].mixed ? 3 : 2;
            for (int mode = 0; mode < n_modes; mode++) {
                int8_t *ap = (int8_t *)ba.contents + a_off;
                if (mode == 0) {
                    fill_a8(ap, (size_t)m * k, &rng);
                } else if (mode == 1) {
                    fill_a4(ap, (size_t)m * k, &rng);
                } else {
                    // Mix A4 and A8 across rows AND across 1024-element blocks!
                    for (uint32_t i = 0; i < m; i++) {
                        int8_t *row = ap + (size_t)i * k;
                        for (uint32_t p = 0; p < k; p += 1024u) {
                            const uint32_t len =
                                (p + 1024u <= k) ? 1024u : (k - p);
                            if (((i + (p / 1024u)) & 1u) == 0u) {
                                fill_a4(row + p, len, &rng);
                            } else {
                                fill_a8(row + p, len, &rng);
                            }
                        }
                    }
                }
                for (uint32_t i = 0; i < m; i++) {
                    for (uint32_t j = 0; j < n; j++) {
                        ref[(size_t)i * n + j] = ref_dot_i64(
                            ap + (size_t)i * k, w_i8 + (size_t)j * k, k);
                    }
                }

                // Exact int32
                memset(bc.contents, 0x5A, bc.length);
                CHECK(bm_gpu_bitnet_run(gpu, m, n, k, (__bridge void *)ba,
                                        a_off, (__bridge void *)bwp, 0,
                                        (__bridge void *)bwn, 0, NULL, 0, 1.0f,
                                        (__bridge void *)bc, 0, 0,
                                        NULL) == BM_OK);
                const int32_t *gi = bc.contents;
                int bad = 0;
                for (size_t e = 0; e < (size_t)m * n; e++) {
                    if (gi[e] != ref[e]) {
                        bad++;
                    }
                }
                CHECK(bad == 0);

                // Exact scaled float32 (non-NULL row_scales and NULL row_scales)
                const float ws = 0.625f;
                memset(bc.contents, 0x5A, bc.length);
                CHECK(bm_gpu_bitnet_run(gpu, m, n, k, (__bridge void *)ba,
                                        a_off, (__bridge void *)bwp, 0,
                                        (__bridge void *)bwn, 0,
                                        (__bridge void *)brs, 0, ws,
                                        (__bridge void *)bc, 0, 1,
                                        NULL) == BM_OK);
                const float *gf = bc.contents;
                bad = 0;
                for (uint32_t i = 0; i < m; i++) {
                    const float sc = rs[i] * ws;
                    for (uint32_t j = 0; j < n; j++) {
                        const float want = (float)ref[(size_t)i * n + j] * sc;
                        if (memcmp(&gf[(size_t)i * n + j], &want, 4) != 0) {
                            bad++;
                        }
                    }
                }
                CHECK(bad == 0);

                CHECK(bm_gpu_bitnet_run(gpu, m, n, k, (__bridge void *)ba,
                                        a_off, (__bridge void *)bwp, 0,
                                        (__bridge void *)bwn, 0, NULL, 0, ws,
                                        (__bridge void *)bc, 0, 1,
                                        NULL) == BM_OK);
                bad = 0;
                for (size_t e = 0; e < (size_t)m * n; e++) {
                    const float want = (float)ref[e] * ws;
                    if (memcmp(&gf[e], &want, 4) != 0) {
                        bad++;
                    }
                }
                CHECK(bad == 0);
            }
            free(w_i8);
            free(ref);
        }

        // Deep-K M=8 shape hitting dec_mb_pop_8r (N=3073 > 3072, K=6147 >= 2*N),
        // verified bit-exact against CPU SME2/NEON on both A8 and A4!
        {
            const uint32_t m = 8u, n = 3073u, k = 6147u;
            const uint32_t kw = (uint32_t)bm_bitnet_k_words(k);
            id<MTLBuffer> ba = alloc_shared(dev, (size_t)m * k + 16u);
            id<MTLBuffer> bwp = alloc_shared(dev, (size_t)n * kw * 4u);
            id<MTLBuffer> bwn = alloc_shared(dev, (size_t)n * kw * 4u);
            id<MTLBuffer> bc = alloc_shared(dev, (size_t)m * n * 4u);
            int8_t *w_i8 = malloc((size_t)n * k);
            int32_t *cpu_ref = calloc((size_t)m * n, sizeof(int32_t));
            CHECK(w_i8 && cpu_ref);
            fill_ternary(w_i8, (size_t)n * k, &rng);
            CHECK(bm_bitnet_pack_ternary(n, k, w_i8, k, bwp.contents,
                                         bwn.contents, kw, NULL) == BM_OK);
            poison_tail_bits(bwp.contents, bwn.contents, n, k, kw);
            for (int a4 = 0; a4 <= 1; a4++) {
                if (a4) {
                    fill_a4(ba.contents, (size_t)m * k, &rng);
                } else {
                    fill_a8(ba.contents, (size_t)m * k, &rng);
                }
                CHECK(bm_sme_bitnet_w158a8_i32(m, n, k, ba.contents, k,
                                               bwp.contents, bwn.contents, kw,
                                               cpu_ref, n, 0) == BM_OK);
                memset(bc.contents, 0x5A, bc.length);
                CHECK(bm_gpu_bitnet_run(gpu, m, n, k, (__bridge void *)ba, 0,
                                        (__bridge void *)bwp, 0,
                                        (__bridge void *)bwn, 0, NULL, 0, 1.0f,
                                        (__bridge void *)bc, 0, 0,
                                        NULL) == BM_OK);
                CHECK(memcmp(bc.contents, cpu_ref, (size_t)m * n * 4u) == 0);
            }
            free(w_i8);
            free(cpu_ref);
        }
    }

    bm_bitnet_hetero_free(het);
    bm_gpu_bitnet_free(gpu);
}

// Adversarial K > 131,072 chunk-flush proof across ALL 7 GPU kernels + Hetero!
// With a = -128 and w = -1, sum = 131,105 * 128 = 16,781,440 > 2^24 (16,777,216).
// Unchunked float32 rounds past 2^24 and fails; Strategy B chunk-flush is exact.
static void test_gpu_chunk_flush_k131105(id<MTLDevice> dev,
                                         id<MTLCommandQueue> q)
{
    bm_gpu_bitnet *gpu = NULL;
    bm_bitnet_hetero *het = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_bitnet_create((__bridge void *)dev, (__bridge void *)q, &gpu,
                               msg, sizeof msg) == BM_OK);
    CHECK(bm_bitnet_hetero_create((__bridge void *)dev, (__bridge void *)q,
                                  &het, msg, sizeof msg) == BM_OK);
    const uint32_t k = 131105u; // 4097 full words + 1 odd tail bit!
    const uint32_t kw = (uint32_t)bm_bitnet_k_words(k);
    const uint32_t shapes[][2] = {
        {1, 17},    // dec_m1_pop
        {2, 9},     // dec_mb_pop_4r (m <= 4)
        {8, 33},    // dec_mb_pop_4r (m <= 8, n <= 3072)
        {5, 3073},  // dec_mb_pop_8r (m <= 8, n > 3072, k >= 2*n)
        {10, 33},   // gemm_8x32x32  (9 <= m <= 16, n < 8192)
        {12, 8193}, // gemm_16x32x32 (9 <= m <= 16, n >= 8192)
        {33, 33},   // gemm_32x32x32
        {577, 577}, // gemm_64x64x16 ragged (tm64=10, tn64=10 -> 100 >= 80 tiles)
    };

    for (size_t si = 0; si < sizeof shapes / sizeof shapes[0]; si++) {
        const uint32_t m = shapes[si][0];
        const uint32_t n = shapes[si][1];
        id<MTLBuffer> ba = alloc_shared(dev, (size_t)m * k);
        id<MTLBuffer> bwp = alloc_shared(dev, (size_t)n * kw * 4u);
        id<MTLBuffer> bwn = alloc_shared(dev, (size_t)n * kw * 4u);
        id<MTLBuffer> bc = alloc_shared(dev, (size_t)m * n * 4u);

        // Row 0..m-1: alternate a = 127 (even rows) and a = -128 (odd rows).
        int8_t *ap = ba.contents;
        for (uint32_t i = 0; i < m; i++) {
            memset(ap + (size_t)i * k,
                   (i & 1u) ? (uint8_t)(int8_t)-128 : (uint8_t)127, k);
        }
        // Col 0..n-1: even cols all +1, odd cols all -1 (with dirty tail bits!).
        uint32_t *wp = bwp.contents;
        uint32_t *wn = bwn.contents;
        memset(wp, 0, (size_t)n * kw * 4u);
        memset(wn, 0, (size_t)n * kw * 4u);
        const uint32_t last_mask = (1u << (k & 31u)) - 1u;
        for (uint32_t j = 0; j < n; j++) {
            uint32_t *dst = (j & 1u) ? wn : wp;
            for (uint32_t w = 0; w + 1u < kw; w++) {
                dst[(size_t)j * kw + w] = 0xffffffffu;
            }
            dst[(size_t)j * kw + kw - 1u] = last_mask;
        }
        poison_tail_bits(wp, wn, n, k, kw);

        CHECK(bm_gpu_bitnet_prepare(gpu, m, n, k, 0, msg, sizeof msg) == BM_OK);
        CHECK(bm_gpu_bitnet_run(gpu, m, n, k, (__bridge void *)ba, 0,
                                (__bridge void *)bwp, 0, (__bridge void *)bwn,
                                0, NULL, 0, 1.0f, (__bridge void *)bc, 0, 0,
                                NULL) == BM_OK);
        const int32_t *got = bc.contents;
        int mismatches = 0;
        for (uint32_t i = 0; i < m; i++) {
            const int64_t av = (i & 1u) ? -128 : 127;
            for (uint32_t j = 0; j < n; j++) {
                const int64_t wv = (j & 1u) ? -1 : 1;
                const int32_t want = (int32_t)(av * wv * (int64_t)k);
                if (got[(size_t)i * n + j] != want) {
                    mismatches++;
                }
            }
        }
        CHECK(mismatches == 0);

        // Also check Hetero split across GPU + CPU on the largest chunk-flush case!
        if (m == 577u) {
            bm_bitnet_hetero_set_split(het, 320u);
            memset(bc.contents, 0, (size_t)m * n * 4u);
            CHECK(bm_bitnet_hetero_run(het, m, n, k, BM_BITNET_A8,
                                       (__bridge void *)ba, 0,
                                       (__bridge void *)bwp, 0,
                                       (__bridge void *)bwn, 0, NULL, NULL, 0,
                                       1.0f, (__bridge void *)bc, 0, 0,
                                       NULL) == BM_OK);
            mismatches = 0;
            for (uint32_t i = 0; i < m; i++) {
                const int64_t av = (i & 1u) ? -128 : 127;
                for (uint32_t j = 0; j < n; j++) {
                    const int64_t wv = (j & 1u) ? -1 : 1;
                    const int32_t want = (int32_t)(av * wv * (int64_t)k);
                    if (got[(size_t)i * n + j] != want) {
                        mismatches++;
                    }
                }
            }
            CHECK(mismatches == 0);
        }
    }

    // Also prove aligned fast-path chunk-flush (k = 131,112, divisible by 8 so
    // aligned_a == true, partial final word rem = 8) across gemm_8x32x32,
    // gemm_32x32x32, and gemm_64x64x16!
    {
        const uint32_t aligned_shapes[][2] = {
            {10, 64},   // gemm_8x32x32 aligned
            {32, 64},   // gemm_32x32x32 aligned
            {576, 576}, // gemm_64x64x16 aligned (9x9 = 81 >= 80)
        };
        const uint32_t ka = 131112u;
        const uint32_t kwa = (uint32_t)bm_bitnet_k_words(ka);
        for (size_t si = 0;
             si < sizeof aligned_shapes / sizeof aligned_shapes[0]; si++) {
            const uint32_t m = aligned_shapes[si][0];
            const uint32_t n = aligned_shapes[si][1];
            id<MTLBuffer> ba = alloc_shared(dev, (size_t)m * ka);
            id<MTLBuffer> bwp = alloc_shared(dev, (size_t)n * kwa * 4u);
            id<MTLBuffer> bwn = alloc_shared(dev, (size_t)n * kwa * 4u);
            id<MTLBuffer> bc = alloc_shared(dev, (size_t)m * n * 4u);
            int8_t *ap = ba.contents;
            for (uint32_t i = 0; i < m; i++) {
                memset(ap + (size_t)i * ka,
                       (i & 1u) ? (uint8_t)(int8_t)-128 : (uint8_t)127, ka);
            }
            uint32_t *wp = bwp.contents;
            uint32_t *wn = bwn.contents;
            memset(wp, 0, (size_t)n * kwa * 4u);
            memset(wn, 0, (size_t)n * kwa * 4u);
            const uint32_t lm = (1u << (ka & 31u)) - 1u;
            for (uint32_t j = 0; j < n; j++) {
                uint32_t *dst = (j & 1u) ? wn : wp;
                for (uint32_t w = 0; w + 1u < kwa; w++) {
                    dst[(size_t)j * kwa + w] = 0xffffffffu;
                }
                dst[(size_t)j * kwa + kwa - 1u] = lm;
            }
            poison_tail_bits(wp, wn, n, ka, kwa);
            CHECK(bm_gpu_bitnet_prepare(gpu, m, n, ka, 0, msg, sizeof msg) ==
                  BM_OK);
            CHECK(bm_gpu_bitnet_run(gpu, m, n, ka, (__bridge void *)ba, 0,
                                    (__bridge void *)bwp, 0,
                                    (__bridge void *)bwn, 0, NULL, 0, 1.0f,
                                    (__bridge void *)bc, 0, 0, NULL) == BM_OK);
            const int32_t *got = bc.contents;
            int mismatches = 0;
            for (uint32_t i = 0; i < m; i++) {
                const int64_t av = (i & 1u) ? -128 : 127;
                for (uint32_t j = 0; j < n; j++) {
                    const int64_t wv = (j & 1u) ? -1 : 1;
                    const int32_t want = (int32_t)(av * wv * (int64_t)ka);
                    if (got[(size_t)i * n + j] != want) {
                        mismatches++;
                    }
                }
            }
            CHECK(mismatches == 0);
        }
    }

    bm_bitnet_hetero_free(het);
    bm_gpu_bitnet_free(gpu);
}

// Strict MTLStorageModePrivate rejection across ALL 5 buffers, ALL splits
// (including CPU-only m_gpu == 0, GPU-only m_gpu == m, and < 16 KiB buffers!),
// plus overflow and misalignment rejection.
static void test_private_buffer_and_bounds_rejection(id<MTLDevice> dev,
                                                     id<MTLCommandQueue> q)
{
    bm_bitnet_hetero *het = NULL;
    char msg[256] = "";
    CHECK(bm_bitnet_hetero_create((__bridge void *)dev, (__bridge void *)q,
                                  &het, msg, sizeof msg) == BM_OK);
    const uint32_t m = 16u, n = 16u, k = 32u; // < 16 KiB buffers!
    id<MTLBuffer> sa = alloc_shared(dev, m * k);
    id<MTLBuffer> swp = alloc_shared(dev, n * 4u);
    id<MTLBuffer> swn = alloc_shared(dev, n * 4u);
    id<MTLBuffer> srs = alloc_shared(dev, m * 4u);
    id<MTLBuffer> sc = alloc_shared(dev, m * n * 4u);

    id<MTLBuffer> pa = [dev newBufferWithLength:m * k
                                        options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pwp = [dev newBufferWithLength:n * 4u
                                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pwn = [dev newBufferWithLength:n * 4u
                                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> prs = [dev newBufferWithLength:m * 4u
                                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pc = [dev newBufferWithLength:m * n * 4u
                                        options:MTLResourceStorageModePrivate];

    const uint32_t splits[3] = {0u, 8u, 16u}; // CPU-only, mixed, GPU-only!
    for (int si = 0; si < 3; si++) {
        bm_bitnet_hetero_set_split(het, splits[si]);
        // Private A
        CHECK(bm_bitnet_hetero_run(het, m, n, k, BM_BITNET_A8,
                                   (__bridge void *)pa, 0, (__bridge void *)swp,
                                   0, (__bridge void *)swn, 0, NULL, NULL, 0,
                                   1.0f, (__bridge void *)sc, 0, 0,
                                   NULL) == BM_ERR_ARG);
        // Private W_pos
        CHECK(bm_bitnet_hetero_run(het, m, n, k, BM_BITNET_A8,
                                   (__bridge void *)sa, 0, (__bridge void *)pwp,
                                   0, (__bridge void *)swn, 0, NULL, NULL, 0,
                                   1.0f, (__bridge void *)sc, 0, 0,
                                   NULL) == BM_ERR_ARG);
        // Private W_neg
        CHECK(bm_bitnet_hetero_run(het, m, n, k, BM_BITNET_A4,
                                   (__bridge void *)sa, 0, (__bridge void *)swp,
                                   0, (__bridge void *)pwn, 0, NULL, NULL, 0,
                                   1.0f, (__bridge void *)sc, 0, 0,
                                   NULL) == BM_ERR_ARG);
        // Private row_scales (both output_f32=1 AND output_f32=0!)
        CHECK(bm_bitnet_hetero_run(het, m, n, k, BM_BITNET_A8,
                                   (__bridge void *)sa, 0, (__bridge void *)swp,
                                   0, (__bridge void *)swn, 0, NULL,
                                   (__bridge void *)prs, 0, 1.0f,
                                   (__bridge void *)sc, 0, 1,
                                   NULL) == BM_ERR_ARG);
        CHECK(bm_bitnet_hetero_run(het, m, n, k, BM_BITNET_A8,
                                   (__bridge void *)sa, 0, (__bridge void *)swp,
                                   0, (__bridge void *)swn, 0, NULL,
                                   (__bridge void *)prs, 0, 1.0f,
                                   (__bridge void *)sc, 0, 0,
                                   NULL) == BM_ERR_ARG);
        // Private C
        CHECK(bm_bitnet_hetero_run(het, m, n, k, BM_BITNET_A4,
                                   (__bridge void *)sa, 0, (__bridge void *)swp,
                                   0, (__bridge void *)swn, 0, NULL,
                                   (__bridge void *)srs, 0, 1.0f,
                                   (__bridge void *)pc, 0, 1,
                                   NULL) == BM_ERR_ARG);
    }
    // Misaligned offset, overflow offset, undersized buffer, bad act_mode, bad split.
    bm_bitnet_hetero_set_split(het, 8u);
    CHECK(bm_bitnet_hetero_run(het, m, n, k, BM_BITNET_A8, (__bridge void *)sa,
                               0, (__bridge void *)swp, 2u,
                               (__bridge void *)swn, 0, NULL, NULL, 0, 1.0f,
                               (__bridge void *)sc, 0, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_bitnet_hetero_run(het, m, n, k, BM_BITNET_A8, (__bridge void *)sa,
                               SIZE_MAX - 8u, (__bridge void *)swp, 0,
                               (__bridge void *)swn, 0, NULL, NULL, 0, 1.0f,
                               (__bridge void *)sc, 0, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_bitnet_hetero_run(het, m, n, k, (bm_bitnet_act_mode)9,
                               (__bridge void *)sa, 0, (__bridge void *)swp, 0,
                               (__bridge void *)swn, 0, NULL, NULL, 0, 1.0f,
                               (__bridge void *)sc, 0, 0, NULL) == BM_ERR_ARG);
    bm_bitnet_hetero_set_split(het, m + 1u);
    CHECK(bm_bitnet_hetero_run(het, m, n, k, BM_BITNET_A8, (__bridge void *)sa,
                               0, (__bridge void *)swp, 0, (__bridge void *)swn,
                               0, NULL, NULL, 0, 1.0f, (__bridge void *)sc, 0,
                               0, NULL) == BM_ERR_ARG);
    // Overflow guard on m * n * 4 bytes.
    bm_bitnet_hetero_set_split(het, 0u);
    CHECK(bm_bitnet_hetero_run(het, 0x80000000u, 0x80000000u, 32u, BM_BITNET_A8,
                               (__bridge void *)sa, 0, (__bridge void *)swp, 0,
                               (__bridge void *)swn, 0, NULL, NULL, 0, 1.0f,
                               (__bridge void *)sc, 0, 0, NULL) ==
          BM_ERR_RANGE);

    bm_bitnet_hetero_free(het);
}

// Direct parity against Accelerate cblas_sgemm, MPSMatrixMultiplication
// (FP16 -> Float32 and Int8 -> Float32), and MPSGraph (UInt4 -> Float32).
static void test_apple_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const uint32_t m = 128u, n = 128u, k = 256u;
    const uint32_t kw = (uint32_t)bm_bitnet_k_words(k);
    uint32_t rng = 0x71aa55u;

    id<MTLBuffer> ba8 = alloc_shared(dev, (size_t)m * k);
    id<MTLBuffer> ba4 = alloc_shared(dev, (size_t)m * k);
    id<MTLBuffer> bwp = alloc_shared(dev, (size_t)n * kw * 4u);
    id<MTLBuffer> bwn = alloc_shared(dev, (size_t)n * kw * 4u);
    id<MTLBuffer> bc_gpu = alloc_shared(dev, (size_t)m * n * 4u);
    id<MTLBuffer> bc_het = alloc_shared(dev, (size_t)m * n * 4u);
    int8_t *w_i8 = malloc((size_t)n * k);
    int32_t *wsum = calloc(n, sizeof(int32_t));
    float *c_cpu = calloc((size_t)m * n, sizeof(float));

    fill_a8(ba8.contents, (size_t)m * k, &rng);
    fill_a4(ba4.contents, (size_t)m * k, &rng);
    fill_ternary(w_i8, (size_t)n * k, &rng);
    CHECK(bm_bitnet_pack_ternary(n, k, w_i8, k, bwp.contents, bwn.contents, kw,
                                 wsum) == BM_OK);

    // 1. Accelerate cblas_sgemm reference on A8 and A4.
    float *fa8 = malloc((size_t)m * k * sizeof(float));
    float *fa4 = malloc((size_t)m * k * sizeof(float));
    float *fw = malloc((size_t)n * k * sizeof(float));
    float *ref8 = malloc((size_t)m * n * sizeof(float));
    float *ref4 = malloc((size_t)m * n * sizeof(float));
    for (size_t i = 0; i < (size_t)m * k; i++) {
        fa8[i] = (float)((const int8_t *)ba8.contents)[i];
        fa4[i] = (float)((const int8_t *)ba4.contents)[i];
    }
    for (size_t i = 0; i < (size_t)n * k; i++) {
        fw[i] = (float)w_i8[i];
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)n, (int)k,
                1.0f, fa8, (int)k, fw, (int)k, 0.0f, ref8, (int)n);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)n, (int)k,
                1.0f, fa4, (int)k, fw, (int)k, 0.0f, ref4, (int)n);

    // 2. MPSMatrixMultiplication FP16 -> Float32 & Int8 -> Float32 (on A8).
    NSUInteger rf16 =
        [MPSMatrixDescriptor rowBytesForColumns:k dataType:MPSDataTypeFloat16];
    NSUInteger rf32 =
        [MPSMatrixDescriptor rowBytesForColumns:n dataType:MPSDataTypeFloat32];
    id<MTLBuffer> mps_a16 = alloc_shared(dev, m * rf16);
    id<MTLBuffer> mps_w16 = alloc_shared(dev, n * rf16);
    id<MTLBuffer> mps_c16 = alloc_shared(dev, m * rf32);
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t p = 0; p < k; p++) {
            ((__fp16 *)mps_a16.contents)[i * (rf16 / 2) + p] =
                (__fp16)((const int8_t *)ba8.contents)[i * k + p];
        }
    }
    for (uint32_t j = 0; j < n; j++) {
        for (uint32_t p = 0; p < k; p++) {
            ((__fp16 *)mps_w16.contents)[j * (rf16 / 2) + p] =
                (__fp16)w_i8[j * k + p];
        }
    }
    MPSMatrix *ma16 = [[MPSMatrix alloc]
        initWithBuffer:mps_a16
            descriptor:[MPSMatrixDescriptor
                           matrixDescriptorWithRows:m
                                            columns:k
                                           rowBytes:rf16
                                           dataType:MPSDataTypeFloat16]];
    MPSMatrix *mw16 = [[MPSMatrix alloc]
        initWithBuffer:mps_w16
            descriptor:[MPSMatrixDescriptor
                           matrixDescriptorWithRows:n
                                            columns:k
                                           rowBytes:rf16
                                           dataType:MPSDataTypeFloat16]];
    MPSMatrix *mc16 = [[MPSMatrix alloc]
        initWithBuffer:mps_c16
            descriptor:[MPSMatrixDescriptor
                           matrixDescriptorWithRows:m
                                            columns:n
                                           rowBytes:rf32
                                           dataType:MPSDataTypeFloat32]];
    MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
        initWithDevice:dev
         transposeLeft:NO
        transposeRight:YES
            resultRows:m
         resultColumns:n
       interiorColumns:k
                 alpha:1.0
                  beta:0.0];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    [mm encodeToCommandBuffer:cb leftMatrix:ma16 rightMatrix:mw16 resultMatrix:mc16];
    [cb commit];
    [cb waitUntilCompleted];

    NSUInteger ri8 =
        [MPSMatrixDescriptor rowBytesForColumns:k dataType:MPSDataTypeInt8];
    id<MTLBuffer> mps_ai8 = alloc_shared(dev, m * ri8);
    id<MTLBuffer> mps_wi8 = alloc_shared(dev, n * ri8);
    id<MTLBuffer> mps_ci8 = alloc_shared(dev, m * rf32);
    for (uint32_t i = 0; i < m; i++) {
        memcpy((uint8_t *)mps_ai8.contents + i * ri8,
               (const int8_t *)ba8.contents + i * k, k);
    }
    for (uint32_t j = 0; j < n; j++) {
        memcpy((uint8_t *)mps_wi8.contents + j * ri8, w_i8 + j * k, k);
    }
    MPSMatrix *mai8 = [[MPSMatrix alloc]
        initWithBuffer:mps_ai8
            descriptor:[MPSMatrixDescriptor
                           matrixDescriptorWithRows:m
                                            columns:k
                                           rowBytes:ri8
                                           dataType:MPSDataTypeInt8]];
    MPSMatrix *mwi8 = [[MPSMatrix alloc]
        initWithBuffer:mps_wi8
            descriptor:[MPSMatrixDescriptor
                           matrixDescriptorWithRows:n
                                            columns:k
                                           rowBytes:ri8
                                           dataType:MPSDataTypeInt8]];
    MPSMatrix *mci8 = [[MPSMatrix alloc]
        initWithBuffer:mps_ci8
            descriptor:[MPSMatrixDescriptor
                           matrixDescriptorWithRows:m
                                            columns:n
                                           rowBytes:rf32
                                           dataType:MPSDataTypeFloat32]];
    cb = [q commandBuffer];
    [mm encodeToCommandBuffer:cb leftMatrix:mai8 rightMatrix:mwi8 resultMatrix:mci8];
    [cb commit];
    [cb waitUntilCompleted];

    // 3. MPSGraph UInt4 dequantizeTensor -> Float32 + matmul.
    const uint32_t gs = 64u, ng = k / gs;
    id<MTLBuffer> gw = alloc_shared(dev, (size_t)n * (k / 2u));
    id<MTLBuffer> gsc = alloc_shared(dev, (size_t)n * ng * 4u);
    id<MTLBuffer> gz = alloc_shared(dev, ((size_t)n * ng + 1u) / 2u);
    id<MTLBuffer> ga32 = alloc_shared(dev, (size_t)m * k * 4u);
    id<MTLBuffer> gc32 = alloc_shared(dev, (size_t)m * n * 4u);
    memcpy(ga32.contents, fa8, (size_t)m * k * 4u);
    for (size_t i = 0; i < (size_t)n * ng; i++) {
        ((float *)gsc.contents)[i] = 1.0f;
    }
    memset(gz.contents, 0x11, gz.length);
    for (uint32_t j = 0; j < n; j++) {
        for (uint32_t p = 0; p < k; p += 2u) {
            uint8_t q0 = (uint8_t)(w_i8[j * k + p] + 1);
            uint8_t q1 = (uint8_t)(w_i8[j * k + p + 1u] + 1);
            ((uint8_t *)gw.contents)[j * (k / 2u) + (p / 2u)] =
                (uint8_t)(q0 | (q1 << 4));
        }
    }
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *at = [g placeholderWithShape:@[ @(m), @(k) ]
                                        dataType:MPSDataTypeFloat32
                                            name:nil];
    MPSGraphTensor *wt = [g placeholderWithShape:@[ @(n), @(k) ]
                                        dataType:MPSDataTypeUInt4
                                            name:nil];
    MPSGraphTensor *st = [g placeholderWithShape:@[ @(n), @(ng) ]
                                        dataType:MPSDataTypeFloat32
                                            name:nil];
    MPSGraphTensor *zt = [g placeholderWithShape:@[ @(n), @(ng) ]
                                        dataType:MPSDataTypeUInt4
                                            name:nil];
    MPSGraphTensor *wd = [g dequantizeTensor:wt
                                 scaleTensor:st
                             zeroPointTensor:zt
                                    dataType:MPSDataTypeFloat32
                                        name:nil];
    MPSGraphTensor *wtr = [g transposeTensor:wd
                                   dimension:0
                               withDimension:1
                                        name:nil];
    MPSGraphTensor *ct = [g matrixMultiplicationWithPrimaryTensor:at
                                                  secondaryTensor:wtr
                                                             name:nil];
    NSDictionary *feeds = @{
        at : [[MPSGraphTensorData alloc] initWithMTLBuffer:ga32
                                                     shape:@[ @(m), @(k) ]
                                                  dataType:MPSDataTypeFloat32],
        wt : [[MPSGraphTensorData alloc] initWithMTLBuffer:gw
                                                     shape:@[ @(n), @(k) ]
                                                  dataType:MPSDataTypeUInt4],
        st : [[MPSGraphTensorData alloc] initWithMTLBuffer:gsc
                                                     shape:@[ @(n), @(ng) ]
                                                  dataType:MPSDataTypeFloat32],
        zt : [[MPSGraphTensorData alloc] initWithMTLBuffer:gz
                                                     shape:@[ @(n), @(ng) ]
                                                  dataType:MPSDataTypeUInt4],
    };
    NSDictionary *res = @{
        ct : [[MPSGraphTensorData alloc] initWithMTLBuffer:gc32
                                                     shape:@[ @(m), @(n) ]
                                                  dataType:MPSDataTypeFloat32],
    };
    MPSCommandBuffer *mcb =
        [MPSCommandBuffer commandBufferWithCommandBuffer:[q commandBuffer]];
    [g encodeToCommandBuffer:mcb
                       feeds:feeds
            targetOperations:nil
           resultsDictionary:res
         executionDescriptor:nil];
    [mcb commit];
    [mcb waitUntilCompleted];

    // 4. Compare OUR CPU SME2, GPU, and Hetero (both A8 and A4) bit-for-bit!
    bm_gpu_bitnet *gpu = NULL;
    bm_bitnet_hetero *het = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_bitnet_create((__bridge void *)dev, (__bridge void *)q, &gpu,
                               msg, sizeof msg) == BM_OK);
    CHECK(bm_bitnet_hetero_create((__bridge void *)dev, (__bridge void *)q,
                                  &het, msg, sizeof msg) == BM_OK);
    CHECK(bm_sme_bitnet_w158a8_f32(m, n, k, ba8.contents, k, bwp.contents,
                                   bwn.contents, kw, NULL, 1.0f, c_cpu, n,
                                   0) == BM_OK);
    CHECK(bm_gpu_bitnet_run(gpu, m, n, k, (__bridge void *)ba8, 0,
                            (__bridge void *)bwp, 0, (__bridge void *)bwn, 0,
                            NULL, 0, 1.0f, (__bridge void *)bc_gpu, 0, 1,
                            NULL) == BM_OK);
    bm_bitnet_hetero_set_split(het, 64u);
    CHECK(bm_bitnet_hetero_run(het, m, n, k, BM_BITNET_A8, (__bridge void *)ba8,
                               0, (__bridge void *)bwp, 0, (__bridge void *)bwn,
                               0, NULL, NULL, 0, 1.0f, (__bridge void *)bc_het,
                               0, 1, NULL) == BM_OK);

    const float *g_out = bc_gpu.contents;
    const float *h_out = bc_het.contents;
    const float *m16_out = mps_c16.contents;
    const float *mi8_out = mps_ci8.contents;
    const float *mg_out = gc32.contents;
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < n; j++) {
            const float w = ref8[(size_t)i * n + j];
            CHECK(memcmp(&c_cpu[(size_t)i * n + j], &w, 4) == 0);
            CHECK(memcmp(&g_out[(size_t)i * n + j], &w, 4) == 0);
            CHECK(memcmp(&h_out[(size_t)i * n + j], &w, 4) == 0);
            CHECK(memcmp(&m16_out[i * (rf32 / 4) + j], &w, 4) == 0);
            CHECK(memcmp(&mi8_out[i * (rf32 / 4) + j], &w, 4) == 0);
            CHECK(memcmp(&mg_out[(size_t)i * n + j], &w, 4) == 0);
        }
    }

    // A4 parity across CPU BMOPA, GPU, and Hetero vs Accelerate cblas_sgemm.
    CHECK(bm_sme_bitnet_w158a4_f32(m, n, k, ba4.contents, k, bwp.contents,
                                   bwn.contents, kw, wsum, NULL, 1.0f, c_cpu, n,
                                   0) == BM_OK);
    CHECK(bm_gpu_bitnet_run(gpu, m, n, k, (__bridge void *)ba4, 0,
                            (__bridge void *)bwp, 0, (__bridge void *)bwn, 0,
                            NULL, 0, 1.0f, (__bridge void *)bc_gpu, 0, 1,
                            NULL) == BM_OK);
    bm_bitnet_hetero_set_split(het, 48u);
    CHECK(bm_bitnet_hetero_run(het, m, n, k, BM_BITNET_A4, (__bridge void *)ba4,
                               0, (__bridge void *)bwp, 0, (__bridge void *)bwn,
                               0, wsum, NULL, 0, 1.0f, (__bridge void *)bc_het,
                               0, 1, NULL) == BM_OK);
    for (size_t e = 0; e < (size_t)m * n; e++) {
        CHECK(memcmp(&c_cpu[e], &ref4[e], 4) == 0);
        CHECK(memcmp(&g_out[e], &ref4[e], 4) == 0);
        CHECK(memcmp(&h_out[e], &ref4[e], 4) == 0);
    }

    bm_bitnet_hetero_free(het);
    bm_gpu_bitnet_free(gpu);
    free(w_i8);
    free(wsum);
    free(c_cpu);
    free(fa8);
    free(fa4);
    free(fw);
    free(ref8);
    free(ref4);
}

// 6-caller concurrent GPU + Hetero stress on shared engines (TSan clean!).
typedef struct hw_stress_arg {
    id<MTLDevice> __unsafe_unretained dev;
    bm_gpu_bitnet *gpu;
    bm_bitnet_hetero *het;
    uint32_t tid;
    int bad;
} hw_stress_arg;

static void *hw_stress_worker(void *raw)
{
    hw_stress_arg *arg = raw;
    @autoreleasepool {
        uint32_t rng = 0x719900u + arg->tid * 53u;
        const uint32_t gpu_shapes[4][3] = {
            {1, 67, 129},   // dec_m1_pop
            {4, 67, 129},   // dec_mb_pop_4r
            {10, 67, 129},  // gemm_8x32x32
            {12, 8193, 65}, // gemm_16x32x32
        };
        const uint32_t m = 65u, n = 67u, k = 129u;
        const uint32_t kw = (uint32_t)bm_bitnet_k_words(k);
        id<MTLBuffer> ba = alloc_shared(arg->dev, (size_t)m * k);
        id<MTLBuffer> bwp = alloc_shared(arg->dev, (size_t)n * kw * 4u);
        id<MTLBuffer> bwn = alloc_shared(arg->dev, (size_t)n * kw * 4u);
        id<MTLBuffer> bc = alloc_shared(arg->dev, (size_t)m * n * 4u);
        int8_t *w = malloc((size_t)n * k);
        fill_a4(ba.contents, (size_t)m * k, &rng);
        fill_ternary(w, (size_t)n * k, &rng);
        bm_bitnet_pack_ternary(n, k, w, k, bwp.contents, bwn.contents, kw,
                               NULL);
        poison_tail_bits(bwp.contents, bwn.contents, n, k, kw);

        for (int it = 0; it < 3; it++) {
            bm_status st;
            if ((arg->tid & 1u) == 0u) {
                st = bm_gpu_bitnet_run(arg->gpu, m, n, k, (__bridge void *)ba,
                                       0, (__bridge void *)bwp, 0,
                                       (__bridge void *)bwn, 0, NULL, 0, 1.0f,
                                       (__bridge void *)bc, 0, 0, NULL);
            } else {
                st = bm_bitnet_hetero_run(
                    arg->het, m, n, k,
                    (it & 1) ? BM_BITNET_A4 : BM_BITNET_A8, (__bridge void *)ba,
                    0, (__bridge void *)bwp, 0, (__bridge void *)bwn, 0, NULL,
                    NULL, 0, 1.0f, (__bridge void *)bc, 0, 0, NULL);
            }
            if (st != BM_OK) {
                arg->bad++;
                continue;
            }
            const int32_t *got = bc.contents;
            const int8_t *ap = ba.contents;
            for (uint32_t i = 0; i < m; i += 8u) {
                for (uint32_t j = 0; j < n; j += 9u) {
                    const int32_t want =
                        ref_dot_i64(ap + (size_t)i * k, w + (size_t)j * k, k);
                    if (got[(size_t)i * n + j] != want) {
                        arg->bad++;
                    }
                }
            }
        }
        free(w);

        // Also concurrently stress the new decode & batched GPU kernels!
        for (int si = 0; si < 4; si++) {
            const uint32_t gm = gpu_shapes[si][0];
            const uint32_t gn = gpu_shapes[si][1];
            const uint32_t gk = gpu_shapes[si][2];
            const uint32_t gkw = (uint32_t)bm_bitnet_k_words(gk);
            id<MTLBuffer> gba = alloc_shared(arg->dev, (size_t)gm * gk);
            id<MTLBuffer> gbwp = alloc_shared(arg->dev, (size_t)gn * gkw * 4u);
            id<MTLBuffer> gbwn = alloc_shared(arg->dev, (size_t)gn * gkw * 4u);
            id<MTLBuffer> gbc = alloc_shared(arg->dev, (size_t)gm * gn * 4u);
            int8_t *gw = malloc((size_t)gn * gk);
            if (((arg->tid + (uint32_t)si) & 1u) != 0u) {
                fill_a4(gba.contents, (size_t)gm * gk, &rng);
            } else {
                fill_a8(gba.contents, (size_t)gm * gk, &rng);
            }
            fill_ternary(gw, (size_t)gn * gk, &rng);
            bm_bitnet_pack_ternary(gn, gk, gw, gk, gbwp.contents, gbwn.contents,
                                   gkw, NULL);
            poison_tail_bits(gbwp.contents, gbwn.contents, gn, gk, gkw);
            bm_status st = bm_gpu_bitnet_run(
                arg->gpu, gm, gn, gk, (__bridge void *)gba, 0,
                (__bridge void *)gbwp, 0, (__bridge void *)gbwn, 0, NULL, 0,
                1.0f, (__bridge void *)gbc, 0, 0, NULL);
            if (st != BM_OK) {
                arg->bad++;
            } else {
                const int32_t *got = gbc.contents;
                const int8_t *ap = gba.contents;
                const uint32_t jstep = (gn > 256u) ? 257u : 7u;
                for (uint32_t i = 0; i < gm; i++) {
                    for (uint32_t j = 0; j < gn; j += jstep) {
                        const int32_t want = ref_dot_i64(
                            ap + (size_t)i * gk, gw + (size_t)j * gk, gk);
                        if (got[(size_t)i * gn + j] != want) {
                            arg->bad++;
                        }
                    }
                }
            }
            free(gw);
        }
    }
    return NULL;
}

static void test_hw_concurrency_6(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_bitnet *gpu = NULL;
    bm_bitnet_hetero *het = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_bitnet_create((__bridge void *)dev, (__bridge void *)q, &gpu,
                               msg, sizeof msg) == BM_OK);
    CHECK(bm_bitnet_hetero_create((__bridge void *)dev, (__bridge void *)q,
                                  &het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_bitnet_prepare(gpu, 65, 67, 129, 0, msg, sizeof msg) == BM_OK);
    CHECK(bm_bitnet_hetero_prepare(het, 65, 67, 129, BM_BITNET_A4, 0, msg,
                                   sizeof msg) == BM_OK);
    bm_bitnet_hetero_set_split(het, 32u);

    pthread_t tids[6];
    hw_stress_arg args[6];
    for (uint32_t t = 0; t < 6u; t++) {
        args[t] = (hw_stress_arg){
            .dev = dev, .gpu = gpu, .het = het, .tid = t, .bad = 0};
        CHECK(pthread_create(&tids[t], NULL, hw_stress_worker, &args[t]) == 0);
    }
    for (uint32_t t = 0; t < 6u; t++) {
        CHECK(pthread_join(tids[t], NULL) == 0);
        CHECK(args[t].bad == 0);
    }
    bm_bitnet_hetero_free(het);
    bm_gpu_bitnet_free(gpu);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (q != nil) {
                test_gpu_and_hetero_shapes(dev, q);
                test_gpu_chunk_flush_k131105(dev, q);
                test_private_buffer_and_bounds_rejection(dev, q);
                test_apple_parity(dev, q);
                test_hw_concurrency_6(dev, q);
            }
        } else {
            if (!bm_sme_present()) {
                return 77;
            }
            test_hw_4tile_algebra();
            test_pack_unpack_and_validation();
            test_cpu_shapes_and_multipass();
            test_cpu_concurrency_6();
        }
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
