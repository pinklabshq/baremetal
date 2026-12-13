// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <arm_sme.h>
#include <limits.h>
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
#define CANARY_U32 0x5a5a5a5au
#define CANARY_I32 ((int32_t)0x5a5a5a5a)
#define POISON_U32 0xdeadbeefu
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

static inline size_t words_for_bits(size_t k_bits)
{
    return (k_bits + 31u) / 32u;
}

static inline uint32_t mask_for_bits(size_t k_bits)
{
    const uint32_t rem = (uint32_t)(k_bits & 31u);
    return rem == 0 ? 0xffffffffu : ((1u << rem) - 1u);
}

// Scalar bit-level reference for exact Hamming distance over k_bits.
static uint32_t ref_hamming_row(const uint32_t *a, const uint32_t *b,
                                size_t k_bits)
{
    const size_t full = k_bits / 32u;
    const uint32_t rem = (uint32_t)(k_bits & 31u);
    uint32_t dist = 0;
    for (size_t w = 0; w < full; w++) {
        dist += (uint32_t)__builtin_popcount(a[w] ^ b[w]);
    }
    if (rem != 0) {
        const uint32_t mask = (1u << rem) - 1u;
        dist += (uint32_t)__builtin_popcount((a[full] ^ b[full]) & mask);
    }
    return dist;
}

typedef struct guarded_u32 {
    uint32_t *base;
    uint32_t *p;
    size_t n;
} guarded_u32;

static guarded_u32 guarded_alloc_u32(size_t n, size_t offset)
{
    guarded_u32 g;
    g.n = n;
    g.base = malloc((n + 2 * CANARY + offset) * sizeof(uint32_t));
    g.p = g.base + CANARY + offset;
    for (size_t i = 0; i < CANARY; i++) {
        g.p[-1 - (ptrdiff_t)i] = CANARY_U32;
        g.p[n + i] = CANARY_U32;
    }
    return g;
}

static int guarded_intact_u32(const guarded_u32 *g)
{
    for (size_t i = 0; i < CANARY; i++) {
        if (g->p[-1 - (ptrdiff_t)i] != CANARY_U32 ||
            g->p[g->n + i] != CANARY_U32) {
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
        if (g->p[-1 - (ptrdiff_t)i] != 12345.5f ||
            g->p[g->n + i] != 12345.5f) {
            return 0;
        }
    }
    return 1;
}

// ============================================================================
// Direct hardware BMOPA / BMOPS / vg1x4 single-tile semantics test
// ============================================================================

__arm_locally_streaming __arm_new("za")
static void hw_bmop_single_tile(const uint32_t a[16], const uint32_t b[16],
                                uint32_t out[16][16], uint32_t init_val,
                                uint32_t m_act, uint32_t n_act, int use_bmops)
{
    const svbool_t all = svptrue_b32();
    const svbool_t pm = svwhilelt_b32_u64(0, m_act);
    const svbool_t pn = svwhilelt_b32_u64(0, n_act);
    if (init_val == 0) {
        svzero_za();
    } else {
        const svuint32_t v = svdup_u32(init_val);
        const svuint32x4_t v4 = svcreate4(v, v, v, v);
        for (uint32_t s = 0; s < 16; s++) {
            svwrite_za32_u32_vg1x4(s, v4);
        }
    }
    const svuint32_t va = svld1_u32(all, a);
    const svuint32_t vb = svld1_u32(all, b);
    if (use_bmops) {
        svbmops_za32_u32_m(0, pm, pn, va, vb);
    } else {
        svbmopa_za32_u32_m(0, pm, pn, va, vb);
    }
    for (uint32_t r = 0; r < 16; r++) {
        svst1_hor_za32(0, r, all, out[r]);
    }
}

// Verify vg1x4 initializes all 4 ZA32 tiles (all 1024 entries).
__arm_locally_streaming __arm_new("za")
static void hw_vg1x4_all_tiles(uint32_t init_val, uint32_t out[4][16][16])
{
    const svbool_t all = svptrue_b32();
    const svuint32_t v = svdup_u32(init_val);
    const svuint32x4_t v4 = svcreate4(v, v, v, v);
    for (uint32_t s = 0; s < 16; s++) {
        svwrite_za32_u32_vg1x4(s, v4);
    }
    for (uint32_t r = 0; r < 16; r++) {
        svst1_hor_za32(0, r, all, out[0][r]);
        svst1_hor_za32(1, r, all, out[1][r]);
        svst1_hor_za32(2, r, all, out[2][r]);
        svst1_hor_za32(3, r, all, out[3][r]);
    }
}

static void test_bmopa_semantics(void)
{
    uint32_t tiles[4][16][16];
    hw_vg1x4_all_tiles(0x13572468u, tiles);
    uint64_t bad_fill = 0;
    for (int t = 0; t < 4; t++) {
        for (int r = 0; r < 16; r++) {
            for (int c = 0; c < 16; c++) {
                bad_fill += tiles[t][r][c] != 0x13572468u;
            }
        }
    }
    CHECK(bad_fill == 0);

    uint32_t a[16] = {
        0x00000000u, 0xffffffffu, 0x55555555u, 0xaaaaaaaau,
        0x0000ffffu, 0xffff0000u, 0x00000001u, 0x80000000u,
        0x0f0f0f0fu, 0xf0f0f0f0u, 0x12345678u, 0x9abcdef0u,
        0xdeadbeefu, 0xcafebabeu, 0x00ff00ffu, 0x7fffffffu,
    };
    uint32_t b[16] = {
        0x00000000u, 0xffffffffu, 0x55555555u, 0xaaaaaaaau,
        0x00000000u, 0xffffffffu, 0x00000000u, 0x00000000u,
        0x0f0f0f0fu, 0x0f0f0f0fu, 0x87654321u, 0x13579bdfu,
        0xdeadbeefu, 0x35014541u, 0xff00ff00u, 0x80000000u,
    };
    uint32_t out[16][16];
    hw_bmop_single_tile(a, b, out, 0, 16, 16, 0);
    uint64_t bad = 0;
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            uint32_t want = 0;
            for (int bit = 0; bit < 32; bit++) {
                want += (((a[i] >> bit) & 1u) == ((b[j] >> bit) & 1u)) ? 1u : 0u;
            }
            bad += out[i][j] != want;
        }
    }
    CHECK(bad == 0);

    // BMOPS initialized to 32 computes exact popcount(a ^ b).
    hw_bmop_single_tile(a, b, out, 32u, 16, 16, 1);
    bad = 0;
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            uint32_t want = (uint32_t)__builtin_popcount(a[i] ^ b[j]);
            bad += out[i][j] != want;
        }
    }
    CHECK(bad == 0);

    // Partial predicates preserve inactive ZA entries.
    hw_bmop_single_tile(a, b, out, 777u, 5, 9, 0);
    bad = 0;
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            uint32_t want =
                (i < 5 && j < 9)
                    ? (777u + (uint32_t)__builtin_popcount(~(a[i] ^ b[j])))
                    : 777u;
            bad += out[i][j] != want;
        }
    }
    CHECK(bad == 0);

    // Random bit-level check across 64 random tiles.
    uint32_t st = 0x69cafe01u;
    bad = 0;
    for (int t = 0; t < 64; t++) {
        for (int i = 0; i < 16; i++) {
            a[i] = next_word(&st);
            b[i] = next_word(&st);
        }
        hw_bmop_single_tile(a, b, out, 0, 16, 16, 0);
        for (int i = 0; i < 16; i++) {
            for (int j = 0; j < 16; j++) {
                uint32_t want = (uint32_t)__builtin_popcount(~(a[i] ^ b[j]));
                bad += out[i][j] != want;
            }
        }
    }
    CHECK(bad == 0);
}

// ============================================================================
// Full and sampled exactness checks for all three APIs
// ============================================================================

static int check_bgemm_full(size_t m, size_t n, size_t k_bits, uint32_t threads,
                            uint32_t seed)
{
    const size_t kw = words_for_bits(k_bits);
    guarded_u32 a = guarded_alloc_u32(m * kw, 1);
    guarded_u32 b = guarded_alloc_u32(n * kw, 3);
    guarded_i32 ci = guarded_alloc_i32(m * n, 1);
    guarded_f32 cf = guarded_alloc_f32(m * n, 2);
    guarded_u32 ch = guarded_alloc_u32(m * n, 3);
    for (size_t i = 0; i < m * kw; i++) {
        a.p[i] = next_word(&seed);
    }
    for (size_t i = 0; i < n * kw; i++) {
        b.p[i] = next_word(&seed);
    }
    for (size_t i = 0; i < m * n; i++) {
        ci.p[i] = POISON_I32;
        cf.p[i] = NAN;
        ch.p[i] = POISON_U32;
    }

    int failed = bm_sme_bgemm_bipolar(a.p, b.p, ci.p, m, n, k_bits, threads) !=
                 BM_OK;
    failed |=
        bm_sme_bgemm_f32(a.p, b.p, cf.p, m, n, k_bits, threads) != BM_OK;
    failed |= bm_sme_hamming(a.p, b.p, ch.p, m, n, k_bits, threads) != BM_OK;

    for (size_t i = 0; i < m && !failed; i++) {
        const uint32_t *ar = a.p + i * kw;
        for (size_t j = 0; j < n; j++) {
            const uint32_t *br = b.p + j * kw;
            const uint32_t wh = ref_hamming_row(ar, br, k_bits);
            const int32_t wi = (int32_t)((int64_t)k_bits - 2 * (int64_t)wh);
            const float wf = (float)wi;
            if (ci.p[i * n + j] != wi || ch.p[i * n + j] != wh ||
                memcmp(&cf.p[i * n + j], &wf, sizeof(float)) != 0) {
                fprintf(stderr,
                        "bgemm %zux%zux%zu t=%u (%zu,%zu): bip=%d(%d) "
                        "f32=%.9g(%.9g) ham=%u(%u)\n",
                        m, n, k_bits, threads, i, j, ci.p[i * n + j], wi,
                        (double)cf.p[i * n + j], (double)wf, ch.p[i * n + j],
                        wh);
                failed = 1;
                break;
            }
        }
    }
    failed |= !guarded_intact_u32(&a) || !guarded_intact_u32(&b) ||
              !guarded_intact_i32(&ci) || !guarded_intact_f32(&cf) ||
              !guarded_intact_u32(&ch);
    free(a.base);
    free(b.base);
    free(ci.base);
    free(cf.base);
    free(ch.base);
    return failed;
}

static int check_bgemm_sampled(size_t m, size_t n, size_t k_bits,
                               uint32_t threads, uint32_t seed)
{
    const size_t kw = words_for_bits(k_bits);
    guarded_u32 a = guarded_alloc_u32(m * kw, 1);
    guarded_u32 b = guarded_alloc_u32(n * kw, 3);
    guarded_i32 ci = guarded_alloc_i32(m * n, 1);
    guarded_f32 cf = guarded_alloc_f32(m * n, 2);
    guarded_u32 ch = guarded_alloc_u32(m * n, 3);
    for (size_t i = 0; i < m * kw; i++) {
        a.p[i] = next_word(&seed);
    }
    for (size_t i = 0; i < n * kw; i++) {
        b.p[i] = next_word(&seed);
    }
    for (size_t i = 0; i < m * n; i++) {
        ci.p[i] = POISON_I32;
        cf.p[i] = NAN;
        ch.p[i] = POISON_U32;
    }

    int failed = bm_sme_bgemm_bipolar(a.p, b.p, ci.p, m, n, k_bits, threads) !=
                 BM_OK;
    failed |=
        bm_sme_bgemm_f32(a.p, b.p, cf.p, m, n, k_bits, threads) != BM_OK;
    failed |= bm_sme_hamming(a.p, b.p, ch.p, m, n, k_bits, threads) != BM_OK;

    const size_t rows[] = {0,      1,         15,        16,     31,
                           32,     m / 2 - 1, m / 2,     m - 33, m - 32,
                           m - 17, m - 2,     m - 1};
    const size_t cols[] = {0,      1,         15,        16,     31,
                           32,     63,        64,        n / 2,  n - 65,
                           n - 33, n - 32,    n - 17,    n - 2,  n - 1};
    for (size_t r = 0; r < sizeof rows / sizeof rows[0] && !failed; r++) {
        const size_t i = rows[r] < m ? rows[r] : m - 1;
        for (size_t s = 0; s < sizeof cols / sizeof cols[0]; s++) {
            const size_t j = cols[s] < n ? cols[s] : n - 1;
            const uint32_t wh = ref_hamming_row(a.p + i * kw, b.p + j * kw, k_bits);
            const int32_t wi = (int32_t)((int64_t)k_bits - 2 * (int64_t)wh);
            const float wf = (float)wi;
            if (ci.p[i * n + j] != wi || ch.p[i * n + j] != wh ||
                memcmp(&cf.p[i * n + j], &wf, sizeof(float)) != 0) {
                fprintf(stderr,
                        "bgemm sampled %zux%zux%zu t=%u (%zu,%zu): bip=%d(%d) "
                        "f32=%.9g(%.9g) ham=%u(%u)\n",
                        m, n, k_bits, threads, i, j, ci.p[i * n + j], wi,
                        (double)cf.p[i * n + j], (double)wf, ch.p[i * n + j],
                        wh);
                failed = 1;
                break;
            }
        }
    }
    failed |= !guarded_intact_u32(&a) || !guarded_intact_u32(&b) ||
              !guarded_intact_i32(&ci) || !guarded_intact_f32(&cf) ||
              !guarded_intact_u32(&ch);
    free(a.base);
    free(b.base);
    free(ci.base);
    free(cf.base);
    free(ch.base);
    return failed;
}

// Dirty unused padding bits in word k_words - 1 must have zero effect on any
// output across all dispatch paths (NEON thin, wide 1x4, tall 4x1, square 2x2,
// shared_single, dyn_ahead, and multi-pass).
static void test_dirty_tail_bits(void)
{
    static const size_t cases[][4] = {
        {3, 73, 1, 2},        {4, 130, 31, 4},      {73, 3, 65, 2},
        {13, 129, 33, 2},     {16, 1089, 1025, 2},  {129, 13, 1027, 2},
        {33, 65, 7, 2},       {65, 97, 15, 2},      {97, 130, 4099, 2},
        {130, 513, 1025, 2},  {65, 67, 131073, 2},
    };
    const uint32_t garbage_patterns[3] = {0xffffffffu, 0xaaaaaaaau, 0x55555555u};
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        const size_t m = cases[c][0];
        const size_t n = cases[c][1];
        const size_t k_bits = cases[c][2];
        const uint32_t threads = (uint32_t)cases[c][3];
        const size_t kw = words_for_bits(k_bits);
        const uint32_t mask = mask_for_bits(k_bits);
        const uint32_t hi_mask = ~mask;

        uint32_t *a_clean = malloc(m * kw * sizeof(uint32_t));
        uint32_t *b_clean = malloc(n * kw * sizeof(uint32_t));
        uint32_t *a_dirty = malloc(m * kw * sizeof(uint32_t));
        uint32_t *b_dirty = malloc(n * kw * sizeof(uint32_t));
        int32_t *ci_clean = malloc(m * n * sizeof(int32_t));
        int32_t *ci_dirty = malloc(m * n * sizeof(int32_t));
        float *cf_clean = malloc(m * n * sizeof(float));
        float *cf_dirty = malloc(m * n * sizeof(float));
        uint32_t *ch_clean = malloc(m * n * sizeof(uint32_t));
        uint32_t *ch_dirty = malloc(m * n * sizeof(uint32_t));
        CHECK(a_clean && b_clean && a_dirty && b_dirty && ci_clean && ci_dirty &&
              cf_clean && cf_dirty && ch_clean && ch_dirty);

        uint32_t seed = (uint32_t)(0x7001u + c * 97u);
        for (size_t i = 0; i < m * kw; i++) {
            a_clean[i] = next_word(&seed);
        }
        for (size_t i = 0; i < n * kw; i++) {
            b_clean[i] = next_word(&seed);
        }
        for (size_t i = 0; i < m; i++) {
            a_clean[i * kw + kw - 1u] &= mask;
        }
        for (size_t j = 0; j < n; j++) {
            b_clean[j * kw + kw - 1u] &= mask;
        }
        CHECK(bm_sme_bgemm_bipolar(a_clean, b_clean, ci_clean, m, n, k_bits,
                                   threads) == BM_OK);
        CHECK(bm_sme_bgemm_f32(a_clean, b_clean, cf_clean, m, n, k_bits,
                               threads) == BM_OK);
        CHECK(bm_sme_hamming(a_clean, b_clean, ch_clean, m, n, k_bits,
                             threads) == BM_OK);

        for (int p = 0; p < 4; p++) {
            memcpy(a_dirty, a_clean, m * kw * sizeof(uint32_t));
            memcpy(b_dirty, b_clean, n * kw * sizeof(uint32_t));
            for (size_t i = 0; i < m; i++) {
                uint32_t g = p < 3 ? garbage_patterns[p] : next_word(&seed);
                a_dirty[i * kw + kw - 1u] |= (g & hi_mask);
            }
            for (size_t j = 0; j < n; j++) {
                uint32_t g = p < 3 ? ~garbage_patterns[p] : next_word(&seed);
                b_dirty[j * kw + kw - 1u] |= (g & hi_mask);
            }
            CHECK(bm_sme_bgemm_bipolar(a_dirty, b_dirty, ci_dirty, m, n, k_bits,
                                       threads) == BM_OK);
            CHECK(bm_sme_bgemm_f32(a_dirty, b_dirty, cf_dirty, m, n, k_bits,
                                   threads) == BM_OK);
            CHECK(bm_sme_hamming(a_dirty, b_dirty, ch_dirty, m, n, k_bits,
                                 threads) == BM_OK);
            CHECK(memcmp(ci_clean, ci_dirty, m * n * sizeof(int32_t)) == 0);
            CHECK(memcmp(cf_clean, cf_dirty, m * n * sizeof(float)) == 0);
            CHECK(memcmp(ch_clean, ch_dirty, m * n * sizeof(uint32_t)) == 0);
        }
        free(a_clean);
        free(b_clean);
        free(a_dirty);
        free(b_dirty);
        free(ci_clean);
        free(ci_dirty);
        free(cf_clean);
        free(cf_dirty);
        free(ch_clean);
        free(ch_dirty);
    }
}

// Extreme all-0 and all-1 inputs: exact +k_bits, -k_bits, 0, and k_bits.
static void test_extremes(void)
{
    static const size_t ks[] = {1, 7, 31, 32, 33, 64, 1025, 4096, 131073};
    const size_t m = 37, n = 69;
    for (size_t ki = 0; ki < sizeof ks / sizeof ks[0]; ki++) {
        const size_t k_bits = ks[ki];
        const size_t kw = words_for_bits(k_bits);
        uint32_t *z = calloc(m * kw, sizeof(uint32_t));
        uint32_t *o = malloc(n * kw * sizeof(uint32_t));
        int32_t *ci = malloc(m * n * sizeof(int32_t));
        float *cf = malloc(m * n * sizeof(float));
        uint32_t *ch = malloc(m * n * sizeof(uint32_t));
        CHECK(z && o && ci && cf && ch);
        memset(o, 0xff, n * kw * sizeof(uint32_t));
        // Deliberately poison upper bits of z with 1s to verify masking too.
        const uint32_t hi_mask = ~mask_for_bits(k_bits);
        for (size_t i = 0; i < m; i++) {
            z[i * kw + kw - 1u] = hi_mask;
        }

        // All-0 vs All-1 -> bipolar = -k_bits, hamming = k_bits.
        CHECK(bm_sme_bgemm_bipolar(z, o, ci, m, n, k_bits, 2) == BM_OK);
        CHECK(bm_sme_bgemm_f32(z, o, cf, m, n, k_bits, 2) == BM_OK);
        CHECK(bm_sme_hamming(z, o, ch, m, n, k_bits, 2) == BM_OK);
        uint64_t bad = 0;
        const int32_t neg_k = -(int32_t)k_bits;
        const float neg_kf = (float)neg_k;
        for (size_t i = 0; i < m * n; i++) {
            bad += ci[i] != neg_k || ch[i] != (uint32_t)k_bits ||
                   memcmp(&cf[i], &neg_kf, sizeof(float)) != 0;
        }
        CHECK(bad == 0);

        // All-1 vs All-1 -> bipolar = +k_bits, hamming = 0.
        uint32_t *o_a = malloc(m * kw * sizeof(uint32_t));
        CHECK(o_a != NULL);
        memset(o_a, 0xff, m * kw * sizeof(uint32_t));
        CHECK(bm_sme_bgemm_bipolar(o_a, o, ci, m, n, k_bits, 2) == BM_OK);
        CHECK(bm_sme_bgemm_f32(o_a, o, cf, m, n, k_bits, 2) == BM_OK);
        CHECK(bm_sme_hamming(o_a, o, ch, m, n, k_bits, 2) == BM_OK);
        bad = 0;
        const int32_t pos_k = (int32_t)k_bits;
        const float pos_kf = (float)pos_k;
        for (size_t i = 0; i < m * n; i++) {
            bad += ci[i] != pos_k || ch[i] != 0u ||
                   memcmp(&cf[i], &pos_kf, sizeof(float)) != 0;
        }
        CHECK(bad == 0);

        free(o_a);
        free(z);
        free(o);
        free(ci);
        free(cf);
        free(ch);
    }
}

static void test_arguments(void)
{
    uint32_t a[4] = {0x12345678u, 0x9abcdef0u, 0x55555555u, 0xaaaaaaaau};
    uint32_t b[4] = {0xffffffffu, 0x00000000u, 0x55555555u, 0x55555555u};
    int32_t ci[4] = {999, 999, 999, 999};
    float cf[4] = {999.0f, 999.0f, 999.0f, 999.0f};
    uint32_t ch[4] = {999u, 999u, 999u, 999u};

    // NULL pointers
    CHECK(bm_sme_bgemm_bipolar(NULL, b, ci, 2, 2, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_bgemm_bipolar(a, NULL, ci, 2, 2, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_bgemm_bipolar(a, b, NULL, 2, 2, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_bgemm_f32(NULL, b, cf, 2, 2, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_bgemm_f32(a, NULL, cf, 2, 2, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_bgemm_f32(a, b, NULL, 2, 2, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_hamming(NULL, b, ch, 2, 2, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_hamming(a, NULL, ch, 2, 2, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_hamming(a, b, NULL, 2, 2, 32, 1) == BM_ERR_ARG);

    // Zero dimensions
    CHECK(bm_sme_bgemm_bipolar(a, b, ci, 0, 2, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_bgemm_bipolar(a, b, ci, 2, 0, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_bgemm_bipolar(a, b, ci, 2, 2, 0, 1) == BM_ERR_ARG);
    CHECK(bm_sme_bgemm_f32(a, b, cf, 0, 2, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_bgemm_f32(a, b, cf, 2, 0, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_bgemm_f32(a, b, cf, 2, 2, 0, 1) == BM_ERR_ARG);
    CHECK(bm_sme_hamming(a, b, ch, 0, 2, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_hamming(a, b, ch, 2, 0, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_hamming(a, b, ch, 2, 2, 0, 1) == BM_ERR_ARG);

    // k_bits > INT32_MAX, threads > BM_SME_MAX_THREADS, size_t overflow
    CHECK(bm_sme_bgemm_bipolar(a, b, ci, 2, 2, (size_t)INT32_MAX + 1u, 1) ==
          BM_ERR_ARG);
    CHECK(bm_sme_bgemm_f32(a, b, cf, 2, 2, (size_t)INT32_MAX + 1u, 1) ==
          BM_ERR_ARG);
    CHECK(bm_sme_hamming(a, b, ch, 2, 2, (size_t)INT32_MAX + 1u, 1) ==
          BM_ERR_ARG);
    CHECK(bm_sme_bgemm_bipolar(a, b, ci, 2, 2, 32, BM_SME_MAX_THREADS + 1u) ==
          BM_ERR_ARG);
    CHECK(bm_sme_bgemm_f32(a, b, cf, 2, 2, 32, BM_SME_MAX_THREADS + 1u) ==
          BM_ERR_ARG);
    CHECK(bm_sme_hamming(a, b, ch, 2, 2, 32, BM_SME_MAX_THREADS + 1u) ==
          BM_ERR_ARG);
    CHECK(bm_sme_bgemm_bipolar(a, b, ci, SIZE_MAX / 2, 4, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_bgemm_f32(a, b, cf, 4, SIZE_MAX / 2, 32, 1) == BM_ERR_ARG);
    CHECK(bm_sme_hamming(a, b, ch, SIZE_MAX / 8, 1, 1024, 1) == BM_ERR_ARG);

    // All error paths must leave outputs untouched.
    CHECK(ci[0] == 999 && cf[0] == 999.0f && ch[0] == 999u);

    // Default thread bounds
    CHECK(bm_sme_bgemm_default_threads(16, 16, 32) == 1);
    CHECK(bm_sme_bgemm_default_threads(4096, 4096, 4096) >= 1);
    CHECK(bm_sme_bgemm_default_threads(4096, 4096, 4096) <= BM_SME_MAX_THREADS);
    CHECK(bm_sme_bgemm_default_threads(1, 65536, 1024) >= 2);
}

typedef struct concurrent_job {
    size_t m, n, k_bits;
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
        bad += check_bgemm_sampled(job->m, job->n, job->k_bits, job->threads,
                                   job->seed + (uint32_t)i * 31u);
    }
    job->failed = bad;
    return NULL;
}

// Six concurrent callers exercising every pipeline and busy-pool fallback.
static void test_concurrent(void)
{
    concurrent_job jobs[6] = {
        {.m = 513, .n = 515, .k_bits = 1025, .threads = 2, .seed = 101, .iters = 2},
        {.m = 1025, .n = 2049, .k_bits = 4099, .threads = 2, .seed = 202, .iters = 2},
        {.m = 16, .n = 4097, .k_bits = 1025, .threads = 2, .seed = 303, .iters = 2},
        {.m = 4, .n = 4099, .k_bits = 1027, .threads = 4, .seed = 404, .iters = 2},
        {.m = 129, .n = 13, .k_bits = 2051, .threads = 2, .seed = 505, .iters = 2},
        {.m = 67, .n = 69, .k_bits = 70001, .threads = 2, .seed = 606, .iters = 2},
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
    test_bmopa_semantics();
    test_arguments();
    test_dirty_tail_bits();
    test_extremes();

    // All required ragged dimensions and k_bits (including non-32-multiples).
    static const size_t dims[] = {1,  2,  7,  15, 16, 17, 31, 32,
                                  33, 63, 64, 65, 97, 130, 513};
    static const size_t ks[] = {1,   7,   15,  31,   32,   33,   63,   64,
                                65,  127, 128, 257,  1024, 1025, 4096, 4099};
    int failed = 0;
    for (size_t i = 0; i < sizeof dims / sizeof dims[0]; i++) {
        for (size_t j = 0; j < sizeof dims / sizeof dims[0]; j++) {
            const size_t m = dims[i];
            const size_t n = dims[j];
            const size_t k = ks[(i * 7 + j * 3) % (sizeof ks / sizeof ks[0])];
            // Full element-by-element verification for small/mid; sampled for 513x513.
            if (m * n <= 16384u) {
                failed += check_bgemm_full(m, n, k, 1,
                                           (uint32_t)(i * 131 + j * 37 + k + 1));
            } else {
                failed += check_bgemm_sampled(
                    m, n, k, 0, (uint32_t)(i * 131 + j * 37 + k + 1));
            }
        }
    }
    CHECK(failed == 0);

    // Explicit thread sweeps: 0, 1, 2, 3, 4, 10, BM_SME_MAX_THREADS.
    static const uint32_t tlist[] = {0, 1, 2, 3, 4, 10, BM_SME_MAX_THREADS};
    failed = 0;
    for (size_t ti = 0; ti < sizeof tlist / sizeof tlist[0]; ti++) {
        failed += check_bgemm_full(33, 67, 1025, tlist[ti], 0x3001u + (uint32_t)ti);
        failed += check_bgemm_full(13, 131, 257, tlist[ti], 0x3101u + (uint32_t)ti);
        failed += check_bgemm_full(131, 13, 257, tlist[ti], 0x3201u + (uint32_t)ti);
        failed += check_bgemm_full(4, 131, 1027, tlist[ti], 0x3301u + (uint32_t)ti);
    }
    CHECK(failed == 0);

    // Multi-pass huge k_bits = 131073 (4097 words, rem_bits = 1) full exact check.
    CHECK(check_bgemm_full(35, 67, 131073, 2, 0x4001u) == 0);
    CHECK(check_bgemm_full(13, 129, 131073, 2, 0x4002u) == 0);
    CHECK(check_bgemm_full(67, 13, 131073, 2, 0x4003u) == 0);
    CHECK(check_bgemm_full(4, 65, 131073, 4, 0x4004u) == 0);

    // Large shapes exercising shared_single, dyn_ahead, thin_wide_ahead,
    // stream_c NT stores, multi-pass pack-ahead, and huge_multipass.
    static const size_t large[][4] = {
        {1, 16384, 1024, 0},
        {4, 16384, 1025, 0},
        {16, 16384, 1024, 0},
        {16, 16385, 1025, 2},
        {256, 256, 1024, 0},
        {1024, 1024, 1024, 0},
        {1025, 2049, 4099, 2},
        {2048, 2048, 2048, 0},
        {513, 4097, 8193, 2},
        {2049, 4097, 1025, 2},
        {129, 1025, 131073, 2},
        {4097, 4097, 65537, 2},
    };
    failed = 0;
    for (size_t s = 0; s < sizeof large / sizeof large[0]; s++) {
        failed += check_bgemm_sampled(large[s][0], large[s][1], large[s][2],
                                      (uint32_t)large[s][3],
                                      (uint32_t)(0x5000u + s * 29u));
    }
    CHECK(failed == 0);

    test_concurrent();
}

// ============================================================================
// Hardware parity checks against Accelerate cblas_sgemm and MPS (FP16 & Int8)
// ============================================================================

static void unpack_to_bipolar(const uint32_t *bits, size_t rows, size_t k_bits,
                              float *f32_out, __fp16 *f16_out, int8_t *i8_out,
                              size_t f16_stride, size_t i8_stride)
{
    const size_t kw = words_for_bits(k_bits);
    for (size_t r = 0; r < rows; r++) {
        const uint32_t *src = bits + r * kw;
        float *df = f32_out + r * k_bits;
        __fp16 *dh = f16_out != NULL ? f16_out + r * f16_stride : NULL;
        int8_t *di = i8_out != NULL ? i8_out + r * i8_stride : NULL;
        for (size_t t = 0; t < k_bits; t++) {
            const int bit = (int)((src[t >> 5] >> (t & 31u)) & 1u);
            const int val = bit ? 1 : -1;
            df[t] = (float)val;
            if (dh != NULL) {
                dh[t] = (__fp16)val;
            }
            if (di != NULL) {
                di[t] = (int8_t)val;
            }
        }
    }
}

static void check_apple_parity(id<MTLDevice> dev, id<MTLCommandQueue> q,
                               uint32_t m, uint32_t n, uint32_t k_bits,
                               uint32_t seed)
{
    @autoreleasepool {
        const size_t kw = words_for_bits(k_bits);
        uint32_t *a = malloc((size_t)m * kw * sizeof(uint32_t));
        uint32_t *b = malloc((size_t)n * kw * sizeof(uint32_t));
        float *ours = malloc((size_t)m * n * sizeof(float));
        int32_t *ours_i32 = malloc((size_t)m * n * sizeof(int32_t));
        uint32_t *ours_ham = malloc((size_t)m * n * sizeof(uint32_t));
        float *fa = malloc((size_t)m * k_bits * sizeof(float));
        float *fb = malloc((size_t)n * k_bits * sizeof(float));
        float *fc_accel = malloc((size_t)m * n * sizeof(float));

        const NSUInteger ra_i8 =
            [MPSMatrixDescriptor rowBytesForColumns:k_bits
                                           dataType:MPSDataTypeInt8];
        const NSUInteger rb_i8 =
            [MPSMatrixDescriptor rowBytesForColumns:k_bits
                                           dataType:MPSDataTypeInt8];
        const NSUInteger rc_f32 =
            [MPSMatrixDescriptor rowBytesForColumns:n
                                           dataType:MPSDataTypeFloat32];
        const NSUInteger ra_f16 =
            [MPSMatrixDescriptor rowBytesForColumns:k_bits
                                           dataType:MPSDataTypeFloat16];
        const NSUInteger rb_f16 =
            [MPSMatrixDescriptor rowBytesForColumns:k_bits
                                           dataType:MPSDataTypeFloat16];
        const NSUInteger rc_f16 =
            [MPSMatrixDescriptor rowBytesForColumns:n
                                           dataType:MPSDataTypeFloat16];

        id<MTLBuffer> ba_i8 =
            [dev newBufferWithLength:(size_t)m * ra_i8
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_i8 =
            [dev newBufferWithLength:(size_t)n * rb_i8
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc_i8 =
            [dev newBufferWithLength:(size_t)m * rc_f32
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> ba_f16 =
            [dev newBufferWithLength:(size_t)m * ra_f16
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_f16 =
            [dev newBufferWithLength:(size_t)n * rb_f16
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc_f16 =
            [dev newBufferWithLength:(size_t)m * rc_f16
                             options:MTLResourceStorageModeShared];

        CHECK(a && b && ours && ours_i32 && ours_ham && fa && fb && fc_accel &&
              ba_i8 && bb_i8 && bc_i8 && ba_f16 && bb_f16 && bc_f16);
        if (!a || !b || !ours || !ours_i32 || !ours_ham || !fa || !fb ||
            !fc_accel || !ba_i8 || !bb_i8 || !bc_i8 || !ba_f16 || !bb_f16 ||
            !bc_f16) {
            free(a);
            free(b);
            free(ours);
            free(ours_i32);
            free(ours_ham);
            free(fa);
            free(fb);
            free(fc_accel);
            return;
        }

        for (size_t i = 0; i < (size_t)m * kw; i++) {
            a[i] = next_word(&seed);
        }
        for (size_t i = 0; i < (size_t)n * kw; i++) {
            b[i] = next_word(&seed);
        }
        memset(ba_i8.contents, 0, (size_t)m * ra_i8);
        memset(bb_i8.contents, 0, (size_t)n * rb_i8);
        memset(bc_i8.contents, 0, (size_t)m * rc_f32);
        memset(ba_f16.contents, 0, (size_t)m * ra_f16);
        memset(bb_f16.contents, 0, (size_t)n * rb_f16);
        memset(bc_f16.contents, 0, (size_t)m * rc_f16);

        unpack_to_bipolar(a, m, k_bits, fa, (__fp16 *)ba_f16.contents,
                          (int8_t *)ba_i8.contents, ra_f16 / sizeof(__fp16),
                          ra_i8);
        unpack_to_bipolar(b, n, k_bits, fb, (__fp16 *)bb_f16.contents,
                          (int8_t *)bb_i8.contents, rb_f16 / sizeof(__fp16),
                          rb_i8);

        CHECK(bm_sme_bgemm_f32(a, b, ours, m, n, k_bits, 0) == BM_OK);
        CHECK(bm_sme_bgemm_bipolar(a, b, ours_i32, m, n, k_bits, 0) == BM_OK);
        CHECK(bm_sme_hamming(a, b, ours_ham, m, n, k_bits, 0) == BM_OK);

        // 1. Accelerate cblas_sgemm: C = A * B^T
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)n,
                    (int)k_bits, 1.0f, fa, (int)k_bits, fb, (int)k_bits, 0.0f,
                    fc_accel, (int)n);

        // 2. MPSMatrixMultiplication Int8 -> Float32 (transposeRight = YES)
        MPSMatrix *ma_i8 = [[MPSMatrix alloc]
            initWithBuffer:ba_i8
                descriptor:[MPSMatrixDescriptor
                               matrixDescriptorWithRows:m
                                                columns:k_bits
                                               rowBytes:ra_i8
                                               dataType:MPSDataTypeInt8]];
        MPSMatrix *mb_i8 = [[MPSMatrix alloc]
            initWithBuffer:bb_i8
                descriptor:[MPSMatrixDescriptor
                               matrixDescriptorWithRows:n
                                                columns:k_bits
                                               rowBytes:rb_i8
                                               dataType:MPSDataTypeInt8]];
        MPSMatrix *mc_i8 = [[MPSMatrix alloc]
            initWithBuffer:bc_i8
                descriptor:[MPSMatrixDescriptor
                               matrixDescriptorWithRows:m
                                                columns:n
                                               rowBytes:rc_f32
                                               dataType:MPSDataTypeFloat32]];
        MPSMatrixMultiplication *mm_i8 =
            [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                              transposeLeft:NO
                                             transposeRight:YES
                                                 resultRows:m
                                              resultColumns:n
                                            interiorColumns:k_bits
                                                      alpha:1.0
                                                       beta:0.0];

        // 3. MPSMatrixMultiplication FP16 -> FP16 (transposeRight = YES)
        MPSMatrix *ma_f16 = [[MPSMatrix alloc]
            initWithBuffer:ba_f16
                descriptor:[MPSMatrixDescriptor
                               matrixDescriptorWithRows:m
                                                columns:k_bits
                                               rowBytes:ra_f16
                                               dataType:MPSDataTypeFloat16]];
        MPSMatrix *mb_f16 = [[MPSMatrix alloc]
            initWithBuffer:bb_f16
                descriptor:[MPSMatrixDescriptor
                               matrixDescriptorWithRows:n
                                                columns:k_bits
                                               rowBytes:rb_f16
                                               dataType:MPSDataTypeFloat16]];
        MPSMatrix *mc_f16 = [[MPSMatrix alloc]
            initWithBuffer:bc_f16
                descriptor:[MPSMatrixDescriptor
                               matrixDescriptorWithRows:m
                                                columns:n
                                               rowBytes:rc_f16
                                               dataType:MPSDataTypeFloat16]];
        MPSMatrixMultiplication *mm_f16 =
            [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                              transposeLeft:NO
                                             transposeRight:YES
                                                 resultRows:m
                                              resultColumns:n
                                            interiorColumns:k_bits
                                                      alpha:1.0
                                                       beta:0.0];

        id<MTLCommandBuffer> cb = [q commandBuffer];
        [mm_i8 encodeToCommandBuffer:cb
                          leftMatrix:ma_i8
                         rightMatrix:mb_i8
                        resultMatrix:mc_i8];
        [mm_f16 encodeToCommandBuffer:cb
                           leftMatrix:ma_f16
                          rightMatrix:mb_f16
                         resultMatrix:mc_f16];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);

        uint64_t diff_accel = 0, diff_i8 = 0, diff_f16 = 0, diff_ham = 0;
        for (uint32_t r = 0; r < m; r++) {
            const float *mps_i8_row =
                (const float *)((const uint8_t *)bc_i8.contents +
                                (size_t)r * rc_f32);
            const __fp16 *mps_f16_row =
                (const __fp16 *)((const uint8_t *)bc_f16.contents +
                                 (size_t)r * rc_f16);
            for (uint32_t j = 0; j < n; j++) {
                const size_t idx = (size_t)r * n + j;
                const float ov = ours[idx];
                diff_accel +=
                    memcmp(&ov, &fc_accel[idx], sizeof(float)) != 0;
                diff_i8 +=
                    memcmp(&ov, &mps_i8_row[j], sizeof(float)) != 0;
                const __fp16 want_h = (__fp16)ov;
                diff_f16 +=
                    memcmp(&want_h, &mps_f16_row[j], sizeof(__fp16)) != 0;
                const uint32_t want_ham =
                    (uint32_t)(((int64_t)k_bits - (int64_t)ours_i32[idx]) / 2);
                diff_ham += ours_ham[idx] != want_ham;
            }
        }
        if (diff_accel || diff_i8 || diff_f16 || diff_ham) {
            fprintf(stderr,
                    "bgemm_hw %ux%ux%u: diff_accel=%llu diff_i8=%llu "
                    "diff_f16=%llu diff_ham=%llu\n",
                    m, n, k_bits, (unsigned long long)diff_accel,
                    (unsigned long long)diff_i8, (unsigned long long)diff_f16,
                    (unsigned long long)diff_ham);
        }
        CHECK(diff_accel == 0);
        CHECK(diff_i8 == 0);
        CHECK(diff_f16 == 0);
        CHECK(diff_ham == 0);

        free(a);
        free(b);
        free(ours);
        free(ours_i32);
        free(ours_ham);
        free(fa);
        free(fb);
        free(fc_accel);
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
        check_apple_parity(dev, q, 64, 64, 1024, 0x1001u);
        check_apple_parity(dev, q, 129, 257, 1025, 0x2002u);
        check_apple_parity(dev, q, 512, 512, 2048, 0x3003u);
        check_apple_parity(dev, q, 16, 513, 1025, 0x4004u);
        check_apple_parity(dev, q, 1, 513, 1027, 0x5005u);
        check_apple_parity(dev, q, 33, 35, 4099, 0x6006u);
    }
}

int main(int argc, char **argv)
{
    if (!bm_sme_bi32_present()) {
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
