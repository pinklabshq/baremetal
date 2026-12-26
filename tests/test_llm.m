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

#include <baremetal/llm.h>

#include "sample_sort.h"

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static uint32_t next_u32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static inline uint16_t f32_to_f16(float v)
{
    _Float16 h = (_Float16)v;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

static inline float f16_to_f32(uint16_t b)
{
    _Float16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}

static void fill_f16_range(uint16_t *p, size_t n, uint32_t seed, float lo,
                           float hi)
{
    uint32_t s = seed | 1u;
    float span = hi - lo;
    for (size_t i = 0u; i < n; i++) {
        float u = (float)(next_u32(&s) >> 16) / 65535.0f;
        p[i] = f32_to_f16(lo + u * span);
    }
}

static void fill_w4_random(uint8_t *w, uint16_t *sc, uint8_t *z, uint32_t n,
                           uint32_t k, uint32_t gs, int has_zeros,
                           float max_scale, uint32_t seed)
{
    uint32_t s = seed | 1u;
    const size_t wb = bm_qgemm_w_bytes(n, k);
    for (size_t i = 0u; i < wb; i++) {
        w[i] = (uint8_t)(next_u32(&s) & 0xFFu);
    }
    const size_t sc_cnt = bm_qgemm_scales_count(n, k, gs);
    for (size_t i = 0u; i < sc_cnt; i++) {
        int v = (int)(next_u32(&s) & 7u) + 1;
        sc[i] = f32_to_f16(((float)v / 8.0f) * max_scale);
    }
    if (has_zeros && z != NULL) {
        const size_t zb = bm_qgemm_zeros_bytes(n, k, gs);
        for (size_t i = 0u; i < zb; i++) {
            uint32_t r = next_u32(&s);
            uint8_t z0 = (uint8_t)(6u + (r & 3u));
            uint8_t z1 = (uint8_t)(6u + ((r >> 2) & 3u));
            z[i] = (uint8_t)(z0 | (z1 << 4));
        }
        if ((sc_cnt & 1u) != 0u) {
            z[zb - 1u] &= 0x0Fu;
        }
    }
}

// ---------------------------------------------------------------------------
// Non-hardware tests: descriptor validation and strict float32 sampler
// ---------------------------------------------------------------------------

static void test_desc_validation(void)
{
    bm_transformer_w4a16_desc base_layer = {
        .hidden_dim = 256u,
        .intermediate_dim = 512u,
        .heads_q = 4u,
        .heads_kv = 2u,
        .head_dim = 64u,
        .group_size = 64u,
        .max_seq_len = 128u,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .has_zeros = 1,
    };
    bm_llm_w4a16_desc good = {
        .num_layers = 4u,
        .vocab_size = 128256u,
        .layer = base_layer,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    CHECK(bm_llm_w4a16_desc_check(&good) == BM_OK);
    CHECK(bm_llm_w4a16_desc_check(NULL) == BM_ERR_ARG);

    bm_llm_w4a16_desc d = good;
    d.num_layers = 1u;
    d.vocab_size = 1u;
    d.embed_is_w4a16 = 0;
    d.lm_head_has_zeros = 0;
    CHECK(bm_llm_w4a16_desc_check(&d) == BM_OK);

    d = good;
    d.num_layers = BM_LLM_MAX_LAYERS;
    d.vocab_size = 151936u;
    d.lm_head_is_fp16 = 1;
    d.lm_head_has_zeros = 0;
    CHECK(bm_llm_w4a16_desc_check(&d) == BM_OK);

    d = good;
    d.vocab_size = 137u;
    d.layer.group_size = 32u;
    d.layer.rope_layout = BM_ROPE_INTERLEAVED;
    CHECK(bm_llm_w4a16_desc_check(&d) == BM_OK);

    d = good;
    d.num_layers = 0u;
    CHECK(bm_llm_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.num_layers = BM_LLM_MAX_LAYERS + 1u;
    CHECK(bm_llm_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.vocab_size = 0u;
    CHECK(bm_llm_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.vocab_size = (uint32_t)INT32_MAX + 1u;
    CHECK(bm_llm_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.embed_is_w4a16 = 2;
    CHECK(bm_llm_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.lm_head_has_zeros = 2;
    CHECK(bm_llm_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.lm_head_is_fp16 = 2;
    CHECK(bm_llm_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.lm_head_is_fp16 = 1;
    d.lm_head_has_zeros = 1;
    CHECK(bm_llm_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.layer.heads_kv = 3u;
    CHECK(bm_llm_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.layer.intermediate_dim = 0x80000000u;
    CHECK(bm_llm_w4a16_desc_check(&d) == BM_ERR_RANGE);
}

static void test_sampler_f16(void)
{
    uint16_t logits[16];
    for (uint32_t i = 0u; i < 16u; i++) {
        logits[i] = f32_to_f16(-4.0f + 0.25f * (float)i);
    }
    // Create exact tie at indices 5 and 12 (lowest index 5 must win)
    logits[5] = f32_to_f16(7.5f);
    logits[12] = f32_to_f16(7.5f);

    uint32_t tok = 999u;
    CHECK(bm_llm_sample_f16(logits, 16u, NULL, NULL, &tok) == BM_OK);
    CHECK(tok == 5u);

    bm_llm_sample_params greedy = {.temperature = 0.0f};
    tok = 999u;
    CHECK(bm_llm_sample_f16(logits, 16u, &greedy, NULL, &tok) == BM_OK);
    CHECK(tok == 5u);

    // Single-vocab edge case
    uint16_t one_logit[1] = {f32_to_f16(-12.5f)};
    CHECK(bm_llm_sample_f16(one_logit, 1u, NULL, NULL, &tok) == BM_OK);
    CHECK(tok == 0u);

    // Large 128,256 vocab greedy check
    const uint32_t big_v = 128256u;
    uint16_t *big = malloc((size_t)big_v * 2u);
    CHECK(big != NULL);
    for (uint32_t i = 0u; i < big_v; i++) {
        big[i] = f32_to_f16(-2.0f);
    }
    big[91234u] = f32_to_f16(9.25f);
    big[120000u] = f32_to_f16(9.25f);
    CHECK(bm_llm_sample_f16(big, big_v, NULL, NULL, &tok) == BM_OK);
    CHECK(tok == 91234u);
    free(big);

    // Deterministic reproducibility & top_k = 1 == greedy
    uint64_t r1 = 0x123456789abcdef0ull;
    uint64_t r2 = 0x123456789abcdef0ull;
    bm_llm_sample_params p_k1 = {
        .temperature = 0.9f, .top_k = 1u, .top_p = 1.0f, .seed = 1u};
    CHECK(bm_llm_sample_f16(logits, 16u, &p_k1, &r1, &tok) == BM_OK);
    CHECK(tok == 5u);
    CHECK(r1 != r2);

    // top_k = 3 must stay strictly inside top 3 indices {5, 12, 15}
    uint16_t dist[8] = {
        f32_to_f16(-5.0f), f32_to_f16(2.0f),  f32_to_f16(-5.0f),
        f32_to_f16(2.5f),  f32_to_f16(-5.0f), f32_to_f16(1.5f),
        f32_to_f16(-5.0f), f32_to_f16(-5.0f),
    };
    bm_llm_sample_params p_k3 = {
        .temperature = 1.0f, .top_k = 3u, .top_p = 1.0f, .seed = 77u};
    uint64_t rng_a = 77ull, rng_b = 77ull;
    uint32_t hist[8] = {0};
    for (int i = 0; i < 600; i++) {
        uint32_t ta = 99u, tb = 99u;
        CHECK(bm_llm_sample_f16(dist, 8u, &p_k3, &rng_a, &ta) == BM_OK);
        CHECK(bm_llm_sample_f16(dist, 8u, &p_k3, &rng_b, &tb) == BM_OK);
        CHECK(ta == tb);
        CHECK(ta == 1u || ta == 3u || ta == 5u);
        if (ta < 8u) {
            hist[ta]++;
        }
    }
    CHECK(hist[3] > hist[1] && hist[1] > hist[5] && hist[5] > 20u);

    // top_p nucleus filter: logits [4.0, 2.0, 0.0, -4.0] -> p0 ~= 0.866
    // With top_p = 0.80, only index 0 stays in nucleus; with top_p = 0.95,
    // indices {0, 1} stay in nucleus and never {2, 3}.
    uint16_t nuc[4] = {f32_to_f16(4.0f), f32_to_f16(2.0f), f32_to_f16(0.0f),
                       f32_to_f16(-4.0f)};
    bm_llm_sample_params p_nuc1 = {
        .temperature = 1.0f, .top_k = 0u, .top_p = 0.80f, .seed = 9u};
    bm_llm_sample_params p_nuc2 = {
        .temperature = 1.0f, .top_k = 0u, .top_p = 0.95f, .seed = 9u};
    uint64_t rn1 = 9ull, rn2 = 9ull;
    uint32_t hit1 = 0u;
    for (int i = 0; i < 400; i++) {
        uint32_t t1 = 99u, t2 = 99u;
        CHECK(bm_llm_sample_f16(nuc, 4u, &p_nuc1, &rn1, &t1) == BM_OK);
        CHECK(t1 == 0u);
        CHECK(bm_llm_sample_f16(nuc, 4u, &p_nuc2, &rn2, &t2) == BM_OK);
        CHECK(t2 == 0u || t2 == 1u);
        if (t2 == 1u) {
            hit1++;
        }
    }
    CHECK(hit1 > 10u);

    // Full softmax (top_k = 0, top_p = 1.0) path
    bm_llm_sample_params p_full = {
        .temperature = 1.0f, .top_k = 0u, .top_p = 1.0f, .seed = 123u};
    uint64_t rf = 123ull;
    uint32_t seen2 = 0u;
    for (int i = 0; i < 500; i++) {
        uint32_t tf = 99u;
        CHECK(bm_llm_sample_f16(nuc, 4u, &p_full, &rf, &tf) == BM_OK);
        CHECK(tf < 4u);
        if (tf == 2u) {
            seen2++;
        }
    }
    CHECK(seen2 > 0u);

    // Invalid parameter & non-finite logit rejection (token_out untouched)
    uint32_t guard = 0xCAFEu;
    uint64_t rdummy = 1ull;
    CHECK(bm_llm_sample_f16(NULL, 4u, NULL, NULL, &guard) == BM_ERR_ARG);
    CHECK(bm_llm_sample_f16(nuc, 0u, NULL, NULL, &guard) == BM_ERR_ARG);
    CHECK(bm_llm_sample_f16(nuc, 4u, NULL, NULL, NULL) == BM_ERR_ARG);
    bm_llm_sample_params bad = {.temperature = -0.1f, .top_k = 0u, .top_p = 1.0f};
    CHECK(bm_llm_sample_f16(nuc, 4u, &bad, &rdummy, &guard) == BM_ERR_ARG);
    bad = (bm_llm_sample_params){.temperature = NAN, .top_p = 1.0f};
    CHECK(bm_llm_sample_f16(nuc, 4u, &bad, &rdummy, &guard) == BM_ERR_ARG);
    bad = (bm_llm_sample_params){.temperature = INFINITY, .top_p = 1.0f};
    CHECK(bm_llm_sample_f16(nuc, 4u, &bad, &rdummy, &guard) == BM_ERR_ARG);
    bad = (bm_llm_sample_params){.temperature = 0.8f, .top_p = 1.0f};
    CHECK(bm_llm_sample_f16(nuc, 4u, &bad, NULL, &guard) == BM_ERR_ARG);
    bad = (bm_llm_sample_params){.temperature = 0.8f, .top_p = 0.0f};
    CHECK(bm_llm_sample_f16(nuc, 4u, &bad, &rdummy, &guard) == BM_ERR_ARG);
    bad = (bm_llm_sample_params){.temperature = 0.8f, .top_p = -0.2f};
    CHECK(bm_llm_sample_f16(nuc, 4u, &bad, &rdummy, &guard) == BM_ERR_ARG);
    bad = (bm_llm_sample_params){.temperature = 0.8f, .top_p = 1.01f};
    CHECK(bm_llm_sample_f16(nuc, 4u, &bad, &rdummy, &guard) == BM_ERR_ARG);
    bad = (bm_llm_sample_params){.temperature = 0.8f, .top_p = NAN};
    CHECK(bm_llm_sample_f16(nuc, 4u, &bad, &rdummy, &guard) == BM_ERR_ARG);
    bad = (bm_llm_sample_params){.temperature = 0.0f, .top_p = 1.5f};
    CHECK(bm_llm_sample_f16(nuc, 4u, &bad, &rdummy, &guard) == BM_ERR_ARG);
    CHECK(guard == 0xCAFEu);

    uint16_t nan_logits[4] = {f32_to_f16(1.0f), 0x7e00u, f32_to_f16(2.0f),
                              f32_to_f16(0.5f)};
    CHECK(bm_llm_sample_f16(nan_logits, 4u, NULL, NULL, &guard) ==
          BM_ERR_NONFINITE);
    CHECK(bm_llm_sample_f16(nan_logits, 4u, &p_full, &rdummy, &guard) ==
          BM_ERR_NONFINITE);
    nan_logits[1] = 0x7c00u; // +inf
    CHECK(bm_llm_sample_f16(nan_logits, 4u, NULL, NULL, &guard) ==
          BM_ERR_NONFINITE);
    nan_logits[1] = 0xfc00u; // -inf
    CHECK(bm_llm_sample_f16(nan_logits, 4u, NULL, NULL, &guard) ==
          BM_ERR_NONFINITE);
    CHECK(guard == 0xCAFEu);
}

// ---------------------------------------------------------------------------
// Sampler ordering and exactness
//
// A nucleus sample (top_k = 0) orders the whole vocabulary, which at 128,256
// candidates is most of the cost of a decode step. The order now comes from a
// radix key rather than qsort, so these checks pin the order itself against
// qsort over every shape that matters, and the sampled token against a copy of
// the qsort implementation the change replaced.
// ---------------------------------------------------------------------------

// One row of the distributions both checks draw from: 0 uniform, 1 all equal,
// 2 +0.0 against -0.0 with ties, 3 four distinct values, 4 peaked with a
// geometric tail, 5 clustered around a few levels.
static void fill_sampler_row(uint16_t *row, uint32_t v, uint32_t dist,
                             uint32_t *seed)
{
    static const float four[4] = {3.25f, -1.0f, 0.0f, 7.5f};
    static const uint16_t ext[6] = {0x0001u, 0x8001u, 0x03FFu,
                                    0x7BFFu, 0xFBFFu, 0x0000u};
    for (uint32_t i = 0u; i < v; i++) {
        switch (dist) {
        case 0u:
            row[i] = f32_to_f16(-128.0f +
                                0.25f * (float)(next_u32(seed) % 1024u));
            break;
        case 1u:
            row[i] = f32_to_f16(1.5f);
            break;
        case 2u:
            row[i] = (uint16_t)((i % 3u) == 0u ? 0x8000u : 0x0000u);
            break;
        case 3u:
            row[i] = f32_to_f16(four[next_u32(seed) % 4u]);
            break;
        case 4u:
            row[i] = f32_to_f16(-0.0625f * (float)(next_u32(seed) % 512u));
            break;
        default:
            row[i] = ext[next_u32(seed) % 6u];
            break;
        }
    }
    if (dist == 4u) {
        row[v / 2u] = f32_to_f16(12.5f);
        row[0] = f32_to_f16(12.5f);
    }
}

static void test_sampler_order_radix(void)
{
    static const uint32_t vocab[] = {2u,   3u,    5u,    7u,    9u,
                                     16u,  17u,   255u,  256u,  257u,
                                     4096u, 32000u, 128256u};
    const uint32_t n_dist = 6u;
    uint32_t seed = 0xB5297A4Du;
    for (size_t si = 0u; si < sizeof vocab / sizeof *vocab; si++) {
        const uint32_t v = vocab[si];
        uint16_t *row = malloc((size_t)v * sizeof *row);
        bm_sample_cand *sorted = malloc((size_t)v * sizeof *sorted);
        bm_sample_cand *radix = malloc((size_t)v * sizeof *radix);
        unsigned char *seen = malloc((size_t)v);
        void *block = malloc(bm_sample_sort_scratch_bytes(v));
        CHECK(row != NULL && sorted != NULL && radix != NULL && seen != NULL &&
              block != NULL);
        if (row == NULL || sorted == NULL || radix == NULL || seen == NULL ||
            block == NULL) {
            free(row);
            free(sorted);
            free(radix);
            free(seen);
            free(block);
            continue;
        }
        for (uint32_t d = 0u; d < n_dist; d++) {
            fill_sampler_row(row, v, d, &seed);
            for (uint32_t i = 0u; i < v; i++) {
                sorted[i] = (bm_sample_cand){f16_to_f32(row[i]), i};
            }
            memcpy(radix, sorted, (size_t)v * sizeof *radix);
            qsort(sorted, v, sizeof *sorted, bm_sample_cmp_desc);
            bm_sample_sort_scratch scratch =
                bm_sample_sort_scratch_init(block, v);
            bm_sample_sort_full(radix, row, &scratch, v);
            uint32_t mismatch = 0u;
            for (uint32_t i = 0u; i < v; i++) {
                if (memcmp(&sorted[i], &radix[i], sizeof sorted[i]) != 0) {
                    mismatch++;
                }
            }
            CHECK(mismatch == 0u);
            memset(seen, 0, (size_t)v);
            uint32_t dup = 0u;
            for (uint32_t i = 0u; i < v; i++) {
                if (radix[i].idx >= v || seen[radix[i].idx]) {
                    dup++;
                } else {
                    seen[radix[i].idx] = 1u;
                }
            }
            CHECK(dup == 0u);
        }
        free(row);
        free(sorted);
        free(radix);
        free(seen);
        free(block);
    }
}

typedef struct ref_cand {
    float val;
    uint32_t idx;
} ref_cand;

static int ref_cmp_cand_desc(const void *pa, const void *pb)
{
    const ref_cand *a = pa;
    const ref_cand *b = pb;
    if (a->val > b->val) {
        return -1;
    }
    if (a->val < b->val) {
        return 1;
    }
    return (a->idx > b->idx) - (a->idx < b->idx);
}

static inline int ref_cand_worse(ref_cand a, ref_cand b)
{
    return (a.val < b.val) || (a.val == b.val && a.idx > b.idx);
}

static void ref_heap_sift_down(ref_cand *heap, uint32_t n, uint32_t pos)
{
    ref_cand item = heap[pos];
    for (;;) {
        uint32_t left = (pos << 1) + 1u;
        if (left >= n) {
            break;
        }
        uint32_t worst = left;
        uint32_t right = left + 1u;
        if (right < n && ref_cand_worse(heap[right], heap[left])) {
            worst = right;
        }
        if (!ref_cand_worse(heap[worst], item)) {
            break;
        }
        heap[pos] = heap[worst];
        pos = worst;
    }
    heap[pos] = item;
}

static inline uint64_t ref_splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// The sampler as it stood when qsort did the ordering, kept here as the
// reference the radix sort has to reproduce: same order (value descending, then
// token index ascending), same double accumulation and the same rng draw.
static bm_status ref_sample_f16(const uint16_t *logits_f16, uint32_t vocab_size,
                                const bm_llm_sample_params *params,
                                uint64_t *rng_state, uint32_t *token_out)
{
    float max_v = -INFINITY;
    uint32_t max_i = 0u;
    for (uint32_t i = 0u; i < vocab_size; i++) {
        float v = f16_to_f32(logits_f16[i]);
        if (!isfinite(v)) {
            return BM_ERR_NONFINITE;
        }
        if (i == 0u || v > max_v) {
            max_v = v;
            max_i = i;
        }
    }
    const int greedy = (params == NULL || params->temperature == 0.0f);
    if (greedy) {
        *token_out = max_i;
        return BM_OK;
    }

    uint64_t r = ref_splitmix64(rng_state);
    double u = (double)(r >> 11) * (1.0 / 9007199254740992.0);
    const uint32_t k = (params->top_k == 0u || params->top_k > vocab_size)
                           ? vocab_size
                           : params->top_k;
    if (k == 1u) {
        *token_out = max_i;
        return BM_OK;
    }

    const float inv_t = 1.0f / params->temperature;
    if (k == vocab_size && params->top_p >= 1.0f) {
        double sum_p = 0.0;
        for (uint32_t i = 0u; i < vocab_size; i++) {
            float v = f16_to_f32(logits_f16[i]);
            sum_p += (double)expf((v - max_v) * inv_t);
        }
        double target = u * sum_p;
        double acc = 0.0;
        uint32_t picked = vocab_size - 1u;
        for (uint32_t i = 0u; i < vocab_size; i++) {
            float v = f16_to_f32(logits_f16[i]);
            acc += (double)expf((v - max_v) * inv_t);
            if (acc > target) {
                picked = i;
                break;
            }
        }
        *token_out = picked;
        return BM_OK;
    }

    ref_cand *cands = malloc((size_t)k * sizeof *cands);
    if (cands == NULL) {
        return BM_ERR_MEMORY;
    }
    if (k < vocab_size) {
        for (uint32_t i = 0u; i < k; i++) {
            cands[i] = (ref_cand){f16_to_f32(logits_f16[i]), i};
        }
        for (uint32_t p = k >> 1; p > 0u; p--) {
            ref_heap_sift_down(cands, k, p - 1u);
        }
        for (uint32_t i = k; i < vocab_size; i++) {
            ref_cand cur = {f16_to_f32(logits_f16[i]), i};
            if (ref_cand_worse(cands[0], cur)) {
                cands[0] = cur;
                ref_heap_sift_down(cands, k, 0u);
            }
        }
    } else {
        for (uint32_t i = 0u; i < vocab_size; i++) {
            cands[i] = (ref_cand){f16_to_f32(logits_f16[i]), i};
        }
    }
    qsort(cands, k, sizeof *cands, ref_cmp_cand_desc);

    const float top_v = cands[0].val;
    double total_sum = 0.0;
    for (uint32_t i = 0u; i < k; i++) {
        float w = expf((cands[i].val - top_v) * inv_t);
        cands[i].val = w;
        total_sum += (double)w;
    }

    const double p_thresh = (double)params->top_p * total_sum;
    double kept_sum = 0.0;
    uint32_t cut = 0u;
    for (uint32_t i = 0u; i < k; i++) {
        kept_sum += (double)cands[i].val;
        cut = i + 1u;
        if (kept_sum >= p_thresh) {
            break;
        }
    }

    double target = u * kept_sum;
    double acc = 0.0;
    uint32_t picked = cands[cut - 1u].idx;
    for (uint32_t i = 0u; i < cut; i++) {
        acc += (double)cands[i].val;
        if (acc > target) {
            picked = cands[i].idx;
            break;
        }
    }
    free(cands);
    *token_out = picked;
    return BM_OK;
}

static void test_sampler_exactness(void)
{
    static const uint32_t vocab[] = {2u,    3u,    7u,    16u,
                                     256u,  1024u, 32000u, 128256u};
    bm_llm_sample_params cfgs[6] = {
        {.temperature = 0.8f, .top_k = 0u, .top_p = 0.95f, .seed = 11u},
        {.temperature = 1.0f, .top_k = 0u, .top_p = 0.50f, .seed = 12u},
        {.temperature = 1.0f, .top_k = 0u, .top_p = 1.00f, .seed = 13u},
        {.temperature = 1.3f, .top_k = 0u, .top_p = 0.99f, .seed = 14u},
        {.temperature = 0.9f, .top_k = 40u, .top_p = 0.95f, .seed = 15u},
        {.temperature = 0.7f, .top_k = 256u, .top_p = 1.00f, .seed = 16u},
    };
    const uint32_t n_dist = 6u;
    const uint32_t n_cfg = 6u;
    unsigned long draws = 0ul;
    uint32_t seed = 0x9E3779B9u;

    for (size_t si = 0u; si < sizeof vocab / sizeof *vocab; si++) {
        const uint32_t v = vocab[si];
        // Ordering the whole vocabulary is the expensive side of the reference,
        // so the two largest vocabularies take fewer rows. The order itself is
        // covered element by element in test_sampler_order_radix().
        const uint32_t rows = (v >= 32000u) ? 4u : 32u;
        uint16_t *row = malloc((size_t)v * sizeof *row);
        CHECK(row != NULL);
        if (row == NULL) {
            continue;
        }
        for (uint32_t d = 0u; d < n_dist; d++) {
            for (uint32_t r = 0u; r < rows; r++) {
                fill_sampler_row(row, v, d, &seed);
                for (uint32_t c = 0u; c < n_cfg; c++) {
                    uint64_t ra =
                        (uint64_t)seed * 0x2545F4914F6CDD1Dull + 0x1234u;
                    uint64_t rb = ra;
                    uint32_t ta = 0xFFFFFFFFu;
                    uint32_t tb = 0xFFFFFFFFu;
                    CHECK(bm_llm_sample_f16(row, v, &cfgs[c], &ra, &ta) ==
                          BM_OK);
                    CHECK(ref_sample_f16(row, v, &cfgs[c], &rb, &tb) == BM_OK);
                    CHECK(ta == tb);
                    CHECK(ra == rb);
                    draws++;
                }
            }
        }
        // The full-vocabulary order only reproduces qsort's on finite keys, and
        // the sampler rejects a row that is not finite before ordering it.
        bm_llm_sample_params nuc = {
            .temperature = 0.8f, .top_k = 0u, .top_p = 0.95f, .seed = 17u};
        const uint16_t bad_keys[3] = {0x7E00u, 0x7C00u, 0xFC00u};
        for (int b = 0; b < 3; b++) {
            uint64_t rng_a = 5ull;
            uint64_t rng_b = 5ull;
            uint32_t tok = 0xCAFEu;
            fill_sampler_row(row, v, 0u, &seed);
            row[v / 3u] = bad_keys[b];
            CHECK(bm_llm_sample_f16(row, v, &nuc, &rng_a, &tok) ==
                  BM_ERR_NONFINITE);
            CHECK(ref_sample_f16(row, v, &nuc, &rng_b, &tok) ==
                  BM_ERR_NONFINITE);
            CHECK(rng_a == rng_b);
        }
        free(row);
    }
    CHECK(draws > 7000ul);
}

// ---------------------------------------------------------------------------
// Independent double-precision CPU reference for multi-layer W4A16 LLM
// ---------------------------------------------------------------------------

static void ref_w4_matmul_f64(const double *a, uint32_t m, uint32_t n,
                              uint32_t k, uint32_t gs, const uint8_t *w,
                              const uint16_t *sc, const uint8_t *z, double *c)
{
    const uint32_t ng = k / gs;
    for (uint32_t r = 0u; r < m; r++) {
        const double *ar = a + (size_t)r * k;
        double *cr = c + (size_t)r * n;
        for (uint32_t col = 0u; col < n; col++) {
            const uint8_t *wr = w + (size_t)col * (k / 2u);
            const uint16_t *sr = sc + (size_t)col * ng;
            double sum = 0.0;
            for (uint32_t g = 0u; g < ng; g++) {
                _Float16 s16;
                memcpy(&s16, &sr[g], 2);
                int zp = 0;
                if (z != NULL) {
                    size_t zi = (size_t)col * ng + g;
                    zp = (zi & 1u) ? ((z[zi >> 1] >> 4) & 0xFu)
                                   : (z[zi >> 1] & 0xFu);
                }
                const uint32_t k0 = g * gs;
                for (uint32_t j = 0u; j < gs; j += 2u) {
                    uint8_t b = wr[(k0 + j) >> 1];
                    int q0 = b & 0xFu;
                    int q1 = (b >> 4) & 0xFu;
                    double w0 = (double)(s16 * (_Float16)(q0 - zp));
                    double w1 = (double)(s16 * (_Float16)(q1 - zp));
                    sum += ar[k0 + j] * w0 + ar[k0 + j + 1u] * w1;
                }
            }
            cr[col] = sum;
        }
    }
}

static void ref_f16_matmul_nt_f64(const double *a, uint32_t m, uint32_t n,
                                  uint32_t k, const uint16_t *w, double *c)
{
    for (uint32_t r = 0u; r < m; r++) {
        const double *ar = a + (size_t)r * k;
        double *cr = c + (size_t)r * n;
        for (uint32_t col = 0u; col < n; col++) {
            const uint16_t *wr = w + (size_t)col * k;
            double sum = 0.0;
            for (uint32_t j = 0u; j < k; j++) {
                sum += ar[j] * (double)f16_to_f32(wr[j]);
            }
            cr[col] = sum;
        }
    }
}

typedef struct host_layer_w {
    const uint16_t *norm_attn_w;
    const uint16_t *norm_ffn_w;
    const uint8_t *qkv_w;
    const uint16_t *qkv_s;
    const uint8_t *qkv_z;
    const uint8_t *o_w;
    const uint16_t *o_s;
    const uint8_t *o_z;
    const uint8_t *gate_up_w;
    const uint16_t *gate_up_s;
    const uint8_t *gate_up_z;
    const uint8_t *down_w;
    const uint16_t *down_s;
    const uint8_t *down_z;
} host_layer_w;

static void ref_layer_f64(const bm_transformer_w4a16_desc *d,
                          const host_layer_w *w, const double *x_in,
                          double *k_cache, double *v_cache, double *out_f64,
                          uint32_t seq_q, uint32_t pos_offset)
{
    const uint32_t H = d->hidden_dim;
    const uint32_t inter = d->intermediate_dim;
    const uint32_t Hq = d->heads_q;
    const uint32_t Hkv = d->heads_kv;
    const uint32_t D = d->head_dim;
    const uint32_t hd = D / 2u;
    const uint32_t gs = d->group_size;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    const uint32_t seq_kv = pos_offset + seq_q;

    double *h1 = malloc((size_t)seq_q * H * sizeof(double));
    double *qkv = malloc((size_t)seq_q * n_qkv * sizeof(double));
    double *q = malloc((size_t)Hq * seq_q * D * sizeof(double));
    double *attn = calloc((size_t)seq_q * H, sizeof(double));
    double *o_out = malloc((size_t)seq_q * H * sizeof(double));
    double *res_mid = malloc((size_t)seq_q * H * sizeof(double));
    double *h2 = malloc((size_t)seq_q * H * sizeof(double));
    double *gu = malloc((size_t)seq_q * n_gu * sizeof(double));
    double *ffn = malloc((size_t)seq_q * inter * sizeof(double));
    double *dn_out = malloc((size_t)seq_q * H * sizeof(double));
    double *scores = malloc((size_t)seq_kv * sizeof(double));

    for (uint32_t r = 0u; r < seq_q; r++) {
        double ss = 0.0;
        for (uint32_t j = 0u; j < H; j++) {
            double v = x_in[(size_t)r * H + j];
            ss += v * v;
        }
        double inv = 1.0 / sqrt(ss / (double)H + (double)d->eps);
        for (uint32_t j = 0u; j < H; j++) {
            h1[(size_t)r * H + j] = x_in[(size_t)r * H + j] * inv *
                                    (double)f16_to_f32(w->norm_attn_w[j]);
        }
    }

    ref_w4_matmul_f64(h1, seq_q, n_qkv, H, gs, w->qkv_w, w->qkv_s, w->qkv_z,
                      qkv);

    double inv_freq[64];
    for (uint32_t j = 0u; j < hd; j++) {
        inv_freq[j] = pow((double)d->rope_theta, -2.0 * (double)j / (double)D);
    }
    for (uint32_t s = 0u; s < seq_q; s++) {
        const uint32_t pos = pos_offset + s;
        for (uint32_t h = 0u; h < Hq; h++) {
            const double *src = qkv + (size_t)s * n_qkv + (size_t)h * D;
            double *dst = q + ((size_t)h * seq_q + s) * D;
            for (uint32_t j = 0u; j < hd; j++) {
                double ang = (double)pos * inv_freq[j];
                double cv = cos(ang), sv = sin(ang);
                uint32_t i0 = (d->rope_layout == BM_ROPE_INTERLEAVED) ? (2u * j)
                                                                      : j;
                uint32_t i1 = (d->rope_layout == BM_ROPE_INTERLEAVED)
                                  ? (2u * j + 1u)
                                  : (j + hd);
                dst[i0] = src[i0] * cv - src[i1] * sv;
                dst[i1] = src[i1] * cv + src[i0] * sv;
            }
        }
        for (uint32_t h = 0u; h < Hkv; h++) {
            const double *ksrc =
                qkv + (size_t)s * n_qkv + (size_t)(Hq + h) * D;
            const double *vsrc =
                qkv + (size_t)s * n_qkv + (size_t)(Hq + Hkv + h) * D;
            double *kdst = k_cache + ((size_t)h * d->max_seq_len + pos) * D;
            double *vdst = v_cache + ((size_t)h * d->max_seq_len + pos) * D;
            for (uint32_t j = 0u; j < hd; j++) {
                double ang = (double)pos * inv_freq[j];
                double cv = cos(ang), sv = sin(ang);
                uint32_t i0 = (d->rope_layout == BM_ROPE_INTERLEAVED) ? (2u * j)
                                                                      : j;
                uint32_t i1 = (d->rope_layout == BM_ROPE_INTERLEAVED)
                                  ? (2u * j + 1u)
                                  : (j + hd);
                kdst[i0] = ksrc[i0] * cv - ksrc[i1] * sv;
                kdst[i1] = ksrc[i1] * cv + ksrc[i0] * sv;
            }
            memcpy(vdst, vsrc, (size_t)D * sizeof(double));
        }
    }

    const double scale = 1.0 / sqrt((double)D);
    const uint32_t g_ratio = Hq / Hkv;
    for (uint32_t h = 0u; h < Hq; h++) {
        const uint32_t kh = h / g_ratio;
        for (uint32_t qi = 0u; qi < seq_q; qi++) {
            const uint32_t lim = (seq_q > 1u) ? (pos_offset + qi + 1u) : seq_kv;
            const double *qr = q + ((size_t)h * seq_q + qi) * D;
            double mx = -INFINITY;
            for (uint32_t j = 0u; j < lim; j++) {
                const double *kr =
                    k_cache + ((size_t)kh * d->max_seq_len + j) * D;
                double dot = 0.0;
                for (uint32_t c = 0u; c < D; c++) {
                    dot += qr[c] * kr[c];
                }
                scores[j] = dot * scale;
                if (scores[j] > mx) {
                    mx = scores[j];
                }
            }
            double sm = 0.0;
            for (uint32_t j = 0u; j < lim; j++) {
                scores[j] = exp(scores[j] - mx);
                sm += scores[j];
            }
            double *ao = attn + (size_t)qi * H + (size_t)h * D;
            for (uint32_t j = 0u; j < lim; j++) {
                double wt = scores[j] / sm;
                const double *vr =
                    v_cache + ((size_t)kh * d->max_seq_len + j) * D;
                for (uint32_t c = 0u; c < D; c++) {
                    ao[c] += wt * vr[c];
                }
            }
        }
    }

    ref_w4_matmul_f64(attn, seq_q, H, H, gs, w->o_w, w->o_s, w->o_z, o_out);

    for (uint32_t r = 0u; r < seq_q; r++) {
        double ss = 0.0;
        for (uint32_t j = 0u; j < H; j++) {
            double v = x_in[(size_t)r * H + j] + o_out[(size_t)r * H + j];
            res_mid[(size_t)r * H + j] = v;
            ss += v * v;
        }
        double inv = 1.0 / sqrt(ss / (double)H + (double)d->eps);
        for (uint32_t j = 0u; j < H; j++) {
            h2[(size_t)r * H + j] = res_mid[(size_t)r * H + j] * inv *
                                    (double)f16_to_f32(w->norm_ffn_w[j]);
        }
    }

    ref_w4_matmul_f64(h2, seq_q, n_gu, H, gs, w->gate_up_w, w->gate_up_s,
                      w->gate_up_z, gu);
    for (uint32_t r = 0u; r < seq_q; r++) {
        for (uint32_t j = 0u; j < inter; j++) {
            double gv = gu[(size_t)r * n_gu + j];
            double uv = gu[(size_t)r * n_gu + inter + j];
            ffn[(size_t)r * inter + j] = (gv / (1.0 + exp(-gv))) * uv;
        }
    }

    ref_w4_matmul_f64(ffn, seq_q, H, inter, gs, w->down_w, w->down_s, w->down_z,
                      dn_out);
    for (size_t i = 0u; i < (size_t)seq_q * H; i++) {
        out_f64[i] = res_mid[i] + dn_out[i];
    }

    free(h1);
    free(qkv);
    free(q);
    free(attn);
    free(o_out);
    free(res_mid);
    free(h2);
    free(gu);
    free(ffn);
    free(dn_out);
    free(scores);
}

// ---------------------------------------------------------------------------
// Hardware test model fixture
// ---------------------------------------------------------------------------

@interface BMTestLayerW : NSObject
@property(nonatomic, strong) id<MTLBuffer> normAttnW;
@property(nonatomic, strong) id<MTLBuffer> normFfnW;
@property(nonatomic, strong) id<MTLBuffer> qkvW;
@property(nonatomic, strong) id<MTLBuffer> qkvS;
@property(nonatomic, strong) id<MTLBuffer> qkvZ;
@property(nonatomic, strong) id<MTLBuffer> oW;
@property(nonatomic, strong) id<MTLBuffer> oS;
@property(nonatomic, strong) id<MTLBuffer> oZ;
@property(nonatomic, strong) id<MTLBuffer> guW;
@property(nonatomic, strong) id<MTLBuffer> guS;
@property(nonatomic, strong) id<MTLBuffer> guZ;
@property(nonatomic, strong) id<MTLBuffer> dnW;
@property(nonatomic, strong) id<MTLBuffer> dnS;
@property(nonatomic, strong) id<MTLBuffer> dnZ;
@end

@implementation BMTestLayerW
@end

@interface BMTestLLM : NSObject
@property(nonatomic, assign) bm_llm_w4a16_desc desc;
@property(nonatomic, strong) id<MTLBuffer> embedW;
@property(nonatomic, strong) id<MTLBuffer> embedS;
@property(nonatomic, strong) id<MTLBuffer> embedZ;
@property(nonatomic, strong) NSArray<BMTestLayerW *> *layers;
@property(nonatomic, strong) id<MTLBuffer> normFinalW;
@property(nonatomic, strong) id<MTLBuffer> lmHeadW;
@property(nonatomic, strong) id<MTLBuffer> lmHeadS;
@property(nonatomic, strong) id<MTLBuffer> lmHeadZ;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *kCaches;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *vCaches;
@end

@implementation BMTestLLM
@end

static BMTestLLM *make_test_llm(id<MTLDevice> dev,
                                const bm_llm_w4a16_desc *d, int tied,
                                int embed_has_zeros, uint32_t seed)
{
    const uint32_t L = d->num_layers;
    const uint32_t V = d->vocab_size;
    const uint32_t H = d->layer.hidden_dim;
    const uint32_t inter = d->layer.intermediate_dim;
    const uint32_t n_qkv = H + 2u * d->layer.heads_kv * d->layer.head_dim;
    const uint32_t n_gu = 2u * inter;
    const uint32_t gs = d->layer.group_size;
    const float sc_h = d->layer.has_zeros
                           ? (0.06f / sqrtf((float)H * (float)L))
                           : (0.25f / ((float)H * sqrtf((float)L)));
    const float sc_i = d->layer.has_zeros
                           ? (0.06f / sqrtf((float)inter * (float)L))
                           : (0.25f / ((float)inter * sqrtf((float)L)));

    BMTestLLM *m = [BMTestLLM new];
    m.desc = *d;

    if (d->embed_is_w4a16) {
        m.embedW = [dev newBufferWithLength:bm_qgemm_w_bytes(V, H)
                                    options:MTLResourceStorageModeShared];
        m.embedS =
            [dev newBufferWithLength:bm_qgemm_scales_count(V, H, gs) * 2u
                             options:MTLResourceStorageModeShared];
        if (embed_has_zeros) {
            m.embedZ =
                [dev newBufferWithLength:bm_qgemm_zeros_bytes(V, H, gs)
                                 options:MTLResourceStorageModeShared];
        }
        fill_w4_random(m.embedW.contents, m.embedS.contents,
                       embed_has_zeros ? m.embedZ.contents : NULL, V, H, gs,
                       embed_has_zeros, embed_has_zeros ? 0.08f : 0.04f,
                       seed + 1u);
    } else {
        m.embedW = [dev newBufferWithLength:(size_t)V * H * 2u
                                    options:MTLResourceStorageModeShared];
        fill_f16_range(m.embedW.contents, (size_t)V * H, seed + 1u, -0.5f,
                       0.5f);
    }

    NSMutableArray<BMTestLayerW *> *ls = [NSMutableArray arrayWithCapacity:L];
    m.kCaches = [NSMutableArray arrayWithCapacity:L];
    m.vCaches = [NSMutableArray arrayWithCapacity:L];
    const size_t kv_b = (size_t)d->layer.heads_kv * d->layer.max_seq_len *
                        d->layer.head_dim * 2u;

    for (uint32_t l = 0u; l < L; l++) {
        uint32_t ls_seed = seed + 100u * (l + 1u);
        BMTestLayerW *lw = [BMTestLayerW new];
        lw.normAttnW = [dev newBufferWithLength:(size_t)H * 2u
                                        options:MTLResourceStorageModeShared];
        lw.normFfnW = [dev newBufferWithLength:(size_t)H * 2u
                                       options:MTLResourceStorageModeShared];
        fill_f16_range(lw.normAttnW.contents, H, ls_seed + 1u, 0.75f, 1.25f);
        fill_f16_range(lw.normFfnW.contents, H, ls_seed + 2u, 0.75f, 1.25f);

        lw.qkvW = [dev newBufferWithLength:bm_qgemm_w_bytes(n_qkv, H)
                                   options:MTLResourceStorageModeShared];
        lw.qkvS =
            [dev newBufferWithLength:bm_qgemm_scales_count(n_qkv, H, gs) * 2u
                             options:MTLResourceStorageModeShared];
        lw.oW = [dev newBufferWithLength:bm_qgemm_w_bytes(H, H)
                                 options:MTLResourceStorageModeShared];
        lw.oS = [dev newBufferWithLength:bm_qgemm_scales_count(H, H, gs) * 2u
                                 options:MTLResourceStorageModeShared];
        lw.guW = [dev newBufferWithLength:bm_qgemm_w_bytes(n_gu, H)
                                  options:MTLResourceStorageModeShared];
        lw.guS =
            [dev newBufferWithLength:bm_qgemm_scales_count(n_gu, H, gs) * 2u
                             options:MTLResourceStorageModeShared];
        lw.dnW = [dev newBufferWithLength:bm_qgemm_w_bytes(H, inter)
                                  options:MTLResourceStorageModeShared];
        lw.dnS =
            [dev newBufferWithLength:bm_qgemm_scales_count(H, inter, gs) * 2u
                             options:MTLResourceStorageModeShared];
        if (d->layer.has_zeros) {
            lw.qkvZ =
                [dev newBufferWithLength:bm_qgemm_zeros_bytes(n_qkv, H, gs)
                                 options:MTLResourceStorageModeShared];
            lw.oZ = [dev newBufferWithLength:bm_qgemm_zeros_bytes(H, H, gs)
                                     options:MTLResourceStorageModeShared];
            lw.guZ =
                [dev newBufferWithLength:bm_qgemm_zeros_bytes(n_gu, H, gs)
                                 options:MTLResourceStorageModeShared];
            lw.dnZ =
                [dev newBufferWithLength:bm_qgemm_zeros_bytes(H, inter, gs)
                                 options:MTLResourceStorageModeShared];
        }
        fill_w4_random(lw.qkvW.contents, lw.qkvS.contents,
                       d->layer.has_zeros ? lw.qkvZ.contents : NULL, n_qkv, H,
                       gs, d->layer.has_zeros, sc_h, ls_seed + 10u);
        fill_w4_random(lw.oW.contents, lw.oS.contents,
                       d->layer.has_zeros ? lw.oZ.contents : NULL, H, H, gs,
                       d->layer.has_zeros, sc_h, ls_seed + 20u);
        fill_w4_random(lw.guW.contents, lw.guS.contents,
                       d->layer.has_zeros ? lw.guZ.contents : NULL, n_gu, H, gs,
                       d->layer.has_zeros, sc_h, ls_seed + 30u);
        fill_w4_random(lw.dnW.contents, lw.dnS.contents,
                       d->layer.has_zeros ? lw.dnZ.contents : NULL, H, inter,
                       gs, d->layer.has_zeros, sc_i, ls_seed + 40u);
        [ls addObject:lw];

        id<MTLBuffer> kc =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> vc =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        memset(kc.contents, 0, kv_b);
        memset(vc.contents, 0, kv_b);
        [m.kCaches addObject:kc];
        [m.vCaches addObject:vc];
    }
    m.layers = ls;

    m.normFinalW = [dev newBufferWithLength:(size_t)H * 2u
                                    options:MTLResourceStorageModeShared];
    fill_f16_range(m.normFinalW.contents, H, seed + 9001u, 0.75f, 1.25f);

    if (tied && d->embed_is_w4a16 && !d->lm_head_is_fp16 &&
        embed_has_zeros == d->lm_head_has_zeros) {
        m.lmHeadW = m.embedW;
        m.lmHeadS = m.embedS;
        m.lmHeadZ = m.embedZ;
    } else if (tied && !d->embed_is_w4a16 && d->lm_head_is_fp16) {
        m.lmHeadW = m.embedW;
    } else if (d->lm_head_is_fp16) {
        m.lmHeadW = [dev newBufferWithLength:(size_t)V * H * 2u
                                     options:MTLResourceStorageModeShared];
        fill_f16_range(m.lmHeadW.contents, (size_t)V * H, seed + 9002u,
                       -0.12f / sqrtf((float)H), 0.12f / sqrtf((float)H));
    } else {
        m.lmHeadW = [dev newBufferWithLength:bm_qgemm_w_bytes(V, H)
                                     options:MTLResourceStorageModeShared];
        m.lmHeadS =
            [dev newBufferWithLength:bm_qgemm_scales_count(V, H, gs) * 2u
                             options:MTLResourceStorageModeShared];
        if (d->lm_head_has_zeros) {
            m.lmHeadZ =
                [dev newBufferWithLength:bm_qgemm_zeros_bytes(V, H, gs)
                                 options:MTLResourceStorageModeShared];
        }
        fill_w4_random(m.lmHeadW.contents, m.lmHeadS.contents,
                       d->lm_head_has_zeros ? m.lmHeadZ.contents : NULL, V, H,
                       gs, d->lm_head_has_zeros,
                       d->lm_head_has_zeros ? (0.08f / sqrtf((float)H))
                                            : (0.25f / (float)H),
                       seed + 9003u);
    }
    return m;
}

static void fill_llm_handles(BMTestLLM *m, bm_transformer_w4a16_weights *lw_arr,
                             void **k_arr, void **v_arr,
                             bm_llm_w4a16_weights *w_out,
                             bm_llm_w4a16_kv_cache *kv_out)
{
    const uint32_t L = m.desc.num_layers;
    for (uint32_t l = 0u; l < L; l++) {
        BMTestLayerW *b = m.layers[l];
        lw_arr[l] = (bm_transformer_w4a16_weights){
            .norm_attn_w = (__bridge void *)b.normAttnW,
            .norm_ffn_w = (__bridge void *)b.normFfnW,
            .qkv_w = (__bridge void *)b.qkvW,
            .qkv_s = (__bridge void *)b.qkvS,
            .qkv_z = (__bridge void *)b.qkvZ,
            .o_w = (__bridge void *)b.oW,
            .o_s = (__bridge void *)b.oS,
            .o_z = (__bridge void *)b.oZ,
            .gate_up_w = (__bridge void *)b.guW,
            .gate_up_s = (__bridge void *)b.guS,
            .gate_up_z = (__bridge void *)b.guZ,
            .down_w = (__bridge void *)b.dnW,
            .down_s = (__bridge void *)b.dnS,
            .down_z = (__bridge void *)b.dnZ,
        };
        k_arr[l] = (__bridge void *)m.kCaches[l];
        v_arr[l] = (__bridge void *)m.vCaches[l];
    }
    *w_out = (bm_llm_w4a16_weights){
        .embed_w = (__bridge void *)m.embedW,
        .embed_s = (__bridge void *)m.embedS,
        .embed_z = (__bridge void *)m.embedZ,
        .layers = lw_arr,
        .norm_final_w = (__bridge void *)m.normFinalW,
        .lm_head_w = (__bridge void *)m.lmHeadW,
        .lm_head_s = (__bridge void *)m.lmHeadS,
        .lm_head_z = (__bridge void *)m.lmHeadZ,
    };
    *kv_out = (bm_llm_w4a16_kv_cache){.k = k_arr, .v = v_arr};
}

static void ref_llm_forward_f64(BMTestLLM *m, const uint32_t *tokens,
                                uint32_t seq_q, uint32_t pos_offset,
                                int logits_last_only, double **k_ref,
                                double **v_ref, double *logits_out)
{
    const bm_llm_w4a16_desc d = m.desc;
    const uint32_t L = d.num_layers;
    const uint32_t V = d.vocab_size;
    const uint32_t H = d.layer.hidden_dim;
    const uint32_t gs = d.layer.group_size;
    const uint32_t ng = H / gs;

    double *h_cur = malloc((size_t)seq_q * H * sizeof(double));
    double *h_nxt = malloc((size_t)seq_q * H * sizeof(double));

    // 1. Embedding
    if (d.embed_is_w4a16) {
        const uint8_t *ew = m.embedW.contents;
        const uint16_t *es = m.embedS.contents;
        const uint8_t *ez = m.embedZ ? m.embedZ.contents : NULL;
        for (uint32_t s = 0u; s < seq_q; s++) {
            uint32_t tok = tokens[s];
            const uint8_t *wr = ew + (size_t)tok * (H / 2u);
            const uint16_t *sr = es + (size_t)tok * ng;
            double *dst = h_cur + (size_t)s * H;
            for (uint32_t g = 0u; g < ng; g++) {
                _Float16 s16;
                memcpy(&s16, &sr[g], 2);
                int zp = 0;
                if (ez != NULL) {
                    size_t zi = (size_t)tok * ng + g;
                    zp = (zi & 1u) ? ((ez[zi >> 1] >> 4) & 0xFu)
                                   : (ez[zi >> 1] & 0xFu);
                }
                uint32_t k0 = g * gs;
                for (uint32_t j = 0u; j < gs; j += 2u) {
                    uint8_t b = wr[(k0 + j) >> 1];
                    int q0 = (int)(b & 0xFu);
                    int q1 = (int)((b >> 4) & 0xFu);
                    dst[k0 + j] = (double)(s16 * (_Float16)(q0 - zp));
                    dst[k0 + j + 1u] = (double)(s16 * (_Float16)(q1 - zp));
                }
            }
        }
    } else {
        const uint16_t *ew = m.embedW.contents;
        for (uint32_t s = 0u; s < seq_q; s++) {
            uint32_t tok = tokens[s];
            for (uint32_t j = 0u; j < H; j++) {
                h_cur[(size_t)s * H + j] =
                    (double)f16_to_f32(ew[(size_t)tok * H + j]);
            }
        }
    }

    // 2. All L layers
    for (uint32_t l = 0u; l < L; l++) {
        BMTestLayerW *b = m.layers[l];
        host_layer_w hw = {
            .norm_attn_w = b.normAttnW.contents,
            .norm_ffn_w = b.normFfnW.contents,
            .qkv_w = b.qkvW.contents,
            .qkv_s = b.qkvS.contents,
            .qkv_z = b.qkvZ ? b.qkvZ.contents : NULL,
            .o_w = b.oW.contents,
            .o_s = b.oS.contents,
            .o_z = b.oZ ? b.oZ.contents : NULL,
            .gate_up_w = b.guW.contents,
            .gate_up_s = b.guS.contents,
            .gate_up_z = b.guZ ? b.guZ.contents : NULL,
            .down_w = b.dnW.contents,
            .down_s = b.dnS.contents,
            .down_z = b.dnZ ? b.dnZ.contents : NULL,
        };
        ref_layer_f64(&d.layer, &hw, h_cur, k_ref[l], v_ref[l], h_nxt, seq_q,
                      pos_offset);
        double *tmp = h_cur;
        h_cur = h_nxt;
        h_nxt = tmp;
    }

    // 3. Final RMSNorm
    const uint32_t lm_rows = logits_last_only ? 1u : seq_q;
    const uint16_t *nfw = m.normFinalW.contents;
    double *h_norm = malloc((size_t)lm_rows * H * sizeof(double));
    for (uint32_t r = 0u; r < lm_rows; r++) {
        const double *src =
            h_cur + (size_t)(logits_last_only ? (seq_q - 1u) : r) * H;
        double ss = 0.0;
        for (uint32_t j = 0u; j < H; j++) {
            ss += src[j] * src[j];
        }
        double inv = 1.0 / sqrt(ss / (double)H + (double)d.layer.eps);
        for (uint32_t j = 0u; j < H; j++) {
            h_norm[(size_t)r * H + j] =
                src[j] * inv * (double)f16_to_f32(nfw[j]);
        }
    }

    // 4. LM head
    if (d.lm_head_is_fp16) {
        ref_f16_matmul_nt_f64(h_norm, lm_rows, V, H, m.lmHeadW.contents,
                              logits_out);
    } else {
        ref_w4_matmul_f64(h_norm, lm_rows, V, H, gs, m.lmHeadW.contents,
                          m.lmHeadS.contents,
                          m.lmHeadZ ? m.lmHeadZ.contents : NULL, logits_out);
    }

    free(h_cur);
    free(h_nxt);
    free(h_norm);
}

static void check_f16_vs_f64(const uint16_t *got, const double *ref, size_t n,
                             double atol, double rtol, const char *label)
{
    double max_err = 0.0;
    uint64_t bad = 0u;
    for (size_t i = 0u; i < n; i++) {
        float gv = f16_to_f32(got[i]);
        double err = fabs((double)gv - ref[i]);
        double tol = atol + rtol * fabs(ref[i]);
        if (!isfinite(gv) || !isfinite(ref[i]) || !isfinite(err) || err > tol) {
            bad++;
        }
        if (isfinite(err) && err > max_err) {
            max_err = err;
        }
    }
    if (bad > 0u) {
        fprintf(stderr, "MISMATCH %s: bad=%llu/%zu max_err=%.3e\n", label,
                (unsigned long long)bad, n, max_err);
        int shown = 0;
        for (size_t i = 0u; i < n && shown < 5; i++) {
            float gv = f16_to_f32(got[i]);
            double err = fabs((double)gv - ref[i]);
            double tol = atol + rtol * fabs(ref[i]);
            if (!isfinite(gv) || !isfinite(ref[i]) || !isfinite(err) ||
                err > tol) {
                fprintf(stderr, "  [%zu] got=%.6g ref=%.6g err=%.3e tol=%.3e\n",
                        i, (double)gv, ref[i], err, tol);
                shown++;
            }
        }
    }
    CHECK(bad == 0u);
}

static void check_f16_vs_f16(const uint16_t *a, const uint16_t *b, size_t n,
                             double atol, double rtol, const char *label)
{
    double max_err = 0.0;
    uint64_t bad = 0u;
    for (size_t i = 0u; i < n; i++) {
        float av = f16_to_f32(a[i]);
        float bv = f16_to_f32(b[i]);
        double err = fabs((double)av - (double)bv);
        double tol = atol + rtol * fabs((double)bv);
        if (!isfinite(av) || !isfinite(bv) || err > tol) {
            bad++;
        }
        if (err > max_err) {
            max_err = err;
        }
    }
    if (bad > 0u) {
        fprintf(stderr, "MISMATCH %s: bad=%llu/%zu max_err=%.3e\n", label,
                (unsigned long long)bad, n, max_err);
    }
    CHECK(bad == 0u);
}

static uint32_t exact_cpu_argmax_f16(const uint16_t *p, uint32_t v)
{
    float best = -INFINITY;
    uint32_t bi = 0u;
    for (uint32_t i = 0u; i < v; i++) {
        float x = f16_to_f32(p[i]);
        if (i == 0u || x > best) {
            best = x;
            bi = i;
        }
    }
    return bi;
}

// ---------------------------------------------------------------------------
// Hardware test 1: Multi-layer double-precision CPU reference matrix
// ---------------------------------------------------------------------------

static void check_ref_config(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             const bm_llm_w4a16_desc *d, int tied,
                             int embed_has_zeros, uint32_t seq_q,
                             uint32_t pos_offset, int logits_last_only,
                             uint32_t seed, const char *label)
{
    BMTestLLM *m = make_test_llm(dev, d, tied, embed_has_zeros, seed);
    const uint32_t L = d->num_layers;
    const uint32_t V = d->vocab_size;
    const size_t kv_elems =
        (size_t)d->layer.heads_kv * d->layer.max_seq_len * d->layer.head_dim;

    double **k_ref = calloc(L, sizeof(double *));
    double **v_ref = calloc(L, sizeof(double *));
    for (uint32_t l = 0u; l < L; l++) {
        k_ref[l] = malloc(kv_elems * sizeof(double));
        v_ref[l] = malloc(kv_elems * sizeof(double));
        fill_f16_range(m.kCaches[l].contents, kv_elems, seed + 500u + l, -0.5f,
                       0.5f);
        fill_f16_range(m.vCaches[l].contents, kv_elems, seed + 600u + l, -0.5f,
                       0.5f);
        const uint16_t *kp = m.kCaches[l].contents;
        const uint16_t *vp = m.vCaches[l].contents;
        for (size_t i = 0u; i < kv_elems; i++) {
            k_ref[l][i] = (double)f16_to_f32(kp[i]);
            v_ref[l][i] = (double)f16_to_f32(vp[i]);
        }
    }

    uint32_t *tokens = malloc((size_t)seq_q * sizeof(uint32_t));
    uint32_t ts = seed ^ 0x55AA1234u;
    for (uint32_t s = 0u; s < seq_q; s++) {
        tokens[s] = next_u32(&ts) % V;
    }

    const uint32_t lm_rows = logits_last_only ? 1u : seq_q;
    double *logits_ref = malloc((size_t)lm_rows * V * sizeof(double));
    ref_llm_forward_f64(m, tokens, seq_q, pos_offset, logits_last_only, k_ref,
                        v_ref, logits_ref);

    bm_transformer_w4a16_weights lw[BM_LLM_MAX_LAYERS];
    void *k_arr[BM_LLM_MAX_LAYERS];
    void *v_arr[BM_LLM_MAX_LAYERS];
    bm_llm_w4a16_weights w;
    bm_llm_w4a16_kv_cache kv;
    fill_llm_handles(m, lw, k_arr, v_arr, &w, &kv);

    bm_llm_w4a16 *llm = NULL;
    char msg[256] = "";
    CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, d, &llm,
                              msg, sizeof msg) == BM_OK);
    CHECK(bm_llm_w4a16_prepare(llm, seq_q, pos_offset, BM_LLM_GPU, msg,
                               sizeof msg) == BM_OK);

    id<MTLBuffer> logits_buf =
        [dev newBufferWithLength:(size_t)lm_rows * V * 2u
                         options:MTLResourceStorageModeShared];
    uint32_t gpu_argmax = UINT32_MAX;
    double gpu_ns = 0.0;
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, tokens, seq_q, pos_offset,
                               logits_last_only, (__bridge void *)logits_buf,
                               &gpu_argmax, BM_LLM_GPU, &gpu_ns) == BM_OK);
    CHECK(gpu_ns > 0.0);

    const uint16_t *got_logits = logits_buf.contents;
    check_f16_vs_f64(got_logits, logits_ref, (size_t)lm_rows * V, 8e-3, 8e-3,
                     label);
    const uint16_t *last_row = got_logits + (size_t)(lm_rows - 1u) * V;
    CHECK(gpu_argmax == exact_cpu_argmax_f16(last_row, V));

    // Check KV cache updates across every layer
    for (uint32_t l = 0u; l < L; l++) {
        check_f16_vs_f64(m.kCaches[l].contents, k_ref[l], kv_elems, 6e-3, 6e-3,
                         label);
        check_f16_vs_f64(m.vCaches[l].contents, v_ref[l], kv_elems, 6e-3, 6e-3,
                         label);
    }

    bm_llm_w4a16_free(llm);
    for (uint32_t l = 0u; l < L; l++) {
        free(k_ref[l]);
        free(v_ref[l]);
    }
    free(k_ref);
    free(v_ref);
    free(tokens);
    free(logits_ref);
}

static void test_reference_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    // 1. Tied W4A16 affine embed + LM head, 3 layers, ragged V = 257, half-split
    bm_llm_w4a16_desc d1 = {
        .num_layers = 3u,
        .vocab_size = 257u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .group_size = 64u,
                .max_seq_len = 32u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .has_zeros = 1,
            },
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    check_ref_config(dev, q, &d1, 1, 1, 1u, 5u, 1, 101u,
                     "ref.tied_w4.decode_last");
    check_ref_config(dev, q, &d1, 1, 1, 7u, 3u, 0, 102u,
                     "ref.tied_w4.prefill_all");
    check_ref_config(dev, q, &d1, 1, 1, 7u, 3u, 1, 103u,
                     "ref.tied_w4.prefill_last");

    // 2. Untied FP16 embed + symmetric W4A16 LM head, 2 layers, D=128, gs=32,
    //    interleaved RoPE, ragged V = 137
    bm_llm_w4a16_desc d2 = {
        .num_layers = 2u,
        .vocab_size = 137u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 2u,
                .heads_kv = 1u,
                .head_dim = 128u,
                .group_size = 32u,
                .max_seq_len = 24u,
                .eps = 1e-6f,
                .rope_theta = 1000000.0f,
                .rope_layout = BM_ROPE_INTERLEAVED,
                .has_zeros = 0,
            },
        .embed_is_w4a16 = 0,
        .lm_head_has_zeros = 0,
        .lm_head_is_fp16 = 0,
    };
    check_ref_config(dev, q, &d2, 0, 0, 1u, 11u, 1, 201u,
                     "ref.fp16_emb_sym_w4.decode");
    check_ref_config(dev, q, &d2, 0, 0, 6u, 0u, 0, 202u,
                     "ref.fp16_emb_sym_w4.prefill");

    // 3. Untied symmetric W4A16 embed + FP16 LM head, 2 layers, gs=128,
    //    ragged V = 1001
    bm_llm_w4a16_desc d3 = {
        .num_layers = 2u,
        .vocab_size = 1001u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 4u,
                .head_dim = 64u,
                .group_size = 128u,
                .max_seq_len = 16u,
                .eps = 1e-5f,
                .rope_theta = 10000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .has_zeros = 1,
            },
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 0,
        .lm_head_is_fp16 = 1,
    };
    check_ref_config(dev, q, &d3, 0, 0, 1u, 4u, 1, 301u,
                     "ref.w4_emb_fp16_head.decode");
    check_ref_config(dev, q, &d3, 0, 0, 5u, 2u, 0, 302u,
                     "ref.w4_emb_fp16_head.prefill");

    // 4. Multi-block 2-stage GPU argmax (V = 4099 > 1024) + V = 1 edge case
    bm_llm_w4a16_desc d4 = d1;
    d4.num_layers = 2u;
    d4.vocab_size = 4099u;
    check_ref_config(dev, q, &d4, 1, 1, 1u, 0u, 1, 401u,
                     "ref.argmax_2stage.v4099");

    bm_llm_w4a16_desc d5 = d1;
    d5.num_layers = 1u;
    d5.vocab_size = 1u;
    check_ref_config(dev, q, &d5, 1, 1, 1u, 0u, 1, 402u, "ref.v1");

    // 5. Cross-block GPU 2-stage argmax tie-breaking: craft identical max rows
    //    at indices 300 and 3500 (distinct argmax blocks in V = 4099) so the
    //    lowest index (300) must win deterministically.
    bm_llm_w4a16_desc d6 = d1;
    d6.num_layers = 1u;
    d6.vocab_size = 4099u;
    d6.embed_is_w4a16 = 0;
    d6.lm_head_has_zeros = 0;
    d6.lm_head_is_fp16 = 1;
    BMTestLLM *mt = make_test_llm(dev, &d6, 0, 0, 403u);
    const uint32_t H = d6.layer.hidden_dim;
    const uint32_t V = d6.vocab_size;
    // Zero all LM head rows except rows 300 and 3500 (distinct argmax blocks)
    // so both produce the exact same positive maximum logit.
    uint16_t *lmw = mt.lmHeadW.contents;
    memset(lmw, 0, (size_t)V * H * 2u);
    uint16_t *nfw = mt.normFinalW.contents;
    for (uint32_t j = 0u; j < H; j++) {
        nfw[j] = f32_to_f16(1.0f);
    }
    bm_transformer_w4a16_weights lw6[1];
    void *k6[1], *v6[1];
    bm_llm_w4a16_weights w6;
    bm_llm_w4a16_kv_cache kv6;
    fill_llm_handles(mt, lw6, k6, v6, &w6, &kv6);
    bm_llm_w4a16 *llm6 = NULL;
    CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d6,
                              &llm6, NULL, 0u) == BM_OK);
    for (uint32_t j = 0u; j < H; j++) {
        lmw[(size_t)300u * H + j] = f32_to_f16(0.5f);
        lmw[(size_t)3500u * H + j] = f32_to_f16(0.5f);
    }
    uint32_t tok0 = 0u;
    id<MTLBuffer> lg6 = [dev newBufferWithLength:(size_t)V * 2u
                                         options:MTLResourceStorageModeShared];
    uint32_t arg6 = UINT32_MAX;
    CHECK(bm_llm_w4a16_forward(llm6, &w6, &kv6, &tok0, 1u, 0u, 1,
                               (__bridge void *)lg6, &arg6, BM_LLM_GPU,
                               NULL) == BM_OK);
    float v300 = f16_to_f32(((const uint16_t *)lg6.contents)[300u]);
    if (v300 <= 0.0f) {
        for (uint32_t j = 0u; j < H; j++) {
            lmw[(size_t)300u * H + j] = f32_to_f16(-0.5f);
            lmw[(size_t)3500u * H + j] = f32_to_f16(-0.5f);
        }
        CHECK(bm_llm_w4a16_forward(llm6, &w6, &kv6, &tok0, 1u, 0u, 1,
                                   (__bridge void *)lg6, &arg6, BM_LLM_GPU,
                                   NULL) == BM_OK);
        v300 = f16_to_f32(((const uint16_t *)lg6.contents)[300u]);
    }
    float v3500 = f16_to_f32(((const uint16_t *)lg6.contents)[3500u]);
    CHECK(v300 > 0.0f && v300 == v3500);
    CHECK(arg6 == 300u);
    bm_llm_w4a16_free(llm6);
}

// ---------------------------------------------------------------------------
// Hardware test 2: 1-CB shared layer_exec vs L separate executors vs L-CB
// ---------------------------------------------------------------------------

static void test_single_cb_stacking_equivalence(id<MTLDevice> dev,
                                                id<MTLCommandQueue> q)
{
    bm_llm_w4a16_desc d = {
        .num_layers = 4u,
        .vocab_size = 513u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .group_size = 64u,
                .max_seq_len = 32u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .has_zeros = 1,
            },
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    const uint32_t L = d.num_layers;
    const uint32_t V = d.vocab_size;
    const uint32_t H = d.layer.hidden_dim;
    const uint32_t seq_q = 3u;
    const uint32_t pos = 6u;
    const size_t kv_b = (size_t)d.layer.heads_kv * d.layer.max_seq_len *
                        d.layer.head_dim * 2u;

    BMTestLLM *m = make_test_llm(dev, &d, 1, 1, 701u);
    NSMutableArray<id<MTLBuffer>> *k_sep = [NSMutableArray arrayWithCapacity:L];
    NSMutableArray<id<MTLBuffer>> *v_sep = [NSMutableArray arrayWithCapacity:L];
    NSMutableArray<id<MTLBuffer>> *k_lcb = [NSMutableArray arrayWithCapacity:L];
    NSMutableArray<id<MTLBuffer>> *v_lcb = [NSMutableArray arrayWithCapacity:L];
    for (uint32_t l = 0u; l < L; l++) {
        fill_f16_range(m.kCaches[l].contents, kv_b / 2u, 800u + l, -0.4f, 0.4f);
        fill_f16_range(m.vCaches[l].contents, kv_b / 2u, 900u + l, -0.4f, 0.4f);
        id<MTLBuffer> ks =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> vs =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> kl =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> vl =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        memcpy(ks.contents, m.kCaches[l].contents, kv_b);
        memcpy(vs.contents, m.vCaches[l].contents, kv_b);
        memcpy(kl.contents, m.kCaches[l].contents, kv_b);
        memcpy(vl.contents, m.vCaches[l].contents, kv_b);
        [k_sep addObject:ks];
        [v_sep addObject:vs];
        [k_lcb addObject:kl];
        [v_lcb addObject:vl];
    }

    bm_transformer_w4a16_weights lw[4];
    void *k_arr[4], *v_arr[4];
    bm_llm_w4a16_weights w;
    bm_llm_w4a16_kv_cache kv;
    fill_llm_handles(m, lw, k_arr, v_arr, &w, &kv);

    uint32_t tokens[3] = {17u, 512u, 0u};
    bm_llm_w4a16 *llm = NULL;
    CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                              &llm, NULL, 0u) == BM_OK);
    id<MTLBuffer> logits_1cb =
        [dev newBufferWithLength:(size_t)V * 2u
                         options:MTLResourceStorageModeShared];
    uint32_t argmax_1cb = UINT32_MAX;
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, tokens, seq_q, pos, 1,
                               (__bridge void *)logits_1cb, &argmax_1cb,
                               BM_LLM_GPU, NULL) == BM_OK);

    // Prepare initial embedded activations using exact dequantization
    id<MTLBuffer> h_init =
        [dev newBufferWithLength:(size_t)seq_q * H * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> h0 = [dev newBufferWithLength:(size_t)seq_q * H * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> h1 = [dev newBufferWithLength:(size_t)seq_q * H * 2u
                                        options:MTLResourceStorageModeShared];
    uint16_t *deq = malloc((size_t)V * H * 2u);
    CHECK(bm_qgemm_dequantize_w4a16(V, H, d.layer.group_size, m.embedW.contents,
                                    m.embedS.contents, m.embedZ.contents,
                                    deq) == BM_OK);
    for (uint32_t s = 0u; s < seq_q; s++) {
        memcpy((uint16_t *)h_init.contents + (size_t)s * H,
               deq + (size_t)tokens[s] * H, (size_t)H * 2u);
    }
    free(deq);
    memcpy(h0.contents, h_init.contents, (size_t)seq_q * H * 2u);

    // Path B: L = 4 independent bm_transformer_w4a16 executors in 1 CB
    bm_transformer_w4a16 *execs[4] = {NULL, NULL, NULL, NULL};
    for (uint32_t l = 0u; l < L; l++) {
        CHECK(bm_transformer_w4a16_create((__bridge void *)dev,
                                          (__bridge void *)q, &d.layer,
                                          &execs[l], NULL, 0u) == BM_OK);
    }
    bm_gpu_mlops *ml = NULL;
    bm_gpu_qgemm *qg = NULL;
    CHECK(bm_gpu_mlops_create((__bridge void *)dev, (__bridge void *)q, &ml) ==
          BM_OK);
    CHECK(bm_gpu_qgemm_create(dev, q, &qg, NULL, 0u) == BM_OK);

    id<MTLBuffer> logits_sep =
        [dev newBufferWithLength:(size_t)V * 2u
                         options:MTLResourceStorageModeShared];
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBuffer> ping[2] = {h0, h1};
        for (uint32_t l = 0u; l < L; l++) {
            CHECK(bm_transformer_w4a16_encode(
                      execs[l], (__bridge void *)cb, &lw[l],
                      (__bridge void *)ping[l & 1u], (__bridge void *)k_sep[l],
                      (__bridge void *)v_sep[l],
                      (__bridge void *)ping[(l + 1u) & 1u], seq_q,
                      pos) == BM_OK);
        }
        id<MTLBuffer> hf = ping[L & 1u];
        id<MTLBuffer> hn = ping[(L + 1u) & 1u];
        CHECK(bm_gpu_rmsnorm_encode(ml, (__bridge void *)cb,
                                    (__bridge void *)hf,
                                    (size_t)(seq_q - 1u) * H * 2u,
                                    (__bridge void *)m.normFinalW, 0u,
                                    (__bridge void *)hn, 0u, 1u, H, d.layer.eps,
                                    BM_MLOPS_F16) == BM_OK);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        CHECK(bm_gpu_qgemm_encode(qg, enc, 1u, V, H, d.layer.group_size, hn,
                                  m.lmHeadW, m.lmHeadS, m.lmHeadZ,
                                  logits_sep) == BM_OK);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }

    // Path C: L-CB separate commits (1 CB per layer)
    id<MTLBuffer> logits_lcb =
        [dev newBufferWithLength:(size_t)V * 2u
                         options:MTLResourceStorageModeShared];
    {
        id<MTLBuffer> h_a =
            [dev newBufferWithLength:(size_t)seq_q * H * 2u
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> h_b =
            [dev newBufferWithLength:(size_t)seq_q * H * 2u
                             options:MTLResourceStorageModeShared];
        memcpy(h_a.contents, h_init.contents, (size_t)seq_q * H * 2u);
        id<MTLBuffer> ping[2] = {h_a, h_b};
        for (uint32_t l = 0u; l < L; l++) {
            CHECK(bm_transformer_w4a16_run(
                      execs[l], &lw[l], (__bridge void *)ping[l & 1u],
                      (__bridge void *)k_lcb[l], (__bridge void *)v_lcb[l],
                      (__bridge void *)ping[(l + 1u) & 1u], seq_q, pos,
                      BM_TRANSFORMER_GPU, NULL) == BM_OK);
        }
        id<MTLBuffer> hf = ping[L & 1u];
        id<MTLBuffer> hn = ping[(L + 1u) & 1u];
        CHECK(bm_gpu_rmsnorm_run(ml, (__bridge void *)hf,
                                 (size_t)(seq_q - 1u) * H * 2u,
                                 (__bridge void *)m.normFinalW, 0u,
                                 (__bridge void *)hn, 0u, 1u, H, d.layer.eps,
                                 BM_MLOPS_F16, NULL) == BM_OK);
        CHECK(bm_gpu_qgemm_run(qg, 1u, V, H, d.layer.group_size, hn, m.lmHeadW,
                               m.lmHeadS, m.lmHeadZ, logits_lcb,
                               NULL) == BM_OK);
    }

    // Bit-for-bit identity across 1-CB shared, 1-CB L-executors, and L-CB!
    CHECK(memcmp(logits_1cb.contents, logits_sep.contents, (size_t)V * 2u) ==
          0);
    CHECK(memcmp(logits_1cb.contents, logits_lcb.contents, (size_t)V * 2u) ==
          0);
    for (uint32_t l = 0u; l < L; l++) {
        CHECK(memcmp(m.kCaches[l].contents, k_sep[l].contents, kv_b) == 0);
        CHECK(memcmp(m.vCaches[l].contents, v_sep[l].contents, kv_b) == 0);
        CHECK(memcmp(m.kCaches[l].contents, k_lcb[l].contents, kv_b) == 0);
        CHECK(memcmp(m.vCaches[l].contents, v_lcb[l].contents, kv_b) == 0);
    }
    CHECK(argmax_1cb == exact_cpu_argmax_f16(logits_1cb.contents, V));

    for (uint32_t l = 0u; l < L; l++) {
        bm_transformer_w4a16_free(execs[l]);
    }
    bm_gpu_mlops_free(ml);
    bm_gpu_qgemm_free(qg);
    bm_llm_w4a16_free(llm);
}

// ---------------------------------------------------------------------------
// Hardware test 3: Autoregressive prompt+decode & generate equivalence
// ---------------------------------------------------------------------------

static void test_autoregressive_and_generate(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q)
{
    bm_llm_w4a16_desc d = {
        .num_layers = 3u,
        .vocab_size = 321u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .group_size = 64u,
                .max_seq_len = 24u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .has_zeros = 1,
            },
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    const uint32_t L = d.num_layers;
    const uint32_t V = d.vocab_size;
    const size_t kv_b = (size_t)d.layer.heads_kv * d.layer.max_seq_len *
                        d.layer.head_dim * 2u;

    BMTestLLM *m = make_test_llm(dev, &d, 1, 1, 1101u);
    bm_transformer_w4a16_weights lw[3];
    void *k_arr[3], *v_arr[3];
    bm_llm_w4a16_weights w;
    bm_llm_w4a16_kv_cache kv;
    fill_llm_handles(m, lw, k_arr, v_arr, &w, &kv);

    bm_llm_w4a16 *llm = NULL;
    CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                              &llm, NULL, 0u) == BM_OK);

    // 1. Full 12-token prefill vs 6-token prefill + 6 single-token decode steps
    uint32_t full_toks[12] = {3u,  19u, 320u, 0u,  77u,  15u,
                              88u, 42u, 200u, 99u, 111u, 7u};
    id<MTLBuffer> logits_full =
        [dev newBufferWithLength:(size_t)12u * V * 2u
                         options:MTLResourceStorageModeShared];
    uint32_t argmax_full = UINT32_MAX;
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, full_toks, 12u, 0u, 0,
                               (__bridge void *)logits_full, &argmax_full,
                               BM_LLM_GPU, NULL) == BM_OK);

    NSMutableArray<id<MTLBuffer>> *k_save = [NSMutableArray arrayWithCapacity:L];
    NSMutableArray<id<MTLBuffer>> *v_save = [NSMutableArray arrayWithCapacity:L];
    for (uint32_t l = 0u; l < L; l++) {
        id<MTLBuffer> ks =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> vs =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        memcpy(ks.contents, m.kCaches[l].contents, kv_b);
        memcpy(vs.contents, m.vCaches[l].contents, kv_b);
        [k_save addObject:ks];
        [v_save addObject:vs];
        memset(m.kCaches[l].contents, 0, kv_b);
        memset(m.vCaches[l].contents, 0, kv_b);
    }

    id<MTLBuffer> logits_step =
        [dev newBufferWithLength:(size_t)V * 2u
                         options:MTLResourceStorageModeShared];
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, full_toks, 6u, 0u, 1,
                               (__bridge void *)logits_step, NULL, BM_LLM_GPU,
                               NULL) == BM_OK);
    check_f16_vs_f16(logits_step.contents,
                     (const uint16_t *)logits_full.contents + (size_t)5u * V, V,
                     4e-3, 4e-3, "autoreg.pos5");
    for (uint32_t t = 6u; t < 12u; t++) {
        uint32_t step_arg = UINT32_MAX;
        CHECK(bm_llm_w4a16_forward(llm, &w, &kv, &full_toks[t], 1u, t, 1,
                                   (__bridge void *)logits_step, &step_arg,
                                   BM_LLM_GPU, NULL) == BM_OK);
        check_f16_vs_f16(logits_step.contents,
                         (const uint16_t *)logits_full.contents + (size_t)t * V,
                         V, 6e-3, 6e-3, "autoreg.decode_step");
        CHECK(step_arg == exact_cpu_argmax_f16(logits_step.contents, V));
    }
    for (uint32_t l = 0u; l < L; l++) {
        check_f16_vs_f16(m.kCaches[l].contents, k_save[l].contents,
                         (size_t)d.layer.heads_kv * d.layer.max_seq_len *
                             d.layer.head_dim,
                         4e-3, 4e-3, "autoreg.kcache");
        check_f16_vs_f16(m.vCaches[l].contents, v_save[l].contents,
                         (size_t)d.layer.heads_kv * d.layer.max_seq_len *
                             d.layer.head_dim,
                         4e-3, 4e-3, "autoreg.vcache");
    }

    // 2. bm_llm_w4a16_generate greedy (NULL and temperature == 0) vs manual
    const uint32_t prompt[5] = {10u, 20u, 30u, 40u, 50u};
    uint32_t gen_null[6] = {0}, gen_zero[6] = {0}, gen_manual[6] = {0};
    double pre_ns = 0.0, dec_ns = 0.0;
    for (uint32_t l = 0u; l < L; l++) {
        memset(m.kCaches[l].contents, 0, kv_b);
        memset(m.vCaches[l].contents, 0, kv_b);
    }
    CHECK(bm_llm_w4a16_generate(llm, &w, &kv, prompt, 5u, 6u, NULL, BM_LLM_GPU,
                                gen_null, &pre_ns, &dec_ns) == BM_OK);
    CHECK(pre_ns > 0.0 && dec_ns > 0.0);

    bm_llm_sample_params p_zero = {.temperature = 0.0f};
    for (uint32_t l = 0u; l < L; l++) {
        memset(m.kCaches[l].contents, 0, kv_b);
        memset(m.vCaches[l].contents, 0, kv_b);
    }
    CHECK(bm_llm_w4a16_generate(llm, &w, &kv, prompt, 5u, 6u, &p_zero,
                                BM_LLM_GPU, gen_zero, NULL, NULL) == BM_OK);

    // Manual loop
    for (uint32_t l = 0u; l < L; l++) {
        memset(m.kCaches[l].contents, 0, kv_b);
        memset(m.vCaches[l].contents, 0, kv_b);
    }
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, prompt, 5u, 0u, 1,
                               (__bridge void *)logits_step, NULL, BM_LLM_GPU,
                               NULL) == BM_OK);
    CHECK(bm_llm_sample_f16(logits_step.contents, V, NULL, NULL,
                            &gen_manual[0]) == BM_OK);
    for (uint32_t s = 1u; s < 6u; s++) {
        CHECK(bm_llm_w4a16_forward(llm, &w, &kv, &gen_manual[s - 1u], 1u,
                                   5u + s - 1u, 1, (__bridge void *)logits_step,
                                   NULL, BM_LLM_GPU, NULL) == BM_OK);
        CHECK(bm_llm_sample_f16(logits_step.contents, V, NULL, NULL,
                                &gen_manual[s]) == BM_OK);
    }
    CHECK(memcmp(gen_null, gen_zero, sizeof gen_null) == 0);
    CHECK(memcmp(gen_null, gen_manual, sizeof gen_null) == 0);

    // 3. Deterministic seeded top-k / top-p generate vs manual loop
    bm_llm_sample_params p_stoch = {
        .temperature = 0.8f, .top_k = 8u, .top_p = 0.85f, .seed = 0xfeedfaceull};
    uint32_t s_gen1[6] = {0}, s_gen2[6] = {0}, s_man[6] = {0};
    for (uint32_t l = 0u; l < L; l++) {
        memset(m.kCaches[l].contents, 0, kv_b);
        memset(m.vCaches[l].contents, 0, kv_b);
    }
    CHECK(bm_llm_w4a16_generate(llm, &w, &kv, prompt, 5u, 6u, &p_stoch,
                                BM_LLM_GPU, s_gen1, NULL, NULL) == BM_OK);
    for (uint32_t l = 0u; l < L; l++) {
        memset(m.kCaches[l].contents, 0, kv_b);
        memset(m.vCaches[l].contents, 0, kv_b);
    }
    CHECK(bm_llm_w4a16_generate(llm, &w, &kv, prompt, 5u, 6u, &p_stoch,
                                BM_LLM_GPU, s_gen2, NULL, NULL) == BM_OK);
    CHECK(memcmp(s_gen1, s_gen2, sizeof s_gen1) == 0);

    uint64_t rng = p_stoch.seed;
    for (uint32_t l = 0u; l < L; l++) {
        memset(m.kCaches[l].contents, 0, kv_b);
        memset(m.vCaches[l].contents, 0, kv_b);
    }
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, prompt, 5u, 0u, 1,
                               (__bridge void *)logits_step, NULL, BM_LLM_GPU,
                               NULL) == BM_OK);
    CHECK(bm_llm_sample_f16(logits_step.contents, V, &p_stoch, &rng,
                            &s_man[0]) == BM_OK);
    for (uint32_t s = 1u; s < 6u; s++) {
        CHECK(bm_llm_w4a16_forward(llm, &w, &kv, &s_man[s - 1u], 1u,
                                   5u + s - 1u, 1, (__bridge void *)logits_step,
                                   NULL, BM_LLM_GPU, NULL) == BM_OK);
        CHECK(bm_llm_sample_f16(logits_step.contents, V, &p_stoch, &rng,
                                &s_man[s]) == BM_OK);
    }
    CHECK(memcmp(s_gen1, s_man, sizeof s_gen1) == 0);

    // 4. Boundary: max_new_tokens == 1 (decode_ns == 0.0) and exact max_seq_len
    double p1 = 0.0, d1 = -1.0;
    uint32_t single_tok = 0u;
    CHECK(bm_llm_w4a16_generate(llm, &w, &kv, prompt, 5u, 1u, NULL, BM_LLM_GPU,
                                &single_tok, &p1, &d1) == BM_OK);
    CHECK(p1 > 0.0 && d1 == 0.0);

    uint32_t exact_prompt[24];
    for (uint32_t i = 0u; i < 24u; i++) {
        exact_prompt[i] = i % V;
    }
    CHECK(bm_llm_w4a16_generate(llm, &w, &kv, exact_prompt, 24u, 1u, NULL,
                                BM_LLM_GPU, &single_tok, NULL, NULL) == BM_OK);
    uint32_t two_toks[2];
    CHECK(bm_llm_w4a16_generate(llm, &w, &kv, exact_prompt, 24u, 2u, NULL,
                                BM_LLM_GPU, two_toks, NULL, NULL) ==
          BM_ERR_ARG);

    bm_llm_w4a16_free(llm);
}

// ---------------------------------------------------------------------------
// Hardware test 4: GPU vs Whole-Machine Hetero parity (including hetero LM)
// ---------------------------------------------------------------------------

static void test_gpu_vs_hetero_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_llm_w4a16_desc d = {
        .num_layers = 2u,
        .vocab_size = 263u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .group_size = 64u,
                .max_seq_len = 96u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .has_zeros = 1,
            },
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    const uint32_t L = d.num_layers;
    const uint32_t V = d.vocab_size;
    const size_t kv_b = (size_t)d.layer.heads_kv * d.layer.max_seq_len *
                        d.layer.head_dim * 2u;

    const uint32_t seqs[3] = {1u, 17u, 72u};
    const int last_opts[3] = {1, 1, 0}; // seq=72 with last=0 exercises hetero LM
    for (int ci = 0; ci < 3; ci++) {
        uint32_t seq_q = seqs[ci];
        int last_only = last_opts[ci];
        uint32_t lm_rows = last_only ? 1u : seq_q;
        BMTestLLM *m = make_test_llm(dev, &d, 1, 1, 1500u + (uint32_t)ci);
        bm_transformer_w4a16_weights lw[2];
        void *k_arr[2], *v_arr[2];
        bm_llm_w4a16_weights w;
        bm_llm_w4a16_kv_cache kv;
        fill_llm_handles(m, lw, k_arr, v_arr, &w, &kv);

        uint32_t toks[72];
        for (uint32_t s = 0u; s < seq_q; s++) {
            toks[s] = (s * 13u + 5u) % V;
        }
        bm_llm_w4a16 *llm = NULL;
        CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                                  &llm, NULL, 0u) == BM_OK);
        id<MTLBuffer> lg_gpu =
            [dev newBufferWithLength:(size_t)lm_rows * V * 2u
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> lg_het =
            [dev newBufferWithLength:(size_t)lm_rows * V * 2u
                             options:MTLResourceStorageModeShared];
        uint32_t arg_gpu = UINT32_MAX, arg_het = UINT32_MAX;
        double gns_het = 0.0;

        CHECK(bm_llm_w4a16_forward(llm, &w, &kv, toks, seq_q, 4u, last_only,
                                   (__bridge void *)lg_gpu, &arg_gpu,
                                   BM_LLM_GPU, NULL) == BM_OK);
        NSMutableArray<id<MTLBuffer>> *k_gpu =
            [NSMutableArray arrayWithCapacity:L];
        NSMutableArray<id<MTLBuffer>> *v_gpu =
            [NSMutableArray arrayWithCapacity:L];
        for (uint32_t l = 0u; l < L; l++) {
            id<MTLBuffer> ks = [dev newBufferWithLength:kv_b
                                                options:MTLResourceStorageModeShared];
            id<MTLBuffer> vs = [dev newBufferWithLength:kv_b
                                                options:MTLResourceStorageModeShared];
            memcpy(ks.contents, m.kCaches[l].contents, kv_b);
            memcpy(vs.contents, m.vCaches[l].contents, kv_b);
            [k_gpu addObject:ks];
            [v_gpu addObject:vs];
            memset(m.kCaches[l].contents, 0, kv_b);
            memset(m.vCaches[l].contents, 0, kv_b);
        }

        CHECK(bm_llm_w4a16_prepare(llm, seq_q, 4u, BM_LLM_HETERO, NULL, 0u) ==
              BM_OK);
        CHECK(bm_llm_w4a16_forward(llm, &w, &kv, toks, seq_q, 4u, last_only,
                                   (__bridge void *)lg_het, &arg_het,
                                   BM_LLM_HETERO, &gns_het) == BM_OK);
        CHECK(gns_het > 0.0);
        check_f16_vs_f16(lg_het.contents, lg_gpu.contents, (size_t)lm_rows * V,
                         6e-3, 6e-3, "gpu_vs_hetero.logits");
        CHECK(arg_het ==
              exact_cpu_argmax_f16((const uint16_t *)lg_het.contents +
                                       (size_t)(lm_rows - 1u) * V,
                                   V));
        for (uint32_t l = 0u; l < L; l++) {
            check_f16_vs_f16(m.kCaches[l].contents, k_gpu[l].contents,
                             kv_b / 2u, 4e-3, 4e-3, "gpu_vs_hetero.k");
            check_f16_vs_f16(m.vCaches[l].contents, v_gpu[l].contents,
                             kv_b / 2u, 4e-3, 4e-3, "gpu_vs_hetero.v");
        }
        bm_llm_w4a16_free(llm);
    }

    // Also check FP16 embed + FP16 LM head in BM_LLM_HETERO
    bm_llm_w4a16_desc df = d;
    df.embed_is_w4a16 = 0;
    df.lm_head_has_zeros = 0;
    df.lm_head_is_fp16 = 1;
    BMTestLLM *mf = make_test_llm(dev, &df, 1, 0, 1555u);
    bm_transformer_w4a16_weights lwf[2];
    void *kf[2], *vf[2];
    bm_llm_w4a16_weights wf;
    bm_llm_w4a16_kv_cache kvf;
    fill_llm_handles(mf, lwf, kf, vf, &wf, &kvf);
    bm_llm_w4a16 *llmf = NULL;
    CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &df,
                              &llmf, NULL, 0u) == BM_OK);
    uint32_t ftoks[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
    id<MTLBuffer> lg1 = [dev newBufferWithLength:(size_t)V * 2u
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> lg2 = [dev newBufferWithLength:(size_t)V * 2u
                                         options:MTLResourceStorageModeShared];
    CHECK(bm_llm_w4a16_forward(llmf, &wf, &kvf, ftoks, 8u, 0u, 1,
                               (__bridge void *)lg1, NULL, BM_LLM_GPU,
                               NULL) == BM_OK);
    for (uint32_t l = 0u; l < L; l++) {
        memset(mf.kCaches[l].contents, 0, kv_b);
        memset(mf.vCaches[l].contents, 0, kv_b);
    }
    CHECK(bm_llm_w4a16_forward(llmf, &wf, &kvf, ftoks, 8u, 0u, 1,
                               (__bridge void *)lg2, NULL, BM_LLM_HETERO,
                               NULL) == BM_OK);
    check_f16_vs_f16(lg2.contents, lg1.contents, V, 6e-3, 6e-3,
                     "gpu_vs_hetero.fp16_head");
    bm_llm_w4a16_free(llmf);
}

// ---------------------------------------------------------------------------
// Hardware test 5: Direct multi-layer Apple MPSGraph parity
// ---------------------------------------------------------------------------

static MPSGraphTensor *mps_rmsnorm(MPSGraph *g, MPSGraphTensor *xf,
                                   MPSGraphTensor *wf, float eps)
{
    MPSGraphTensor *mn = [g meanOfTensor:[g squareWithTensor:xf name:nil]
                                    axes:@[ @(-1) ]
                                    name:nil];
    MPSGraphTensor *ep =
        [g constantWithScalar:eps dataType:MPSDataTypeFloat32];
    MPSGraphTensor *rs = [g
        reciprocalSquareRootWithTensor:[g additionWithPrimaryTensor:mn
                                                    secondaryTensor:ep
                                                               name:nil]
                                  name:nil];
    return [g multiplicationWithPrimaryTensor:
                  [g multiplicationWithPrimaryTensor:xf
                                     secondaryTensor:rs
                                                name:nil]
                              secondaryTensor:wf
                                         name:nil];
}

static MPSGraphTensor *mps_w4_proj(MPSGraph *g, MPSGraphTensor *a,
                                   MPSGraphTensor *w, MPSGraphTensor *s,
                                   MPSGraphTensor *z)
{
    MPSGraphTensor *wd = [g dequantizeTensor:w
                                 scaleTensor:s
                             zeroPointTensor:z
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
    MPSGraphTensor *wt =
        [g transposeTensor:wd dimension:0 withDimension:1 name:nil];
    return [g matrixMultiplicationWithPrimaryTensor:a
                                    secondaryTensor:wt
                                               name:nil];
}

static MPSGraphTensor *mps_rope_half(MPSGraph *g, MPSGraphTensor *x4,
                                     MPSGraphTensor *c, MPSGraphTensor *s,
                                     uint32_t hd)
{
    MPSGraphTensor *x1 =
        [g sliceTensor:x4 dimension:3 start:0 length:hd name:nil];
    MPSGraphTensor *x2 =
        [g sliceTensor:x4 dimension:3 start:hd length:hd name:nil];
    MPSGraphTensor *y1 = [g
        subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:x1
                                                        secondaryTensor:c
                                                                   name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:x2
                                                        secondaryTensor:s
                                                                   name:nil]
                                name:nil];
    MPSGraphTensor *y2 = [g
        additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:x2
                                                     secondaryTensor:c
                                                                name:nil]
                  secondaryTensor:[g multiplicationWithPrimaryTensor:x1
                                                     secondaryTensor:s
                                                                name:nil]
                             name:nil];
    return [g concatTensors:@[ y1, y2 ] dimension:3 name:nil];
}

static void check_mpsgraph_multilayer_parity(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q,
                                             uint32_t seq_q, uint32_t pos,
                                             const char *label)
{
    bm_llm_w4a16_desc d = {
        .num_layers = 3u,
        .vocab_size = 512u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .group_size = 64u,
                .max_seq_len = pos + seq_q,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .has_zeros = 1,
            },
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    const uint32_t L = d.num_layers;
    const uint32_t V = d.vocab_size;
    const uint32_t H = d.layer.hidden_dim;
    const uint32_t inter = d.layer.intermediate_dim;
    const uint32_t Hq = d.layer.heads_q;
    const uint32_t Hkv = d.layer.heads_kv;
    const uint32_t D = d.layer.head_dim;
    const uint32_t gs = d.layer.group_size;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    const uint32_t C = pos + seq_q;

    BMTestLLM *m = make_test_llm(dev, &d, 1, 1, 2200u + seq_q * 17u + pos);
    const size_t kv_b = (size_t)Hkv * C * D * 2u;
    NSMutableArray<id<MTLBuffer>> *kh_arr = [NSMutableArray arrayWithCapacity:L];
    NSMutableArray<id<MTLBuffer>> *vh_arr = [NSMutableArray arrayWithCapacity:L];
    for (uint32_t l = 0u; l < L; l++) {
        fill_f16_range(m.kCaches[l].contents, kv_b / 2u, 2300u + l, -0.4f,
                       0.4f);
        fill_f16_range(m.vCaches[l].contents, kv_b / 2u, 2400u + l, -0.4f,
                       0.4f);
        if (pos > 0u) {
            id<MTLBuffer> kh = [dev
                newBufferWithLength:(size_t)Hkv * pos * D * 2u
                            options:MTLResourceStorageModeShared];
            id<MTLBuffer> vh = [dev
                newBufferWithLength:(size_t)Hkv * pos * D * 2u
                            options:MTLResourceStorageModeShared];
            for (uint32_t h = 0u; h < Hkv; h++) {
                memcpy((uint16_t *)kh.contents + (size_t)h * pos * D,
                       (const uint16_t *)m.kCaches[l].contents +
                           (size_t)h * C * D,
                       (size_t)pos * D * 2u);
                memcpy((uint16_t *)vh.contents + (size_t)h * pos * D,
                       (const uint16_t *)m.vCaches[l].contents +
                           (size_t)h * C * D,
                       (size_t)pos * D * 2u);
            }
            [kh_arr addObject:kh];
            [vh_arr addObject:vh];
        }
    }

    uint32_t *toks = malloc((size_t)seq_q * sizeof(uint32_t));
    for (uint32_t s = 0u; s < seq_q; s++) {
        toks[s] = (s * 37u + 11u) % V;
    }

    bm_transformer_w4a16_weights lw[3];
    void *k_arr[3], *v_arr[3];
    bm_llm_w4a16_weights w;
    bm_llm_w4a16_kv_cache kv;
    fill_llm_handles(m, lw, k_arr, v_arr, &w, &kv);

    bm_llm_w4a16 *llm = NULL;
    CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                              &llm, NULL, 0u) == BM_OK);
    id<MTLBuffer> ours_logits =
        [dev newBufferWithLength:(size_t)V * 2u
                         options:MTLResourceStorageModeShared];
    uint32_t ours_argmax = UINT32_MAX;
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, toks, seq_q, pos, 1,
                               (__bridge void *)ours_logits, &ours_argmax,
                               BM_LLM_GPU, NULL) == BM_OK);

    // Build complete 3-layer Apple MPSGraph
    id<MTLBuffer> tok_i32 =
        [dev newBufferWithLength:(size_t)seq_q * sizeof(int32_t)
                         options:MTLResourceStorageModeShared];
    for (uint32_t s = 0u; s < seq_q; s++) {
        ((int32_t *)tok_i32.contents)[s] = (int32_t)toks[s];
    }
    id<MTLBuffer> cos16 = [dev newBufferWithLength:(size_t)seq_q * (D / 2u) * 2u
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> sin16 = [dev newBufferWithLength:(size_t)seq_q * (D / 2u) * 2u
                                           options:MTLResourceStorageModeShared];
    for (uint32_t j = 0u; j < D / 2u; j++) {
        double invf = pow((double)d.layer.rope_theta, -2.0 * (double)j / D);
        for (uint32_t s = 0u; s < seq_q; s++) {
            double ang = (double)(pos + s) * invf;
            ((uint16_t *)cos16.contents)[(size_t)s * (D / 2u) + j] =
                f32_to_f16((float)cos(ang));
            ((uint16_t *)sin16.contents)[(size_t)s * (D / 2u) + j] =
                f32_to_f16((float)sin(ang));
        }
    }

    MPSGraph *g = [MPSGraph new];
    NSMutableDictionary *feeds = [NSMutableDictionary new];
    void (^add_feed)(MPSGraphTensor *, id<MTLBuffer>, NSArray *, MPSDataType) =
        ^(MPSGraphTensor *t, id<MTLBuffer> b, NSArray *sh, MPSDataType dt) {
          feeds[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:b
                                                             shape:sh
                                                          dataType:dt];
        };

    MPSGraphTensor *t_tok = [g placeholderWithShape:@[ @(seq_q) ]
                                           dataType:MPSDataTypeInt32
                                               name:@"tok"];
    MPSGraphTensor *t_ew = [g placeholderWithShape:@[ @(V), @(H) ]
                                          dataType:MPSDataTypeUInt4
                                              name:@"ew"];
    MPSGraphTensor *t_es = [g placeholderWithShape:@[ @(V), @(H / gs) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"es"];
    MPSGraphTensor *t_ez = [g placeholderWithShape:@[ @(V), @(H / gs) ]
                                          dataType:MPSDataTypeUInt4
                                              name:@"ez"];
    MPSGraphTensor *t_cos = [g placeholderWithShape:@[ @1, @1, @(seq_q), @(D / 2u) ]
                                           dataType:MPSDataTypeFloat16
                                               name:@"cos"];
    MPSGraphTensor *t_sin = [g placeholderWithShape:@[ @1, @1, @(seq_q), @(D / 2u) ]
                                           dataType:MPSDataTypeFloat16
                                               name:@"sin"];
    add_feed(t_tok, tok_i32, @[ @(seq_q) ], MPSDataTypeInt32);
    add_feed(t_ew, m.embedW, @[ @(V), @(H) ], MPSDataTypeUInt4);
    add_feed(t_es, m.embedS, @[ @(V), @(H / gs) ], MPSDataTypeFloat16);
    add_feed(t_ez, m.embedZ, @[ @(V), @(H / gs) ], MPSDataTypeUInt4);
    add_feed(t_cos, cos16, @[ @1, @1, @(seq_q), @(D / 2u) ],
             MPSDataTypeFloat16);
    add_feed(t_sin, sin16, @[ @1, @1, @(seq_q), @(D / 2u) ],
             MPSDataTypeFloat16);

    MPSGraphTensor *emb_deq = [g dequantizeTensor:t_ew
                                      scaleTensor:t_es
                                  zeroPointTensor:t_ez
                                         dataType:MPSDataTypeFloat16
                                             name:nil];
    MPSGraphTensor *cur = [g gatherWithUpdatesTensor:emb_deq
                                       indicesTensor:t_tok
                                                axis:0
                                     batchDimensions:0
                                                name:nil];

    for (uint32_t l = 0u; l < L; l++) {
        BMTestLayerW *b = m.layers[l];
        MPSGraphTensor *tn1 = [g placeholderWithShape:@[ @1, @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *tn2 = [g placeholderWithShape:@[ @1, @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *twqkv = [g placeholderWithShape:@[ @(n_qkv), @(H) ]
                                               dataType:MPSDataTypeUInt4
                                                   name:nil];
        MPSGraphTensor *tsqkv = [g placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                                               dataType:MPSDataTypeFloat16
                                                   name:nil];
        MPSGraphTensor *tzqkv = [g placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                                               dataType:MPSDataTypeUInt4
                                                   name:nil];
        MPSGraphTensor *two = [g placeholderWithShape:@[ @(H), @(H) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:nil];
        MPSGraphTensor *tso = [g placeholderWithShape:@[ @(H), @(H / gs) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *tzo = [g placeholderWithShape:@[ @(H), @(H / gs) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:nil];
        MPSGraphTensor *twgu = [g placeholderWithShape:@[ @(n_gu), @(H) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:nil];
        MPSGraphTensor *tsgu = [g placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        MPSGraphTensor *tzgu = [g placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:nil];
        MPSGraphTensor *twd = [g placeholderWithShape:@[ @(H), @(inter) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:nil];
        MPSGraphTensor *tsd = [g placeholderWithShape:@[ @(H), @(inter / gs) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *tzd = [g placeholderWithShape:@[ @(H), @(inter / gs) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:nil];
        add_feed(tn1, b.normAttnW, @[ @1, @(H) ], MPSDataTypeFloat16);
        add_feed(tn2, b.normFfnW, @[ @1, @(H) ], MPSDataTypeFloat16);
        add_feed(twqkv, b.qkvW, @[ @(n_qkv), @(H) ], MPSDataTypeUInt4);
        add_feed(tsqkv, b.qkvS, @[ @(n_qkv), @(H / gs) ], MPSDataTypeFloat16);
        add_feed(tzqkv, b.qkvZ, @[ @(n_qkv), @(H / gs) ], MPSDataTypeUInt4);
        add_feed(two, b.oW, @[ @(H), @(H) ], MPSDataTypeUInt4);
        add_feed(tso, b.oS, @[ @(H), @(H / gs) ], MPSDataTypeFloat16);
        add_feed(tzo, b.oZ, @[ @(H), @(H / gs) ], MPSDataTypeUInt4);
        add_feed(twgu, b.guW, @[ @(n_gu), @(H) ], MPSDataTypeUInt4);
        add_feed(tsgu, b.guS, @[ @(n_gu), @(H / gs) ], MPSDataTypeFloat16);
        add_feed(tzgu, b.guZ, @[ @(n_gu), @(H / gs) ], MPSDataTypeUInt4);
        add_feed(twd, b.dnW, @[ @(H), @(inter) ], MPSDataTypeUInt4);
        add_feed(tsd, b.dnS, @[ @(H), @(inter / gs) ], MPSDataTypeFloat16);
        add_feed(tzd, b.dnZ, @[ @(H), @(inter / gs) ], MPSDataTypeUInt4);

        MPSGraphTensor *xf =
            [g castTensor:cur toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *h1 = [g
            castTensor:mps_rmsnorm(g, xf,
                                   [g castTensor:tn1
                                          toType:MPSDataTypeFloat32
                                            name:nil],
                                   d.layer.eps)
                toType:MPSDataTypeFloat16
                  name:nil];
        MPSGraphTensor *qkv = mps_w4_proj(g, h1, twqkv, tsqkv, tzqkv);
        MPSGraphTensor *qf =
            [g sliceTensor:qkv dimension:1 start:0 length:H name:nil];
        MPSGraphTensor *kf =
            [g sliceTensor:qkv dimension:1 start:H length:Hkv * D name:nil];
        MPSGraphTensor *vf = [g sliceTensor:qkv
                                  dimension:1
                                      start:H + Hkv * D
                                     length:Hkv * D
                                       name:nil];
        MPSGraphTensor *q4 =
            [g transposeTensor:[g reshapeTensor:qf
                                      withShape:@[ @1, @(seq_q), @(Hq), @(D) ]
                                           name:nil]
                     dimension:1
                 withDimension:2
                          name:nil];
        MPSGraphTensor *k4 =
            [g transposeTensor:[g reshapeTensor:kf
                                      withShape:@[ @1, @(seq_q), @(Hkv), @(D) ]
                                           name:nil]
                     dimension:1
                 withDimension:2
                          name:nil];
        MPSGraphTensor *v4 =
            [g transposeTensor:[g reshapeTensor:vf
                                      withShape:@[ @1, @(seq_q), @(Hkv), @(D) ]
                                           name:nil]
                     dimension:1
                 withDimension:2
                          name:nil];
        MPSGraphTensor *qr = mps_rope_half(g, q4, t_cos, t_sin, D / 2u);
        MPSGraphTensor *kr = mps_rope_half(g, k4, t_cos, t_sin, D / 2u);

        MPSGraphTensor *ka = kr, *va = v4;
        if (pos > 0u) {
            MPSGraphTensor *tkh =
                [g placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                               dataType:MPSDataTypeFloat16
                                   name:nil];
            MPSGraphTensor *tvh =
                [g placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                               dataType:MPSDataTypeFloat16
                                   name:nil];
            add_feed(tkh, kh_arr[l], @[ @1, @(Hkv), @(pos), @(D) ],
                     MPSDataTypeFloat16);
            add_feed(tvh, vh_arr[l], @[ @1, @(Hkv), @(pos), @(D) ],
                     MPSDataTypeFloat16);
            ka = [g concatTensors:@[ tkh, kr ] dimension:2 name:nil];
            va = [g concatTensors:@[ tvh, v4 ] dimension:2 name:nil];
        }

        MPSGraphTensor *att4 = nil;
        if (seq_q > 1u) {
            if (@available(macOS 27.0, *)) {
                MPSGraphSDPADescriptor *sd = [MPSGraphSDPADescriptor new];
                sd.scale = 1.0f / sqrtf((float)D);
                sd.isCausal = YES;
                att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                         keyTensor:ka
                                                       valueTensor:va
                                                        descriptor:sd
                                                              name:nil];
            }
        }
        if (att4 == nil) {
            att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                     keyTensor:ka
                                                   valueTensor:va
                                                    maskTensor:nil
                                                         scale:1.0f /
                                                               sqrtf((float)D)
                                                          name:nil];
        }
        MPSGraphTensor *att_flat =
            [g reshapeTensor:[g transposeTensor:att4
                                      dimension:1
                                  withDimension:2
                                           name:nil]
                   withShape:@[ @(seq_q), @(H) ]
                        name:nil];
        MPSGraphTensor *o_out = mps_w4_proj(g, att_flat, two, tso, tzo);
        MPSGraphTensor *res_f = [g
            additionWithPrimaryTensor:xf
                      secondaryTensor:[g castTensor:o_out
                                             toType:MPSDataTypeFloat32
                                               name:nil]
                                 name:nil];
        MPSGraphTensor *h2 = [g
            castTensor:mps_rmsnorm(g, res_f,
                                   [g castTensor:tn2
                                          toType:MPSDataTypeFloat32
                                            name:nil],
                                   d.layer.eps)
                toType:MPSDataTypeFloat16
                  name:nil];
        MPSGraphTensor *gu = mps_w4_proj(g, h2, twgu, tsgu, tzgu);
        MPSGraphTensor *gt =
            [g castTensor:[g sliceTensor:gu
                               dimension:1
                                   start:0
                                  length:inter
                                    name:nil]
                   toType:MPSDataTypeFloat32
                     name:nil];
        MPSGraphTensor *ut =
            [g castTensor:[g sliceTensor:gu
                               dimension:1
                                   start:inter
                                  length:inter
                                    name:nil]
                   toType:MPSDataTypeFloat32
                     name:nil];
        MPSGraphTensor *ffn = [g
            castTensor:[g multiplicationWithPrimaryTensor:
                              [g multiplicationWithPrimaryTensor:gt
                                                 secondaryTensor:
                                                     [g sigmoidWithTensor:gt
                                                                     name:nil]
                                                            name:nil]
                                          secondaryTensor:ut
                                                     name:nil]
                toType:MPSDataTypeFloat16
                  name:nil];
        MPSGraphTensor *dn = mps_w4_proj(g, ffn, twd, tsd, tzd);
        cur = [g
            castTensor:[g additionWithPrimaryTensor:res_f
                                    secondaryTensor:[g castTensor:dn
                                                           toType:
                                                               MPSDataTypeFloat32
                                                             name:nil]
                                               name:nil]
                toType:MPSDataTypeFloat16
                  name:nil];
    }

    // Final RMSNorm on last token + tied W4A16 LM head + argMax
    MPSGraphTensor *last_h =
        [g sliceTensor:cur dimension:0 start:(NSInteger)(seq_q - 1u) length:1
                  name:nil];
    MPSGraphTensor *tnf = [g placeholderWithShape:@[ @1, @(H) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"nf"];
    add_feed(tnf, m.normFinalW, @[ @1, @(H) ], MPSDataTypeFloat16);
    MPSGraphTensor *h_norm = [g
        castTensor:mps_rmsnorm(
                       g, [g castTensor:last_h toType:MPSDataTypeFloat32 name:nil],
                       [g castTensor:tnf toType:MPSDataTypeFloat32 name:nil],
                       d.layer.eps)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *wt =
        [g transposeTensor:emb_deq dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *t_logits = [g matrixMultiplicationWithPrimaryTensor:h_norm
                                                        secondaryTensor:wt
                                                                   name:nil];
    MPSGraphTensor *t_arg =
        [g reductionArgMaximumWithTensor:t_logits axis:-1 name:nil];

    id<MTLBuffer> mps_logits =
        [dev newBufferWithLength:(size_t)V * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> mps_arg = [dev newBufferWithLength:16u
                                             options:MTLResourceStorageModeShared];
    MPSGraphTensorData *d_lg =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:mps_logits
                                                shape:@[ @1, @(V) ]
                                             dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *d_ag =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:mps_arg
                                                shape:@[ @1, @1 ]
                                             dataType:MPSDataTypeInt32];
    id<MTLCommandBuffer> raw = [q commandBuffer];
    MPSCommandBuffer *mcb =
        [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
    [g encodeToCommandBuffer:mcb
                       feeds:feeds
            targetOperations:nil
           resultsDictionary:@{t_logits : d_lg, t_arg : d_ag}
         executionDescriptor:nil];
    [mcb commit];
    [mcb waitUntilCompleted];
    CHECK(mcb.status == MTLCommandBufferStatusCompleted);

    check_f16_vs_f16(ours_logits.contents, mps_logits.contents, V, 1e-2, 1e-2,
                     label);
    CHECK(ours_argmax == exact_cpu_argmax_f16(ours_logits.contents, V));
    CHECK((uint32_t)((const int32_t *)mps_arg.contents)[0] ==
          exact_cpu_argmax_f16(mps_logits.contents, V));

    bm_llm_w4a16_free(llm);
    free(toks);
}

static void test_mpsgraph_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    check_mpsgraph_multilayer_parity(dev, q, 1u, 8u, "mps.3L.decode");
    check_mpsgraph_multilayer_parity(dev, q, 16u, 0u, "mps.3L.prefill");
}

// ---------------------------------------------------------------------------
// Hardware test 6: Out-of-range tokens, undersized & private buffer rejection
// ---------------------------------------------------------------------------

static void test_rejection_and_private_buffers(id<MTLDevice> dev,
                                               id<MTLCommandQueue> q)
{
    bm_llm_w4a16_desc d = {
        .num_layers = 2u,
        .vocab_size = 128u,
        .layer =
            {
                .hidden_dim = 128u,
                .intermediate_dim = 256u,
                .heads_q = 2u,
                .heads_kv = 1u,
                .head_dim = 64u,
                .group_size = 64u,
                .max_seq_len = 16u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .has_zeros = 1,
            },
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    BMTestLLM *m = make_test_llm(dev, &d, 0, 1, 3001u);
    bm_transformer_w4a16_weights lw[2];
    void *k_arr[2], *v_arr[2];
    bm_llm_w4a16_weights w;
    bm_llm_w4a16_kv_cache kv;
    fill_llm_handles(m, lw, k_arr, v_arr, &w, &kv);

    bm_llm_w4a16 *llm = NULL;
    CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                              &llm, NULL, 0u) == BM_OK);

    id<MTLBuffer> logits_ok =
        [dev newBufferWithLength:(size_t)d.vocab_size * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> logits_small =
        [dev newBufferWithLength:(size_t)d.vocab_size * 2u - 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> tiny =
        [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> tok_buf =
        [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
    id<MTLBuffer> arg_buf =
        [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];

    uint32_t good_toks[2] = {0u, 127u};
    uint32_t bad_toks[2] = {0u, 128u};
    uint32_t max_toks[2] = {UINT32_MAX, 0u};
    uint32_t arg_out = 0xDEADu;

    // 1. Out-of-range token IDs rejected BEFORE GPU dispatch (BM_ERR_RANGE)
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, bad_toks, 2u, 0u, 1,
                               (__bridge void *)logits_ok, &arg_out, BM_LLM_GPU,
                               NULL) == BM_ERR_RANGE);
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, max_toks, 2u, 0u, 1,
                               (__bridge void *)logits_ok, &arg_out,
                               BM_LLM_HETERO, NULL) == BM_ERR_RANGE);
    uint32_t gen_out[2];
    CHECK(bm_llm_w4a16_generate(llm, &w, &kv, bad_toks, 2u, 2u, NULL,
                                BM_LLM_GPU, gen_out, NULL, NULL) ==
          BM_ERR_RANGE);
    CHECK(arg_out == 0xDEADu);

    // forward_encode with shared tokens_buf rejects out-of-range token on CPU
    ((uint32_t *)tok_buf.contents)[0] = 5u;
    ((uint32_t *)tok_buf.contents)[1] = 128u;
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_llm_w4a16_forward_encode(
                  llm, (__bridge void *)cb, &w, &kv, (__bridge void *)tok_buf,
                  2u, 0u, 1, (__bridge void *)logits_ok,
                  (__bridge void *)arg_buf) == BM_ERR_RANGE);
    }

    // 2. Argument & mode & range checks
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, good_toks, 0u, 0u, 1,
                               (__bridge void *)logits_ok, &arg_out, BM_LLM_GPU,
                               NULL) == BM_ERR_ARG);
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, good_toks, 2u, 15u, 1,
                               (__bridge void *)logits_ok, &arg_out, BM_LLM_GPU,
                               NULL) == BM_ERR_ARG);
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, good_toks, 2u, 0u, 2,
                               (__bridge void *)logits_ok, &arg_out, BM_LLM_GPU,
                               NULL) == BM_ERR_ARG);
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, good_toks, 2u, 0u, 1, NULL, NULL,
                               BM_LLM_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, good_toks, 2u, 0u, 0, NULL,
                               &arg_out, BM_LLM_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, good_toks, 2u, 0u, 1,
                               (__bridge void *)logits_ok, &arg_out,
                               (bm_llm_mode)9, NULL) == BM_ERR_ARG);
    CHECK(bm_llm_w4a16_forward(llm, &w, &kv, good_toks, 2u, 0u, 1,
                               (__bridge void *)logits_small, &arg_out,
                               BM_LLM_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_llm_w4a16_generate(llm, &w, &kv, good_toks, 2u, 0u, NULL,
                                BM_LLM_GPU, gen_out, NULL, NULL) == BM_ERR_ARG);
    bm_llm_sample_params bad_sp = {.temperature = -1.0f, .top_p = 1.0f};
    CHECK(bm_llm_w4a16_generate(llm, &w, &kv, good_toks, 2u, 2u, &bad_sp,
                                BM_LLM_GPU, gen_out, NULL, NULL) == BM_ERR_ARG);

    // 3. Undersized buffer rejection across embedding, layer L-1, KV, head
    {
        bm_llm_w4a16_weights wb = w;
        wb.embed_w = (__bridge void *)tiny;
        CHECK(bm_llm_w4a16_forward(llm, &wb, &kv, good_toks, 1u, 0u, 1,
                                   (__bridge void *)logits_ok, NULL, BM_LLM_GPU,
                                   NULL) == BM_ERR_ARG);
        wb = w;
        wb.embed_s = (__bridge void *)tiny;
        CHECK(bm_llm_w4a16_forward(llm, &wb, &kv, good_toks, 1u, 0u, 1,
                                   (__bridge void *)logits_ok, NULL, BM_LLM_GPU,
                                   NULL) == BM_ERR_ARG);
        wb = w;
        wb.embed_z = (__bridge void *)tiny;
        CHECK(bm_llm_w4a16_forward(llm, &wb, &kv, good_toks, 1u, 0u, 1,
                                   (__bridge void *)logits_ok, NULL, BM_LLM_GPU,
                                   NULL) == BM_ERR_ARG);
        wb = w;
        wb.norm_final_w = (__bridge void *)tiny;
        CHECK(bm_llm_w4a16_forward(llm, &wb, &kv, good_toks, 1u, 0u, 1,
                                   (__bridge void *)logits_ok, NULL, BM_LLM_GPU,
                                   NULL) == BM_ERR_ARG);
        wb = w;
        wb.lm_head_w = (__bridge void *)tiny;
        CHECK(bm_llm_w4a16_forward(llm, &wb, &kv, good_toks, 1u, 0u, 1,
                                   (__bridge void *)logits_ok, NULL, BM_LLM_GPU,
                                   NULL) == BM_ERR_ARG);
        wb = w;
        wb.lm_head_s = (__bridge void *)tiny;
        CHECK(bm_llm_w4a16_forward(llm, &wb, &kv, good_toks, 1u, 0u, 1,
                                   (__bridge void *)logits_ok, NULL, BM_LLM_GPU,
                                   NULL) == BM_ERR_ARG);
        wb = w;
        wb.lm_head_z = (__bridge void *)tiny;
        CHECK(bm_llm_w4a16_forward(llm, &wb, &kv, good_toks, 1u, 0u, 1,
                                   (__bridge void *)logits_ok, NULL, BM_LLM_GPU,
                                   NULL) == BM_ERR_ARG);

        bm_transformer_w4a16_weights lwb[2] = {lw[0], lw[1]};
        lwb[1].down_z = (__bridge void *)tiny;
        wb = w;
        wb.layers = lwb;
        CHECK(bm_llm_w4a16_forward(llm, &wb, &kv, good_toks, 1u, 0u, 1,
                                   (__bridge void *)logits_ok, NULL, BM_LLM_GPU,
                                   NULL) == BM_ERR_ARG);

        void *kb[2] = {k_arr[0], (__bridge void *)tiny};
        bm_llm_w4a16_kv_cache kvb = {.k = kb, .v = v_arr};
        CHECK(bm_llm_w4a16_forward(llm, &w, &kvb, good_toks, 1u, 0u, 1,
                                   (__bridge void *)logits_ok, NULL, BM_LLM_GPU,
                                   NULL) == BM_ERR_ARG);
    }

    // 4. Explicit MTLStorageModePrivate rejection across ALL slots in
    //    BM_LLM_HETERO (including < 16 KiB private buffers!) AND acceptance in
    //    BM_LLM_GPU / BM_LLM_AUTO.
    id<MTLBuffer> priv_big =
        [dev newBufferWithLength:65536u options:MTLResourceStorageModePrivate];
    id<MTLBuffer> priv_small =
        [dev newBufferWithLength:1024u options:MTLResourceStorageModePrivate];
    CHECK(priv_big.storageMode == MTLStorageModePrivate);
    CHECK(priv_small.storageMode == MTLStorageModePrivate);

    // Every single top-level buffer slot as private must be rejected in HETERO
    void *w_ptrs_backup[8] = {w.embed_w,     w.embed_s,   w.embed_z,
                              w.norm_final_w, w.lm_head_w, w.lm_head_s,
                              w.lm_head_z,   (__bridge void *)logits_ok};
    for (int slot = 0; slot < 8; slot++) {
        bm_llm_w4a16_weights wp = w;
        void *lp = (__bridge void *)logits_ok;
        // Use < 16 KiB private buffer on small buffers (scales/zeros/norm/logits)
        void *pb = (slot == 0 || slot == 4) ? (__bridge void *)priv_big
                                            : (__bridge void *)priv_small;
        switch (slot) {
        case 0:
            wp.embed_w = pb;
            break;
        case 1:
            wp.embed_s = pb;
            break;
        case 2:
            wp.embed_z = pb;
            break;
        case 3:
            wp.norm_final_w = pb;
            break;
        case 4:
            wp.lm_head_w = pb;
            break;
        case 5:
            wp.lm_head_s = pb;
            break;
        case 6:
            wp.lm_head_z = pb;
            break;
        case 7:
            lp = pb;
            break;
        }
        CHECK(bm_llm_w4a16_forward(llm, &wp, &kv, good_toks, 1u, 0u, 1, lp,
                                   &arg_out, BM_LLM_HETERO, NULL) ==
              BM_ERR_ARG);
        // Same private buffer MUST succeed in BM_LLM_GPU and BM_LLM_AUTO!
        CHECK(bm_llm_w4a16_forward(llm, &wp, &kv, good_toks, 1u, 0u, 1, lp,
                                   &arg_out, BM_LLM_GPU, NULL) == BM_OK);
        CHECK(bm_llm_w4a16_forward(llm, &wp, &kv, good_toks, 1u, 0u, 1, lp,
                                   &arg_out, BM_LLM_AUTO, NULL) == BM_OK);
        (void)w_ptrs_backup[slot];
    }

    // Layer L-1 weight buffer or KV cache as private -> rejected in HETERO!
    {
        bm_transformer_w4a16_weights lwp[2] = {lw[0], lw[1]};
        lwp[1].norm_ffn_w = (__bridge void *)priv_small;
        bm_llm_w4a16_weights wp = w;
        wp.layers = lwp;
        CHECK(bm_llm_w4a16_forward(llm, &wp, &kv, good_toks, 1u, 0u, 1,
                                   (__bridge void *)logits_ok, NULL,
                                   BM_LLM_HETERO, NULL) == BM_ERR_ARG);
        CHECK(bm_llm_w4a16_generate(llm, &wp, &kv, good_toks, 1u, 2u, NULL,
                                    BM_LLM_HETERO, gen_out, NULL, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_llm_w4a16_forward(llm, &wp, &kv, good_toks, 1u, 0u, 1,
                                   (__bridge void *)logits_ok, NULL, BM_LLM_GPU,
                                   NULL) == BM_OK);

        void *kp[2] = {k_arr[0], (__bridge void *)priv_big};
        bm_llm_w4a16_kv_cache kvp = {.k = kp, .v = v_arr};
        CHECK(bm_llm_w4a16_forward(llm, &w, &kvp, good_toks, 1u, 0u, 1,
                                   (__bridge void *)logits_ok, NULL,
                                   BM_LLM_HETERO, NULL) == BM_ERR_ARG);
        CHECK(bm_llm_w4a16_forward(llm, &w, &kvp, good_toks, 1u, 0u, 1,
                                   (__bridge void *)logits_ok, NULL, BM_LLM_GPU,
                                   NULL) == BM_OK);
    }

    // Private tokens_buf in forward_encode (with out-of-range value 999999)
    // must safely clamp to zero without faulting the GPU.
    {
        id<MTLBuffer> priv_tok =
            [dev newBufferWithLength:16u options:MTLResourceStorageModePrivate];
        ((uint32_t *)tok_buf.contents)[0] = 999999u;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:tok_buf
                 sourceOffset:0
                     toBuffer:priv_tok
            destinationOffset:0
                         size:16u];
        [blit endEncoding];
        CHECK(bm_llm_w4a16_forward_encode(
                  llm, (__bridge void *)cb, &w, &kv, (__bridge void *)priv_tok,
                  1u, 0u, 1, (__bridge void *)logits_ok,
                  (__bridge void *)arg_buf) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }

    bm_llm_w4a16_free(llm);
}

// ---------------------------------------------------------------------------
// Hardware test 7: Paged & quantized (Int8 / Q4) KV-cache & continuous batching
// ---------------------------------------------------------------------------

@interface BMTestLLMPagedKV : NSObject
@property(nonatomic, assign) bm_sdpa_paged_plan plan;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *kCaches;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *vCaches;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *kScales;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *vScales;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *kZeros;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *vZeros;
@property(nonatomic, strong) id<MTLBuffer> blockTables;
@property(nonatomic, strong) id<MTLBuffer> seqLens;
@property(nonatomic, strong) id<MTLBuffer> posOffsets;
@end

@implementation BMTestLLMPagedKV
@end

static BMTestLLMPagedKV *make_llm_paged_kv(
    id<MTLDevice> dev, const bm_llm_w4a16_desc *d,
    const bm_transformer_w4a16_paged_kv_desc *p, int with_pos_offsets)
{
    bm_sdpa_paged_plan plan;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&d->layer, p, &plan) ==
          BM_OK);
    const uint32_t L = d->num_layers;
    BMTestLLMPagedKV *kv = [BMTestLLMPagedKV new];
    kv.plan = plan;
    kv.kCaches = [NSMutableArray arrayWithCapacity:L];
    kv.vCaches = [NSMutableArray arrayWithCapacity:L];
    if (plan.k_scale_bytes > 0u) {
        kv.kScales = [NSMutableArray arrayWithCapacity:L];
        kv.vScales = [NSMutableArray arrayWithCapacity:L];
    }
    if (plan.k_zero_bytes > 0u) {
        kv.kZeros = [NSMutableArray arrayWithCapacity:L];
        kv.vZeros = [NSMutableArray arrayWithCapacity:L];
    }
    for (uint32_t l = 0u; l < L; l++) {
        [kv.kCaches
            addObject:[dev newBufferWithLength:plan.k_cache_bytes
                                       options:MTLResourceStorageModeShared]];
        [kv.vCaches
            addObject:[dev newBufferWithLength:plan.v_cache_bytes
                                       options:MTLResourceStorageModeShared]];
        if (plan.k_scale_bytes > 0u) {
            [kv.kScales
                addObject:[dev newBufferWithLength:plan.k_scale_bytes
                                           options:MTLResourceStorageModeShared]];
            [kv.vScales
                addObject:[dev newBufferWithLength:plan.v_scale_bytes
                                           options:MTLResourceStorageModeShared]];
        }
        if (plan.k_zero_bytes > 0u) {
            [kv.kZeros
                addObject:[dev newBufferWithLength:plan.k_zero_bytes
                                           options:MTLResourceStorageModeShared]];
            [kv.vZeros
                addObject:[dev newBufferWithLength:plan.v_zero_bytes
                                           options:MTLResourceStorageModeShared]];
        }
    }
    kv.blockTables = [dev newBufferWithLength:plan.block_table_bytes
                                      options:MTLResourceStorageModeShared];
    kv.seqLens = [dev newBufferWithLength:plan.seq_lens_bytes
                                  options:MTLResourceStorageModeShared];
    if (with_pos_offsets) {
        kv.posOffsets = [dev newBufferWithLength:plan.seq_lens_bytes
                                         options:MTLResourceStorageModeShared];
    }
    return kv;
}

static void fill_llm_paged_handles(BMTestLLMPagedKV *kv, uint32_t L,
                                   void **kc, void **vc, void **ks, void **vs,
                                   void **kz, void **vz,
                                   bm_llm_w4a16_paged_kv_cache *out)
{
    for (uint32_t l = 0u; l < L; l++) {
        kc[l] = (__bridge void *)kv.kCaches[l];
        vc[l] = (__bridge void *)kv.vCaches[l];
        if (kv.kScales) {
            ks[l] = (__bridge void *)kv.kScales[l];
            vs[l] = (__bridge void *)kv.vScales[l];
        }
        if (kv.kZeros) {
            kz[l] = (__bridge void *)kv.kZeros[l];
            vz[l] = (__bridge void *)kv.vZeros[l];
        }
    }
    *out = (bm_llm_w4a16_paged_kv_cache){
        .k_cache = kc,
        .v_cache = vc,
        .k_scales = kv.kScales ? ks : NULL,
        .v_scales = kv.vScales ? vs : NULL,
        .k_zeros = kv.kZeros ? kz : NULL,
        .v_zeros = kv.vZeros ? vz : NULL,
        .block_tables = (__bridge void *)kv.blockTables,
        .seq_lens = (__bridge void *)kv.seqLens,
        .pos_offsets = (__bridge void *)kv.posOffsets,
    };
}

static void fill_shuffled_pages(uint32_t *bt, uint32_t B, uint32_t mbps,
                                uint32_t num_blocks, uint32_t seed)
{
    uint32_t *perm = malloc((size_t)num_blocks * sizeof(uint32_t));
    for (uint32_t i = 0u; i < num_blocks; i++) {
        perm[i] = i;
    }
    uint32_t s = seed | 1u;
    for (uint32_t i = num_blocks; i > 1u; i--) {
        uint32_t j = next_u32(&s) % i;
        uint32_t t = perm[i - 1u];
        perm[i - 1u] = perm[j];
        perm[j] = t;
    }
    uint32_t cur = 0u;
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t k = 0u; k < mbps; k++) {
            bt[(size_t)b * mbps + k] = perm[cur % num_blocks];
            cur++;
        }
    }
    free(perm);
}

static void init_paged_kv_random(BMTestLLMPagedKV *kv,
                                 const bm_llm_w4a16_desc *d,
                                 const bm_transformer_w4a16_paged_kv_desc *p,
                                 uint32_t seed)
{
    const uint32_t L = d->num_layers;
    const size_t pool_elems = (size_t)p->num_blocks * d->layer.heads_kv *
                              p->block_size * d->layer.head_dim;
    uint16_t *kf = malloc(pool_elems * 2u);
    uint16_t *vf = malloc(pool_elems * 2u);
    for (uint32_t l = 0u; l < L; l++) {
        fill_f16_range(kf, pool_elems, seed + l * 31u + 1u, -0.4f, 0.4f);
        fill_f16_range(vf, pool_elems, seed + l * 31u + 2u, -0.4f, 0.4f);
        if (p->kv_format == BM_SDPA_KV_NATIVE) {
            memcpy(kv.kCaches[l].contents, kf, pool_elems * 2u);
            memcpy(kv.vCaches[l].contents, vf, pool_elems * 2u);
        } else if (p->kv_format == BM_SDPA_KV_I8) {
            CHECK(bm_sdpa_quantize_kv_i8(
                      p->num_blocks, d->layer.heads_kv, p->block_size,
                      d->layer.head_dim, p->kv_group_size, p->kv_has_zeros, kf,
                      kv.kCaches[l].contents, kv.kScales[l].contents,
                      p->kv_has_zeros ? kv.kZeros[l].contents : NULL) == BM_OK);
            CHECK(bm_sdpa_quantize_kv_i8(
                      p->num_blocks, d->layer.heads_kv, p->block_size,
                      d->layer.head_dim, p->kv_group_size, p->kv_has_zeros, vf,
                      kv.vCaches[l].contents, kv.vScales[l].contents,
                      p->kv_has_zeros ? kv.vZeros[l].contents : NULL) == BM_OK);
        } else {
            CHECK(bm_sdpa_quantize_kv_q4(
                      p->num_blocks, d->layer.heads_kv, p->block_size,
                      d->layer.head_dim, p->kv_group_size, p->kv_has_zeros, kf,
                      kv.kCaches[l].contents, kv.kScales[l].contents,
                      p->kv_has_zeros ? kv.kZeros[l].contents : NULL) == BM_OK);
            CHECK(bm_sdpa_quantize_kv_q4(
                      p->num_blocks, d->layer.heads_kv, p->block_size,
                      d->layer.head_dim, p->kv_group_size, p->kv_has_zeros, vf,
                      kv.vCaches[l].contents, kv.vScales[l].contents,
                      p->kv_has_zeros ? kv.vZeros[l].contents : NULL) == BM_OK);
        }
    }
    free(kf);
    free(vf);
}

// Double-precision CPU reference for one sequence b in a paged multi-layer
// forward pass using the post-append dequantized KV pools (so I8/Q4 quantization
// is matched cleanly and end-to-end stacking accuracy is verified).
static void ref_llm_paged_seq_f64(BMTestLLM *m,
                                  const bm_transformer_w4a16_paged_kv_desc *p,
                                  const uint32_t *seq_tokens,
                                  const uint32_t *bt_row, uint32_t seq_len,
                                  uint32_t rope_pos_offset,
                                  int logits_last_only,
                                  uint16_t *const *deq_k_layers,
                                  uint16_t *const *deq_v_layers,
                                  double *logits_out)
{
    const bm_llm_w4a16_desc d = m.desc;
    const uint32_t L = d.num_layers;
    const uint32_t V = d.vocab_size;
    const uint32_t H = d.layer.hidden_dim;
    const uint32_t inter = d.layer.intermediate_dim;
    const uint32_t Hq = d.layer.heads_q;
    const uint32_t Hkv = d.layer.heads_kv;
    const uint32_t D = d.layer.head_dim;
    const uint32_t hd = D / 2u;
    const uint32_t gs = d.layer.group_size;
    const uint32_t ng = H / gs;
    const uint32_t SQ = p->seq_q;
    const uint32_t BS = p->block_size;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;

    double *h_cur = malloc((size_t)SQ * H * sizeof(double));
    double *h_nxt = malloc((size_t)SQ * H * sizeof(double));

    // 1. Embedding
    if (d.embed_is_w4a16) {
        const uint8_t *ew = m.embedW.contents;
        const uint16_t *es = m.embedS.contents;
        const uint8_t *ez = m.embedZ ? m.embedZ.contents : NULL;
        for (uint32_t s = 0u; s < SQ; s++) {
            uint32_t tok = seq_tokens[s];
            const uint8_t *wr = ew + (size_t)tok * (H / 2u);
            const uint16_t *sr = es + (size_t)tok * ng;
            double *dst = h_cur + (size_t)s * H;
            for (uint32_t g = 0u; g < ng; g++) {
                _Float16 s16;
                memcpy(&s16, &sr[g], 2);
                int zp = 0;
                if (ez != NULL) {
                    size_t zi = (size_t)tok * ng + g;
                    zp = (zi & 1u) ? ((ez[zi >> 1] >> 4) & 0xFu)
                                   : (ez[zi >> 1] & 0xFu);
                }
                uint32_t k0 = g * gs;
                for (uint32_t j = 0u; j < gs; j += 2u) {
                    uint8_t bv = wr[(k0 + j) >> 1];
                    dst[k0 + j] = (double)(s16 * (_Float16)((int)(bv & 0xFu) - zp));
                    dst[k0 + j + 1u] =
                        (double)(s16 * (_Float16)((int)((bv >> 4) & 0xFu) - zp));
                }
            }
        }
    } else {
        const uint16_t *ew = m.embedW.contents;
        for (uint32_t s = 0u; s < SQ; s++) {
            uint32_t tok = seq_tokens[s];
            for (uint32_t j = 0u; j < H; j++) {
                h_cur[(size_t)s * H + j] =
                    (double)f16_to_f32(ew[(size_t)tok * H + j]);
            }
        }
    }

    double *h1 = malloc((size_t)SQ * H * sizeof(double));
    double *qkv = malloc((size_t)SQ * n_qkv * sizeof(double));
    double *q = malloc((size_t)Hq * SQ * D * sizeof(double));
    double *attn = malloc((size_t)SQ * H * sizeof(double));
    double *o_out = malloc((size_t)SQ * H * sizeof(double));
    double *res_mid = malloc((size_t)SQ * H * sizeof(double));
    double *h2 = malloc((size_t)SQ * H * sizeof(double));
    double *gu = malloc((size_t)SQ * n_gu * sizeof(double));
    double *ffn = malloc((size_t)SQ * inter * sizeof(double));
    double *dn_out = malloc((size_t)SQ * H * sizeof(double));
    double *scores = malloc((size_t)(seq_len > 0u ? seq_len : 1u) * sizeof(double));
    double inv_freq[64];
    for (uint32_t j = 0u; j < hd; j++) {
        inv_freq[j] =
            pow((double)d.layer.rope_theta, -2.0 * (double)j / (double)D);
    }
    const double scale = 1.0 / sqrt((double)D);
    const uint32_t g_ratio = Hq / Hkv;

    // 2. All L layers
    for (uint32_t l = 0u; l < L; l++) {
        BMTestLayerW *b = m.layers[l];
        const uint16_t *naw = b.normAttnW.contents;
        const uint16_t *nfw = b.normFfnW.contents;
        for (uint32_t r = 0u; r < SQ; r++) {
            double ss = 0.0;
            for (uint32_t j = 0u; j < H; j++) {
                double v = h_cur[(size_t)r * H + j];
                ss += v * v;
            }
            double inv = 1.0 / sqrt(ss / (double)H + (double)d.layer.eps);
            for (uint32_t j = 0u; j < H; j++) {
                h1[(size_t)r * H + j] =
                    h_cur[(size_t)r * H + j] * inv * (double)f16_to_f32(naw[j]);
            }
        }
        ref_w4_matmul_f64(h1, SQ, n_qkv, H, gs, b.qkvW.contents, b.qkvS.contents,
                          b.qkvZ ? b.qkvZ.contents : NULL, qkv);
        for (uint32_t s = 0u; s < SQ; s++) {
            uint32_t rpos = rope_pos_offset + s;
            for (uint32_t h = 0u; h < Hq; h++) {
                const double *src = qkv + (size_t)s * n_qkv + (size_t)h * D;
                double *dst = q + ((size_t)h * SQ + s) * D;
                for (uint32_t j = 0u; j < hd; j++) {
                    double ang = (double)rpos * inv_freq[j];
                    double cv = cos(ang), sv = sin(ang);
                    uint32_t i0 = (d.layer.rope_layout == BM_ROPE_INTERLEAVED)
                                      ? (2u * j)
                                      : j;
                    uint32_t i1 = (d.layer.rope_layout == BM_ROPE_INTERLEAVED)
                                      ? (2u * j + 1u)
                                      : (j + hd);
                    dst[i0] = src[i0] * cv - src[i1] * sv;
                    dst[i1] = src[i1] * cv + src[i0] * sv;
                }
            }
        }
        memset(attn, 0, (size_t)SQ * H * sizeof(double));
        const uint16_t *kl = deq_k_layers[l];
        const uint16_t *vl = deq_v_layers[l];
        for (uint32_t h = 0u; h < Hq; h++) {
            uint32_t kh = h / g_ratio;
            for (uint32_t qi = 0u; qi < SQ; qi++) {
                int max_j = (int)seq_len - (int)SQ + (int)qi;
                if (max_j < 0 || seq_len == 0u) {
                    continue;
                }
                uint32_t lim = (uint32_t)max_j + 1u;
                const double *qr = q + ((size_t)h * SQ + qi) * D;
                double mx = -INFINITY;
                for (uint32_t j = 0u; j < lim; j++) {
                    uint32_t pb = bt_row[j / BS];
                    uint32_t off = j % BS;
                    const uint16_t *kr =
                        kl + (((size_t)pb * Hkv + kh) * BS + off) * D;
                    double dot = 0.0;
                    for (uint32_t c = 0u; c < D; c++) {
                        dot += qr[c] * (double)f16_to_f32(kr[c]);
                    }
                    scores[j] = dot * scale;
                    if (scores[j] > mx) {
                        mx = scores[j];
                    }
                }
                double sm = 0.0;
                for (uint32_t j = 0u; j < lim; j++) {
                    scores[j] = exp(scores[j] - mx);
                    sm += scores[j];
                }
                double *ao = attn + (size_t)qi * H + (size_t)h * D;
                for (uint32_t j = 0u; j < lim; j++) {
                    double wt = scores[j] / sm;
                    uint32_t pb = bt_row[j / BS];
                    uint32_t off = j % BS;
                    const uint16_t *vr =
                        vl + (((size_t)pb * Hkv + kh) * BS + off) * D;
                    for (uint32_t c = 0u; c < D; c++) {
                        ao[c] += wt * (double)f16_to_f32(vr[c]);
                    }
                }
            }
        }
        ref_w4_matmul_f64(attn, SQ, H, H, gs, b.oW.contents, b.oS.contents,
                          b.oZ ? b.oZ.contents : NULL, o_out);
        for (uint32_t r = 0u; r < SQ; r++) {
            double ss = 0.0;
            for (uint32_t j = 0u; j < H; j++) {
                double v = h_cur[(size_t)r * H + j] + o_out[(size_t)r * H + j];
                res_mid[(size_t)r * H + j] = v;
                ss += v * v;
            }
            double inv = 1.0 / sqrt(ss / (double)H + (double)d.layer.eps);
            for (uint32_t j = 0u; j < H; j++) {
                h2[(size_t)r * H + j] =
                    res_mid[(size_t)r * H + j] * inv * (double)f16_to_f32(nfw[j]);
            }
        }
        ref_w4_matmul_f64(h2, SQ, n_gu, H, gs, b.guW.contents, b.guS.contents,
                          b.guZ ? b.guZ.contents : NULL, gu);
        for (uint32_t r = 0u; r < SQ; r++) {
            for (uint32_t j = 0u; j < inter; j++) {
                double gv = gu[(size_t)r * n_gu + j];
                double uv = gu[(size_t)r * n_gu + inter + j];
                ffn[(size_t)r * inter + j] = (gv / (1.0 + exp(-gv))) * uv;
            }
        }
        ref_w4_matmul_f64(ffn, SQ, H, inter, gs, b.dnW.contents, b.dnS.contents,
                          b.dnZ ? b.dnZ.contents : NULL, dn_out);
        for (size_t i = 0u; i < (size_t)SQ * H; i++) {
            h_nxt[i] = res_mid[i] + dn_out[i];
        }
        double *tmp = h_cur;
        h_cur = h_nxt;
        h_nxt = tmp;
    }

    // 3. Final RMSNorm + LM Head
    const uint32_t rows = logits_last_only ? 1u : SQ;
    const uint16_t *nfw = m.normFinalW.contents;
    double *h_norm = malloc((size_t)rows * H * sizeof(double));
    for (uint32_t r = 0u; r < rows; r++) {
        const double *src =
            h_cur + (size_t)(logits_last_only ? (SQ - 1u) : r) * H;
        double ss = 0.0;
        for (uint32_t j = 0u; j < H; j++) {
            ss += src[j] * src[j];
        }
        double inv = 1.0 / sqrt(ss / (double)H + (double)d.layer.eps);
        for (uint32_t j = 0u; j < H; j++) {
            h_norm[(size_t)r * H + j] =
                src[j] * inv * (double)f16_to_f32(nfw[j]);
        }
    }
    if (d.lm_head_is_fp16) {
        ref_f16_matmul_nt_f64(h_norm, rows, V, H, m.lmHeadW.contents,
                              logits_out);
    } else {
        ref_w4_matmul_f64(h_norm, rows, V, H, gs, m.lmHeadW.contents,
                          m.lmHeadS.contents,
                          m.lmHeadZ ? m.lmHeadZ.contents : NULL, logits_out);
    }

    free(h_norm);
    free(h1);
    free(qkv);
    free(q);
    free(attn);
    free(o_out);
    free(res_mid);
    free(h2);
    free(gu);
    free(ffn);
    free(dn_out);
    free(scores);
    free(h_cur);
    free(h_nxt);
}

static void dequant_llm_paged_kv(BMTestLLMPagedKV *kv,
                                 const bm_llm_w4a16_desc *d,
                                 const bm_transformer_w4a16_paged_kv_desc *p,
                                 uint16_t **deq_k, uint16_t **deq_v)
{
    const uint32_t L = d->num_layers;
    const size_t pool_elems = (size_t)p->num_blocks * d->layer.heads_kv *
                              p->block_size * d->layer.head_dim;
    for (uint32_t l = 0u; l < L; l++) {
        deq_k[l] = malloc(pool_elems * 2u);
        deq_v[l] = malloc(pool_elems * 2u);
        if (p->kv_format == BM_SDPA_KV_NATIVE) {
            memcpy(deq_k[l], kv.kCaches[l].contents, pool_elems * 2u);
            memcpy(deq_v[l], kv.vCaches[l].contents, pool_elems * 2u);
        } else if (p->kv_format == BM_SDPA_KV_I8) {
            CHECK(bm_sdpa_dequantize_kv_i8(
                      p->num_blocks, d->layer.heads_kv, p->block_size,
                      d->layer.head_dim, p->kv_group_size, p->kv_has_zeros,
                      kv.kCaches[l].contents, kv.kScales[l].contents,
                      p->kv_has_zeros ? kv.kZeros[l].contents : NULL,
                      deq_k[l]) == BM_OK);
            CHECK(bm_sdpa_dequantize_kv_i8(
                      p->num_blocks, d->layer.heads_kv, p->block_size,
                      d->layer.head_dim, p->kv_group_size, p->kv_has_zeros,
                      kv.vCaches[l].contents, kv.vScales[l].contents,
                      p->kv_has_zeros ? kv.vZeros[l].contents : NULL,
                      deq_v[l]) == BM_OK);
        } else {
            CHECK(bm_sdpa_dequantize_kv_q4(
                      p->num_blocks, d->layer.heads_kv, p->block_size,
                      d->layer.head_dim, p->kv_group_size, p->kv_has_zeros,
                      kv.kCaches[l].contents, kv.kScales[l].contents,
                      p->kv_has_zeros ? kv.kZeros[l].contents : NULL,
                      deq_k[l]) == BM_OK);
            CHECK(bm_sdpa_dequantize_kv_q4(
                      p->num_blocks, d->layer.heads_kv, p->block_size,
                      d->layer.head_dim, p->kv_group_size, p->kv_has_zeros,
                      kv.vCaches[l].contents, kv.vScales[l].contents,
                      p->kv_has_zeros ? kv.vZeros[l].contents : NULL,
                      deq_v[l]) == BM_OK);
        }
    }
}

static void check_paged_llm_case(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                 const bm_llm_w4a16_desc *d, int tied,
                                 int emb_hz,
                                 const bm_transformer_w4a16_paged_kv_desc *p,
                                 int logits_last_only, int use_pos_offsets,
                                 int check_vs_contig, uint32_t seed,
                                 const char *label)
{
    const uint32_t L = d->num_layers;
    const uint32_t V = d->vocab_size;
    const uint32_t B = p->batch;
    const uint32_t SQ = p->seq_q;
    const uint32_t BS = p->block_size;
    const uint32_t mbps = p->max_blocks_per_seq;
    const uint32_t lm_rows = logits_last_only ? B : (B * SQ);

    BMTestLLM *m = make_test_llm(dev, d, tied, emb_hz, seed);
    bm_transformer_w4a16_weights lw[BM_LLM_MAX_LAYERS];
    void *ck_arr[BM_LLM_MAX_LAYERS], *cv_arr[BM_LLM_MAX_LAYERS];
    bm_llm_w4a16_weights w;
    bm_llm_w4a16_kv_cache ckv;
    fill_llm_handles(m, lw, ck_arr, cv_arr, &w, &ckv);

    BMTestLLMPagedKV *pkv = make_llm_paged_kv(dev, d, p, use_pos_offsets);
    uint32_t *bt = pkv.blockTables.contents;
    fill_shuffled_pages(bt, B, mbps, p->num_blocks, seed + 11u);
    init_paged_kv_random(pkv, d, p, seed + 22u);

    uint32_t *sl = pkv.seqLens.contents;
    uint32_t *po = use_pos_offsets ? (uint32_t *)pkv.posOffsets.contents : NULL;
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t len = SQ + 3u + (b * 13u) % (p->max_seq_kv - SQ - 2u);
        sl[b] = len;
        if (po) {
            po[b] = (b * 7u + 19u) % (d->layer.max_seq_len - SQ);
        }
    }

    uint32_t *toks = malloc((size_t)B * SQ * sizeof(uint32_t));
    uint32_t ts = seed ^ 0x13572468u;
    for (uint32_t i = 0u; i < B * SQ; i++) {
        toks[i] = next_u32(&ts) % V;
    }

    // Snapshot pre-append native history if we also compare vs contiguous
    size_t pool_elems = (size_t)p->num_blocks * d->layer.heads_kv * BS *
                        d->layer.head_dim;
    uint16_t *pre_k[BM_LLM_MAX_LAYERS] = {NULL};
    uint16_t *pre_v[BM_LLM_MAX_LAYERS] = {NULL};
    if (check_vs_contig && p->kv_format == BM_SDPA_KV_NATIVE &&
        !use_pos_offsets) {
        for (uint32_t l = 0u; l < L; l++) {
            pre_k[l] = malloc(pool_elems * 2u);
            pre_v[l] = malloc(pool_elems * 2u);
            memcpy(pre_k[l], pkv.kCaches[l].contents, pool_elems * 2u);
            memcpy(pre_v[l], pkv.vCaches[l].contents, pool_elems * 2u);
        }
    }

    void *pkc[BM_LLM_MAX_LAYERS], *pvc[BM_LLM_MAX_LAYERS];
    void *pks[BM_LLM_MAX_LAYERS], *pvs[BM_LLM_MAX_LAYERS];
    void *pkz[BM_LLM_MAX_LAYERS], *pvz[BM_LLM_MAX_LAYERS];
    bm_llm_w4a16_paged_kv_cache pkv_h;
    fill_llm_paged_handles(pkv, L, pkc, pvc, pks, pvs, pkz, pvz, &pkv_h);

    bm_llm_w4a16 *llm = NULL;
    char msg[256] = "";
    CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, d, &llm,
                              msg, sizeof msg) == BM_OK);
    CHECK(bm_llm_w4a16_paged_prepare(llm, p, msg, sizeof msg) == BM_OK);

    id<MTLBuffer> lg = [dev newBufferWithLength:(size_t)lm_rows * V * 2u
                                        options:MTLResourceStorageModeShared];
    uint32_t *arg_got = malloc((size_t)lm_rows * sizeof(uint32_t));
    double gpu_ns = 0.0;
    CHECK(bm_llm_w4a16_paged_forward(llm, &w, &pkv_h, toks, p, logits_last_only,
                                     (__bridge void *)lg, arg_got,
                                     &gpu_ns) == BM_OK);
    CHECK(gpu_ns > 0.0);

    // Check every row's GPU argmax matches exact CPU argmax of returned logits
    const uint16_t *lgp = lg.contents;
    for (uint32_t r = 0u; r < lm_rows; r++) {
        CHECK(arg_got[r] == exact_cpu_argmax_f16(lgp + (size_t)r * V, V));
    }

    // Check logits_buf == NULL GPU-argmax-only path when allowed
    if (logits_last_only || SQ == 1u) {
        uint32_t *arg_only = malloc((size_t)B * sizeof(uint32_t));
        // Running again on the exact same seq_lens/tokens overwrites the same
        // slots deterministically and must yield identical argmax tokens!
        CHECK(bm_llm_w4a16_paged_forward(llm, &w, &pkv_h, toks, p,
                                         logits_last_only, NULL, arg_only,
                                         NULL) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            CHECK(arg_only[b] == arg_got[b]);
        }
        free(arg_only);
    }

    // Verify all logits vs double-precision CPU reference
    uint16_t *deq_k[BM_LLM_MAX_LAYERS] = {NULL};
    uint16_t *deq_v[BM_LLM_MAX_LAYERS] = {NULL};
    dequant_llm_paged_kv(pkv, d, p, deq_k, deq_v);
    const uint32_t rows_per_seq = logits_last_only ? 1u : SQ;
    double *ref_seq = malloc((size_t)rows_per_seq * V * sizeof(double));
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t rpos = po ? po[b] : (sl[b] - SQ);
        ref_llm_paged_seq_f64(m, p, toks + (size_t)b * SQ,
                              bt + (size_t)b * mbps, sl[b], rpos,
                              logits_last_only, deq_k, deq_v, ref_seq);
        check_f16_vs_f64(lgp + (size_t)b * rows_per_seq * V, ref_seq,
                         (size_t)rows_per_seq * V, 1.2e-2, 1.2e-2, label);
    }
    free(ref_seq);
    for (uint32_t l = 0u; l < L; l++) {
        free(deq_k[l]);
        free(deq_v[l]);
    }

    // Direct parity vs contiguous bm_llm_w4a16_forward on NATIVE
    if (check_vs_contig && p->kv_format == BM_SDPA_KV_NATIVE &&
        !use_pos_offsets) {
        id<MTLBuffer> lg_c =
            [dev newBufferWithLength:(size_t)rows_per_seq * V * 2u
                             options:MTLResourceStorageModeShared];
        const uint32_t Hkv = d->layer.heads_kv;
        const uint32_t D = d->layer.head_dim;
        for (uint32_t b = 0u; b < B; b++) {
            uint32_t pos = sl[b] - SQ;
            for (uint32_t l = 0u; l < L; l++) {
                memset(m.kCaches[l].contents, 0, m.kCaches[l].length);
                memset(m.vCaches[l].contents, 0, m.vCaches[l].length);
                for (uint32_t j = 0u; j < pos; j++) {
                    uint32_t pb = bt[(size_t)b * mbps + j / BS];
                    uint32_t off = j % BS;
                    for (uint32_t h = 0u; h < Hkv; h++) {
                        memcpy((uint16_t *)m.kCaches[l].contents +
                                   ((size_t)h * d->layer.max_seq_len + j) * D,
                               pre_k[l] + (((size_t)pb * Hkv + h) * BS + off) * D,
                               (size_t)D * 2u);
                        memcpy((uint16_t *)m.vCaches[l].contents +
                                   ((size_t)h * d->layer.max_seq_len + j) * D,
                               pre_v[l] + (((size_t)pb * Hkv + h) * BS + off) * D,
                               (size_t)D * 2u);
                    }
                }
            }
            uint32_t arg_c = UINT32_MAX;
            CHECK(bm_llm_w4a16_forward(llm, &w, &ckv, toks + (size_t)b * SQ, SQ,
                                       pos, logits_last_only,
                                       (__bridge void *)lg_c, &arg_c, BM_LLM_GPU,
                                       NULL) == BM_OK);
            check_f16_vs_f16(lgp + (size_t)b * rows_per_seq * V, lg_c.contents,
                             (size_t)rows_per_seq * V, 2e-3, 2e-3,
                             "paged_vs_contig_llm");
            CHECK(arg_c == arg_got[(size_t)b * rows_per_seq + rows_per_seq - 1u]);
        }
        for (uint32_t l = 0u; l < L; l++) {
            free(pre_k[l]);
            free(pre_v[l]);
        }
    }

    free(arg_got);
    free(toks);
    bm_llm_w4a16_free(llm);
}

static void test_paged_llm_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    // 1. Tied W4A16 affine, 3 layers, D=64 (gs=64 -> ng=1 for Q4/I8!), V=137
    bm_llm_w4a16_desc d1 = {
        .num_layers = 3u,
        .vocab_size = 137u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .group_size = 64u,
                .max_seq_len = 64u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .has_zeros = 1,
            },
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    bm_transformer_w4a16_paged_kv_desc p1 = {
        .batch = 4u,
        .seq_q = 1u,
        .max_seq_kv = 64u,
        .block_size = 16u,
        .num_blocks = 18u,
        .max_blocks_per_seq = 4u,
        .kv_format = BM_SDPA_KV_NATIVE,
        .kv_group_size = 0u,
        .kv_has_zeros = 0,
    };
    check_paged_llm_case(dev, q, &d1, 1, 1, &p1, 1, 0, 1, 4101u,
                         "paged.native.b4.sq1");

    // batch = 4, seq_q = 4, logits_last_only = 1 (exercises llm_gather_last_f16)
    bm_transformer_w4a16_paged_kv_desc p2 = p1;
    p2.seq_q = 4u;
    check_paged_llm_case(dev, q, &d1, 1, 1, &p2, 1, 0, 1, 4102u,
                         "paged.native.b4.sq4.last");
    // batch = 4, seq_q = 4, logits_last_only = 0 (all B*SQ rows!)
    check_paged_llm_case(dev, q, &d1, 1, 1, &p2, 0, 0, 1, 4103u,
                         "paged.native.b4.sq4.all");

    // I8 sym & affine, Q4 sym & affine (ng == 1 on D=64, gs=64)
    bm_transformer_w4a16_paged_kv_desc pi8s = p2;
    pi8s.kv_format = BM_SDPA_KV_I8;
    pi8s.kv_group_size = 64u;
    pi8s.kv_has_zeros = 0;
    check_paged_llm_case(dev, q, &d1, 1, 1, &pi8s, 1, 0, 0, 4104u,
                         "paged.i8.sym.b4.sq4");

    bm_transformer_w4a16_paged_kv_desc pi8a = pi8s;
    pi8a.kv_has_zeros = 1;
    check_paged_llm_case(dev, q, &d1, 1, 1, &pi8a, 0, 0, 0, 4105u,
                         "paged.i8.aff.b4.sq4.all");

    bm_transformer_w4a16_paged_kv_desc pq4s = p2;
    pq4s.kv_format = BM_SDPA_KV_Q4;
    pq4s.kv_group_size = 64u;
    pq4s.kv_has_zeros = 0;
    check_paged_llm_case(dev, q, &d1, 1, 1, &pq4s, 1, 0, 0, 4106u,
                         "paged.q4.sym.b4.sq4");

    bm_transformer_w4a16_paged_kv_desc pq4a = pq4s;
    pq4a.kv_has_zeros = 1;
    check_paged_llm_case(dev, q, &d1, 1, 1, &pq4a, 1, 1, 0, 4107u,
                         "paged.q4.aff.b4.sq4.po");

    // 2. batch = 8, D = 128, gs = 64 (ng = 2), V = 2051 (multi-block 2-stage
    //    GPU argmax across 8 rows!), FP16 embed + FP16 LM head, BS = 32
    bm_llm_w4a16_desc d2 = {
        .num_layers = 2u,
        .vocab_size = 2051u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 2u,
                .heads_kv = 1u,
                .head_dim = 128u,
                .group_size = 64u,
                .max_seq_len = 96u,
                .eps = 1e-6f,
                .rope_theta = 1000000.0f,
                .rope_layout = BM_ROPE_INTERLEAVED,
                .has_zeros = 0,
            },
        .embed_is_w4a16 = 0,
        .lm_head_has_zeros = 0,
        .lm_head_is_fp16 = 1,
    };
    bm_transformer_w4a16_paged_kv_desc p8 = {
        .batch = 8u,
        .seq_q = 1u,
        .max_seq_kv = 96u,
        .block_size = 32u,
        .num_blocks = 26u,
        .max_blocks_per_seq = 3u,
        .kv_format = BM_SDPA_KV_Q4,
        .kv_group_size = 64u,
        .kv_has_zeros = 1,
    };
    check_paged_llm_case(dev, q, &d2, 0, 0, &p8, 1, 0, 0, 4108u,
                         "paged.q4.b8.d128.v2051");

    // 3. Multi-row cross-block GPU argmax tie-breaking across batch = 4
    //    (V = 4099): craft per-row ties at distinct blocks so row b wins at
    //    expected lowest index {100, 1200, 2300, 300}.
    {
        bm_llm_w4a16_desc dt = d1;
        dt.num_layers = 1u;
        dt.vocab_size = 4099u;
        dt.embed_is_w4a16 = 0;
        dt.lm_head_has_zeros = 0;
        dt.lm_head_is_fp16 = 1;
        const uint32_t H = dt.layer.hidden_dim;
        const uint32_t V = dt.vocab_size;
        BMTestLLM *mt = make_test_llm(dev, &dt, 0, 0, 4199u);
        uint16_t *lmw = mt.lmHeadW.contents;
        memset(lmw, 0, (size_t)V * H * 2u);
        uint16_t *nfw = mt.normFinalW.contents;
        for (uint32_t j = 0u; j < H; j++) {
            nfw[j] = f32_to_f16(1.0f);
        }
        // Make rows 300 and 3500 identical positive vectors so every batch item
        // has an exact tie across distant argmax blocks (block 0 vs block 3)!
        for (uint32_t j = 0u; j < H; j++) {
            lmw[(size_t)300u * H + j] = f32_to_f16(0.5f);
            lmw[(size_t)3500u * H + j] = f32_to_f16(0.5f);
        }
        // Make embed rows positive so dot product with 0.5 is strictly positive
        uint16_t *ew = mt.embedW.contents;
        for (uint32_t t = 0u; t < 4u; t++) {
            for (uint32_t j = 0u; j < H; j++) {
                ew[(size_t)t * H + j] = f32_to_f16(0.6f + 0.05f * (float)t);
            }
        }
        bm_transformer_w4a16_weights lwt[1];
        void *kt[1], *vt[1];
        bm_llm_w4a16_weights wt;
        bm_llm_w4a16_kv_cache kvt;
        fill_llm_handles(mt, lwt, kt, vt, &wt, &kvt);

        bm_transformer_w4a16_paged_kv_desc pt = p1;
        pt.batch = 4u;
        pt.seq_q = 1u;
        BMTestLLMPagedKV *pkvt = make_llm_paged_kv(dev, &dt, &pt, 0);
        fill_shuffled_pages(pkvt.blockTables.contents, 4u, pt.max_blocks_per_seq,
                            pt.num_blocks, 4198u);
        for (uint32_t b = 0u; b < 4u; b++) {
            ((uint32_t *)pkvt.seqLens.contents)[b] = 1u;
        }
        void *pkc[1], *pvc[1];
        bm_llm_w4a16_paged_kv_cache pkvh;
        fill_llm_paged_handles(pkvt, 1u, pkc, pvc, NULL, NULL, NULL, NULL, &pkvh);

        bm_llm_w4a16 *llmt = NULL;
        CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &dt,
                                  &llmt, NULL, 0u) == BM_OK);
        uint32_t toks4[4] = {0u, 1u, 2u, 3u};
        id<MTLBuffer> lgt =
            [dev newBufferWithLength:(size_t)4u * V * 2u
                             options:MTLResourceStorageModeShared];
        uint32_t args4[4] = {9999u, 9999u, 9999u, 9999u};
        CHECK(bm_llm_w4a16_paged_forward(llmt, &wt, &pkvh, toks4, &pt, 1,
                                         (__bridge void *)lgt, args4,
                                         NULL) == BM_OK);
        for (uint32_t b = 0u; b < 4u; b++) {
            const uint16_t *row = (const uint16_t *)lgt.contents + (size_t)b * V;
            float v300 = f16_to_f32(row[300u]);
            float v3500 = f16_to_f32(row[3500u]);
            if (v300 > 0.0f) {
                CHECK(v300 == v3500 && args4[b] == 300u);
            } else {
                CHECK(args4[b] == exact_cpu_argmax_f16(row, V));
            }
        }
        bm_llm_w4a16_free(llmt);
    }
}

// ---------------------------------------------------------------------------
// Hardware test 8: 3-layer batch=4 heterogeneous paged MPSGraph parity
// ---------------------------------------------------------------------------

static void check_paged_llm_mpsgraph_case(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q,
                                          bm_sdpa_kv_format fmt,
                                          uint32_t kv_gs, int kv_hz,
                                          const char *label)
{
    const uint32_t B = 4u, BS = 16u, mbps = 4u, max_seq = 64u;
    const uint32_t seq_lens[4] = {5u, 19u, 32u, 47u};
    const uint32_t num_blocks = B * mbps + 2u;
    const uint32_t padded_S = mbps * BS;

    bm_llm_w4a16_desc d = {
        .num_layers = 3u,
        .vocab_size = 512u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .group_size = 64u,
                .max_seq_len = max_seq,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .has_zeros = 1,
            },
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    bm_transformer_w4a16_paged_kv_desc p = {
        .batch = B,
        .seq_q = 1u,
        .max_seq_kv = max_seq,
        .block_size = BS,
        .num_blocks = num_blocks,
        .max_blocks_per_seq = mbps,
        .kv_format = fmt,
        .kv_group_size = kv_gs,
        .kv_has_zeros = kv_hz,
    };
    const uint32_t L = d.num_layers, V = d.vocab_size, H = d.layer.hidden_dim;
    const uint32_t inter = d.layer.intermediate_dim;
    const uint32_t Hq = d.layer.heads_q, Hkv = d.layer.heads_kv;
    const uint32_t D = d.layer.head_dim, gs = d.layer.group_size;
    const uint32_t n_qkv = H + 2u * Hkv * D, n_gu = 2u * inter;

    BMTestLLM *m = make_test_llm(dev, &d, 1, 1, 4500u + (uint32_t)fmt * 19u);
    bm_transformer_w4a16_weights lw[3];
    void *ck[3], *cv[3];
    bm_llm_w4a16_weights w;
    bm_llm_w4a16_kv_cache ckv;
    fill_llm_handles(m, lw, ck, cv, &w, &ckv);

    // Prepare identical pre-append paged pools for ours and MPSGraph
    BMTestLLMPagedKV *pkv_ours = make_llm_paged_kv(dev, &d, &p, 0);
    BMTestLLMPagedKV *pkv_mps = make_llm_paged_kv(dev, &d, &p, 0);
    fill_shuffled_pages(pkv_ours.blockTables.contents, B, mbps, num_blocks,
                        4510u + (uint32_t)fmt);
    memcpy(pkv_mps.blockTables.contents, pkv_ours.blockTables.contents,
           pkv_ours.plan.block_table_bytes);
    memcpy(pkv_ours.seqLens.contents, seq_lens, sizeof seq_lens);
    memcpy(pkv_mps.seqLens.contents, seq_lens, sizeof seq_lens);
    init_paged_kv_random(pkv_ours, &d, &p, 4520u + (uint32_t)fmt);
    for (uint32_t l = 0u; l < L; l++) {
        memcpy(pkv_mps.kCaches[l].contents, pkv_ours.kCaches[l].contents,
               pkv_ours.plan.k_cache_bytes);
        memcpy(pkv_mps.vCaches[l].contents, pkv_ours.vCaches[l].contents,
               pkv_ours.plan.v_cache_bytes);
        if (pkv_ours.kScales) {
            memcpy(pkv_mps.kScales[l].contents, pkv_ours.kScales[l].contents,
                   pkv_ours.plan.k_scale_bytes);
            memcpy(pkv_mps.vScales[l].contents, pkv_ours.vScales[l].contents,
                   pkv_ours.plan.v_scale_bytes);
        }
        if (pkv_ours.kZeros) {
            memcpy(pkv_mps.kZeros[l].contents, pkv_ours.kZeros[l].contents,
                   pkv_ours.plan.k_zero_bytes);
            memcpy(pkv_mps.vZeros[l].contents, pkv_ours.vZeros[l].contents,
                   pkv_ours.plan.v_zero_bytes);
        }
    }

    uint32_t toks[4] = {13u, 127u, 333u, 511u};
    void *pkc[3], *pvc[3], *pks[3], *pvs[3], *pkz[3], *pvz[3];
    bm_llm_w4a16_paged_kv_cache pkvh;
    fill_llm_paged_handles(pkv_ours, L, pkc, pvc, pks, pvs, pkz, pvz, &pkvh);

    bm_llm_w4a16 *llm = NULL;
    CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                              &llm, NULL, 0u) == BM_OK);
    CHECK(bm_llm_w4a16_paged_prepare(llm, &p, NULL, 0u) == BM_OK);

    // Run via caller-owned command buffer using paged_forward_encode!
    id<MTLBuffer> tok_buf =
        [dev newBufferWithLength:(size_t)B * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
    memcpy(tok_buf.contents, toks, sizeof toks);
    id<MTLBuffer> ours_lg =
        [dev newBufferWithLength:(size_t)B * V * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> ours_arg =
        [dev newBufferWithLength:(size_t)B * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_llm_w4a16_paged_forward_encode(
                  llm, (__bridge void *)cb, &w, &pkvh, (__bridge void *)tok_buf,
                  &p, 1, (__bridge void *)ours_lg,
                  (__bridge void *)ours_arg) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }

    // Build 3-layer Apple MPSGraph paged + dequantizeTensor + masked SDPA!
    id<MTLBuffer> tok_i32 =
        [dev newBufferWithLength:(size_t)B * sizeof(int32_t)
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bt_i32 =
        [dev newBufferWithLength:(size_t)B * mbps * sizeof(int32_t)
                         options:MTLResourceStorageModeShared];
    for (uint32_t b = 0u; b < B; b++) {
        ((int32_t *)tok_i32.contents)[b] = (int32_t)toks[b];
        for (uint32_t k = 0u; k < mbps; k++) {
            ((int32_t *)bt_i32.contents)[(size_t)b * mbps + k] =
                (int32_t)((const uint32_t *)pkv_mps.blockTables.contents)
                    [(size_t)b * mbps + k];
        }
    }
    // Per-sequence RoPE cos/sin [B, 1, 1, D/2]
    id<MTLBuffer> cos16 =
        [dev newBufferWithLength:(size_t)B * (D / 2u) * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> sin16 =
        [dev newBufferWithLength:(size_t)B * (D / 2u) * 2u
                         options:MTLResourceStorageModeShared];
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t pos = seq_lens[b] - 1u;
        for (uint32_t j = 0u; j < D / 2u; j++) {
            double invf = pow((double)d.layer.rope_theta, -2.0 * (double)j / D);
            double ang = (double)pos * invf;
            ((uint16_t *)cos16.contents)[(size_t)b * (D / 2u) + j] =
                f32_to_f16((float)cos(ang));
            ((uint16_t *)sin16.contents)[(size_t)b * (D / 2u) + j] =
                f32_to_f16((float)sin(ang));
        }
    }
    // Additive mask [B, 1, 1, padded_S + 1]:
    //   0 for j < seq_lens[b] - 1, -65504 for [seq_lens[b] - 1, padded_S),
    //   0 for j == padded_S (live appended token).
    const uint32_t total_S = padded_S + 1u;
    id<MTLBuffer> mask16 =
        [dev newBufferWithLength:(size_t)B * total_S * 2u
                         options:MTLResourceStorageModeShared];
    for (uint32_t b = 0u; b < B; b++) {
        uint16_t *mr = (uint16_t *)mask16.contents + (size_t)b * total_S;
        for (uint32_t j = 0u; j < padded_S; j++) {
            mr[j] = (j < seq_lens[b] - 1u) ? f32_to_f16(0.0f)
                                           : f32_to_f16(-65504.0f);
        }
        mr[padded_S] = f32_to_f16(0.0f);
    }

    MPSGraph *g = [MPSGraph new];
    NSMutableDictionary *feeds = [NSMutableDictionary dictionary];
    void (^add_feed)(MPSGraphTensor *, id<MTLBuffer>, NSArray<NSNumber *> *,
                     MPSDataType) =
        ^(MPSGraphTensor *t, id<MTLBuffer> buf, NSArray<NSNumber *> *sh,
          MPSDataType dt) {
          feeds[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf
                                                             shape:sh
                                                          dataType:dt];
        };

    MPSGraphTensor *ttok = [g placeholderWithShape:@[ @(B) ]
                                          dataType:MPSDataTypeInt32
                                              name:@"tok"];
    add_feed(ttok, tok_i32, @[ @(B) ], MPSDataTypeInt32);
    MPSGraphTensor *tbt = [g placeholderWithShape:@[ @(B), @(mbps) ]
                                         dataType:MPSDataTypeInt32
                                             name:@"bt"];
    add_feed(tbt, bt_i32, @[ @(B), @(mbps) ], MPSDataTypeInt32);
    MPSGraphTensor *tcos = [g placeholderWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"cos"];
    MPSGraphTensor *tsin = [g placeholderWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"sin"];
    add_feed(tcos, cos16, @[ @(B), @1, @1, @(D / 2u) ], MPSDataTypeFloat16);
    add_feed(tsin, sin16, @[ @(B), @1, @1, @(D / 2u) ], MPSDataTypeFloat16);
    MPSGraphTensor *tmask = [g placeholderWithShape:@[ @(B), @1, @1, @(total_S) ]
                                           dataType:MPSDataTypeFloat16
                                               name:@"mask"];
    add_feed(tmask, mask16, @[ @(B), @1, @1, @(total_S) ], MPSDataTypeFloat16);

    // Tied W4A16 embedding
    MPSGraphTensor *tew = [g placeholderWithShape:@[ @(V), @(H) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"ew"];
    MPSGraphTensor *tes = [g placeholderWithShape:@[ @(V), @(H / gs) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"es"];
    MPSGraphTensor *tez = [g placeholderWithShape:@[ @(V), @(H / gs) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"ez"];
    add_feed(tew, m.embedW, @[ @(V), @(H) ], MPSDataTypeUInt4);
    add_feed(tes, m.embedS, @[ @(V), @(H / gs) ], MPSDataTypeFloat16);
    add_feed(tez, m.embedZ, @[ @(V), @(H / gs) ], MPSDataTypeUInt4);
    MPSGraphTensor *emb_deq = [g dequantizeTensor:tew
                                      scaleTensor:tes
                                  zeroPointTensor:tez
                                         dataType:MPSDataTypeFloat16
                                             name:nil];
    MPSGraphTensor *cur = [g gatherWithUpdatesTensor:emb_deq
                                       indicesTensor:ttok
                                                axis:0
                                     batchDimensions:0
                                                name:nil];

    NSArray<NSNumber *> *kv_sh = @[ @(num_blocks), @(Hkv), @(BS), @(D) ];
    const uint32_t ng_kv = (fmt == BM_SDPA_KV_NATIVE) ? 0u : (D / kv_gs);
    NSArray<NSNumber *> *sc_sh = @[ @(num_blocks), @(Hkv), @(BS), @(ng_kv) ];
    MPSDataType qdt = (fmt == BM_SDPA_KV_Q4)
                          ? MPSDataTypeUInt4
                          : (kv_hz ? MPSDataTypeUInt8 : MPSDataTypeInt8);

    for (uint32_t l = 0u; l < L; l++) {
        BMTestLayerW *bl = m.layers[l];
        NSString *pL = [NSString stringWithFormat:@"l%u_", l];
        MPSGraphTensor *tn1 =
            [g placeholderWithShape:@[ @1, @(H) ]
                           dataType:MPSDataTypeFloat16
                               name:[pL stringByAppendingString:@"n1"]];
        MPSGraphTensor *tn2 =
            [g placeholderWithShape:@[ @1, @(H) ]
                           dataType:MPSDataTypeFloat16
                               name:[pL stringByAppendingString:@"n2"]];
        add_feed(tn1, bl.normAttnW, @[ @1, @(H) ], MPSDataTypeFloat16);
        add_feed(tn2, bl.normFfnW, @[ @1, @(H) ], MPSDataTypeFloat16);

        MPSGraphTensor *twqkv =
            [g placeholderWithShape:@[ @(n_qkv), @(H) ]
                           dataType:MPSDataTypeUInt4
                               name:[pL stringByAppendingString:@"wqkv"]];
        MPSGraphTensor *tsqkv =
            [g placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                           dataType:MPSDataTypeFloat16
                               name:[pL stringByAppendingString:@"sqkv"]];
        MPSGraphTensor *tzqkv =
            [g placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                           dataType:MPSDataTypeUInt4
                               name:[pL stringByAppendingString:@"zqkv"]];
        add_feed(twqkv, bl.qkvW, @[ @(n_qkv), @(H) ], MPSDataTypeUInt4);
        add_feed(tsqkv, bl.qkvS, @[ @(n_qkv), @(H / gs) ], MPSDataTypeFloat16);
        add_feed(tzqkv, bl.qkvZ, @[ @(n_qkv), @(H / gs) ], MPSDataTypeUInt4);

        MPSGraphTensor *two =
            [g placeholderWithShape:@[ @(H), @(H) ]
                           dataType:MPSDataTypeUInt4
                               name:[pL stringByAppendingString:@"wo"]];
        MPSGraphTensor *tso =
            [g placeholderWithShape:@[ @(H), @(H / gs) ]
                           dataType:MPSDataTypeFloat16
                               name:[pL stringByAppendingString:@"so"]];
        MPSGraphTensor *tzo =
            [g placeholderWithShape:@[ @(H), @(H / gs) ]
                           dataType:MPSDataTypeUInt4
                               name:[pL stringByAppendingString:@"zo"]];
        add_feed(two, bl.oW, @[ @(H), @(H) ], MPSDataTypeUInt4);
        add_feed(tso, bl.oS, @[ @(H), @(H / gs) ], MPSDataTypeFloat16);
        add_feed(tzo, bl.oZ, @[ @(H), @(H / gs) ], MPSDataTypeUInt4);

        MPSGraphTensor *twgu =
            [g placeholderWithShape:@[ @(n_gu), @(H) ]
                           dataType:MPSDataTypeUInt4
                               name:[pL stringByAppendingString:@"wgu"]];
        MPSGraphTensor *tsgu =
            [g placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                           dataType:MPSDataTypeFloat16
                               name:[pL stringByAppendingString:@"sgu"]];
        MPSGraphTensor *tzgu =
            [g placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                           dataType:MPSDataTypeUInt4
                               name:[pL stringByAppendingString:@"zgu"]];
        add_feed(twgu, bl.guW, @[ @(n_gu), @(H) ], MPSDataTypeUInt4);
        add_feed(tsgu, bl.guS, @[ @(n_gu), @(H / gs) ], MPSDataTypeFloat16);
        add_feed(tzgu, bl.guZ, @[ @(n_gu), @(H / gs) ], MPSDataTypeUInt4);

        MPSGraphTensor *twd =
            [g placeholderWithShape:@[ @(H), @(inter) ]
                           dataType:MPSDataTypeUInt4
                               name:[pL stringByAppendingString:@"wd"]];
        MPSGraphTensor *tsd =
            [g placeholderWithShape:@[ @(H), @(inter / gs) ]
                           dataType:MPSDataTypeFloat16
                               name:[pL stringByAppendingString:@"sd"]];
        MPSGraphTensor *tzd =
            [g placeholderWithShape:@[ @(H), @(inter / gs) ]
                           dataType:MPSDataTypeUInt4
                               name:[pL stringByAppendingString:@"zd"]];
        add_feed(twd, bl.dnW, @[ @(H), @(inter) ], MPSDataTypeUInt4);
        add_feed(tsd, bl.dnS, @[ @(H), @(inter / gs) ], MPSDataTypeFloat16);
        add_feed(tzd, bl.dnZ, @[ @(H), @(inter / gs) ], MPSDataTypeUInt4);

        MPSGraphTensor *xf =
            [g castTensor:cur toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *h1 = [g
            castTensor:mps_rmsnorm(
                           g, xf,
                           [g castTensor:tn1 toType:MPSDataTypeFloat32 name:nil],
                           d.layer.eps)
                toType:MPSDataTypeFloat16
                  name:nil];
        MPSGraphTensor *qkv = mps_w4_proj(g, h1, twqkv, tsqkv, tzqkv);
        MPSGraphTensor *q4 = [g
            reshapeTensor:[g sliceTensor:qkv dimension:1 start:0 length:H name:nil]
                withShape:@[ @(B), @(Hq), @1, @(D) ]
                     name:nil];
        MPSGraphTensor *k4 = [g
            reshapeTensor:[g sliceTensor:qkv
                               dimension:1
                                   start:H
                                  length:Hkv * D
                                    name:nil]
                withShape:@[ @(B), @(Hkv), @1, @(D) ]
                     name:nil];
        MPSGraphTensor *v4 = [g
            reshapeTensor:[g sliceTensor:qkv
                               dimension:1
                                   start:H + Hkv * D
                                  length:Hkv * D
                                    name:nil]
                withShape:@[ @(B), @(Hkv), @1, @(D) ]
                     name:nil];
        MPSGraphTensor *qr = mps_rope_half(g, q4, tcos, tsin, D / 2u);
        MPSGraphTensor *kr = mps_rope_half(g, k4, tcos, tsin, D / 2u);

        // Dequantize (if quantized) then gather paged history
        MPSGraphTensor *tk_f16 = nil, *tv_f16 = nil;
        if (fmt == BM_SDPA_KV_NATIVE) {
            tk_f16 = [g placeholderWithShape:kv_sh
                                    dataType:MPSDataTypeFloat16
                                        name:[pL stringByAppendingString:@"kc"]];
            tv_f16 = [g placeholderWithShape:kv_sh
                                    dataType:MPSDataTypeFloat16
                                        name:[pL stringByAppendingString:@"vc"]];
            add_feed(tk_f16, pkv_mps.kCaches[l], kv_sh, MPSDataTypeFloat16);
            add_feed(tv_f16, pkv_mps.vCaches[l], kv_sh, MPSDataTypeFloat16);
        } else {
            MPSGraphTensor *tkq =
                [g placeholderWithShape:kv_sh
                               dataType:qdt
                                   name:[pL stringByAppendingString:@"kq"]];
            MPSGraphTensor *tvq =
                [g placeholderWithShape:kv_sh
                               dataType:qdt
                                   name:[pL stringByAppendingString:@"vq"]];
            MPSGraphTensor *tks =
                [g placeholderWithShape:sc_sh
                               dataType:MPSDataTypeFloat16
                                   name:[pL stringByAppendingString:@"ks"]];
            MPSGraphTensor *tvs =
                [g placeholderWithShape:sc_sh
                               dataType:MPSDataTypeFloat16
                                   name:[pL stringByAppendingString:@"vs"]];
            add_feed(tkq, pkv_mps.kCaches[l], kv_sh, qdt);
            add_feed(tvq, pkv_mps.vCaches[l], kv_sh, qdt);
            add_feed(tks, pkv_mps.kScales[l], sc_sh, MPSDataTypeFloat16);
            add_feed(tvs, pkv_mps.vScales[l], sc_sh, MPSDataTypeFloat16);
            if (kv_hz) {
                MPSGraphTensor *tkz =
                    [g placeholderWithShape:sc_sh
                                   dataType:qdt
                                       name:[pL stringByAppendingString:@"kz"]];
                MPSGraphTensor *tvz =
                    [g placeholderWithShape:sc_sh
                                   dataType:qdt
                                       name:[pL stringByAppendingString:@"vz"]];
                add_feed(tkz, pkv_mps.kZeros[l], sc_sh, qdt);
                add_feed(tvz, pkv_mps.vZeros[l], sc_sh, qdt);
                tk_f16 = [g dequantizeTensor:tkq
                                 scaleTensor:tks
                             zeroPointTensor:tkz
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
                tv_f16 = [g dequantizeTensor:tvq
                                 scaleTensor:tvs
                             zeroPointTensor:tvz
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
            } else {
                tk_f16 = [g dequantizeTensor:tkq
                                 scaleTensor:tks
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
                tv_f16 = [g dequantizeTensor:tvq
                                 scaleTensor:tvs
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
            }
        }

        MPSGraphTensor *kg = [g gatherWithUpdatesTensor:tk_f16
                                          indicesTensor:tbt
                                                   axis:0
                                        batchDimensions:0
                                                   name:nil];
        MPSGraphTensor *vg = [g gatherWithUpdatesTensor:tv_f16
                                          indicesTensor:tbt
                                                   axis:0
                                        batchDimensions:0
                                                   name:nil];
        MPSGraphTensor *kh = [g
            reshapeTensor:[g transposeTensor:kg
                                   dimension:1
                               withDimension:2
                                        name:nil]
                withShape:@[ @(B), @(Hkv), @(padded_S), @(D) ]
                     name:nil];
        MPSGraphTensor *vh = [g
            reshapeTensor:[g transposeTensor:vg
                                   dimension:1
                               withDimension:2
                                        name:nil]
                withShape:@[ @(B), @(Hkv), @(padded_S), @(D) ]
                     name:nil];
        MPSGraphTensor *k_all = [g concatTensors:@[ kh, kr ] dimension:2 name:nil];
        MPSGraphTensor *v_all = [g concatTensors:@[ vh, v4 ] dimension:2 name:nil];

        MPSGraphTensor *att4 =
            [g scaledDotProductAttentionWithQueryTensor:qr
                                              keyTensor:k_all
                                            valueTensor:v_all
                                             maskTensor:tmask
                                                  scale:1.0f / sqrtf((float)D)
                                                   name:nil];
        MPSGraphTensor *att_f =
            [g reshapeTensor:att4 withShape:@[ @(B), @(H) ] name:nil];
        MPSGraphTensor *o_out = mps_w4_proj(g, att_f, two, tso, tzo);
        MPSGraphTensor *res_f = [g
            additionWithPrimaryTensor:xf
                      secondaryTensor:[g castTensor:o_out
                                             toType:MPSDataTypeFloat32
                                               name:nil]
                                 name:nil];
        MPSGraphTensor *h2 = [g
            castTensor:mps_rmsnorm(
                           g, res_f,
                           [g castTensor:tn2 toType:MPSDataTypeFloat32 name:nil],
                           d.layer.eps)
                toType:MPSDataTypeFloat16
                  name:nil];
        MPSGraphTensor *gu = mps_w4_proj(g, h2, twgu, tsgu, tzgu);
        MPSGraphTensor *gf =
            [g castTensor:[g sliceTensor:gu
                               dimension:1
                                   start:0
                                  length:inter
                                    name:nil]
                   toType:MPSDataTypeFloat32
                     name:nil];
        MPSGraphTensor *uf =
            [g castTensor:[g sliceTensor:gu
                               dimension:1
                                   start:inter
                                  length:inter
                                    name:nil]
                   toType:MPSDataTypeFloat32
                     name:nil];
        MPSGraphTensor *silu = [g
            multiplicationWithPrimaryTensor:gf
                            secondaryTensor:[g sigmoidWithTensor:gf name:nil]
                                       name:nil];
        MPSGraphTensor *ffn = [g
            castTensor:[g multiplicationWithPrimaryTensor:silu
                                          secondaryTensor:uf
                                                     name:nil]
                toType:MPSDataTypeFloat16
                  name:nil];
        MPSGraphTensor *dn = mps_w4_proj(g, ffn, twd, tsd, tzd);
        cur = [g
            castTensor:[g additionWithPrimaryTensor:res_f
                                    secondaryTensor:[g castTensor:dn
                                                           toType:MPSDataTypeFloat32
                                                             name:nil]
                                               name:nil]
                toType:MPSDataTypeFloat16
                  name:nil];
    }

    MPSGraphTensor *tnf = [g placeholderWithShape:@[ @1, @(H) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"nf"];
    add_feed(tnf, m.normFinalW, @[ @1, @(H) ], MPSDataTypeFloat16);
    MPSGraphTensor *h_norm = [g
        castTensor:mps_rmsnorm(
                       g, [g castTensor:cur toType:MPSDataTypeFloat32 name:nil],
                       [g castTensor:tnf toType:MPSDataTypeFloat32 name:nil],
                       d.layer.eps)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *wt =
        [g transposeTensor:emb_deq dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *t_logits = [g matrixMultiplicationWithPrimaryTensor:h_norm
                                                        secondaryTensor:wt
                                                                   name:nil];
    MPSGraphTensor *t_arg =
        [g reductionArgMaximumWithTensor:t_logits axis:-1 name:nil];

    id<MTLBuffer> mps_lg =
        [dev newBufferWithLength:(size_t)B * V * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> mps_arg =
        [dev newBufferWithLength:(size_t)B * sizeof(int32_t)
                         options:MTLResourceStorageModeShared];
    MPSGraphTensorData *d_lg =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:mps_lg
                                                shape:@[ @(B), @(V) ]
                                             dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *d_ag =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:mps_arg
                                                shape:@[ @(B), @1 ]
                                             dataType:MPSDataTypeInt32];
    id<MTLCommandBuffer> raw = [q commandBuffer];
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
    [g encodeToCommandBuffer:mcb
                       feeds:feeds
            targetOperations:nil
           resultsDictionary:@{t_logits : d_lg, t_arg : d_ag}
         executionDescriptor:nil];
    [mcb commit];
    [mcb waitUntilCompleted];
    CHECK(mcb.status == MTLCommandBufferStatusCompleted);

    // Native FP16 and I8 match tightly; Q4 quantizes the single live appended
    // token as well (contributing a tiny 1/seq_len delta vs MPSGraph FP16 live).
    double tol = (fmt == BM_SDPA_KV_Q4) ? 5e-2 : 1.5e-2;
    check_f16_vs_f16(ours_lg.contents, mps_lg.contents, (size_t)B * V, tol, tol,
                     label);
    const uint32_t *oa = ours_arg.contents;
    const int32_t *ma = mps_arg.contents;
    for (uint32_t b = 0u; b < B; b++) {
        CHECK(oa[b] ==
              exact_cpu_argmax_f16((const uint16_t *)ours_lg.contents +
                                       (size_t)b * V,
                                   V));
        CHECK((uint32_t)ma[b] ==
              exact_cpu_argmax_f16((const uint16_t *)mps_lg.contents +
                                       (size_t)b * V,
                                   V));
    }

    bm_llm_w4a16_free(llm);
}

static void test_paged_llm_mpsgraph_parity(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    check_paged_llm_mpsgraph_case(dev, q, BM_SDPA_KV_NATIVE, 0u, 0,
                                  "mps.paged.3L.b4.native");
    check_paged_llm_mpsgraph_case(dev, q, BM_SDPA_KV_I8, 64u, 1,
                                  "mps.paged.3L.b4.i8");
    check_paged_llm_mpsgraph_case(dev, q, BM_SDPA_KV_Q4, 64u, 1,
                                  "mps.paged.3L.b4.q4");
}

// ---------------------------------------------------------------------------
// Hardware test 9: Multi-step continuous-batching generation (4 staggered seqs)
// & interleaved contiguous <-> paged handle reuse
// ---------------------------------------------------------------------------

static void test_paged_llm_continuous_batching_gen(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    const uint32_t B = 4u, steps = 8u, BS = 32u, max_seq = 288u;
    const uint32_t mbps = max_seq / BS; // 9
    const uint32_t start_lens[4] = {17u, 65u, 129u, 256u};
    const uint32_t init_toks[4] = {7u, 53u, 199u, 311u};

    bm_llm_w4a16_desc d = {
        .num_layers = 2u,
        .vocab_size = 384u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .group_size = 64u,
                .max_seq_len = max_seq,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .has_zeros = 1,
            },
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    const uint32_t L = d.num_layers, V = d.vocab_size;
    const uint32_t Hkv = d.layer.heads_kv, D = d.layer.head_dim;

    BMTestLLM *m = make_test_llm(dev, &d, 1, 1, 5100u);
    bm_transformer_w4a16_weights lw[2];
    void *ck[2], *cv[2];
    bm_llm_w4a16_weights w;
    bm_llm_w4a16_kv_cache ckv;
    fill_llm_handles(m, lw, ck, cv, &w, &ckv);

    bm_llm_w4a16 *llm = NULL;
    CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                              &llm, NULL, 0u) == BM_OK);

    struct {
        bm_sdpa_kv_format fmt;
        uint32_t gs;
        int hz;
        const char *tag;
    } modes[3] = {
        {BM_SDPA_KV_NATIVE, 0u, 0, "cbgen.native"},
        {BM_SDPA_KV_I8, 64u, 1, "cbgen.i8"},
        {BM_SDPA_KV_Q4, 64u, 1, "cbgen.q4"},
    };

    for (int mi = 0; mi < 3; mi++) {
        const uint32_t num_blocks = B * mbps + 4u;
        bm_transformer_w4a16_paged_kv_desc pB = {
            .batch = B,
            .seq_q = 1u,
            .max_seq_kv = max_seq,
            .block_size = BS,
            .num_blocks = num_blocks,
            .max_blocks_per_seq = mbps,
            .kv_format = modes[mi].fmt,
            .kv_group_size = modes[mi].gs,
            .kv_has_zeros = modes[mi].hz,
        };
        bm_transformer_w4a16_paged_kv_desc p1 = pB;
        p1.batch = 1u;

        BMTestLLMPagedKV *kvB = make_llm_paged_kv(dev, &d, &pB, 0);
        BMTestLLMPagedKV *kv1 = make_llm_paged_kv(dev, &d, &p1, 0);
        fill_shuffled_pages(kvB.blockTables.contents, B, mbps, num_blocks,
                            5200u + (uint32_t)mi);
        init_paged_kv_random(kvB, &d, &pB, 5300u + (uint32_t)mi);

        // Save initial pool bytes so single-stream runs start from exact same
        // pre-populated KV history for each sequence b!
        uint8_t *init_k[2], *init_v[2];
        uint8_t *init_ks[2] = {NULL}, *init_vs[2] = {NULL};
        uint8_t *init_kz[2] = {NULL}, *init_vz[2] = {NULL};
        for (uint32_t l = 0u; l < L; l++) {
            init_k[l] = malloc(kvB.plan.k_cache_bytes);
            init_v[l] = malloc(kvB.plan.v_cache_bytes);
            memcpy(init_k[l], kvB.kCaches[l].contents, kvB.plan.k_cache_bytes);
            memcpy(init_v[l], kvB.vCaches[l].contents, kvB.plan.v_cache_bytes);
            if (kvB.kScales) {
                init_ks[l] = malloc(kvB.plan.k_scale_bytes);
                init_vs[l] = malloc(kvB.plan.v_scale_bytes);
                memcpy(init_ks[l], kvB.kScales[l].contents,
                       kvB.plan.k_scale_bytes);
                memcpy(init_vs[l], kvB.vScales[l].contents,
                       kvB.plan.v_scale_bytes);
            }
            if (kvB.kZeros) {
                init_kz[l] = malloc(kvB.plan.k_zero_bytes);
                init_vz[l] = malloc(kvB.plan.v_zero_bytes);
                memcpy(init_kz[l], kvB.kZeros[l].contents,
                       kvB.plan.k_zero_bytes);
                memcpy(init_vz[l], kvB.vZeros[l].contents,
                       kvB.plan.v_zero_bytes);
            }
        }

        // Run 8 batched steps reading back ONLY 4 * B bytes (logits_buf == NULL)
        // on steps 0..6, and full logits on step 7!
        void *pkc[2], *pvc[2], *pks[2], *pvs[2], *pkz[2], *pvz[2];
        bm_llm_w4a16_paged_kv_cache kvB_h;
        fill_llm_paged_handles(kvB, L, pkc, pvc, pks, pvs, pkz, pvz, &kvB_h);
        CHECK(bm_llm_w4a16_paged_prepare(llm, &pB, NULL, 0u) == BM_OK);

        uint32_t cur_toks[4];
        memcpy(cur_toks, init_toks, sizeof cur_toks);
        uint32_t batch_gen[4][8];
        id<MTLBuffer> lgB =
            [dev newBufferWithLength:(size_t)B * V * 2u
                             options:MTLResourceStorageModeShared];
        for (uint32_t st = 0u; st < steps; st++) {
            for (uint32_t b = 0u; b < B; b++) {
                ((uint32_t *)kvB.seqLens.contents)[b] = start_lens[b] + st + 1u;
            }
            uint32_t next_toks[4] = {0};
            void *lg_ptr = (st == steps - 1u) ? (__bridge void *)lgB : NULL;
            CHECK(bm_llm_w4a16_paged_forward(llm, &w, &kvB_h, cur_toks, &pB, 1,
                                             lg_ptr, next_toks,
                                             NULL) == BM_OK);
            for (uint32_t b = 0u; b < B; b++) {
                batch_gen[b][st] = next_toks[b];
                cur_toks[b] = next_toks[b];
            }
        }

        // Now run each sequence b individually (batch = 1 paged, AND contiguous
        // on NATIVE!) and verify every single generated token matches!
        void *p1kc[2], *p1vc[2], *p1ks[2], *p1vs[2], *p1kz[2], *p1vz[2];
        bm_llm_w4a16_paged_kv_cache kv1_h;
        fill_llm_paged_handles(kv1, L, p1kc, p1vc, p1ks, p1vs, p1kz, p1vz,
                               &kv1_h);
        id<MTLBuffer> lg1 =
            [dev newBufferWithLength:(size_t)V * 2u
                             options:MTLResourceStorageModeShared];

        for (uint32_t b = 0u; b < B; b++) {
            // Restore initial pools and b's page table row
            for (uint32_t l = 0u; l < L; l++) {
                memcpy(kv1.kCaches[l].contents, init_k[l],
                       kvB.plan.k_cache_bytes);
                memcpy(kv1.vCaches[l].contents, init_v[l],
                       kvB.plan.v_cache_bytes);
                if (kv1.kScales) {
                    memcpy(kv1.kScales[l].contents, init_ks[l],
                           kvB.plan.k_scale_bytes);
                    memcpy(kv1.vScales[l].contents, init_vs[l],
                           kvB.plan.v_scale_bytes);
                }
                if (kv1.kZeros) {
                    memcpy(kv1.kZeros[l].contents, init_kz[l],
                           kvB.plan.k_zero_bytes);
                    memcpy(kv1.vZeros[l].contents, init_vz[l],
                           kvB.plan.v_zero_bytes);
                }
            }
            const uint32_t *bt_row =
                (const uint32_t *)kvB.blockTables.contents + (size_t)b * mbps;
            memcpy(kv1.blockTables.contents, bt_row,
                   (size_t)mbps * sizeof(uint32_t));

            uint32_t tok = init_toks[b];
            for (uint32_t st = 0u; st < steps; st++) {
                ((uint32_t *)kv1.seqLens.contents)[0] = start_lens[b] + st + 1u;
                uint32_t nxt = UINT32_MAX;
                void *lp = (st == steps - 1u) ? (__bridge void *)lg1 : NULL;
                CHECK(bm_llm_w4a16_paged_forward(llm, &w, &kv1_h, &tok, &p1, 1,
                                                 lp, &nxt, NULL) == BM_OK);
                CHECK(nxt == batch_gen[b][st]);
                tok = nxt;
            }
            check_f16_vs_f16((const uint16_t *)lgB.contents + (size_t)b * V,
                             lg1.contents, V, 2e-3, 2e-3, modes[mi].tag);

            // On NATIVE, ALSO compare against contiguous bm_llm_w4a16_forward
            // on the SAME llm handle (proving zero state corruption when
            // interleaving contiguous <-> paged calls!)
            if (modes[mi].fmt == BM_SDPA_KV_NATIVE) {
                for (uint32_t l = 0u; l < L; l++) {
                    memset(m.kCaches[l].contents, 0, m.kCaches[l].length);
                    memset(m.vCaches[l].contents, 0, m.vCaches[l].length);
                    const uint16_t *pk_src = (const uint16_t *)init_k[l];
                    const uint16_t *pv_src = (const uint16_t *)init_v[l];
                    for (uint32_t j = 0u; j < start_lens[b]; j++) {
                        uint32_t pb = bt_row[j / BS];
                        uint32_t off = j % BS;
                        for (uint32_t h = 0u; h < Hkv; h++) {
                            memcpy((uint16_t *)m.kCaches[l].contents +
                                       ((size_t)h * max_seq + j) * D,
                                   pk_src +
                                       (((size_t)pb * Hkv + h) * BS + off) * D,
                                   (size_t)D * 2u);
                            memcpy((uint16_t *)m.vCaches[l].contents +
                                       ((size_t)h * max_seq + j) * D,
                                   pv_src +
                                       (((size_t)pb * Hkv + h) * BS + off) * D,
                                   (size_t)D * 2u);
                        }
                    }
                }
                uint32_t ctok = init_toks[b];
                for (uint32_t st = 0u; st < steps; st++) {
                    uint32_t cnxt = UINT32_MAX;
                    void *lp = (st == steps - 1u) ? (__bridge void *)lg1 : NULL;
                    CHECK(bm_llm_w4a16_forward(llm, &w, &ckv, &ctok, 1u,
                                               start_lens[b] + st, 1, lp, &cnxt,
                                               BM_LLM_GPU, NULL) == BM_OK);
                    CHECK(cnxt == batch_gen[b][st]);
                    ctok = cnxt;
                }
                check_f16_vs_f16((const uint16_t *)lgB.contents + (size_t)b * V,
                                 lg1.contents, V, 2e-3, 2e-3,
                                 "cbgen.native_vs_contig");
            }
        }

        for (uint32_t l = 0u; l < L; l++) {
            free(init_k[l]);
            free(init_v[l]);
            free(init_ks[l]);
            free(init_vs[l]);
            free(init_kz[l]);
            free(init_vz[l]);
        }
    }

    bm_llm_w4a16_free(llm);
}

// ---------------------------------------------------------------------------
// Hardware test 10: Paged LLM validation & multi-threaded TSan shared-handle
// ---------------------------------------------------------------------------

typedef struct llm_paged_tsan_arg {
    bm_llm_w4a16 *llm;
    const bm_llm_w4a16_weights *w;
    bm_llm_w4a16_paged_kv_cache pkv;
    bm_llm_w4a16_kv_cache ckv;
    bm_transformer_w4a16_paged_kv_desc pdesc;
    uint32_t tokens[4];
    void *logits_buf;
    const uint16_t *golden_logits;
    uint32_t golden_args[4];
    uint32_t lm_rows;
    uint32_t V;
    int logits_last_only;
    int is_contig;
    int iters;
    int ok;
} llm_paged_tsan_arg;

static void *llm_paged_tsan_worker(void *vp)
{
    llm_paged_tsan_arg *a = (llm_paged_tsan_arg *)vp;
    a->ok = 1;
    uint32_t got_args[4] = {0};
    for (int i = 0; i < a->iters; i++) {
        bm_status st;
        if (a->is_contig) {
            st = bm_llm_w4a16_forward(a->llm, a->w, &a->ckv, a->tokens, 1u, 3u,
                                      1, a->logits_buf, &got_args[0],
                                      BM_LLM_GPU, NULL);
        } else {
            st = bm_llm_w4a16_paged_forward(a->llm, a->w, &a->pkv, a->tokens,
                                            &a->pdesc, a->logits_last_only,
                                            a->logits_buf, got_args, NULL);
        }
        if (st != BM_OK) {
            a->ok = 0;
            break;
        }
        for (uint32_t r = 0u; r < a->lm_rows; r++) {
            if (got_args[r] != a->golden_args[r]) {
                a->ok = 0;
                break;
            }
        }
        if (!a->ok) {
            break;
        }
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)a->logits_buf;
        if (memcmp(lb.contents, a->golden_logits,
                   (size_t)a->lm_rows * a->V * 2u) != 0) {
            a->ok = 0;
            break;
        }
    }
    return NULL;
}

static void test_paged_llm_validation_and_tsan(id<MTLDevice> dev,
                                               id<MTLCommandQueue> q)
{
    bm_llm_w4a16_desc d = {
        .num_layers = 2u,
        .vocab_size = 128u,
        .layer =
            {
                .hidden_dim = 128u,
                .intermediate_dim = 256u,
                .heads_q = 2u,
                .heads_kv = 1u,
                .head_dim = 64u,
                .group_size = 64u,
                .max_seq_len = 32u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .has_zeros = 1,
            },
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    BMTestLLM *m = make_test_llm(dev, &d, 1, 1, 6100u);
    bm_transformer_w4a16_weights lw[2];
    void *ck[2], *cv[2];
    bm_llm_w4a16_weights w;
    bm_llm_w4a16_kv_cache ckv;
    fill_llm_handles(m, lw, ck, cv, &w, &ckv);

    bm_llm_w4a16 *llm = NULL;
    CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                              &llm, NULL, 0u) == BM_OK);

    bm_transformer_w4a16_paged_kv_desc pq4 = {
        .batch = 2u,
        .seq_q = 2u,
        .max_seq_kv = 32u,
        .block_size = 16u,
        .num_blocks = 4u,
        .max_blocks_per_seq = 2u,
        .kv_format = BM_SDPA_KV_Q4,
        .kv_group_size = 64u,
        .kv_has_zeros = 1,
    };
    BMTestLLMPagedKV *pkv = make_llm_paged_kv(dev, &d, &pq4, 1);
    fill_shuffled_pages(pkv.blockTables.contents, 2u, 2u, 4u, 6101u);
    ((uint32_t *)pkv.seqLens.contents)[0] = 4u;
    ((uint32_t *)pkv.seqLens.contents)[1] = 6u;
    ((uint32_t *)pkv.posOffsets.contents)[0] = 2u;
    ((uint32_t *)pkv.posOffsets.contents)[1] = 4u;

    void *pkc[2], *pvc[2], *pks[2], *pvs[2], *pkz[2], *pvz[2];
    bm_llm_w4a16_paged_kv_cache pkvh;
    fill_llm_paged_handles(pkv, 2u, pkc, pvc, pks, pvs, pkz, pvz, &pkvh);

    id<MTLBuffer> lg_ok =
        [dev newBufferWithLength:(size_t)4u * d.vocab_size * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> lg_small =
        [dev newBufferWithLength:(size_t)2u * d.vocab_size * 2u - 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> tiny =
        [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> tok_buf =
        [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
    id<MTLBuffer> arg_buf =
        [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];

    uint32_t good_toks[4] = {0u, 1u, 126u, 127u};
    uint32_t bad_toks[4] = {0u, 1u, 128u, 2u};
    uint32_t arg_out[4] = {0xCAFEu, 0xCAFEu, 0xCAFEu, 0xCAFEu};

    // 1. OOB token IDs rejected BEFORE GPU dispatch (BM_ERR_RANGE)
    CHECK(bm_llm_w4a16_paged_forward(llm, &w, &pkvh, bad_toks, &pq4, 1,
                                     (__bridge void *)lg_ok, arg_out,
                                     NULL) == BM_ERR_RANGE);
    CHECK(arg_out[0] == 0xCAFEu);
    memcpy(tok_buf.contents, bad_toks, sizeof bad_toks);
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_llm_w4a16_paged_forward_encode(
                  llm, (__bridge void *)cb, &w, &pkvh, (__bridge void *)tok_buf,
                  &pq4, 1, (__bridge void *)lg_ok,
                  (__bridge void *)arg_buf) == BM_ERR_RANGE);
    }

    // 2. NULL / invalid arguments & logits_buf == NULL constraints
    CHECK(bm_llm_w4a16_paged_prepare(NULL, &pq4, NULL, 0u) == BM_ERR_ARG);
    CHECK(bm_llm_w4a16_paged_prepare(llm, NULL, NULL, 0u) == BM_ERR_ARG);
    CHECK(bm_llm_w4a16_paged_forward(llm, &w, &pkvh, good_toks, &pq4, 2,
                                     (__bridge void *)lg_ok, arg_out,
                                     NULL) == BM_ERR_ARG);
    CHECK(bm_llm_w4a16_paged_forward(llm, &w, &pkvh, good_toks, &pq4, 1, NULL,
                                     NULL, NULL) == BM_ERR_ARG);
    // logits_last_only == 0 && seq_q > 1 forbids logits_buf == NULL
    CHECK(bm_llm_w4a16_paged_forward(llm, &w, &pkvh, good_toks, &pq4, 0, NULL,
                                     arg_out, NULL) == BM_ERR_ARG);
    CHECK(bm_llm_w4a16_paged_forward(llm, &w, &pkvh, good_toks, &pq4, 1,
                                     (__bridge void *)lg_small, arg_out,
                                     NULL) == BM_ERR_ARG);
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        memcpy(tok_buf.contents, good_toks, sizeof good_toks);
        CHECK(bm_llm_w4a16_paged_forward_encode(
                  llm, (__bridge void *)cb, &w, &pkvh, (__bridge void *)tok_buf,
                  &pq4, 1, (__bridge void *)lg_ok,
                  (__bridge void *)tiny) == BM_ERR_ARG);
    }

    // 3. Per-layer KV array & metadata rejection (layer 1 undersized / NULL)
    {
        bm_llm_w4a16_paged_kv_cache kb = pkvh;
        kb.k_cache = NULL;
        CHECK(bm_llm_w4a16_paged_forward(llm, &w, &kb, good_toks, &pq4, 1,
                                         (__bridge void *)lg_ok, NULL,
                                         NULL) == BM_ERR_ARG);
        kb = pkvh;
        kb.k_scales = NULL;
        CHECK(bm_llm_w4a16_paged_forward(llm, &w, &kb, good_toks, &pq4, 1,
                                         (__bridge void *)lg_ok, NULL,
                                         NULL) == BM_ERR_ARG);
        kb = pkvh;
        kb.v_zeros = NULL;
        CHECK(bm_llm_w4a16_paged_forward(llm, &w, &kb, good_toks, &pq4, 1,
                                         (__bridge void *)lg_ok, NULL,
                                         NULL) == BM_ERR_ARG);
        kb = pkvh;
        kb.block_tables = (__bridge void *)tiny;
        CHECK(bm_llm_w4a16_paged_forward(llm, &w, &kb, good_toks, &pq4, 1,
                                         (__bridge void *)lg_ok, NULL,
                                         NULL) == BM_ERR_ARG);
        kb = pkvh;
        kb.seq_lens = (__bridge void *)tiny;
        CHECK(bm_llm_w4a16_paged_forward(llm, &w, &kb, good_toks, &pq4, 1,
                                         (__bridge void *)lg_ok, NULL,
                                         NULL) == BM_ERR_ARG);
        kb = pkvh;
        kb.pos_offsets = (__bridge void *)tiny;
        CHECK(bm_llm_w4a16_paged_forward(llm, &w, &kb, good_toks, &pq4, 1,
                                         (__bridge void *)lg_ok, NULL,
                                         NULL) == BM_ERR_ARG);

        void *bad_arr[2] = {pkc[0], (__bridge void *)tiny};
        kb = pkvh;
        kb.k_cache = bad_arr;
        CHECK(bm_llm_w4a16_paged_forward(llm, &w, &kb, good_toks, &pq4, 1,
                                         (__bridge void *)lg_ok, NULL,
                                         NULL) == BM_ERR_ARG);

        // Unexpected non-NULL zeros when kv_has_zeros == 0
        bm_transformer_w4a16_paged_kv_desc psym = pq4;
        psym.kv_has_zeros = 0;
        CHECK(bm_llm_w4a16_paged_forward(llm, &w, &pkvh, good_toks, &psym, 1,
                                         (__bridge void *)lg_ok, NULL,
                                         NULL) == BM_ERR_ARG);
    }

    // 4. MTLStorageModePrivate buffers (private tokens_buf with OOB token IDs
    //    clamped safely + private logits_buf + private pos_offsets)
    {
        id<MTLBuffer> priv_tok =
            [dev newBufferWithLength:16u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> priv_lg =
            [dev newBufferWithLength:(size_t)2u * d.vocab_size * 2u
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> priv_po =
            [dev newBufferWithLength:8u options:MTLResourceStorageModePrivate];
        ((uint32_t *)tok_buf.contents)[0] = 999999u;
        ((uint32_t *)tok_buf.contents)[1] = 7u;
        ((uint32_t *)tok_buf.contents)[2] = 999999u;
        ((uint32_t *)tok_buf.contents)[3] = 5u;
        bm_llm_w4a16_paged_kv_cache kb = pkvh;
        kb.pos_offsets = (__bridge void *)priv_po;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:tok_buf
                 sourceOffset:0
                     toBuffer:priv_tok
            destinationOffset:0
                         size:16u];
        [blit endEncoding];
        CHECK(bm_llm_w4a16_paged_forward_encode(
                  llm, (__bridge void *)cb, &w, &kb, (__bridge void *)priv_tok,
                  &pq4, 1, (__bridge void *)priv_lg,
                  (__bridge void *)arg_buf) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }

    // 5. 4-pthread concurrent stress sharing ONE bm_llm_w4a16* handle:
    //    thread 0: paged NATIVE (B=2, SQ=1, last=1)
    //    thread 1: paged I8 aff (B=2, SQ=2, last=1)
    //    thread 2: paged Q4 aff (B=2, SQ=2, last=0)
    //    thread 3: contiguous bm_llm_w4a16_forward (SQ=1, pos=3)
    {
        bm_transformer_w4a16_paged_kv_desc descs[3] = {
            {.batch = 2u,
             .seq_q = 1u,
             .max_seq_kv = 32u,
             .block_size = 16u,
             .num_blocks = 4u,
             .max_blocks_per_seq = 2u,
             .kv_format = BM_SDPA_KV_NATIVE,
             .kv_group_size = 0u,
             .kv_has_zeros = 0},
            {.batch = 2u,
             .seq_q = 2u,
             .max_seq_kv = 32u,
             .block_size = 16u,
             .num_blocks = 4u,
             .max_blocks_per_seq = 2u,
             .kv_format = BM_SDPA_KV_I8,
             .kv_group_size = 64u,
             .kv_has_zeros = 1},
            pq4,
        };
        const int lasts[3] = {1, 1, 0};
        BMTestLLMPagedKV *kvs[3];
        void *akc[3][2], *avc[3][2], *aks[3][2], *avs[3][2], *akz[3][2],
            *avz[3][2];
        id<MTLBuffer> lgs[4];
        uint16_t *golds[4];
        llm_paged_tsan_arg args[4];
        memset(args, 0, sizeof args);

        for (int t = 0; t < 3; t++) {
            kvs[t] = make_llm_paged_kv(dev, &d, &descs[t], 0);
            fill_shuffled_pages(kvs[t].blockTables.contents, descs[t].batch,
                                descs[t].max_blocks_per_seq,
                                descs[t].num_blocks, 6200u + (uint32_t)t);
            init_paged_kv_random(kvs[t], &d, &descs[t], 6300u + (uint32_t)t);
            for (uint32_t b = 0u; b < descs[t].batch; b++) {
                ((uint32_t *)kvs[t].seqLens.contents)[b] =
                    descs[t].seq_q + 2u + b * 3u;
            }
            bm_llm_w4a16_paged_kv_cache h;
            fill_llm_paged_handles(kvs[t], 2u, akc[t], avc[t], aks[t], avs[t],
                                   akz[t], avz[t], &h);
            uint32_t lm_rows = lasts[t] ? descs[t].batch
                                        : (descs[t].batch * descs[t].seq_q);
            lgs[t] = [dev newBufferWithLength:(size_t)lm_rows * d.vocab_size * 2u
                                      options:MTLResourceStorageModeShared];
            args[t].llm = llm;
            args[t].w = &w;
            args[t].pkv = h;
            args[t].pdesc = descs[t];
            args[t].logits_buf = (__bridge void *)lgs[t];
            args[t].lm_rows = lm_rows;
            args[t].V = d.vocab_size;
            args[t].logits_last_only = lasts[t];
            args[t].is_contig = 0;
            args[t].iters = 12;
            for (uint32_t i = 0u; i < 4u; i++) {
                args[t].tokens[i] = (uint32_t)(t * 17 + (int)i * 7) % d.vocab_size;
            }
            CHECK(bm_llm_w4a16_paged_forward(
                      llm, &w, &h, args[t].tokens, &descs[t], lasts[t],
                      args[t].logits_buf, args[t].golden_args,
                      NULL) == BM_OK);
            golds[t] = malloc((size_t)lm_rows * d.vocab_size * 2u);
            memcpy(golds[t], lgs[t].contents,
                   (size_t)lm_rows * d.vocab_size * 2u);
            args[t].golden_logits = golds[t];
        }
        // Thread 3: contiguous forward sharing the exact same llm handle
        lgs[3] = [dev newBufferWithLength:(size_t)d.vocab_size * 2u
                                  options:MTLResourceStorageModeShared];
        args[3].llm = llm;
        args[3].w = &w;
        args[3].ckv = ckv;
        args[3].tokens[0] = 42u;
        args[3].logits_buf = (__bridge void *)lgs[3];
        args[3].lm_rows = 1u;
        args[3].V = d.vocab_size;
        args[3].logits_last_only = 1;
        args[3].is_contig = 1;
        args[3].iters = 12;
        CHECK(bm_llm_w4a16_forward(llm, &w, &ckv, args[3].tokens, 1u, 3u, 1,
                                   args[3].logits_buf, &args[3].golden_args[0],
                                   BM_LLM_GPU, NULL) == BM_OK);
        golds[3] = malloc((size_t)d.vocab_size * 2u);
        memcpy(golds[3], lgs[3].contents, (size_t)d.vocab_size * 2u);
        args[3].golden_logits = golds[3];

        pthread_t th[4];
        for (int t = 0; t < 4; t++) {
            CHECK(pthread_create(&th[t], NULL, llm_paged_tsan_worker,
                                 &args[t]) == 0);
        }
        for (int t = 0; t < 4; t++) {
            CHECK(pthread_join(th[t], NULL) == 0);
            CHECK(args[t].ok == 1);
            free(golds[t]);
        }
    }

    bm_llm_w4a16_free(llm);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            id<MTLCommandQueue> q = dev ? [dev newCommandQueue] : nil;
            CHECK(dev != nil && q != nil);
            if (dev != nil && q != nil) {
                test_reference_matrix(dev, q);
                test_single_cb_stacking_equivalence(dev, q);
                test_autoregressive_and_generate(dev, q);
                test_gpu_vs_hetero_parity(dev, q);
                test_mpsgraph_parity(dev, q);
                test_rejection_and_private_buffers(dev, q);
                test_paged_llm_matrix(dev, q);
                test_paged_llm_mpsgraph_parity(dev, q);
                test_paged_llm_continuous_batching_gen(dev, q);
                test_paged_llm_validation_and_tsan(dev, q);
            }
        } else {
            test_desc_validation();
            test_sampler_f16();
            test_sampler_order_radix();
            test_sampler_exactness();
        }
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
