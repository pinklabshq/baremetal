// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/spec_decode.h>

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
// Non-HW tests: descriptor validation and strict float32 verify_f16
// ---------------------------------------------------------------------------

static bm_llm_w4a16_desc make_valid_llm_desc(uint32_t layers, uint32_t h,
                                             uint32_t inter, uint32_t hq,
                                             uint32_t hkv, uint32_t d,
                                             uint32_t gs, uint32_t vocab,
                                             uint32_t max_seq)
{
    bm_llm_w4a16_desc desc = {
        .num_layers = layers,
        .vocab_size = vocab,
        .layer =
            {
                .hidden_dim = h,
                .intermediate_dim = inter,
                .heads_q = hq,
                .heads_kv = hkv,
                .head_dim = d,
                .group_size = gs,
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
    return desc;
}

static void test_desc_validation(void)
{
    bm_spec_decode_w4a16_desc good = {
        .draft = make_valid_llm_desc(2u, 128u, 256u, 2u, 1u, 64u, 32u, 128256u,
                                     256u),
        .target = make_valid_llm_desc(4u, 256u, 512u, 2u, 1u, 128u, 64u,
                                      128256u, 512u),
        .max_gamma = 8u,
        .initial_gamma = 4u,
        .adaptive_gamma = 0,
    };
    CHECK(bm_spec_decode_w4a16_desc_check(&good) == BM_OK);
    CHECK(bm_spec_decode_w4a16_desc_check(NULL) == BM_ERR_ARG);

    bm_spec_decode_w4a16_desc d = good;
    d.adaptive_gamma = 1;
    d.max_gamma = BM_SPEC_MAX_GAMMA;
    d.initial_gamma = BM_SPEC_MAX_GAMMA;
    CHECK(bm_spec_decode_w4a16_desc_check(&d) == BM_OK);

    d = good;
    d.max_gamma = 1u;
    d.initial_gamma = 1u;
    d.draft.embed_is_w4a16 = 0;
    d.draft.lm_head_is_fp16 = 1;
    d.draft.lm_head_has_zeros = 0;
    d.draft.layer.rope_layout = BM_ROPE_INTERLEAVED;
    d.draft.layer.has_zeros = 0;
    CHECK(bm_spec_decode_w4a16_desc_check(&d) == BM_OK);

    // Mismatched vocab_size
    d = good;
    d.draft.vocab_size = 32000u;
    CHECK(bm_spec_decode_w4a16_desc_check(&d) == BM_ERR_ARG);

    // Invalid gamma bounds
    d = good;
    d.max_gamma = 0u;
    CHECK(bm_spec_decode_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.max_gamma = BM_SPEC_MAX_GAMMA + 1u;
    CHECK(bm_spec_decode_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.initial_gamma = 0u;
    CHECK(bm_spec_decode_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.initial_gamma = d.max_gamma + 1u;
    CHECK(bm_spec_decode_w4a16_desc_check(&d) == BM_ERR_ARG);

    // Invalid adaptive_gamma
    d = good;
    d.adaptive_gamma = 2;
    CHECK(bm_spec_decode_w4a16_desc_check(&d) == BM_ERR_ARG);
    d.adaptive_gamma = -1;
    CHECK(bm_spec_decode_w4a16_desc_check(&d) == BM_ERR_ARG);

    // Invalid draft and target sub-descriptors
    d = good;
    d.draft.num_layers = 0u;
    CHECK(bm_spec_decode_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.target.layer.heads_kv = 3u;
    CHECK(bm_spec_decode_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.target.layer.intermediate_dim = 0x80000000u;
    CHECK(bm_spec_decode_w4a16_desc_check(&d) == BM_ERR_RANGE);

    // Invalid NULL checks on create/set/get/prepare/step
    bm_spec_decode_w4a16 *out = (bm_spec_decode_w4a16 *)0x1;
    CHECK(bm_spec_decode_w4a16_create(NULL, NULL, &good, NULL, NULL, 0u) ==
          BM_ERR_ARG);
    d = good;
    d.max_gamma = 0u;
    CHECK(bm_spec_decode_w4a16_create(NULL, NULL, &d, &out, NULL, 0u) ==
          BM_ERR_ARG);
    CHECK(out == NULL);
    CHECK(bm_spec_decode_w4a16_set_gpu_chain(NULL, 1) == BM_ERR_ARG);
    CHECK(bm_spec_decode_w4a16_get_gpu_chain(NULL) == 0);
    CHECK(bm_spec_decode_w4a16_prepare(NULL, 1u, 8u, NULL, 0u) == BM_ERR_ARG);
    CHECK(bm_spec_decode_w4a16_paged_prepare(NULL, NULL, NULL, NULL, 0u) ==
          BM_ERR_ARG);
    bm_spec_decode_w4a16_free(NULL);
}

static void compute_ref_filtered_probs(const uint16_t *logits, uint32_t v,
                                       const bm_llm_sample_params *p,
                                       double *out_p)
{
    for (uint32_t i = 0u; i < v; i++) {
        out_p[i] = 0.0;
    }
    typedef struct {
        float val;
        uint32_t idx;
    } pair_t;
    pair_t *arr = malloc((size_t)v * sizeof *arr);
    for (uint32_t i = 0u; i < v; i++) {
        arr[i].val = f16_to_f32(logits[i]);
        arr[i].idx = i;
    }
    // Simple insertion sort descending by val, ascending by idx
    for (uint32_t i = 1u; i < v; i++) {
        pair_t cur = arr[i];
        uint32_t j = i;
        while (j > 0u &&
               (arr[j - 1u].val < cur.val ||
                (arr[j - 1u].val == cur.val && arr[j - 1u].idx > cur.idx))) {
            arr[j] = arr[j - 1u];
            j--;
        }
        arr[j] = cur;
    }
    uint32_t k = (p->top_k == 0u || p->top_k > v) ? v : p->top_k;
    if (k == 1u) {
        out_p[arr[0].idx] = 1.0;
        free(arr);
        return;
    }
    float top_v = arr[0].val;
    float inv_t = 1.0f / p->temperature;
    double tot = 0.0;
    double *w = malloc((size_t)k * sizeof(double));
    for (uint32_t i = 0u; i < k; i++) {
        w[i] = (double)expf((arr[i].val - top_v) * inv_t);
        tot += w[i];
    }
    double thresh = (double)p->top_p * tot;
    double kept = 0.0;
    uint32_t cut = 0u;
    for (uint32_t i = 0u; i < k; i++) {
        kept += w[i];
        cut = i + 1u;
        if (kept >= thresh) {
            break;
        }
    }
    for (uint32_t i = 0u; i < cut; i++) {
        out_p[arr[i].idx] = w[i] / kept;
    }
    free(w);
    free(arr);
}

static void test_verify_greedy_and_errors(void)
{
    const uint32_t V = 16u;
    const uint32_t G = 4u;
    uint16_t tlog[5 * 16];
    uint16_t dlog[4 * 16];
    for (uint32_t r = 0u; r < 5u; r++) {
        for (uint32_t i = 0u; i < V; i++) {
            tlog[r * V + i] = f32_to_f16(-2.0f);
        }
    }
    for (uint32_t r = 0u; r < 4u; r++) {
        for (uint32_t i = 0u; i < V; i++) {
            dlog[r * V + i] = f32_to_f16(-2.0f);
        }
    }
    // Target argmaxes: row 0 -> 3 (tie at 3 & 11), row 1 -> 7, row 2 -> 1,
    // row 3 -> 9, row 4 (bonus) -> 14
    tlog[0 * V + 3] = f32_to_f16(5.0f);
    tlog[0 * V + 11] = f32_to_f16(5.0f);
    tlog[1 * V + 7] = f32_to_f16(6.0f);
    tlog[2 * V + 1] = f32_to_f16(4.0f);
    tlog[3 * V + 9] = f32_to_f16(3.5f);
    tlog[4 * V + 14] = f32_to_f16(8.0f);

    uint32_t out[5] = {0};
    uint32_t n_acc = 99u, n_emit = 99u;

    // 1. 0% accept (reject at k = 0)
    uint32_t d0[4] = {11u, 7u, 1u, 9u};
    CHECK(bm_spec_verify_f16(d0, NULL, tlog, V, G, NULL, NULL, out, &n_acc,
                             &n_emit) == BM_OK);
    CHECK(n_acc == 0u && n_emit == 1u && out[0] == 3u);

    // 2. Partial accept k = 1, 2, gamma - 1
    uint32_t d1[4] = {3u, 5u, 1u, 9u};
    CHECK(bm_spec_verify_f16(d1, NULL, tlog, V, G, NULL, NULL, out, &n_acc,
                             &n_emit) == BM_OK);
    CHECK(n_acc == 1u && n_emit == 2u && out[0] == 3u && out[1] == 7u);

    uint32_t d2[4] = {3u, 7u, 2u, 9u};
    CHECK(bm_spec_verify_f16(d2, NULL, tlog, V, G, NULL, NULL, out, &n_acc,
                             &n_emit) == BM_OK);
    CHECK(n_acc == 2u && n_emit == 3u && out[0] == 3u && out[1] == 7u &&
          out[2] == 1u);

    uint32_t d3[4] = {3u, 7u, 1u, 0u};
    CHECK(bm_spec_verify_f16(d3, NULL, tlog, V, G, NULL, NULL, out, &n_acc,
                             &n_emit) == BM_OK);
    CHECK(n_acc == 3u && n_emit == 4u && out[0] == 3u && out[1] == 7u &&
          out[2] == 1u && out[3] == 9u);

    // 3. 100% accept + bonus token (with explicit temperature = 0.0f)
    bm_llm_sample_params greedy_p = {.temperature = 0.0f};
    uint32_t d4[4] = {3u, 7u, 1u, 9u};
    CHECK(bm_spec_verify_f16(d4, NULL, tlog, V, G, &greedy_p, NULL, out, &n_acc,
                             &n_emit) == BM_OK);
    CHECK(n_acc == 4u && n_emit == 5u && out[0] == 3u && out[1] == 7u &&
          out[2] == 1u && out[3] == 9u && out[4] == 14u);

    // 4. NaN skipping in greedy (including all-NaN row -> 0u)
    uint16_t nan_tlog[2 * 16];
    for (uint32_t i = 0u; i < V; i++) {
        nan_tlog[i] = f32_to_f16(-1.0f);
        nan_tlog[V + i] = 0x7e00u; // all NaN on bonus row
    }
    nan_tlog[0] = 0x7e00u;
    nan_tlog[6] = f32_to_f16(2.5f);
    nan_tlog[9] = 0x7e00u;
    uint32_t d_nan[1] = {6u};
    CHECK(bm_spec_verify_f16(d_nan, NULL, nan_tlog, V, 1u, NULL, NULL, out,
                             &n_acc, &n_emit) == BM_OK);
    CHECK(n_acc == 1u && n_emit == 2u && out[0] == 6u && out[1] == 0u);

    // 5. Stochastic non-finite rejection (NaN, +Inf, -Inf in draft & target)
    bm_llm_sample_params stoch = {
        .temperature = 0.8f, .top_k = 0u, .top_p = 1.0f, .seed = 42u};
    uint64_t rng = 0xABCDEF1234567890ull;
    uint64_t rng_saved = rng;
    out[0] = 0xCAFEu;
    dlog[2 * V + 5] = 0x7e00u; // NaN in draft
    CHECK(bm_spec_verify_f16(d4, dlog, tlog, V, G, &stoch, &rng, out, &n_acc,
                             &n_emit) == BM_ERR_NONFINITE);
    CHECK(rng == rng_saved && out[0] == 0xCAFEu);
    dlog[2 * V + 5] = f32_to_f16(0.0f);

    tlog[4 * V + 1] = 0x7c00u; // +Inf in bonus row of target
    CHECK(bm_spec_verify_f16(d4, dlog, tlog, V, G, &stoch, &rng, out, &n_acc,
                             &n_emit) == BM_ERR_NONFINITE);
    tlog[4 * V + 1] = 0xfc00u; // -Inf in bonus row of target
    CHECK(bm_spec_verify_f16(d4, dlog, tlog, V, G, &stoch, &rng, out, &n_acc,
                             &n_emit) == BM_ERR_NONFINITE);
    CHECK(rng == rng_saved && out[0] == 0xCAFEu);
    tlog[4 * V + 1] = f32_to_f16(-2.0f);

    // 6. Argument and range validation
    CHECK(bm_spec_verify_f16(NULL, NULL, tlog, V, G, NULL, NULL, out, &n_acc,
                             &n_emit) == BM_ERR_ARG);
    CHECK(bm_spec_verify_f16(d4, NULL, NULL, V, G, NULL, NULL, out, &n_acc,
                             &n_emit) == BM_ERR_ARG);
    CHECK(bm_spec_verify_f16(d4, NULL, tlog, 0u, G, NULL, NULL, out, &n_acc,
                             &n_emit) == BM_ERR_ARG);
    CHECK(bm_spec_verify_f16(d4, NULL, tlog, V, 0u, NULL, NULL, out, &n_acc,
                             &n_emit) == BM_ERR_ARG);
    CHECK(bm_spec_verify_f16(d4, NULL, tlog, V, BM_SPEC_MAX_GAMMA + 1u, NULL,
                             NULL, out, &n_acc, &n_emit) == BM_ERR_ARG);
    CHECK(bm_spec_verify_f16(d4, NULL, tlog, V, G, NULL, NULL, NULL, &n_acc,
                             &n_emit) == BM_ERR_ARG);
    CHECK(bm_spec_verify_f16(d4, NULL, tlog, V, G, NULL, NULL, out, NULL,
                             &n_emit) == BM_ERR_ARG);
    CHECK(bm_spec_verify_f16(d4, NULL, tlog, V, G, NULL, NULL, out, &n_acc,
                             NULL) == BM_ERR_ARG);
    CHECK(bm_spec_verify_f16(d4, NULL, tlog, V, G, &stoch, &rng, out, &n_acc,
                             &n_emit) == BM_ERR_ARG);
    CHECK(bm_spec_verify_f16(d4, dlog, tlog, V, G, &stoch, NULL, out, &n_acc,
                             &n_emit) == BM_ERR_ARG);

    uint32_t d_oob[4] = {3u, 7u, V, 9u};
    CHECK(bm_spec_verify_f16(d_oob, NULL, tlog, V, G, NULL, NULL, out, &n_acc,
                             &n_emit) == BM_ERR_RANGE);

    bm_llm_sample_params bad = {.temperature = -0.5f, .top_p = 1.0f};
    CHECK(bm_spec_verify_f16(d4, dlog, tlog, V, G, &bad, &rng, out, &n_acc,
                             &n_emit) == BM_ERR_ARG);
    bad = (bm_llm_sample_params){.temperature = NAN, .top_p = 1.0f};
    CHECK(bm_spec_verify_f16(d4, dlog, tlog, V, G, &bad, &rng, out, &n_acc,
                             &n_emit) == BM_ERR_ARG);
    bad = (bm_llm_sample_params){.temperature = 0.8f, .top_p = 0.0f};
    CHECK(bm_spec_verify_f16(d4, dlog, tlog, V, G, &bad, &rng, out, &n_acc,
                             &n_emit) == BM_ERR_ARG);
    bad = (bm_llm_sample_params){.temperature = 0.8f, .top_p = 1.2f};
    CHECK(bm_spec_verify_f16(d4, dlog, tlog, V, G, &bad, &rng, out, &n_acc,
                             &n_emit) == BM_ERR_ARG);
}

static void test_verify_stochastic_lossless(void)
{
    const uint32_t V = 16u;

    // 1. p == q exact identity: 100% acceptance across 1,000 draws
    {
        uint16_t logits[5 * 16];
        for (uint32_t r = 0u; r < 5u; r++) {
            fill_f16_range(logits + r * V, V, 700u + r * 17u, -2.5f, 2.5f);
        }
        bm_llm_sample_params cases[3] = {
            {.temperature = 0.9f, .top_k = 0u, .top_p = 1.0f, .seed = 1u},
            {.temperature = 0.7f, .top_k = 6u, .top_p = 1.0f, .seed = 2u},
            {.temperature = 1.1f, .top_k = 10u, .top_p = 0.85f, .seed = 3u},
        };
        for (int c = 0; c < 3; c++) {
            uint64_t rng_d = 1000ull + (uint64_t)c;
            uint64_t rng_v = 2000ull + (uint64_t)c;
            uint64_t tot_acc = 0u;
            for (int t = 0; t < 1000; t++) {
                uint32_t dt[4], out[5];
                for (uint32_t g = 0u; g < 4u; g++) {
                    CHECK(bm_llm_sample_f16(logits + g * V, V, &cases[c],
                                            &rng_d, &dt[g]) == BM_OK);
                }
                uint32_t n_acc = 0u, n_emit = 0u;
                CHECK(bm_spec_verify_f16(dt, logits, logits, V, 4u, &cases[c],
                                         &rng_v, out, &n_acc,
                                         &n_emit) == BM_OK);
                CHECK(n_acc == 4u && n_emit == 5u);
                for (uint32_t g = 0u; g < 4u; g++) {
                    CHECK(out[g] == dt[g]);
                }
                CHECK(out[4] < V);
                tot_acc += n_acc;
            }
            CHECK(tot_acc == 4000u);
        }
    }

    // 2. Disjoint support (top_k = 4 on [0..3] for q vs [8..11] for p):
    //    0% acceptance and empirical distribution matches p
    {
        uint16_t qlog[16], plog[2 * 16];
        for (uint32_t i = 0u; i < V; i++) {
            qlog[i] = f32_to_f16(-10.0f);
            plog[i] = f32_to_f16(-10.0f);
            plog[V + i] = f32_to_f16(-10.0f);
        }
        qlog[0] = f32_to_f16(3.0f);
        qlog[1] = f32_to_f16(2.5f);
        qlog[2] = f32_to_f16(2.0f);
        qlog[3] = f32_to_f16(1.5f);
        plog[8] = f32_to_f16(3.2f);
        plog[9] = f32_to_f16(2.7f);
        plog[10] = f32_to_f16(2.1f);
        plog[11] = f32_to_f16(1.6f);
        bm_llm_sample_params sp = {
            .temperature = 1.0f, .top_k = 4u, .top_p = 1.0f, .seed = 99u};
        double p_ref[16];
        compute_ref_filtered_probs(plog, V, &sp, p_ref);

        uint64_t rng_d = 555ull, rng_v = 666ull;
        uint32_t counts[16] = {0};
        const uint32_t N = 20000u;
        for (uint32_t t = 0u; t < N; t++) {
            uint32_t dt[1], out[2];
            uint32_t n_acc = 99u, n_emit = 99u;
            CHECK(bm_llm_sample_f16(qlog, V, &sp, &rng_d, &dt[0]) == BM_OK);
            CHECK(bm_spec_verify_f16(dt, qlog, plog, V, 1u, &sp, &rng_v, out,
                                     &n_acc, &n_emit) == BM_OK);
            CHECK(n_acc == 0u && n_emit == 1u);
            CHECK(out[0] >= 8u && out[0] <= 11u);
            counts[out[0]]++;
        }
        double tv = 0.0;
        for (uint32_t i = 0u; i < V; i++) {
            double emp = (double)counts[i] / (double)N;
            tv += 0.5 * fabs(emp - p_ref[i]);
        }
        CHECK(tv < 0.015);
    }

    // 3. Chi-square & TV-distance statistical equivalence on overlapping p != q
    //    (V = 16, N = 40,000 trials, both full softmax and top_k + top_p)
    {
        uint16_t qlog[16], plog[2 * 16];
        const float qv[16] = {2.1f,  1.4f,  0.8f,  -0.5f, 1.9f,  0.2f,
                              -1.1f, 0.6f,  -0.3f, 1.1f,  -0.8f, 0.4f,
                              -1.5f, 0.0f,  0.9f,  -0.2f};
        const float pv[16] = {1.3f,  2.2f,  0.1f,  0.9f,  1.5f,  -0.6f,
                              0.4f,  1.8f,  0.7f,  -0.4f, 1.0f,  -0.9f,
                              0.3f,  1.2f,  -0.1f, 0.5f};
        for (uint32_t i = 0u; i < V; i++) {
            qlog[i] = f32_to_f16(qv[i]);
            plog[i] = f32_to_f16(pv[i]);
            plog[V + i] = f32_to_f16(pv[i]);
        }

        bm_llm_sample_params configs[2] = {
            {.temperature = 0.85f, .top_k = 0u, .top_p = 1.0f, .seed = 10u},
            {.temperature = 0.90f, .top_k = 8u, .top_p = 0.92f, .seed = 20u},
        };
        // p < 1e-4 critical chi-square upper bounds for df <= 15 is 44.3
        const uint32_t N = 40000u;
        for (int ci = 0; ci < 2; ci++) {
            double p_ref[16];
            compute_ref_filtered_probs(plog, V, &configs[ci], p_ref);
            uint32_t counts[16] = {0};
            uint64_t rng_d = 0x1111222233334444ull + (uint64_t)ci;
            uint64_t rng_v = 0x5555666677778888ull + (uint64_t)ci;
            uint64_t acc_cnt = 0u;

            for (uint32_t t = 0u; t < N; t++) {
                uint32_t dt[1], out[2];
                uint32_t n_acc = 0u, n_emit = 0u;
                CHECK(bm_llm_sample_f16(qlog, V, &configs[ci], &rng_d,
                                        &dt[0]) == BM_OK);
                CHECK(bm_spec_verify_f16(dt, qlog, plog, V, 1u, &configs[ci],
                                         &rng_v, out, &n_acc,
                                         &n_emit) == BM_OK);
                CHECK(out[0] < V);
                counts[out[0]]++;
                acc_cnt += n_acc;
            }
            CHECK(acc_cnt > N / 4u && acc_cnt < (3u * N) / 4u);

            double tv = 0.0;
            double chi2 = 0.0;
            for (uint32_t i = 0u; i < V; i++) {
                double emp = (double)counts[i] / (double)N;
                tv += 0.5 * fabs(emp - p_ref[i]);
                if (p_ref[i] > 0.0) {
                    double exp_c = p_ref[i] * (double)N;
                    double diff = (double)counts[i] - exp_c;
                    chi2 += (diff * diff) / exp_c;
                } else {
                    CHECK(counts[i] == 0u);
                }
            }
            CHECK(tv < 0.015);
            CHECK(chi2 < 44.3);
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware Model Fixtures & Double-Precision CPU Reference
// ---------------------------------------------------------------------------

@interface BMSpecLayerW : NSObject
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
@implementation BMSpecLayerW
@end

@interface BMSpecModel : NSObject
@property(nonatomic, assign) bm_llm_w4a16_desc desc;
@property(nonatomic, strong) id<MTLBuffer> embedW;
@property(nonatomic, strong) id<MTLBuffer> embedS;
@property(nonatomic, strong) id<MTLBuffer> embedZ;
@property(nonatomic, strong) NSArray<BMSpecLayerW *> *layers;
@property(nonatomic, strong) id<MTLBuffer> normFinalW;
@property(nonatomic, strong) id<MTLBuffer> lmHeadW;
@property(nonatomic, strong) id<MTLBuffer> lmHeadS;
@property(nonatomic, strong) id<MTLBuffer> lmHeadZ;
@end
@implementation BMSpecModel
@end

@interface BMSpecStridedKV : NSObject
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *k;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *v;
@end
@implementation BMSpecStridedKV
@end

@interface BMSpecPagedKV : NSObject
@property(nonatomic, assign) bm_transformer_w4a16_paged_kv_desc pdesc;
@property(nonatomic, assign) bm_sdpa_paged_plan plan;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *kCache;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *vCache;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *kScales;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *vScales;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *kZeros;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *vZeros;
@property(nonatomic, strong) id<MTLBuffer> blockTables;
@property(nonatomic, strong) id<MTLBuffer> seqLens;
@end
@implementation BMSpecPagedKV
@end

// ---------------------------------------------------------------------------
// Whole-vocabulary nucleus filter
//
// build_filtered_probs_f32() orders the entire vocabulary whenever top_k = 0
// and top_p < 1, once per draft row, target row and bonus token, so a
// speculative step sorts a full row 2 * gamma + 1 times. It now sorts by a radix
// key instead of qsort, and this runs the stochastic verifier against a copy of
// the qsort implementation and requires the same tokens, the same counts and the
// same rng state. The nucleus filter was only ever covered at V = 4 before.
// ---------------------------------------------------------------------------

typedef struct ref_pair {
    float val;
    uint32_t idx;
} ref_pair;

static int ref_pair_cmp_desc(const void *pa, const void *pb)
{
    const ref_pair *a = pa;
    const ref_pair *b = pb;
    if (a->val > b->val) {
        return -1;
    }
    if (a->val < b->val) {
        return 1;
    }
    return (a->idx > b->idx) - (a->idx < b->idx);
}

static void ref_filtered_probs(const uint16_t *row, uint32_t v,
                               const bm_llm_sample_params *p, float *probs)
{
    memset(probs, 0, (size_t)v * sizeof *probs);
    float max_v = -INFINITY;
    uint32_t max_i = 0u;
    for (uint32_t i = 0u; i < v; i++) {
        float val = f16_to_f32(row[i]);
        if (i == 0u || val > max_v) {
            max_v = val;
            max_i = i;
        }
    }
    const uint32_t k = (p->top_k == 0u || p->top_k > v) ? v : p->top_k;
    if (k == 1u) {
        probs[max_i] = 1.0f;
        return;
    }
    const float inv_t = 1.0f / p->temperature;
    if (k == v && p->top_p >= 1.0f) {
        double sum_p = 0.0;
        for (uint32_t i = 0u; i < v; i++) {
            float w = expf((f16_to_f32(row[i]) - max_v) * inv_t);
            probs[i] = w;
            sum_p += (double)w;
        }
        const double inv_sum = 1.0 / sum_p;
        for (uint32_t i = 0u; i < v; i++) {
            probs[i] = (float)((double)probs[i] * inv_sum);
        }
        return;
    }

    ref_pair *cands = malloc((size_t)k * sizeof *cands);
    for (uint32_t i = 0u; i < k; i++) {
        cands[i] = (ref_pair){f16_to_f32(row[i]), i};
    }
    if (k < v) {
        for (uint32_t i = 0u; i < k; i++) {
            cands[i] = (ref_pair){f16_to_f32(row[i]), i};
        }
        for (uint32_t pos = k >> 1; pos > 0u; pos--) {
            uint32_t at = pos - 1u;
            ref_pair item = cands[at];
            for (;;) {
                uint32_t left = (at << 1) + 1u;
                if (left >= k) {
                    break;
                }
                uint32_t worst = left;
                uint32_t right = left + 1u;
                if (right < k && (cands[right].val < cands[left].val ||
                                  (cands[right].val == cands[left].val &&
                                   cands[right].idx > cands[left].idx))) {
                    worst = right;
                }
                if (!(cands[worst].val < item.val ||
                      (cands[worst].val == item.val &&
                       cands[worst].idx > item.idx))) {
                    break;
                }
                cands[at] = cands[worst];
                at = worst;
            }
            cands[at] = item;
        }
        for (uint32_t i = k; i < v; i++) {
            ref_pair cur = {f16_to_f32(row[i]), i};
            if (cands[0].val < cur.val ||
                (cands[0].val == cur.val && cands[0].idx > cur.idx)) {
                cands[0] = cur;
                uint32_t at = 0u;
                ref_pair item = cands[0];
                for (;;) {
                    uint32_t left = (at << 1) + 1u;
                    if (left >= k) {
                        break;
                    }
                    uint32_t worst = left;
                    uint32_t right = left + 1u;
                    if (right < k &&
                        (cands[right].val < cands[left].val ||
                         (cands[right].val == cands[left].val &&
                          cands[right].idx > cands[left].idx))) {
                        worst = right;
                    }
                    if (!(cands[worst].val < item.val ||
                          (cands[worst].val == item.val &&
                           cands[worst].idx > item.idx))) {
                        break;
                    }
                    cands[at] = cands[worst];
                    at = worst;
                }
                cands[at] = item;
            }
        }
    }
    qsort(cands, k, sizeof *cands, ref_pair_cmp_desc);

    const float top_v = cands[0].val;
    double total_sum = 0.0;
    for (uint32_t i = 0u; i < k; i++) {
        float w = expf((cands[i].val - top_v) * inv_t);
        cands[i].val = w;
        total_sum += (double)w;
    }
    const double p_thresh = (double)p->top_p * total_sum;
    double kept_sum = 0.0;
    uint32_t cut = 0u;
    for (uint32_t i = 0u; i < k; i++) {
        kept_sum += (double)cands[i].val;
        cut = i + 1u;
        if (kept_sum >= p_thresh) {
            break;
        }
    }
    const double inv_kept = 1.0 / kept_sum;
    for (uint32_t i = 0u; i < cut; i++) {
        probs[cands[i].idx] = (float)((double)cands[i].val * inv_kept);
    }
    free(cands);
}

static uint64_t ref_splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static double ref_uniform01(uint64_t *s)
{
    uint64_t r = ref_splitmix64(s);
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

static uint32_t ref_sample_from_probs(const float *probs, uint32_t v,
                                      double total_mass, double u)
{
    double target = u * total_mass;
    double acc = 0.0;
    uint32_t last_pos = 0u;
    for (uint32_t i = 0u; i < v; i++) {
        float p = probs[i];
        if (p > 0.0f) {
            last_pos = i;
            acc += (double)p;
            if (acc > target) {
                return i;
            }
        }
    }
    return last_pos;
}

// The rejection-sampling loop of bm_spec_verify_f16() with the qsort filter.
static bm_status ref_verify_f16(const uint32_t *draft_tokens,
                                const uint16_t *draft_logits_f16,
                                const uint16_t *target_logits_f16, uint32_t v,
                                uint32_t gamma,
                                const bm_llm_sample_params *sample,
                                uint64_t *rng_state, uint32_t *out_tokens,
                                uint32_t *n_accepted_out, uint32_t *n_emitted_out)
{
    float *q_prob = malloc((size_t)v * sizeof *q_prob);
    float *p_prob = malloc((size_t)v * sizeof *p_prob);
    uint32_t k = 0u;
    for (; k < gamma; k++) {
        ref_filtered_probs(draft_logits_f16 + (size_t)k * v, v, sample,
                           q_prob);
        ref_filtered_probs(target_logits_f16 + (size_t)k * v, v, sample,
                           p_prob);
        const uint32_t x = draft_tokens[k];
        const float qx = q_prob[x];
        const float px = p_prob[x];
        const double u = ref_uniform01(rng_state);
        if (qx > 0.0f && u * (double)qx <= (double)px) {
            out_tokens[k] = x;
            continue;
        }
        double z_sum = 0.0;
        double p_sum = 0.0;
        for (uint32_t i = 0u; i < v; i++) {
            float diff = p_prob[i] - q_prob[i];
            float r = diff > 0.0f ? diff : 0.0f;
            q_prob[i] = r;
            z_sum += (double)r;
            p_sum += (double)p_prob[i];
        }
        const double u2 = ref_uniform01(rng_state);
        out_tokens[k] = (z_sum > 0.0)
                            ? ref_sample_from_probs(q_prob, v, z_sum, u2)
                            : ref_sample_from_probs(p_prob, v, p_sum, u2);
        *n_accepted_out = k;
        *n_emitted_out = k + 1u;
        free(q_prob);
        free(p_prob);
        return BM_OK;
    }
    ref_filtered_probs(target_logits_f16 + (size_t)gamma * v, v, sample,
                       p_prob);
    double p_sum = 0.0;
    for (uint32_t i = 0u; i < v; i++) {
        p_sum += (double)p_prob[i];
    }
    const double ub = ref_uniform01(rng_state);
    out_tokens[gamma] = ref_sample_from_probs(p_prob, v, p_sum, ub);
    *n_accepted_out = gamma;
    *n_emitted_out = gamma + 1u;
    free(q_prob);
    free(p_prob);
    return BM_OK;
}

// Ties have to land inside the nucleus for the filter's order to be observable:
// an all-equal row (both signs of zero) and a four-value row both put the cut
// inside a tie group, and the other rows cover subnormals, a geometric tail and
// a plain uniform distribution.
static void fill_spec_row(uint16_t *row, size_t n, uint32_t dist, uint32_t seed)
{
    static const float four[4] = {3.25f, -1.0f, 0.0f, 7.5f};
    static const uint16_t ext[6] = {0x0001u, 0x8001u, 0x03FFu,
                                    0x0000u, 0x8000u, 0xBC00u};
    uint32_t st = seed | 1u;
    for (size_t i = 0u; i < n; i++) {
        switch (dist % 6u) {
        case 0u:
            row[i] = f32_to_f16(-6.0f +
                                12.0f * (float)(next_u32(&st) % 1024u) /
                                    1024.0f);
            break;
        case 1u:
            row[i] = (uint16_t)((i % 3u) == 0u ? 0x8000u : 0x0000u);
            break;
        case 2u:
            row[i] = f32_to_f16(four[next_u32(&st) % 4u]);
            break;
        case 3u:
            row[i] = ext[next_u32(&st) % 6u];
            break;
        case 4u:
            row[i] = f32_to_f16(-0.0625f * (float)(next_u32(&st) % 512u));
            break;
        default:
            row[i] = f32_to_f16(0.5f * (float)(next_u32(&st) % 4u));
            break;
        }
    }
    // A single clear maximum so the nucleus keeps more than one candidate.
    row[n / 2u] = f32_to_f16(6.0f);
}

static void test_verify_full_vocab_nucleus(void)
{
    static const uint32_t vocabs[2] = {4096u, 128256u};
    const uint32_t gamma = 3u;
    bm_llm_sample_params cfgs[3] = {
        {.temperature = 0.9f, .top_k = 0u, .top_p = 0.95f, .seed = 1u},
        {.temperature = 1.0f, .top_k = 0u, .top_p = 0.50f, .seed = 2u},
        {.temperature = 1.1f, .top_k = 0u, .top_p = 0.99f, .seed = 3u},
    };
    for (uint32_t vi = 0u; vi < 2u; vi++) {
        const uint32_t v = vocabs[vi];
        const uint32_t draws = (v > 4096u) ? 3u : 12u;
        uint16_t *dlog = malloc((size_t)gamma * v * sizeof *dlog);
        uint16_t *tlog = malloc((size_t)(gamma + 1u) * v * sizeof *tlog);
        CHECK(dlog != NULL && tlog != NULL);
        if (dlog == NULL || tlog == NULL) {
            free(dlog);
            free(tlog);
            continue;
        }
        for (uint32_t c = 0u; c < 3u; c++) {
            for (uint32_t d = 0u; d < draws; d++) {
                fill_spec_row(dlog, (size_t)gamma * v, c + d,
                              9000u + 31u * c + 7u * d);
                fill_spec_row(tlog, (size_t)(gamma + 1u) * v, c + d + 1u,
                              40000u + 31u * c + 7u * d);
                uint32_t dt[3];
                for (uint32_t g = 0u; g < gamma; g++) {
                    dt[g] = (5u + 97u * g + 13u * d) % v;
                }
                uint32_t out_lib[4] = {0u, 0u, 0u, 0u};
                uint32_t out_ref[4] = {0u, 0u, 0u, 0u};
                uint32_t acc_lib = 99u, emit_lib = 99u, acc_ref = 99u,
                         emit_ref = 99u;
                uint64_t rng_lib = 0xDEADBEEFCAFE1234ull + 17ull * d + c;
                uint64_t rng_ref = rng_lib;
                CHECK(bm_spec_verify_f16(dt, dlog, tlog, v, gamma, &cfgs[c],
                                         &rng_lib, out_lib, &acc_lib,
                                         &emit_lib) == BM_OK);
                CHECK(ref_verify_f16(dt, dlog, tlog, v, gamma, &cfgs[c],
                                     &rng_ref, out_ref, &acc_ref,
                                     &emit_ref) == BM_OK);
                CHECK(acc_lib == acc_ref);
                CHECK(emit_lib == emit_ref);
                CHECK(rng_lib == rng_ref);
                for (uint32_t g = 0u; g < 4u; g++) {
                    CHECK(out_lib[g] == out_ref[g]);
                }
            }
        }
        free(dlog);
        free(tlog);
    }
}

static BMSpecModel *make_spec_model(id<MTLDevice> dev,
                                    const bm_llm_w4a16_desc *d, int tied,
                                    uint32_t seed)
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
                           : (0.20f / ((float)H * sqrtf((float)L)));
    const float sc_i = d->layer.has_zeros
                           ? (0.06f / sqrtf((float)inter * (float)L))
                           : (0.20f / ((float)inter * sqrtf((float)L)));

    BMSpecModel *m = [BMSpecModel new];
    m.desc = *d;

    if (d->embed_is_w4a16) {
        m.embedW = [dev newBufferWithLength:bm_qgemm_w_bytes(V, H)
                                    options:MTLResourceStorageModeShared];
        m.embedS =
            [dev newBufferWithLength:bm_qgemm_scales_count(V, H, gs) * 2u
                             options:MTLResourceStorageModeShared];
        if (d->lm_head_has_zeros) {
            m.embedZ =
                [dev newBufferWithLength:bm_qgemm_zeros_bytes(V, H, gs)
                                 options:MTLResourceStorageModeShared];
        }
        fill_w4_random(m.embedW.contents, m.embedS.contents,
                       d->lm_head_has_zeros ? m.embedZ.contents : NULL, V, H,
                       gs, d->lm_head_has_zeros,
                       d->lm_head_has_zeros ? 0.08f : 0.04f, seed + 1u);
    } else {
        m.embedW = [dev newBufferWithLength:(size_t)V * H * 2u
                                    options:MTLResourceStorageModeShared];
        fill_f16_range(m.embedW.contents, (size_t)V * H, seed + 1u, -0.5f,
                       0.5f);
    }

    NSMutableArray<BMSpecLayerW *> *ls = [NSMutableArray arrayWithCapacity:L];
    for (uint32_t l = 0u; l < L; l++) {
        uint32_t ls_seed = seed + 100u * (l + 1u);
        BMSpecLayerW *lw = [BMSpecLayerW new];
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
    }
    m.layers = ls;

    m.normFinalW = [dev newBufferWithLength:(size_t)H * 2u
                                    options:MTLResourceStorageModeShared];
    fill_f16_range(m.normFinalW.contents, H, seed + 9001u, 0.75f, 1.25f);

    if (tied && d->embed_is_w4a16 && !d->lm_head_is_fp16) {
        m.lmHeadW = m.embedW;
        m.lmHeadS = m.embedS;
        m.lmHeadZ = m.embedZ;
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
                                            : (0.20f / (float)H),
                       seed + 9003u);
    }
    return m;
}

static BMSpecModel *clone_and_perturb_model(id<MTLDevice> dev, BMSpecModel *src,
                                            uint32_t flip_stride, uint32_t seed)
{
    bm_llm_w4a16_desc d = src.desc;
    BMSpecModel *m = make_spec_model(dev, &d, 0, seed);
    memcpy(m.embedW.contents, src.embedW.contents, src.embedW.length);
    if (m.embedS && src.embedS) {
        memcpy(m.embedS.contents, src.embedS.contents, src.embedS.length);
    }
    if (m.embedZ && src.embedZ) {
        memcpy(m.embedZ.contents, src.embedZ.contents, src.embedZ.length);
    }
    memcpy(m.normFinalW.contents, src.normFinalW.contents,
           src.normFinalW.length);
    memcpy(m.lmHeadW.contents, src.lmHeadW.contents, src.lmHeadW.length);
    if (m.lmHeadS && src.lmHeadS) {
        memcpy(m.lmHeadS.contents, src.lmHeadS.contents, src.lmHeadS.length);
    }
    if (m.lmHeadZ && src.lmHeadZ) {
        memcpy(m.lmHeadZ.contents, src.lmHeadZ.contents, src.lmHeadZ.length);
    }
    for (uint32_t l = 0u; l < d.num_layers; l++) {
        BMSpecLayerW *a = src.layers[l];
        BMSpecLayerW *b = m.layers[l];
        memcpy(b.normAttnW.contents, a.normAttnW.contents, a.normAttnW.length);
        memcpy(b.normFfnW.contents, a.normFfnW.contents, a.normFfnW.length);
        memcpy(b.qkvW.contents, a.qkvW.contents, a.qkvW.length);
        memcpy(b.qkvS.contents, a.qkvS.contents, a.qkvS.length);
        memcpy(b.oW.contents, a.oW.contents, a.oW.length);
        memcpy(b.oS.contents, a.oS.contents, a.oS.length);
        memcpy(b.guW.contents, a.guW.contents, a.guW.length);
        memcpy(b.guS.contents, a.guS.contents, a.guS.length);
        memcpy(b.dnW.contents, a.dnW.contents, a.dnW.length);
        memcpy(b.dnS.contents, a.dnS.contents, a.dnS.length);
        if (d.layer.has_zeros) {
            memcpy(b.qkvZ.contents, a.qkvZ.contents, a.qkvZ.length);
            memcpy(b.oZ.contents, a.oZ.contents, a.oZ.length);
            memcpy(b.guZ.contents, a.guZ.contents, a.guZ.length);
            memcpy(b.dnZ.contents, a.dnZ.contents, a.dnZ.length);
        }
    }
    // Perturb a deterministic fraction of LM head bytes to induce mixed
    // partial acceptance (~30%-70%) while sharing structure with target
    if (flip_stride > 0u) {
        uint8_t *p = m.lmHeadW.contents;
        for (size_t i = 0u; i < m.lmHeadW.length; i += flip_stride) {
            p[i] ^= 0x11u;
        }
    }
    return m;
}

static void bind_weights(BMSpecModel *m, bm_transformer_w4a16_weights *lw_arr,
                         bm_llm_w4a16_weights *w_out)
{
    for (uint32_t l = 0u; l < m.desc.num_layers; l++) {
        BMSpecLayerW *b = m.layers[l];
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
}

static BMSpecStridedKV *make_strided_kv(id<MTLDevice> dev,
                                        const bm_llm_w4a16_desc *d)
{
    BMSpecStridedKV *kv = [BMSpecStridedKV new];
    kv.k = [NSMutableArray arrayWithCapacity:d->num_layers];
    kv.v = [NSMutableArray arrayWithCapacity:d->num_layers];
    const size_t bytes = (size_t)d->layer.heads_kv * d->layer.max_seq_len *
                         d->layer.head_dim * 2u;
    for (uint32_t l = 0u; l < d->num_layers; l++) {
        id<MTLBuffer> kb =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> vb =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        // Poison with NaN to prove uninitialized/rolled-back slots are never read
        uint16_t *kp = kb.contents;
        uint16_t *vp = vb.contents;
        for (size_t i = 0u; i < bytes / 2u; i++) {
            kp[i] = 0x7e00u;
            vp[i] = 0x7e00u;
        }
        [kv.k addObject:kb];
        [kv.v addObject:vb];
    }
    return kv;
}

static void bind_strided_kv(BMSpecStridedKV *kv, uint32_t num_layers,
                            void **k_arr, void **v_arr,
                            bm_llm_w4a16_kv_cache *out)
{
    for (uint32_t l = 0u; l < num_layers; l++) {
        k_arr[l] = (__bridge void *)kv.k[l];
        v_arr[l] = (__bridge void *)kv.v[l];
    }
    out->k = k_arr;
    out->v = v_arr;
}

static BMSpecPagedKV *make_paged_kv(id<MTLDevice> dev,
                                    const bm_llm_w4a16_desc *d,
                                    bm_sdpa_kv_format fmt, uint32_t kv_gs,
                                    int kv_hz, uint32_t block_size,
                                    uint32_t max_seq_kv, uint32_t seed)
{
    const uint32_t mbps = (max_seq_kv + block_size - 1u) / block_size;
    const uint32_t num_blocks = mbps + 4u; // 4 extra NaN-poisoned spare blocks
    BMSpecPagedKV *kv = [BMSpecPagedKV new];
    bm_transformer_w4a16_paged_kv_desc pd = {
        .batch = 1u,
        .seq_q = 1u,
        .max_seq_kv = max_seq_kv,
        .block_size = block_size,
        .num_blocks = num_blocks,
        .max_blocks_per_seq = mbps,
        .kv_format = fmt,
        .kv_group_size = kv_gs,
        .kv_has_zeros = kv_hz,
    };
    kv.pdesc = pd;
    bm_sdpa_paged_plan plan = {0};
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&d->layer, &pd, &plan) ==
          BM_OK);
    kv.plan = plan;

    kv.kCache = [NSMutableArray arrayWithCapacity:d->num_layers];
    kv.vCache = [NSMutableArray arrayWithCapacity:d->num_layers];
    kv.kScales = [NSMutableArray arrayWithCapacity:d->num_layers];
    kv.vScales = [NSMutableArray arrayWithCapacity:d->num_layers];
    kv.kZeros = [NSMutableArray arrayWithCapacity:d->num_layers];
    kv.vZeros = [NSMutableArray arrayWithCapacity:d->num_layers];

    for (uint32_t l = 0u; l < d->num_layers; l++) {
        id<MTLBuffer> kc =
            [dev newBufferWithLength:plan.k_cache_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> vc =
            [dev newBufferWithLength:plan.v_cache_bytes
                             options:MTLResourceStorageModeShared];
        if (fmt == BM_SDPA_KV_NATIVE) {
            uint16_t *kp = kc.contents, *vp = vc.contents;
            for (size_t i = 0u; i < plan.k_cache_bytes / 2u; i++) {
                kp[i] = 0x7e00u;
                vp[i] = 0x7e00u;
            }
        } else {
            memset(kc.contents, 0xA5, plan.k_cache_bytes);
            memset(vc.contents, 0x5A, plan.v_cache_bytes);
        }
        [kv.kCache addObject:kc];
        [kv.vCache addObject:vc];

        if (fmt != BM_SDPA_KV_NATIVE) {
            id<MTLBuffer> ks =
                [dev newBufferWithLength:plan.k_scale_bytes
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> vs =
                [dev newBufferWithLength:plan.v_scale_bytes
                                 options:MTLResourceStorageModeShared];
            // Poison scales with NaN so reading any unwritten/rolled-back slot
            // immediately yields NaN!
            uint16_t *ksp = ks.contents, *vsp = vs.contents;
            for (size_t i = 0u; i < plan.k_scale_bytes / 2u; i++) {
                ksp[i] = 0x7e00u;
                vsp[i] = 0x7e00u;
            }
            [kv.kScales addObject:ks];
            [kv.vScales addObject:vs];
            if (kv_hz) {
                id<MTLBuffer> kz =
                    [dev newBufferWithLength:plan.k_zero_bytes
                                     options:MTLResourceStorageModeShared];
                id<MTLBuffer> vz =
                    [dev newBufferWithLength:plan.v_zero_bytes
                                     options:MTLResourceStorageModeShared];
                memset(kz.contents, 0x77, plan.k_zero_bytes);
                memset(vz.contents, 0x88, plan.v_zero_bytes);
                [kv.kZeros addObject:kz];
                [kv.vZeros addObject:vz];
            }
        }
    }

    kv.blockTables =
        [dev newBufferWithLength:plan.block_table_bytes
                         options:MTLResourceStorageModeShared];
    kv.seqLens = [dev newBufferWithLength:plan.seq_lens_bytes
                                  options:MTLResourceStorageModeShared];
    *(uint32_t *)kv.seqLens.contents = 0u;

    // Shuffled physical page table across num_blocks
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
    memcpy(kv.blockTables.contents, perm, (size_t)mbps * sizeof(uint32_t));
    free(perm);
    return kv;
}

static void bind_paged_kv(BMSpecPagedKV *kv, uint32_t num_layers, void **kc,
                          void **vc, void **ks, void **vs, void **kz, void **vz,
                          bm_llm_w4a16_paged_kv_cache *out)
{
    for (uint32_t l = 0u; l < num_layers; l++) {
        kc[l] = (__bridge void *)kv.kCache[l];
        vc[l] = (__bridge void *)kv.vCache[l];
        if (kv.pdesc.kv_format != BM_SDPA_KV_NATIVE) {
            ks[l] = (__bridge void *)kv.kScales[l];
            vs[l] = (__bridge void *)kv.vScales[l];
            if (kv.pdesc.kv_has_zeros) {
                kz[l] = (__bridge void *)kv.kZeros[l];
                vz[l] = (__bridge void *)kv.vZeros[l];
            }
        }
    }
    *out = (bm_llm_w4a16_paged_kv_cache){
        .k_cache = kc,
        .v_cache = vc,
        .k_scales = (kv.pdesc.kv_format != BM_SDPA_KV_NATIVE) ? ks : NULL,
        .v_scales = (kv.pdesc.kv_format != BM_SDPA_KV_NATIVE) ? vs : NULL,
        .k_zeros = (kv.pdesc.kv_format != BM_SDPA_KV_NATIVE &&
                    kv.pdesc.kv_has_zeros)
                       ? kz
                       : NULL,
        .v_zeros = (kv.pdesc.kv_format != BM_SDPA_KV_NATIVE &&
                    kv.pdesc.kv_has_zeros)
                       ? vz
                       : NULL,
        .block_tables = (__bridge void *)kv.blockTables,
        .seq_lens = (__bridge void *)kv.seqLens,
        .pos_offsets = NULL,
    };
}

// Standalone sequential paged target reference (exact baseline for paged tests)
static void run_standalone_paged_target(id<MTLDevice> dev,
                                        id<MTLCommandQueue> q, BMSpecModel *m,
                                        BMSpecPagedKV *kv,
                                        const uint32_t *prompt,
                                        uint32_t prompt_len,
                                        uint32_t max_new_tokens,
                                        uint32_t *out_tokens)
{
    bm_llm_w4a16 *llm = NULL;
    bm_llm_w4a16_desc md = m.desc;
    CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &md,
                              &llm, NULL, 0u) == BM_OK);
    bm_transformer_w4a16_weights lw[16];
    bm_llm_w4a16_weights w;
    bind_weights(m, lw, &w);
    void *kc[16], *vc[16], *ks[16], *vs[16], *kz[16], *vz[16];
    bm_llm_w4a16_paged_kv_cache pkv;
    bind_paged_kv(kv, md.num_layers, kc, vc, ks, vs, kz, vz, &pkv);

    bm_transformer_w4a16_paged_kv_desc pd = kv.pdesc;
    uint32_t tok = 0u;
    // Prefill prompt in chunks of <= 16
    for (uint32_t off = 0u; off < prompt_len; off += 16u) {
        uint32_t c = prompt_len - off;
        if (c > 16u) {
            c = 16u;
        }
        pd.seq_q = c;
        *(uint32_t *)kv.seqLens.contents = off + c;
        CHECK(bm_llm_w4a16_paged_forward(llm, &w, &pkv, prompt + off, &pd, 1,
                                         NULL, &tok, NULL) == BM_OK);
    }
    out_tokens[0] = tok;
    pd.seq_q = 1u;
    for (uint32_t s = 1u; s < max_new_tokens; s++) {
        *(uint32_t *)kv.seqLens.contents = prompt_len + s;
        uint32_t nxt = 0u;
        CHECK(bm_llm_w4a16_paged_forward(llm, &w, &pkv, &tok, &pd, 1, NULL,
                                         &nxt, NULL) == BM_OK);
        tok = nxt;
        out_tokens[s] = tok;
    }
    bm_llm_w4a16_free(llm);
}

// Pure double-precision CPU reference for multi-layer W4A16 forward logits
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
                    sum += ar[k0 + j] * (double)(s16 * (_Float16)(q0 - zp)) +
                           ar[k0 + j + 1u] *
                               (double)(s16 * (_Float16)(q1 - zp));
                }
            }
            cr[col] = sum;
        }
    }
}

static void ref_llm_strided_f64(BMSpecModel *m, BMSpecStridedKV *kv_init,
                                const uint32_t *tokens, uint32_t seq_q,
                                uint32_t pos_offset, double *logits_out)
{
    const bm_llm_w4a16_desc d = m.desc;
    const uint32_t H = d.layer.hidden_dim;
    const uint32_t inter = d.layer.intermediate_dim;
    const uint32_t Hq = d.layer.heads_q;
    const uint32_t Hkv = d.layer.heads_kv;
    const uint32_t D = d.layer.head_dim;
    const uint32_t hd = D / 2u;
    const uint32_t gs = d.layer.group_size;
    const uint32_t V = d.vocab_size;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    const uint32_t seq_kv = pos_offset + seq_q;
    const uint32_t g_ratio = Hq / Hkv;

    double *h_cur = malloc((size_t)seq_q * H * sizeof(double));
    double *h_nxt = malloc((size_t)seq_q * H * sizeof(double));
    double *h1 = malloc((size_t)seq_q * H * sizeof(double));
    double *qkv = malloc((size_t)seq_q * n_qkv * sizeof(double));
    double *q = malloc((size_t)Hq * seq_q * D * sizeof(double));
    double *k_full = malloc((size_t)Hkv * seq_kv * D * sizeof(double));
    double *v_full = malloc((size_t)Hkv * seq_kv * D * sizeof(double));
    double *attn = malloc((size_t)seq_q * H * sizeof(double));
    double *o_out = malloc((size_t)seq_q * H * sizeof(double));
    double *res_mid = malloc((size_t)seq_q * H * sizeof(double));
    double *gu = malloc((size_t)seq_q * n_gu * sizeof(double));
    double *ffn = malloc((size_t)seq_q * inter * sizeof(double));
    double *dn_out = malloc((size_t)seq_q * H * sizeof(double));
    double *scores = malloc((size_t)seq_kv * sizeof(double));

    // Embedding
    const uint32_t ng_h = H / gs;
    const uint8_t *ew = m.embedW.contents;
    const uint16_t *es = m.embedS.contents;
    const uint8_t *ez = m.embedZ ? m.embedZ.contents : NULL;
    for (uint32_t s = 0u; s < seq_q; s++) {
        uint32_t tok = tokens[s];
        double *dst = h_cur + (size_t)s * H;
        for (uint32_t g = 0u; g < ng_h; g++) {
            _Float16 s16;
            memcpy(&s16, &es[(size_t)tok * ng_h + g], 2);
            int zp = 0;
            if (ez != NULL) {
                size_t zi = (size_t)tok * ng_h + g;
                zp = (zi & 1u) ? ((ez[zi >> 1] >> 4) & 0xFu)
                               : (ez[zi >> 1] & 0xFu);
            }
            const uint8_t *wr = ew + (size_t)tok * (H / 2u);
            for (uint32_t j = 0u; j < gs; j += 2u) {
                uint8_t b = wr[(g * gs + j) >> 1];
                dst[g * gs + j] = (double)(s16 * (_Float16)((int)(b & 0xFu) - zp));
                dst[g * gs + j + 1u] =
                    (double)(s16 * (_Float16)((int)((b >> 4) & 0xFu) - zp));
            }
        }
    }

    double inv_freq[64];
    for (uint32_t j = 0u; j < hd; j++) {
        inv_freq[j] =
            pow((double)d.layer.rope_theta, -2.0 * (double)j / (double)D);
    }

    for (uint32_t l = 0u; l < d.num_layers; l++) {
        BMSpecLayerW *lw = m.layers[l];
        const uint16_t *n1 = lw.normAttnW.contents;
        const uint16_t *n2 = lw.normFfnW.contents;
        for (uint32_t r = 0u; r < seq_q; r++) {
            double ss = 0.0;
            for (uint32_t j = 0u; j < H; j++) {
                double v = h_cur[(size_t)r * H + j];
                ss += v * v;
            }
            double inv = 1.0 / sqrt(ss / (double)H + (double)d.layer.eps);
            for (uint32_t j = 0u; j < H; j++) {
                h1[(size_t)r * H + j] =
                    h_cur[(size_t)r * H + j] * inv * (double)f16_to_f32(n1[j]);
            }
        }
        ref_w4_matmul_f64(h1, seq_q, n_qkv, H, gs, lw.qkvW.contents,
                          lw.qkvS.contents, lw.qkvZ ? lw.qkvZ.contents : NULL,
                          qkv);

        const uint16_t *kin = kv_init.k[l].contents;
        const uint16_t *vin = kv_init.v[l].contents;
        for (uint32_t h = 0u; h < Hkv; h++) {
            for (uint32_t t = 0u; t < pos_offset; t++) {
                size_t si = ((size_t)h * d.layer.max_seq_len + t) * D;
                size_t di = ((size_t)h * seq_kv + t) * D;
                for (uint32_t c = 0u; c < D; c++) {
                    k_full[di + c] = (double)f16_to_f32(kin[si + c]);
                    v_full[di + c] = (double)f16_to_f32(vin[si + c]);
                }
            }
        }
        for (uint32_t s = 0u; s < seq_q; s++) {
            uint32_t p = pos_offset + s;
            for (uint32_t h = 0u; h < Hq; h++) {
                const double *src = qkv + (size_t)s * n_qkv + (size_t)h * D;
                double *dst = q + ((size_t)h * seq_q + s) * D;
                for (uint32_t j = 0u; j < hd; j++) {
                    double ang = (double)p * inv_freq[j];
                    double cv = cos(ang), sv = sin(ang);
                    dst[j] = src[j] * cv - src[hd + j] * sv;
                    dst[hd + j] = src[hd + j] * cv + src[j] * sv;
                }
            }
            for (uint32_t h = 0u; h < Hkv; h++) {
                const double *ksrc =
                    qkv + (size_t)s * n_qkv + (size_t)(Hq + h) * D;
                const double *vsrc =
                    qkv + (size_t)s * n_qkv + (size_t)(Hq + Hkv + h) * D;
                double *kd = k_full + ((size_t)h * seq_kv + p) * D;
                double *vd = v_full + ((size_t)h * seq_kv + p) * D;
                for (uint32_t j = 0u; j < hd; j++) {
                    double ang = (double)p * inv_freq[j];
                    double cv = cos(ang), sv = sin(ang);
                    kd[j] = ksrc[j] * cv - ksrc[hd + j] * sv;
                    kd[hd + j] = ksrc[hd + j] * cv + ksrc[j] * sv;
                }
                memcpy(vd, vsrc, (size_t)D * sizeof(double));
            }
        }

        const double scale = 1.0 / sqrt((double)D);
        memset(attn, 0, (size_t)seq_q * H * sizeof(double));
        for (uint32_t h = 0u; h < Hq; h++) {
            uint32_t kh = h / g_ratio;
            for (uint32_t qi = 0u; qi < seq_q; qi++) {
                uint32_t lim = pos_offset + qi + 1u;
                const double *qr = q + ((size_t)h * seq_q + qi) * D;
                double mx = -INFINITY;
                for (uint32_t j = 0u; j < lim; j++) {
                    const double *kr = k_full + ((size_t)kh * seq_kv + j) * D;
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
                    const double *vr = v_full + ((size_t)kh * seq_kv + j) * D;
                    for (uint32_t c = 0u; c < D; c++) {
                        ao[c] += wt * vr[c];
                    }
                }
            }
        }

        ref_w4_matmul_f64(attn, seq_q, H, H, gs, lw.oW.contents, lw.oS.contents,
                          lw.oZ ? lw.oZ.contents : NULL, o_out);
        for (uint32_t r = 0u; r < seq_q; r++) {
            double ss = 0.0;
            for (uint32_t j = 0u; j < H; j++) {
                double v = h_cur[(size_t)r * H + j] + o_out[(size_t)r * H + j];
                res_mid[(size_t)r * H + j] = v;
                ss += v * v;
            }
            double inv = 1.0 / sqrt(ss / (double)H + (double)d.layer.eps);
            for (uint32_t j = 0u; j < H; j++) {
                h1[(size_t)r * H + j] =
                    res_mid[(size_t)r * H + j] * inv * (double)f16_to_f32(n2[j]);
            }
        }
        ref_w4_matmul_f64(h1, seq_q, n_gu, H, gs, lw.guW.contents,
                          lw.guS.contents, lw.guZ ? lw.guZ.contents : NULL, gu);
        for (uint32_t r = 0u; r < seq_q; r++) {
            for (uint32_t j = 0u; j < inter; j++) {
                double gv = gu[(size_t)r * n_gu + j];
                double uv = gu[(size_t)r * n_gu + inter + j];
                ffn[(size_t)r * inter + j] = (gv / (1.0 + exp(-gv))) * uv;
            }
        }
        ref_w4_matmul_f64(ffn, seq_q, H, inter, gs, lw.dnW.contents,
                          lw.dnS.contents, lw.dnZ ? lw.dnZ.contents : NULL,
                          dn_out);
        for (size_t i = 0u; i < (size_t)seq_q * H; i++) {
            h_nxt[i] = res_mid[i] + dn_out[i];
        }
        double *tmp = h_cur;
        h_cur = h_nxt;
        h_nxt = tmp;
    }

    const uint16_t *nfp = m.normFinalW.contents;
    for (uint32_t r = 0u; r < seq_q; r++) {
        double ss = 0.0;
        for (uint32_t j = 0u; j < H; j++) {
            double v = h_cur[(size_t)r * H + j];
            ss += v * v;
        }
        double inv = 1.0 / sqrt(ss / (double)H + (double)d.layer.eps);
        for (uint32_t j = 0u; j < H; j++) {
            h1[(size_t)r * H + j] =
                h_cur[(size_t)r * H + j] * inv * (double)f16_to_f32(nfp[j]);
        }
    }
    ref_w4_matmul_f64(h1, seq_q, V, H, gs, m.lmHeadW.contents,
                      m.lmHeadS.contents,
                      m.lmHeadZ ? m.lmHeadZ.contents : NULL, logits_out);

    free(h_cur);
    free(h_nxt);
    free(h1);
    free(qkv);
    free(q);
    free(k_full);
    free(v_full);
    free(attn);
    free(o_out);
    free(res_mid);
    free(gu);
    free(ffn);
    free(dn_out);
    free(scores);
}

// ---------------------------------------------------------------------------
// Hardware Tests
// ---------------------------------------------------------------------------

static void test_hw_strided_greedy_equivalence(id<MTLDevice> dev,
                                               id<MTLCommandQueue> q)
{
    const uint32_t prompt[6] = {12u, 45u, 7u, 199u, 3u, 88u};

    // Case A: 100% accept (identical draft & target, gamma = 4, max_new = 15,
    // exercising multi-step fused seq_q = 2 draft KV sync!)
    {
        bm_llm_w4a16_desc md =
            make_valid_llm_desc(2u, 256u, 512u, 4u, 2u, 64u, 64u, 257u, 64u);
        BMSpecModel *target = make_spec_model(dev, &md, 1, 1001u);
        BMSpecStridedKV *t_ref_kv = make_strided_kv(dev, &md);
        BMSpecStridedKV *t_spec_kv = make_strided_kv(dev, &md);
        BMSpecStridedKV *d_spec_kv = make_strided_kv(dev, &md);

        bm_transformer_w4a16_weights tlw[4];
        bm_llm_w4a16_weights tw;
        bind_weights(target, tlw, &tw);
        void *rk[4], *rv[4], *tk[4], *tv[4], *dk[4], *dv[4];
        bm_llm_w4a16_kv_cache ref_kv, t_kv, d_kv;
        bind_strided_kv(t_ref_kv, md.num_layers, rk, rv, &ref_kv);
        bind_strided_kv(t_spec_kv, md.num_layers, tk, tv, &t_kv);
        bind_strided_kv(d_spec_kv, md.num_layers, dk, dv, &d_kv);

        uint32_t ref_toks[15] = {0}, spec_toks[15] = {0};
        bm_llm_w4a16 *standalone = NULL;
        CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &md,
                                  &standalone, NULL, 0u) == BM_OK);
        CHECK(bm_llm_w4a16_generate(standalone, &tw, &ref_kv, prompt, 6u, 15u,
                                    NULL, BM_LLM_GPU, ref_toks, NULL,
                                    NULL) == BM_OK);
        bm_llm_w4a16_free(standalone);

        bm_spec_decode_w4a16_desc sd = {
            .draft = md,
            .target = md,
            .max_gamma = 6u,
            .initial_gamma = 4u,
            .adaptive_gamma = 0,
        };
        bm_spec_decode_w4a16 *spec = NULL;
        CHECK(bm_spec_decode_w4a16_create((__bridge void *)dev,
                                          (__bridge void *)q, &sd, &spec, NULL,
                                          0u) == BM_OK);
        bm_spec_decode_w4a16_stats stats = {0};
        CHECK(bm_spec_decode_w4a16_generate(spec, &tw, &d_kv, &tw, &t_kv,
                                            prompt, 6u, 15u, NULL, BM_LLM_GPU,
                                            spec_toks, &stats) == BM_OK);
        CHECK(memcmp(ref_toks, spec_toks, sizeof ref_toks) == 0);
        CHECK(stats.emitted_tokens == 14u);
        CHECK(stats.accepted_tokens == stats.draft_tokens);
        CHECK(stats.steps == 3u && stats.bonus_tokens == 3u);
        CHECK(stats.gpu_ns > 0.0 && stats.decode_ns > 0.0);

        // Adaptive gamma climbing monotonically on 100% accept (2 -> 3 -> 4 -> 5)
        bm_spec_decode_w4a16_desc sd_ad = sd;
        sd_ad.initial_gamma = 2u;
        sd_ad.max_gamma = 6u;
        sd_ad.adaptive_gamma = 1;
        bm_spec_decode_w4a16 *spec_ad = NULL;
        CHECK(bm_spec_decode_w4a16_create((__bridge void *)dev,
                                          (__bridge void *)q, &sd_ad, &spec_ad,
                                          NULL, 0u) == BM_OK);
        BMSpecStridedKV *t_ad_kv = make_strided_kv(dev, &md);
        BMSpecStridedKV *d_ad_kv = make_strided_kv(dev, &md);
        bind_strided_kv(t_ad_kv, md.num_layers, tk, tv, &t_kv);
        bind_strided_kv(d_ad_kv, md.num_layers, dk, dv, &d_kv);
        bm_spec_decode_w4a16_stats ad_stats = {0};
        uint32_t ad_toks[15] = {0};
        CHECK(bm_spec_decode_w4a16_generate(spec_ad, &tw, &d_kv, &tw, &t_kv,
                                            prompt, 6u, 15u, NULL, BM_LLM_GPU,
                                            ad_toks, &ad_stats) == BM_OK);
        CHECK(memcmp(ref_toks, ad_toks, sizeof ref_toks) == 0);
        // Step 1: g=2 -> emits 3 (cur=3), Step 2: g=3 -> emits 4 (cur=4),
        // Step 3: g=4 -> emits 5 (cur=5), Step 4: rem=2 -> eff_g=1 -> emits 2
        CHECK(ad_stats.steps == 4u && ad_stats.draft_tokens == 10u &&
              ad_stats.accepted_tokens == 10u);

        bm_spec_decode_w4a16_free(spec_ad);
        bm_spec_decode_w4a16_free(spec);
    }

    // Case B: Mixed/partial accept + 0% accept orthogonal draft, adaptive 0 & 1
    {
        bm_llm_w4a16_desc md =
            make_valid_llm_desc(2u, 256u, 512u, 4u, 2u, 64u, 64u, 257u, 64u);
        BMSpecModel *target = make_spec_model(dev, &md, 0, 2001u);
        BMSpecModel *draft_mix = clone_and_perturb_model(dev, target, 37u, 2002u);
        BMSpecModel *draft_orth = make_spec_model(dev, &md, 0, 9999u);

        bm_transformer_w4a16_weights tlw[4], dlw[4], olw[4];
        bm_llm_w4a16_weights tw, dw, ow;
        bind_weights(target, tlw, &tw);
        bind_weights(draft_mix, dlw, &dw);
        bind_weights(draft_orth, olw, &ow);

        BMSpecStridedKV *ref_kv_o = make_strided_kv(dev, &md);
        void *rk[4], *rv[4], *tk[4], *tv[4], *dk[4], *dv[4];
        bm_llm_w4a16_kv_cache ref_kv, t_kv, d_kv;
        bind_strided_kv(ref_kv_o, md.num_layers, rk, rv, &ref_kv);

        uint32_t ref_toks[16] = {0};
        bm_llm_w4a16 *standalone = NULL;
        CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &md,
                                  &standalone, NULL, 0u) == BM_OK);
        CHECK(bm_llm_w4a16_generate(standalone, &tw, &ref_kv, prompt, 6u, 16u,
                                    NULL, BM_LLM_GPU, ref_toks, NULL,
                                    NULL) == BM_OK);
        bm_llm_w4a16_free(standalone);

        for (int adapt = 0; adapt <= 1; adapt++) {
            bm_spec_decode_w4a16_desc sd = {
                .draft = md,
                .target = md,
                .max_gamma = 6u,
                .initial_gamma = 4u,
                .adaptive_gamma = adapt,
            };
            bm_spec_decode_w4a16 *spec = NULL;
            CHECK(bm_spec_decode_w4a16_create((__bridge void *)dev,
                                              (__bridge void *)q, &sd, &spec,
                                              NULL, 0u) == BM_OK);

            // Mixed draft
            BMSpecStridedKV *tkv_o = make_strided_kv(dev, &md);
            BMSpecStridedKV *dkv_o = make_strided_kv(dev, &md);
            bind_strided_kv(tkv_o, md.num_layers, tk, tv, &t_kv);
            bind_strided_kv(dkv_o, md.num_layers, dk, dv, &d_kv);
            uint32_t got[16] = {0};
            bm_spec_decode_w4a16_stats st_m = {0};
            CHECK(bm_spec_decode_w4a16_generate(spec, &dw, &d_kv, &tw, &t_kv,
                                                prompt, 6u, 16u, NULL,
                                                BM_LLM_GPU, got,
                                                &st_m) == BM_OK);
            CHECK(memcmp(ref_toks, got, sizeof ref_toks) == 0);
            CHECK(st_m.emitted_tokens == 15u &&
                  st_m.accepted_tokens + st_m.steps == 15u);

            // Orthogonal draft (~0% acceptance)
            tkv_o = make_strided_kv(dev, &md);
            dkv_o = make_strided_kv(dev, &md);
            bind_strided_kv(tkv_o, md.num_layers, tk, tv, &t_kv);
            bind_strided_kv(dkv_o, md.num_layers, dk, dv, &d_kv);
            bm_spec_decode_w4a16_stats st_o = {0};
            CHECK(bm_spec_decode_w4a16_generate(spec, &ow, &d_kv, &tw, &t_kv,
                                                prompt, 6u, 16u, NULL,
                                                BM_LLM_GPU, got,
                                                &st_o) == BM_OK);
            CHECK(memcmp(ref_toks, got, sizeof ref_toks) == 0);
            if (adapt) {
                // Adaptive gamma drops from 4 -> 3 -> 2 -> 1 on zero accepts,
                // using strictly fewer draft tokens than fixed gamma = 4
                CHECK(st_o.draft_tokens < 4u * st_o.steps);
            }
            bm_spec_decode_w4a16_free(spec);
        }
    }

    // Case C: Heterogeneous draft & target architectures
    // Draft: L=2, H=128, I=256, Hq=2, Hkv=1, D=64, gs=32, interleaved, sym
    // Target: L=3, H=256, I=512, Hq=2, Hkv=1, D=128, gs=64, half-split, affine
    {
        bm_llm_w4a16_desc dd =
            make_valid_llm_desc(2u, 128u, 256u, 2u, 1u, 64u, 32u, 513u, 64u);
        dd.layer.rope_layout = BM_ROPE_INTERLEAVED;
        dd.layer.has_zeros = 0;
        dd.embed_is_w4a16 = 0;
        dd.lm_head_has_zeros = 0;
        dd.lm_head_is_fp16 = 0;

        bm_llm_w4a16_desc td =
            make_valid_llm_desc(3u, 256u, 512u, 2u, 1u, 128u, 64u, 513u, 64u);

        BMSpecModel *draft = make_spec_model(dev, &dd, 0, 3001u);
        BMSpecModel *target = make_spec_model(dev, &td, 1, 3002u);

        bm_transformer_w4a16_weights dlw[4], tlw[4];
        bm_llm_w4a16_weights dw, tw;
        bind_weights(draft, dlw, &dw);
        bind_weights(target, tlw, &tw);

        BMSpecStridedKV *ref_kv_o = make_strided_kv(dev, &td);
        BMSpecStridedKV *t_kv_o = make_strided_kv(dev, &td);
        BMSpecStridedKV *d_kv_o = make_strided_kv(dev, &dd);
        void *rk[4], *rv[4], *tk[4], *tv[4], *dk[4], *dv[4];
        bm_llm_w4a16_kv_cache ref_kv, t_kv, d_kv;
        bind_strided_kv(ref_kv_o, td.num_layers, rk, rv, &ref_kv);
        bind_strided_kv(t_kv_o, td.num_layers, tk, tv, &t_kv);
        bind_strided_kv(d_kv_o, dd.num_layers, dk, dv, &d_kv);

        uint32_t ref_toks[16] = {0}, got_toks[16] = {0};
        bm_llm_w4a16 *standalone = NULL;
        CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &td,
                                  &standalone, NULL, 0u) == BM_OK);
        CHECK(bm_llm_w4a16_generate(standalone, &tw, &ref_kv, prompt, 6u, 16u,
                                    NULL, BM_LLM_GPU, ref_toks, NULL,
                                    NULL) == BM_OK);
        bm_llm_w4a16_free(standalone);

        bm_spec_decode_w4a16_desc sd = {
            .draft = dd,
            .target = td,
            .max_gamma = 4u,
            .initial_gamma = 4u,
            .adaptive_gamma = 0,
        };
        bm_spec_decode_w4a16 *spec = NULL;
        CHECK(bm_spec_decode_w4a16_create((__bridge void *)dev,
                                          (__bridge void *)q, &sd, &spec, NULL,
                                          0u) == BM_OK);
        CHECK(bm_spec_decode_w4a16_generate(spec, &dw, &d_kv, &tw, &t_kv,
                                            prompt, 6u, 16u, NULL, BM_LLM_GPU,
                                            got_toks, NULL) == BM_OK);
        CHECK(memcmp(ref_toks, got_toks, sizeof ref_toks) == 0);
        bm_spec_decode_w4a16_free(spec);
    }

    // Case D: Boundary cases (max_new_tokens = 1, non-multiples of gamma + 1,
    // exact max_seq_len ceiling, and gamma = BM_SPEC_MAX_GAMMA = 16)
    {
        const uint32_t max_seq = 24u;
        bm_llm_w4a16_desc md = make_valid_llm_desc(2u, 128u, 256u, 2u, 1u, 64u,
                                                   64u, 137u, max_seq);
        BMSpecModel *target = make_spec_model(dev, &md, 1, 4001u);
        bm_transformer_w4a16_weights tlw[4];
        bm_llm_w4a16_weights tw;
        bind_weights(target, tlw, &tw);

        bm_llm_w4a16 *standalone = NULL;
        CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &md,
                                  &standalone, NULL, 0u) == BM_OK);
        bm_spec_decode_w4a16_desc sd = {
            .draft = md,
            .target = md,
            .max_gamma = BM_SPEC_MAX_GAMMA,
            .initial_gamma = 4u,
            .adaptive_gamma = 0,
        };
        bm_spec_decode_w4a16 *spec = NULL;
        CHECK(bm_spec_decode_w4a16_create((__bridge void *)dev,
                                          (__bridge void *)q, &sd, &spec, NULL,
                                          0u) == BM_OK);

        // prompt_len = 6 (< vocab_size 137), max_seq = 24 -> max_new <= 19
        const uint32_t prompt_d[6] = {12u, 45u, 7u, 99u, 3u, 88u};
        const uint32_t lens[4] = {1u, 7u, 13u, 19u};
        for (int li = 0; li < 4; li++) {
            uint32_t nt = lens[li];
            uint32_t ref_t[20] = {0}, got_t[20] = {0};
            BMSpecStridedKV *rkv = make_strided_kv(dev, &md);
            BMSpecStridedKV *tkv = make_strided_kv(dev, &md);
            BMSpecStridedKV *dkv = make_strided_kv(dev, &md);
            void *rk[4], *rv[4], *tk[4], *tv[4], *dk[4], *dv[4];
            bm_llm_w4a16_kv_cache r_c, t_c, d_c;
            bind_strided_kv(rkv, md.num_layers, rk, rv, &r_c);
            bind_strided_kv(tkv, md.num_layers, tk, tv, &t_c);
            bind_strided_kv(dkv, md.num_layers, dk, dv, &d_c);

            CHECK(bm_llm_w4a16_generate(standalone, &tw, &r_c, prompt_d, 6u, nt,
                                        NULL, BM_LLM_GPU, ref_t, NULL,
                                        NULL) == BM_OK);
            bm_spec_decode_w4a16_stats st = {0};
            CHECK(bm_spec_decode_w4a16_generate(spec, &tw, &d_c, &tw, &t_c,
                                                prompt_d, 6u, nt, NULL,
                                                BM_LLM_GPU, got_t,
                                                &st) == BM_OK);
            CHECK(memcmp(ref_t, got_t, (size_t)nt * sizeof(uint32_t)) == 0);
            CHECK(st.emitted_tokens == nt - 1u);
        }

        // gamma = BM_SPEC_MAX_GAMMA = 16 hitting exact ceiling (6 + 18 = 24)
        bm_spec_decode_w4a16_desc sd16 = sd;
        sd16.initial_gamma = BM_SPEC_MAX_GAMMA;
        bm_spec_decode_w4a16 *spec16 = NULL;
        CHECK(bm_spec_decode_w4a16_create((__bridge void *)dev,
                                          (__bridge void *)q, &sd16, &spec16,
                                          NULL, 0u) == BM_OK);
        uint32_t ref_t[20] = {0}, got_t[20] = {0};
        BMSpecStridedKV *rkv = make_strided_kv(dev, &md);
        BMSpecStridedKV *tkv = make_strided_kv(dev, &md);
        BMSpecStridedKV *dkv = make_strided_kv(dev, &md);
        void *rk[4], *rv[4], *tk[4], *tv[4], *dk[4], *dv[4];
        bm_llm_w4a16_kv_cache r_c, t_c, d_c;
        bind_strided_kv(rkv, md.num_layers, rk, rv, &r_c);
        bind_strided_kv(tkv, md.num_layers, tk, tv, &t_c);
        bind_strided_kv(dkv, md.num_layers, dk, dv, &d_c);
        CHECK(bm_llm_w4a16_generate(standalone, &tw, &r_c, prompt_d, 6u, 19u,
                                    NULL, BM_LLM_GPU, ref_t, NULL,
                                    NULL) == BM_OK);
        CHECK(bm_spec_decode_w4a16_generate(spec16, &tw, &d_c, &tw, &t_c,
                                            prompt_d, 6u, 19u, NULL, BM_LLM_GPU,
                                            got_t, NULL) == BM_OK);
        CHECK(memcmp(ref_t, got_t, 19u * sizeof(uint32_t)) == 0);

        // Overflowing max_seq_len by 1 token must return BM_ERR_ARG
        CHECK(bm_spec_decode_w4a16_generate(spec, &tw, &d_c, &tw, &t_c,
                                            prompt_d, 6u, 20u, NULL, BM_LLM_GPU,
                                            got_t, NULL) == BM_ERR_ARG);

        bm_spec_decode_w4a16_free(spec16);
        bm_spec_decode_w4a16_free(spec);
        bm_llm_w4a16_free(standalone);
    }
}

static void test_hw_paged_greedy_and_rollback(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    // Prompt crosses block_size = 16 boundary (prompt_len = 20, max_new = 25,
    // total_kv = 44 across 3 shuffled blocks + 4 NaN-poisoned spare blocks!)
    uint32_t prompt[20];
    for (uint32_t i = 0u; i < 20u; i++) {
        prompt[i] = (i * 19u + 7u) % 257u;
    }

    const bm_sdpa_kv_format fmts[3] = {BM_SDPA_KV_NATIVE, BM_SDPA_KV_I8,
                                       BM_SDPA_KV_Q4};
    const uint32_t kgs[3] = {0u, 64u, 64u};
    const int khz[3] = {0, 1, 1};

    // D = 64 with kv_group_size = 64 -> ng == 1 (tests atomic zeros_u4!)
    bm_llm_w4a16_desc td =
        make_valid_llm_desc(2u, 256u, 512u, 4u, 2u, 64u, 64u, 257u, 64u);
    bm_llm_w4a16_desc dd =
        make_valid_llm_desc(2u, 128u, 256u, 2u, 1u, 64u, 32u, 257u, 64u);
    BMSpecModel *target = make_spec_model(dev, &td, 1, 5001u);
    BMSpecModel *draft_het = make_spec_model(dev, &dd, 1, 5002u);

    bm_transformer_w4a16_weights tlw[4], dlw[4];
    bm_llm_w4a16_weights tw, dw;
    bind_weights(target, tlw, &tw);
    bind_weights(draft_het, dlw, &dw);

    for (int fi = 0; fi < 3; fi++) {
        BMSpecPagedKV *ref_kv_o = make_paged_kv(dev, &td, fmts[fi], kgs[fi],
                                                khz[fi], 16u, 48u, 6000u + fi);
        uint32_t ref_toks[25] = {0};
        run_standalone_paged_target(dev, q, target, ref_kv_o, prompt, 20u, 25u,
                                    ref_toks);

        // A. Identical draft & target (100% accept, paged seq_q = 2 sync!)
        {
            bm_spec_decode_w4a16_desc sd = {
                .draft = td,
                .target = td,
                .max_gamma = 6u,
                .initial_gamma = 4u,
                .adaptive_gamma = 0,
            };
            bm_spec_decode_w4a16 *spec = NULL;
            CHECK(bm_spec_decode_w4a16_create((__bridge void *)dev,
                                              (__bridge void *)q, &sd, &spec,
                                              NULL, 0u) == BM_OK);
            BMSpecPagedKV *t_kv_o = make_paged_kv(
                dev, &td, fmts[fi], kgs[fi], khz[fi], 16u, 48u, 6100u + fi);
            BMSpecPagedKV *d_kv_o = make_paged_kv(
                dev, &td, fmts[fi], kgs[fi], khz[fi], 16u, 48u, 6200u + fi);
            void *tkc[4], *tvc[4], *tks[4], *tvs[4], *tkz[4], *tvz[4];
            void *dkc[4], *dvc[4], *dks[4], *dvs[4], *dkz[4], *dvz[4];
            bm_llm_w4a16_paged_kv_cache t_kv, d_kv;
            bind_paged_kv(t_kv_o, td.num_layers, tkc, tvc, tks, tvs, tkz, tvz,
                          &t_kv);
            bind_paged_kv(d_kv_o, td.num_layers, dkc, dvc, dks, dvs, dkz, dvz,
                          &d_kv);
            bm_transformer_w4a16_paged_kv_desc tpd = t_kv_o.pdesc;
            bm_transformer_w4a16_paged_kv_desc dpd = d_kv_o.pdesc;

            uint32_t got[25] = {0};
            bm_spec_decode_w4a16_stats st = {0};
            CHECK(bm_spec_decode_w4a16_paged_generate(
                      spec, &tw, &d_kv, &dpd, &tw, &t_kv, &tpd, prompt, 20u,
                      25u, NULL, got, &st) == BM_OK);
            CHECK(memcmp(ref_toks, got, sizeof ref_toks) == 0);
            CHECK(st.accepted_tokens == st.draft_tokens);
            CHECK(*(uint32_t *)t_kv_o.seqLens.contents == 44u);
            bm_spec_decode_w4a16_free(spec);
        }

        // B. Heterogeneous draft & target (rejections + zero-copy rollback
        // across block boundaries with NaN-poisoned unreferenced pages!)
        {
            bm_spec_decode_w4a16_desc sd = {
                .draft = dd,
                .target = td,
                .max_gamma = 6u,
                .initial_gamma = 4u,
                .adaptive_gamma = 1,
            };
            bm_spec_decode_w4a16 *spec = NULL;
            CHECK(bm_spec_decode_w4a16_create((__bridge void *)dev,
                                              (__bridge void *)q, &sd, &spec,
                                              NULL, 0u) == BM_OK);
            BMSpecPagedKV *t_kv_o = make_paged_kv(
                dev, &td, fmts[fi], kgs[fi], khz[fi], 16u, 48u, 6300u + fi);
            BMSpecPagedKV *d_kv_o = make_paged_kv(
                dev, &dd, fmts[fi], kgs[fi], khz[fi], 16u, 48u, 6400u + fi);
            void *tkc[4], *tvc[4], *tks[4], *tvs[4], *tkz[4], *tvz[4];
            void *dkc[4], *dvc[4], *dks[4], *dvs[4], *dkz[4], *dvz[4];
            bm_llm_w4a16_paged_kv_cache t_kv, d_kv;
            bind_paged_kv(t_kv_o, td.num_layers, tkc, tvc, tks, tvs, tkz, tvz,
                          &t_kv);
            bind_paged_kv(d_kv_o, dd.num_layers, dkc, dvc, dks, dvs, dkz, dvz,
                          &d_kv);
            bm_transformer_w4a16_paged_kv_desc tpd = t_kv_o.pdesc;
            bm_transformer_w4a16_paged_kv_desc dpd = d_kv_o.pdesc;

            uint32_t got[25] = {0};
            CHECK(bm_spec_decode_w4a16_paged_generate(
                      spec, &dw, &d_kv, &dpd, &tw, &t_kv, &tpd, prompt, 20u,
                      25u, NULL, got, NULL) == BM_OK);
            CHECK(memcmp(ref_toks, got, sizeof ref_toks) == 0);
            CHECK(*(uint32_t *)t_kv_o.seqLens.contents == 44u);
            bm_spec_decode_w4a16_free(spec);
        }
    }

    // C. Paged Q4 gamma = BM_SPEC_MAX_GAMMA = 16 (exercises 16 + 1 causal split
    // inside ONE single command buffer!)
    {
        BMSpecPagedKV *ref_kv_o =
            make_paged_kv(dev, &td, BM_SDPA_KV_Q4, 64u, 1, 16u, 48u, 6500u);
        uint32_t ref_toks[25] = {0};
        run_standalone_paged_target(dev, q, target, ref_kv_o, prompt, 20u, 25u,
                                    ref_toks);

        bm_spec_decode_w4a16_desc sd = {
            .draft = td,
            .target = td,
            .max_gamma = BM_SPEC_MAX_GAMMA,
            .initial_gamma = BM_SPEC_MAX_GAMMA,
            .adaptive_gamma = 0,
        };
        bm_spec_decode_w4a16 *spec = NULL;
        CHECK(bm_spec_decode_w4a16_create((__bridge void *)dev,
                                          (__bridge void *)q, &sd, &spec, NULL,
                                          0u) == BM_OK);
        BMSpecPagedKV *t_kv_o =
            make_paged_kv(dev, &td, BM_SDPA_KV_Q4, 64u, 1, 16u, 48u, 6501u);
        BMSpecPagedKV *d_kv_o =
            make_paged_kv(dev, &td, BM_SDPA_KV_Q4, 64u, 1, 16u, 48u, 6502u);
        void *tkc[4], *tvc[4], *tks[4], *tvs[4], *tkz[4], *tvz[4];
        void *dkc[4], *dvc[4], *dks[4], *dvs[4], *dkz[4], *dvz[4];
        bm_llm_w4a16_paged_kv_cache t_kv, d_kv;
        bind_paged_kv(t_kv_o, td.num_layers, tkc, tvc, tks, tvs, tkz, tvz,
                      &t_kv);
        bind_paged_kv(d_kv_o, td.num_layers, dkc, dvc, dks, dvs, dkz, dvz,
                      &d_kv);
        bm_transformer_w4a16_paged_kv_desc tpd = t_kv_o.pdesc;
        bm_transformer_w4a16_paged_kv_desc dpd = d_kv_o.pdesc;

        uint32_t got[25] = {0};
        CHECK(bm_spec_decode_w4a16_paged_generate(spec, &tw, &d_kv, &dpd, &tw,
                                                  &t_kv, &tpd, prompt, 20u, 25u,
                                                  NULL, got, NULL) == BM_OK);
        CHECK(memcmp(ref_toks, got, sizeof ref_toks) == 0);
        bm_spec_decode_w4a16_free(spec);
    }
}

static void test_hw_stochastic_e2e(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_llm_w4a16_desc td =
        make_valid_llm_desc(2u, 256u, 512u, 4u, 2u, 64u, 64u, 257u, 64u);
    bm_llm_w4a16_desc dd =
        make_valid_llm_desc(2u, 128u, 256u, 2u, 1u, 64u, 32u, 257u, 64u);
    BMSpecModel *target = make_spec_model(dev, &td, 0, 7001u);
    BMSpecModel *draft = make_spec_model(dev, &dd, 0, 7002u);

    bm_transformer_w4a16_weights tlw[4], dlw[4];
    bm_llm_w4a16_weights tw, dw;
    bind_weights(target, tlw, &tw);
    bind_weights(draft, dlw, &dw);

    bm_spec_decode_w4a16_desc sd = {
        .draft = dd,
        .target = td,
        .max_gamma = 4u,
        .initial_gamma = 4u,
        .adaptive_gamma = 0,
    };
    bm_spec_decode_w4a16 *spec = NULL;
    CHECK(bm_spec_decode_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &sd, &spec, NULL, 0u) == BM_OK);

    const uint32_t prompt[6] = {1u, 9u, 17u, 33u, 65u, 129u};
    bm_llm_sample_params sp_a = {
        .temperature = 0.8f, .top_k = 16u, .top_p = 0.9f, .seed = 12345ull};
    bm_llm_sample_params sp_b = {
        .temperature = 0.8f, .top_k = 16u, .top_p = 0.9f, .seed = 67890ull};

    // Strided stochastic reproducibility & distinct seed
    uint32_t st_a[14] = {0}, st_b[14] = {0}, st_c[14] = {0};
    void *tk[4], *tv[4], *dk[4], *dv[4];
    bm_llm_w4a16_kv_cache t_kv, d_kv;

    for (int r = 0; r < 3; r++) {
        BMSpecStridedKV *tkv = make_strided_kv(dev, &td);
        BMSpecStridedKV *dkv = make_strided_kv(dev, &dd);
        bind_strided_kv(tkv, td.num_layers, tk, tv, &t_kv);
        bind_strided_kv(dkv, dd.num_layers, dk, dv, &d_kv);
        uint32_t *dst = (r == 0) ? st_a : ((r == 1) ? st_b : st_c);
        const bm_llm_sample_params *sp = (r < 2) ? &sp_a : &sp_b;
        bm_spec_decode_w4a16_stats stats = {0};
        CHECK(bm_spec_decode_w4a16_generate(spec, &dw, &d_kv, &tw, &t_kv,
                                            prompt, 6u, 14u, sp, BM_LLM_GPU,
                                            dst, &stats) == BM_OK);
        CHECK(stats.emitted_tokens == 13u);
        for (uint32_t i = 0u; i < 14u; i++) {
            CHECK(dst[i] < td.vocab_size);
        }
    }
    CHECK(memcmp(st_a, st_b, sizeof st_a) == 0);
    CHECK(memcmp(st_a, st_c, sizeof st_a) != 0);

    // Paged Q4 stochastic reproducibility & distinct seed
    uint32_t pg_a[14] = {0}, pg_b[14] = {0}, pg_c[14] = {0};
    void *tkc[4], *tvc[4], *tks[4], *tvs[4], *tkz[4], *tvz[4];
    void *dkc[4], *dvc[4], *dks[4], *dvs[4], *dkz[4], *dvz[4];
    bm_llm_w4a16_paged_kv_cache pt_kv, pd_kv;
    for (int r = 0; r < 3; r++) {
        BMSpecPagedKV *tkv =
            make_paged_kv(dev, &td, BM_SDPA_KV_Q4, 64u, 1, 16u, 48u, 7100u);
        BMSpecPagedKV *dkv =
            make_paged_kv(dev, &dd, BM_SDPA_KV_Q4, 64u, 1, 16u, 48u, 7200u);
        bind_paged_kv(tkv, td.num_layers, tkc, tvc, tks, tvs, tkz, tvz, &pt_kv);
        bind_paged_kv(dkv, dd.num_layers, dkc, dvc, dks, dvs, dkz, dvz, &pd_kv);
        bm_transformer_w4a16_paged_kv_desc tpd = tkv.pdesc, dpd = dkv.pdesc;
        uint32_t *dst = (r == 0) ? pg_a : ((r == 1) ? pg_b : pg_c);
        const bm_llm_sample_params *sp = (r < 2) ? &sp_a : &sp_b;
        bm_spec_decode_w4a16_stats stats = {0};
        CHECK(bm_spec_decode_w4a16_paged_generate(
                  spec, &dw, &pd_kv, &dpd, &tw, &pt_kv, &tpd, prompt, 6u, 14u,
                  sp, dst, &stats) == BM_OK);
        CHECK(stats.emitted_tokens == 13u);
        for (uint32_t i = 0u; i < 14u; i++) {
            CHECK(dst[i] < td.vocab_size);
        }
    }
    CHECK(memcmp(pg_a, pg_b, sizeof pg_a) == 0);
    CHECK(memcmp(pg_a, pg_c, sizeof pg_a) != 0);

    bm_spec_decode_w4a16_free(spec);
}

static void test_hw_1cb_multicb_and_ref_logits(id<MTLDevice> dev,
                                               id<MTLCommandQueue> q)
{
    bm_llm_w4a16_desc md =
        make_valid_llm_desc(2u, 256u, 512u, 4u, 2u, 64u, 64u, 257u, 64u);
    BMSpecModel *target = make_spec_model(dev, &md, 1, 8001u);
    BMSpecModel *draft = make_spec_model(dev, &md, 1, 8002u);

    bm_transformer_w4a16_weights tlw[4], dlw[4];
    bm_llm_w4a16_weights tw, dw;
    bind_weights(target, tlw, &tw);
    bind_weights(draft, dlw, &dw);

    bm_spec_decode_w4a16_desc sd = {
        .draft = md,
        .target = md,
        .max_gamma = 4u,
        .initial_gamma = 4u,
        .adaptive_gamma = 0,
    };
    bm_spec_decode_w4a16 *spec = NULL;
    CHECK(bm_spec_decode_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &sd, &spec, NULL, 0u) == BM_OK);
    CHECK(bm_spec_decode_w4a16_prepare(spec, 8u, 32u, NULL, 0u) == BM_OK);

    // Populate identical history [0..7] on 3 independent KV cache pairs
    const uint32_t pos = 8u;
    const uint32_t cur_tok = 42u;
    const uint32_t G = 4u;
    BMSpecStridedKV *tkv[3], *dkv[3];
    for (int i = 0; i < 3; i++) {
        tkv[i] = make_strided_kv(dev, &md);
        dkv[i] = make_strided_kv(dev, &md);
        for (uint32_t l = 0u; l < md.num_layers; l++) {
            for (uint32_t h = 0u; h < md.layer.heads_kv; h++) {
                uint16_t *kp = (uint16_t *)tkv[i].k[l].contents +
                               (size_t)h * md.layer.max_seq_len * md.layer.head_dim;
                uint16_t *vp = (uint16_t *)tkv[i].v[l].contents +
                               (size_t)h * md.layer.max_seq_len * md.layer.head_dim;
                fill_f16_range(kp, (size_t)pos * md.layer.head_dim,
                               8100u + l * 10u + h, -0.4f, 0.4f);
                fill_f16_range(vp, (size_t)pos * md.layer.head_dim,
                               8200u + l * 10u + h, -0.4f, 0.4f);
                uint16_t *dkp = (uint16_t *)dkv[i].k[l].contents +
                                (size_t)h * md.layer.max_seq_len * md.layer.head_dim;
                uint16_t *dvp = (uint16_t *)dkv[i].v[l].contents +
                                (size_t)h * md.layer.max_seq_len * md.layer.head_dim;
                fill_f16_range(dkp, (size_t)pos * md.layer.head_dim,
                               8300u + l * 10u + h, -0.4f, 0.4f);
                fill_f16_range(dvp, (size_t)pos * md.layer.head_dim,
                               8400u + l * 10u + h, -0.4f, 0.4f);
            }
        }
    }
    // Snapshot initial target KV for double-precision CPU reference
    BMSpecStridedKV *t_snap = make_strided_kv(dev, &md);
    for (uint32_t l = 0u; l < md.num_layers; l++) {
        memcpy(t_snap.k[l].contents, tkv[0].k[l].contents, tkv[0].k[l].length);
        memcpy(t_snap.v[l].contents, tkv[0].v[l].contents, tkv[0].v[l].length);
    }

    const size_t lg_bytes = (size_t)(G + 1u) * md.vocab_size * 2u;
    id<MTLBuffer> lg_1cb =
        [dev newBufferWithLength:lg_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> lg_mcb =
        [dev newBufferWithLength:lg_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> lg_priv =
        [dev newBufferWithLength:lg_bytes
                         options:MTLResourceStorageModePrivate];

    uint32_t out_toks[3][5] = {{0}};
    uint32_t n_acc[3] = {0}, n_emit[3] = {0};
    bm_spec_decode_w4a16_step_state states[3];
    for (int i = 0; i < 3; i++) {
        states[i] = (bm_spec_decode_w4a16_step_state){
            .pos = pos,
            .cur_token = cur_tok,
            .draft_sync_token = 0u,
            .draft_needs_sync = 0,
            .cur_gamma = G,
        };
    }

    void *tk[4], *tv[4], *dk[4], *dv[4];
    bm_llm_w4a16_kv_cache tc, dc;

    // Run 0: 1-CB with logits_buf == NULL
    CHECK(bm_spec_decode_w4a16_set_gpu_chain(spec, 1) == BM_OK);
    CHECK(bm_spec_decode_w4a16_get_gpu_chain(spec) == 1);
    bind_strided_kv(tkv[0], md.num_layers, tk, tv, &tc);
    bind_strided_kv(dkv[0], md.num_layers, dk, dv, &dc);
    double gns0 = 0.0;
    CHECK(bm_spec_decode_w4a16_step(spec, &dw, &dc, &tw, &tc, &states[0], NULL,
                                    NULL, NULL, out_toks[0], &n_acc[0],
                                    &n_emit[0], &gns0) == BM_OK);
    CHECK(gns0 > 0.0);

    // Run 1: 1-CB with Shared target_logits_buf
    bind_strided_kv(tkv[1], md.num_layers, tk, tv, &tc);
    bind_strided_kv(dkv[1], md.num_layers, dk, dv, &dc);
    CHECK(bm_spec_decode_w4a16_step(spec, &dw, &dc, &tw, &tc, &states[1], NULL,
                                    NULL, (__bridge void *)lg_1cb, out_toks[1],
                                    &n_acc[1], &n_emit[1], NULL) == BM_OK);

    // Run 2: Multi-CB (gpu_chain = 0) with Shared target_logits_buf
    CHECK(bm_spec_decode_w4a16_set_gpu_chain(spec, 0) == BM_OK);
    CHECK(bm_spec_decode_w4a16_get_gpu_chain(spec) == 0);
    bind_strided_kv(tkv[2], md.num_layers, tk, tv, &tc);
    bind_strided_kv(dkv[2], md.num_layers, dk, dv, &dc);
    double gns2 = 0.0;
    CHECK(bm_spec_decode_w4a16_step(spec, &dw, &dc, &tw, &tc, &states[2], NULL,
                                    NULL, (__bridge void *)lg_mcb, out_toks[2],
                                    &n_acc[2], &n_emit[2], &gns2) == BM_OK);
    CHECK(gns2 > 0.0);

    // Bit-exact parity across all 3 runs!
    for (int i = 1; i < 3; i++) {
        CHECK(n_acc[i] == n_acc[0] && n_emit[i] == n_emit[0]);
        CHECK(memcmp(out_toks[i], out_toks[0],
                     (size_t)n_emit[0] * sizeof(uint32_t)) == 0);
        CHECK(states[i].pos == states[0].pos &&
              states[i].cur_token == states[0].cur_token &&
              states[i].draft_needs_sync == states[0].draft_needs_sync &&
              states[i].draft_sync_token == states[0].draft_sync_token);
    }
    CHECK(memcmp(lg_1cb.contents, lg_mcb.contents, lg_bytes) == 0);

    // Also verify 1-CB works with MTLStorageModePrivate target_logits_buf
    CHECK(bm_spec_decode_w4a16_set_gpu_chain(spec, 1) == BM_OK);
    bm_spec_decode_w4a16_step_state st_priv = {
        .pos = pos, .cur_token = cur_tok, .cur_gamma = G};
    uint32_t priv_out[5] = {0}, pa = 0u, pe = 0u;
    CHECK(bm_spec_decode_w4a16_step(spec, &dw, &dc, &tw, &tc, &st_priv, NULL,
                                    NULL, (__bridge void *)lg_priv, priv_out,
                                    &pa, &pe, NULL) == BM_OK);
    CHECK(pe == n_emit[0] &&
          memcmp(priv_out, out_toks[0], (size_t)pe * sizeof(uint32_t)) == 0);

    // Compute exact draft tokens sequentially via standalone bm_llm_w4a16 so we
    // can check ALL (G + 1) * V target logits against pure-double CPU reference
    uint32_t verify_toks[5] = {cur_tok, 0, 0, 0, 0};
    bm_llm_w4a16 *draft_solo = NULL;
    CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &md,
                              &draft_solo, NULL, 0u) == BM_OK);
    BMSpecStridedKV *d_solo_kv = make_strided_kv(dev, &md);
    for (uint32_t l = 0u; l < md.num_layers; l++) {
        memcpy(d_solo_kv.k[l].contents, dkv[0].k[l].contents,
               dkv[0].k[l].length);
        memcpy(d_solo_kv.v[l].contents, dkv[0].v[l].contents,
               dkv[0].v[l].length);
    }
    bind_strided_kv(d_solo_kv, md.num_layers, dk, dv, &dc);
    for (uint32_t g = 0u; g < G; g++) {
        CHECK(bm_llm_w4a16_forward(draft_solo, &dw, &dc, &verify_toks[g], 1u,
                                   pos + g, 1, NULL, &verify_toks[g + 1u],
                                   BM_LLM_GPU, NULL) == BM_OK);
    }
    bm_llm_w4a16_free(draft_solo);

    double *ref_logits =
        malloc((size_t)(G + 1u) * md.vocab_size * sizeof(double));
    ref_llm_strided_f64(target, t_snap, verify_toks, G + 1u, pos, ref_logits);
    const uint16_t *got_lg = lg_1cb.contents;
    uint64_t bad_cnt = 0u;
    for (size_t i = 0u; i < (size_t)(G + 1u) * md.vocab_size; i++) {
        float gv = f16_to_f32(got_lg[i]);
        double err = fabs((double)gv - ref_logits[i]);
        double tol = 2.5e-2 + 2.5e-2 * fabs(ref_logits[i]);
        if (!isfinite(gv) || err > tol) {
            bad_cnt++;
        }
    }
    CHECK(bad_cnt == 0u);
    free(ref_logits);

    // Step validation error checks
    bm_spec_decode_w4a16_step_state bad_st = {
        .pos = 0u, .cur_token = 0u, .draft_needs_sync = 1, .cur_gamma = 4u};
    CHECK(bm_spec_decode_w4a16_step(spec, &dw, &dc, &tw, &tc, &bad_st, NULL,
                                    NULL, NULL, NULL, NULL, NULL,
                                    NULL) == BM_ERR_ARG);
    bad_st = (bm_spec_decode_w4a16_step_state){
        .pos = 8u, .cur_token = md.vocab_size, .cur_gamma = 4u};
    CHECK(bm_spec_decode_w4a16_step(spec, &dw, &dc, &tw, &tc, &bad_st, NULL,
                                    NULL, NULL, NULL, NULL, NULL,
                                    NULL) == BM_ERR_RANGE);
    bad_st = (bm_spec_decode_w4a16_step_state){
        .pos = md.layer.max_seq_len, .cur_token = 0u, .cur_gamma = 4u};
    CHECK(bm_spec_decode_w4a16_step(spec, &dw, &dc, &tw, &tc, &bad_st, NULL,
                                    NULL, NULL, NULL, NULL, NULL,
                                    NULL) == BM_ERR_ARG);
    id<MTLBuffer> tiny =
        [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
    bad_st = (bm_spec_decode_w4a16_step_state){
        .pos = pos, .cur_token = cur_tok, .cur_gamma = G};
    CHECK(bm_spec_decode_w4a16_step(spec, &dw, &dc, &tw, &tc, &bad_st, NULL,
                                    NULL, (__bridge void *)tiny, NULL, NULL,
                                    NULL, NULL) == BM_ERR_ARG);

    bm_spec_decode_w4a16_free(spec);
}

// ---------------------------------------------------------------------------
// 4-Caller Shared-Handle Concurrent TSan Stress
// ---------------------------------------------------------------------------

typedef struct tsan_worker_ctx {
    bm_spec_decode_w4a16 *spec;
    const bm_llm_w4a16_weights *dw;
    const bm_llm_w4a16_weights *tw;
    bm_llm_w4a16_kv_cache d_kv;
    bm_llm_w4a16_kv_cache t_kv;
    bm_llm_w4a16_paged_kv_cache pd_kv;
    bm_llm_w4a16_paged_kv_cache pt_kv;
    bm_transformer_w4a16_paged_kv_desc d_pdesc;
    bm_transformer_w4a16_paged_kv_desc t_pdesc;
    const uint32_t *ref_strided;
    const uint32_t *ref_paged;
    uint32_t prompt[4];
    int use_paged;
    int bad;
} tsan_worker_ctx;

static void *tsan_worker_fn(void *arg)
{
    tsan_worker_ctx *c = arg;
    @autoreleasepool {
        if (!c->use_paged) {
            uint32_t out[10] = {0};
            bm_status st = bm_spec_decode_w4a16_generate(
                c->spec, c->dw, &c->d_kv, c->tw, &c->t_kv, c->prompt, 4u, 10u,
                NULL, BM_LLM_GPU, out, NULL);
            if (st != BM_OK || memcmp(out, c->ref_strided, sizeof out) != 0) {
                c->bad = 1;
            }
            // Also exercise direct step calls interleaved on the shared handle
            bm_spec_decode_w4a16_step_state s = {
                .pos = 13u,
                .cur_token = out[9],
                .draft_needs_sync = 0,
                .cur_gamma = 3u,
            };
            uint32_t step_out[4] = {0}, na = 0u, ne = 0u;
            st = bm_spec_decode_w4a16_step(c->spec, c->dw, &c->d_kv, c->tw,
                                           &c->t_kv, &s, NULL, NULL, NULL,
                                           step_out, &na, &ne, NULL);
            if (st != BM_OK || ne == 0u || ne > 4u) {
                c->bad = 1;
            }
        } else {
            uint32_t out[10] = {0};
            bm_status st = bm_spec_decode_w4a16_paged_generate(
                c->spec, c->dw, &c->pd_kv, &c->d_pdesc, c->tw, &c->pt_kv,
                &c->t_pdesc, c->prompt, 4u, 10u, NULL, out, NULL);
            if (st != BM_OK || memcmp(out, c->ref_paged, sizeof out) != 0) {
                c->bad = 1;
            }
            bm_spec_decode_w4a16_step_state s = {
                .pos = 13u,
                .cur_token = out[9],
                .draft_needs_sync = 0,
                .cur_gamma = 3u,
            };
            uint32_t step_out[4] = {0}, na = 0u, ne = 0u;
            st = bm_spec_decode_w4a16_paged_step(
                c->spec, c->dw, &c->pd_kv, &c->d_pdesc, c->tw, &c->pt_kv,
                &c->t_pdesc, &s, NULL, NULL, NULL, step_out, &na, &ne, NULL);
            if (st != BM_OK || ne == 0u || ne > 4u) {
                c->bad = 1;
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_4caller_stress(id<MTLDevice> dev,
                                        id<MTLCommandQueue> q)
{
    bm_llm_w4a16_desc td =
        make_valid_llm_desc(2u, 128u, 256u, 2u, 1u, 64u, 64u, 137u, 32u);
    bm_llm_w4a16_desc dd =
        make_valid_llm_desc(1u, 128u, 256u, 2u, 1u, 64u, 32u, 137u, 32u);
    BMSpecModel *target = make_spec_model(dev, &td, 1, 9001u);
    BMSpecModel *draft = make_spec_model(dev, &dd, 1, 9002u);

    bm_transformer_w4a16_weights tlw[4], dlw[4];
    bm_llm_w4a16_weights tw, dw;
    bind_weights(target, tlw, &tw);
    bind_weights(draft, dlw, &dw);

    const uint32_t prompt[4] = {3u, 19u, 55u, 101u};

    // Precompute exact single-thread references for strided and paged Q4
    uint32_t ref_strided[10] = {0}, ref_paged[10] = {0};
    {
        bm_llm_w4a16 *solo = NULL;
        CHECK(bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q, &td,
                                  &solo, NULL, 0u) == BM_OK);
        BMSpecStridedKV *rkv = make_strided_kv(dev, &td);
        void *rk[4], *rv[4];
        bm_llm_w4a16_kv_cache rc;
        bind_strided_kv(rkv, td.num_layers, rk, rv, &rc);
        CHECK(bm_llm_w4a16_generate(solo, &tw, &rc, prompt, 4u, 10u, NULL,
                                    BM_LLM_GPU, ref_strided, NULL,
                                    NULL) == BM_OK);
        bm_llm_w4a16_free(solo);

        BMSpecPagedKV *prkv =
            make_paged_kv(dev, &td, BM_SDPA_KV_Q4, 64u, 1, 16u, 32u, 9100u);
        run_standalone_paged_target(dev, q, target, prkv, prompt, 4u, 10u,
                                    ref_paged);
    }

    bm_spec_decode_w4a16_desc sd = {
        .draft = dd,
        .target = td,
        .max_gamma = 4u,
        .initial_gamma = 3u,
        .adaptive_gamma = 0,
    };
    bm_spec_decode_w4a16 *spec = NULL;
    CHECK(bm_spec_decode_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &sd, &spec, NULL, 0u) == BM_OK);

    // 4 threads (2 strided, 2 paged Q4) hammering one shared spec handle
    tsan_worker_ctx ctx[4];
    BMSpecStridedKV *sk_d[4], *sk_t[4];
    BMSpecPagedKV *pk_d[4], *pk_t[4];
    void *s_dk[4][4], *s_dv[4][4], *s_tk[4][4], *s_tv[4][4];
    void *p_dkc[4][4], *p_dvc[4][4], *p_dks[4][4], *p_dvs[4][4], *p_dkz[4][4],
        *p_dvz[4][4];
    void *p_tkc[4][4], *p_tvc[4][4], *p_tks[4][4], *p_tvs[4][4], *p_tkz[4][4],
        *p_tvz[4][4];

    for (int i = 0; i < 4; i++) {
        memset(&ctx[i], 0, sizeof ctx[i]);
        ctx[i].spec = spec;
        ctx[i].dw = &dw;
        ctx[i].tw = &tw;
        ctx[i].ref_strided = ref_strided;
        ctx[i].ref_paged = ref_paged;
        memcpy(ctx[i].prompt, prompt, sizeof prompt);
        ctx[i].use_paged = (i >= 2);
        sk_d[i] = make_strided_kv(dev, &dd);
        sk_t[i] = make_strided_kv(dev, &td);
        bind_strided_kv(sk_d[i], dd.num_layers, s_dk[i], s_dv[i], &ctx[i].d_kv);
        bind_strided_kv(sk_t[i], td.num_layers, s_tk[i], s_tv[i], &ctx[i].t_kv);
        pk_d[i] = make_paged_kv(dev, &dd, BM_SDPA_KV_Q4, 64u, 1, 16u, 32u,
                                9200u + (uint32_t)i);
        pk_t[i] = make_paged_kv(dev, &td, BM_SDPA_KV_Q4, 64u, 1, 16u, 32u,
                                9300u + (uint32_t)i);
        bind_paged_kv(pk_d[i], dd.num_layers, p_dkc[i], p_dvc[i], p_dks[i],
                      p_dvs[i], p_dkz[i], p_dvz[i], &ctx[i].pd_kv);
        bind_paged_kv(pk_t[i], td.num_layers, p_tkc[i], p_tvc[i], p_tks[i],
                      p_tvs[i], p_tkz[i], p_tvz[i], &ctx[i].pt_kv);
        ctx[i].d_pdesc = pk_d[i].pdesc;
        ctx[i].t_pdesc = pk_t[i].pdesc;
    }

    pthread_t th[4];
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&th[i], NULL, tsan_worker_fn, &ctx[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(ctx[i].bad == 0);
    }
    bm_spec_decode_w4a16_free(spec);
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);
        if (dev == nil || q == nil) {
            return;
        }
        test_hw_strided_greedy_equivalence(dev, q);
        test_hw_paged_greedy_and_rollback(dev, q);
        test_hw_stochastic_e2e(dev, q);
        test_hw_1cb_multicb_and_ref_logits(dev, q);
        test_hw_tsan_4caller_stress(dev, q);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw_tests();
    } else {
        test_desc_validation();
        test_verify_greedy_and_errors();
        test_verify_stochastic_lossless();
        test_verify_full_vocab_nucleus();
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
