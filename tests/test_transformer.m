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

#include <baremetal/transformer.h>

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
            uint8_t z0 = (uint8_t)(4u + (r & 7u));
            uint8_t z1 = (uint8_t)(4u + ((r >> 3) & 7u));
            z[i] = (uint8_t)(z0 | (z1 << 4));
        }
        if ((sc_cnt & 1u) != 0u) {
            z[zb - 1u] &= 0x0Fu;
        }
    }
}

// ---------------------------------------------------------------------------
// Non-hardware tests: descriptor validation and host weight concatenation
// ---------------------------------------------------------------------------

static void test_desc_validation(void)
{
    bm_transformer_w4a16_desc good = {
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
    CHECK(bm_transformer_w4a16_desc_check(&good) == BM_OK);
    CHECK(bm_transformer_w4a16_desc_check(NULL) == BM_ERR_ARG);

    bm_transformer_w4a16_desc d = good;
    d.eps = 0.0f;
    d.rope_layout = BM_ROPE_INTERLEAVED;
    d.has_zeros = 0;
    d.group_size = 32u;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_OK);

    d = good;
    d.head_dim = 128u;
    d.hidden_dim = 512u;
    d.group_size = 128u;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_OK);

    d = good;
    d.heads_q = 0u;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.heads_kv = 0u;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.heads_kv = 3u;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.head_dim = 96u;
    d.hidden_dim = 384u;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.hidden_dim = 192u;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.intermediate_dim = 0u;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.group_size = 48u;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.intermediate_dim = 544u; // not divisible by 64
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.max_seq_len = 0u;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.max_seq_len = (uint32_t)INT32_MAX + 1u;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.eps = -1e-5f;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.eps = NAN;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.eps = INFINITY;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.rope_theta = 0.0f;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.rope_theta = -10000.0f;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.rope_theta = NAN;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.rope_layout = (bm_rope_layout)7;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.has_zeros = 2;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_ARG);

    // 32-bit overflow on n_gate_up = 2 * intermediate_dim
    d = good;
    d.intermediate_dim = 0x80000000u;
    CHECK(bm_transformer_w4a16_desc_check(&d) == BM_ERR_RANGE);
}

static void check_concat_case(uint32_t na, uint32_t nb, uint32_t k, uint32_t gs,
                              int has_zeros, uint32_t seed)
{
    const uint32_t nt = na + nb;
    uint8_t *wa = malloc(bm_qgemm_w_bytes(na, k));
    uint16_t *sa = malloc(bm_qgemm_scales_count(na, k, gs) * 2u);
    uint8_t *za = has_zeros ? malloc(bm_qgemm_zeros_bytes(na, k, gs)) : NULL;
    uint8_t *wb = malloc(bm_qgemm_w_bytes(nb, k));
    uint16_t *sb = malloc(bm_qgemm_scales_count(nb, k, gs) * 2u);
    uint8_t *zb = has_zeros ? malloc(bm_qgemm_zeros_bytes(nb, k, gs)) : NULL;
    uint8_t *wo = malloc(bm_qgemm_w_bytes(nt, k));
    uint16_t *so = malloc(bm_qgemm_scales_count(nt, k, gs) * 2u);
    uint8_t *zo = has_zeros ? malloc(bm_qgemm_zeros_bytes(nt, k, gs)) : NULL;

    fill_w4_random(wa, sa, za, na, k, gs, has_zeros, 0.25f, seed);
    fill_w4_random(wb, sb, zb, nb, k, gs, has_zeros, 0.25f, seed + 17u);
    // Deliberately set unused high nibble garbage in za/zb when odd to prove
    // concat masks it cleanly.
    if (has_zeros) {
        uint32_t zs = seed ^ 0x5A5Au;
        size_t zba = bm_qgemm_zeros_bytes(na, k, gs);
        size_t zbb = bm_qgemm_zeros_bytes(nb, k, gs);
        for (size_t i = 0u; i < zba; i++) {
            za[i] = (uint8_t)(next_u32(&zs) & 0xFFu);
        }
        for (size_t i = 0u; i < zbb; i++) {
            zb[i] = (uint8_t)(next_u32(&zs) & 0xFFu);
        }
        size_t ca = bm_qgemm_scales_count(na, k, gs);
        size_t cb = bm_qgemm_scales_count(nb, k, gs);
        if ((ca & 1u) != 0u) {
            za[ca >> 1] |= 0xF0u;
        }
        if ((cb & 1u) != 0u) {
            zb[cb >> 1] |= 0xF0u;
        }
        memset(zo, 0xAA, bm_qgemm_zeros_bytes(nt, k, gs));
    }

    CHECK(bm_transformer_w4a16_concat_weights(na, nb, k, gs, wa, sa, za, wb, sb,
                                              zb, wo, so, zo) == BM_OK);

    // Check unused upper nibble is zeroed when total nibbles is odd.
    if (has_zeros) {
        size_t ct = bm_qgemm_scales_count(nt, k, gs);
        if ((ct & 1u) != 0u) {
            CHECK((zo[ct >> 1] & 0xF0u) == 0u);
        }
    }

    // Verify bit-exact dequantized equivalence against separate matrices!
    uint16_t *da = malloc((size_t)na * k * 2u);
    uint16_t *db = malloc((size_t)nb * k * 2u);
    uint16_t *dt = malloc((size_t)nt * k * 2u);
    CHECK(bm_qgemm_dequantize_w4a16(na, k, gs, wa, sa, za, da) == BM_OK);
    CHECK(bm_qgemm_dequantize_w4a16(nb, k, gs, wb, sb, zb, db) == BM_OK);
    CHECK(bm_qgemm_dequantize_w4a16(nt, k, gs, wo, so, zo, dt) == BM_OK);
    CHECK(memcmp(dt, da, (size_t)na * k * 2u) == 0);
    CHECK(memcmp(dt + (size_t)na * k, db, (size_t)nb * k * 2u) == 0);

    free(wa);
    free(sa);
    free(za);
    free(wb);
    free(sb);
    free(zb);
    free(wo);
    free(so);
    free(zo);
    free(da);
    free(db);
    free(dt);
}

static void test_concat_weights(void)
{
    // Even + even, odd + odd, odd + even, even + odd across gs = 32, 64, 128
    check_concat_case(4u, 4u, 64u, 64u, 1, 1u);
    check_concat_case(3u, 5u, 64u, 64u, 1, 2u);   // 3 + 5 nibbles (odd+odd)
    check_concat_case(3u, 4u, 64u, 64u, 1, 3u);   // 3 + 4 nibbles (odd+even)
    check_concat_case(4u, 3u, 64u, 64u, 1, 4u);   // 4 + 3 nibbles (even+odd)
    check_concat_case(1u, 1u, 128u, 128u, 1, 5u); // 1 + 1 nibbles
    check_concat_case(5u, 3u, 96u, 32u, 1, 6u);   // 15 + 9 nibbles
    check_concat_case(7u, 2u, 96u, 32u, 1, 7u);   // 21 + 6 nibbles
    check_concat_case(3u, 5u, 64u, 64u, 0, 8u);   // symmetric

    // 3-way Q+K+V concatenation with odd nibble intermediate (ng = 3, na = 3)
    const uint32_t k = 96u, gs = 32u, nq = 3u, nk = 1u, nv = 1u;
    uint8_t *wq = malloc(bm_qgemm_w_bytes(nq, k));
    uint16_t *sq = malloc(bm_qgemm_scales_count(nq, k, gs) * 2u);
    uint8_t *zq = malloc(bm_qgemm_zeros_bytes(nq, k, gs));
    uint8_t *wk = malloc(bm_qgemm_w_bytes(nk, k));
    uint16_t *sk = malloc(bm_qgemm_scales_count(nk, k, gs) * 2u);
    uint8_t *zk = malloc(bm_qgemm_zeros_bytes(nk, k, gs));
    uint8_t *wv = malloc(bm_qgemm_w_bytes(nv, k));
    uint16_t *sv = malloc(bm_qgemm_scales_count(nv, k, gs) * 2u);
    uint8_t *zv = malloc(bm_qgemm_zeros_bytes(nv, k, gs));
    uint8_t *wqk = malloc(bm_qgemm_w_bytes(nq + nk, k));
    uint16_t *sqk = malloc(bm_qgemm_scales_count(nq + nk, k, gs) * 2u);
    uint8_t *zqk = malloc(bm_qgemm_zeros_bytes(nq + nk, k, gs));
    uint8_t *wqkv = malloc(bm_qgemm_w_bytes(nq + nk + nv, k));
    uint16_t *sqkv = malloc(bm_qgemm_scales_count(nq + nk + nv, k, gs) * 2u);
    uint8_t *zqkv = malloc(bm_qgemm_zeros_bytes(nq + nk + nv, k, gs));

    fill_w4_random(wq, sq, zq, nq, k, gs, 1, 0.2f, 101u);
    fill_w4_random(wk, sk, zk, nk, k, gs, 1, 0.2f, 102u);
    fill_w4_random(wv, sv, zv, nv, k, gs, 1, 0.2f, 103u);

    CHECK(bm_transformer_w4a16_concat_weights(nq, nk, k, gs, wq, sq, zq, wk, sk,
                                              zk, wqk, sqk, zqk) == BM_OK);
    CHECK(bm_transformer_w4a16_concat_weights(nq + nk, nv, k, gs, wqk, sqk, zqk,
                                              wv, sv, zv, wqkv, sqkv,
                                              zqkv) == BM_OK);

    uint16_t *dq = malloc((size_t)nq * k * 2u);
    uint16_t *dk = malloc((size_t)nk * k * 2u);
    uint16_t *dv = malloc((size_t)nv * k * 2u);
    uint16_t *dqkv = malloc((size_t)(nq + nk + nv) * k * 2u);
    CHECK(bm_qgemm_dequantize_w4a16(nq, k, gs, wq, sq, zq, dq) == BM_OK);
    CHECK(bm_qgemm_dequantize_w4a16(nk, k, gs, wk, sk, zk, dk) == BM_OK);
    CHECK(bm_qgemm_dequantize_w4a16(nv, k, gs, wv, sv, zv, dv) == BM_OK);
    CHECK(bm_qgemm_dequantize_w4a16(nq + nk + nv, k, gs, wqkv, sqkv, zqkv,
                                    dqkv) == BM_OK);
    CHECK(memcmp(dqkv, dq, (size_t)nq * k * 2u) == 0);
    CHECK(memcmp(dqkv + (size_t)nq * k, dk, (size_t)nk * k * 2u) == 0);
    CHECK(memcmp(dqkv + (size_t)(nq + nk) * k, dv, (size_t)nv * k * 2u) == 0);

    // Invalid argument / overflow / overlap checks
    CHECK(bm_transformer_w4a16_concat_weights(0u, 1u, k, gs, wq, sq, zq, wk, sk,
                                              zk, wqk, sqk, zqk) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_concat_weights(1u, 0u, k, gs, wq, sq, zq, wk, sk,
                                              zk, wqk, sqk, zqk) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_concat_weights(1u, 1u, 48u, 32u, wq, sq, zq, wk,
                                              sk, zk, wqk, sqk,
                                              zqk) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_concat_weights(1u, 1u, k, gs, wq, sq, zq, wk, sk,
                                              NULL, wqk, sqk,
                                              zqk) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_concat_weights(1u, 1u, k, gs, NULL, sq, zq, wk,
                                              sk, zk, wqk, sqk,
                                              zqk) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_concat_weights(UINT32_MAX, 1u, k, gs, wq, sq, zq,
                                              wk, sk, zk, wqk, sqk,
                                              zqk) == BM_ERR_RANGE);
    // Overlapping output with input must fail
    CHECK(bm_transformer_w4a16_concat_weights(1u, 1u, k, gs, wqkv, sq, zq, wk,
                                              sk, zk, wqkv, sqk,
                                              zqk) == BM_ERR_ARG);

    free(wq);
    free(sq);
    free(zq);
    free(wk);
    free(sk);
    free(zk);
    free(wv);
    free(sv);
    free(zv);
    free(wqk);
    free(sqk);
    free(zqk);
    free(wqkv);
    free(sqkv);
    free(zqkv);
    free(dq);
    free(dk);
    free(dv);
    free(dqkv);
}

static void test_paged_desc_validation(void)
{
    bm_transformer_w4a16_desc layer = {
        .hidden_dim = 256u,
        .intermediate_dim = 512u,
        .heads_q = 4u,
        .heads_kv = 2u,
        .head_dim = 64u,
        .group_size = 64u,
        .max_seq_len = 512u,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .has_zeros = 1,
    };
    bm_transformer_w4a16_paged_kv_desc p = {
        .batch = 4u,
        .seq_q = 1u,
        .max_seq_kv = 256u,
        .block_size = 32u,
        .num_blocks = 32u,
        .max_blocks_per_seq = 8u,
        .kv_format = BM_SDPA_KV_NATIVE,
        .kv_group_size = 0u,
        .kv_has_zeros = 0,
    };
    bm_sdpa_paged_plan plan;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &p, &plan) == BM_OK);
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &p, NULL) == BM_OK);
    CHECK(plan.k_cache_bytes == (size_t)32u * 2u * 32u * 64u * 2u);
    CHECK(plan.k_scale_bytes == 0u && plan.k_zero_bytes == 0u);
    CHECK(plan.block_table_bytes == (size_t)4u * 8u * 4u);
    CHECK(plan.seq_lens_bytes == (size_t)4u * 4u);

    // Valid I8 (sym & affine) and Q4 (sym & affine) with gs in {32, 64}
    bm_transformer_w4a16_paged_kv_desc q = p;
    q.block_size = 16u;
    q.max_blocks_per_seq = 16u;
    q.seq_q = 16u;
    q.kv_format = BM_SDPA_KV_I8;
    q.kv_group_size = 32u;
    q.kv_has_zeros = 0;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &q, &plan) == BM_OK);
    CHECK(plan.k_cache_bytes == (size_t)32u * 2u * 16u * 64u);
    CHECK(plan.k_scale_bytes == (size_t)32u * 2u * 16u * 2u * 2u);
    CHECK(plan.k_zero_bytes == 0u);

    q.kv_has_zeros = 1;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &q, &plan) == BM_OK);
    CHECK(plan.k_zero_bytes == (size_t)32u * 2u * 16u * 2u);

    q.kv_format = BM_SDPA_KV_Q4;
    q.kv_group_size = 64u; // ng == 1 (shared-byte sibling nibbles in zeros)
    q.kv_has_zeros = 1;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &q, &plan) == BM_OK);
    CHECK(plan.k_cache_bytes == (size_t)32u * 2u * 16u * 32u);
    CHECK(plan.k_scale_bytes == (size_t)32u * 2u * 16u * 1u * 2u);
    CHECK(plan.k_zero_bytes == ((size_t)32u * 2u * 16u * 1u + 1u) / 2u);

    q.kv_has_zeros = 0;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &q, &plan) == BM_OK);
    CHECK(plan.k_zero_bytes == 0u);

    // Invalid inputs
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(NULL, &p, &plan) ==
          BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, NULL, &plan) ==
          BM_ERR_ARG);
    bm_transformer_w4a16_desc bad_layer = layer;
    bad_layer.heads_kv = 3u;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&bad_layer, &p, &plan) ==
          BM_ERR_ARG);

    bm_transformer_w4a16_paged_kv_desc bad = p;
    bad.batch = 0u;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    bad = p;
    bad.seq_q = 0u;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    bad = p;
    bad.seq_q = 17u;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    bad = p;
    bad.max_seq_kv = 0u;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    bad = p;
    bad.max_seq_kv = layer.max_seq_len + 1u;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    bad = p;
    bad.block_size = 8u;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    bad = p;
    bad.num_blocks = 0u;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    bad = p;
    bad.max_blocks_per_seq = 7u; // < ceil(256 / 32) == 8
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    bad = p;
    bad.kv_format = (bm_sdpa_kv_format)7;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    bad = p;
    bad.kv_group_size = 32u; // non-zero on NATIVE
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    bad = p;
    bad.kv_has_zeros = 1; // non-zero on NATIVE
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    bad = p;
    bad.kv_format = BM_SDPA_KV_I8;
    bad.kv_group_size = 0u;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    bad = p;
    bad.kv_format = BM_SDPA_KV_Q4;
    bad.kv_group_size = 48u;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    bad = p;
    bad.kv_format = BM_SDPA_KV_Q4;
    bad.kv_group_size = 128u; // > head_dim (64)
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    bad = p;
    bad.kv_format = BM_SDPA_KV_Q4;
    bad.kv_group_size = 64u;
    bad.kv_has_zeros = 2;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_ARG);

    // Overflow on M = batch * seq_q (> UINT32_MAX) -> BM_ERR_RANGE
    bad = p;
    bad.batch = 0x20000000u;
    bad.seq_q = 16u;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(&layer, &bad, NULL) ==
          BM_ERR_RANGE);
}

// ---------------------------------------------------------------------------
// Independent double-precision CPU reference for end-to-end Transformer layer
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

typedef struct host_weights {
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
} host_weights;

static void ref_transformer_layer_f64(const bm_transformer_w4a16_desc *d,
                                      const host_weights *w,
                                      const uint16_t *x_f16,
                                      double *k_cache_f64, double *v_cache_f64,
                                      double *out_f64, uint32_t seq_q,
                                      uint32_t pos_offset)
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

    double *x = malloc((size_t)seq_q * H * sizeof(double));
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

    // 1. Input RMSNorm
    for (uint32_t r = 0u; r < seq_q; r++) {
        double ss = 0.0;
        for (uint32_t j = 0u; j < H; j++) {
            double v = (double)f16_to_f32(x_f16[(size_t)r * H + j]);
            x[(size_t)r * H + j] = v;
            ss += v * v;
        }
        double inv = 1.0 / sqrt(ss / (double)H + (double)d->eps);
        for (uint32_t j = 0u; j < H; j++) {
            h1[(size_t)r * H + j] = x[(size_t)r * H + j] * inv *
                                    (double)f16_to_f32(w->norm_attn_w[j]);
        }
    }

    // 2. Fused QKV projection
    ref_w4_matmul_f64(h1, seq_q, n_qkv, H, gs, w->qkv_w, w->qkv_s, w->qkv_z,
                      qkv);

    // 3. RoPE + KV-cache update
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
            double *kdst = k_cache_f64 + ((size_t)h * d->max_seq_len + pos) * D;
            double *vdst = v_cache_f64 + ((size_t)h * d->max_seq_len + pos) * D;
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
            for (uint32_t c = 0u; c < D; c++) {
                vdst[c] = vsrc[c];
            }
        }
    }

    // 4. Causal GQA SDPA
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
                    k_cache_f64 + ((size_t)kh * d->max_seq_len + j) * D;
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
                    v_cache_f64 + ((size_t)kh * d->max_seq_len + j) * D;
                for (uint32_t c = 0u; c < D; c++) {
                    ao[c] += wt * vr[c];
                }
            }
        }
    }

    // 5. O projection
    ref_w4_matmul_f64(attn, seq_q, H, H, gs, w->o_w, w->o_s, w->o_z, o_out);

    // 6. Residual + Post-Attention RMSNorm
    for (uint32_t r = 0u; r < seq_q; r++) {
        double ss = 0.0;
        for (uint32_t j = 0u; j < H; j++) {
            double v = x[(size_t)r * H + j] + o_out[(size_t)r * H + j];
            res_mid[(size_t)r * H + j] = v;
            ss += v * v;
        }
        double inv = 1.0 / sqrt(ss / (double)H + (double)d->eps);
        for (uint32_t j = 0u; j < H; j++) {
            h2[(size_t)r * H + j] = res_mid[(size_t)r * H + j] * inv *
                                    (double)f16_to_f32(w->norm_ffn_w[j]);
        }
    }

    // 7. Fused Gate+Up + SwiGLU
    ref_w4_matmul_f64(h2, seq_q, n_gu, H, gs, w->gate_up_w, w->gate_up_s,
                      w->gate_up_z, gu);
    for (uint32_t r = 0u; r < seq_q; r++) {
        for (uint32_t j = 0u; j < inter; j++) {
            double gv = gu[(size_t)r * n_gu + j];
            double uv = gu[(size_t)r * n_gu + inter + j];
            ffn[(size_t)r * inter + j] = (gv / (1.0 + exp(-gv))) * uv;
        }
    }

    // 8. Down projection + Final Residual Add
    ref_w4_matmul_f64(ffn, seq_q, H, inter, gs, w->down_w, w->down_s, w->down_z,
                      dn_out);
    for (size_t i = 0u; i < (size_t)seq_q * H; i++) {
        out_f64[i] = res_mid[i] + dn_out[i];
    }

    free(x);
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
// Hardware test fixtures & helpers
// ---------------------------------------------------------------------------

@interface BMTestLayerBundle : NSObject
@property(nonatomic, assign) bm_transformer_w4a16_desc desc;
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

@implementation BMTestLayerBundle
@end

static BMTestLayerBundle *make_bundle(id<MTLDevice> dev,
                                      const bm_transformer_w4a16_desc *d,
                                      uint32_t seed)
{
    const uint32_t H = d->hidden_dim;
    const uint32_t inter = d->intermediate_dim;
    const uint32_t n_qkv = H + 2u * d->heads_kv * d->head_dim;
    const uint32_t n_gu = 2u * inter;
    const uint32_t gs = d->group_size;
    const float sc_h =
        d->has_zeros ? (0.12f / sqrtf((float)H)) : (0.4f / (float)H);
    const float sc_i =
        d->has_zeros ? (0.12f / sqrtf((float)inter)) : (0.4f / (float)inter);

    BMTestLayerBundle *b = [BMTestLayerBundle new];
    b.desc = *d;
    b.normAttnW = [dev newBufferWithLength:(size_t)H * 2u
                                   options:MTLResourceStorageModeShared];
    b.normFfnW = [dev newBufferWithLength:(size_t)H * 2u
                                  options:MTLResourceStorageModeShared];
    fill_f16_range(b.normAttnW.contents, H, seed + 1u, 0.75f, 1.25f);
    fill_f16_range(b.normFfnW.contents, H, seed + 2u, 0.75f, 1.25f);

    b.qkvW = [dev newBufferWithLength:bm_qgemm_w_bytes(n_qkv, H)
                              options:MTLResourceStorageModeShared];
    b.qkvS = [dev newBufferWithLength:bm_qgemm_scales_count(n_qkv, H, gs) * 2u
                              options:MTLResourceStorageModeShared];
    b.oW = [dev newBufferWithLength:bm_qgemm_w_bytes(H, H)
                            options:MTLResourceStorageModeShared];
    b.oS = [dev newBufferWithLength:bm_qgemm_scales_count(H, H, gs) * 2u
                            options:MTLResourceStorageModeShared];
    b.guW = [dev newBufferWithLength:bm_qgemm_w_bytes(n_gu, H)
                             options:MTLResourceStorageModeShared];
    b.guS = [dev newBufferWithLength:bm_qgemm_scales_count(n_gu, H, gs) * 2u
                             options:MTLResourceStorageModeShared];
    b.dnW = [dev newBufferWithLength:bm_qgemm_w_bytes(H, inter)
                             options:MTLResourceStorageModeShared];
    b.dnS = [dev newBufferWithLength:bm_qgemm_scales_count(H, inter, gs) * 2u
                             options:MTLResourceStorageModeShared];
    if (d->has_zeros) {
        b.qkvZ = [dev newBufferWithLength:bm_qgemm_zeros_bytes(n_qkv, H, gs)
                                  options:MTLResourceStorageModeShared];
        b.oZ = [dev newBufferWithLength:bm_qgemm_zeros_bytes(H, H, gs)
                                options:MTLResourceStorageModeShared];
        b.guZ = [dev newBufferWithLength:bm_qgemm_zeros_bytes(n_gu, H, gs)
                                 options:MTLResourceStorageModeShared];
        b.dnZ = [dev newBufferWithLength:bm_qgemm_zeros_bytes(H, inter, gs)
                                 options:MTLResourceStorageModeShared];
    }

    fill_w4_random(b.qkvW.contents, b.qkvS.contents,
                   d->has_zeros ? b.qkvZ.contents : NULL, n_qkv, H, gs,
                   d->has_zeros, sc_h, seed + 10u);
    fill_w4_random(b.oW.contents, b.oS.contents,
                   d->has_zeros ? b.oZ.contents : NULL, H, H, gs, d->has_zeros,
                   sc_h, seed + 20u);
    fill_w4_random(b.guW.contents, b.guS.contents,
                   d->has_zeros ? b.guZ.contents : NULL, n_gu, H, gs,
                   d->has_zeros, sc_h, seed + 30u);
    fill_w4_random(b.dnW.contents, b.dnS.contents,
                   d->has_zeros ? b.dnZ.contents : NULL, H, inter, gs,
                   d->has_zeros, sc_i, seed + 40u);
    return b;
}

static bm_transformer_w4a16_weights bundle_weights(BMTestLayerBundle *b)
{
    bm_transformer_w4a16_weights w = {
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
    return w;
}

static host_weights bundle_host_weights(BMTestLayerBundle *b)
{
    host_weights hw = {
        .norm_attn_w = (const uint16_t *)b.normAttnW.contents,
        .norm_ffn_w = (const uint16_t *)b.normFfnW.contents,
        .qkv_w = (const uint8_t *)b.qkvW.contents,
        .qkv_s = (const uint16_t *)b.qkvS.contents,
        .qkv_z = b.qkvZ ? (const uint8_t *)b.qkvZ.contents : NULL,
        .o_w = (const uint8_t *)b.oW.contents,
        .o_s = (const uint16_t *)b.oS.contents,
        .o_z = b.oZ ? (const uint8_t *)b.oZ.contents : NULL,
        .gate_up_w = (const uint8_t *)b.guW.contents,
        .gate_up_s = (const uint16_t *)b.guS.contents,
        .gate_up_z = b.guZ ? (const uint8_t *)b.guZ.contents : NULL,
        .down_w = (const uint8_t *)b.dnW.contents,
        .down_s = (const uint16_t *)b.dnS.contents,
        .down_z = b.dnZ ? (const uint8_t *)b.dnZ.contents : NULL,
    };
    return hw;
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
        if (!isfinite(gv) || err > tol) {
            bad++;
        }
        if (err > max_err) {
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
            if (!isfinite(gv) || err > tol) {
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
        int shown = 0;
        for (size_t i = 0u; i < n && shown < 5; i++) {
            float av = f16_to_f32(a[i]);
            float bv = f16_to_f32(b[i]);
            double err = fabs((double)av - (double)bv);
            double tol = atol + rtol * fabs((double)bv);
            if (!isfinite(av) || !isfinite(bv) || err > tol) {
                fprintf(stderr, "  [%zu] a=%.6g b=%.6g err=%.3e tol=%.3e\n",
                        i, (double)av, (double)bv, err, tol);
                shown++;
            }
        }
    }
    CHECK(bad == 0u);
}

static void test_matrix_configs(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    struct {
        uint32_t hq, hkv, d, inter, gs, max_seq, seq_q, pos;
        bm_rope_layout layout;
        int has_zeros;
        int inplace;
    } cases[] = {
        // D=64, GQA=4, gs=32, half-split, affine, active view (seq_kv < max)
        {4u, 1u, 64u, 256u, 32u, 32u, 1u, 15u, BM_ROPE_HALF_SPLIT, 1, 0},
        // D=64, GQA=2, gs=64, interleaved, symmetric, seq_q=3, active view
        {4u, 2u, 64u, 384u, 64u, 32u, 3u, 10u, BM_ROPE_INTERLEAVED, 0, 0},
        // D=128, MHA (Hq/Hkv=1), gs=128, half-split, affine, seq_q=7, full cache
        {2u, 2u, 128u, 512u, 128u, 16u, 7u, 9u, BM_ROPE_HALF_SPLIT, 1, 0},
        // D=128, GQA=4, gs=64, interleaved, affine, seq_q=17, in-place out==x
        {4u, 1u, 128u, 512u, 64u, 64u, 17u, 20u, BM_ROPE_INTERLEAVED, 1, 1},
        // D=64, GQA=2, gs=32, half-split, symmetric, seq_q=65 full prefill
        {4u, 2u, 64u, 256u, 32u, 65u, 65u, 0u, BM_ROPE_HALF_SPLIT, 0, 0},
        // D=128, GQA=2, gs=64, half-split, affine, seq_q=1 full cache (zero-copy)
        {4u, 2u, 128u, 512u, 64u, 32u, 1u, 31u, BM_ROPE_HALF_SPLIT, 1, 0},
    };

    for (size_t ci = 0u; ci < sizeof cases / sizeof cases[0]; ci++) {
        bm_transformer_w4a16_desc desc = {
            .hidden_dim = cases[ci].hq * cases[ci].d,
            .intermediate_dim = cases[ci].inter,
            .heads_q = cases[ci].hq,
            .heads_kv = cases[ci].hkv,
            .head_dim = cases[ci].d,
            .group_size = cases[ci].gs,
            .max_seq_len = cases[ci].max_seq,
            .eps = 1e-5f,
            .rope_theta = 500000.0f,
            .rope_layout = cases[ci].layout,
            .has_zeros = cases[ci].has_zeros,
        };
        BMTestLayerBundle *b = make_bundle(dev, &desc, 0x1000u + (uint32_t)ci * 97u);
        bm_transformer_w4a16 *layer = NULL;
        char msg[256] = "";
        CHECK(bm_transformer_w4a16_create((__bridge void *)dev,
                                          (__bridge void *)q, &desc, &layer,
                                          msg, sizeof msg) == BM_OK);
        if (layer == NULL) {
            continue;
        }
        CHECK(bm_transformer_w4a16_prepare(layer, cases[ci].seq_q, cases[ci].pos,
                                           BM_TRANSFORMER_GPU, msg,
                                           sizeof msg) == BM_OK);

        const size_t x_elems = (size_t)cases[ci].seq_q * desc.hidden_dim;
        const size_t kv_elems =
            (size_t)desc.heads_kv * desc.max_seq_len * desc.head_dim;
        id<MTLBuffer> xb = [dev newBufferWithLength:x_elems * 2u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob =
            cases[ci].inplace
                ? xb
                : [dev newBufferWithLength:x_elems * 2u
                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> kc = [dev newBufferWithLength:kv_elems * 2u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> vc = [dev newBufferWithLength:kv_elems * 2u
                                            options:MTLResourceStorageModeShared];
        fill_f16_range(xb.contents, x_elems, 0x2000u + (uint32_t)ci, -1.0f,
                       1.0f);
        fill_f16_range(kc.contents, kv_elems, 0x3000u + (uint32_t)ci, -0.5f,
                       0.5f);
        fill_f16_range(vc.contents, kv_elems, 0x4000u + (uint32_t)ci, -0.5f,
                       0.5f);

        uint16_t *x_copy = malloc(x_elems * 2u);
        memcpy(x_copy, xb.contents, x_elems * 2u);
        double *k_ref = malloc(kv_elems * sizeof(double));
        double *v_ref = malloc(kv_elems * sizeof(double));
        double *o_ref = malloc(x_elems * sizeof(double));
        const uint16_t *kinit = kc.contents, *vinit = vc.contents;
        for (size_t i = 0u; i < kv_elems; i++) {
            k_ref[i] = f16_to_f32(kinit[i]);
            v_ref[i] = f16_to_f32(vinit[i]);
        }

        host_weights hw = bundle_host_weights(b);
        ref_transformer_layer_f64(&desc, &hw, x_copy, k_ref, v_ref, o_ref,
                                  cases[ci].seq_q, cases[ci].pos);

        bm_transformer_w4a16_weights bw = bundle_weights(b);
        double gns = 0.0;
        CHECK(bm_transformer_w4a16_run(layer, &bw, (__bridge void *)xb,
                                       (__bridge void *)kc, (__bridge void *)vc,
                                       (__bridge void *)ob, cases[ci].seq_q,
                                       cases[ci].pos, BM_TRANSFORMER_GPU,
                                       &gns) == BM_OK);
        CHECK(gns > 0.0);

        char lbl[96];
        snprintf(lbl, sizeof lbl, "matrix[%zu] out", ci);
        check_f16_vs_f64(ob.contents, o_ref, x_elems, 8e-3, 8e-3, lbl);
        snprintf(lbl, sizeof lbl, "matrix[%zu] k_cache", ci);
        check_f16_vs_f64(kc.contents, k_ref, kv_elems, 4e-3, 4e-3, lbl);
        snprintf(lbl, sizeof lbl, "matrix[%zu] v_cache", ci);
        check_f16_vs_f64(vc.contents, v_ref, kv_elems, 4e-3, 4e-3, lbl);

        free(x_copy);
        free(k_ref);
        free(v_ref);
        free(o_ref);
        bm_transformer_w4a16_free(layer);
    }
}

static void test_autoregressive_equivalence(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_transformer_w4a16_desc desc = {
        .hidden_dim = 512u,
        .intermediate_dim = 1024u,
        .heads_q = 4u,
        .heads_kv = 2u,
        .head_dim = 128u,
        .group_size = 64u,
        .max_seq_len = 32u,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .has_zeros = 1,
    };
    BMTestLayerBundle *b = make_bundle(dev, &desc, 0x5500u);
    bm_transformer_w4a16_weights bw = bundle_weights(b);
    host_weights hw = bundle_host_weights(b);
    bm_transformer_w4a16 *layer = NULL;
    CHECK(bm_transformer_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &desc, &layer, NULL, 0u) == BM_OK);
    if (layer == NULL) {
        return;
    }

    const uint32_t total_toks = 16u;
    const size_t x_elems = (size_t)total_toks * desc.hidden_dim;
    const size_t kv_elems =
        (size_t)desc.heads_kv * desc.max_seq_len * desc.head_dim;

    id<MTLBuffer> x_all = [dev newBufferWithLength:x_elems * 2u
                                           options:MTLResourceStorageModeShared];
    fill_f16_range(x_all.contents, x_elems, 0x5510u, -1.0f, 1.0f);

    // 1. Full causal prefill on tokens 0..15
    id<MTLBuffer> out_full = [dev newBufferWithLength:x_elems * 2u
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> k_full = [dev newBufferWithLength:kv_elems * 2u
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> v_full = [dev newBufferWithLength:kv_elems * 2u
                                            options:MTLResourceStorageModeShared];
    memset(k_full.contents, 0, kv_elems * 2u);
    memset(v_full.contents, 0, kv_elems * 2u);
    CHECK(bm_transformer_w4a16_run(layer, &bw, (__bridge void *)x_all,
                                   (__bridge void *)k_full,
                                   (__bridge void *)v_full,
                                   (__bridge void *)out_full, total_toks, 0u,
                                   BM_TRANSFORMER_GPU, NULL) == BM_OK);

    // Double-precision reference on tokens 0..15
    double *k_ref = calloc(kv_elems, sizeof(double));
    double *v_ref = calloc(kv_elems, sizeof(double));
    double *o_ref = calloc(x_elems, sizeof(double));
    ref_transformer_layer_f64(&desc, &hw, x_all.contents, k_ref, v_ref, o_ref,
                              total_toks, 0u);
    check_f16_vs_f64(out_full.contents, o_ref, x_elems, 8e-3, 8e-3,
                     "autoreg full_prefill out");

    // 2. Prefill tokens 0..9 + 6 single-token decode steps (pos = 10..15)
    id<MTLBuffer> k_dec = [dev newBufferWithLength:kv_elems * 2u
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> v_dec = [dev newBufferWithLength:kv_elems * 2u
                                           options:MTLResourceStorageModeShared];
    memset(k_dec.contents, 0, kv_elems * 2u);
    memset(v_dec.contents, 0, kv_elems * 2u);
    id<MTLBuffer> x_pre = [dev newBufferWithLength:(size_t)10u * desc.hidden_dim * 2u
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> o_pre = [dev newBufferWithLength:(size_t)10u * desc.hidden_dim * 2u
                                           options:MTLResourceStorageModeShared];
    memcpy(x_pre.contents, x_all.contents, (size_t)10u * desc.hidden_dim * 2u);
    CHECK(bm_transformer_w4a16_run(layer, &bw, (__bridge void *)x_pre,
                                   (__bridge void *)k_dec,
                                   (__bridge void *)v_dec,
                                   (__bridge void *)o_pre, 10u, 0u,
                                   BM_TRANSFORMER_GPU, NULL) == BM_OK);

    uint16_t *out_step = calloc(x_elems, 2u);
    memcpy(out_step, o_pre.contents, (size_t)10u * desc.hidden_dim * 2u);
    id<MTLBuffer> x1 = [dev newBufferWithLength:(size_t)desc.hidden_dim * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> o1 = [dev newBufferWithLength:(size_t)desc.hidden_dim * 2u
                                        options:MTLResourceStorageModeShared];
    for (uint32_t pos = 10u; pos < total_toks; pos++) {
        memcpy(x1.contents,
               (const uint16_t *)x_all.contents + (size_t)pos * desc.hidden_dim,
               (size_t)desc.hidden_dim * 2u);
        CHECK(bm_transformer_w4a16_run(layer, &bw, (__bridge void *)x1,
                                       (__bridge void *)k_dec,
                                       (__bridge void *)v_dec,
                                       (__bridge void *)o1, 1u, pos,
                                       BM_TRANSFORMER_GPU, NULL) == BM_OK);
        memcpy(out_step + (size_t)pos * desc.hidden_dim, o1.contents,
               (size_t)desc.hidden_dim * 2u);
    }
    check_f16_vs_f16(out_step, out_full.contents, x_elems, 4e-3, 4e-3,
                     "autoreg 1-by-1 vs full out");
    check_f16_vs_f16(k_dec.contents, k_full.contents, kv_elems, 2e-3, 2e-3,
                     "autoreg 1-by-1 vs full k_cache");
    check_f16_vs_f16(v_dec.contents, v_full.contents, kv_elems, 2e-3, 2e-3,
                     "autoreg 1-by-1 vs full v_cache");

    // 3. Prefill tokens 0..9 + 1 chunked prefill step (seq_q = 6, pos = 10)
    id<MTLBuffer> k_chk = [dev newBufferWithLength:kv_elems * 2u
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> v_chk = [dev newBufferWithLength:kv_elems * 2u
                                           options:MTLResourceStorageModeShared];
    memset(k_chk.contents, 0, kv_elems * 2u);
    memset(v_chk.contents, 0, kv_elems * 2u);
    CHECK(bm_transformer_w4a16_run(layer, &bw, (__bridge void *)x_pre,
                                   (__bridge void *)k_chk,
                                   (__bridge void *)v_chk,
                                   (__bridge void *)o_pre, 10u, 0u,
                                   BM_TRANSFORMER_GPU, NULL) == BM_OK);
    id<MTLBuffer> x6 = [dev newBufferWithLength:(size_t)6u * desc.hidden_dim * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> o6 = [dev newBufferWithLength:(size_t)6u * desc.hidden_dim * 2u
                                        options:MTLResourceStorageModeShared];
    memcpy(x6.contents,
           (const uint16_t *)x_all.contents + (size_t)10u * desc.hidden_dim,
           (size_t)6u * desc.hidden_dim * 2u);
    CHECK(bm_transformer_w4a16_run(layer, &bw, (__bridge void *)x6,
                                   (__bridge void *)k_chk,
                                   (__bridge void *)v_chk, (__bridge void *)o6,
                                   6u, 10u, BM_TRANSFORMER_GPU, NULL) == BM_OK);
    memcpy(out_step, o_pre.contents, (size_t)10u * desc.hidden_dim * 2u);
    memcpy(out_step + (size_t)10u * desc.hidden_dim, o6.contents,
           (size_t)6u * desc.hidden_dim * 2u);
    check_f16_vs_f16(out_step, out_full.contents, x_elems, 4e-3, 4e-3,
                     "autoreg chunked vs full out");
    check_f16_vs_f16(k_chk.contents, k_full.contents, kv_elems, 2e-3, 2e-3,
                     "autoreg chunked vs full k_cache");
    check_f16_vs_f16(v_chk.contents, v_full.contents, kv_elems, 2e-3, 2e-3,
                     "autoreg chunked vs full v_cache");

    free(out_step);
    free(k_ref);
    free(v_ref);
    free(o_ref);
    bm_transformer_w4a16_free(layer);
}

static void test_gpu_vs_hetero_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const uint32_t ms[] = {1u, 33u, 128u};
    for (int hz = 0; hz < 2; hz++) {
        // inter = 2048 ensures M=128 exercises the GPU SwiGLU path inside
        // hetero (128 * 2048 = 262144), while M=1 and M=33 exercise CPU SwiGLU!
        bm_transformer_w4a16_desc desc = {
            .hidden_dim = 512u,
            .intermediate_dim = 2048u,
            .heads_q = 4u,
            .heads_kv = 2u,
            .head_dim = 128u,
            .group_size = 64u,
            .max_seq_len = 160u,
            .eps = 1e-5f,
            .rope_theta = 500000.0f,
            .rope_layout =
                hz ? BM_ROPE_HALF_SPLIT : BM_ROPE_INTERLEAVED,
            .has_zeros = hz,
        };
        BMTestLayerBundle *b = make_bundle(dev, &desc, 0x6600u + (uint32_t)hz * 50u);
        bm_transformer_w4a16_weights bw = bundle_weights(b);
        bm_transformer_w4a16 *layer = NULL;
        CHECK(bm_transformer_w4a16_create((__bridge void *)dev,
                                          (__bridge void *)q, &desc, &layer,
                                          NULL, 0u) == BM_OK);
        if (layer == NULL) {
            continue;
        }
        const size_t kv_elems =
            (size_t)desc.heads_kv * desc.max_seq_len * desc.head_dim;

        for (size_t mi = 0u; mi < sizeof ms / sizeof ms[0]; mi++) {
            const uint32_t M = ms[mi];
            const uint32_t pos = (M == 1u) ? 31u : 12u;
            const size_t x_elems = (size_t)M * desc.hidden_dim;
            id<MTLBuffer> xb = [dev newBufferWithLength:x_elems * 2u
                                                options:MTLResourceStorageModeShared];
            id<MTLBuffer> og = [dev newBufferWithLength:x_elems * 2u
                                                options:MTLResourceStorageModeShared];
            id<MTLBuffer> oh = [dev newBufferWithLength:x_elems * 2u
                                                options:MTLResourceStorageModeShared];
            id<MTLBuffer> kg = [dev newBufferWithLength:kv_elems * 2u
                                                options:MTLResourceStorageModeShared];
            id<MTLBuffer> vg = [dev newBufferWithLength:kv_elems * 2u
                                                options:MTLResourceStorageModeShared];
            id<MTLBuffer> kh = [dev newBufferWithLength:kv_elems * 2u
                                                options:MTLResourceStorageModeShared];
            id<MTLBuffer> vh = [dev newBufferWithLength:kv_elems * 2u
                                                options:MTLResourceStorageModeShared];
            fill_f16_range(xb.contents, x_elems, 0x6700u + M + (uint32_t)hz,
                           -1.0f, 1.0f);
            fill_f16_range(kg.contents, kv_elems, 0x6800u + M, -0.5f, 0.5f);
            fill_f16_range(vg.contents, kv_elems, 0x6900u + M, -0.5f, 0.5f);
            memcpy(kh.contents, kg.contents, kv_elems * 2u);
            memcpy(vh.contents, vg.contents, kv_elems * 2u);

            CHECK(bm_transformer_w4a16_prepare(layer, M, pos,
                                               BM_TRANSFORMER_HETERO, NULL,
                                               0u) == BM_OK);
            double g_ns = 0.0, h_ns = 0.0;
            CHECK(bm_transformer_w4a16_run(
                      layer, &bw, (__bridge void *)xb, (__bridge void *)kg,
                      (__bridge void *)vg, (__bridge void *)og, M, pos,
                      BM_TRANSFORMER_GPU, &g_ns) == BM_OK);
            CHECK(bm_transformer_w4a16_run(
                      layer, &bw, (__bridge void *)xb, (__bridge void *)kh,
                      (__bridge void *)vh, (__bridge void *)oh, M, pos,
                      BM_TRANSFORMER_HETERO, &h_ns) == BM_OK);
            CHECK(g_ns > 0.0 && h_ns > 0.0);

            char lbl[96];
            snprintf(lbl, sizeof lbl, "gpu_vs_hetero M=%u hz=%d out", M, hz);
            check_f16_vs_f16(oh.contents, og.contents, x_elems, 4e-3, 4e-3, lbl);
            snprintf(lbl, sizeof lbl, "gpu_vs_hetero M=%u hz=%d k", M, hz);
            check_f16_vs_f16(kh.contents, kg.contents, kv_elems, 2e-3, 2e-3, lbl);
            snprintf(lbl, sizeof lbl, "gpu_vs_hetero M=%u hz=%d v", M, hz);
            check_f16_vs_f16(vh.contents, vg.contents, kv_elems, 2e-3, 2e-3, lbl);
        }
        bm_transformer_w4a16_free(layer);
    }
}

static void test_two_layer_stacked_encode(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_transformer_w4a16_desc desc = {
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
    };
    BMTestLayerBundle *b0 = make_bundle(dev, &desc, 0x7100u);
    BMTestLayerBundle *b1 = make_bundle(dev, &desc, 0x7200u);
    bm_transformer_w4a16_weights w0 = bundle_weights(b0);
    bm_transformer_w4a16_weights w1 = bundle_weights(b1);
    host_weights hw0 = bundle_host_weights(b0);
    host_weights hw1 = bundle_host_weights(b1);

    bm_transformer_w4a16 *l0 = NULL, *l1 = NULL;
    CHECK(bm_transformer_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &desc, &l0, NULL, 0u) == BM_OK);
    CHECK(bm_transformer_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &desc, &l1, NULL, 0u) == BM_OK);
    if (!l0 || !l1) {
        bm_transformer_w4a16_free(l0);
        bm_transformer_w4a16_free(l1);
        return;
    }

    const uint32_t seqs[2] = {1u, 16u};
    const uint32_t poss[2] = {15u, 0u};
    const size_t kv_elems =
        (size_t)desc.heads_kv * desc.max_seq_len * desc.head_dim;

    for (int t = 0; t < 2; t++) {
        const uint32_t M = seqs[t], pos = poss[t];
        const size_t x_elems = (size_t)M * desc.hidden_dim;
        CHECK(bm_transformer_w4a16_prepare(l0, M, pos, BM_TRANSFORMER_GPU, NULL,
                                           0u) == BM_OK);
        CHECK(bm_transformer_w4a16_prepare(l1, M, pos, BM_TRANSFORMER_GPU, NULL,
                                           0u) == BM_OK);

        id<MTLBuffer> xb = [dev newBufferWithLength:x_elems * 2u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> mid = [dev newBufferWithLength:x_elems * 2u
                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob = [dev newBufferWithLength:x_elems * 2u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> k0 = [dev newBufferWithLength:kv_elems * 2u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> v0 = [dev newBufferWithLength:kv_elems * 2u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> k1 = [dev newBufferWithLength:kv_elems * 2u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> v1 = [dev newBufferWithLength:kv_elems * 2u
                                            options:MTLResourceStorageModeShared];
        fill_f16_range(xb.contents, x_elems, 0x7300u + (uint32_t)t, -1.0f, 1.0f);
        fill_f16_range(k0.contents, kv_elems, 0x7400u + (uint32_t)t, -0.5f, 0.5f);
        fill_f16_range(v0.contents, kv_elems, 0x7500u + (uint32_t)t, -0.5f, 0.5f);
        fill_f16_range(k1.contents, kv_elems, 0x7600u + (uint32_t)t, -0.5f, 0.5f);
        fill_f16_range(v1.contents, kv_elems, 0x7700u + (uint32_t)t, -0.5f, 0.5f);

        double *k0r = malloc(kv_elems * sizeof(double));
        double *v0r = malloc(kv_elems * sizeof(double));
        double *k1r = malloc(kv_elems * sizeof(double));
        double *v1r = malloc(kv_elems * sizeof(double));
        double *m_ref = malloc(x_elems * sizeof(double));
        double *o_ref = malloc(x_elems * sizeof(double));
        uint16_t *m_f16 = malloc(x_elems * 2u);
        for (size_t i = 0u; i < kv_elems; i++) {
            k0r[i] = f16_to_f32(((const uint16_t *)k0.contents)[i]);
            v0r[i] = f16_to_f32(((const uint16_t *)v0.contents)[i]);
            k1r[i] = f16_to_f32(((const uint16_t *)k1.contents)[i]);
            v1r[i] = f16_to_f32(((const uint16_t *)v1.contents)[i]);
        }
        ref_transformer_layer_f64(&desc, &hw0, xb.contents, k0r, v0r, m_ref, M,
                                  pos);
        for (size_t i = 0u; i < x_elems; i++) {
            m_f16[i] = f32_to_f16((float)m_ref[i]);
        }
        ref_transformer_layer_f64(&desc, &hw1, m_f16, k1r, v1r, o_ref, M, pos);

        // Chain both layers into ONE MTLCommandBuffer!
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(cb != nil);
        CHECK(bm_transformer_w4a16_encode(
                  l0, (__bridge void *)cb, &w0, (__bridge void *)xb,
                  (__bridge void *)k0, (__bridge void *)v0,
                  (__bridge void *)mid, M, pos) == BM_OK);
        CHECK(bm_transformer_w4a16_encode(
                  l1, (__bridge void *)cb, &w1, (__bridge void *)mid,
                  (__bridge void *)k1, (__bridge void *)v1, (__bridge void *)ob,
                  M, pos) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);

        check_f16_vs_f64(ob.contents, o_ref, x_elems, 1.2e-2, 1.2e-2,
                         t == 0 ? "2-layer decode out" : "2-layer prefill out");
        check_f16_vs_f64(k1.contents, k1r, kv_elems, 6e-3, 6e-3,
                         "2-layer k1_cache");
        check_f16_vs_f64(v1.contents, v1r, kv_elems, 6e-3, 6e-3,
                         "2-layer v1_cache");

        free(k0r);
        free(v0r);
        free(k1r);
        free(v1r);
        free(m_ref);
        free(o_ref);
        free(m_f16);
    }

    bm_transformer_w4a16_free(l0);
    bm_transformer_w4a16_free(l1);
}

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

static void test_mpsgraph_parity_case(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                      uint32_t Hq, uint32_t Hkv, uint32_t D,
                                      uint32_t inter, uint32_t M, uint32_t C,
                                      const char *tag)
{
    const uint32_t H = Hq * D;
    const uint32_t gs = 64u;
    const uint32_t pos = C - M;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    bm_transformer_w4a16_desc desc = {
        .hidden_dim = H,
        .intermediate_dim = inter,
        .heads_q = Hq,
        .heads_kv = Hkv,
        .head_dim = D,
        .group_size = gs,
        .max_seq_len = C,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .has_zeros = 1,
    };
    BMTestLayerBundle *b = make_bundle(dev, &desc, 0x8100u + M * 13u + C);
    bm_transformer_w4a16_weights bw = bundle_weights(b);
    bm_transformer_w4a16 *layer = NULL;
    CHECK(bm_transformer_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &desc, &layer, NULL, 0u) == BM_OK);
    if (!layer) {
        return;
    }

    const size_t x_elems = (size_t)M * H;
    const size_t kv_elems = (size_t)Hkv * C * D;
    id<MTLBuffer> xb = [dev newBufferWithLength:x_elems * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> o_ours = [dev newBufferWithLength:x_elems * 2u
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> o_mps = [dev newBufferWithLength:x_elems * 2u
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> k_ours = [dev newBufferWithLength:kv_elems * 2u
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> v_ours = [dev newBufferWithLength:kv_elems * 2u
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> k_new = [dev newBufferWithLength:(size_t)Hkv * M * D * 2u
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> v_new = [dev newBufferWithLength:(size_t)Hkv * M * D * 2u
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> k_hist =
        pos > 0u ? [dev newBufferWithLength:(size_t)Hkv * pos * D * 2u
                                    options:MTLResourceStorageModeShared]
                 : nil;
    id<MTLBuffer> v_hist =
        pos > 0u ? [dev newBufferWithLength:(size_t)Hkv * pos * D * 2u
                                    options:MTLResourceStorageModeShared]
                 : nil;

    fill_f16_range(xb.contents, x_elems, 0x8200u + M, -1.0f, 1.0f);
    fill_f16_range(k_ours.contents, kv_elems, 0x8300u + C, -0.5f, 0.5f);
    fill_f16_range(v_ours.contents, kv_elems, 0x8400u + C, -0.5f, 0.5f);
    if (pos > 0u) {
        for (uint32_t h = 0u; h < Hkv; h++) {
            memcpy((uint16_t *)k_hist.contents + (size_t)h * pos * D,
                   (const uint16_t *)k_ours.contents + (size_t)h * C * D,
                   (size_t)pos * D * 2u);
            memcpy((uint16_t *)v_hist.contents + (size_t)h * pos * D,
                   (const uint16_t *)v_ours.contents + (size_t)h * C * D,
                   (size_t)pos * D * 2u);
        }
    }

    CHECK(bm_transformer_w4a16_run(
              layer, &bw, (__bridge void *)xb, (__bridge void *)k_ours,
              (__bridge void *)v_ours, (__bridge void *)o_ours, M, pos,
              BM_TRANSFORMER_GPU, NULL) == BM_OK);

    // Precompute FP16 cos/sin for MPSGraph
    id<MTLBuffer> c16 = [dev newBufferWithLength:(size_t)M * (D / 2u) * 2u
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> s16 = [dev newBufferWithLength:(size_t)M * (D / 2u) * 2u
                                         options:MTLResourceStorageModeShared];
    uint16_t *cp = c16.contents, *sp = s16.contents;
    for (uint32_t s = 0u; s < M; s++) {
        for (uint32_t j = 0u; j < D / 2u; j++) {
            double ang = (double)(pos + s) *
                         pow((double)desc.rope_theta, -2.0 * (double)j / D);
            cp[(size_t)s * (D / 2u) + j] = f32_to_f16((float)cos(ang));
            sp[(size_t)s * (D / 2u) + j] = f32_to_f16((float)sin(ang));
        }
    }

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *tx = [g placeholderWithShape:@[ @(M), @(H) ]
                                        dataType:MPSDataTypeFloat16
                                            name:@"x"];
    MPSGraphTensor *tn1 = [g placeholderWithShape:@[ @1, @(H) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"n1"];
    MPSGraphTensor *tn2 = [g placeholderWithShape:@[ @1, @(H) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"n2"];
    MPSGraphTensor *tc = [g placeholderWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                                        dataType:MPSDataTypeFloat16
                                            name:@"c"];
    MPSGraphTensor *ts = [g placeholderWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                                        dataType:MPSDataTypeFloat16
                                            name:@"s"];
    MPSGraphTensor *twqkv = [g placeholderWithShape:@[ @(n_qkv), @(H) ]
                                           dataType:MPSDataTypeUInt4
                                               name:@"wqkv"];
    MPSGraphTensor *tsqkv = [g placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                                           dataType:MPSDataTypeFloat16
                                               name:@"sqkv"];
    MPSGraphTensor *tzqkv = [g placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                                           dataType:MPSDataTypeUInt4
                                               name:@"zqkv"];
    MPSGraphTensor *two = [g placeholderWithShape:@[ @(H), @(H) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"wo"];
    MPSGraphTensor *tso = [g placeholderWithShape:@[ @(H), @(H / gs) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"so"];
    MPSGraphTensor *tzo = [g placeholderWithShape:@[ @(H), @(H / gs) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"zo"];
    MPSGraphTensor *twgu = [g placeholderWithShape:@[ @(n_gu), @(H) ]
                                          dataType:MPSDataTypeUInt4
                                              name:@"wgu"];
    MPSGraphTensor *tsgu = [g placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"sgu"];
    MPSGraphTensor *tzgu = [g placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                          dataType:MPSDataTypeUInt4
                                              name:@"zgu"];
    MPSGraphTensor *twd = [g placeholderWithShape:@[ @(H), @(inter) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"wd"];
    MPSGraphTensor *tsd = [g placeholderWithShape:@[ @(H), @(inter / gs) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"sd"];
    MPSGraphTensor *tzd = [g placeholderWithShape:@[ @(H), @(inter / gs) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"zd"];

    NSMutableDictionary *feeds = [NSMutableDictionary dictionaryWithDictionary:@{
        tx : [[MPSGraphTensorData alloc] initWithMTLBuffer:xb
                                                     shape:@[ @(M), @(H) ]
                                                  dataType:MPSDataTypeFloat16],
        tn1 : [[MPSGraphTensorData alloc] initWithMTLBuffer:b.normAttnW
                                                      shape:@[ @1, @(H) ]
                                                   dataType:MPSDataTypeFloat16],
        tn2 : [[MPSGraphTensorData alloc] initWithMTLBuffer:b.normFfnW
                                                      shape:@[ @1, @(H) ]
                                                   dataType:MPSDataTypeFloat16],
        tc : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:c16
                        shape:@[ @1, @1, @(M), @(D / 2u) ]
                     dataType:MPSDataTypeFloat16],
        ts : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:s16
                        shape:@[ @1, @1, @(M), @(D / 2u) ]
                     dataType:MPSDataTypeFloat16],
        twqkv : [[MPSGraphTensorData alloc] initWithMTLBuffer:b.qkvW
                                                        shape:@[ @(n_qkv), @(H) ]
                                                     dataType:MPSDataTypeUInt4],
        tsqkv : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:b.qkvS
                        shape:@[ @(n_qkv), @(H / gs) ]
                     dataType:MPSDataTypeFloat16],
        tzqkv : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:b.qkvZ
                        shape:@[ @(n_qkv), @(H / gs) ]
                     dataType:MPSDataTypeUInt4],
        two : [[MPSGraphTensorData alloc] initWithMTLBuffer:b.oW
                                                      shape:@[ @(H), @(H) ]
                                                   dataType:MPSDataTypeUInt4],
        tso : [[MPSGraphTensorData alloc] initWithMTLBuffer:b.oS
                                                      shape:@[ @(H), @(H / gs) ]
                                                   dataType:MPSDataTypeFloat16],
        tzo : [[MPSGraphTensorData alloc] initWithMTLBuffer:b.oZ
                                                      shape:@[ @(H), @(H / gs) ]
                                                   dataType:MPSDataTypeUInt4],
        twgu : [[MPSGraphTensorData alloc] initWithMTLBuffer:b.guW
                                                       shape:@[ @(n_gu), @(H) ]
                                                    dataType:MPSDataTypeUInt4],
        tsgu : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:b.guS
                        shape:@[ @(n_gu), @(H / gs) ]
                     dataType:MPSDataTypeFloat16],
        tzgu : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:b.guZ
                        shape:@[ @(n_gu), @(H / gs) ]
                     dataType:MPSDataTypeUInt4],
        twd : [[MPSGraphTensorData alloc] initWithMTLBuffer:b.dnW
                                                      shape:@[ @(H), @(inter) ]
                                                   dataType:MPSDataTypeUInt4],
        tsd : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:b.dnS
                        shape:@[ @(H), @(inter / gs) ]
                     dataType:MPSDataTypeFloat16],
        tzd : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:b.dnZ
                        shape:@[ @(H), @(inter / gs) ]
                     dataType:MPSDataTypeUInt4],
    }];

    MPSGraphTensor *xf = [g castTensor:tx toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *h1 = [g
        castTensor:mps_rmsnorm(g, xf,
                               [g castTensor:tn1
                                      toType:MPSDataTypeFloat32
                                        name:nil],
                               desc.eps)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *qkv = mps_w4_proj(g, h1, twqkv, tsqkv, tzqkv);
    MPSGraphTensor *q4 = [g
        transposeTensor:[g reshapeTensor:[g sliceTensor:qkv
                                              dimension:1
                                                  start:0
                                                 length:H
                                                   name:nil]
                               withShape:@[ @1, @(M), @(Hq), @(D) ]
                                    name:nil]
              dimension:1
          withDimension:2
                   name:nil];
    MPSGraphTensor *k4 = [g
        transposeTensor:[g reshapeTensor:[g sliceTensor:qkv
                                              dimension:1
                                                  start:H
                                                 length:Hkv * D
                                                   name:nil]
                               withShape:@[ @1, @(M), @(Hkv), @(D) ]
                                    name:nil]
              dimension:1
          withDimension:2
                   name:nil];
    MPSGraphTensor *v4 = [g
        transposeTensor:[g reshapeTensor:[g sliceTensor:qkv
                                              dimension:1
                                                  start:H + Hkv * D
                                                 length:Hkv * D
                                                   name:nil]
                               withShape:@[ @1, @(M), @(Hkv), @(D) ]
                                    name:nil]
              dimension:1
          withDimension:2
                   name:nil];
    MPSGraphTensor *qr = mps_rope_half(g, q4, tc, ts, D / 2u);
    MPSGraphTensor *kr = mps_rope_half(g, k4, tc, ts, D / 2u);
    MPSGraphTensor *k_all = kr, *v_all = v4;
    if (pos > 0u) {
        MPSGraphTensor *tkh =
            [g placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                           dataType:MPSDataTypeFloat16
                               name:@"kh"];
        MPSGraphTensor *tvh =
            [g placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                           dataType:MPSDataTypeFloat16
                               name:@"vh"];
        feeds[tkh] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:k_hist
                        shape:@[ @1, @(Hkv), @(pos), @(D) ]
                     dataType:MPSDataTypeFloat16];
        feeds[tvh] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:v_hist
                        shape:@[ @1, @(Hkv), @(pos), @(D) ]
                     dataType:MPSDataTypeFloat16];
        k_all = [g concatTensors:@[ tkh, kr ] dimension:2 name:nil];
        v_all = [g concatTensors:@[ tvh, v4 ] dimension:2 name:nil];
    }

    MPSGraphTensor *att4 = nil;
    if (M > 1u) {
        if (@available(macOS 27.0, *)) {
            MPSGraphSDPADescriptor *sd = [MPSGraphSDPADescriptor new];
            sd.scale = 1.0f / sqrtf((float)D);
            sd.isCausal = YES;
            att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                     keyTensor:k_all
                                                   valueTensor:v_all
                                                    descriptor:sd
                                                          name:nil];
        }
    } else {
        att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                 keyTensor:k_all
                                               valueTensor:v_all
                                                maskTensor:nil
                                                     scale:1.0f / sqrtf((float)D)
                                                      name:nil];
    }
    CHECK(att4 != nil);
    MPSGraphTensor *att_f =
        [g reshapeTensor:[g transposeTensor:att4
                                  dimension:1
                              withDimension:2
                                       name:nil]
               withShape:@[ @(M), @(H) ]
                    name:nil];
    MPSGraphTensor *o_out = mps_w4_proj(g, att_f, two, tso, tzo);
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
                               desc.eps)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *gu = mps_w4_proj(g, h2, twgu, tsgu, tzgu);
    MPSGraphTensor *gf =
        [g castTensor:[g sliceTensor:gu dimension:1 start:0 length:inter name:nil]
               toType:MPSDataTypeFloat32
                 name:nil];
    MPSGraphTensor *uf = [g
        castTensor:[g sliceTensor:gu
                        dimension:1
                            start:inter
                           length:inter
                             name:nil]
            toType:MPSDataTypeFloat32
              name:nil];
    MPSGraphTensor *silu =
        [g multiplicationWithPrimaryTensor:gf
                           secondaryTensor:[g sigmoidWithTensor:gf name:nil]
                                      name:nil];
    MPSGraphTensor *ffn =
        [g castTensor:[g multiplicationWithPrimaryTensor:silu
                                         secondaryTensor:uf
                                                    name:nil]
               toType:MPSDataTypeFloat16
                 name:nil];
    MPSGraphTensor *dn = mps_w4_proj(g, ffn, twd, tsd, tzd);
    MPSGraphTensor *yout = [g
        castTensor:[g additionWithPrimaryTensor:res_f
                                secondaryTensor:[g castTensor:dn
                                                       toType:MPSDataTypeFloat32
                                                         name:nil]
                                           name:nil]
            toType:MPSDataTypeFloat16
              name:nil];

    NSDictionary *res = @{
        yout : [[MPSGraphTensorData alloc] initWithMTLBuffer:o_mps
                                                       shape:@[ @(M), @(H) ]
                                                    dataType:MPSDataTypeFloat16],
        kr : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:k_new
                        shape:@[ @1, @(Hkv), @(M), @(D) ]
                     dataType:MPSDataTypeFloat16],
        v4 : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:v_new
                        shape:@[ @1, @(Hkv), @(M), @(D) ]
                     dataType:MPSDataTypeFloat16],
    };

    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
    [g encodeToCommandBuffer:mcb
                       feeds:feeds
            targetOperations:nil
           resultsDictionary:res
         executionDescriptor:nil];
    [mcb commit];
    [mcb waitUntilCompleted];
    CHECK(mcb.status == MTLCommandBufferStatusCompleted);

    check_f16_vs_f16(o_ours.contents, o_mps.contents, x_elems, 6e-3, 6e-3, tag);

    // Also verify appended K and V slices match MPSGraph!
    for (uint32_t h = 0u; h < Hkv; h++) {
        const uint16_t *ko =
            (const uint16_t *)k_ours.contents + ((size_t)h * C + pos) * D;
        const uint16_t *km =
            (const uint16_t *)k_new.contents + (size_t)h * M * D;
        const uint16_t *vo =
            (const uint16_t *)v_ours.contents + ((size_t)h * C + pos) * D;
        const uint16_t *vm =
            (const uint16_t *)v_new.contents + (size_t)h * M * D;
        check_f16_vs_f16(ko, km, (size_t)M * D, 4e-3, 4e-3, "mps k_new");
        check_f16_vs_f16(vo, vm, (size_t)M * D, 4e-3, 4e-3, "mps v_new");
    }

    bm_transformer_w4a16_free(layer);
}

static void test_error_handling_and_private_buffers(id<MTLDevice> dev,
                                                    id<MTLCommandQueue> q)
{
    bm_transformer_w4a16_desc desc = {
        .hidden_dim = 128u,
        .intermediate_dim = 256u,
        .heads_q = 2u,
        .heads_kv = 1u,
        .head_dim = 64u,
        .group_size = 64u,
        .max_seq_len = 16u,
        .eps = 1e-5f,
        .rope_theta = 10000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .has_zeros = 1,
    };
    BMTestLayerBundle *b = make_bundle(dev, &desc, 0x9100u);
    bm_transformer_w4a16_weights bw = bundle_weights(b);
    bm_transformer_w4a16 *layer = NULL;
    CHECK(bm_transformer_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &desc, &layer, NULL, 0u) == BM_OK);
    if (!layer) {
        return;
    }

    const uint32_t M = 4u, pos = 4u;
    const size_t x_b = (size_t)M * desc.hidden_dim * 2u; // 1 KiB (< 16 KiB!)
    const size_t kv_b =
        (size_t)desc.heads_kv * desc.max_seq_len * desc.head_dim * 2u; // 2 KiB
    id<MTLBuffer> xb = [dev newBufferWithLength:x_b
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> ob = [dev newBufferWithLength:x_b
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> kc = [dev newBufferWithLength:kv_b
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> vc = [dev newBufferWithLength:kv_b
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> tiny = [dev newBufferWithLength:16u
                                          options:MTLResourceStorageModeShared];

    // Basic invalid args
    CHECK(bm_transformer_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &desc, NULL, NULL, 0u) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_prepare(NULL, M, pos, BM_TRANSFORMER_GPU, NULL,
                                       0u) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_prepare(layer, 0u, 0u, BM_TRANSFORMER_GPU, NULL,
                                       0u) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_prepare(layer, 8u, 9u, BM_TRANSFORMER_GPU, NULL,
                                       0u) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_prepare(layer, 4u, 0u, (bm_transformer_mode)99,
                                       NULL, 0u) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_run(layer, NULL, (__bridge void *)xb,
                                   (__bridge void *)kc, (__bridge void *)vc,
                                   (__bridge void *)ob, M, pos,
                                   BM_TRANSFORMER_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_run(layer, &bw, (__bridge void *)xb,
                                   (__bridge void *)kc, (__bridge void *)vc,
                                   (__bridge void *)ob, 0u, pos,
                                   BM_TRANSFORMER_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_run(layer, &bw, (__bridge void *)xb,
                                   (__bridge void *)kc, (__bridge void *)vc,
                                   (__bridge void *)ob, 8u, 9u,
                                   BM_TRANSFORMER_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_run(layer, &bw, (__bridge void *)xb,
                                   (__bridge void *)kc, (__bridge void *)vc,
                                   (__bridge void *)ob, M, pos,
                                   (bm_transformer_mode)7, NULL) == BM_ERR_ARG);

    // Undersized buffer rejection on EVERY ONE of the 18 buffers (GPU + HETERO)
    void *orig_ptrs[18] = {
        (__bridge void *)xb, (__bridge void *)kc, (__bridge void *)vc,
        (__bridge void *)ob, bw.norm_attn_w,      bw.norm_ffn_w,
        bw.qkv_w,            bw.qkv_s,            bw.qkv_z,
        bw.o_w,              bw.o_s,              bw.o_z,
        bw.gate_up_w,        bw.gate_up_s,        bw.gate_up_z,
        bw.down_w,           bw.down_s,           bw.down_z,
    };
    for (int idx = 0; idx < 18; idx++) {
        // Test undersized (16B) and NULL on each slot
        for (int kind = 0; kind < 2; kind++) {
            void *rep = (kind == 0) ? (__bridge void *)tiny : NULL;
            // Skip tiny check if buffer's required size happens to be <= 16B
            id<MTLBuffer> obuf = (__bridge id<MTLBuffer>)orig_ptrs[idx];
            if (kind == 0 && obuf.length <= 16u) {
                continue;
            }
            void *cur[18];
            memcpy(cur, orig_ptrs, sizeof cur);
            cur[idx] = rep;
            bm_transformer_w4a16_weights tw = {
                cur[4],  cur[5],  cur[6],  cur[7],  cur[8],  cur[9],  cur[10],
                cur[11], cur[12], cur[13], cur[14], cur[15], cur[16], cur[17],
            };
            CHECK(bm_transformer_w4a16_run(layer, &tw, cur[0], cur[1], cur[2],
                                           cur[3], M, pos, BM_TRANSFORMER_GPU,
                                           NULL) == BM_ERR_ARG);
            CHECK(bm_transformer_w4a16_run(layer, &tw, cur[0], cur[1], cur[2],
                                           cur[3], M, pos,
                                           BM_TRANSFORMER_HETERO,
                                           NULL) == BM_ERR_ARG);
        }
    }

    // MTLStorageModePrivate rejection on EVERY ONE of the 18 buffers in HETERO!
    // Note: every buffer here is < 16 KiB (256 B..16 KiB), specifically
    // exercising the macOS Metal < 16 KiB private-buffer .contents != NULL quirk!
    for (int idx = 0; idx < 18; idx++) {
        id<MTLBuffer> orig = (__bridge id<MTLBuffer>)orig_ptrs[idx];
        id<MTLBuffer> priv =
            [dev newBufferWithLength:orig.length
                             options:MTLResourceStorageModePrivate];
        CHECK(priv != nil && priv.storageMode == MTLStorageModePrivate);
        void *cur[18];
        memcpy(cur, orig_ptrs, sizeof cur);
        cur[idx] = (__bridge void *)priv;
        bm_transformer_w4a16_weights tw = {
            cur[4],  cur[5],  cur[6],  cur[7],  cur[8],  cur[9],  cur[10],
            cur[11], cur[12], cur[13], cur[14], cur[15], cur[16], cur[17],
        };
        CHECK(bm_transformer_w4a16_run(layer, &tw, cur[0], cur[1], cur[2],
                                       cur[3], M, pos, BM_TRANSFORMER_HETERO,
                                       NULL) == BM_ERR_ARG);
    }

    // Verify GPU mode ACCEPTS a private output buffer cleanly!
    id<MTLBuffer> priv_out =
        [dev newBufferWithLength:x_b options:MTLResourceStorageModePrivate];
    CHECK(bm_transformer_w4a16_run(layer, &bw, (__bridge void *)xb,
                                   (__bridge void *)kc, (__bridge void *)vc,
                                   (__bridge void *)priv_out, M, pos,
                                   BM_TRANSFORMER_GPU, NULL) == BM_OK);

    // Unexpected non-NULL zeros when has_zeros == 0 must return BM_ERR_ARG!
    bm_transformer_w4a16_desc sym_desc = desc;
    sym_desc.has_zeros = 0;
    bm_transformer_w4a16 *sym_layer = NULL;
    CHECK(bm_transformer_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &sym_desc, &sym_layer, NULL,
                                      0u) == BM_OK);
    if (sym_layer != NULL) {
        CHECK(bm_transformer_w4a16_run(sym_layer, &bw, (__bridge void *)xb,
                                       (__bridge void *)kc, (__bridge void *)vc,
                                       (__bridge void *)ob, M, pos,
                                       BM_TRANSFORMER_GPU,
                                       NULL) == BM_ERR_ARG);
        bm_transformer_w4a16_free(sym_layer);
    }

    bm_transformer_w4a16_free(layer);
}

static void test_strided_kv_poison(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const uint32_t dims[2] = {64u, 128u};
    const uint32_t ms[3] = {1u, 4u, 33u};
    const uint32_t poss[3] = {37u, 37u, 19u};
    const uint16_t nan_f16 = 0x7e00u;

    for (int di = 0; di < 2; di++) {
        const uint32_t D = dims[di];
        bm_transformer_w4a16_desc desc = {
            .hidden_dim = 8u * D,
            .intermediate_dim = 16u * D,
            .heads_q = 8u,
            .heads_kv = 2u,
            .head_dim = D,
            .group_size = 64u,
            .max_seq_len = 256u,
            .eps = 1e-5f,
            .rope_theta = 500000.0f,
            .rope_layout = BM_ROPE_HALF_SPLIT,
            .has_zeros = 1,
        };
        BMTestLayerBundle *b = make_bundle(dev, &desc, 0x9500u + D);
        bm_transformer_w4a16_weights bw = bundle_weights(b);
        host_weights hw = bundle_host_weights(b);
        bm_transformer_w4a16 *layer = NULL;
        CHECK(bm_transformer_w4a16_create((__bridge void *)dev,
                                          (__bridge void *)q, &desc, &layer,
                                          NULL, 0u) == BM_OK);
        if (!layer) {
            continue;
        }
        const size_t kv_elems =
            (size_t)desc.heads_kv * desc.max_seq_len * desc.head_dim;

        for (int ci = 0; ci < 3; ci++) {
            const uint32_t M = ms[ci];
            const uint32_t pos = poss[ci];
            const uint32_t seq_kv = pos + M;
            const size_t x_elems = (size_t)M * desc.hidden_dim;
            id<MTLBuffer> xb = [dev
                newBufferWithLength:x_elems * 2u
                            options:MTLResourceStorageModeShared];
            id<MTLBuffer> og = [dev
                newBufferWithLength:x_elems * 2u
                            options:MTLResourceStorageModeShared];
            id<MTLBuffer> oh = [dev
                newBufferWithLength:x_elems * 2u
                            options:MTLResourceStorageModeShared];
            id<MTLBuffer> kg = [dev
                newBufferWithLength:kv_elems * 2u
                            options:MTLResourceStorageModeShared];
            id<MTLBuffer> vg = [dev
                newBufferWithLength:kv_elems * 2u
                            options:MTLResourceStorageModeShared];
            id<MTLBuffer> kh = [dev
                newBufferWithLength:kv_elems * 2u
                            options:MTLResourceStorageModeShared];
            id<MTLBuffer> vh = [dev
                newBufferWithLength:kv_elems * 2u
                            options:MTLResourceStorageModeShared];

            fill_f16_range(xb.contents, x_elems, 0x9600u + D + M, -1.0f, 1.0f);
            fill_f16_range(kg.contents, kv_elems, 0x9700u + D + M, -0.5f, 0.5f);
            fill_f16_range(vg.contents, kv_elems, 0x9800u + D + M, -0.5f, 0.5f);

            // Poison every unused KV slot [pos, max_seq_len) with FP16 NaN.
            uint16_t *kgp = kg.contents, *vgp = vg.contents;
            for (uint32_t h = 0u; h < desc.heads_kv; h++) {
                for (uint32_t s = pos; s < desc.max_seq_len; s++) {
                    size_t off = ((size_t)h * desc.max_seq_len + s) * D;
                    for (uint32_t c = 0u; c < D; c++) {
                        kgp[off + c] = nan_f16;
                        vgp[off + c] = nan_f16;
                    }
                }
            }
            memcpy(kh.contents, kg.contents, kv_elems * 2u);
            memcpy(vh.contents, vg.contents, kv_elems * 2u);

            double *k_ref = calloc(kv_elems, sizeof(double));
            double *v_ref = calloc(kv_elems, sizeof(double));
            double *o_ref = calloc(x_elems, sizeof(double));
            for (uint32_t h = 0u; h < desc.heads_kv; h++) {
                for (uint32_t s = 0u; s < pos; s++) {
                    size_t off = ((size_t)h * desc.max_seq_len + s) * D;
                    for (uint32_t c = 0u; c < D; c++) {
                        k_ref[off + c] = f16_to_f32(kgp[off + c]);
                        v_ref[off + c] = f16_to_f32(vgp[off + c]);
                    }
                }
            }
            ref_transformer_layer_f64(&desc, &hw, xb.contents, k_ref, v_ref,
                                      o_ref, M, pos);

            CHECK(bm_transformer_w4a16_run(
                      layer, &bw, (__bridge void *)xb, (__bridge void *)kg,
                      (__bridge void *)vg, (__bridge void *)og, M, pos,
                      BM_TRANSFORMER_GPU, NULL) == BM_OK);
            check_f16_vs_f64(og.contents, o_ref, x_elems, 8e-3, 8e-3,
                             "strided poison GPU out vs ref");

            // Active KV [0, seq_kv) must match reference; trailing [seq_kv,
            // max_seq_len) must still contain exact untouched NaN sentinels.
            uint64_t touched_g = 0u;
            for (uint32_t h = 0u; h < desc.heads_kv; h++) {
                size_t head_off = (size_t)h * desc.max_seq_len * D;
                check_f16_vs_f64(kgp + head_off, k_ref + head_off,
                                 (size_t)seq_kv * D, 4e-3, 4e-3,
                                 "strided poison GPU K active");
                check_f16_vs_f64(vgp + head_off, v_ref + head_off,
                                 (size_t)seq_kv * D, 4e-3, 4e-3,
                                 "strided poison GPU V active");
                for (uint32_t s = seq_kv; s < desc.max_seq_len; s++) {
                    size_t off = head_off + (size_t)s * D;
                    for (uint32_t c = 0u; c < D; c++) {
                        if (kgp[off + c] != nan_f16 ||
                            vgp[off + c] != nan_f16) {
                            touched_g++;
                        }
                    }
                }
            }
            CHECK(touched_g == 0u);

            // Also test HETERO path on prefill (M == 33) with poisoned KV tail.
            if (M == 33u) {
                CHECK(bm_transformer_w4a16_run(
                          layer, &bw, (__bridge void *)xb, (__bridge void *)kh,
                          (__bridge void *)vh, (__bridge void *)oh, M, pos,
                          BM_TRANSFORMER_HETERO, NULL) == BM_OK);
                check_f16_vs_f64(oh.contents, o_ref, x_elems, 8e-3, 8e-3,
                                 "strided poison HETERO out vs ref");
                uint16_t *khp = kh.contents, *vhp = vh.contents;
                uint64_t touched_h = 0u;
                for (uint32_t h = 0u; h < desc.heads_kv; h++) {
                    size_t head_off = (size_t)h * desc.max_seq_len * D;
                    check_f16_vs_f64(khp + head_off, k_ref + head_off,
                                     (size_t)seq_kv * D, 4e-3, 4e-3,
                                     "strided poison HETERO K active");
                    check_f16_vs_f64(vhp + head_off, v_ref + head_off,
                                     (size_t)seq_kv * D, 4e-3, 4e-3,
                                     "strided poison HETERO V active");
                    for (uint32_t s = seq_kv; s < desc.max_seq_len; s++) {
                        size_t off = head_off + (size_t)s * D;
                        for (uint32_t c = 0u; c < D; c++) {
                            if (khp[off + c] != nan_f16 ||
                                vhp[off + c] != nan_f16) {
                                touched_h++;
                            }
                        }
                    }
                }
                CHECK(touched_h == 0u);
            }

            free(k_ref);
            free(v_ref);
            free(o_ref);
        }
        bm_transformer_w4a16_free(layer);
    }
}

static void run_hw_tests(void);

// ---------------------------------------------------------------------------
// Paged & quantized (Int8 / Q4) KV-cache hardware tests
// ---------------------------------------------------------------------------

@interface BMTestPagedKV : NSObject
@property(nonatomic, assign) bm_sdpa_paged_plan plan;
@property(nonatomic, strong) id<MTLBuffer> kCache;
@property(nonatomic, strong) id<MTLBuffer> vCache;
@property(nonatomic, strong) id<MTLBuffer> kScales;
@property(nonatomic, strong) id<MTLBuffer> vScales;
@property(nonatomic, strong) id<MTLBuffer> kZeros;
@property(nonatomic, strong) id<MTLBuffer> vZeros;
@property(nonatomic, strong) id<MTLBuffer> blockTables;
@property(nonatomic, strong) id<MTLBuffer> seqLens;
@property(nonatomic, strong) id<MTLBuffer> posOffsets;
@end

@implementation BMTestPagedKV
@end

static BMTestPagedKV *make_paged_kv(
    id<MTLDevice> dev, const bm_transformer_w4a16_desc *layer,
    const bm_transformer_w4a16_paged_kv_desc *paged, int with_pos_offsets)
{
    bm_sdpa_paged_plan plan;
    CHECK(bm_transformer_w4a16_paged_kv_desc_check(layer, paged, &plan) ==
          BM_OK);
    BMTestPagedKV *p = [BMTestPagedKV new];
    p.plan = plan;
    p.kCache = [dev newBufferWithLength:plan.k_cache_bytes
                                options:MTLResourceStorageModeShared];
    p.vCache = [dev newBufferWithLength:plan.v_cache_bytes
                                options:MTLResourceStorageModeShared];
    if (plan.k_scale_bytes > 0u) {
        p.kScales = [dev newBufferWithLength:plan.k_scale_bytes
                                     options:MTLResourceStorageModeShared];
        p.vScales = [dev newBufferWithLength:plan.v_scale_bytes
                                     options:MTLResourceStorageModeShared];
    }
    if (plan.k_zero_bytes > 0u) {
        p.kZeros = [dev newBufferWithLength:plan.k_zero_bytes
                                    options:MTLResourceStorageModeShared];
        p.vZeros = [dev newBufferWithLength:plan.v_zero_bytes
                                    options:MTLResourceStorageModeShared];
    }
    p.blockTables = [dev newBufferWithLength:plan.block_table_bytes
                                     options:MTLResourceStorageModeShared];
    p.seqLens = [dev newBufferWithLength:plan.seq_lens_bytes
                                 options:MTLResourceStorageModeShared];
    if (with_pos_offsets) {
        p.posOffsets = [dev newBufferWithLength:plan.seq_lens_bytes
                                        options:MTLResourceStorageModeShared];
    }
    return p;
}

static bm_transformer_w4a16_paged_kv_buffers paged_kv_bufs(BMTestPagedKV *p)
{
    bm_transformer_w4a16_paged_kv_buffers b = {
        .k_cache = (__bridge void *)p.kCache,
        .v_cache = (__bridge void *)p.vCache,
        .k_scales = (__bridge void *)p.kScales,
        .v_scales = (__bridge void *)p.vScales,
        .k_zeros = (__bridge void *)p.kZeros,
        .v_zeros = (__bridge void *)p.vZeros,
        .block_tables = (__bridge void *)p.blockTables,
        .seq_lens = (__bridge void *)p.seqLens,
        .pos_offsets = (__bridge void *)p.posOffsets,
    };
    return b;
}

static void fill_shuffled_block_table(uint32_t *bt, uint32_t batch,
                                      uint32_t mbps, uint32_t num_blocks,
                                      uint32_t seed)
{
    uint32_t *perm = malloc((size_t)num_blocks * sizeof(uint32_t));
    for (uint32_t i = 0u; i < num_blocks; i++) {
        perm[i] = i;
    }
    uint32_t s = seed | 1u;
    for (uint32_t i = num_blocks; i > 1u; i--) {
        uint32_t j = next_u32(&s) % i;
        uint32_t tmp = perm[i - 1u];
        perm[i - 1u] = perm[j];
        perm[j] = tmp;
    }
    uint32_t cur = 0u;
    for (uint32_t b = 0u; b < batch; b++) {
        for (uint32_t k = 0u; k < mbps; k++) {
            bt[(size_t)b * mbps + k] = perm[cur % num_blocks];
            cur++;
        }
    }
    free(perm);
}

// Reference for ONE sequence b with explicit KV slot pos_offset and RoPE
// rope_pos_offset, using dequantized KV pool f16 [num_blocks, Hkv, BS, D].
// Note: when kv_pool_post_f16 != NULL, it supplies the exact dequantized K/V
// cache AFTER append (including any I8/Q4 quantization of newly appended slots)
// so reference attention isolates layer accuracy cleanly.
static void ref_paged_layer_seq_f64(
    const bm_transformer_w4a16_desc *d, const host_weights *w,
    const uint16_t *x_f16, const uint16_t *k_pool_f16,
    const uint16_t *v_pool_f16, const uint32_t *bt_row, uint32_t bs,
    uint32_t seq_q, uint32_t seq_len, uint32_t rope_pos_offset,
    int use_pool_post_kv, double *out_f64)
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
    const uint32_t kv_base = (seq_len >= seq_q) ? (seq_len - seq_q) : 0u;

    double *x = malloc((size_t)seq_q * H * sizeof(double));
    double *h1 = malloc((size_t)seq_q * H * sizeof(double));
    double *qkv = malloc((size_t)seq_q * n_qkv * sizeof(double));
    double *q = malloc((size_t)Hq * seq_q * D * sizeof(double));
    double *k_seq = calloc((size_t)Hkv * seq_len * D, sizeof(double));
    double *v_seq = calloc((size_t)Hkv * seq_len * D, sizeof(double));
    double *attn = calloc((size_t)seq_q * H, sizeof(double));
    double *o_out = malloc((size_t)seq_q * H * sizeof(double));
    double *res_mid = malloc((size_t)seq_q * H * sizeof(double));
    double *h2 = malloc((size_t)seq_q * H * sizeof(double));
    double *gu = malloc((size_t)seq_q * n_gu * sizeof(double));
    double *ffn = malloc((size_t)seq_q * inter * sizeof(double));
    double *dn_out = malloc((size_t)seq_q * H * sizeof(double));
    double *scores = malloc((size_t)(seq_len > 0u ? seq_len : 1u) * sizeof(double));

    // Load paged K/V history (or full post-append pool)
    const uint32_t load_len = use_pool_post_kv ? seq_len : kv_base;
    for (uint32_t j = 0u; j < load_len; j++) {
        uint32_t pb = bt_row[j / bs];
        uint32_t off = j % bs;
        for (uint32_t h = 0u; h < Hkv; h++) {
            const uint16_t *ks =
                k_pool_f16 + ((((size_t)pb * Hkv + h) * bs + off) * D);
            const uint16_t *vs =
                v_pool_f16 + ((((size_t)pb * Hkv + h) * bs + off) * D);
            double *kd = k_seq + ((size_t)h * seq_len + j) * D;
            double *vd = v_seq + ((size_t)h * seq_len + j) * D;
            for (uint32_t c = 0u; c < D; c++) {
                kd[c] = (double)f16_to_f32(ks[c]);
                vd[c] = (double)f16_to_f32(vs[c]);
            }
        }
    }

    // 1. Input RMSNorm
    for (uint32_t r = 0u; r < seq_q; r++) {
        double ss = 0.0;
        for (uint32_t j = 0u; j < H; j++) {
            double v = (double)f16_to_f32(x_f16[(size_t)r * H + j]);
            x[(size_t)r * H + j] = v;
            ss += v * v;
        }
        double inv = 1.0 / sqrt(ss / (double)H + (double)d->eps);
        for (uint32_t j = 0u; j < H; j++) {
            h1[(size_t)r * H + j] = x[(size_t)r * H + j] * inv *
                                    (double)f16_to_f32(w->norm_attn_w[j]);
        }
    }

    // 2. QKV matmul
    ref_w4_matmul_f64(h1, seq_q, n_qkv, H, gs, w->qkv_w, w->qkv_s, w->qkv_z,
                      qkv);

    // 3. RoPE on Q (and on K/V if !use_pool_post_kv)
    double inv_freq[64];
    for (uint32_t j = 0u; j < hd; j++) {
        inv_freq[j] = pow((double)d->rope_theta, -2.0 * (double)j / (double)D);
    }
    for (uint32_t s = 0u; s < seq_q; s++) {
        const uint32_t rpos = rope_pos_offset + s;
        for (uint32_t h = 0u; h < Hq; h++) {
            const double *src = qkv + (size_t)s * n_qkv + (size_t)h * D;
            double *dst = q + ((size_t)h * seq_q + s) * D;
            for (uint32_t j = 0u; j < hd; j++) {
                double ang = (double)rpos * inv_freq[j];
                double cv = cos(ang), sv = sin(ang);
                uint32_t i0 =
                    (d->rope_layout == BM_ROPE_INTERLEAVED) ? (2u * j) : j;
                uint32_t i1 = (d->rope_layout == BM_ROPE_INTERLEAVED)
                                  ? (2u * j + 1u)
                                  : (j + hd);
                dst[i0] = src[i0] * cv - src[i1] * sv;
                dst[i1] = src[i1] * cv + src[i0] * sv;
            }
        }
        if (!use_pool_post_kv && kv_base + s < seq_len) {
            const uint32_t kvp = kv_base + s;
            for (uint32_t h = 0u; h < Hkv; h++) {
                const double *ksrc =
                    qkv + (size_t)s * n_qkv + (size_t)(Hq + h) * D;
                const double *vsrc =
                    qkv + (size_t)s * n_qkv + (size_t)(Hq + Hkv + h) * D;
                double *kd = k_seq + ((size_t)h * seq_len + kvp) * D;
                double *vd = v_seq + ((size_t)h * seq_len + kvp) * D;
                for (uint32_t j = 0u; j < hd; j++) {
                    double ang = (double)rpos * inv_freq[j];
                    double cv = cos(ang), sv = sin(ang);
                    uint32_t i0 =
                        (d->rope_layout == BM_ROPE_INTERLEAVED) ? (2u * j) : j;
                    uint32_t i1 = (d->rope_layout == BM_ROPE_INTERLEAVED)
                                      ? (2u * j + 1u)
                                      : (j + hd);
                    kd[i0] = ksrc[i0] * cv - ksrc[i1] * sv;
                    kd[i1] = ksrc[i1] * cv + ksrc[i0] * sv;
                }
                for (uint32_t c = 0u; c < D; c++) {
                    vd[c] = vsrc[c];
                }
            }
        }
    }

    // 4. Causal GQA SDPA (bottom-right alignment)
    const double scale = 1.0 / sqrt((double)D);
    const uint32_t g_ratio = Hq / Hkv;
    for (uint32_t h = 0u; h < Hq; h++) {
        const uint32_t kh = h / g_ratio;
        for (uint32_t qi = 0u; qi < seq_q; qi++) {
            int max_j = (int)seq_len - (int)seq_q + (int)qi;
            if (max_j < 0 || seq_len == 0u) {
                continue;
            }
            const uint32_t lim = (uint32_t)max_j + 1u;
            const double *qr = q + ((size_t)h * seq_q + qi) * D;
            double mx = -INFINITY;
            for (uint32_t j = 0u; j < lim; j++) {
                const double *kr = k_seq + ((size_t)kh * seq_len + j) * D;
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
                const double *vr = v_seq + ((size_t)kh * seq_len + j) * D;
                for (uint32_t c = 0u; c < D; c++) {
                    ao[c] += wt * vr[c];
                }
            }
        }
    }

    // 5. O projection + Residual + FFN RMSNorm + SwiGLU + Down + Residual
    ref_w4_matmul_f64(attn, seq_q, H, H, gs, w->o_w, w->o_s, w->o_z, o_out);
    for (uint32_t r = 0u; r < seq_q; r++) {
        double ss = 0.0;
        for (uint32_t j = 0u; j < H; j++) {
            double v = x[(size_t)r * H + j] + o_out[(size_t)r * H + j];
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

    free(x);
    free(h1);
    free(qkv);
    free(q);
    free(k_seq);
    free(v_seq);
    free(attn);
    free(o_out);
    free(res_mid);
    free(h2);
    free(gu);
    free(ffn);
    free(dn_out);
    free(scores);
}

static void mps_dequant_kv_pool(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                uint32_t num_blocks, uint32_t Hkv, uint32_t BS,
                                uint32_t D, uint32_t gs, bm_sdpa_kv_format fmt,
                                int has_zeros, id<MTLBuffer> bq,
                                id<MTLBuffer> bs_buf, id<MTLBuffer> bz,
                                uint16_t *out_f16)
{
    MPSGraph *g = [MPSGraph new];
    MPSDataType qdt = (fmt == BM_SDPA_KV_Q4)
                          ? MPSDataTypeUInt4
                          : (has_zeros ? MPSDataTypeUInt8 : MPSDataTypeInt8);
    uint32_t ng = D / gs;
    NSArray<NSNumber *> *kv_sh = @[ @(num_blocks), @(Hkv), @(BS), @(D) ];
    NSArray<NSNumber *> *sc_sh = @[ @(num_blocks), @(Hkv), @(BS), @(ng) ];
    MPSGraphTensor *tq = [g placeholderWithShape:kv_sh dataType:qdt name:@"q"];
    MPSGraphTensor *ts = [g placeholderWithShape:sc_sh
                                        dataType:MPSDataTypeFloat16
                                            name:@"s"];
    NSMutableDictionary *feeds = [NSMutableDictionary dictionaryWithDictionary:@{
        tq : [[MPSGraphTensorData alloc] initWithMTLBuffer:bq
                                                     shape:kv_sh
                                                  dataType:qdt],
        ts : [[MPSGraphTensorData alloc] initWithMTLBuffer:bs_buf
                                                     shape:sc_sh
                                                  dataType:MPSDataTypeFloat16],
    }];
    MPSGraphTensor *tdq = nil;
    if (has_zeros) {
        MPSGraphTensor *tz = [g placeholderWithShape:sc_sh
                                            dataType:qdt
                                                name:@"z"];
        feeds[tz] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bz
                                                            shape:sc_sh
                                                         dataType:qdt];
        tdq = [g dequantizeTensor:tq
                      scaleTensor:ts
                  zeroPointTensor:tz
                         dataType:MPSDataTypeFloat16
                             name:@"dq"];
    } else {
        tdq = [g dequantizeTensor:tq
                      scaleTensor:ts
                         dataType:MPSDataTypeFloat16
                             name:@"dq"];
    }
    const size_t total_elems = (size_t)num_blocks * Hkv * BS * D;
    id<MTLBuffer> out_buf =
        [dev newBufferWithLength:total_elems * 2u
                         options:MTLResourceStorageModeShared];
    MPSGraphTensorData *dout =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:out_buf
                                                shape:kv_sh
                                             dataType:MPSDataTypeFloat16];
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
    [g encodeToCommandBuffer:mcb
                       feeds:feeds
            targetOperations:nil
           resultsDictionary:@{tdq : dout}
         executionDescriptor:nil];
    [mcb commit];
    [mcb waitUntilCompleted];
    CHECK(mcb.status == MTLCommandBufferStatusCompleted);
    memcpy(out_f16, out_buf.contents, total_elems * 2u);
}

static void test_paged_native_vs_contiguous(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    struct {
        uint32_t hq, hkv, d, inter, gs, batch, seq_q, bs, max_seq;
        bm_rope_layout layout;
        int has_zeros;
        int inplace;
    } cases[] = {
        {4u, 2u, 64u, 256u, 64u, 1u, 1u, 16u, 64u, BM_ROPE_HALF_SPLIT, 1, 0},
        {4u, 2u, 64u, 256u, 32u, 4u, 1u, 32u, 96u, BM_ROPE_INTERLEAVED, 0, 0},
        {4u, 1u, 128u, 512u, 64u, 1u, 4u, 16u, 64u, BM_ROPE_HALF_SPLIT, 1, 1},
        {4u, 2u, 128u, 512u, 64u, 4u, 4u, 32u, 96u, BM_ROPE_HALF_SPLIT, 1, 0},
    };

    for (size_t ci = 0u; ci < sizeof cases / sizeof cases[0]; ci++) {
        const uint32_t H = cases[ci].hq * cases[ci].d;
        const uint32_t Hkv = cases[ci].hkv;
        const uint32_t D = cases[ci].d;
        const uint32_t B = cases[ci].batch;
        const uint32_t SQ = cases[ci].seq_q;
        const uint32_t BS = cases[ci].bs;
        const uint32_t mbps = (cases[ci].max_seq + BS - 1u) / BS;
        const uint32_t num_blocks = B * mbps + 3u;

        bm_transformer_w4a16_desc desc = {
            .hidden_dim = H,
            .intermediate_dim = cases[ci].inter,
            .heads_q = cases[ci].hq,
            .heads_kv = Hkv,
            .head_dim = D,
            .group_size = cases[ci].gs,
            .max_seq_len = cases[ci].max_seq,
            .eps = 1e-5f,
            .rope_theta = 500000.0f,
            .rope_layout = cases[ci].layout,
            .has_zeros = cases[ci].has_zeros,
        };
        bm_transformer_w4a16_paged_kv_desc pdesc = {
            .batch = B,
            .seq_q = SQ,
            .max_seq_kv = cases[ci].max_seq,
            .block_size = BS,
            .num_blocks = num_blocks,
            .max_blocks_per_seq = mbps,
            .kv_format = BM_SDPA_KV_NATIVE,
            .kv_group_size = 0u,
            .kv_has_zeros = 0,
        };

        BMTestLayerBundle *bnd = make_bundle(dev, &desc, 0xA100u + (uint32_t)ci);
        bm_transformer_w4a16_weights bw = bundle_weights(bnd);
        bm_transformer_w4a16 *layer = NULL;
        char msg[256] = "";
        CHECK(bm_transformer_w4a16_create((__bridge void *)dev,
                                          (__bridge void *)q, &desc, &layer,
                                          msg, sizeof msg) == BM_OK);
        CHECK(bm_transformer_w4a16_paged_prepare(layer, &pdesc, msg,
                                                 sizeof msg) == BM_OK);

        BMTestPagedKV *pkv = make_paged_kv(dev, &desc, &pdesc, 0);
        uint32_t *bt = pkv.blockTables.contents;
        fill_shuffled_block_table(bt, B, mbps, num_blocks,
                                  0xA200u + (uint32_t)ci);
        uint32_t *sl = pkv.seqLens.contents;
        uint32_t pos_list[4];
        for (uint32_t b = 0u; b < B; b++) {
            uint32_t pos = 5u + b * 17u;
            if (pos + SQ > cases[ci].max_seq) {
                pos = cases[ci].max_seq - SQ;
            }
            pos_list[b] = pos;
            sl[b] = pos + SQ;
        }

        const size_t x_elems = (size_t)B * SQ * H;
        id<MTLBuffer> x_all = [dev newBufferWithLength:x_elems * 2u
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> o_paged =
            cases[ci].inplace
                ? x_all
                : [dev newBufferWithLength:x_elems * 2u
                                   options:MTLResourceStorageModeShared];
        fill_f16_range(x_all.contents, x_elems, 0xA300u + (uint32_t)ci, -1.0f,
                       1.0f);
        uint16_t *x_copy = malloc(x_elems * 2u);
        memcpy(x_copy, x_all.contents, x_elems * 2u);

        // Populate paged KV history and keep matching contiguous per-seq copies
        const size_t pool_elems = (size_t)num_blocks * Hkv * BS * D;
        fill_f16_range(pkv.kCache.contents, pool_elems, 0xA400u + (uint32_t)ci,
                       -0.5f, 0.5f);
        fill_f16_range(pkv.vCache.contents, pool_elems, 0xA500u + (uint32_t)ci,
                       -0.5f, 0.5f);

        const size_t contig_kv_elems = (size_t)Hkv * desc.max_seq_len * D;
        NSMutableArray<id<MTLBuffer>> *ck_arr = [NSMutableArray arrayWithCapacity:B];
        NSMutableArray<id<MTLBuffer>> *cv_arr = [NSMutableArray arrayWithCapacity:B];
        for (uint32_t b = 0u; b < B; b++) {
            id<MTLBuffer> ck =
                [dev newBufferWithLength:contig_kv_elems * 2u
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> cv =
                [dev newBufferWithLength:contig_kv_elems * 2u
                                 options:MTLResourceStorageModeShared];
            memset(ck.contents, 0, contig_kv_elems * 2u);
            memset(cv.contents, 0, contig_kv_elems * 2u);
            for (uint32_t j = 0u; j < pos_list[b]; j++) {
                uint32_t pb = bt[(size_t)b * mbps + j / BS];
                uint32_t off = j % BS;
                for (uint32_t h = 0u; h < Hkv; h++) {
                    memcpy((uint16_t *)ck.contents +
                               ((size_t)h * desc.max_seq_len + j) * D,
                           (const uint16_t *)pkv.kCache.contents +
                               (((size_t)pb * Hkv + h) * BS + off) * D,
                           (size_t)D * 2u);
                    memcpy((uint16_t *)cv.contents +
                               ((size_t)h * desc.max_seq_len + j) * D,
                           (const uint16_t *)pkv.vCache.contents +
                               (((size_t)pb * Hkv + h) * BS + off) * D,
                           (size_t)D * 2u);
                }
            }
            [ck_arr addObject:ck];
            [cv_arr addObject:cv];
        }

        // Run paged layer
        bm_transformer_w4a16_paged_kv_buffers kvb = paged_kv_bufs(pkv);
        double gns = 0.0;
        CHECK(bm_transformer_w4a16_paged_run(
                  layer, &bw, &kvb, (__bridge void *)x_all,
                  (__bridge void *)o_paged, &pdesc, &gns) == BM_OK);
        CHECK(gns > 0.0);

        // Compare each sequence b against contiguous bm_transformer_w4a16_run
        id<MTLBuffer> xb_one =
            [dev newBufferWithLength:(size_t)SQ * H * 2u
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob_one =
            [dev newBufferWithLength:(size_t)SQ * H * 2u
                             options:MTLResourceStorageModeShared];
        for (uint32_t b = 0u; b < B; b++) {
            memcpy(xb_one.contents, x_copy + (size_t)b * SQ * H,
                   (size_t)SQ * H * 2u);
            CHECK(bm_transformer_w4a16_run(
                      layer, &bw, (__bridge void *)xb_one,
                      (__bridge void *)ck_arr[b], (__bridge void *)cv_arr[b],
                      (__bridge void *)ob_one, SQ, pos_list[b],
                      BM_TRANSFORMER_GPU, NULL) == BM_OK);
            char lbl[96];
            snprintf(lbl, sizeof lbl, "paged_vs_contig[%zu] b=%u out", ci, b);
            check_f16_vs_f16((const uint16_t *)o_paged.contents +
                                 (size_t)b * SQ * H,
                             ob_one.contents, (size_t)SQ * H, 1e-3, 1e-3, lbl);

            // Verify newly appended KV slots match contiguous KV cache
            for (uint32_t qi = 0u; qi < SQ; qi++) {
                uint32_t j = pos_list[b] + qi;
                uint32_t pb = bt[(size_t)b * mbps + j / BS];
                uint32_t off = j % BS;
                for (uint32_t h = 0u; h < Hkv; h++) {
                    const uint16_t *pk =
                        (const uint16_t *)pkv.kCache.contents +
                        (((size_t)pb * Hkv + h) * BS + off) * D;
                    const uint16_t *pv =
                        (const uint16_t *)pkv.vCache.contents +
                        (((size_t)pb * Hkv + h) * BS + off) * D;
                    const uint16_t *ckp =
                        (const uint16_t *)ck_arr[b].contents +
                        ((size_t)h * desc.max_seq_len + j) * D;
                    const uint16_t *cvp =
                        (const uint16_t *)cv_arr[b].contents +
                        ((size_t)h * desc.max_seq_len + j) * D;
                    snprintf(lbl, sizeof lbl, "paged_vs_contig[%zu] b=%u K", ci,
                             b);
                    check_f16_vs_f16(pk, ckp, D, 1e-3, 1e-3, lbl);
                    snprintf(lbl, sizeof lbl, "paged_vs_contig[%zu] b=%u V", ci,
                             b);
                    check_f16_vs_f16(pv, cvp, D, 1e-3, 1e-3, lbl);
                }
            }
        }

        free(x_copy);
        bm_transformer_w4a16_free(layer);
    }

    // Explicit pos_offsets test: custom RoPE start positions distinct from
    // KV slot positions (e.g., KV lengths {8, 13}, RoPE offsets {25, 41}).
    {
        bm_transformer_w4a16_desc desc = {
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
        };
        bm_transformer_w4a16_paged_kv_desc pdesc = {
            .batch = 2u,
            .seq_q = 3u,
            .max_seq_kv = 32u,
            .block_size = 16u,
            .num_blocks = 8u,
            .max_blocks_per_seq = 2u,
            .kv_format = BM_SDPA_KV_NATIVE,
            .kv_group_size = 0u,
            .kv_has_zeros = 0,
        };
        BMTestLayerBundle *bnd = make_bundle(dev, &desc, 0xA900u);
        bm_transformer_w4a16_weights bw = bundle_weights(bnd);
        host_weights hw = bundle_host_weights(bnd);
        bm_transformer_w4a16 *layer = NULL;
        CHECK(bm_transformer_w4a16_create((__bridge void *)dev,
                                          (__bridge void *)q, &desc, &layer,
                                          NULL, 0u) == BM_OK);
        BMTestPagedKV *pkv = make_paged_kv(dev, &desc, &pdesc, 1);
        uint32_t *bt = pkv.blockTables.contents;
        fill_shuffled_block_table(bt, 2u, 2u, 8u, 0xA901u);
        uint32_t *sl = pkv.seqLens.contents;
        uint32_t *po = pkv.posOffsets.contents;
        sl[0] = 8u;
        sl[1] = 13u;
        po[0] = 25u;
        po[1] = 41u; // > max_seq_kv (32), < desc.max_seq_len (64)!

        const size_t pool_elems = (size_t)8u * 2u * 16u * 64u;
        fill_f16_range(pkv.kCache.contents, pool_elems, 0xA902u, -0.4f, 0.4f);
        fill_f16_range(pkv.vCache.contents, pool_elems, 0xA903u, -0.4f, 0.4f);
        uint16_t *k_pre = malloc(pool_elems * 2u);
        uint16_t *v_pre = malloc(pool_elems * 2u);
        memcpy(k_pre, pkv.kCache.contents, pool_elems * 2u);
        memcpy(v_pre, pkv.vCache.contents, pool_elems * 2u);

        const size_t x_elems = (size_t)2u * 3u * 256u;
        id<MTLBuffer> xb = [dev newBufferWithLength:x_elems * 2u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob = [dev newBufferWithLength:x_elems * 2u
                                            options:MTLResourceStorageModeShared];
        fill_f16_range(xb.contents, x_elems, 0xA904u, -1.0f, 1.0f);

        bm_transformer_w4a16_paged_kv_buffers kvb = paged_kv_bufs(pkv);
        CHECK(bm_transformer_w4a16_paged_run(
                  layer, &bw, &kvb, (__bridge void *)xb, (__bridge void *)ob,
                  &pdesc, NULL) == BM_OK);

        double *o_ref = malloc((size_t)3u * 256u * sizeof(double));
        for (uint32_t b = 0u; b < 2u; b++) {
            ref_paged_layer_seq_f64(&desc, &hw,
                                    (const uint16_t *)xb.contents +
                                        (size_t)b * 3u * 256u,
                                    k_pre, v_pre, bt + (size_t)b * 2u, 16u, 3u,
                                    sl[b], po[b], 0, o_ref);
            check_f16_vs_f64((const uint16_t *)ob.contents +
                                 (size_t)b * 3u * 256u,
                             o_ref, (size_t)3u * 256u, 8e-3, 8e-3,
                             "paged explicit pos_offsets");
        }
        free(o_ref);
        free(k_pre);
        free(v_pre);
        bm_transformer_w4a16_free(layer);
    }
}

static void check_paged_quant_bitexact_case(
    id<MTLDevice> dev, id<MTLCommandQueue> q, uint32_t D, uint32_t kv_gs,
    uint32_t BS, uint32_t B, uint32_t SQ, bm_sdpa_kv_format fmt, int has_zeros,
    uint32_t seed, const char *label)
{
    const uint32_t Hq = 4u, Hkv = 2u;
    const uint32_t H = Hq * D;
    const uint32_t max_seq = 64u;
    const uint32_t mbps = (max_seq + BS - 1u) / BS;
    const uint32_t num_blocks = B * mbps + 2u;

    bm_transformer_w4a16_desc desc = {
        .hidden_dim = H,
        .intermediate_dim = 2u * H,
        .heads_q = Hq,
        .heads_kv = Hkv,
        .head_dim = D,
        .group_size = 64u,
        .max_seq_len = max_seq,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .has_zeros = 1,
    };
    bm_transformer_w4a16_paged_kv_desc pnat = {
        .batch = B,
        .seq_q = SQ,
        .max_seq_kv = max_seq,
        .block_size = BS,
        .num_blocks = num_blocks,
        .max_blocks_per_seq = mbps,
        .kv_format = BM_SDPA_KV_NATIVE,
        .kv_group_size = 0u,
        .kv_has_zeros = 0,
    };
    bm_transformer_w4a16_paged_kv_desc pq = pnat;
    pq.kv_format = fmt;
    pq.kv_group_size = kv_gs;
    pq.kv_has_zeros = has_zeros;

    BMTestLayerBundle *bnd = make_bundle(dev, &desc, seed);
    bm_transformer_w4a16_weights bw = bundle_weights(bnd);
    bm_transformer_w4a16 *layer = NULL;
    CHECK(bm_transformer_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &desc, &layer, NULL, 0u) == BM_OK);

    BMTestPagedKV *kv_nat = make_paged_kv(dev, &desc, &pnat, 0);
    BMTestPagedKV *kv_q = make_paged_kv(dev, &desc, &pq, 0);

    fill_shuffled_block_table(kv_nat.blockTables.contents, B, mbps, num_blocks,
                              seed + 1u);
    memcpy(kv_q.blockTables.contents, kv_nat.blockTables.contents,
           kv_nat.plan.block_table_bytes);
    uint32_t *sl_n = kv_nat.seqLens.contents;
    uint32_t *sl_q = kv_q.seqLens.contents;
    for (uint32_t b = 0u; b < B; b++) {
        // Choose varied lengths including odd/even and page-boundary crossings
        uint32_t len = SQ + 3u + b * 11u;
        if (len > max_seq) {
            len = max_seq;
        }
        sl_n[b] = len;
        sl_q[b] = len;
    }

    // Fill initial FP16 pool with varied asymmetric values per slot so sibling
    // slots have distinct zero-points and scales!
    const size_t pool_elems = (size_t)num_blocks * Hkv * BS * D;
    uint16_t *k_init = kv_nat.kCache.contents;
    uint16_t *v_init = kv_nat.vCache.contents;
    uint32_t rs = seed ^ 0x5151u;
    for (uint32_t pb = 0u; pb < num_blocks; pb++) {
        for (uint32_t h = 0u; h < Hkv; h++) {
            for (uint32_t s = 0u; s < BS; s++) {
                float bias_k = -0.6f + 0.15f * (float)((pb + s * 3u + h) & 7u);
                float bias_v = 0.5f - 0.17f * (float)((pb * 2u + s + h) & 7u);
                size_t off = (((size_t)pb * Hkv + h) * BS + s) * D;
                for (uint32_t d = 0u; d < D; d++) {
                    float uk = (float)(next_u32(&rs) >> 16) / 65535.0f;
                    float uv = (float)(next_u32(&rs) >> 16) / 65535.0f;
                    k_init[off + d] = f32_to_f16(bias_k + (uk - 0.5f) * 0.9f);
                    v_init[off + d] = f32_to_f16(bias_v + (uv - 0.5f) * 0.9f);
                }
            }
        }
    }
    // Quantize initial pool into kv_q via host bm_sdpa_quantize_kv_{i8,q4}
    if (fmt == BM_SDPA_KV_I8) {
        CHECK(bm_sdpa_quantize_kv_i8(num_blocks, Hkv, BS, D, kv_gs, has_zeros,
                                     k_init, kv_q.kCache.contents,
                                     kv_q.kScales.contents,
                                     has_zeros ? kv_q.kZeros.contents : NULL) ==
              BM_OK);
        CHECK(bm_sdpa_quantize_kv_i8(num_blocks, Hkv, BS, D, kv_gs, has_zeros,
                                     v_init, kv_q.vCache.contents,
                                     kv_q.vScales.contents,
                                     has_zeros ? kv_q.vZeros.contents : NULL) ==
              BM_OK);
    } else {
        CHECK(bm_sdpa_quantize_kv_q4(num_blocks, Hkv, BS, D, kv_gs, has_zeros,
                                     k_init, kv_q.kCache.contents,
                                     kv_q.kScales.contents,
                                     has_zeros ? kv_q.kZeros.contents : NULL) ==
              BM_OK);
        CHECK(bm_sdpa_quantize_kv_q4(num_blocks, Hkv, BS, D, kv_gs, has_zeros,
                                     v_init, kv_q.vCache.contents,
                                     kv_q.vScales.contents,
                                     has_zeros ? kv_q.vZeros.contents : NULL) ==
              BM_OK);
    }

    const size_t x_elems = (size_t)B * SQ * H;
    id<MTLBuffer> xb = [dev newBufferWithLength:x_elems * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> onat = [dev newBufferWithLength:x_elems * 2u
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> oq = [dev newBufferWithLength:x_elems * 2u
                                        options:MTLResourceStorageModeShared];
    fill_f16_range(xb.contents, x_elems, seed + 7u, -1.0f, 1.0f);

    // 1. Run NATIVE to capture exact GPU FP16 rotated K & V written to pool
    bm_transformer_w4a16_paged_kv_buffers bnat = paged_kv_bufs(kv_nat);
    CHECK(bm_transformer_w4a16_paged_run(layer, &bw, &bnat, (__bridge void *)xb,
                                         (__bridge void *)onat, &pnat,
                                         NULL) == BM_OK);

    // 2. Run quantized (I8 or Q4) paged layer
    bm_transformer_w4a16_paged_kv_buffers bq = paged_kv_bufs(kv_q);
    CHECK(bm_transformer_w4a16_paged_run(layer, &bw, &bq, (__bridge void *)xb,
                                         (__bridge void *)oq, &pq,
                                         NULL) == BM_OK);

    // 3. Quantize kv_nat's post-append FP16 pool with bm_sdpa_quantize_kv_*
    //    and assert 0 BIT MISMATCHES across every byte of K/V/scales/zeros!
    uint8_t *gk_q = malloc(kv_q.plan.k_cache_bytes);
    uint8_t *gv_q = malloc(kv_q.plan.v_cache_bytes);
    uint16_t *gk_s = malloc(kv_q.plan.k_scale_bytes);
    uint16_t *gv_s = malloc(kv_q.plan.v_scale_bytes);
    uint8_t *gk_z = has_zeros ? malloc(kv_q.plan.k_zero_bytes) : NULL;
    uint8_t *gv_z = has_zeros ? malloc(kv_q.plan.v_zero_bytes) : NULL;

    if (fmt == BM_SDPA_KV_I8) {
        CHECK(bm_sdpa_quantize_kv_i8(num_blocks, Hkv, BS, D, kv_gs, has_zeros,
                                     kv_nat.kCache.contents, gk_q, gk_s,
                                     gk_z) == BM_OK);
        CHECK(bm_sdpa_quantize_kv_i8(num_blocks, Hkv, BS, D, kv_gs, has_zeros,
                                     kv_nat.vCache.contents, gv_q, gv_s,
                                     gv_z) == BM_OK);
    } else {
        CHECK(bm_sdpa_quantize_kv_q4(num_blocks, Hkv, BS, D, kv_gs, has_zeros,
                                     kv_nat.kCache.contents, gk_q, gk_s,
                                     gk_z) == BM_OK);
        CHECK(bm_sdpa_quantize_kv_q4(num_blocks, Hkv, BS, D, kv_gs, has_zeros,
                                     kv_nat.vCache.contents, gv_q, gv_s,
                                     gv_z) == BM_OK);
    }

    int kq_eq = (memcmp(kv_q.kCache.contents, gk_q, kv_q.plan.k_cache_bytes) == 0);
    int vq_eq = (memcmp(kv_q.vCache.contents, gv_q, kv_q.plan.v_cache_bytes) == 0);
    int ks_eq = (memcmp(kv_q.kScales.contents, gk_s, kv_q.plan.k_scale_bytes) == 0);
    int vs_eq = (memcmp(kv_q.vScales.contents, gv_s, kv_q.plan.v_scale_bytes) == 0);
    int kz_eq = (!has_zeros) ||
                (memcmp(kv_q.kZeros.contents, gk_z, kv_q.plan.k_zero_bytes) == 0);
    int vz_eq = (!has_zeros) ||
                (memcmp(kv_q.vZeros.contents, gv_z, kv_q.plan.v_zero_bytes) == 0);
    if (!kq_eq || !vq_eq || !ks_eq || !vs_eq || !kz_eq || !vz_eq) {
        fprintf(stderr,
                "BIT-EXACT QUANT MISMATCH [%s]: kq=%d vq=%d ks=%d vs=%d kz=%d "
                "vz=%d\n",
                label, kq_eq, vq_eq, ks_eq, vs_eq, kz_eq, vz_eq);
    }
    CHECK(kq_eq && vq_eq && ks_eq && vs_eq && kz_eq && vz_eq);

    // 4. Bit-exact parity against Apple MPSGraph dequantizeTensor
    uint16_t *deq_host_k = malloc(pool_elems * 2u);
    uint16_t *deq_host_v = malloc(pool_elems * 2u);
    uint16_t *deq_mps_k = malloc(pool_elems * 2u);
    uint16_t *deq_mps_v = malloc(pool_elems * 2u);
    if (fmt == BM_SDPA_KV_I8) {
        CHECK(bm_sdpa_dequantize_kv_i8(num_blocks, Hkv, BS, D, kv_gs, has_zeros,
                                       kv_q.kCache.contents,
                                       kv_q.kScales.contents,
                                       has_zeros ? kv_q.kZeros.contents : NULL,
                                       deq_host_k) == BM_OK);
        CHECK(bm_sdpa_dequantize_kv_i8(num_blocks, Hkv, BS, D, kv_gs, has_zeros,
                                       kv_q.vCache.contents,
                                       kv_q.vScales.contents,
                                       has_zeros ? kv_q.vZeros.contents : NULL,
                                       deq_host_v) == BM_OK);
    } else {
        CHECK(bm_sdpa_dequantize_kv_q4(num_blocks, Hkv, BS, D, kv_gs, has_zeros,
                                       kv_q.kCache.contents,
                                       kv_q.kScales.contents,
                                       has_zeros ? kv_q.kZeros.contents : NULL,
                                       deq_host_k) == BM_OK);
        CHECK(bm_sdpa_dequantize_kv_q4(num_blocks, Hkv, BS, D, kv_gs, has_zeros,
                                       kv_q.vCache.contents,
                                       kv_q.vScales.contents,
                                       has_zeros ? kv_q.vZeros.contents : NULL,
                                       deq_host_v) == BM_OK);
    }
    mps_dequant_kv_pool(dev, q, num_blocks, Hkv, BS, D, kv_gs, fmt, has_zeros,
                        kv_q.kCache, kv_q.kScales, kv_q.kZeros, deq_mps_k);
    mps_dequant_kv_pool(dev, q, num_blocks, Hkv, BS, D, kv_gs, fmt, has_zeros,
                        kv_q.vCache, kv_q.vScales, kv_q.vZeros, deq_mps_v);
    CHECK(memcmp(deq_host_k, deq_mps_k, pool_elems * 2u) == 0);
    CHECK(memcmp(deq_host_v, deq_mps_v, pool_elems * 2u) == 0);

    // 5. Verify layer output matches CPU f64 reference using dequantized pool
    host_weights hw = bundle_host_weights(bnd);
    double *o_ref = malloc((size_t)SQ * H * sizeof(double));
    const uint32_t *bt = kv_q.blockTables.contents;
    for (uint32_t b = 0u; b < B; b++) {
        ref_paged_layer_seq_f64(
            &desc, &hw, (const uint16_t *)xb.contents + (size_t)b * SQ * H,
            deq_host_k, deq_host_v, bt + (size_t)b * mbps, BS, SQ, sl_q[b],
            sl_q[b] - SQ, 1, o_ref);
        check_f16_vs_f64((const uint16_t *)oq.contents + (size_t)b * SQ * H,
                         o_ref, (size_t)SQ * H, 8e-3, 8e-3, label);
    }

    free(o_ref);
    free(deq_host_k);
    free(deq_host_v);
    free(deq_mps_k);
    free(deq_mps_v);
    free(gk_q);
    free(gv_q);
    free(gk_s);
    free(gv_s);
    free(gk_z);
    free(gv_z);
    bm_transformer_w4a16_free(layer);
}

static void test_paged_quant_bitexact_and_ng1(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    // Matrix spanning I8/Q4, sym/affine, gs = 32/64/head_dim, BS = 16/32,
    // ng in {1, 2, 4}, batch in {1, 2, 4}, seq_q in {1, 4}.
    check_paged_quant_bitexact_case(dev, q, 64u, 64u, 16u, 2u, 4u,
                                    BM_SDPA_KV_I8, 0, 0xB101u, "i8.sym.d64.ng1");
    check_paged_quant_bitexact_case(dev, q, 64u, 64u, 16u, 2u, 4u,
                                    BM_SDPA_KV_I8, 1, 0xB102u, "i8.aff.d64.ng1");
    check_paged_quant_bitexact_case(dev, q, 64u, 32u, 32u, 1u, 1u,
                                    BM_SDPA_KV_I8, 1, 0xB103u, "i8.aff.d64.ng2");
    check_paged_quant_bitexact_case(dev, q, 128u, 64u, 32u, 4u, 1u,
                                    BM_SDPA_KV_I8, 0, 0xB104u, "i8.sym.d128.ng2");
    check_paged_quant_bitexact_case(dev, q, 128u, 32u, 16u, 1u, 4u,
                                    BM_SDPA_KV_I8, 1, 0xB105u, "i8.aff.d128.ng4");

    check_paged_quant_bitexact_case(dev, q, 64u, 64u, 16u, 2u, 4u,
                                    BM_SDPA_KV_Q4, 0, 0xB201u, "q4.sym.d64.ng1");
    check_paged_quant_bitexact_case(dev, q, 64u, 64u, 16u, 2u, 4u,
                                    BM_SDPA_KV_Q4, 1, 0xB202u, "q4.aff.d64.ng1");
    check_paged_quant_bitexact_case(dev, q, 64u, 32u, 32u, 1u, 1u,
                                    BM_SDPA_KV_Q4, 1, 0xB203u, "q4.aff.d64.ng2");
    check_paged_quant_bitexact_case(dev, q, 128u, 128u, 16u, 2u, 4u,
                                    BM_SDPA_KV_Q4, 1, 0xB204u,
                                    "q4.aff.d128.ng1");
    check_paged_quant_bitexact_case(dev, q, 128u, 64u, 32u, 4u, 1u,
                                    BM_SDPA_KV_Q4, 1, 0xB205u,
                                    "q4.aff.d128.ng2");
    check_paged_quant_bitexact_case(dev, q, 128u, 32u, 16u, 1u, 4u,
                                    BM_SDPA_KV_Q4, 0, 0xB206u,
                                    "q4.sym.d128.ng4");

    // Dedicated Q4 affine ng == 1 (gs == head_dim) sibling-nibble preservation
    // stress: adjacent slots (2k, 2k+1) share ONE byte in k_zeros / v_zeros!
    const uint32_t dims[2] = {64u, 128u};
    const uint32_t bss[2] = {16u, 32u};
    for (int di = 0; di < 2; di++) {
        const uint32_t D = dims[di];
        const uint32_t BS = bss[di];
        const uint32_t Hq = 4u, Hkv = 2u, H = Hq * D;
        const uint32_t B = 4u, max_seq = 64u;
        const uint32_t mbps = (max_seq + BS - 1u) / BS;
        const uint32_t num_blocks = B * mbps;

        bm_transformer_w4a16_desc desc = {
            .hidden_dim = H,
            .intermediate_dim = 2u * H,
            .heads_q = Hq,
            .heads_kv = Hkv,
            .head_dim = D,
            .group_size = 64u,
            .max_seq_len = max_seq,
            .eps = 1e-5f,
            .rope_theta = 500000.0f,
            .rope_layout = BM_ROPE_HALF_SPLIT,
            .has_zeros = 1,
        };
        BMTestLayerBundle *bnd = make_bundle(dev, &desc, 0xB300u + D);
        bm_transformer_w4a16_weights bw = bundle_weights(bnd);
        bm_transformer_w4a16 *layer = NULL;
        CHECK(bm_transformer_w4a16_create((__bridge void *)dev,
                                          (__bridge void *)q, &desc, &layer,
                                          NULL, 0u) == BM_OK);

        // Subtest A & B: single-token append to ODD slot (preserves pre-existing
        // EVEN sibling nibble) and EVEN slot (preserves pre-existing ODD nibble)
        // plus consecutive single-token appends pos = 0..BS+1 crossing page!
        bm_transformer_w4a16_paged_kv_desc p1 = {
            .batch = 1u,
            .seq_q = 1u,
            .max_seq_kv = max_seq,
            .block_size = BS,
            .num_blocks = mbps,
            .max_blocks_per_seq = mbps,
            .kv_format = BM_SDPA_KV_NATIVE,
            .kv_group_size = 0u,
            .kv_has_zeros = 0,
        };
        bm_transformer_w4a16_paged_kv_desc p1q = p1;
        p1q.kv_format = BM_SDPA_KV_Q4;
        p1q.kv_group_size = D; // ng == 1
        p1q.kv_has_zeros = 1;

        BMTestPagedKV *kn = make_paged_kv(dev, &desc, &p1, 0);
        BMTestPagedKV *kq = make_paged_kv(dev, &desc, &p1q, 0);
        fill_shuffled_block_table(kn.blockTables.contents, 1u, mbps, mbps,
                                  0xB310u + D);
        memcpy(kq.blockTables.contents, kn.blockTables.contents,
               kn.plan.block_table_bytes);

        uint16_t *kf = kn.kCache.contents, *vf = kn.vCache.contents;
        uint32_t rs = 0xB320u + D;
        for (uint32_t pb = 0u; pb < mbps; pb++) {
            for (uint32_t h = 0u; h < Hkv; h++) {
                for (uint32_t s = 0u; s < BS; s++) {
                    // Alternate positive/negative skew across even/odd slots so
                    // sibling 4-bit zero-points differ strongly!
                    float bk = (s & 1u) ? -0.45f : 0.45f;
                    float bv = (s & 1u) ? 0.35f : -0.35f;
                    size_t off = (((size_t)pb * Hkv + h) * BS + s) * D;
                    for (uint32_t d = 0u; d < D; d++) {
                        float u1 = (float)(next_u32(&rs) >> 16) / 65535.0f;
                        float u2 = (float)(next_u32(&rs) >> 16) / 65535.0f;
                        kf[off + d] = f32_to_f16(bk + (u1 - 0.5f) * 0.7f);
                        vf[off + d] = f32_to_f16(bv + (u2 - 0.5f) * 0.7f);
                    }
                }
            }
        }
        CHECK(bm_sdpa_quantize_kv_q4(mbps, Hkv, BS, D, D, 1, kf,
                                     kq.kCache.contents, kq.kScales.contents,
                                     kq.kZeros.contents) == BM_OK);
        CHECK(bm_sdpa_quantize_kv_q4(mbps, Hkv, BS, D, D, 1, vf,
                                     kq.vCache.contents, kq.vScales.contents,
                                     kq.vZeros.contents) == BM_OK);

        id<MTLBuffer> xb = [dev newBufferWithLength:(size_t)H * 2u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> on = [dev newBufferWithLength:(size_t)H * 2u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> oq = [dev newBufferWithLength:(size_t)H * 2u
                                            options:MTLResourceStorageModeShared];
        bm_transformer_w4a16_paged_kv_buffers bkn = paged_kv_bufs(kn);
        bm_transformer_w4a16_paged_kv_buffers bkq = paged_kv_bufs(kq);

        uint8_t *gk_q = malloc(kq.plan.k_cache_bytes);
        uint8_t *gv_q = malloc(kq.plan.v_cache_bytes);
        uint16_t *gk_s = malloc(kq.plan.k_scale_bytes);
        uint16_t *gv_s = malloc(kq.plan.v_scale_bytes);
        uint8_t *gk_z = malloc(kq.plan.k_zero_bytes);
        uint8_t *gv_z = malloc(kq.plan.v_zero_bytes);

        // Append odd slot 5 (sibling 4 pre-populated), then even slot 8 (sibling
        // 9 pre-populated), then consecutive slots 0..BS+1 crossing page edge!
        const uint32_t target_lens[6] = {6u, 9u, 1u, 2u, BS, BS + 2u};
        for (int ti = 0; ti < 6; ti++) {
            ((uint32_t *)kn.seqLens.contents)[0] = target_lens[ti];
            ((uint32_t *)kq.seqLens.contents)[0] = target_lens[ti];
            fill_f16_range(xb.contents, H, 0xB340u + D + (uint32_t)ti, -1.0f,
                           1.0f);
            CHECK(bm_transformer_w4a16_paged_run(layer, &bw, &bkn,
                                                 (__bridge void *)xb,
                                                 (__bridge void *)on, &p1,
                                                 NULL) == BM_OK);
            CHECK(bm_transformer_w4a16_paged_run(layer, &bw, &bkq,
                                                 (__bridge void *)xb,
                                                 (__bridge void *)oq, &p1q,
                                                 NULL) == BM_OK);
            CHECK(bm_sdpa_quantize_kv_q4(mbps, Hkv, BS, D, D, 1,
                                         kn.kCache.contents, gk_q, gk_s,
                                         gk_z) == BM_OK);
            CHECK(bm_sdpa_quantize_kv_q4(mbps, Hkv, BS, D, D, 1,
                                         kn.vCache.contents, gv_q, gv_s,
                                         gv_z) == BM_OK);
            CHECK(memcmp(kq.kCache.contents, gk_q, kq.plan.k_cache_bytes) == 0);
            CHECK(memcmp(kq.vCache.contents, gv_q, kq.plan.v_cache_bytes) == 0);
            CHECK(memcmp(kq.kScales.contents, gk_s, kq.plan.k_scale_bytes) == 0);
            CHECK(memcmp(kq.vScales.contents, gv_s, kq.plan.v_scale_bytes) == 0);
            CHECK(memcmp(kq.kZeros.contents, gk_z, kq.plan.k_zero_bytes) == 0);
            CHECK(memcmp(kq.vZeros.contents, gv_z, kq.plan.v_zero_bytes) == 0);
        }

        // Subtest C: Concurrent batch = 4, seq_q = 4 with unaligned starts
        // {3..6}, {4..7}, {BS-2..BS+1}, {1..4} stressing simultaneous atomic
        // 32-bit word CAS on shared even/odd bytes AND untouched boundary nibbles
        bm_transformer_w4a16_paged_kv_desc p4 = {
            .batch = B,
            .seq_q = 4u,
            .max_seq_kv = max_seq,
            .block_size = BS,
            .num_blocks = num_blocks,
            .max_blocks_per_seq = mbps,
            .kv_format = BM_SDPA_KV_NATIVE,
            .kv_group_size = 0u,
            .kv_has_zeros = 0,
        };
        bm_transformer_w4a16_paged_kv_desc p4q = p4;
        p4q.kv_format = BM_SDPA_KV_Q4;
        p4q.kv_group_size = D; // ng == 1
        p4q.kv_has_zeros = 1;

        BMTestPagedKV *kn4 = make_paged_kv(dev, &desc, &p4, 0);
        BMTestPagedKV *kq4 = make_paged_kv(dev, &desc, &p4q, 0);
        fill_shuffled_block_table(kn4.blockTables.contents, B, mbps, num_blocks,
                                  0xB390u + D);
        memcpy(kq4.blockTables.contents, kn4.blockTables.contents,
               kn4.plan.block_table_bytes);
        uint32_t lens4[4] = {7u, 8u, BS + 2u, 5u};
        memcpy(kn4.seqLens.contents, lens4, sizeof lens4);
        memcpy(kq4.seqLens.contents, lens4, sizeof lens4);

        const size_t pool4 = (size_t)num_blocks * Hkv * BS * D;
        fill_f16_range(kn4.kCache.contents, pool4, 0xB3A0u + D, -0.8f, 0.4f);
        fill_f16_range(kn4.vCache.contents, pool4, 0xB3B0u + D, -0.4f, 0.8f);
        CHECK(bm_sdpa_quantize_kv_q4(num_blocks, Hkv, BS, D, D, 1,
                                     kn4.kCache.contents, kq4.kCache.contents,
                                     kq4.kScales.contents,
                                     kq4.kZeros.contents) == BM_OK);
        CHECK(bm_sdpa_quantize_kv_q4(num_blocks, Hkv, BS, D, D, 1,
                                     kn4.vCache.contents, kq4.vCache.contents,
                                     kq4.vScales.contents,
                                     kq4.vZeros.contents) == BM_OK);

        id<MTLBuffer> xb4 = [dev newBufferWithLength:(size_t)B * 4u * H * 2u
                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> on4 = [dev newBufferWithLength:(size_t)B * 4u * H * 2u
                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> oq4 = [dev newBufferWithLength:(size_t)B * 4u * H * 2u
                                             options:MTLResourceStorageModeShared];
        fill_f16_range(xb4.contents, (size_t)B * 4u * H, 0xB3C0u + D, -1.0f,
                       1.0f);
        bm_transformer_w4a16_paged_kv_buffers bkn4 = paged_kv_bufs(kn4);
        bm_transformer_w4a16_paged_kv_buffers bkq4 = paged_kv_bufs(kq4);
        CHECK(bm_transformer_w4a16_paged_run(layer, &bw, &bkn4,
                                             (__bridge void *)xb4,
                                             (__bridge void *)on4, &p4,
                                             NULL) == BM_OK);
        CHECK(bm_transformer_w4a16_paged_run(layer, &bw, &bkq4,
                                             (__bridge void *)xb4,
                                             (__bridge void *)oq4, &p4q,
                                             NULL) == BM_OK);

        uint8_t *gk4_q = malloc(kq4.plan.k_cache_bytes);
        uint8_t *gv4_q = malloc(kq4.plan.v_cache_bytes);
        uint16_t *gk4_s = malloc(kq4.plan.k_scale_bytes);
        uint16_t *gv4_s = malloc(kq4.plan.v_scale_bytes);
        uint8_t *gk4_z = malloc(kq4.plan.k_zero_bytes);
        uint8_t *gv4_z = malloc(kq4.plan.v_zero_bytes);
        CHECK(bm_sdpa_quantize_kv_q4(num_blocks, Hkv, BS, D, D, 1,
                                     kn4.kCache.contents, gk4_q, gk4_s,
                                     gk4_z) == BM_OK);
        CHECK(bm_sdpa_quantize_kv_q4(num_blocks, Hkv, BS, D, D, 1,
                                     kn4.vCache.contents, gv4_q, gv4_s,
                                     gv4_z) == BM_OK);
        CHECK(memcmp(kq4.kCache.contents, gk4_q, kq4.plan.k_cache_bytes) == 0);
        CHECK(memcmp(kq4.vCache.contents, gv4_q, kq4.plan.v_cache_bytes) == 0);
        CHECK(memcmp(kq4.kScales.contents, gk4_s, kq4.plan.k_scale_bytes) == 0);
        CHECK(memcmp(kq4.vScales.contents, gv4_s, kq4.plan.v_scale_bytes) == 0);
        CHECK(memcmp(kq4.kZeros.contents, gk4_z, kq4.plan.k_zero_bytes) == 0);
        CHECK(memcmp(kq4.vZeros.contents, gv4_z, kq4.plan.v_zero_bytes) == 0);

        free(gk4_q);
        free(gv4_q);
        free(gk4_s);
        free(gv4_s);
        free(gk4_z);
        free(gv4_z);
        free(gk_q);
        free(gv_q);
        free(gk_s);
        free(gv_s);
        free(gk_z);
        free(gv_z);
        bm_transformer_w4a16_free(layer);
    }
}

static void test_paged_hetero_batch_poison_and_safety(id<MTLDevice> dev,
                                                      id<MTLCommandQueue> q)
{
    const uint32_t B = 8u, BS = 32u, max_seq = 512u;
    const uint32_t mbps = max_seq / BS; // 16
    const uint32_t Hq = 4u, Hkv = 2u, D = 64u, H = Hq * D;
    const uint32_t seq_lens[8] = {1u, 17u, 32u, 33u, 64u, 100u, 255u, 512u};
    const uint16_t nan_f16 = 0x7e00u;

    // Count exact active pages across all 8 sequences + add 12 unreferenced
    // NaN-poisoned pages!
    uint32_t total_active_blks = 0u;
    for (uint32_t b = 0u; b < B; b++) {
        total_active_blks += (seq_lens[b] + BS - 1u) / BS;
    }
    const uint32_t num_blocks = total_active_blks + 12u;

    bm_transformer_w4a16_desc desc = {
        .hidden_dim = H,
        .intermediate_dim = 512u,
        .heads_q = Hq,
        .heads_kv = Hkv,
        .head_dim = D,
        .group_size = 64u,
        .max_seq_len = max_seq,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .has_zeros = 1,
    };
    BMTestLayerBundle *bnd = make_bundle(dev, &desc, 0xC100u);
    bm_transformer_w4a16_weights bw = bundle_weights(bnd);
    host_weights hw = bundle_host_weights(bnd);
    bm_transformer_w4a16 *layer = NULL;
    CHECK(bm_transformer_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &desc, &layer, NULL, 0u) == BM_OK);

    // Shuffle all physical pages; assign active pages and mark unreferenced ones
    uint32_t *perm = malloc((size_t)num_blocks * sizeof(uint32_t));
    uint8_t *blk_used = calloc(num_blocks, 1u);
    uint32_t *blk_valid_slots = calloc(num_blocks, sizeof(uint32_t));
    for (uint32_t i = 0u; i < num_blocks; i++) {
        perm[i] = i;
    }
    uint32_t rs = 0xC101u;
    for (uint32_t i = num_blocks; i > 1u; i--) {
        uint32_t j = next_u32(&rs) % i;
        uint32_t t = perm[i - 1u];
        perm[i - 1u] = perm[j];
        perm[j] = t;
    }

    uint32_t *bt_init = malloc((size_t)B * mbps * sizeof(uint32_t));
    uint32_t cursor = 0u;
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t nb = (seq_lens[b] + BS - 1u) / BS;
        for (uint32_t k = 0u; k < mbps; k++) {
            if (k < nb) {
                uint32_t pb = perm[cursor++];
                bt_init[(size_t)b * mbps + k] = pb;
                blk_used[pb] = 1u;
                uint32_t rem = seq_lens[b] - k * BS;
                blk_valid_slots[pb] = (rem < BS) ? rem : BS;
            } else {
                // Point unused table slots at unreferenced poisoned pages
                bt_init[(size_t)b * mbps + k] =
                    perm[total_active_blks + (b + k) % 12u];
            }
        }
    }

    const size_t x_elems = (size_t)B * H;
    id<MTLBuffer> xb = [dev newBufferWithLength:x_elems * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> ob = [dev newBufferWithLength:x_elems * 2u
                                        options:MTLResourceStorageModeShared];
    fill_f16_range(xb.contents, x_elems, 0xC102u, -1.0f, 1.0f);

    const bm_sdpa_kv_format fmts[3] = {BM_SDPA_KV_NATIVE, BM_SDPA_KV_I8,
                                       BM_SDPA_KV_Q4};
    for (int fi = 0; fi < 3; fi++) {
        bm_sdpa_kv_format fmt = fmts[fi];
        uint32_t kv_gs = (fmt == BM_SDPA_KV_NATIVE) ? 0u : 64u;
        int hz = (fmt == BM_SDPA_KV_NATIVE) ? 0 : 1;
        bm_transformer_w4a16_paged_kv_desc pdesc = {
            .batch = B,
            .seq_q = 1u,
            .max_seq_kv = max_seq,
            .block_size = BS,
            .num_blocks = num_blocks,
            .max_blocks_per_seq = mbps,
            .kv_format = fmt,
            .kv_group_size = kv_gs,
            .kv_has_zeros = hz,
        };
        BMTestPagedKV *pkv = make_paged_kv(dev, &desc, &pdesc, 0);
        memcpy(pkv.blockTables.contents, bt_init, pkv.plan.block_table_bytes);
        memcpy(pkv.seqLens.contents, seq_lens, sizeof seq_lens);

        const size_t pool_elems = (size_t)num_blocks * Hkv * BS * D;
        uint16_t *k_f16 = malloc(pool_elems * 2u);
        uint16_t *v_f16 = malloc(pool_elems * 2u);
        fill_f16_range(k_f16, pool_elems, 0xC200u + (uint32_t)fi, -0.5f, 0.5f);
        fill_f16_range(v_f16, pool_elems, 0xC300u + (uint32_t)fi, -0.5f, 0.5f);

        if (fmt == BM_SDPA_KV_NATIVE) {
            memcpy(pkv.kCache.contents, k_f16, pool_elems * 2u);
            memcpy(pkv.vCache.contents, v_f16, pool_elems * 2u);
        } else if (fmt == BM_SDPA_KV_I8) {
            CHECK(bm_sdpa_quantize_kv_i8(num_blocks, Hkv, BS, D, kv_gs, hz,
                                         k_f16, pkv.kCache.contents,
                                         pkv.kScales.contents,
                                         pkv.kZeros.contents) == BM_OK);
            CHECK(bm_sdpa_quantize_kv_i8(num_blocks, Hkv, BS, D, kv_gs, hz,
                                         v_f16, pkv.vCache.contents,
                                         pkv.vScales.contents,
                                         pkv.vZeros.contents) == BM_OK);
        } else {
            CHECK(bm_sdpa_quantize_kv_q4(num_blocks, Hkv, BS, D, kv_gs, hz,
                                         k_f16, pkv.kCache.contents,
                                         pkv.kScales.contents,
                                         pkv.kZeros.contents) == BM_OK);
            CHECK(bm_sdpa_quantize_kv_q4(num_blocks, Hkv, BS, D, kv_gs, hz,
                                         v_f16, pkv.vCache.contents,
                                         pkv.vScales.contents,
                                         pkv.vZeros.contents) == BM_OK);
        }

        // Poison ALL unreferenced pages AND ALL trailing slots [valid, BS) with
        // FP16 NaN in caches & scales!
        const uint32_t ng = (fmt == BM_SDPA_KV_NATIVE) ? 0u : (D / kv_gs);
        for (uint32_t pb = 0u; pb < num_blocks; pb++) {
            uint32_t vslots = blk_used[pb] ? blk_valid_slots[pb] : 0u;
            for (uint32_t h = 0u; h < Hkv; h++) {
                for (uint32_t s = vslots; s < BS; s++) {
                    if (fmt == BM_SDPA_KV_NATIVE) {
                        uint16_t *kp = (uint16_t *)pkv.kCache.contents +
                                       (((size_t)pb * Hkv + h) * BS + s) * D;
                        uint16_t *vp = (uint16_t *)pkv.vCache.contents +
                                       (((size_t)pb * Hkv + h) * BS + s) * D;
                        for (uint32_t c = 0u; c < D; c++) {
                            kp[c] = nan_f16;
                            vp[c] = nan_f16;
                        }
                    } else {
                        uint16_t *ksp = (uint16_t *)pkv.kScales.contents +
                                        (((size_t)pb * Hkv + h) * BS + s) * ng;
                        uint16_t *vsp = (uint16_t *)pkv.vScales.contents +
                                        (((size_t)pb * Hkv + h) * BS + s) * ng;
                        for (uint32_t g = 0u; g < ng; g++) {
                            ksp[g] = nan_f16;
                            vsp[g] = nan_f16;
                        }
                    }
                }
            }
        }

        bm_transformer_w4a16_paged_kv_buffers kvb = paged_kv_bufs(pkv);
        CHECK(bm_transformer_w4a16_paged_run(
                  layer, &bw, &kvb, (__bridge void *)xb, (__bridge void *)ob,
                  &pdesc, NULL) == BM_OK);

        // Verify ALL poisoned trailing slots & unreferenced pages remain exact
        // untouched FP16 NaN!
        uint64_t corrupted = 0u;
        for (uint32_t pb = 0u; pb < num_blocks; pb++) {
            uint32_t vslots = blk_used[pb] ? blk_valid_slots[pb] : 0u;
            for (uint32_t h = 0u; h < Hkv; h++) {
                for (uint32_t s = vslots; s < BS; s++) {
                    if (fmt == BM_SDPA_KV_NATIVE) {
                        const uint16_t *kp =
                            (const uint16_t *)pkv.kCache.contents +
                            (((size_t)pb * Hkv + h) * BS + s) * D;
                        const uint16_t *vp =
                            (const uint16_t *)pkv.vCache.contents +
                            (((size_t)pb * Hkv + h) * BS + s) * D;
                        for (uint32_t c = 0u; c < D; c++) {
                            if (kp[c] != nan_f16 || vp[c] != nan_f16) {
                                corrupted++;
                            }
                        }
                    } else {
                        const uint16_t *ksp =
                            (const uint16_t *)pkv.kScales.contents +
                            (((size_t)pb * Hkv + h) * BS + s) * ng;
                        const uint16_t *vsp =
                            (const uint16_t *)pkv.vScales.contents +
                            (((size_t)pb * Hkv + h) * BS + s) * ng;
                        for (uint32_t g = 0u; g < ng; g++) {
                            if (ksp[g] != nan_f16 || vsp[g] != nan_f16) {
                                corrupted++;
                            }
                        }
                    }
                }
            }
        }
        CHECK(corrupted == 0u);

        // Dequantize active pages post-append and check every sequence b output
        // against double-precision CPU reference!
        uint16_t *deq_k = malloc(pool_elems * 2u);
        uint16_t *deq_v = malloc(pool_elems * 2u);
        if (fmt == BM_SDPA_KV_NATIVE) {
            memcpy(deq_k, pkv.kCache.contents, pool_elems * 2u);
            memcpy(deq_v, pkv.vCache.contents, pool_elems * 2u);
        } else if (fmt == BM_SDPA_KV_I8) {
            CHECK(bm_sdpa_dequantize_kv_i8(num_blocks, Hkv, BS, D, kv_gs, hz,
                                           pkv.kCache.contents,
                                           pkv.kScales.contents,
                                           pkv.kZeros.contents, deq_k) == BM_OK);
            CHECK(bm_sdpa_dequantize_kv_i8(num_blocks, Hkv, BS, D, kv_gs, hz,
                                           pkv.vCache.contents,
                                           pkv.vScales.contents,
                                           pkv.vZeros.contents, deq_v) == BM_OK);
        } else {
            CHECK(bm_sdpa_dequantize_kv_q4(num_blocks, Hkv, BS, D, kv_gs, hz,
                                           pkv.kCache.contents,
                                           pkv.kScales.contents,
                                           pkv.kZeros.contents, deq_k) == BM_OK);
            CHECK(bm_sdpa_dequantize_kv_q4(num_blocks, Hkv, BS, D, kv_gs, hz,
                                           pkv.vCache.contents,
                                           pkv.vScales.contents,
                                           pkv.vZeros.contents, deq_v) == BM_OK);
        }

        double *o_ref = malloc((size_t)H * sizeof(double));
        for (uint32_t b = 0u; b < B; b++) {
            ref_paged_layer_seq_f64(&desc, &hw,
                                    (const uint16_t *)xb.contents + (size_t)b * H,
                                    deq_k, deq_v, bt_init + (size_t)b * mbps, BS,
                                    1u, seq_lens[b], seq_lens[b] - 1u, 1, o_ref);
            char lbl[96];
            snprintf(lbl, sizeof lbl, "hetero_poison fmt=%d b=%u sl=%u", fi, b,
                     seq_lens[b]);
            check_f16_vs_f64((const uint16_t *)ob.contents + (size_t)b * H,
                             o_ref, H, 1e-2, 1e-2, lbl);
        }

        free(o_ref);
        free(deq_k);
        free(deq_v);
        free(k_f16);
        free(v_f16);
    }

    // Safety test: seq_lens == 0, seq_lens < seq_q, seq_lens > max_seq_kv,
    // and OOB block_tables entries (>= num_blocks, UINT32_MAX) across all 3 fmts
    for (int fi = 0; fi < 3; fi++) {
        bm_sdpa_kv_format fmt = fmts[fi];
        uint32_t kv_gs = (fmt == BM_SDPA_KV_NATIVE) ? 0u : 64u;
        int hz = (fmt == BM_SDPA_KV_NATIVE) ? 0 : 1;
        bm_transformer_w4a16_paged_kv_desc pdesc = {
            .batch = 4u,
            .seq_q = 4u,
            .max_seq_kv = 64u,
            .block_size = 16u,
            .num_blocks = 4u,
            .max_blocks_per_seq = 4u,
            .kv_format = fmt,
            .kv_group_size = kv_gs,
            .kv_has_zeros = hz,
        };
        BMTestPagedKV *pkv = make_paged_kv(dev, &desc, &pdesc, 0);
        memset(pkv.kCache.contents, 0, pkv.plan.k_cache_bytes);
        memset(pkv.vCache.contents, 0, pkv.plan.v_cache_bytes);
        if (pkv.kScales) {
            memset(pkv.kScales.contents, 0, pkv.plan.k_scale_bytes);
            memset(pkv.vScales.contents, 0, pkv.plan.v_scale_bytes);
        }
        if (pkv.kZeros) {
            memset(pkv.kZeros.contents, 0, pkv.plan.k_zero_bytes);
            memset(pkv.vZeros.contents, 0, pkv.plan.v_zero_bytes);
        }
        uint32_t *sl = pkv.seqLens.contents;
        sl[0] = 0u;   // empty sequence -> zero attention, finite residual+FFN
        sl[1] = 2u;   // < seq_q (4) -> qi=0,1 skipped cleanly, qi=2,3 write 0,1
        sl[2] = 4u;   // normal with OOB block_tables
        sl[3] = 999u; // > max_seq_kv (64) -> clamped safely to 64
        uint32_t *bt = pkv.blockTables.contents;
        for (uint32_t i = 0u; i < 16u; i++) {
            bt[i] = 0u;
        }
        bt[2u * 4u + 0u] = 4u;          // == num_blocks (OOB)
        bt[2u * 4u + 1u] = UINT32_MAX;  // huge OOB
        bt[3u * 4u + 3u] = 99u;         // OOB on clamped tail block

        id<MTLBuffer> xs = [dev newBufferWithLength:(size_t)4u * 4u * H * 2u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> os = [dev newBufferWithLength:(size_t)4u * 4u * H * 2u
                                            options:MTLResourceStorageModeShared];
        fill_f16_range(xs.contents, (size_t)4u * 4u * H, 0xC400u + (uint32_t)fi,
                       -0.8f, 0.8f);
        bm_transformer_w4a16_paged_kv_buffers kvb = paged_kv_bufs(pkv);
        CHECK(bm_transformer_w4a16_paged_run(
                  layer, &bw, &kvb, (__bridge void *)xs, (__bridge void *)os,
                  &pdesc, NULL) == BM_OK);
        const uint16_t *op = os.contents;
        uint64_t nonfin = 0u;
        for (size_t i = 0u; i < (size_t)4u * 4u * H; i++) {
            if (!isfinite(f16_to_f32(op[i]))) {
                nonfin++;
            }
        }
        CHECK(nonfin == 0u);
    }

    free(bt_init);
    free(blk_valid_slots);
    free(blk_used);
    free(perm);
    bm_transformer_w4a16_free(layer);
}

static void test_paged_autoregressive_64(id<MTLDevice> dev,
                                         id<MTLCommandQueue> q)
{
    const uint32_t steps = 65u; // pos = 0..64
    const uint32_t BS = 16u;
    const uint32_t mbps = (steps + BS - 1u) / BS; // 5
    const uint32_t Hq = 4u, Hkv = 2u, D = 64u, H = Hq * D;

    bm_transformer_w4a16_desc desc = {
        .hidden_dim = H,
        .intermediate_dim = 512u,
        .heads_q = Hq,
        .heads_kv = Hkv,
        .head_dim = D,
        .group_size = 64u,
        .max_seq_len = steps,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .has_zeros = 1,
    };
    BMTestLayerBundle *bnd = make_bundle(dev, &desc, 0xD100u);
    bm_transformer_w4a16_weights bw = bundle_weights(bnd);
    host_weights hw = bundle_host_weights(bnd);
    bm_transformer_w4a16 *layer = NULL;
    CHECK(bm_transformer_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &desc, &layer, NULL, 0u) == BM_OK);

    struct {
        bm_sdpa_kv_format fmt;
        uint32_t gs;
        int hz;
        const char *tag;
    } modes[4] = {
        {BM_SDPA_KV_NATIVE, 0u, 0, "ar65.native"},
        {BM_SDPA_KV_I8, 64u, 0, "ar65.i8.sym"},
        {BM_SDPA_KV_I8, 64u, 1, "ar65.i8.aff"},
        {BM_SDPA_KV_Q4, 64u, 1, "ar65.q4.aff"},
    };

    const size_t pool_elems = (size_t)mbps * Hkv * BS * D;
    id<MTLBuffer> xb = [dev newBufferWithLength:(size_t)H * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> ob = [dev newBufferWithLength:(size_t)H * 2u
                                        options:MTLResourceStorageModeShared];
    uint16_t *deq_k = malloc(pool_elems * 2u);
    uint16_t *deq_v = malloc(pool_elems * 2u);
    double *o_ref = malloc((size_t)H * sizeof(double));

    for (int mi = 0; mi < 4; mi++) {
        bm_transformer_w4a16_paged_kv_desc pdesc = {
            .batch = 1u,
            .seq_q = 1u,
            .max_seq_kv = steps,
            .block_size = BS,
            .num_blocks = mbps,
            .max_blocks_per_seq = mbps,
            .kv_format = modes[mi].fmt,
            .kv_group_size = modes[mi].gs,
            .kv_has_zeros = modes[mi].hz,
        };
        CHECK(bm_transformer_w4a16_paged_prepare(layer, &pdesc, NULL, 0u) ==
              BM_OK);
        BMTestPagedKV *pkv = make_paged_kv(dev, &desc, &pdesc, 0);
        fill_shuffled_block_table(pkv.blockTables.contents, 1u, mbps, mbps,
                                  0xD200u + (uint32_t)mi);
        memset(pkv.kCache.contents, 0, pkv.plan.k_cache_bytes);
        memset(pkv.vCache.contents, 0, pkv.plan.v_cache_bytes);
        if (pkv.kScales) {
            memset(pkv.kScales.contents, 0, pkv.plan.k_scale_bytes);
            memset(pkv.vScales.contents, 0, pkv.plan.v_scale_bytes);
        }
        if (pkv.kZeros) {
            memset(pkv.kZeros.contents, 0, pkv.plan.k_zero_bytes);
            memset(pkv.vZeros.contents, 0, pkv.plan.v_zero_bytes);
        }
        bm_transformer_w4a16_paged_kv_buffers kvb = paged_kv_bufs(pkv);

        for (uint32_t pos = 0u; pos < steps; pos++) {
            fill_f16_range(xb.contents, H, 0xD300u + pos * 7u, -0.9f, 0.9f);
            ((uint32_t *)pkv.seqLens.contents)[0] = pos + 1u;
            CHECK(bm_transformer_w4a16_paged_run(
                      layer, &bw, &kvb, (__bridge void *)xb,
                      (__bridge void *)ob, &pdesc, NULL) == BM_OK);

            // Check selected steps (every step near boundaries, plus final)
            if (pos < 4u || (pos % 16u) == 15u || (pos % 16u) == 0u ||
                pos == steps - 1u) {
                if (modes[mi].fmt == BM_SDPA_KV_NATIVE) {
                    memcpy(deq_k, pkv.kCache.contents, pool_elems * 2u);
                    memcpy(deq_v, pkv.vCache.contents, pool_elems * 2u);
                } else if (modes[mi].fmt == BM_SDPA_KV_I8) {
                    CHECK(bm_sdpa_dequantize_kv_i8(
                              mbps, Hkv, BS, D, modes[mi].gs, modes[mi].hz,
                              pkv.kCache.contents, pkv.kScales.contents,
                              modes[mi].hz ? pkv.kZeros.contents : NULL,
                              deq_k) == BM_OK);
                    CHECK(bm_sdpa_dequantize_kv_i8(
                              mbps, Hkv, BS, D, modes[mi].gs, modes[mi].hz,
                              pkv.vCache.contents, pkv.vScales.contents,
                              modes[mi].hz ? pkv.vZeros.contents : NULL,
                              deq_v) == BM_OK);
                } else {
                    CHECK(bm_sdpa_dequantize_kv_q4(
                              mbps, Hkv, BS, D, modes[mi].gs, modes[mi].hz,
                              pkv.kCache.contents, pkv.kScales.contents,
                              modes[mi].hz ? pkv.kZeros.contents : NULL,
                              deq_k) == BM_OK);
                    CHECK(bm_sdpa_dequantize_kv_q4(
                              mbps, Hkv, BS, D, modes[mi].gs, modes[mi].hz,
                              pkv.vCache.contents, pkv.vScales.contents,
                              modes[mi].hz ? pkv.vZeros.contents : NULL,
                              deq_v) == BM_OK);
                }
                ref_paged_layer_seq_f64(&desc, &hw, xb.contents, deq_k, deq_v,
                                        pkv.blockTables.contents, BS, 1u,
                                        pos + 1u, pos, 1, o_ref);
                check_f16_vs_f64(ob.contents, o_ref, H, 1e-2, 1e-2,
                                 modes[mi].tag);
            }
        }
    }

    free(o_ref);
    free(deq_k);
    free(deq_v);
    bm_transformer_w4a16_free(layer);
}

typedef struct paged_tsan_arg {
    bm_transformer_w4a16 *layer;
    const bm_transformer_w4a16_weights *w;
    bm_transformer_w4a16_paged_kv_buffers kv;
    bm_transformer_w4a16_paged_kv_desc pdesc;
    void *x_buf;
    void *out_buf;
    void *contig_k;
    void *contig_v;
    const uint16_t *golden_out;
    size_t out_elems;
    int is_contig;
    int iters;
    int ok;
} paged_tsan_arg;

static void *paged_tsan_worker(void *vp)
{
    paged_tsan_arg *a = (paged_tsan_arg *)vp;
    a->ok = 1;
    for (int i = 0; i < a->iters; i++) {
        bm_status st;
        if (a->is_contig) {
            st = bm_transformer_w4a16_run(a->layer, a->w, a->x_buf, a->contig_k,
                                          a->contig_v, a->out_buf, 1u, 4u,
                                          BM_TRANSFORMER_GPU, NULL);
        } else {
            st = bm_transformer_w4a16_paged_run(a->layer, a->w, &a->kv, a->x_buf,
                                                a->out_buf, &a->pdesc, NULL);
        }
        if (st != BM_OK) {
            a->ok = 0;
            break;
        }
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)a->out_buf;
        if (memcmp(ob.contents, a->golden_out, a->out_elems * 2u) != 0) {
            a->ok = 0;
            break;
        }
    }
    return NULL;
}

static void test_paged_validation_and_tsan(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    bm_transformer_w4a16_desc desc = {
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
    };
    BMTestLayerBundle *bnd = make_bundle(dev, &desc, 0xE100u);
    bm_transformer_w4a16_weights bw = bundle_weights(bnd);
    bm_transformer_w4a16 *layer = NULL;
    CHECK(bm_transformer_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &desc, &layer, NULL, 0u) == BM_OK);

    bm_transformer_w4a16_paged_kv_desc p_q4 = {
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
    BMTestPagedKV *pkv = make_paged_kv(dev, &desc, &p_q4, 1);
    bm_transformer_w4a16_paged_kv_buffers kvb = paged_kv_bufs(pkv);
    ((uint32_t *)pkv.blockTables.contents)[0] = 0u;
    ((uint32_t *)pkv.blockTables.contents)[1] = 1u;
    ((uint32_t *)pkv.blockTables.contents)[2] = 2u;
    ((uint32_t *)pkv.blockTables.contents)[3] = 3u;
    ((uint32_t *)pkv.seqLens.contents)[0] = 4u;
    ((uint32_t *)pkv.seqLens.contents)[1] = 6u;
    ((uint32_t *)pkv.posOffsets.contents)[0] = 2u;
    ((uint32_t *)pkv.posOffsets.contents)[1] = 4u;

    const size_t x_b = (size_t)4u * 128u * 2u;
    id<MTLBuffer> xb = [dev newBufferWithLength:x_b
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> ob = [dev newBufferWithLength:x_b
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> tiny = [dev newBufferWithLength:4u
                                          options:MTLResourceStorageModeShared];
    fill_f16_range(xb.contents, (size_t)4u * 128u, 0xE101u, -0.5f, 0.5f);

    // NULL top-level args
    CHECK(bm_transformer_w4a16_paged_prepare(NULL, &p_q4, NULL, 0u) ==
          BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_paged_prepare(layer, NULL, NULL, 0u) ==
          BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_paged_run(NULL, &bw, &kvb, (__bridge void *)xb,
                                         (__bridge void *)ob, &p_q4,
                                         NULL) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_paged_run(layer, NULL, &kvb, (__bridge void *)xb,
                                         (__bridge void *)ob, &p_q4,
                                         NULL) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_paged_run(layer, &bw, NULL, (__bridge void *)xb,
                                         (__bridge void *)ob, &p_q4,
                                         NULL) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_paged_run(layer, &bw, &kvb, (__bridge void *)xb,
                                         (__bridge void *)ob, NULL,
                                         NULL) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_paged_run(layer, &bw, &kvb, NULL,
                                         (__bridge void *)ob, &p_q4,
                                         NULL) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_paged_run(layer, &bw, &kvb, (__bridge void *)xb,
                                         NULL, &p_q4, NULL) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_paged_run(layer, &bw, &kvb, (__bridge void *)tiny,
                                         (__bridge void *)ob, &p_q4,
                                         NULL) == BM_ERR_ARG);
    CHECK(bm_transformer_w4a16_paged_run(layer, &bw, &kvb, (__bridge void *)xb,
                                         (__bridge void *)tiny, &p_q4,
                                         NULL) == BM_ERR_ARG);

    // NULL and undersized rejection on EVERY buffer in paged_kv_buffers
    void *orig[9] = {kvb.k_cache,      kvb.v_cache,   kvb.k_scales,
                     kvb.v_scales,     kvb.k_zeros,   kvb.v_zeros,
                     kvb.block_tables, kvb.seq_lens,  kvb.pos_offsets};
    for (int idx = 0; idx < 9; idx++) {
        for (int kind = 0; kind < 2; kind++) {
            // pos_offsets == NULL is valid, only undersized is invalid
            if (idx == 8 && kind == 1) {
                continue;
            }
            void *cur[9];
            memcpy(cur, orig, sizeof cur);
            cur[idx] = (kind == 0) ? (__bridge void *)tiny : NULL;
            bm_transformer_w4a16_paged_kv_buffers bad = {
                cur[0], cur[1], cur[2], cur[3], cur[4],
                cur[5], cur[6], cur[7], cur[8],
            };
            CHECK(bm_transformer_w4a16_paged_run(
                      layer, &bw, &bad, (__bridge void *)xb,
                      (__bridge void *)ob, &p_q4, NULL) == BM_ERR_ARG);
        }
    }

    // Unexpected non-NULL scales/zeros on NATIVE, and non-NULL zeros when
    // kv_has_zeros == 0 must return BM_ERR_ARG
    {
        bm_transformer_w4a16_paged_kv_desc pnat = p_q4;
        pnat.kv_format = BM_SDPA_KV_NATIVE;
        pnat.kv_group_size = 0u;
        pnat.kv_has_zeros = 0;
        BMTestPagedKV *knat = make_paged_kv(dev, &desc, &pnat, 0);
        bm_transformer_w4a16_paged_kv_buffers bnat = paged_kv_bufs(knat);
        bnat.k_scales = kvb.k_scales;
        CHECK(bm_transformer_w4a16_paged_run(
                  layer, &bw, &bnat, (__bridge void *)xb, (__bridge void *)ob,
                  &pnat, NULL) == BM_ERR_ARG);
        bnat = paged_kv_bufs(knat);
        bnat.v_zeros = kvb.v_zeros;
        CHECK(bm_transformer_w4a16_paged_run(
                  layer, &bw, &bnat, (__bridge void *)xb, (__bridge void *)ob,
                  &pnat, NULL) == BM_ERR_ARG);

        bm_transformer_w4a16_paged_kv_desc psym = p_q4;
        psym.kv_has_zeros = 0;
        bm_transformer_w4a16_paged_kv_buffers bsym = kvb; // has non-NULL zeros
        CHECK(bm_transformer_w4a16_paged_run(
                  layer, &bw, &bsym, (__bridge void *)xb, (__bridge void *)ob,
                  &psym, NULL) == BM_ERR_ARG);
    }

    // MTLStorageModePrivate buffers (including private pos_offsets & out_buf)
    // must be accepted cleanly!
    {
        id<MTLBuffer> priv_out =
            [dev newBufferWithLength:x_b options:MTLResourceStorageModePrivate];
        id<MTLBuffer> priv_po =
            [dev newBufferWithLength:8u options:MTLResourceStorageModePrivate];
        bm_transformer_w4a16_paged_kv_buffers bpriv = kvb;
        bpriv.pos_offsets = (__bridge void *)priv_po;
        CHECK(bm_transformer_w4a16_paged_run(
                  layer, &bw, &bpriv, (__bridge void *)xb,
                  (__bridge void *)priv_out, &p_q4, NULL) == BM_OK);
    }

    // 4-pthread concurrent stress sharing ONE bm_transformer_w4a16* handle:
    //   thread 0: paged NATIVE (B=2, SQ=1)
    //   thread 1: paged I8 affine (B=1, SQ=2)
    //   thread 2: paged Q4 affine ng==1 (B=2, SQ=2)
    //   thread 3: contiguous bm_transformer_w4a16_run (M=1, pos=4)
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
            {.batch = 1u,
             .seq_q = 2u,
             .max_seq_kv = 32u,
             .block_size = 16u,
             .num_blocks = 2u,
             .max_blocks_per_seq = 2u,
             .kv_format = BM_SDPA_KV_I8,
             .kv_group_size = 64u,
             .kv_has_zeros = 1},
            p_q4,
        };
        BMTestPagedKV *kvs[3];
        id<MTLBuffer> xs[4], os[4];
        uint16_t *gold[4];
        paged_tsan_arg args[4];
        memset(args, 0, sizeof args);

        for (int t = 0; t < 3; t++) {
            kvs[t] = make_paged_kv(dev, &desc, &descs[t], 0);
            fill_shuffled_block_table(kvs[t].blockTables.contents,
                                      descs[t].batch,
                                      descs[t].max_blocks_per_seq,
                                      descs[t].num_blocks, 0xE200u + (uint32_t)t);
            for (uint32_t b = 0u; b < descs[t].batch; b++) {
                ((uint32_t *)kvs[t].seqLens.contents)[b] =
                    descs[t].seq_q + 2u + b * 3u;
            }
            memset(kvs[t].kCache.contents, 0, kvs[t].plan.k_cache_bytes);
            memset(kvs[t].vCache.contents, 0, kvs[t].plan.v_cache_bytes);
            if (kvs[t].kScales) {
                memset(kvs[t].kScales.contents, 0, kvs[t].plan.k_scale_bytes);
                memset(kvs[t].vScales.contents, 0, kvs[t].plan.v_scale_bytes);
            }
            if (kvs[t].kZeros) {
                memset(kvs[t].kZeros.contents, 0, kvs[t].plan.k_zero_bytes);
                memset(kvs[t].vZeros.contents, 0, kvs[t].plan.v_zero_bytes);
            }
            size_t xe = (size_t)descs[t].batch * descs[t].seq_q * 128u;
            xs[t] = [dev newBufferWithLength:xe * 2u
                                     options:MTLResourceStorageModeShared];
            os[t] = [dev newBufferWithLength:xe * 2u
                                     options:MTLResourceStorageModeShared];
            fill_f16_range(xs[t].contents, xe, 0xE210u + (uint32_t)t, -0.7f,
                           0.7f);
            bm_transformer_w4a16_paged_kv_buffers b = paged_kv_bufs(kvs[t]);
            // Run once single-threaded to capture exact golden output
            CHECK(bm_transformer_w4a16_paged_run(
                      layer, &bw, &b, (__bridge void *)xs[t],
                      (__bridge void *)os[t], &descs[t], NULL) == BM_OK);
            gold[t] = malloc(xe * 2u);
            memcpy(gold[t], os[t].contents, xe * 2u);
            args[t].layer = layer;
            args[t].w = &bw;
            args[t].kv = b;
            args[t].pdesc = descs[t];
            args[t].x_buf = (__bridge void *)xs[t];
            args[t].out_buf = (__bridge void *)os[t];
            args[t].golden_out = gold[t];
            args[t].out_elems = xe;
            args[t].is_contig = 0;
            args[t].iters = 16;
        }
        // Thread 3: contiguous call sharing the exact same handle
        const size_t ckv_b = (size_t)1u * 32u * 64u * 2u;
        id<MTLBuffer> ck = [dev newBufferWithLength:ckv_b
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> cv = [dev newBufferWithLength:ckv_b
                                            options:MTLResourceStorageModeShared];
        memset(ck.contents, 0, ckv_b);
        memset(cv.contents, 0, ckv_b);
        xs[3] = [dev newBufferWithLength:(size_t)128u * 2u
                                 options:MTLResourceStorageModeShared];
        os[3] = [dev newBufferWithLength:(size_t)128u * 2u
                                 options:MTLResourceStorageModeShared];
        fill_f16_range(xs[3].contents, 128u, 0xE220u, -0.7f, 0.7f);
        CHECK(bm_transformer_w4a16_run(
                  layer, &bw, (__bridge void *)xs[3], (__bridge void *)ck,
                  (__bridge void *)cv, (__bridge void *)os[3], 1u, 4u,
                  BM_TRANSFORMER_GPU, NULL) == BM_OK);
        gold[3] = malloc((size_t)128u * 2u);
        memcpy(gold[3], os[3].contents, (size_t)128u * 2u);
        args[3].layer = layer;
        args[3].w = &bw;
        args[3].x_buf = (__bridge void *)xs[3];
        args[3].out_buf = (__bridge void *)os[3];
        args[3].contig_k = (__bridge void *)ck;
        args[3].contig_v = (__bridge void *)cv;
        args[3].golden_out = gold[3];
        args[3].out_elems = 128u;
        args[3].is_contig = 1;
        args[3].iters = 16;

        pthread_t th[4];
        for (int t = 0; t < 4; t++) {
            CHECK(pthread_create(&th[t], NULL, paged_tsan_worker, &args[t]) ==
                  0);
        }
        for (int t = 0; t < 4; t++) {
            CHECK(pthread_join(th[t], NULL) == 0);
            CHECK(args[t].ok == 1);
            free(gold[t]);
        }
    }

    bm_transformer_w4a16_free(layer);
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "no Metal device available\n");
            exit(77);
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);

        test_matrix_configs(dev, q);
        test_autoregressive_equivalence(dev, q);
        test_gpu_vs_hetero_parity(dev, q);
        test_two_layer_stacked_encode(dev, q);
        test_strided_kv_poison(dev, q);
        test_mpsgraph_parity_case(dev, q, 4u, 2u, 64u, 512u, 1u, 16u,
                                  "mpsgraph decode M=1 C=16");
        test_mpsgraph_parity_case(dev, q, 4u, 2u, 128u, 1024u, 32u, 32u,
                                  "mpsgraph prefill M=32 C=32");
        test_error_handling_and_private_buffers(dev, q);
        test_paged_native_vs_contiguous(dev, q);
        test_paged_quant_bitexact_and_ng1(dev, q);
        test_paged_hetero_batch_poison_and_safety(dev, q);
        test_paged_autoregressive_64(dev, q);
        test_paged_validation_and_tsan(dev, q);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw_tests();
    } else {
        test_desc_validation();
        test_concat_weights();
        test_paged_desc_validation();
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
