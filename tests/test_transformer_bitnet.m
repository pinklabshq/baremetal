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

#include <baremetal/sme.h>
#include <baremetal/transformer_bitnet.h>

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

static void fill_ternary_random(uint32_t *w_pos, uint32_t *w_neg,
                                int32_t *w_sum, uint32_t n, uint32_t k,
                                uint32_t seed)
{
    const size_t kw = bm_bitnet_k_words(k);
    int8_t *tmp = malloc((size_t)n * k);
    uint32_t s = seed | 1u;
    for (size_t i = 0u; i < (size_t)n * k; i++) {
        tmp[i] = (int8_t)((int)(next_u32(&s) % 3u) - 1);
    }
    CHECK(bm_bitnet_pack_ternary(n, k, tmp, k, w_pos, w_neg, (uint32_t)kw,
                                 w_sum) == BM_OK);
    free(tmp);
}

// ---------------------------------------------------------------------------
// Non-hardware tests: descriptor validation and ternary weight concatenation
// ---------------------------------------------------------------------------

static void test_desc_validation(void)
{
    bm_transformer_bitnet_desc good = {
        .hidden_dim = 256u,
        .intermediate_dim = 512u,
        .heads_q = 4u,
        .heads_kv = 2u,
        .head_dim = 64u,
        .max_seq_len = 128u,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .act_mode = BM_BITNET_A8,
        .has_sub_norm = 0,
    };
    CHECK(bm_transformer_bitnet_desc_check(&good) == BM_OK);
    CHECK(bm_transformer_bitnet_desc_check(NULL) == BM_ERR_ARG);

    bm_transformer_bitnet_desc d = good;
    d.eps = 0.0f;
    d.rope_layout = BM_ROPE_INTERLEAVED;
    d.act_mode = BM_BITNET_A4;
    d.has_sub_norm = 1;
    d.intermediate_dim = 513u; // ragged intermediate dim allowed
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_OK);

    d = good;
    d.head_dim = 128u;
    d.hidden_dim = 512u;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_OK);

    d = good;
    d.heads_q = 0u;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.heads_kv = 0u;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.heads_kv = 3u;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.head_dim = 96u;
    d.hidden_dim = 384u;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.hidden_dim = 192u;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.intermediate_dim = 0u;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.max_seq_len = 0u;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.max_seq_len = (uint32_t)INT32_MAX + 1u;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.eps = -1e-5f;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.eps = NAN;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.eps = INFINITY;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.rope_theta = 0.0f;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.rope_theta = -10000.0f;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.rope_theta = NAN;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.rope_layout = (bm_rope_layout)7;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.act_mode = (bm_bitnet_act_mode)5;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.has_sub_norm = 2;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.intermediate_dim = 0x80000000u;
    CHECK(bm_transformer_bitnet_desc_check(&d) == BM_ERR_RANGE);
}

static void check_concat_case(uint32_t na, uint32_t nb, uint32_t k,
                              int with_wsum, uint32_t seed)
{
    const uint32_t nt = na + nb;
    const size_t kw = bm_bitnet_k_words(k);
    uint32_t *pa = malloc((size_t)na * kw * sizeof(uint32_t));
    uint32_t *na_b = malloc((size_t)na * kw * sizeof(uint32_t));
    uint32_t *pb = malloc((size_t)nb * kw * sizeof(uint32_t));
    uint32_t *nb_b = malloc((size_t)nb * kw * sizeof(uint32_t));
    uint32_t *po = malloc((size_t)nt * kw * sizeof(uint32_t));
    uint32_t *no = malloc((size_t)nt * kw * sizeof(uint32_t));
    int32_t *sa = with_wsum ? malloc((size_t)na * sizeof(int32_t)) : NULL;
    int32_t *sb = with_wsum ? malloc((size_t)nb * sizeof(int32_t)) : NULL;
    int32_t *so = with_wsum ? malloc((size_t)nt * sizeof(int32_t)) : NULL;

    fill_ternary_random(pa, na_b, sa, na, k, seed);
    fill_ternary_random(pb, nb_b, sb, nb, k, seed + 17u);

    // Inject dirty high tail bits into inputs when k % 32 != 0 to confirm
    // concat_weights clears unused high bits cleanly.
    const uint32_t rem = k & 31u;
    if (rem != 0u) {
        const uint32_t dirty = ~((1u << rem) - 1u);
        for (uint32_t r = 0u; r < na; r++) {
            pa[(size_t)r * kw + kw - 1u] |= dirty;
            na_b[(size_t)r * kw + kw - 1u] |= dirty;
        }
        for (uint32_t r = 0u; r < nb; r++) {
            pb[(size_t)r * kw + kw - 1u] |= dirty;
            nb_b[(size_t)r * kw + kw - 1u] |= dirty;
        }
    }

    CHECK(bm_transformer_bitnet_concat_weights(na, nb, k, pa, na_b, sa, pb,
                                               nb_b, sb, po, no, so) == BM_OK);

    if (rem != 0u) {
        const uint32_t dirty = ~((1u << rem) - 1u);
        for (uint32_t r = 0u; r < nt; r++) {
            CHECK((po[(size_t)r * kw + kw - 1u] & dirty) == 0u);
            CHECK((no[(size_t)r * kw + kw - 1u] & dirty) == 0u);
        }
    }

    int8_t *ua = malloc((size_t)na * k);
    int8_t *ub = malloc((size_t)nb * k);
    int8_t *uo = malloc((size_t)nt * k);
    CHECK(bm_bitnet_unpack_ternary(na, k, pa, na_b, (uint32_t)kw, ua, k) ==
          BM_OK);
    CHECK(bm_bitnet_unpack_ternary(nb, k, pb, nb_b, (uint32_t)kw, ub, k) ==
          BM_OK);
    CHECK(bm_bitnet_unpack_ternary(nt, k, po, no, (uint32_t)kw, uo, k) ==
          BM_OK);
    CHECK(memcmp(uo, ua, (size_t)na * k) == 0);
    CHECK(memcmp(uo + (size_t)na * k, ub, (size_t)nb * k) == 0);
    if (with_wsum) {
        CHECK(memcmp(so, sa, (size_t)na * sizeof(int32_t)) == 0);
        CHECK(memcmp(so + na, sb, (size_t)nb * sizeof(int32_t)) == 0);
    }

    free(pa);
    free(na_b);
    free(pb);
    free(nb_b);
    free(po);
    free(no);
    free(sa);
    free(sb);
    free(so);
    free(ua);
    free(ub);
    free(uo);
}

static void test_concat_weights(void)
{
    check_concat_case(4u, 4u, 64u, 1, 1u);
    check_concat_case(3u, 5u, 128u, 1, 2u);
    check_concat_case(7u, 2u, 33u, 1, 3u);
    check_concat_case(5u, 6u, 95u, 0, 4u);
    check_concat_case(1u, 1u, 47u, 1, 5u);

    // 3-way Q+K+V concatenation + validation error cases
    const uint32_t k = 77u, nq = 5u, nk = 3u, nv = 3u;
    const size_t kw = bm_bitnet_k_words(k);
    uint32_t *pq = malloc(nq * kw * 4u), *nqb = malloc(nq * kw * 4u);
    uint32_t *pk = malloc(nk * kw * 4u), *nkb = malloc(nk * kw * 4u);
    uint32_t *pv = malloc(nv * kw * 4u), *nvb = malloc(nv * kw * 4u);
    uint32_t *pqk = malloc((nq + nk) * kw * 4u),
             *nqkb = malloc((nq + nk) * kw * 4u);
    uint32_t *pqkv = malloc((nq + nk + nv) * kw * 4u),
             *nqkvb = malloc((nq + nk + nv) * kw * 4u);
    int32_t *sq = malloc(nq * 4u), *sk = malloc(nk * 4u), *sv = malloc(nv * 4u);
    int32_t *sqk = malloc((nq + nk) * 4u), *sqkv = malloc((nq + nk + nv) * 4u);

    fill_ternary_random(pq, nqb, sq, nq, k, 101u);
    fill_ternary_random(pk, nkb, sk, nk, k, 102u);
    fill_ternary_random(pv, nvb, sv, nv, k, 103u);

    CHECK(bm_transformer_bitnet_concat_weights(nq, nk, k, pq, nqb, sq, pk, nkb,
                                               sk, pqk, nqkb, sqk) == BM_OK);
    CHECK(bm_transformer_bitnet_concat_weights(nq + nk, nv, k, pqk, nqkb, sqk,
                                               pv, nvb, sv, pqkv, nqkvb,
                                               sqkv) == BM_OK);

    int8_t *dq = malloc(nq * k), *dk = malloc(nk * k), *dv = malloc(nv * k),
           *dqkv = malloc((nq + nk + nv) * k);
    CHECK(bm_bitnet_unpack_ternary(nq, k, pq, nqb, (uint32_t)kw, dq, k) ==
          BM_OK);
    CHECK(bm_bitnet_unpack_ternary(nk, k, pk, nkb, (uint32_t)kw, dk, k) ==
          BM_OK);
    CHECK(bm_bitnet_unpack_ternary(nv, k, pv, nvb, (uint32_t)kw, dv, k) ==
          BM_OK);
    CHECK(bm_bitnet_unpack_ternary(nq + nk + nv, k, pqkv, nqkvb, (uint32_t)kw,
                                   dqkv, k) == BM_OK);
    CHECK(memcmp(dqkv, dq, nq * k) == 0);
    CHECK(memcmp(dqkv + nq * k, dk, nk * k) == 0);
    CHECK(memcmp(dqkv + (nq + nk) * k, dv, nv * k) == 0);

    // Invalid args / range / overlap checks
    CHECK(bm_transformer_bitnet_concat_weights(0u, 1u, k, pq, nqb, sq, pk, nkb,
                                               sk, pqk, nqkb,
                                               sqk) == BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_concat_weights(1u, 0u, k, pq, nqb, sq, pk, nkb,
                                               sk, pqk, nqkb,
                                               sqk) == BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_concat_weights(1u, 1u, 0u, pq, nqb, sq, pk, nkb,
                                               sk, pqk, nqkb,
                                               sqk) == BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_concat_weights(1u, 1u, k, NULL, nqb, sq, pk,
                                               nkb, sk, pqk, nqkb,
                                               sqk) == BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_concat_weights(1u, 1u, k, pq, nqb, sq, pk, nkb,
                                               NULL, pqk, nqkb,
                                               sqk) == BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_concat_weights(UINT32_MAX, 1u, k, pq, nqb, sq,
                                               pk, nkb, sk, pqk, nqkb,
                                               sqk) == BM_ERR_RANGE);
    CHECK(bm_transformer_bitnet_concat_weights(1u, 1u, k, pqkv, nqb, sq, pk,
                                               nkb, sk, pqkv, nqkb,
                                               sqk) == BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_concat_weights(1u, 1u, k, pq, nqb, sq, pk, nkb,
                                               sk, pqk, pqk,
                                               sqk) == BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_concat_weights(1u, 1u, k, pq, nqb, sqkv, pk,
                                               nkb, sk, pqk, nqkb,
                                               sqkv) == BM_ERR_ARG);

    free(pq);
    free(nqb);
    free(pk);
    free(nkb);
    free(pv);
    free(nvb);
    free(pqk);
    free(nqkb);
    free(pqkv);
    free(nqkvb);
    free(sq);
    free(sk);
    free(sv);
    free(sqk);
    free(sqkv);
    free(dq);
    free(dk);
    free(dv);
    free(dqkv);
}

static void test_paged_desc_validation(void)
{
    bm_transformer_bitnet_desc ld = {
        .hidden_dim = 256u,
        .intermediate_dim = 512u,
        .heads_q = 4u,
        .heads_kv = 2u,
        .head_dim = 64u,
        .max_seq_len = 256u,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .act_mode = BM_BITNET_A4,
        .has_sub_norm = 1,
    };
    bm_transformer_bitnet_paged_kv_desc pnat = {
        .batch = 4u,
        .seq_q = 1u,
        .max_seq_kv = 128u,
        .block_size = 16u,
        .num_blocks = 32u,
        .max_blocks_per_seq = 8u,
        .kv_format = BM_SDPA_KV_NATIVE,
        .kv_group_size = 0u,
        .kv_has_zeros = 0,
    };
    bm_sdpa_paged_plan plan = {0};
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &pnat, &plan) ==
          BM_OK);
    CHECK(plan.k_cache_bytes == (size_t)32u * 2u * 16u * 64u * 2u);
    CHECK(plan.v_cache_bytes == plan.k_cache_bytes);
    CHECK(plan.k_scale_bytes == 0u && plan.k_zero_bytes == 0u);
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &pnat, NULL) == BM_OK);
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(NULL, &pnat, &plan) ==
          BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, NULL, &plan) ==
          BM_ERR_ARG);

    // Valid I8 and Q4 (sym & affine) plans across ng in {1, 2, 4}
    bm_transformer_bitnet_paged_kv_desc pq = pnat;
    pq.seq_q = 16u;
    pq.block_size = 32u;
    pq.max_blocks_per_seq = 4u;
    pq.kv_format = BM_SDPA_KV_I8;
    pq.kv_group_size = 64u;
    pq.kv_has_zeros = 1;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &pq, &plan) == BM_OK);
    CHECK(plan.num_groups == 1u);
    CHECK(plan.k_scale_bytes == (size_t)32u * 2u * 32u * 1u * 2u);
    CHECK(plan.k_zero_bytes == (size_t)32u * 2u * 32u * 1u);

    pq.kv_format = BM_SDPA_KV_Q4;
    pq.kv_group_size = 32u;
    pq.kv_has_zeros = 1;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &pq, &plan) == BM_OK);
    CHECK(plan.num_groups == 2u);
    CHECK(plan.k_cache_bytes == (size_t)32u * 2u * 32u * 32u);
    CHECK(plan.k_zero_bytes == ((size_t)32u * 2u * 32u * 2u + 1u) / 2u);

    bm_transformer_bitnet_desc ld128 = ld;
    ld128.head_dim = 128u;
    ld128.hidden_dim = 512u;
    ld128.act_mode = BM_BITNET_A8;
    ld128.has_sub_norm = 0;
    pq.kv_group_size = 32u;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld128, &pq, &plan) ==
          BM_OK);
    CHECK(plan.num_groups == 4u);
    pq.kv_group_size = 128u;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld128, &pq, &plan) ==
          BM_OK);
    CHECK(plan.num_groups == 1u);

    // Invalid parameters
    bm_transformer_bitnet_paged_kv_desc bad = pnat;
    bad.batch = 0u;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_ARG);

    bad = pnat;
    bad.seq_q = 0u;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_ARG);

    bad = pnat;
    bad.seq_q = 17u;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_ARG);

    bad = pnat;
    bad.max_seq_kv = 0u;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_ARG);

    bad = pnat;
    bad.max_seq_kv = ld.max_seq_len + 1u;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_ARG);

    bad = pnat;
    bad.block_size = 24u;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_ARG);

    bad = pnat;
    bad.num_blocks = 0u;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_ARG);

    bad = pnat;
    bad.max_blocks_per_seq = 4u; // 4 * 16 = 64 < 128
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_ARG);

    bad = pnat;
    bad.kv_format = (bm_sdpa_kv_format)9;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_ARG);

    bad = pnat;
    bad.kv_group_size = 64u; // forbidden on NATIVE
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_ARG);

    bad = pnat;
    bad.kv_has_zeros = 1; // forbidden on NATIVE
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_ARG);

    bad = pnat;
    bad.kv_has_zeros = 2;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_ARG);

    bad = pq;
    bad.kv_group_size = 128u; // > head_dim (64)
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_ARG);

    bad = pq;
    bad.kv_group_size = 48u;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_ARG);

    // Overflow check
    bad = pnat;
    bad.batch = 0x40000000u;
    bad.seq_q = 8u;
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&ld, &bad, NULL) ==
          BM_ERR_RANGE);
}

// ---------------------------------------------------------------------------
// Independent double-precision CPU reference for BitNet b1.58 layer
// ---------------------------------------------------------------------------

static void ref_quant_f64(const double *v, uint32_t rows, uint32_t dim,
                          bm_bitnet_act_mode mode, int8_t *q_out,
                          double *scale_out)
{
    const double qmax = (mode == BM_BITNET_A4) ? 7.0 : 127.0;
    for (uint32_t r = 0u; r < rows; r++) {
        const double *vr = v + (size_t)r * dim;
        int8_t *qr = q_out + (size_t)r * dim;
        double amax = 0.0;
        for (uint32_t c = 0u; c < dim; c++) {
            double a = fabs(vr[c]);
            if (a > amax) {
                amax = a;
            }
        }
        if (!(amax > 0.0)) {
            scale_out[r] = 0.0;
            memset(qr, 0, dim);
            continue;
        }
        scale_out[r] = amax / qmax;
        double inv_s = qmax / amax;
        for (uint32_t c = 0u; c < dim; c++) {
            double q = rint(vr[c] * inv_s);
            if (q > qmax) {
                q = qmax;
            } else if (q < -qmax) {
                q = -qmax;
            }
            qr[c] = (int8_t)(int)q;
        }
    }
}

static void ref_bitnet_matmul_f64(const int8_t *a_q, const double *row_scales,
                                  uint32_t m, uint32_t n, uint32_t k,
                                  const uint32_t *w_pos, const uint32_t *w_neg,
                                  float w_scale, double *c_out)
{
    const size_t kw = bm_bitnet_k_words(k);
    const size_t full_w = k / 32u;
    const uint32_t rem = k & 31u;
    const uint32_t mask = rem == 0u ? 0xffffffffu : ((1u << rem) - 1u);
    for (uint32_t r = 0u; r < m; r++) {
        const int8_t *ar = a_q + (size_t)r * k;
        double sc = row_scales[r] * (double)w_scale;
        double *cr = c_out + (size_t)r * n;
        for (uint32_t col = 0u; col < n; col++) {
            const uint32_t *wp = w_pos + (size_t)col * kw;
            const uint32_t *wn = w_neg + (size_t)col * kw;
            int64_t acc = 0;
            for (size_t w = 0u; w < full_w; w++) {
                uint32_t pv = wp[w], nv = wn[w];
                const int8_t *ab = ar + w * 32u;
                for (uint32_t b = 0u; b < 32u; b++) {
                    acc += (int64_t)ab[b] *
                           ((int64_t)((pv >> b) & 1u) -
                            (int64_t)((nv >> b) & 1u));
                }
            }
            if (rem != 0u) {
                uint32_t pv = wp[full_w] & mask;
                uint32_t nv = wn[full_w] & mask;
                const int8_t *ab = ar + full_w * 32u;
                for (uint32_t b = 0u; b < rem; b++) {
                    acc += (int64_t)ab[b] *
                           ((int64_t)((pv >> b) & 1u) -
                            (int64_t)((nv >> b) & 1u));
                }
            }
            cr[col] = (double)(int32_t)acc * sc;
        }
    }
}

static void ref_rmsnorm_f64(const double *in, const uint16_t *w, double *out,
                            uint32_t rows, uint32_t dim, float eps)
{
    for (uint32_t r = 0u; r < rows; r++) {
        const double *ir = in + (size_t)r * dim;
        double *orow = out + (size_t)r * dim;
        double ss = 0.0;
        for (uint32_t j = 0u; j < dim; j++) {
            ss += ir[j] * ir[j];
        }
        double inv = 1.0 / sqrt(ss / (double)dim + (double)eps);
        for (uint32_t j = 0u; j < dim; j++) {
            orow[j] = (ir[j] * inv) * (double)f16_to_f32(w[j]);
        }
    }
}

typedef struct host_bn_weights {
    const uint16_t *norm_attn_w;
    const uint16_t *norm_ffn_w;
    const uint16_t *attn_sub_norm_w;
    const uint16_t *ffn_sub_norm_w;
    const uint32_t *qkv_pos;
    const uint32_t *qkv_neg;
    float qkv_scale;
    const uint32_t *o_pos;
    const uint32_t *o_neg;
    float o_scale;
    const uint32_t *gu_pos;
    const uint32_t *gu_neg;
    float gu_scale;
    const uint32_t *dn_pos;
    const uint32_t *dn_neg;
    float dn_scale;
} host_bn_weights;

static void ref_transformer_bitnet_f64(const bm_transformer_bitnet_desc *d,
                                       const host_bn_weights *w,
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
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    const uint32_t seq_kv = pos_offset + seq_q;
    const uint32_t max_q_cols = inter > H ? inter : H;

    double *x = malloc((size_t)seq_q * H * sizeof(double));
    double *h1 = malloc((size_t)seq_q * H * sizeof(double));
    int8_t *aq = malloc((size_t)seq_q * max_q_cols);
    double *sc = malloc((size_t)seq_q * sizeof(double));
    double *qkv = malloc((size_t)seq_q * n_qkv * sizeof(double));
    double *q = malloc((size_t)Hq * seq_q * D * sizeof(double));
    double *attn = calloc((size_t)seq_q * H, sizeof(double));
    double *attn_n = malloc((size_t)seq_q * H * sizeof(double));
    double *o_out = malloc((size_t)seq_q * H * sizeof(double));
    double *res_mid = malloc((size_t)seq_q * H * sizeof(double));
    double *h2 = malloc((size_t)seq_q * H * sizeof(double));
    double *gu = malloc((size_t)seq_q * n_gu * sizeof(double));
    double *ffn = malloc((size_t)seq_q * inter * sizeof(double));
    double *ffn_n = malloc((size_t)seq_q * inter * sizeof(double));
    double *dn_out = malloc((size_t)seq_q * H * sizeof(double));
    double *scores = malloc((size_t)seq_kv * sizeof(double));

    for (size_t i = 0u; i < (size_t)seq_q * H; i++) {
        x[i] = (double)f16_to_f32(x_f16[i]);
    }

    // 1. RMSNorm + Quant
    ref_rmsnorm_f64(x, w->norm_attn_w, h1, seq_q, H, d->eps);
    ref_quant_f64(h1, seq_q, H, d->act_mode, aq, sc);

    // 2. QKV BitNet
    ref_bitnet_matmul_f64(aq, sc, seq_q, n_qkv, H, w->qkv_pos, w->qkv_neg,
                          w->qkv_scale, qkv);

    // 3. RoPE + KV cache update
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
            memcpy(vdst, vsrc, (size_t)D * sizeof(double));
        }
    }

    // 4. Causal GQA SDPA
    const double scale = 1.0 / sqrt((double)D);
    const uint32_t g_ratio = Hq / Hkv;
    for (uint32_t h = 0u; h < Hq; h++) {
        const uint32_t kh = h / g_ratio;
        for (uint32_t qi = 0u; qi < seq_q; qi++) {
            const uint32_t lim =
                (seq_q > 1u) ? (pos_offset + qi + 1u) : seq_kv;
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

    // 5. Optional Attn SubLN + Quant + 6. O BitNet
    if (d->has_sub_norm) {
        ref_rmsnorm_f64(attn, w->attn_sub_norm_w, attn_n, seq_q, H, d->eps);
        ref_quant_f64(attn_n, seq_q, H, d->act_mode, aq, sc);
    } else {
        ref_quant_f64(attn, seq_q, H, d->act_mode, aq, sc);
    }
    ref_bitnet_matmul_f64(aq, sc, seq_q, H, H, w->o_pos, w->o_neg, w->o_scale,
                          o_out);

    // 7. Residual + RMSNorm + Quant + 8. Gate+Up BitNet
    for (size_t i = 0u; i < (size_t)seq_q * H; i++) {
        res_mid[i] = x[i] + o_out[i];
    }
    ref_rmsnorm_f64(res_mid, w->norm_ffn_w, h2, seq_q, H, d->eps);
    ref_quant_f64(h2, seq_q, H, d->act_mode, aq, sc);
    ref_bitnet_matmul_f64(aq, sc, seq_q, n_gu, H, w->gu_pos, w->gu_neg,
                          w->gu_scale, gu);

    // 9. SwiGLU + Optional FFN SubLN + Quant + 10. Down BitNet
    for (uint32_t r = 0u; r < seq_q; r++) {
        for (uint32_t j = 0u; j < inter; j++) {
            double gv = gu[(size_t)r * n_gu + j];
            double uv = gu[(size_t)r * n_gu + inter + j];
            ffn[(size_t)r * inter + j] = (gv / (1.0 + exp(-gv))) * uv;
        }
    }
    if (d->has_sub_norm) {
        ref_rmsnorm_f64(ffn, w->ffn_sub_norm_w, ffn_n, seq_q, inter, d->eps);
        ref_quant_f64(ffn_n, seq_q, inter, d->act_mode, aq, sc);
    } else {
        ref_quant_f64(ffn, seq_q, inter, d->act_mode, aq, sc);
    }
    ref_bitnet_matmul_f64(aq, sc, seq_q, H, inter, w->dn_pos, w->dn_neg,
                          w->dn_scale, dn_out);

    // 11. Final Residual Add
    for (size_t i = 0u; i < (size_t)seq_q * H; i++) {
        out_f64[i] = res_mid[i] + dn_out[i];
    }

    free(x);
    free(h1);
    free(aq);
    free(sc);
    free(qkv);
    free(q);
    free(attn);
    free(attn_n);
    free(o_out);
    free(res_mid);
    free(h2);
    free(gu);
    free(ffn);
    free(ffn_n);
    free(dn_out);
    free(scores);
}

// ---------------------------------------------------------------------------
// Hardware test fixtures & helpers
// ---------------------------------------------------------------------------

@interface BMBitNetTestBundle : NSObject
@property(nonatomic, assign) bm_transformer_bitnet_desc desc;
@property(nonatomic, strong) id<MTLBuffer> normAttnW;
@property(nonatomic, strong) id<MTLBuffer> normFfnW;
@property(nonatomic, strong) id<MTLBuffer> attnSubW;
@property(nonatomic, strong) id<MTLBuffer> ffnSubW;
@property(nonatomic, strong) id<MTLBuffer> qkvPos;
@property(nonatomic, strong) id<MTLBuffer> qkvNeg;
@property(nonatomic, strong) id<MTLBuffer> oPos;
@property(nonatomic, strong) id<MTLBuffer> oNeg;
@property(nonatomic, strong) id<MTLBuffer> guPos;
@property(nonatomic, strong) id<MTLBuffer> guNeg;
@property(nonatomic, strong) id<MTLBuffer> dnPos;
@property(nonatomic, strong) id<MTLBuffer> dnNeg;
@property(nonatomic, assign) int32_t *qkvWsum;
@property(nonatomic, assign) int32_t *oWsum;
@property(nonatomic, assign) int32_t *guWsum;
@property(nonatomic, assign) int32_t *dnWsum;
@property(nonatomic, assign) float qkvScale;
@property(nonatomic, assign) float oScale;
@property(nonatomic, assign) float guScale;
@property(nonatomic, assign) float dnScale;
@end

@implementation BMBitNetTestBundle
- (void)dealloc
{
    free(_qkvWsum);
    free(_oWsum);
    free(_guWsum);
    free(_dnWsum);
}
@end

static BMBitNetTestBundle *make_bundle(id<MTLDevice> dev,
                                       const bm_transformer_bitnet_desc *d,
                                       uint32_t seed)
{
    const uint32_t H = d->hidden_dim;
    const uint32_t inter = d->intermediate_dim;
    const uint32_t n_qkv = H + 2u * d->heads_kv * d->head_dim;
    const uint32_t n_gu = 2u * inter;
    const size_t kw_h = bm_bitnet_k_words(H);
    const size_t kw_i = bm_bitnet_k_words(inter);

    BMBitNetTestBundle *b = [BMBitNetTestBundle new];
    b.desc = *d;
    b.normAttnW = [dev newBufferWithLength:(size_t)H * 2u
                                   options:MTLResourceStorageModeShared];
    b.normFfnW = [dev newBufferWithLength:(size_t)H * 2u
                                  options:MTLResourceStorageModeShared];
    fill_f16_range(b.normAttnW.contents, H, seed + 1u, 0.75f, 1.25f);
    fill_f16_range(b.normFfnW.contents, H, seed + 2u, 0.75f, 1.25f);

    if (d->has_sub_norm) {
        b.attnSubW = [dev newBufferWithLength:(size_t)H * 2u
                                      options:MTLResourceStorageModeShared];
        b.ffnSubW = [dev newBufferWithLength:(size_t)inter * 2u
                                     options:MTLResourceStorageModeShared];
        fill_f16_range(b.attnSubW.contents, H, seed + 3u, 0.75f, 1.25f);
        fill_f16_range(b.ffnSubW.contents, inter, seed + 4u, 0.75f, 1.25f);
    }

    b.qkvPos = [dev newBufferWithLength:(size_t)n_qkv * kw_h * 4u
                                options:MTLResourceStorageModeShared];
    b.qkvNeg = [dev newBufferWithLength:(size_t)n_qkv * kw_h * 4u
                                options:MTLResourceStorageModeShared];
    b.oPos = [dev newBufferWithLength:(size_t)H * kw_h * 4u
                              options:MTLResourceStorageModeShared];
    b.oNeg = [dev newBufferWithLength:(size_t)H * kw_h * 4u
                              options:MTLResourceStorageModeShared];
    b.guPos = [dev newBufferWithLength:(size_t)n_gu * kw_h * 4u
                               options:MTLResourceStorageModeShared];
    b.guNeg = [dev newBufferWithLength:(size_t)n_gu * kw_h * 4u
                               options:MTLResourceStorageModeShared];
    b.dnPos = [dev newBufferWithLength:(size_t)H * kw_i * 4u
                               options:MTLResourceStorageModeShared];
    b.dnNeg = [dev newBufferWithLength:(size_t)H * kw_i * 4u
                               options:MTLResourceStorageModeShared];

    b.qkvWsum = malloc((size_t)n_qkv * sizeof(int32_t));
    b.oWsum = malloc((size_t)H * sizeof(int32_t));
    b.guWsum = malloc((size_t)n_gu * sizeof(int32_t));
    b.dnWsum = malloc((size_t)H * sizeof(int32_t));

    fill_ternary_random(b.qkvPos.contents, b.qkvNeg.contents, b.qkvWsum, n_qkv,
                        H, seed + 10u);
    fill_ternary_random(b.oPos.contents, b.oNeg.contents, b.oWsum, H, H,
                        seed + 20u);
    fill_ternary_random(b.guPos.contents, b.guNeg.contents, b.guWsum, n_gu, H,
                        seed + 30u);
    fill_ternary_random(b.dnPos.contents, b.dnNeg.contents, b.dnWsum, H, inter,
                        seed + 40u);

    // Realistic BitNet b1.58 scales keeping activations O(1) across stages.
    b.qkvScale = 0.35f / sqrtf((float)H);
    b.oScale = 0.35f / sqrtf((float)H);
    b.guScale = 0.35f / sqrtf((float)H);
    b.dnScale = 0.30f / sqrtf((float)inter);
    return b;
}

static bm_transformer_bitnet_weights bundle_weights(BMBitNetTestBundle *b,
                                                    int include_wsum)
{
    bm_transformer_bitnet_weights w = {
        .norm_attn_w = (__bridge void *)b.normAttnW,
        .norm_ffn_w = (__bridge void *)b.normFfnW,
        .attn_sub_norm_w = (__bridge void *)b.attnSubW,
        .ffn_sub_norm_w = (__bridge void *)b.ffnSubW,
        .qkv_pos = (__bridge void *)b.qkvPos,
        .qkv_neg = (__bridge void *)b.qkvNeg,
        .qkv_wsum = include_wsum ? b.qkvWsum : NULL,
        .qkv_scale = b.qkvScale,
        .o_pos = (__bridge void *)b.oPos,
        .o_neg = (__bridge void *)b.oNeg,
        .o_wsum = include_wsum ? b.oWsum : NULL,
        .o_scale = b.oScale,
        .gate_up_pos = (__bridge void *)b.guPos,
        .gate_up_neg = (__bridge void *)b.guNeg,
        .gate_up_wsum = include_wsum ? b.guWsum : NULL,
        .gate_up_scale = b.guScale,
        .down_pos = (__bridge void *)b.dnPos,
        .down_neg = (__bridge void *)b.dnNeg,
        .down_wsum = include_wsum ? b.dnWsum : NULL,
        .down_scale = b.dnScale,
    };
    return w;
}

static host_bn_weights bundle_host_weights(BMBitNetTestBundle *b)
{
    host_bn_weights hw = {
        .norm_attn_w = (const uint16_t *)b.normAttnW.contents,
        .norm_ffn_w = (const uint16_t *)b.normFfnW.contents,
        .attn_sub_norm_w =
            b.attnSubW ? (const uint16_t *)b.attnSubW.contents : NULL,
        .ffn_sub_norm_w =
            b.ffnSubW ? (const uint16_t *)b.ffnSubW.contents : NULL,
        .qkv_pos = (const uint32_t *)b.qkvPos.contents,
        .qkv_neg = (const uint32_t *)b.qkvNeg.contents,
        .qkv_scale = b.qkvScale,
        .o_pos = (const uint32_t *)b.oPos.contents,
        .o_neg = (const uint32_t *)b.oNeg.contents,
        .o_scale = b.oScale,
        .gu_pos = (const uint32_t *)b.guPos.contents,
        .gu_neg = (const uint32_t *)b.guNeg.contents,
        .gu_scale = b.guScale,
        .dn_pos = (const uint32_t *)b.dnPos.contents,
        .dn_neg = (const uint32_t *)b.dnNeg.contents,
        .dn_scale = b.dnScale,
    };
    return hw;
}

static void check_f16_vs_f64_mae(const uint16_t *got, const double *ref,
                                 size_t n, double atol, double rtol,
                                 double mae_tol, const char *label)
{
    double max_err = 0.0;
    double sum_err = 0.0;
    uint64_t bad = 0u;
    for (size_t i = 0u; i < n; i++) {
        float gv = f16_to_f32(got[i]);
        double err = fabs((double)gv - ref[i]);
        double tol = atol + rtol * fabs(ref[i]);
        if (!isfinite(gv) || err > tol) {
            bad++;
        }
        if (isfinite(err)) {
            sum_err += err;
            if (err > max_err) {
                max_err = err;
            }
        }
    }
    double mae = n > 0u ? (sum_err / (double)n) : 0.0;
    if (bad > 0u || mae > mae_tol) {
        fprintf(stderr,
                "MISMATCH %s: bad=%llu/%zu max_err=%.3e mae=%.3e (mae_tol=%.3e)\n",
                label, (unsigned long long)bad, n, max_err, mae, mae_tol);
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
    CHECK(mae <= mae_tol);
}

static void check_f16_vs_f16_mae(const uint16_t *a, const uint16_t *b, size_t n,
                                 double atol, double rtol, double mae_tol,
                                 const char *label)
{
    double max_err = 0.0;
    double sum_err = 0.0;
    uint64_t bad = 0u;
    for (size_t i = 0u; i < n; i++) {
        float av = f16_to_f32(a[i]);
        float bv = f16_to_f32(b[i]);
        double err = fabs((double)av - (double)bv);
        double tol = atol + rtol * fabs((double)bv);
        if (!isfinite(av) || !isfinite(bv) || err > tol) {
            bad++;
        }
        if (isfinite(err)) {
            sum_err += err;
            if (err > max_err) {
                max_err = err;
            }
        }
    }
    double mae = n > 0u ? (sum_err / (double)n) : 0.0;
    if (bad > 0u || mae > mae_tol) {
        fprintf(stderr,
                "MISMATCH %s: bad=%llu/%zu max_err=%.3e mae=%.3e (mae_tol=%.3e)\n",
                label, (unsigned long long)bad, n, max_err, mae, mae_tol);
        int shown = 0;
        for (size_t i = 0u; i < n && shown < 5; i++) {
            float av = f16_to_f32(a[i]);
            float bv = f16_to_f32(b[i]);
            double err = fabs((double)av - (double)bv);
            double tol = atol + rtol * fabs((double)bv);
            if (!isfinite(av) || !isfinite(bv) || err > tol) {
                fprintf(stderr, "  [%zu] a=%.6g b=%.6g err=%.3e tol=%.3e\n", i,
                        (double)av, (double)bv, err, tol);
                shown++;
            }
        }
    }
    CHECK(bad == 0u);
    CHECK(mae <= mae_tol);
}

static void check_f16_vs_f16(const uint16_t *a, const uint16_t *b, size_t n,
                             double atol, double rtol, const char *label)
{
    check_f16_vs_f16_mae(a, b, n, atol, rtol, atol, label);
}

// ---------------------------------------------------------------------------
// Hardware Test 1: Tie-free exact-quantization + all-zero row edge cases
// ---------------------------------------------------------------------------

static void test_tiefree_and_zero_rows(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    for (int m_idx = 0; m_idx < 2; m_idx++) {
        bm_bitnet_act_mode am = (m_idx == 0) ? BM_BITNET_A8 : BM_BITNET_A4;
        for (int sub = 0; sub < 2; sub++) {
            bm_transformer_bitnet_desc desc = {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .max_seq_len = 16u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = am,
                .has_sub_norm = sub,
            };
            BMBitNetTestBundle *b =
                make_bundle(dev, &desc, 0x0900u + (uint32_t)(m_idx * 4 + sub));
            // Use exact constant norm weights (1.0) and binary-exact x in
            // {-1.0, 0.0, +1.0} so stage-1 RMSNorm stays far from .5 ties!
            for (uint32_t j = 0u; j < desc.hidden_dim; j++) {
                ((uint16_t *)b.normAttnW.contents)[j] = f32_to_f16(1.0f);
                ((uint16_t *)b.normFfnW.contents)[j] = f32_to_f16(1.0f);
                if (sub) {
                    ((uint16_t *)b.attnSubW.contents)[j] = f32_to_f16(1.0f);
                }
            }
            if (sub) {
                for (uint32_t j = 0u; j < desc.intermediate_dim; j++) {
                    ((uint16_t *)b.ffnSubW.contents)[j] = f32_to_f16(1.0f);
                }
            }

            bm_transformer_bitnet *layer = NULL;
            CHECK(bm_transformer_bitnet_create((__bridge void *)dev,
                                               (__bridge void *)q, &desc,
                                               &layer, NULL, 0u) == BM_OK);
            if (layer == NULL) {
                continue;
            }
            bm_transformer_bitnet_weights bw = bundle_weights(b, 1);
            host_bn_weights hw = bundle_host_weights(b);

            const uint32_t M = 4u, pos = 4u;
            const size_t x_elems = (size_t)M * desc.hidden_dim;
            const size_t kv_elems =
                (size_t)desc.heads_kv * desc.max_seq_len * desc.head_dim;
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

            // Row 0 = all zeros (tests amax == 0 -> scale = 0, no NaNs!);
            // Rows 1..3 = exact {-1, 0, +1} values well away from .5 ties.
            memset(xb.contents, 0, x_elems * 2u);
            uint16_t *xp = xb.contents;
            uint32_t rng = 0x12345u + (uint32_t)m_idx;
            for (uint32_t r = 1u; r < M; r++) {
                for (uint32_t j = 0u; j < desc.hidden_dim; j++) {
                    int v = (int)(next_u32(&rng) % 3u) - 1;
                    xp[(size_t)r * desc.hidden_dim + j] = f32_to_f16((float)v);
                }
            }
            memset(kg.contents, 0, kv_elems * 2u);
            memset(vg.contents, 0, kv_elems * 2u);
            memcpy(kh.contents, kg.contents, kv_elems * 2u);
            memcpy(vh.contents, vg.contents, kv_elems * 2u);

            // seq_q == 0 must return BM_OK and set gpu_ns = 0.0 without
            // mutating cache.
            double g0 = 123.0;
            CHECK(bm_transformer_bitnet_run(
                      layer, &bw, (__bridge void *)xb, (__bridge void *)kg,
                      (__bridge void *)vg, (__bridge void *)og, 0u, pos,
                      BM_TRANSFORMER_GPU, &g0) == BM_OK);
            CHECK(g0 == 0.0);
            CHECK(bm_transformer_bitnet_run(
                      layer, &bw, (__bridge void *)xb, (__bridge void *)kh,
                      (__bridge void *)vh, (__bridge void *)oh, 0u, pos,
                      BM_TRANSFORMER_HETERO, &g0) == BM_OK);
            CHECK(g0 == 0.0);
            // pos_offset + seq_q > max_seq_len must return BM_ERR_RANGE.
            CHECK(bm_transformer_bitnet_prepare(layer, 10u, 10u,
                                                BM_TRANSFORMER_GPU, NULL,
                                                0u) == BM_ERR_RANGE);
            CHECK(bm_transformer_bitnet_run(
                      layer, &bw, (__bridge void *)xb, (__bridge void *)kg,
                      (__bridge void *)vg, (__bridge void *)og, 10u, 10u,
                      BM_TRANSFORMER_GPU, NULL) == BM_ERR_RANGE);

            double *kr = calloc(kv_elems, sizeof(double));
            double *vr = calloc(kv_elems, sizeof(double));
            double *oref = calloc(x_elems, sizeof(double));
            ref_transformer_bitnet_f64(&desc, &hw, xb.contents, kr, vr, oref, M,
                                       pos);

            CHECK(bm_transformer_bitnet_run(
                      layer, &bw, (__bridge void *)xb, (__bridge void *)kg,
                      (__bridge void *)vg, (__bridge void *)og, M, pos,
                      BM_TRANSFORMER_GPU, NULL) == BM_OK);
            CHECK(bm_transformer_bitnet_run(
                      layer, &bw, (__bridge void *)xb, (__bridge void *)kh,
                      (__bridge void *)vh, (__bridge void *)oh, M, pos,
                      BM_TRANSFORMER_HETERO, NULL) == BM_OK);

            // Row 0 must be identically 0.0 (no NaN/Inf from amax == 0)!
            for (uint32_t j = 0u; j < desc.hidden_dim; j++) {
                CHECK(f16_to_f32(((const uint16_t *)og.contents)[j]) == 0.0f);
                CHECK(f16_to_f32(((const uint16_t *)oh.contents)[j]) == 0.0f);
            }
            // Stage 1->3 (K, V) is tie-free: enforce ultra-tight parity!
            check_f16_vs_f64_mae(kg.contents, kr, kv_elems, 1e-3, 1e-3, 2e-4,
                                 "tiefree k_cache gpu vs ref");
            check_f16_vs_f64_mae(vg.contents, vr, kv_elems, 1e-3, 1e-3, 2e-4,
                                 "tiefree v_cache gpu vs ref");
            check_f16_vs_f16_mae(kh.contents, kg.contents, kv_elems, 5e-4, 5e-4,
                                 1e-4, "tiefree k_cache hetero vs gpu");
            check_f16_vs_f16_mae(vh.contents, vg.contents, kv_elems, 5e-4, 5e-4,
                                 1e-4, "tiefree v_cache hetero vs gpu");
            // Full 11-stage output crosses 4 cascaded rint() quantizers after
            // FP16 SDPA: enforce both tight MAE and bounded max_err.
            const double tol = (am == BM_BITNET_A8) ? 3.0e-2 : 3.0e-1;
            const double mae_tol = (am == BM_BITNET_A8) ? 3.0e-3 : 3.5e-2;
            check_f16_vs_f64_mae(og.contents, oref, x_elems, tol, tol, mae_tol,
                                 "tiefree gpu vs ref");
            check_f16_vs_f64_mae(oh.contents, oref, x_elems, tol, tol, mae_tol,
                                 "tiefree hetero vs ref");
            check_f16_vs_f16_mae(oh.contents, og.contents, x_elems, tol, tol,
                                 mae_tol, "tiefree hetero vs gpu");

            free(kr);
            free(vr);
            free(oref);
            bm_transformer_bitnet_free(layer);
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware Test 2: Full configuration matrix vs double-precision reference
// ---------------------------------------------------------------------------

static void test_matrix_configs(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    struct {
        uint32_t hq, hkv, d, inter, max_seq, seq_q, pos;
        bm_rope_layout layout;
        bm_bitnet_act_mode act_mode;
        int has_sub_norm;
        int inplace;
    } cases[] = {
        // 0: A8, no SubLN, D=64, GQA=4, half-split, seq_q=1 active view
        {4u, 1u, 64u, 256u, 32u, 1u, 15u, BM_ROPE_HALF_SPLIT, BM_BITNET_A8, 0,
         0},
        // 1: A8, SubLN, D=64, GQA=2, interleaved, seq_q=3 active view
        {4u, 2u, 64u, 384u, 32u, 3u, 10u, BM_ROPE_INTERLEAVED, BM_BITNET_A8, 1,
         0},
        // 2: A8, no SubLN, D=128, MHA, half-split, seq_q=7 full cache
        {2u, 2u, 128u, 512u, 16u, 7u, 9u, BM_ROPE_HALF_SPLIT, BM_BITNET_A8, 0,
         0},
        // 3: A8, SubLN, D=128, GQA=4, interleaved, seq_q=17, in-place out==x
        {4u, 1u, 128u, 512u, 64u, 17u, 20u, BM_ROPE_INTERLEAVED, BM_BITNET_A8,
         1, 1},
        // 4: A8, ragged inter=513 (tests scalar stream tail), seq_q=13
        {4u, 2u, 64u, 513u, 32u, 13u, 0u, BM_ROPE_HALF_SPLIT, BM_BITNET_A8, 1,
         0},
        // 5: A4, no SubLN, D=64, GQA=4, half-split, seq_q=1 full cache
        {4u, 1u, 64u, 256u, 32u, 1u, 31u, BM_ROPE_HALF_SPLIT, BM_BITNET_A4, 0,
         0},
        // 6: A4, SubLN, D=128, GQA=2, half-split, seq_q=5 active view
        {4u, 2u, 128u, 512u, 32u, 5u, 12u, BM_ROPE_HALF_SPLIT, BM_BITNET_A4, 1,
         0},
        // 7: A4, SubLN, D=128, GQA=4, interleaved, seq_q=17, in-place out==x
        {4u, 1u, 128u, 512u, 64u, 17u, 10u, BM_ROPE_INTERLEAVED, BM_BITNET_A4,
         1, 1},
        // 8: A4, no SubLN, D=64, GQA=2, seq_q=65 full prefill
        {4u, 2u, 64u, 256u, 65u, 65u, 0u, BM_ROPE_HALF_SPLIT, BM_BITNET_A4, 0,
         0},
        // 9: A8, SubLN, large inter=10240 (>8192, exercises 2vec swiglu_quant!)
        {4u, 2u, 64u, 10240u, 16u, 4u, 4u, BM_ROPE_HALF_SPLIT, BM_BITNET_A8, 1,
         0},
    };

    for (size_t ci = 0u; ci < sizeof cases / sizeof cases[0]; ci++) {
        bm_transformer_bitnet_desc desc = {
            .hidden_dim = cases[ci].hq * cases[ci].d,
            .intermediate_dim = cases[ci].inter,
            .heads_q = cases[ci].hq,
            .heads_kv = cases[ci].hkv,
            .head_dim = cases[ci].d,
            .max_seq_len = cases[ci].max_seq,
            .eps = 1e-5f,
            .rope_theta = 500000.0f,
            .rope_layout = cases[ci].layout,
            .act_mode = cases[ci].act_mode,
            .has_sub_norm = cases[ci].has_sub_norm,
        };
        BMBitNetTestBundle *b =
            make_bundle(dev, &desc, 0x1000u + (uint32_t)ci * 97u);
        bm_transformer_bitnet *layer = NULL;
        char msg[256] = "";
        CHECK(bm_transformer_bitnet_create((__bridge void *)dev,
                                           (__bridge void *)q, &desc, &layer,
                                           msg, sizeof msg) == BM_OK);
        if (layer == NULL) {
            continue;
        }
        CHECK(bm_transformer_bitnet_prepare(layer, cases[ci].seq_q,
                                            cases[ci].pos, BM_TRANSFORMER_GPU,
                                            msg, sizeof msg) == BM_OK);

        const size_t x_elems = (size_t)cases[ci].seq_q * desc.hidden_dim;
        const size_t kv_elems =
            (size_t)desc.heads_kv * desc.max_seq_len * desc.head_dim;
        id<MTLBuffer> xb = [dev
            newBufferWithLength:x_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob =
            cases[ci].inplace
                ? xb
                : [dev newBufferWithLength:x_elems * 2u
                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> kc = [dev
            newBufferWithLength:kv_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> vc = [dev
            newBufferWithLength:kv_elems * 2u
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

        host_bn_weights hw = bundle_host_weights(b);
        ref_transformer_bitnet_f64(&desc, &hw, x_copy, k_ref, v_ref, o_ref,
                                   cases[ci].seq_q, cases[ci].pos);

        bm_transformer_bitnet_weights bw = bundle_weights(b, 1);
        double gns = 0.0;
        CHECK(bm_transformer_bitnet_run(
                  layer, &bw, (__bridge void *)xb, (__bridge void *)kc,
                  (__bridge void *)vc, (__bridge void *)ob, cases[ci].seq_q,
                  cases[ci].pos, BM_TRANSFORMER_GPU, &gns) == BM_OK);
        CHECK(gns > 0.0);

        // Stage 1->3 has only 1 quantization site (tight KV tol); full layer
        // passes 4 quantization sites (A4 has 1/7 discontinuous step flips when
        // FP16 SDPA rounding crosses a half-integer tie). Enforce tight MAE!
        const double out_tol =
            (desc.act_mode == BM_BITNET_A8) ? 3.5e-2 : 3.0e-1;
        const double out_mae =
            (desc.act_mode == BM_BITNET_A8) ? 4.0e-3 : 3.5e-2;
        const double kv_tol = (desc.act_mode == BM_BITNET_A8) ? 5e-3 : 4e-2;
        const double kv_mae = (desc.act_mode == BM_BITNET_A8) ? 1e-3 : 5e-3;
        char lbl[96];
        snprintf(lbl, sizeof lbl, "matrix[%zu] out", ci);
        check_f16_vs_f64_mae(ob.contents, o_ref, x_elems, out_tol, out_tol,
                             out_mae, lbl);
        snprintf(lbl, sizeof lbl, "matrix[%zu] k_cache", ci);
        check_f16_vs_f64_mae(kc.contents, k_ref, kv_elems, kv_tol, kv_tol,
                             kv_mae, lbl);
        snprintf(lbl, sizeof lbl, "matrix[%zu] v_cache", ci);
        check_f16_vs_f64_mae(vc.contents, v_ref, kv_elems, kv_tol, kv_tol,
                             kv_mae, lbl);

        free(x_copy);
        free(k_ref);
        free(v_ref);
        free(o_ref);
        bm_transformer_bitnet_free(layer);
    }
}

// ---------------------------------------------------------------------------
// Hardware Test 3: Multi-step autoregressive equivalence (A8 & A4)
// ---------------------------------------------------------------------------

static void test_autoregressive_equivalence(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    for (int m_idx = 0; m_idx < 2; m_idx++) {
        bm_transformer_bitnet_desc desc = {
            .hidden_dim = 512u,
            .intermediate_dim = 1024u,
            .heads_q = 4u,
            .heads_kv = 2u,
            .head_dim = 128u,
            .max_seq_len = 32u,
            .eps = 1e-5f,
            .rope_theta = 500000.0f,
            .rope_layout = BM_ROPE_HALF_SPLIT,
            .act_mode = (m_idx == 0) ? BM_BITNET_A8 : BM_BITNET_A4,
            .has_sub_norm = m_idx,
        };
        BMBitNetTestBundle *b =
            make_bundle(dev, &desc, 0x5500u + (uint32_t)m_idx * 37u);
        bm_transformer_bitnet_weights bw = bundle_weights(b, 1);
        bm_transformer_bitnet *layer = NULL;
        CHECK(bm_transformer_bitnet_create((__bridge void *)dev,
                                           (__bridge void *)q, &desc, &layer,
                                           NULL, 0u) == BM_OK);
        if (layer == NULL) {
            continue;
        }

        const uint32_t total_toks = 16u;
        const size_t x_elems = (size_t)total_toks * desc.hidden_dim;
        const size_t kv_elems =
            (size_t)desc.heads_kv * desc.max_seq_len * desc.head_dim;

        id<MTLBuffer> x_all = [dev
            newBufferWithLength:x_elems * 2u
                        options:MTLResourceStorageModeShared];
        fill_f16_range(x_all.contents, x_elems, 0x5510u + (uint32_t)m_idx,
                       -1.0f, 1.0f);

        // 1. Full 16-token causal prefill
        id<MTLBuffer> out_full = [dev
            newBufferWithLength:x_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> k_full = [dev
            newBufferWithLength:kv_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> v_full = [dev
            newBufferWithLength:kv_elems * 2u
                        options:MTLResourceStorageModeShared];
        memset(k_full.contents, 0, kv_elems * 2u);
        memset(v_full.contents, 0, kv_elems * 2u);
        CHECK(bm_transformer_bitnet_run(
                  layer, &bw, (__bridge void *)x_all, (__bridge void *)k_full,
                  (__bridge void *)v_full, (__bridge void *)out_full,
                  total_toks, 0u, BM_TRANSFORMER_GPU, NULL) == BM_OK);

        // 2. 10-token prefill + 6 single-token decode steps
        id<MTLBuffer> k_dec = [dev
            newBufferWithLength:kv_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> v_dec = [dev
            newBufferWithLength:kv_elems * 2u
                        options:MTLResourceStorageModeShared];
        memset(k_dec.contents, 0, kv_elems * 2u);
        memset(v_dec.contents, 0, kv_elems * 2u);
        id<MTLBuffer> x_pre = [dev
            newBufferWithLength:(size_t)10u * desc.hidden_dim * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> o_pre = [dev
            newBufferWithLength:(size_t)10u * desc.hidden_dim * 2u
                        options:MTLResourceStorageModeShared];
        memcpy(x_pre.contents, x_all.contents,
               (size_t)10u * desc.hidden_dim * 2u);
        CHECK(bm_transformer_bitnet_run(
                  layer, &bw, (__bridge void *)x_pre, (__bridge void *)k_dec,
                  (__bridge void *)v_dec, (__bridge void *)o_pre, 10u, 0u,
                  BM_TRANSFORMER_GPU, NULL) == BM_OK);

        uint16_t *out_step = calloc(x_elems, 2u);
        memcpy(out_step, o_pre.contents, (size_t)10u * desc.hidden_dim * 2u);
        id<MTLBuffer> x1 = [dev
            newBufferWithLength:(size_t)desc.hidden_dim * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> o1 = [dev
            newBufferWithLength:(size_t)desc.hidden_dim * 2u
                        options:MTLResourceStorageModeShared];
        for (uint32_t pos = 10u; pos < total_toks; pos++) {
            memcpy(x1.contents,
                   (const uint16_t *)x_all.contents +
                       (size_t)pos * desc.hidden_dim,
                   (size_t)desc.hidden_dim * 2u);
            CHECK(bm_transformer_bitnet_run(
                      layer, &bw, (__bridge void *)x1, (__bridge void *)k_dec,
                      (__bridge void *)v_dec, (__bridge void *)o1, 1u, pos,
                      BM_TRANSFORMER_GPU, NULL) == BM_OK);
            memcpy(out_step + (size_t)pos * desc.hidden_dim, o1.contents,
                   (size_t)desc.hidden_dim * 2u);
        }

        const double out_tol = (m_idx == 0) ? 1.2e-2 : 8e-2;
        const double kv_tol = (m_idx == 0) ? 2e-3 : 2e-3;
        // K and V are exact bit-for-bit identical in int32 dot (same per-token
        // RMSNorm+Quant!), so KV parity is ultra-tight!
        check_f16_vs_f16(out_step, out_full.contents, x_elems, out_tol, out_tol,
                         "autoreg 1-by-1 vs full out");
        check_f16_vs_f16(k_dec.contents, k_full.contents, kv_elems, kv_tol,
                         kv_tol, "autoreg 1-by-1 vs full k_cache");
        check_f16_vs_f16(v_dec.contents, v_full.contents, kv_elems, kv_tol,
                         kv_tol, "autoreg 1-by-1 vs full v_cache");

        // 3. 10-token prefill + 6-token chunked prefill
        id<MTLBuffer> k_chk = [dev
            newBufferWithLength:kv_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> v_chk = [dev
            newBufferWithLength:kv_elems * 2u
                        options:MTLResourceStorageModeShared];
        memset(k_chk.contents, 0, kv_elems * 2u);
        memset(v_chk.contents, 0, kv_elems * 2u);
        CHECK(bm_transformer_bitnet_run(
                  layer, &bw, (__bridge void *)x_pre, (__bridge void *)k_chk,
                  (__bridge void *)v_chk, (__bridge void *)o_pre, 10u, 0u,
                  BM_TRANSFORMER_GPU, NULL) == BM_OK);
        id<MTLBuffer> x6 = [dev
            newBufferWithLength:(size_t)6u * desc.hidden_dim * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> o6 = [dev
            newBufferWithLength:(size_t)6u * desc.hidden_dim * 2u
                        options:MTLResourceStorageModeShared];
        memcpy(x6.contents,
               (const uint16_t *)x_all.contents + (size_t)10u * desc.hidden_dim,
               (size_t)6u * desc.hidden_dim * 2u);
        CHECK(bm_transformer_bitnet_run(
                  layer, &bw, (__bridge void *)x6, (__bridge void *)k_chk,
                  (__bridge void *)v_chk, (__bridge void *)o6, 6u, 10u,
                  BM_TRANSFORMER_GPU, NULL) == BM_OK);
        memcpy(out_step, o_pre.contents, (size_t)10u * desc.hidden_dim * 2u);
        memcpy(out_step + (size_t)10u * desc.hidden_dim, o6.contents,
               (size_t)6u * desc.hidden_dim * 2u);
        check_f16_vs_f16(out_step, out_full.contents, x_elems, out_tol, out_tol,
                         "autoreg chunked vs full out");
        check_f16_vs_f16(k_chk.contents, k_full.contents, kv_elems, kv_tol,
                         kv_tol, "autoreg chunked vs full k_cache");
        check_f16_vs_f16(v_chk.contents, v_full.contents, kv_elems, kv_tol,
                         kv_tol, "autoreg chunked vs full v_cache");

        free(out_step);
        bm_transformer_bitnet_free(layer);
    }
}

// ---------------------------------------------------------------------------
// Hardware Test 4: GPU vs Whole-Machine Hetero parity (A8 & A4, SubLN 0/1)
// ---------------------------------------------------------------------------

static void test_gpu_vs_hetero_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const uint32_t ms[] = {1u, 8u, 33u, 128u};
    for (int am_i = 0; am_i < 2; am_i++) {
        bm_bitnet_act_mode am = (am_i == 0) ? BM_BITNET_A8 : BM_BITNET_A4;
        if ((am == BM_BITNET_A4 && !bm_sme_bi32_present()) ||
            (am == BM_BITNET_A8 && !bm_sme_i8_present())) {
            continue;
        }
        for (int sub = 0; sub < 2; sub++) {
            // inter=2048 ensures M=128 hits GPU swiglu_quant (128*2048=262144),
            // while M=1, 8, 33 exercise CPU NEON swiglu_quant & M=1,8 exercise
            // 10-core CPU NEON GQA decode SDPA!
            bm_transformer_bitnet_desc desc = {
                .hidden_dim = 512u,
                .intermediate_dim = 2048u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 128u,
                .max_seq_len = 512u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout =
                    sub ? BM_ROPE_HALF_SPLIT : BM_ROPE_INTERLEAVED,
                .act_mode = am,
                .has_sub_norm = sub,
            };
            BMBitNetTestBundle *b = make_bundle(
                dev, &desc, 0x6600u + (uint32_t)(am_i * 100 + sub * 31));
            // Also test NULL w_sum auto-computation when sub == 0!
            bm_transformer_bitnet_weights bw = bundle_weights(b, sub);
            bm_transformer_bitnet *layer = NULL;
            CHECK(bm_transformer_bitnet_create((__bridge void *)dev,
                                               (__bridge void *)q, &desc,
                                               &layer, NULL, 0u) == BM_OK);
            if (layer == NULL) {
                continue;
            }
            const size_t kv_elems =
                (size_t)desc.heads_kv * desc.max_seq_len * desc.head_dim;

            for (size_t mi = 0u; mi < sizeof ms / sizeof ms[0]; mi++) {
                const uint32_t M = ms[mi];
                // pos = 351 for M=1 tests split-KV CPU NEON SDPA (seq_kv=352>=320)!
                const uint32_t pos = (M == 1u) ? 351u : 12u;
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
                fill_f16_range(xb.contents, x_elems,
                               0x6700u + M + (uint32_t)(am_i * 10 + sub), -1.0f,
                               1.0f);
                fill_f16_range(kg.contents, kv_elems, 0x6800u + M, -0.5f, 0.5f);
                fill_f16_range(vg.contents, kv_elems, 0x6900u + M, -0.5f, 0.5f);
                memcpy(kh.contents, kg.contents, kv_elems * 2u);
                memcpy(vh.contents, vg.contents, kv_elems * 2u);

                CHECK(bm_transformer_bitnet_prepare(
                          layer, M, pos, BM_TRANSFORMER_HETERO, NULL, 0u) ==
                      BM_OK);
                double g_ns = 0.0, h_ns = -1.0;
                CHECK(bm_transformer_bitnet_run(
                          layer, &bw, (__bridge void *)xb, (__bridge void *)kg,
                          (__bridge void *)vg, (__bridge void *)og, M, pos,
                          BM_TRANSFORMER_GPU, &g_ns) == BM_OK);
                CHECK(bm_transformer_bitnet_run(
                          layer, &bw, (__bridge void *)xb, (__bridge void *)kh,
                          (__bridge void *)vh, (__bridge void *)oh, M, pos,
                          BM_TRANSFORMER_HETERO, &h_ns) == BM_OK);
                CHECK(g_ns > 0.0);
                if (M > 8u) {
                    CHECK(h_ns > 0.0);
                } else {
                    CHECK(h_ns >= 0.0);
                }

                const double out_tol = (am == BM_BITNET_A8) ? 3.5e-2 : 3.2e-1;
                const double out_mae = (am == BM_BITNET_A8) ? 4.0e-3 : 4.0e-2;
                const double kv_tol = (am == BM_BITNET_A8) ? 3e-3 : 4e-2;
                const double kv_mae = (am == BM_BITNET_A8) ? 1e-3 : 5e-3;
                char lbl[96];
                snprintf(lbl, sizeof lbl, "gpu_vs_hetero A%d sub=%d M=%u out",
                         am == BM_BITNET_A4 ? 4 : 8, sub, M);
                check_f16_vs_f16_mae(oh.contents, og.contents, x_elems, out_tol,
                                     out_tol, out_mae, lbl);
                snprintf(lbl, sizeof lbl, "gpu_vs_hetero A%d sub=%d M=%u k",
                         am == BM_BITNET_A4 ? 4 : 8, sub, M);
                check_f16_vs_f16_mae(kh.contents, kg.contents, kv_elems, kv_tol,
                                     kv_tol, kv_mae, lbl);
                snprintf(lbl, sizeof lbl, "gpu_vs_hetero A%d sub=%d M=%u v",
                         am == BM_BITNET_A4 ? 4 : 8, sub, M);
                check_f16_vs_f16_mae(vh.contents, vg.contents, kv_elems, kv_tol,
                                     kv_tol, kv_mae, lbl);
            }
            bm_transformer_bitnet_free(layer);
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware Test 5: 2-Layer Stacked Single-CB bm_transformer_bitnet_encode
// ---------------------------------------------------------------------------

static void test_two_layer_stacked_encode(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_transformer_bitnet_desc desc = {
        .hidden_dim = 256u,
        .intermediate_dim = 512u,
        .heads_q = 4u,
        .heads_kv = 2u,
        .head_dim = 64u,
        .max_seq_len = 32u,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .act_mode = BM_BITNET_A8,
        .has_sub_norm = 1,
    };
    BMBitNetTestBundle *b0 = make_bundle(dev, &desc, 0x7100u);
    BMBitNetTestBundle *b1 = make_bundle(dev, &desc, 0x7200u);
    bm_transformer_bitnet_weights w0 = bundle_weights(b0, 1);
    bm_transformer_bitnet_weights w1 = bundle_weights(b1, 1);
    host_bn_weights hw0 = bundle_host_weights(b0);
    host_bn_weights hw1 = bundle_host_weights(b1);

    bm_transformer_bitnet *l0 = NULL, *l1 = NULL;
    CHECK(bm_transformer_bitnet_create((__bridge void *)dev, (__bridge void *)q,
                                       &desc, &l0, NULL, 0u) == BM_OK);
    CHECK(bm_transformer_bitnet_create((__bridge void *)dev, (__bridge void *)q,
                                       &desc, &l1, NULL, 0u) == BM_OK);
    if (!l0 || !l1) {
        bm_transformer_bitnet_free(l0);
        bm_transformer_bitnet_free(l1);
        return;
    }

    const uint32_t seqs[2] = {1u, 16u};
    const uint32_t poss[2] = {15u, 0u};
    const size_t kv_elems =
        (size_t)desc.heads_kv * desc.max_seq_len * desc.head_dim;

    for (int t = 0; t < 2; t++) {
        const uint32_t M = seqs[t], pos = poss[t];
        const size_t x_elems = (size_t)M * desc.hidden_dim;
        CHECK(bm_transformer_bitnet_prepare(l0, M, pos, BM_TRANSFORMER_GPU,
                                            NULL, 0u) == BM_OK);
        CHECK(bm_transformer_bitnet_prepare(l1, M, pos, BM_TRANSFORMER_GPU,
                                            NULL, 0u) == BM_OK);

        id<MTLBuffer> xb = [dev
            newBufferWithLength:x_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> mid = [dev
            newBufferWithLength:x_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob = [dev
            newBufferWithLength:x_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> k0 = [dev
            newBufferWithLength:kv_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> v0 = [dev
            newBufferWithLength:kv_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> k1 = [dev
            newBufferWithLength:kv_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> v1 = [dev
            newBufferWithLength:kv_elems * 2u
                        options:MTLResourceStorageModeShared];
        fill_f16_range(xb.contents, x_elems, 0x7300u + (uint32_t)t, -1.0f,
                       1.0f);
        fill_f16_range(k0.contents, kv_elems, 0x7400u + (uint32_t)t, -0.5f,
                       0.5f);
        fill_f16_range(v0.contents, kv_elems, 0x7500u + (uint32_t)t, -0.5f,
                       0.5f);
        fill_f16_range(k1.contents, kv_elems, 0x7600u + (uint32_t)t, -0.5f,
                       0.5f);
        fill_f16_range(v1.contents, kv_elems, 0x7700u + (uint32_t)t, -0.5f,
                       0.5f);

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
        ref_transformer_bitnet_f64(&desc, &hw0, xb.contents, k0r, v0r, m_ref, M,
                                   pos);
        for (size_t i = 0u; i < x_elems; i++) {
            m_f16[i] = f32_to_f16((float)m_ref[i]);
        }
        ref_transformer_bitnet_f64(&desc, &hw1, m_f16, k1r, v1r, o_ref, M, pos);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(cb != nil);
        CHECK(bm_transformer_bitnet_encode(
                  l0, (__bridge void *)cb, &w0, (__bridge void *)xb,
                  (__bridge void *)k0, (__bridge void *)v0,
                  (__bridge void *)mid, M, pos) == BM_OK);
        CHECK(bm_transformer_bitnet_encode(
                  l1, (__bridge void *)cb, &w1, (__bridge void *)mid,
                  (__bridge void *)k1, (__bridge void *)v1, (__bridge void *)ob,
                  M, pos) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);

        check_f16_vs_f64_mae(ob.contents, o_ref, x_elems, 5e-2, 4e-2, 1.0e-2,
                             t == 0 ? "2-layer decode out"
                                    : "2-layer prefill out");
        check_f16_vs_f64_mae(k1.contents, k1r, kv_elems, 1.5e-2, 1.5e-2, 2e-3,
                             "2-layer k1_cache");
        check_f16_vs_f64_mae(v1.contents, v1r, kv_elems, 1.5e-2, 1.5e-2, 2e-3,
                             "2-layer v1_cache");

        free(k0r);
        free(v0r);
        free(k1r);
        free(v1r);
        free(m_ref);
        free(o_ref);
        free(m_f16);
    }

    bm_transformer_bitnet_free(l0);
    bm_transformer_bitnet_free(l1);
}

// ---------------------------------------------------------------------------
// Hardware Test 6: Direct Apple MPSGraph BitNet b1.58 end-to-end parity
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

static MPSGraphTensor *mps_quant_and_proj(MPSGraph *g, MPSGraphTensor *vf,
                                          MPSGraphTensor *wt_f16, float qmax,
                                          float w_scale)
{
    MPSGraphTensor *absv = [g absoluteWithTensor:vf name:nil];
    MPSGraphTensor *amax =
        [g reductionMaximumWithTensor:absv axis:-1 name:nil];
    MPSGraphTensor *zero =
        [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tiny =
        [g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cq =
        [g constantWithScalar:qmax dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cnq =
        [g constantWithScalar:-qmax dataType:MPSDataTypeFloat32];
    MPSGraphTensor *safe =
        [g maximumWithPrimaryTensor:amax secondaryTensor:tiny name:nil];
    MPSGraphTensor *inv =
        [g divisionWithPrimaryTensor:cq secondaryTensor:safe name:nil];
    MPSGraphTensor *nz =
        [g greaterThanWithPrimaryTensor:amax secondaryTensor:zero name:nil];
    inv = [g selectWithPredicateTensor:nz
                   truePredicateTensor:inv
                  falsePredicateTensor:zero
                                  name:nil];
    MPSGraphTensor *scale =
        [g divisionWithPrimaryTensor:amax secondaryTensor:cq name:nil];
    MPSGraphTensor *q = [g
        clampWithTensor:[g roundWithTensor:[g multiplicationWithPrimaryTensor:vf
                                                              secondaryTensor:inv
                                                                         name:nil]
                                      name:nil]
         minValueTensor:cnq
         maxValueTensor:cq
                   name:nil];
    MPSGraphTensor *q_deq16 = [g
        castTensor:[g multiplicationWithPrimaryTensor:q
                                      secondaryTensor:scale
                                                 name:nil]
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *mm = [g matrixMultiplicationWithPrimaryTensor:q_deq16
                                                  secondaryTensor:wt_f16
                                                             name:nil];
    MPSGraphTensor *ws =
        [g constantWithScalar:w_scale dataType:MPSDataTypeFloat32];
    return [g multiplicationWithPrimaryTensor:[g castTensor:mm
                                                     toType:MPSDataTypeFloat32
                                                       name:nil]
                              secondaryTensor:ws
                                         name:nil];
}

static MPSGraphTensor *mps_rope_half_f32(MPSGraph *g, MPSGraphTensor *x4,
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
    return [g castTensor:[g concatTensors:@[ y1, y2 ] dimension:3 name:nil]
                  toType:MPSDataTypeFloat16
                    name:nil];
}

static id<MTLBuffer> unpack_ternary_to_f16_transposed(id<MTLDevice> dev,
                                                      uint32_t n, uint32_t k,
                                                      const uint32_t *wp,
                                                      const uint32_t *wn)
{
    const size_t kw = bm_bitnet_k_words(k);
    int8_t *wi8 = malloc((size_t)n * k);
    CHECK(bm_bitnet_unpack_ternary(n, k, wp, wn, (uint32_t)kw, wi8, k) ==
          BM_OK);
    id<MTLBuffer> buf = [dev newBufferWithLength:(size_t)k * n * 2u
                                         options:MTLResourceStorageModeShared];
    uint16_t *dst = buf.contents;
    for (uint32_t j = 0u; j < n; j++) {
        for (uint32_t p = 0u; p < k; p++) {
            dst[(size_t)p * n + j] = f32_to_f16((float)wi8[(size_t)j * k + p]);
        }
    }
    free(wi8);
    return buf;
}

static void test_mpsgraph_parity_case(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                      bm_bitnet_act_mode am, int sub,
                                      uint32_t M, uint32_t C, const char *tag)
{
    const uint32_t Hq = 4u, Hkv = 2u, D = 128u, H = Hq * D, inter = 1024u;
    const uint32_t pos = C - M;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    const float qmax = (am == BM_BITNET_A4) ? 7.0f : 127.0f;

    bm_transformer_bitnet_desc desc = {
        .hidden_dim = H,
        .intermediate_dim = inter,
        .heads_q = Hq,
        .heads_kv = Hkv,
        .head_dim = D,
        .max_seq_len = C,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .act_mode = am,
        .has_sub_norm = sub,
    };
    BMBitNetTestBundle *b =
        make_bundle(dev, &desc, 0x8100u + M * 13u + C + (uint32_t)am * 5u);
    bm_transformer_bitnet_weights bw = bundle_weights(b, 1);
    bm_transformer_bitnet *layer = NULL;
    CHECK(bm_transformer_bitnet_create((__bridge void *)dev, (__bridge void *)q,
                                       &desc, &layer, NULL, 0u) == BM_OK);
    if (!layer) {
        return;
    }

    const size_t x_elems = (size_t)M * H;
    const size_t kv_elems = (size_t)Hkv * C * D;
    id<MTLBuffer> xb = [dev newBufferWithLength:x_elems * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> o_ours = [dev
        newBufferWithLength:x_elems * 2u
                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> o_mps = [dev
        newBufferWithLength:x_elems * 2u
                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> k_ours = [dev
        newBufferWithLength:kv_elems * 2u
                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> v_ours = [dev
        newBufferWithLength:kv_elems * 2u
                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> k_new = [dev
        newBufferWithLength:(size_t)Hkv * M * D * 2u
                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> v_new = [dev
        newBufferWithLength:(size_t)Hkv * M * D * 2u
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

    CHECK(bm_transformer_bitnet_run(
              layer, &bw, (__bridge void *)xb, (__bridge void *)k_ours,
              (__bridge void *)v_ours, (__bridge void *)o_ours, M, pos,
              BM_TRANSFORMER_GPU, NULL) == BM_OK);

    id<MTLBuffer> wqkv16 = unpack_ternary_to_f16_transposed(
        dev, n_qkv, H, b.qkvPos.contents, b.qkvNeg.contents);
    id<MTLBuffer> wo16 = unpack_ternary_to_f16_transposed(
        dev, H, H, b.oPos.contents, b.oNeg.contents);
    id<MTLBuffer> wgu16 = unpack_ternary_to_f16_transposed(
        dev, n_gu, H, b.guPos.contents, b.guNeg.contents);
    id<MTLBuffer> wdn16 = unpack_ternary_to_f16_transposed(
        dev, H, inter, b.dnPos.contents, b.dnNeg.contents);

    id<MTLBuffer> c32 = [dev
        newBufferWithLength:(size_t)M * (D / 2u) * 4u
                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> s32 = [dev
        newBufferWithLength:(size_t)M * (D / 2u) * 4u
                    options:MTLResourceStorageModeShared];
    float *cp = c32.contents, *sp = s32.contents;
    for (uint32_t s = 0u; s < M; s++) {
        for (uint32_t j = 0u; j < D / 2u; j++) {
            double ang = (double)(pos + s) *
                         pow((double)desc.rope_theta, -2.0 * (double)j / D);
            cp[(size_t)s * (D / 2u) + j] = (float)cos(ang);
            sp[(size_t)s * (D / 2u) + j] = (float)sin(ang);
        }
    }

    MPSGraph *g = [MPSGraph new];
    NSMutableDictionary *feeds = [NSMutableDictionary new];
    void (^add_f)(MPSGraphTensor *, id<MTLBuffer>, NSArray *, MPSDataType) =
        ^(MPSGraphTensor *t, id<MTLBuffer> buf, NSArray *sh, MPSDataType dt) {
          feeds[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf
                                                             shape:sh
                                                          dataType:dt];
        };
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
                                        dataType:MPSDataTypeFloat32
                                            name:@"c"];
    MPSGraphTensor *ts = [g placeholderWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"s"];
    MPSGraphTensor *twqkv = [g placeholderWithShape:@[ @(H), @(n_qkv) ]
                                           dataType:MPSDataTypeFloat16
                                               name:@"wqkv"];
    MPSGraphTensor *two = [g placeholderWithShape:@[ @(H), @(H) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"wo"];
    MPSGraphTensor *twgu = [g placeholderWithShape:@[ @(H), @(n_gu) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"wgu"];
    MPSGraphTensor *twdn = [g placeholderWithShape:@[ @(inter), @(H) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"wdn"];
    add_f(tx, xb, @[ @(M), @(H) ], MPSDataTypeFloat16);
    add_f(tn1, b.normAttnW, @[ @1, @(H) ], MPSDataTypeFloat16);
    add_f(tn2, b.normFfnW, @[ @1, @(H) ], MPSDataTypeFloat16);
    add_f(tc, c32, @[ @1, @1, @(M), @(D / 2u) ], MPSDataTypeFloat32);
    add_f(ts, s32, @[ @1, @1, @(M), @(D / 2u) ], MPSDataTypeFloat32);
    add_f(twqkv, wqkv16, @[ @(H), @(n_qkv) ], MPSDataTypeFloat16);
    add_f(two, wo16, @[ @(H), @(H) ], MPSDataTypeFloat16);
    add_f(twgu, wgu16, @[ @(H), @(n_gu) ], MPSDataTypeFloat16);
    add_f(twdn, wdn16, @[ @(inter), @(H) ], MPSDataTypeFloat16);

    MPSGraphTensor *xf = [g castTensor:tx toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *h1 = mps_rmsnorm(
        g, xf, [g castTensor:tn1 toType:MPSDataTypeFloat32 name:nil], desc.eps);
    MPSGraphTensor *qkv =
        mps_quant_and_proj(g, h1, twqkv, qmax, b.qkvScale);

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
        castTensor:[g transposeTensor:[g reshapeTensor:
                                             [g sliceTensor:qkv
                                                  dimension:1
                                                      start:H + Hkv * D
                                                     length:Hkv * D
                                                       name:nil]
                                             withShape:@[ @1, @(M), @(Hkv),
                                                          @(D) ]
                                                  name:nil]
                            dimension:1
                        withDimension:2
                                 name:nil]
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *qr = mps_rope_half_f32(g, q4, tc, ts, D / 2u);
    MPSGraphTensor *kr = mps_rope_half_f32(g, k4, tc, ts, D / 2u);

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
        add_f(tkh, k_hist, @[ @1, @(Hkv), @(pos), @(D) ], MPSDataTypeFloat16);
        add_f(tvh, v_hist, @[ @1, @(Hkv), @(pos), @(D) ], MPSDataTypeFloat16);
        k_all = [g concatTensors:@[ tkh, kr ] dimension:2 name:nil];
        v_all = [g concatTensors:@[ tvh, v4 ] dimension:2 name:nil];
    }

    MPSGraphTensor *att4 = nil;
    if (M > 1u) {
        if (@available(macOS 27.0, *)) {
            MPSGraphSDPADescriptor *sdesc = [MPSGraphSDPADescriptor new];
            sdesc.scale = 1.0f / sqrtf((float)D);
            sdesc.isCausal = YES;
            att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                     keyTensor:k_all
                                                   valueTensor:v_all
                                                    descriptor:sdesc
                                                          name:nil];
        } else {
            att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                     keyTensor:k_all
                                                   valueTensor:v_all
                                                    maskTensor:nil
                                                         scale:1.0f /
                                                               sqrtf((float)D)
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
    MPSGraphTensor *att_f = [g
        castTensor:[g reshapeTensor:[g transposeTensor:att4
                                             dimension:1
                                         withDimension:2
                                                  name:nil]
                          withShape:@[ @(M), @(H) ]
                               name:nil]
            toType:MPSDataTypeFloat32
              name:nil];
    if (sub) {
        MPSGraphTensor *tas = [g placeholderWithShape:@[ @1, @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"as"];
        add_f(tas, b.attnSubW, @[ @1, @(H) ], MPSDataTypeFloat16);
        att_f = mps_rmsnorm(
            g, att_f, [g castTensor:tas toType:MPSDataTypeFloat32 name:nil],
            desc.eps);
    }
    MPSGraphTensor *o_f = mps_quant_and_proj(g, att_f, two, qmax, b.oScale);
    MPSGraphTensor *res_f =
        [g additionWithPrimaryTensor:xf secondaryTensor:o_f name:nil];
    MPSGraphTensor *h2 = mps_rmsnorm(
        g, res_f, [g castTensor:tn2 toType:MPSDataTypeFloat32 name:nil],
        desc.eps);
    MPSGraphTensor *gu_f = mps_quant_and_proj(g, h2, twgu, qmax, b.guScale);
    MPSGraphTensor *gt =
        [g sliceTensor:gu_f dimension:1 start:0 length:inter name:nil];
    MPSGraphTensor *ut =
        [g sliceTensor:gu_f dimension:1 start:inter length:inter name:nil];
    MPSGraphTensor *ffn_f = [g
        multiplicationWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:gt
                               secondaryTensor:[g sigmoidWithTensor:gt name:nil]
                                          name:nil]
                        secondaryTensor:ut
                                   name:nil];
    if (sub) {
        MPSGraphTensor *tfs = [g placeholderWithShape:@[ @1, @(inter) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"fs"];
        add_f(tfs, b.ffnSubW, @[ @1, @(inter) ], MPSDataTypeFloat16);
        ffn_f = mps_rmsnorm(
            g, ffn_f, [g castTensor:tfs toType:MPSDataTypeFloat32 name:nil],
            desc.eps);
    }
    MPSGraphTensor *dn_f = mps_quant_and_proj(g, ffn_f, twdn, qmax, b.dnScale);
    MPSGraphTensor *yout = [g
        castTensor:[g additionWithPrimaryTensor:res_f
                                secondaryTensor:dn_f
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
    id<MTLCommandBuffer> raw = [q commandBuffer];
    MPSCommandBuffer *mcb =
        [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
    [g encodeToCommandBuffer:mcb
                       feeds:feeds
            targetOperations:nil
           resultsDictionary:res
         executionDescriptor:nil];
    [mcb commit];
    [mcb waitUntilCompleted];
    CHECK(mcb.status == MTLCommandBufferStatusCompleted);

    const double out_tol = (am == BM_BITNET_A8) ? 3.5e-2 : 3.5e-1;
    const double out_mae = (am == BM_BITNET_A8) ? 4.0e-3 : 4.5e-2;
    const double kv_tol = (am == BM_BITNET_A8) ? 5e-3 : 4e-2;
    const double kv_mae = (am == BM_BITNET_A8) ? 1e-3 : 5e-3;
    check_f16_vs_f16_mae(o_ours.contents, o_mps.contents, x_elems, out_tol,
                         out_tol, out_mae, tag);
    for (uint32_t h = 0u; h < Hkv; h++) {
        const uint16_t *ko =
            (const uint16_t *)k_ours.contents + ((size_t)h * C + pos) * D;
        const uint16_t *km =
            (const uint16_t *)k_new.contents + (size_t)h * M * D;
        const uint16_t *vo =
            (const uint16_t *)v_ours.contents + ((size_t)h * C + pos) * D;
        const uint16_t *vm =
            (const uint16_t *)v_new.contents + (size_t)h * M * D;
        check_f16_vs_f16_mae(ko, km, (size_t)M * D, kv_tol, kv_tol, kv_mae,
                             tag);
        check_f16_vs_f16_mae(vo, vm, (size_t)M * D, kv_tol, kv_tol, kv_mae,
                             tag);
    }

    bm_transformer_bitnet_free(layer);
}

// ---------------------------------------------------------------------------
// Hardware Test 7: Strict Private, Undersized, NULL & Misc Buffer Rejection
// ---------------------------------------------------------------------------

static void test_buffer_validation_strict(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    for (int sub = 0; sub < 2; sub++) {
        // Small dims so norm_attn_w, attn_sub_norm_w, x, out are < 16 KiB!
        bm_transformer_bitnet_desc desc = {
            .hidden_dim = 256u,
            .intermediate_dim = 512u,
            .heads_q = 4u,
            .heads_kv = 2u,
            .head_dim = 64u,
            .max_seq_len = 16u,
            .eps = 1e-5f,
            .rope_theta = 500000.0f,
            .rope_layout = BM_ROPE_HALF_SPLIT,
            .act_mode = sub ? BM_BITNET_A4 : BM_BITNET_A8,
            .has_sub_norm = sub,
        };
        BMBitNetTestBundle *b = make_bundle(dev, &desc, 0x9100u + (uint32_t)sub);
        bm_transformer_bitnet *layer = NULL;
        CHECK(bm_transformer_bitnet_create((__bridge void *)dev,
                                           (__bridge void *)q, &desc, &layer,
                                           NULL, 0u) == BM_OK);
        if (!layer) {
            continue;
        }
        const uint32_t M = 2u, pos = 2u;
        const size_t x_b = (size_t)M * desc.hidden_dim * 2u; // 1024 B (< 16 KiB)
        const size_t kv_b = (size_t)desc.heads_kv * desc.max_seq_len *
                            desc.head_dim * 2u; // 4096 B (< 16 KiB)
        id<MTLBuffer> xb = [dev newBufferWithLength:x_b
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob = [dev newBufferWithLength:x_b
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> kc = [dev newBufferWithLength:kv_b
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> vc = [dev newBufferWithLength:kv_b
                                            options:MTLResourceStorageModeShared];
        memset(xb.contents, 0, x_b);
        memset(kc.contents, 0, kv_b);
        memset(vc.contents, 0, kv_b);

        bm_transformer_bitnet_weights base_w = bundle_weights(b, 1);

        // Non-finite scale, invalid mode, misaligned wsum, sub_norm mismatch
        bm_transformer_bitnet_weights bad_w = base_w;
        bad_w.qkv_scale = NAN;
        CHECK(bm_transformer_bitnet_run(
                  layer, &bad_w, (__bridge void *)xb, (__bridge void *)kc,
                  (__bridge void *)vc, (__bridge void *)ob, M, pos,
                  BM_TRANSFORMER_GPU, NULL) == BM_ERR_ARG);
        bad_w = base_w;
        bad_w.down_scale = INFINITY;
        CHECK(bm_transformer_bitnet_run(
                  layer, &bad_w, (__bridge void *)xb, (__bridge void *)kc,
                  (__bridge void *)vc, (__bridge void *)ob, M, pos,
                  BM_TRANSFORMER_HETERO, NULL) == BM_ERR_ARG);
        CHECK(bm_transformer_bitnet_run(
                  layer, &base_w, (__bridge void *)xb, (__bridge void *)kc,
                  (__bridge void *)vc, (__bridge void *)ob, M, pos,
                  (bm_transformer_mode)99, NULL) == BM_ERR_ARG);
        bad_w = base_w;
        bad_w.o_wsum = (const int32_t *)((const uint8_t *)b.oWsum + 1);
        CHECK(bm_transformer_bitnet_run(
                  layer, &bad_w, (__bridge void *)xb, (__bridge void *)kc,
                  (__bridge void *)vc, (__bridge void *)ob, M, pos,
                  BM_TRANSFORMER_HETERO, NULL) == BM_ERR_ARG);
        if (!sub) {
            bad_w = base_w;
            bad_w.attn_sub_norm_w = (__bridge void *)b.normAttnW;
            CHECK(bm_transformer_bitnet_run(
                      layer, &bad_w, (__bridge void *)xb, (__bridge void *)kc,
                      (__bridge void *)vc, (__bridge void *)ob, M, pos,
                      BM_TRANSFORMER_GPU, NULL) == BM_ERR_ARG);
            bad_w = base_w;
            bad_w.ffn_sub_norm_w = (__bridge void *)b.normAttnW;
            CHECK(bm_transformer_bitnet_run(
                      layer, &bad_w, (__bridge void *)xb, (__bridge void *)kc,
                      (__bridge void *)vc, (__bridge void *)ob, M, pos,
                      BM_TRANSFORMER_HETERO, NULL) == BM_ERR_ARG);
        }

        // Sweep every single MTLBuffer slot (14 without SubLN, 16 with SubLN):
        // NULL, undersized, and MTLStorageModePrivate (including < 16 KiB!).
        const int nslots = sub ? 16 : 14;
        for (int slot = 0; slot < nslots; slot++) {
            bm_transformer_bitnet_weights w = base_w;
            void *x_p = (__bridge void *)xb;
            void *k_p = (__bridge void *)kc;
            void *v_p = (__bridge void *)vc;
            void *o_p = (__bridge void *)ob;
            void **target = NULL;
            switch (slot) {
            case 0: target = &x_p; break;
            case 1: target = &k_p; break;
            case 2: target = &v_p; break;
            case 3: target = &o_p; break;
            case 4: target = &w.norm_attn_w; break;
            case 5: target = &w.norm_ffn_w; break;
            case 6: target = &w.qkv_pos; break;
            case 7: target = &w.qkv_neg; break;
            case 8: target = &w.o_pos; break;
            case 9: target = &w.o_neg; break;
            case 10: target = &w.gate_up_pos; break;
            case 11: target = &w.gate_up_neg; break;
            case 12: target = &w.down_pos; break;
            case 13: target = &w.down_neg; break;
            case 14: target = &w.attn_sub_norm_w; break;
            case 15: target = &w.ffn_sub_norm_w; break;
            }
            id<MTLBuffer> orig = (__bridge id<MTLBuffer>)(*target);
            const size_t need = orig.length;

            // 1. NULL -> BM_ERR_ARG in both GPU and HETERO
            *target = NULL;
            CHECK(bm_transformer_bitnet_run(layer, &w, x_p, k_p, v_p, o_p, M,
                                            pos, BM_TRANSFORMER_GPU,
                                            NULL) == BM_ERR_ARG);
            CHECK(bm_transformer_bitnet_run(layer, &w, x_p, k_p, v_p, o_p, M,
                                            pos, BM_TRANSFORMER_HETERO,
                                            NULL) == BM_ERR_ARG);

            // 2. Undersized -> BM_ERR_ARG in both GPU and HETERO
            id<MTLBuffer> tiny = [dev
                newBufferWithLength:need > 16u ? need - 16u : 4u
                            options:MTLResourceStorageModeShared];
            *target = (__bridge void *)tiny;
            CHECK(bm_transformer_bitnet_run(layer, &w, x_p, k_p, v_p, o_p, M,
                                            pos, BM_TRANSFORMER_GPU,
                                            NULL) == BM_ERR_ARG);
            CHECK(bm_transformer_bitnet_run(layer, &w, x_p, k_p, v_p, o_p, M,
                                            pos, BM_TRANSFORMER_HETERO,
                                            NULL) == BM_ERR_ARG);

            // 3. MTLStorageModePrivate -> BM_ERR_ARG in HETERO (even < 16 KiB!),
            //    BM_OK in GPU and BM_OK fallback in AUTO!
            id<MTLBuffer> priv = [dev
                newBufferWithLength:need
                            options:MTLResourceStorageModePrivate];
            id<MTLCommandBuffer> bcb = [q commandBuffer];
            id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
            [blit copyFromBuffer:orig
                    sourceOffset:0
                        toBuffer:priv
               destinationOffset:0
                            size:need];
            [blit endEncoding];
            [bcb commit];
            [bcb waitUntilCompleted];

            *target = (__bridge void *)priv;
            CHECK(bm_transformer_bitnet_run(layer, &w, x_p, k_p, v_p, o_p, M,
                                            pos, BM_TRANSFORMER_HETERO,
                                            NULL) == BM_ERR_ARG);
            CHECK(bm_transformer_bitnet_run(layer, &w, x_p, k_p, v_p, o_p, M,
                                            pos, BM_TRANSFORMER_GPU,
                                            NULL) == BM_OK);
            CHECK(bm_transformer_bitnet_run(layer, &w, x_p, k_p, v_p, o_p, M,
                                            pos, BM_TRANSFORMER_AUTO,
                                            NULL) == BM_OK);
        }

        bm_transformer_bitnet_free(layer);
    }
}

// ---------------------------------------------------------------------------
// Hardware Test 8: 6-Caller TSan Concurrency Stress
// ---------------------------------------------------------------------------

typedef struct stress_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_transformer_bitnet *shared_layer; // NULL => per-thread layer
    BMBitNetTestBundle *bundle;
    bm_transformer_bitnet_desc desc;
    uint32_t seq_q;
    uint32_t pos;
    bm_transformer_mode mode;
    uint32_t tid;
    int iters;
    int bad;
} stress_arg;

static void *stress_worker(void *varg)
{
    stress_arg *a = varg;
    @autoreleasepool {
        bm_transformer_bitnet *layer = a->shared_layer;
        if (layer == NULL) {
            if (bm_transformer_bitnet_create(
                    (__bridge void *)a->dev, (__bridge void *)a->q, &a->desc,
                    &layer, NULL, 0u) != BM_OK) {
                a->bad++;
                return NULL;
            }
        }
        bm_transformer_bitnet_weights bw = bundle_weights(a->bundle, 1);
        const size_t x_elems = (size_t)a->seq_q * a->desc.hidden_dim;
        const size_t kv_elems = (size_t)a->desc.heads_kv *
                                a->desc.max_seq_len * a->desc.head_dim;
        id<MTLBuffer> xb = [a->dev
            newBufferWithLength:x_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob = [a->dev
            newBufferWithLength:x_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> kc = [a->dev
            newBufferWithLength:kv_elems * 2u
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> vc = [a->dev
            newBufferWithLength:kv_elems * 2u
                        options:MTLResourceStorageModeShared];
        fill_f16_range(xb.contents, x_elems, 0xA000u + a->tid, -1.0f, 1.0f);
        fill_f16_range(kc.contents, kv_elems, 0xB000u + a->tid, -0.4f, 0.4f);
        fill_f16_range(vc.contents, kv_elems, 0xC000u + a->tid, -0.4f, 0.4f);

        uint16_t *first_out = malloc(x_elems * 2u);
        uint16_t *k_init = malloc(kv_elems * 2u);
        uint16_t *v_init = malloc(kv_elems * 2u);
        memcpy(k_init, kc.contents, kv_elems * 2u);
        memcpy(v_init, vc.contents, kv_elems * 2u);

        for (int it = 0; it < a->iters; it++) {
            memcpy(kc.contents, k_init, kv_elems * 2u);
            memcpy(vc.contents, v_init, kv_elems * 2u);
            if (bm_transformer_bitnet_run(
                    layer, &bw, (__bridge void *)xb, (__bridge void *)kc,
                    (__bridge void *)vc, (__bridge void *)ob, a->seq_q, a->pos,
                    a->mode, NULL) != BM_OK) {
                a->bad++;
                break;
            }
            if (it == 0) {
                memcpy(first_out, ob.contents, x_elems * 2u);
                const uint16_t *op = ob.contents;
                for (size_t i = 0u; i < x_elems; i++) {
                    if (!isfinite(f16_to_f32(op[i]))) {
                        a->bad++;
                        break;
                    }
                }
            } else {
                // Deterministic across repeated runs (tol allows GPU vs CPU
                // split changes on adaptive hetero calls).
                const uint16_t *op = ob.contents;
                for (size_t i = 0u; i < x_elems; i++) {
                    float d = fabsf(f16_to_f32(op[i]) - f16_to_f32(first_out[i]));
                    if (!isfinite(d) || d > 5e-2f) {
                        a->bad++;
                        break;
                    }
                }
            }
        }
        free(first_out);
        free(k_init);
        free(v_init);
        if (a->shared_layer == NULL) {
            bm_transformer_bitnet_free(layer);
        }
    }
    return NULL;
}

static void test_concurrency_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_transformer_bitnet_desc d_a8 = {
        .hidden_dim = 256u,
        .intermediate_dim = 512u,
        .heads_q = 4u,
        .heads_kv = 2u,
        .head_dim = 64u,
        .max_seq_len = 80u,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .act_mode = BM_BITNET_A8,
        .has_sub_norm = 1,
    };
    bm_transformer_bitnet_desc d_a4 = d_a8;
    d_a4.act_mode = BM_BITNET_A4;
    d_a4.has_sub_norm = 0;

    BMBitNetTestBundle *b_a8 = make_bundle(dev, &d_a8, 0xD100u);
    BMBitNetTestBundle *b_a4 = make_bundle(dev, &d_a4, 0xD200u);

    // Phase 1: 6 independent layers running concurrently across A8/A4,
    // GPU/HETERO/AUTO, and M=1, 8, 64.
    pthread_t th[6];
    stress_arg args[6];
    const uint32_t seqs[6] = {1u, 8u, 64u, 1u, 8u, 64u};
    const bm_transformer_mode modes[6] = {
        BM_TRANSFORMER_HETERO, BM_TRANSFORMER_GPU, BM_TRANSFORMER_HETERO,
        BM_TRANSFORMER_HETERO, BM_TRANSFORMER_AUTO, BM_TRANSFORMER_GPU,
    };
    for (int i = 0; i < 6; i++) {
        args[i] = (stress_arg){
            .dev = dev,
            .q = q,
            .shared_layer = NULL,
            .bundle = (i < 3) ? b_a8 : b_a4,
            .desc = (i < 3) ? d_a8 : d_a4,
            .seq_q = seqs[i],
            .pos = 8u,
            .mode = modes[i],
            .tid = (uint32_t)i,
            .iters = 4,
            .bad = 0,
        };
        CHECK(pthread_create(&th[i], NULL, stress_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 6; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].bad == 0);
    }

    // Phase 2: 6 callers sharing ONE bm_transformer_bitnet handle concurrently!
    bm_transformer_bitnet *shared = NULL;
    CHECK(bm_transformer_bitnet_create((__bridge void *)dev, (__bridge void *)q,
                                       &d_a4, &shared, NULL, 0u) == BM_OK);
    if (shared != NULL) {
        for (int i = 0; i < 6; i++) {
            args[i] = (stress_arg){
                .dev = dev,
                .q = q,
                .shared_layer = shared,
                .bundle = b_a4,
                .desc = d_a4,
                .seq_q = (i % 2 == 0) ? 1u : 16u,
                .pos = 4u,
                .mode = (i % 2 == 0) ? BM_TRANSFORMER_HETERO
                                     : BM_TRANSFORMER_GPU,
                .tid = (uint32_t)(10 + i),
                .iters = 3,
                .bad = 0,
            };
            CHECK(pthread_create(&th[i], NULL, stress_worker, &args[i]) == 0);
        }
        for (int i = 0; i < 6; i++) {
            pthread_join(th[i], NULL);
            CHECK(args[i].bad == 0);
        }
        bm_transformer_bitnet_free(shared);
    }
}

static void test_strided_kv_poison(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const uint32_t dims[2] = {64u, 128u};
    const uint32_t ms[3] = {1u, 8u, 33u};
    const uint32_t poss[3] = {37u, 37u, 19u};
    const uint16_t nan_f16 = 0x7e00u;

    for (int am_i = 0; am_i < 2; am_i++) {
        bm_bitnet_act_mode am = (am_i == 0) ? BM_BITNET_A8 : BM_BITNET_A4;
        for (int di = 0; di < 2; di++) {
            const uint32_t D = dims[di];
            bm_transformer_bitnet_desc desc = {
                .hidden_dim = 8u * D,
                .intermediate_dim = 16u * D,
                .heads_q = 8u,
                .heads_kv = 2u,
                .head_dim = D,
                .max_seq_len = 256u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = am,
                .has_sub_norm = (di == 1) ? 1 : 0,
            };
            BMBitNetTestBundle *b =
                make_bundle(dev, &desc, 0xE100u + (uint32_t)am_i * 50u + D);
            bm_transformer_bitnet_weights bw = bundle_weights(b, 1);
            host_bn_weights hw = bundle_host_weights(b);
            bm_transformer_bitnet *layer = NULL;
            CHECK(bm_transformer_bitnet_create((__bridge void *)dev,
                                               (__bridge void *)q, &desc,
                                               &layer, NULL, 0u) == BM_OK);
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

                fill_f16_range(xb.contents, x_elems, 0xE200u + D + M, -1.0f,
                               1.0f);
                fill_f16_range(kg.contents, kv_elems, 0xE300u + D + M, -0.5f,
                               0.5f);
                fill_f16_range(vg.contents, kv_elems, 0xE400u + D + M, -0.5f,
                               0.5f);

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
                ref_transformer_bitnet_f64(&desc, &hw, xb.contents, k_ref,
                                           v_ref, o_ref, M, pos);

                const double out_tol = (am == BM_BITNET_A8) ? 3.5e-2 : 3.2e-1;
                const double out_mae = (am == BM_BITNET_A8) ? 4.0e-3 : 6.0e-2;
                const double kv_tol = (am == BM_BITNET_A8) ? 3e-3 : 4e-2;
                const double kv_mae = (am == BM_BITNET_A8) ? 1e-3 : 5e-3;

                CHECK(bm_transformer_bitnet_run(
                          layer, &bw, (__bridge void *)xb, (__bridge void *)kg,
                          (__bridge void *)vg, (__bridge void *)og, M, pos,
                          BM_TRANSFORMER_GPU, NULL) == BM_OK);
                check_f16_vs_f64_mae(og.contents, o_ref, x_elems, out_tol,
                                     out_tol, out_mae,
                                     "bn strided poison GPU out vs ref");

                uint64_t touched_g = 0u;
                for (uint32_t h = 0u; h < desc.heads_kv; h++) {
                    size_t head_off = (size_t)h * desc.max_seq_len * D;
                    check_f16_vs_f64_mae(kgp + head_off, k_ref + head_off,
                                         (size_t)seq_kv * D, kv_tol, kv_tol,
                                         kv_mae, "bn strided poison GPU K");
                    check_f16_vs_f64_mae(vgp + head_off, v_ref + head_off,
                                         (size_t)seq_kv * D, kv_tol, kv_tol,
                                         kv_mae, "bn strided poison GPU V");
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

                // Exercise HETERO (both M=1 CPU decode and M=33 GPU SDPA prefill)
                if ((am == BM_BITNET_A4 && bm_sme_bi32_present()) ||
                    (am == BM_BITNET_A8 && bm_sme_i8_present())) {
                    CHECK(bm_transformer_bitnet_run(
                              layer, &bw, (__bridge void *)xb,
                              (__bridge void *)kh, (__bridge void *)vh,
                              (__bridge void *)oh, M, pos,
                              BM_TRANSFORMER_HETERO, NULL) == BM_OK);
                    check_f16_vs_f64_mae(oh.contents, o_ref, x_elems, out_tol,
                                         out_tol, out_mae,
                                         "bn strided poison HETERO out vs ref");
                    check_f16_vs_f16_mae(oh.contents, og.contents, x_elems,
                                         out_tol, out_tol,
                                         (am == BM_BITNET_A8) ? 4.0e-3 : 4.0e-2,
                                         "bn strided poison HETERO vs GPU");
                    uint16_t *khp = kh.contents, *vhp = vh.contents;
                    uint64_t touched_h = 0u;
                    for (uint32_t h = 0u; h < desc.heads_kv; h++) {
                        size_t head_off = (size_t)h * desc.max_seq_len * D;
                        check_f16_vs_f64_mae(
                            khp + head_off, k_ref + head_off,
                            (size_t)seq_kv * D, kv_tol, kv_tol, kv_mae,
                            "bn strided poison HETERO K");
                        check_f16_vs_f64_mae(
                            vhp + head_off, v_ref + head_off,
                            (size_t)seq_kv * D, kv_tol, kv_tol, kv_mae,
                            "bn strided poison HETERO V");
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
            bm_transformer_bitnet_free(layer);
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware Tests 9-12: Paged & Quantized Int8/Q4 KV-Cache & Continuous Batching
// ---------------------------------------------------------------------------

@interface BMBitNetPagedKV : NSObject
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

@implementation BMBitNetPagedKV
@end

static BMBitNetPagedKV *make_paged_kv(
    id<MTLDevice> dev, const bm_transformer_bitnet_desc *d,
    const bm_transformer_bitnet_paged_kv_desc *p, int with_pos_offsets)
{
    bm_sdpa_paged_plan plan = {0};
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(d, p, &plan) == BM_OK);
    BMBitNetPagedKV *kv = [BMBitNetPagedKV new];
    kv.plan = plan;
    kv.kCache = [dev newBufferWithLength:plan.k_cache_bytes
                                 options:MTLResourceStorageModeShared];
    kv.vCache = [dev newBufferWithLength:plan.v_cache_bytes
                                 options:MTLResourceStorageModeShared];
    memset(kv.kCache.contents, 0, plan.k_cache_bytes);
    memset(kv.vCache.contents, 0, plan.v_cache_bytes);
    if (p->kv_format != BM_SDPA_KV_NATIVE) {
        kv.kScales = [dev newBufferWithLength:plan.k_scale_bytes
                                      options:MTLResourceStorageModeShared];
        kv.vScales = [dev newBufferWithLength:plan.v_scale_bytes
                                      options:MTLResourceStorageModeShared];
        memset(kv.kScales.contents, 0, plan.k_scale_bytes);
        memset(kv.vScales.contents, 0, plan.v_scale_bytes);
        if (p->kv_has_zeros) {
            kv.kZeros = [dev newBufferWithLength:plan.k_zero_bytes
                                         options:MTLResourceStorageModeShared];
            kv.vZeros = [dev newBufferWithLength:plan.v_zero_bytes
                                         options:MTLResourceStorageModeShared];
            memset(kv.kZeros.contents, 0, plan.k_zero_bytes);
            memset(kv.vZeros.contents, 0, plan.v_zero_bytes);
        }
    }
    kv.blockTables = [dev newBufferWithLength:plan.block_table_bytes
                                      options:MTLResourceStorageModeShared];
    kv.seqLens = [dev newBufferWithLength:plan.seq_lens_bytes
                                  options:MTLResourceStorageModeShared];
    memset(kv.blockTables.contents, 0, plan.block_table_bytes);
    memset(kv.seqLens.contents, 0, plan.seq_lens_bytes);
    if (with_pos_offsets) {
        kv.posOffsets =
            [dev newBufferWithLength:(size_t)p->batch * sizeof(uint32_t)
                             options:MTLResourceStorageModeShared];
        memset(kv.posOffsets.contents, 0, (size_t)p->batch * sizeof(uint32_t));
    }
    return kv;
}

static bm_transformer_bitnet_paged_kv_buffers
paged_kv_bufs(BMBitNetPagedKV *kv)
{
    bm_transformer_bitnet_paged_kv_buffers b = {
        .k_cache = (__bridge void *)kv.kCache,
        .v_cache = (__bridge void *)kv.vCache,
        .k_scales = (__bridge void *)kv.kScales,
        .v_scales = (__bridge void *)kv.vScales,
        .k_zeros = (__bridge void *)kv.kZeros,
        .v_zeros = (__bridge void *)kv.vZeros,
        .block_tables = (__bridge void *)kv.blockTables,
        .seq_lens = (__bridge void *)kv.seqLens,
        .pos_offsets = (__bridge void *)kv.posOffsets,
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
    for (uint32_t b = 0u; b < batch; b++) {
        for (uint32_t lb = 0u; lb < mbps; lb++) {
            bt[(size_t)b * mbps + lb] =
                perm[((size_t)b * mbps + lb) % num_blocks];
        }
    }
    free(perm);
}

static void mps_dequant_kv_pool(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                uint32_t num_blocks, uint32_t Hkv, uint32_t BS,
                                uint32_t D, uint32_t gs, bm_sdpa_kv_format fmt,
                                int has_zeros, id<MTLBuffer> qbuf,
                                id<MTLBuffer> sbuf, id<MTLBuffer> zbuf,
                                uint16_t *out_f16)
{
    MPSGraph *g = [MPSGraph new];
    const uint32_t ng = D / gs;
    NSArray<NSNumber *> *kv_sh = @[ @(num_blocks), @(Hkv), @(BS), @(D) ];
    NSArray<NSNumber *> *sc_sh = @[ @(num_blocks), @(Hkv), @(BS), @(ng) ];
    MPSDataType qdt =
        (fmt == BM_SDPA_KV_I8)
            ? (has_zeros ? MPSDataTypeUInt8 : MPSDataTypeInt8)
            : MPSDataTypeUInt4;
    MPSGraphTensor *tq = [g placeholderWithShape:kv_sh
                                        dataType:qdt
                                            name:@"q"];
    MPSGraphTensor *ts = [g placeholderWithShape:sc_sh
                                        dataType:MPSDataTypeFloat16
                                            name:@"s"];
    NSMutableDictionary *feeds = [NSMutableDictionary new];
    feeds[tq] = [[MPSGraphTensorData alloc] initWithMTLBuffer:qbuf
                                                        shape:kv_sh
                                                     dataType:qdt];
    feeds[ts] = [[MPSGraphTensorData alloc] initWithMTLBuffer:sbuf
                                                        shape:sc_sh
                                                     dataType:MPSDataTypeFloat16];
    MPSGraphTensor *tdq = nil;
    if (has_zeros) {
        MPSGraphTensor *tz = [g placeholderWithShape:sc_sh
                                            dataType:qdt
                                                name:@"z"];
        feeds[tz] = [[MPSGraphTensorData alloc] initWithMTLBuffer:zbuf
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

// Reference for ONE sequence b of a paged BitNet layer.
// When pool_has_new_kv == 1, k_pool/v_pool already hold the post-append
// (possibly dequantized) K/V values for slots [0, seq_len). When 0, the
// reference computes rotated K and V for the new seq_q tokens and writes them
// at [seq_len - seq_q, seq_len).
static void ref_paged_bitnet_seq_f64(const bm_transformer_bitnet_desc *d,
                                     const host_bn_weights *w,
                                     const uint16_t *x_f16,
                                     const uint16_t *k_pool,
                                     const uint16_t *v_pool,
                                     const uint32_t *bt_row, uint32_t BS,
                                     uint32_t seq_q, uint32_t seq_len,
                                     uint32_t rope_start, int pool_has_new_kv,
                                     double *out_f64)
{
    const uint32_t H = d->hidden_dim;
    const uint32_t inter = d->intermediate_dim;
    const uint32_t Hq = d->heads_q;
    const uint32_t Hkv = d->heads_kv;
    const uint32_t D = d->head_dim;
    const uint32_t hd = D / 2u;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    const uint32_t max_q_cols = inter > H ? inter : H;

    double *x = malloc((size_t)seq_q * H * sizeof(double));
    double *h1 = malloc((size_t)seq_q * H * sizeof(double));
    int8_t *aq = malloc((size_t)seq_q * max_q_cols);
    double *sc = malloc((size_t)seq_q * sizeof(double));
    double *qkv = malloc((size_t)seq_q * n_qkv * sizeof(double));
    double *q = malloc((size_t)Hq * seq_q * D * sizeof(double));
    double *k_lin = calloc((size_t)Hkv * (seq_len > 0u ? seq_len : 1u) * D,
                           sizeof(double));
    double *v_lin = calloc((size_t)Hkv * (seq_len > 0u ? seq_len : 1u) * D,
                           sizeof(double));
    double *attn = calloc((size_t)seq_q * H, sizeof(double));
    double *attn_n = malloc((size_t)seq_q * H * sizeof(double));
    double *o_out = malloc((size_t)seq_q * H * sizeof(double));
    double *res_mid = malloc((size_t)seq_q * H * sizeof(double));
    double *h2 = malloc((size_t)seq_q * H * sizeof(double));
    double *gu = malloc((size_t)seq_q * n_gu * sizeof(double));
    double *ffn = malloc((size_t)seq_q * inter * sizeof(double));
    double *ffn_n = malloc((size_t)seq_q * inter * sizeof(double));
    double *dn_out = malloc((size_t)seq_q * H * sizeof(double));
    double *scores = malloc((size_t)(seq_len > 0u ? seq_len : 1u) *
                            sizeof(double));

    for (size_t i = 0u; i < (size_t)seq_q * H; i++) {
        x[i] = (double)f16_to_f32(x_f16[i]);
    }
    ref_rmsnorm_f64(x, w->norm_attn_w, h1, seq_q, H, d->eps);
    ref_quant_f64(h1, seq_q, H, d->act_mode, aq, sc);
    ref_bitnet_matmul_f64(aq, sc, seq_q, n_qkv, H, w->qkv_pos, w->qkv_neg,
                          w->qkv_scale, qkv);

    // Gather existing KV slots from paged pool
    const uint32_t hist_lim =
        pool_has_new_kv ? seq_len : (seq_len > seq_q ? (seq_len - seq_q) : 0u);
    for (uint32_t j = 0u; j < hist_lim; j++) {
        uint32_t pb = bt_row[j / BS];
        uint32_t sl = j % BS;
        for (uint32_t h = 0u; h < Hkv; h++) {
            const uint16_t *kp = k_pool + (((size_t)pb * Hkv + h) * BS + sl) * D;
            const uint16_t *vp = v_pool + (((size_t)pb * Hkv + h) * BS + sl) * D;
            double *kd = k_lin + ((size_t)h * seq_len + j) * D;
            double *vd = v_lin + ((size_t)h * seq_len + j) * D;
            for (uint32_t c = 0u; c < D; c++) {
                kd[c] = (double)f16_to_f32(kp[c]);
                vd[c] = (double)f16_to_f32(vp[c]);
            }
        }
    }

    double inv_freq[64];
    for (uint32_t j = 0u; j < hd; j++) {
        inv_freq[j] = pow((double)d->rope_theta, -2.0 * (double)j / (double)D);
    }
    for (uint32_t qi = 0u; qi < seq_q; qi++) {
        uint32_t rpos = rope_start + qi;
        for (uint32_t h = 0u; h < Hq; h++) {
            const double *src = qkv + (size_t)qi * n_qkv + (size_t)h * D;
            double *dst = q + ((size_t)h * seq_q + qi) * D;
            for (uint32_t j = 0u; j < hd; j++) {
                double ang = (double)rpos * inv_freq[j];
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
        int kv_pos_i = (int)seq_len - (int)seq_q + (int)qi;
        if (!pool_has_new_kv && kv_pos_i >= 0) {
            uint32_t kvp = (uint32_t)kv_pos_i;
            for (uint32_t h = 0u; h < Hkv; h++) {
                const double *ksrc =
                    qkv + (size_t)qi * n_qkv + (size_t)(Hq + h) * D;
                const double *vsrc =
                    qkv + (size_t)qi * n_qkv + (size_t)(Hq + Hkv + h) * D;
                double *kdst = k_lin + ((size_t)h * seq_len + kvp) * D;
                double *vdst = v_lin + ((size_t)h * seq_len + kvp) * D;
                for (uint32_t j = 0u; j < hd; j++) {
                    double ang = (double)rpos * inv_freq[j];
                    double cv = cos(ang), sv = sin(ang);
                    uint32_t i0 =
                        (d->rope_layout == BM_ROPE_INTERLEAVED) ? (2u * j) : j;
                    uint32_t i1 = (d->rope_layout == BM_ROPE_INTERLEAVED)
                                      ? (2u * j + 1u)
                                      : (j + hd);
                    kdst[i0] = ksrc[i0] * cv - ksrc[i1] * sv;
                    kdst[i1] = ksrc[i1] * cv + ksrc[i0] * sv;
                }
                memcpy(vdst, vsrc, (size_t)D * sizeof(double));
            }
        }
    }

    const double scale = 1.0 / sqrt((double)D);
    const uint32_t g_ratio = Hq / Hkv;
    for (uint32_t h = 0u; h < Hq; h++) {
        const uint32_t kh = h / g_ratio;
        for (uint32_t qi = 0u; qi < seq_q; qi++) {
            int lim_i =
                (seq_q > 1u) ? ((int)seq_len - (int)seq_q + (int)qi + 1)
                             : (int)seq_len;
            if (lim_i <= 0) {
                continue;
            }
            const uint32_t lim = (uint32_t)lim_i;
            const double *qr = q + ((size_t)h * seq_q + qi) * D;
            double mx = -INFINITY;
            for (uint32_t j = 0u; j < lim; j++) {
                const double *kr = k_lin + ((size_t)kh * seq_len + j) * D;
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
                const double *vr = v_lin + ((size_t)kh * seq_len + j) * D;
                for (uint32_t c = 0u; c < D; c++) {
                    ao[c] += wt * vr[c];
                }
            }
        }
    }

    if (d->has_sub_norm) {
        ref_rmsnorm_f64(attn, w->attn_sub_norm_w, attn_n, seq_q, H, d->eps);
        ref_quant_f64(attn_n, seq_q, H, d->act_mode, aq, sc);
    } else {
        ref_quant_f64(attn, seq_q, H, d->act_mode, aq, sc);
    }
    ref_bitnet_matmul_f64(aq, sc, seq_q, H, H, w->o_pos, w->o_neg, w->o_scale,
                          o_out);

    for (size_t i = 0u; i < (size_t)seq_q * H; i++) {
        res_mid[i] = x[i] + o_out[i];
    }
    ref_rmsnorm_f64(res_mid, w->norm_ffn_w, h2, seq_q, H, d->eps);
    ref_quant_f64(h2, seq_q, H, d->act_mode, aq, sc);
    ref_bitnet_matmul_f64(aq, sc, seq_q, n_gu, H, w->gu_pos, w->gu_neg,
                          w->gu_scale, gu);

    for (uint32_t r = 0u; r < seq_q; r++) {
        for (uint32_t j = 0u; j < inter; j++) {
            double gv = gu[(size_t)r * n_gu + j];
            double uv = gu[(size_t)r * n_gu + inter + j];
            ffn[(size_t)r * inter + j] = (gv / (1.0 + exp(-gv))) * uv;
        }
    }
    if (d->has_sub_norm) {
        ref_rmsnorm_f64(ffn, w->ffn_sub_norm_w, ffn_n, seq_q, inter, d->eps);
        ref_quant_f64(ffn_n, seq_q, inter, d->act_mode, aq, sc);
    } else {
        ref_quant_f64(ffn, seq_q, inter, d->act_mode, aq, sc);
    }
    ref_bitnet_matmul_f64(aq, sc, seq_q, H, inter, w->dn_pos, w->dn_neg,
                          w->dn_scale, dn_out);

    for (size_t i = 0u; i < (size_t)seq_q * H; i++) {
        out_f64[i] = res_mid[i] + dn_out[i];
    }

    free(x);
    free(h1);
    free(aq);
    free(sc);
    free(qkv);
    free(q);
    free(k_lin);
    free(v_lin);
    free(attn);
    free(attn_n);
    free(o_out);
    free(res_mid);
    free(h2);
    free(gu);
    free(ffn);
    free(ffn_n);
    free(dn_out);
    free(scores);
}

static void test_paged_native_vs_contiguous(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    struct {
        uint32_t hq, hkv, d, inter, batch, seq_q, bs, max_seq;
        bm_rope_layout layout;
        bm_bitnet_act_mode act_mode;
        int has_sub_norm;
        int inplace;
    } cases[] = {
        {4u, 2u, 64u, 256u, 1u, 1u, 16u, 64u, BM_ROPE_HALF_SPLIT, BM_BITNET_A8,
         0, 0},
        {4u, 2u, 64u, 256u, 4u, 1u, 32u, 96u, BM_ROPE_INTERLEAVED, BM_BITNET_A4,
         1, 0},
        {4u, 1u, 128u, 512u, 1u, 4u, 16u, 64u, BM_ROPE_HALF_SPLIT, BM_BITNET_A4,
         0, 1},
        {4u, 2u, 128u, 512u, 4u, 4u, 32u, 96u, BM_ROPE_HALF_SPLIT, BM_BITNET_A8,
         1, 0},
        {4u, 2u, 64u, 256u, 4u, 1u, 16u, 64u, BM_ROPE_HALF_SPLIT, BM_BITNET_A8,
         1, 0},
        {4u, 2u, 128u, 512u, 4u, 4u, 16u, 64u, BM_ROPE_INTERLEAVED,
         BM_BITNET_A4, 1, 0},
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

        bm_transformer_bitnet_desc desc = {
            .hidden_dim = H,
            .intermediate_dim = cases[ci].inter,
            .heads_q = cases[ci].hq,
            .heads_kv = Hkv,
            .head_dim = D,
            .max_seq_len = cases[ci].max_seq,
            .eps = 1e-5f,
            .rope_theta = 500000.0f,
            .rope_layout = cases[ci].layout,
            .act_mode = cases[ci].act_mode,
            .has_sub_norm = cases[ci].has_sub_norm,
        };
        bm_transformer_bitnet_paged_kv_desc pdesc = {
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

        BMBitNetTestBundle *bnd =
            make_bundle(dev, &desc, 0xA100u + (uint32_t)ci * 13u);
        bm_transformer_bitnet_weights bw = bundle_weights(bnd, 1);
        bm_transformer_bitnet *layer = NULL;
        char msg[256] = "";
        CHECK(bm_transformer_bitnet_create((__bridge void *)dev,
                                           (__bridge void *)q, &desc, &layer,
                                           msg, sizeof msg) == BM_OK);
        CHECK(bm_transformer_bitnet_paged_prepare(layer, &pdesc, msg,
                                                  sizeof msg) == BM_OK);

        BMBitNetPagedKV *pkv = make_paged_kv(dev, &desc, &pdesc, 0);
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
        id<MTLBuffer> x_all =
            [dev newBufferWithLength:x_elems * 2u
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

        const size_t pool_elems = (size_t)num_blocks * Hkv * BS * D;
        fill_f16_range(pkv.kCache.contents, pool_elems, 0xA400u + (uint32_t)ci,
                       -0.5f, 0.5f);
        fill_f16_range(pkv.vCache.contents, pool_elems, 0xA500u + (uint32_t)ci,
                       -0.5f, 0.5f);

        const size_t contig_kv_elems = (size_t)Hkv * desc.max_seq_len * D;
        NSMutableArray<id<MTLBuffer>> *ck_arr =
            [NSMutableArray arrayWithCapacity:B];
        NSMutableArray<id<MTLBuffer>> *cv_arr =
            [NSMutableArray arrayWithCapacity:B];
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

        bm_transformer_bitnet_paged_kv_buffers kvb = paged_kv_bufs(pkv);
        if (ci == 1u) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(cb != nil);
            CHECK(bm_transformer_bitnet_paged_encode(
                      layer, (__bridge void *)cb, &bw, &kvb,
                      (__bridge void *)x_all, (__bridge void *)o_paged,
                      &pdesc) == BM_OK);
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted);
        } else {
            double gns = 0.0;
            CHECK(bm_transformer_bitnet_paged_run(
                      layer, &bw, &kvb, (__bridge void *)x_all,
                      (__bridge void *)o_paged, &pdesc, &gns) == BM_OK);
            CHECK(gns > 0.0);
        }

        id<MTLBuffer> xb_one =
            [dev newBufferWithLength:(size_t)SQ * H * 2u
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob_one =
            [dev newBufferWithLength:(size_t)SQ * H * 2u
                             options:MTLResourceStorageModeShared];
        const double out_tol =
            (cases[ci].act_mode == BM_BITNET_A4) ? 2.5e-1 : 2.5e-2;
        const double out_mae =
            (cases[ci].act_mode == BM_BITNET_A4) ? 2.5e-2 : 5.0e-3;
        for (uint32_t b = 0u; b < B; b++) {
            memcpy(xb_one.contents, x_copy + (size_t)b * SQ * H,
                   (size_t)SQ * H * 2u);
            CHECK(bm_transformer_bitnet_run(
                      layer, &bw, (__bridge void *)xb_one,
                      (__bridge void *)ck_arr[b], (__bridge void *)cv_arr[b],
                      (__bridge void *)ob_one, SQ, pos_list[b],
                      BM_TRANSFORMER_GPU, NULL) == BM_OK);
            char lbl[96];
            snprintf(lbl, sizeof lbl, "bn_paged_vs_contig[%zu] b=%u out", ci, b);
            check_f16_vs_f16_mae((const uint16_t *)o_paged.contents +
                                     (size_t)b * SQ * H,
                                 ob_one.contents, (size_t)SQ * H, out_tol,
                                 out_tol, out_mae, lbl);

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
                    snprintf(lbl, sizeof lbl, "bn_paged_vs_contig[%zu] b=%u K",
                             ci, b);
                    check_f16_vs_f16(pk, ckp, D, 1e-3, 1e-3, lbl);
                    snprintf(lbl, sizeof lbl, "bn_paged_vs_contig[%zu] b=%u V",
                             ci, b);
                    check_f16_vs_f16(pv, cvp, D, 1e-3, 1e-3, lbl);
                }
            }
        }

        free(x_copy);
        bm_transformer_bitnet_free(layer);
    }

    // Explicit pos_offsets test (> max_seq_kv, < desc.max_seq_len)
    {
        bm_transformer_bitnet_desc desc = {
            .hidden_dim = 256u,
            .intermediate_dim = 512u,
            .heads_q = 4u,
            .heads_kv = 2u,
            .head_dim = 64u,
            .max_seq_len = 64u,
            .eps = 1e-5f,
            .rope_theta = 500000.0f,
            .rope_layout = BM_ROPE_HALF_SPLIT,
            .act_mode = BM_BITNET_A8,
            .has_sub_norm = 1,
        };
        bm_transformer_bitnet_paged_kv_desc pdesc = {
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
        BMBitNetTestBundle *bnd = make_bundle(dev, &desc, 0xA900u);
        bm_transformer_bitnet_weights bw = bundle_weights(bnd, 1);
        host_bn_weights hw = bundle_host_weights(bnd);
        bm_transformer_bitnet *layer = NULL;
        CHECK(bm_transformer_bitnet_create((__bridge void *)dev,
                                           (__bridge void *)q, &desc, &layer,
                                           NULL, 0u) == BM_OK);
        BMBitNetPagedKV *pkv = make_paged_kv(dev, &desc, &pdesc, 1);
        uint32_t *bt = pkv.blockTables.contents;
        fill_shuffled_block_table(bt, 2u, 2u, 8u, 0xA901u);
        uint32_t *sl = pkv.seqLens.contents;
        uint32_t *po = pkv.posOffsets.contents;
        sl[0] = 8u;
        sl[1] = 13u;
        po[0] = 25u;
        po[1] = 41u;

        const size_t pool_elems = (size_t)8u * 2u * 16u * 64u;
        fill_f16_range(pkv.kCache.contents, pool_elems, 0xA902u, -0.4f, 0.4f);
        fill_f16_range(pkv.vCache.contents, pool_elems, 0xA903u, -0.4f, 0.4f);
        uint16_t *k_pre = malloc(pool_elems * 2u);
        uint16_t *v_pre = malloc(pool_elems * 2u);
        memcpy(k_pre, pkv.kCache.contents, pool_elems * 2u);
        memcpy(v_pre, pkv.vCache.contents, pool_elems * 2u);

        const size_t x_elems = (size_t)2u * 3u * 256u;
        id<MTLBuffer> xb =
            [dev newBufferWithLength:x_elems * 2u
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob =
            [dev newBufferWithLength:x_elems * 2u
                             options:MTLResourceStorageModeShared];
        fill_f16_range(xb.contents, x_elems, 0xA904u, -1.0f, 1.0f);

        bm_transformer_bitnet_paged_kv_buffers kvb = paged_kv_bufs(pkv);
        CHECK(bm_transformer_bitnet_paged_run(
                  layer, &bw, &kvb, (__bridge void *)xb, (__bridge void *)ob,
                  &pdesc, NULL) == BM_OK);

        double *o_ref = malloc((size_t)3u * 256u * sizeof(double));
        for (uint32_t b = 0u; b < 2u; b++) {
            ref_paged_bitnet_seq_f64(
                &desc, &hw,
                (const uint16_t *)xb.contents + (size_t)b * 3u * 256u, k_pre,
                v_pre, bt + (size_t)b * 2u, 16u, 3u, sl[b], po[b], 0, o_ref);
            check_f16_vs_f64_mae(
                (const uint16_t *)ob.contents + (size_t)b * 3u * 256u, o_ref,
                (size_t)3u * 256u, 3.5e-2, 3.5e-2, 5.0e-3,
                "bn paged explicit pos_offsets");
        }
        free(o_ref);
        free(k_pre);
        free(v_pre);
        bm_transformer_bitnet_free(layer);
    }
}

static void check_paged_quant_bitexact_case(
    id<MTLDevice> dev, id<MTLCommandQueue> q, uint32_t D, uint32_t kv_gs,
    uint32_t BS, uint32_t B, uint32_t SQ, bm_sdpa_kv_format fmt, int has_zeros,
    bm_bitnet_act_mode am, int sub_norm, uint32_t seed, const char *label)
{
    const uint32_t Hq = 4u, Hkv = 2u;
    const uint32_t H = Hq * D;
    const uint32_t max_seq = 64u;
    const uint32_t mbps = (max_seq + BS - 1u) / BS;
    const uint32_t num_blocks = B * mbps + 2u;

    bm_transformer_bitnet_desc desc = {
        .hidden_dim = H,
        .intermediate_dim = 2u * H,
        .heads_q = Hq,
        .heads_kv = Hkv,
        .head_dim = D,
        .max_seq_len = max_seq,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout =
            (seed & 1u) ? BM_ROPE_HALF_SPLIT : BM_ROPE_INTERLEAVED,
        .act_mode = am,
        .has_sub_norm = sub_norm,
    };
    bm_transformer_bitnet_paged_kv_desc pnat = {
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
    bm_transformer_bitnet_paged_kv_desc pq = pnat;
    pq.kv_format = fmt;
    pq.kv_group_size = kv_gs;
    pq.kv_has_zeros = has_zeros;

    BMBitNetTestBundle *bnd = make_bundle(dev, &desc, seed);
    bm_transformer_bitnet_weights bw = bundle_weights(bnd, 1);
    bm_transformer_bitnet *layer = NULL;
    CHECK(bm_transformer_bitnet_create((__bridge void *)dev, (__bridge void *)q,
                                       &desc, &layer, NULL, 0u) == BM_OK);

    BMBitNetPagedKV *kv_nat = make_paged_kv(dev, &desc, &pnat, 0);
    BMBitNetPagedKV *kv_q = make_paged_kv(dev, &desc, &pq, 0);

    fill_shuffled_block_table(kv_nat.blockTables.contents, B, mbps, num_blocks,
                              seed + 1u);
    memcpy(kv_q.blockTables.contents, kv_nat.blockTables.contents,
           kv_nat.plan.block_table_bytes);
    uint32_t *sl_n = kv_nat.seqLens.contents;
    uint32_t *sl_q = kv_q.seqLens.contents;
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t len = SQ + 3u + b * 11u;
        if (len > max_seq) {
            len = max_seq;
        }
        sl_n[b] = len;
        sl_q[b] = len;
    }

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

    // 1. Run NATIVE to capture exact FP16 rotated K & V
    bm_transformer_bitnet_paged_kv_buffers bnat = paged_kv_bufs(kv_nat);
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bnat,
                                          (__bridge void *)xb,
                                          (__bridge void *)onat, &pnat,
                                          NULL) == BM_OK);

    // 2. Run quantized (I8 or Q4) paged BitNet layer
    bm_transformer_bitnet_paged_kv_buffers bq = paged_kv_bufs(kv_q);
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bq, (__bridge void *)xb,
                                          (__bridge void *)oq, &pq,
                                          NULL) == BM_OK);

    // 3. Assert 0 BIT MISMATCHES vs host bm_sdpa_quantize_kv_{i8,q4}!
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

    int kq_eq =
        (memcmp(kv_q.kCache.contents, gk_q, kv_q.plan.k_cache_bytes) == 0);
    int vq_eq =
        (memcmp(kv_q.vCache.contents, gv_q, kv_q.plan.v_cache_bytes) == 0);
    int ks_eq =
        (memcmp(kv_q.kScales.contents, gk_s, kv_q.plan.k_scale_bytes) == 0);
    int vs_eq =
        (memcmp(kv_q.vScales.contents, gv_s, kv_q.plan.v_scale_bytes) == 0);
    int kz_eq =
        (!has_zeros) ||
        (memcmp(kv_q.kZeros.contents, gk_z, kv_q.plan.k_zero_bytes) == 0);
    int vz_eq =
        (!has_zeros) ||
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
    host_bn_weights hw = bundle_host_weights(bnd);
    double *o_ref = malloc((size_t)SQ * H * sizeof(double));
    const uint32_t *bt = kv_q.blockTables.contents;
    const double out_tol = (am == BM_BITNET_A4) ? 3.5e-1 : 3.5e-2;
    const double out_mae = (am == BM_BITNET_A4) ? 6.0e-2 : 5.0e-3;
    for (uint32_t b = 0u; b < B; b++) {
        ref_paged_bitnet_seq_f64(
            &desc, &hw, (const uint16_t *)xb.contents + (size_t)b * SQ * H,
            deq_host_k, deq_host_v, bt + (size_t)b * mbps, BS, SQ, sl_q[b],
            sl_q[b] - SQ, 1, o_ref);
        check_f16_vs_f64_mae((const uint16_t *)oq.contents + (size_t)b * SQ * H,
                             o_ref, (size_t)SQ * H, out_tol, out_tol, out_mae,
                             label);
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
    bm_transformer_bitnet_free(layer);
}

static void test_paged_quant_bitexact_and_ng1(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    // Matrix spanning I8/Q4, sym/affine, gs=32/64/head_dim, BS=16/32,
    // ng in {1, 2, 4}, batch in {1, 2, 4}, seq_q in {1, 4}, A8/A4, SubLN 0/1.
    check_paged_quant_bitexact_case(dev, q, 64u, 64u, 16u, 2u, 4u,
                                    BM_SDPA_KV_I8, 0, BM_BITNET_A8, 0, 0xB101u,
                                    "bn.i8.sym.d64.ng1.a8");
    check_paged_quant_bitexact_case(dev, q, 64u, 64u, 16u, 2u, 4u,
                                    BM_SDPA_KV_I8, 1, BM_BITNET_A4, 1, 0xB102u,
                                    "bn.i8.aff.d64.ng1.a4");
    check_paged_quant_bitexact_case(dev, q, 64u, 32u, 32u, 1u, 1u,
                                    BM_SDPA_KV_I8, 1, BM_BITNET_A8, 1, 0xB103u,
                                    "bn.i8.aff.d64.ng2.a8");
    check_paged_quant_bitexact_case(dev, q, 128u, 64u, 32u, 4u, 1u,
                                    BM_SDPA_KV_I8, 0, BM_BITNET_A4, 0, 0xB104u,
                                    "bn.i8.sym.d128.ng2.a4");
    check_paged_quant_bitexact_case(dev, q, 128u, 32u, 16u, 2u, 4u,
                                    BM_SDPA_KV_I8, 1, BM_BITNET_A4, 1, 0xB105u,
                                    "bn.i8.aff.d128.ng4.a4");

    check_paged_quant_bitexact_case(dev, q, 64u, 64u, 16u, 4u, 4u,
                                    BM_SDPA_KV_Q4, 0, BM_BITNET_A8, 1, 0xB201u,
                                    "bn.q4.sym.d64.ng1.a8");
    // Concurrent batch=4, seq_q=4 with ng == 1 (8 sibling nibbles share each
    // 32-bit atomic_uint word in zeros_u4!): stresses atomic CAS directly!
    check_paged_quant_bitexact_case(dev, q, 64u, 64u, 16u, 4u, 4u,
                                    BM_SDPA_KV_Q4, 1, BM_BITNET_A4, 1, 0xB202u,
                                    "bn.q4.aff.d64.ng1.cas.a4");
    check_paged_quant_bitexact_case(dev, q, 128u, 128u, 32u, 4u, 4u,
                                    BM_SDPA_KV_Q4, 1, BM_BITNET_A8, 0, 0xB203u,
                                    "bn.q4.aff.d128.ng1.cas.a8");
    check_paged_quant_bitexact_case(dev, q, 128u, 64u, 32u, 2u, 1u,
                                    BM_SDPA_KV_Q4, 1, BM_BITNET_A4, 1, 0xB204u,
                                    "bn.q4.aff.d128.ng2.a4");
    check_paged_quant_bitexact_case(dev, q, 128u, 32u, 16u, 2u, 4u,
                                    BM_SDPA_KV_Q4, 1, BM_BITNET_A8, 1, 0xB205u,
                                    "bn.q4.aff.d128.ng4.a8");

    // Sequential odd/even decode steps with Q4 affine ng == 1 (gs == head_dim):
    // verifies each step updates only its own 4-bit nibble without clobbering
    // previously written sibling nibbles in the same byte/32-bit word!
    {
        const uint32_t Hq = 4u, Hkv = 2u, D = 64u, H = 256u, BS = 16u;
        bm_transformer_bitnet_desc desc = {
            .hidden_dim = H,
            .intermediate_dim = 512u,
            .heads_q = Hq,
            .heads_kv = Hkv,
            .head_dim = D,
            .max_seq_len = 32u,
            .eps = 1e-5f,
            .rope_theta = 500000.0f,
            .rope_layout = BM_ROPE_HALF_SPLIT,
            .act_mode = BM_BITNET_A4,
            .has_sub_norm = 1,
        };
        bm_transformer_bitnet_paged_kv_desc pnat = {
            .batch = 2u,
            .seq_q = 1u,
            .max_seq_kv = 32u,
            .block_size = BS,
            .num_blocks = 6u,
            .max_blocks_per_seq = 2u,
            .kv_format = BM_SDPA_KV_NATIVE,
            .kv_group_size = 0u,
            .kv_has_zeros = 0,
        };
        bm_transformer_bitnet_paged_kv_desc pq = pnat;
        pq.kv_format = BM_SDPA_KV_Q4;
        pq.kv_group_size = 64u;
        pq.kv_has_zeros = 1;

        BMBitNetTestBundle *bnd = make_bundle(dev, &desc, 0xB300u);
        bm_transformer_bitnet_weights bw = bundle_weights(bnd, 1);
        bm_transformer_bitnet *layer = NULL;
        CHECK(bm_transformer_bitnet_create((__bridge void *)dev,
                                           (__bridge void *)q, &desc, &layer,
                                           NULL, 0u) == BM_OK);

        BMBitNetPagedKV *kv_nat = make_paged_kv(dev, &desc, &pnat, 0);
        BMBitNetPagedKV *kv_q = make_paged_kv(dev, &desc, &pq, 0);
        fill_shuffled_block_table(kv_nat.blockTables.contents, 2u, 2u, 6u,
                                  0xB301u);
        memcpy(kv_q.blockTables.contents, kv_nat.blockTables.contents,
               kv_nat.plan.block_table_bytes);

        id<MTLBuffer> xb =
            [dev newBufferWithLength:(size_t)2u * H * 2u
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> on =
            [dev newBufferWithLength:(size_t)2u * H * 2u
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> oq =
            [dev newBufferWithLength:(size_t)2u * H * 2u
                             options:MTLResourceStorageModeShared];

        uint8_t *gk_q = malloc(kv_q.plan.k_cache_bytes);
        uint8_t *gv_q = malloc(kv_q.plan.v_cache_bytes);
        uint16_t *gk_s = malloc(kv_q.plan.k_scale_bytes);
        uint16_t *gv_s = malloc(kv_q.plan.v_scale_bytes);
        uint8_t *gk_z = malloc(kv_q.plan.k_zero_bytes);
        uint8_t *gv_z = malloc(kv_q.plan.v_zero_bytes);

        bm_transformer_bitnet_paged_kv_buffers bnat = paged_kv_bufs(kv_nat);
        bm_transformer_bitnet_paged_kv_buffers bq = paged_kv_bufs(kv_q);
        for (uint32_t step = 1u; step <= 18u; step++) {
            uint32_t *sn = kv_nat.seqLens.contents;
            uint32_t *sq = kv_q.seqLens.contents;
            sn[0] = sq[0] = step;
            sn[1] = sq[1] = step;
            fill_f16_range(xb.contents, (size_t)2u * H, 0xB400u + step * 17u,
                           -1.0f, 1.0f);
            CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bnat,
                                                  (__bridge void *)xb,
                                                  (__bridge void *)on, &pnat,
                                                  NULL) == BM_OK);
            CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bq,
                                                  (__bridge void *)xb,
                                                  (__bridge void *)oq, &pq,
                                                  NULL) == BM_OK);
        }
        CHECK(bm_sdpa_quantize_kv_q4(6u, Hkv, BS, D, 64u, 1,
                                     kv_nat.kCache.contents, gk_q, gk_s,
                                     gk_z) == BM_OK);
        CHECK(bm_sdpa_quantize_kv_q4(6u, Hkv, BS, D, 64u, 1,
                                     kv_nat.vCache.contents, gv_q, gv_s,
                                     gv_z) == BM_OK);
        CHECK(memcmp(kv_q.kCache.contents, gk_q, kv_q.plan.k_cache_bytes) == 0);
        CHECK(memcmp(kv_q.vCache.contents, gv_q, kv_q.plan.v_cache_bytes) == 0);
        CHECK(memcmp(kv_q.kScales.contents, gk_s, kv_q.plan.k_scale_bytes) ==
              0);
        CHECK(memcmp(kv_q.vScales.contents, gv_s, kv_q.plan.v_scale_bytes) ==
              0);
        CHECK(memcmp(kv_q.kZeros.contents, gk_z, kv_q.plan.k_zero_bytes) == 0);
        CHECK(memcmp(kv_q.vZeros.contents, gv_z, kv_q.plan.v_zero_bytes) == 0);

        free(gk_q);
        free(gv_q);
        free(gk_s);
        free(gv_s);
        free(gk_z);
        free(gv_z);
        bm_transformer_bitnet_free(layer);
    }
}

static void test_paged_heterogeneous_poison_and_oob(id<MTLDevice> dev,
                                                    id<MTLCommandQueue> q)
{
    const uint32_t B = 8u, BS = 32u, max_seq = 512u, mbps = 16u;
    const uint32_t seq_lens[8] = {1u, 17u, 32u, 33u, 64u, 100u, 255u, 512u};
    const uint32_t Hq = 4u, Hkv = 2u, D = 64u, H = 256u;
    // Allocate extra unreferenced pages to poison with NaN!
    const uint32_t num_blocks = B * mbps + 6u;
    const uint16_t nan_f16 = 0x7E00u;

    for (int cfg = 0; cfg < 2; cfg++) {
        bm_bitnet_act_mode am = (cfg == 0) ? BM_BITNET_A4 : BM_BITNET_A8;
        int sub = (cfg == 0) ? 1 : 0;
        bm_sdpa_kv_format fmt = (cfg == 0) ? BM_SDPA_KV_NATIVE : BM_SDPA_KV_I8;
        bm_transformer_bitnet_desc desc = {
            .hidden_dim = H,
            .intermediate_dim = 512u,
            .heads_q = Hq,
            .heads_kv = Hkv,
            .head_dim = D,
            .max_seq_len = max_seq,
            .eps = 1e-5f,
            .rope_theta = 500000.0f,
            .rope_layout = BM_ROPE_HALF_SPLIT,
            .act_mode = am,
            .has_sub_norm = sub,
        };
        bm_transformer_bitnet_paged_kv_desc pdesc = {
            .batch = B,
            .seq_q = 1u,
            .max_seq_kv = max_seq,
            .block_size = BS,
            .num_blocks = num_blocks,
            .max_blocks_per_seq = mbps,
            .kv_format = fmt,
            .kv_group_size = (fmt == BM_SDPA_KV_I8) ? 64u : 0u,
            .kv_has_zeros = (fmt == BM_SDPA_KV_I8) ? 1 : 0,
        };
        BMBitNetTestBundle *bnd =
            make_bundle(dev, &desc, 0xC100u + (uint32_t)cfg * 29u);
        bm_transformer_bitnet_weights bw = bundle_weights(bnd, 1);
        host_bn_weights hw = bundle_host_weights(bnd);
        bm_transformer_bitnet *layer = NULL;
        CHECK(bm_transformer_bitnet_create((__bridge void *)dev,
                                           (__bridge void *)q, &desc, &layer,
                                           NULL, 0u) == BM_OK);

        BMBitNetPagedKV *pkv = make_paged_kv(dev, &desc, &pdesc, 0);
        uint32_t *bt = pkv.blockTables.contents;
        fill_shuffled_block_table(bt, B, mbps, num_blocks,
                                  0xC200u + (uint32_t)cfg);
        memcpy(pkv.seqLens.contents, seq_lens, sizeof seq_lens);

        // Poison the ENTIRE pool first with NaN (FP16) or sentinel + NaN scales
        const size_t pool_elems = (size_t)num_blocks * Hkv * BS * D;
        uint8_t *slot_used = calloc((size_t)num_blocks * BS, 1u);
        uint16_t *k_f16 = malloc(pool_elems * 2u);
        uint16_t *v_f16 = malloc(pool_elems * 2u);
        for (size_t i = 0u; i < pool_elems; i++) {
            k_f16[i] = nan_f16;
            v_f16[i] = nan_f16;
        }
        if (fmt == BM_SDPA_KV_NATIVE) {
            memcpy(pkv.kCache.contents, k_f16, pool_elems * 2u);
            memcpy(pkv.vCache.contents, v_f16, pool_elems * 2u);
        } else {
            memset(pkv.kCache.contents, 0xA5, pkv.plan.k_cache_bytes);
            memset(pkv.vCache.contents, 0x5A, pkv.plan.v_cache_bytes);
            uint16_t *ks = pkv.kScales.contents;
            uint16_t *vs = pkv.vScales.contents;
            for (size_t i = 0u; i < pkv.plan.k_scale_bytes / 2u; i++) {
                ks[i] = nan_f16;
                vs[i] = nan_f16;
            }
            memset(pkv.kZeros.contents, 0xCC, pkv.plan.k_zero_bytes);
            memset(pkv.vZeros.contents, 0x33, pkv.plan.v_zero_bytes);
        }

        // Fill ONLY valid history slots [0, seq_lens[b] - 1) and mark all
        // [0, seq_lens[b]) as referenced (the last slot will be written by GPU).
        uint32_t rs = 0xC300u + (uint32_t)cfg;
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t j = 0u; j < seq_lens[b]; j++) {
                uint32_t pb = bt[(size_t)b * mbps + j / BS];
                uint32_t sl = j % BS;
                slot_used[(size_t)pb * BS + sl] = 1u;
                if (j + 1u == seq_lens[b]) {
                    continue; // written by paged layer
                }
                for (uint32_t h = 0u; h < Hkv; h++) {
                    size_t off = (((size_t)pb * Hkv + h) * BS + sl) * D;
                    for (uint32_t d = 0u; d < D; d++) {
                        float uk = (float)(next_u32(&rs) >> 16) / 65535.0f;
                        float uv = (float)(next_u32(&rs) >> 16) / 65535.0f;
                        k_f16[off + d] = f32_to_f16((uk - 0.5f) * 0.8f);
                        v_f16[off + d] = f32_to_f16((uv - 0.5f) * 0.8f);
                    }
                    if (fmt == BM_SDPA_KV_NATIVE) {
                        memcpy((uint16_t *)pkv.kCache.contents + off,
                               k_f16 + off, (size_t)D * 2u);
                        memcpy((uint16_t *)pkv.vCache.contents + off,
                               v_f16 + off, (size_t)D * 2u);
                    } else {
                        uint16_t tmp_in[32 * 64] = {0};
                        uint16_t tmp_out[32 * 64] = {0};
                        uint8_t qk[32 * 64], qv[32 * 64], zk[32], zv[32];
                        uint16_t sk[32], sv[32];
                        memcpy(tmp_in, k_f16 + off, (size_t)D * 2u);
                        CHECK(bm_sdpa_quantize_kv_i8(1u, 1u, BS, D, 64u, 1,
                                                     tmp_in, qk, sk,
                                                     zk) == BM_OK);
                        CHECK(bm_sdpa_dequantize_kv_i8(1u, 1u, BS, D, 64u, 1,
                                                       qk, sk, zk,
                                                       tmp_out) == BM_OK);
                        memcpy(k_f16 + off, tmp_out, (size_t)D * 2u);
                        memcpy(tmp_in, v_f16 + off, (size_t)D * 2u);
                        CHECK(bm_sdpa_quantize_kv_i8(1u, 1u, BS, D, 64u, 1,
                                                     tmp_in, qv, sv,
                                                     zv) == BM_OK);
                        CHECK(bm_sdpa_dequantize_kv_i8(1u, 1u, BS, D, 64u, 1,
                                                       qv, sv, zv,
                                                       tmp_out) == BM_OK);
                        memcpy(v_f16 + off, tmp_out, (size_t)D * 2u);
                        size_t ti = ((size_t)pb * Hkv + h) * BS + sl;
                        memcpy((uint8_t *)pkv.kCache.contents + ti * D, qk, D);
                        memcpy((uint8_t *)pkv.vCache.contents + ti * D, qv, D);
                        ((uint16_t *)pkv.kScales.contents)[ti] = sk[0];
                        ((uint16_t *)pkv.vScales.contents)[ti] = sv[0];
                        ((uint8_t *)pkv.kZeros.contents)[ti] = zk[0];
                        ((uint8_t *)pkv.vZeros.contents)[ti] = zv[0];
                    }
                }
            }
        }

        id<MTLBuffer> xb =
            [dev newBufferWithLength:(size_t)B * H * 2u
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob =
            [dev newBufferWithLength:(size_t)B * H * 2u
                             options:MTLResourceStorageModeShared];
        fill_f16_range(xb.contents, (size_t)B * H, 0xC400u + (uint32_t)cfg,
                       -1.0f, 1.0f);

        bm_transformer_bitnet_paged_kv_buffers kvb = paged_kv_bufs(pkv);
        CHECK(bm_transformer_bitnet_paged_run(
                  layer, &bw, &kvb, (__bridge void *)xb, (__bridge void *)ob,
                  &pdesc, NULL) == BM_OK);

        // Verify ALL unreferenced slots/pages/scales/zeros remain untouched!
        uint64_t poison_corrupted = 0u;
        for (uint32_t pb = 0u; pb < num_blocks; pb++) {
            for (uint32_t sl = 0u; sl < BS; sl++) {
                if (slot_used[(size_t)pb * BS + sl]) {
                    continue;
                }
                for (uint32_t h = 0u; h < Hkv; h++) {
                    size_t ti = ((size_t)pb * Hkv + h) * BS + sl;
                    if (fmt == BM_SDPA_KV_NATIVE) {
                        const uint16_t *kp =
                            (const uint16_t *)pkv.kCache.contents + ti * D;
                        const uint16_t *vp =
                            (const uint16_t *)pkv.vCache.contents + ti * D;
                        for (uint32_t d = 0u; d < D; d++) {
                            if (kp[d] != nan_f16 || vp[d] != nan_f16) {
                                poison_corrupted++;
                            }
                        }
                    } else {
                        const uint8_t *kp =
                            (const uint8_t *)pkv.kCache.contents + ti * D;
                        const uint8_t *vp =
                            (const uint8_t *)pkv.vCache.contents + ti * D;
                        for (uint32_t d = 0u; d < D; d++) {
                            if (kp[d] != 0xA5u || vp[d] != 0x5Au) {
                                poison_corrupted++;
                            }
                        }
                        if (((const uint16_t *)pkv.kScales.contents)[ti] !=
                                nan_f16 ||
                            ((const uint16_t *)pkv.vScales.contents)[ti] !=
                                nan_f16 ||
                            ((const uint8_t *)pkv.kZeros.contents)[ti] !=
                                0xCCu ||
                            ((const uint8_t *)pkv.vZeros.contents)[ti] !=
                                0x33u) {
                            poison_corrupted++;
                        }
                    }
                }
            }
        }
        CHECK(poison_corrupted == 0u);

        // Dequantize the newly written slot for I8 before running f64 reference
        for (uint32_t b = 0u; b < B; b++) {
            uint32_t j = seq_lens[b] - 1u;
            uint32_t pb = bt[(size_t)b * mbps + j / BS];
            uint32_t sl = j % BS;
            for (uint32_t h = 0u; h < Hkv; h++) {
                size_t ti = ((size_t)pb * Hkv + h) * BS + sl;
                size_t off = ti * D;
                if (fmt == BM_SDPA_KV_NATIVE) {
                    memcpy(k_f16 + off,
                           (const uint16_t *)pkv.kCache.contents + off,
                           (size_t)D * 2u);
                    memcpy(v_f16 + off,
                           (const uint16_t *)pkv.vCache.contents + off,
                           (size_t)D * 2u);
                } else {
                    uint8_t qk[32 * 64] = {0}, qv[32 * 64] = {0};
                    uint8_t zk[32] = {0}, zv[32] = {0};
                    uint16_t sk[32] = {0}, sv[32] = {0};
                    uint16_t tmp_out[32 * 64] = {0};
                    memcpy(qk, (const uint8_t *)pkv.kCache.contents + off, D);
                    memcpy(qv, (const uint8_t *)pkv.vCache.contents + off, D);
                    sk[0] = ((const uint16_t *)pkv.kScales.contents)[ti];
                    sv[0] = ((const uint16_t *)pkv.vScales.contents)[ti];
                    zk[0] = ((const uint8_t *)pkv.kZeros.contents)[ti];
                    zv[0] = ((const uint8_t *)pkv.vZeros.contents)[ti];
                    CHECK(bm_sdpa_dequantize_kv_i8(1u, 1u, BS, D, 64u, 1, qk,
                                                   sk, zk, tmp_out) == BM_OK);
                    memcpy(k_f16 + off, tmp_out, (size_t)D * 2u);
                    CHECK(bm_sdpa_dequantize_kv_i8(1u, 1u, BS, D, 64u, 1, qv,
                                                   sv, zv, tmp_out) == BM_OK);
                    memcpy(v_f16 + off, tmp_out, (size_t)D * 2u);
                }
            }
        }

        double *o_ref = malloc((size_t)H * sizeof(double));
        const double out_tol = (am == BM_BITNET_A4) ? 3.5e-1 : 3.5e-2;
        const double out_mae = (am == BM_BITNET_A4) ? 6.0e-2 : 5.0e-3;
        for (uint32_t b = 0u; b < B; b++) {
            ref_paged_bitnet_seq_f64(
                &desc, &hw, (const uint16_t *)xb.contents + (size_t)b * H,
                k_f16, v_f16, bt + (size_t)b * mbps, BS, 1u, seq_lens[b],
                seq_lens[b] - 1u, 1, o_ref);
            check_f16_vs_f64_mae((const uint16_t *)ob.contents + (size_t)b * H,
                                 o_ref, H, out_tol, out_tol, out_mae,
                                 cfg == 0 ? "bn.poison.b8.a4.native"
                                          : "bn.poison.b8.a8.i8");
        }
        free(o_ref);
        free(k_f16);
        free(v_f16);
        free(slot_used);
        bm_transformer_bitnet_free(layer);
    }

    // Edge-case safety: seq_lens == 0, < seq_q, > max_seq_kv, and OOB
    // block_tables >= num_blocks across NATIVE, I8, Q4.
    const bm_sdpa_kv_format fmts[3] = {BM_SDPA_KV_NATIVE, BM_SDPA_KV_I8,
                                       BM_SDPA_KV_Q4};
    for (int fi = 0; fi < 3; fi++) {
        bm_transformer_bitnet_desc desc = {
            .hidden_dim = 256u,
            .intermediate_dim = 512u,
            .heads_q = 4u,
            .heads_kv = 2u,
            .head_dim = 64u,
            .max_seq_len = 64u,
            .eps = 1e-5f,
            .rope_theta = 500000.0f,
            .rope_layout = BM_ROPE_HALF_SPLIT,
            .act_mode = BM_BITNET_A4,
            .has_sub_norm = 1,
        };
        bm_transformer_bitnet_paged_kv_desc pdesc = {
            .batch = 4u,
            .seq_q = 4u,
            .max_seq_kv = 32u,
            .block_size = 16u,
            .num_blocks = 4u,
            .max_blocks_per_seq = 2u,
            .kv_format = fmts[fi],
            .kv_group_size = (fmts[fi] == BM_SDPA_KV_NATIVE) ? 0u : 64u,
            .kv_has_zeros = (fmts[fi] == BM_SDPA_KV_NATIVE) ? 0 : 1,
        };
        BMBitNetTestBundle *bnd = make_bundle(dev, &desc, 0xC800u + (uint32_t)fi);
        bm_transformer_bitnet_weights bw = bundle_weights(bnd, 1);
        bm_transformer_bitnet *layer = NULL;
        CHECK(bm_transformer_bitnet_create((__bridge void *)dev,
                                           (__bridge void *)q, &desc, &layer,
                                           NULL, 0u) == BM_OK);
        BMBitNetPagedKV *pkv = make_paged_kv(dev, &desc, &pdesc, 0);
        uint32_t *sl = pkv.seqLens.contents;
        uint32_t *bt = pkv.blockTables.contents;
        sl[0] = 0u;   // empty sequence
        sl[1] = 2u;   // < seq_q (4)
        sl[2] = 999u; // > max_seq_kv (32), clamped safely
        sl[3] = 20u;  // OOB block_tables[3, *] >= num_blocks (4)
        bt[0] = 0u;
        bt[1] = 1u;
        bt[2] = 1u;
        bt[3] = 2u;
        bt[4] = 2u;
        bt[5] = 3u;
        bt[6] = 99u; // OOB!
        bt[7] = 100u;

        id<MTLBuffer> xb =
            [dev newBufferWithLength:(size_t)4u * 4u * 256u * 2u
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob =
            [dev newBufferWithLength:(size_t)4u * 4u * 256u * 2u
                             options:MTLResourceStorageModeShared];
        fill_f16_range(xb.contents, (size_t)4u * 4u * 256u, 0xC900u, -1.0f,
                       1.0f);
        bm_transformer_bitnet_paged_kv_buffers kvb = paged_kv_bufs(pkv);
        CHECK(bm_transformer_bitnet_paged_run(
                  layer, &bw, &kvb, (__bridge void *)xb, (__bridge void *)ob,
                  &pdesc, NULL) == BM_OK);
        const uint16_t *op = ob.contents;
        for (size_t i = 0u; i < (size_t)4u * 4u * 256u; i++) {
            CHECK(isfinite(f16_to_f32(op[i])));
        }
        bm_transformer_bitnet_free(layer);
    }
}

typedef struct bn_paged_stress_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_transformer_bitnet *shared_layer;
    BMBitNetTestBundle *bundle;
    bm_transformer_bitnet_desc desc;
    bm_sdpa_kv_format fmt;
    int run_contig;
    uint32_t tid;
    int bad;
} bn_paged_stress_arg;

static void *bn_paged_stress_worker(void *varg)
{
    bn_paged_stress_arg *a = varg;
    @autoreleasepool {
        bm_transformer_bitnet_weights bw = bundle_weights(a->bundle, 1);
        const uint32_t H = a->desc.hidden_dim;
        if (a->run_contig) {
            const size_t kv_b = (size_t)a->desc.heads_kv *
                                a->desc.max_seq_len * a->desc.head_dim * 2u;
            id<MTLBuffer> xb =
                [a->dev newBufferWithLength:(size_t)2u * H * 2u
                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> ob =
                [a->dev newBufferWithLength:(size_t)2u * H * 2u
                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> kc =
                [a->dev newBufferWithLength:kv_b
                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> vc =
                [a->dev newBufferWithLength:kv_b
                                    options:MTLResourceStorageModeShared];
            fill_f16_range(xb.contents, (size_t)2u * H, 0xD100u + a->tid, -1.0f,
                           1.0f);
            memset(kc.contents, 0, kv_b);
            memset(vc.contents, 0, kv_b);
            for (int it = 0; it < 4; it++) {
                if (bm_transformer_bitnet_run(
                        a->shared_layer, &bw, (__bridge void *)xb,
                        (__bridge void *)kc, (__bridge void *)vc,
                        (__bridge void *)ob, 2u, 4u, BM_TRANSFORMER_GPU,
                        NULL) != BM_OK) {
                    a->bad++;
                    break;
                }
            }
            return NULL;
        }
        bm_transformer_bitnet_paged_kv_desc pdesc = {
            .batch = 2u,
            .seq_q = (a->tid & 1u) ? 4u : 1u,
            .max_seq_kv = 64u,
            .block_size = 16u,
            .num_blocks = 10u,
            .max_blocks_per_seq = 4u,
            .kv_format = a->fmt,
            .kv_group_size = (a->fmt == BM_SDPA_KV_NATIVE) ? 0u : 64u,
            .kv_has_zeros = (a->fmt == BM_SDPA_KV_NATIVE) ? 0 : 1,
        };
        BMBitNetPagedKV *pkv = make_paged_kv(a->dev, &a->desc, &pdesc, 0);
        fill_shuffled_block_table(pkv.blockTables.contents, 2u, 4u, 10u,
                                  0xD200u + a->tid);
        uint32_t *sl = pkv.seqLens.contents;
        sl[0] = 6u;
        sl[1] = 19u;
        const size_t x_elems = (size_t)pdesc.batch * pdesc.seq_q * H;
        id<MTLBuffer> xb =
            [a->dev newBufferWithLength:x_elems * 2u
                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob =
            [a->dev newBufferWithLength:x_elems * 2u
                                options:MTLResourceStorageModeShared];
        fill_f16_range(xb.contents, x_elems, 0xD300u + a->tid, -1.0f, 1.0f);
        bm_transformer_bitnet_paged_kv_buffers kvb = paged_kv_bufs(pkv);
        if (bm_transformer_bitnet_paged_prepare(a->shared_layer, &pdesc, NULL,
                                                0u) != BM_OK) {
            a->bad++;
            return NULL;
        }
        uint16_t *first_o = malloc(x_elems * 2u);
        for (int it = 0; it < 4; it++) {
            if (bm_transformer_bitnet_paged_run(
                    a->shared_layer, &bw, &kvb, (__bridge void *)xb,
                    (__bridge void *)ob, &pdesc, NULL) != BM_OK) {
                a->bad++;
                break;
            }
            if (it == 0) {
                memcpy(first_o, ob.contents, x_elems * 2u);
            } else if (memcmp(first_o, ob.contents, x_elems * 2u) != 0) {
                a->bad++;
                break;
            }
        }
        free(first_o);
    }
    return NULL;
}

static void test_paged_validation_and_tsan(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    bm_transformer_bitnet_desc desc = {
        .hidden_dim = 256u,
        .intermediate_dim = 512u,
        .heads_q = 4u,
        .heads_kv = 2u,
        .head_dim = 64u,
        .max_seq_len = 64u,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .act_mode = BM_BITNET_A4,
        .has_sub_norm = 1,
    };
    bm_transformer_bitnet_paged_kv_desc pnat = {
        .batch = 2u,
        .seq_q = 2u,
        .max_seq_kv = 64u,
        .block_size = 16u,
        .num_blocks = 10u,
        .max_blocks_per_seq = 4u,
        .kv_format = BM_SDPA_KV_NATIVE,
        .kv_group_size = 0u,
        .kv_has_zeros = 0,
    };
    bm_transformer_bitnet_paged_kv_desc pq4 = pnat;
    pq4.kv_format = BM_SDPA_KV_Q4;
    pq4.kv_group_size = 64u;
    pq4.kv_has_zeros = 1;

    BMBitNetTestBundle *bnd = make_bundle(dev, &desc, 0xD001u);
    bm_transformer_bitnet_weights bw = bundle_weights(bnd, 1);
    bm_transformer_bitnet *layer = NULL;
    CHECK(bm_transformer_bitnet_create((__bridge void *)dev, (__bridge void *)q,
                                       &desc, &layer, NULL, 0u) == BM_OK);

    BMBitNetPagedKV *kn = make_paged_kv(dev, &desc, &pnat, 1);
    BMBitNetPagedKV *kq = make_paged_kv(dev, &desc, &pq4, 1);
    id<MTLBuffer> xb =
        [dev newBufferWithLength:(size_t)4u * 256u * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> ob =
        [dev newBufferWithLength:(size_t)4u * 256u * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> tiny =
        [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];

    bm_transformer_bitnet_paged_kv_buffers bn = paged_kv_bufs(kn);
    bm_transformer_bitnet_paged_kv_buffers bq = paged_kv_bufs(kq);

    // NULLs and undersized buffers
    CHECK(bm_transformer_bitnet_paged_prepare(NULL, &pnat, NULL, 0u) ==
          BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_paged_prepare(layer, NULL, NULL, 0u) ==
          BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_paged_encode(
              layer, NULL, &bw, &bn, (__bridge void *)xb, (__bridge void *)ob,
              &pnat) == BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_paged_run(NULL, &bw, &bn, (__bridge void *)xb,
                                          (__bridge void *)ob, &pnat,
                                          NULL) == BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_paged_run(layer, NULL, &bn, (__bridge void *)xb,
                                          (__bridge void *)ob, &pnat,
                                          NULL) == BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, NULL, (__bridge void *)xb,
                                          (__bridge void *)ob, &pnat,
                                          NULL) == BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bn,
                                          (__bridge void *)tiny,
                                          (__bridge void *)ob, &pnat,
                                          NULL) == BM_ERR_ARG);
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bn, (__bridge void *)xb,
                                          (__bridge void *)tiny, &pnat,
                                          NULL) == BM_ERR_ARG);

    bm_transformer_bitnet_paged_kv_buffers bad = bn;
    bad.k_cache = (__bridge void *)tiny;
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bad, (__bridge void *)xb,
                                          (__bridge void *)ob, &pnat,
                                          NULL) == BM_ERR_ARG);
    bad = bn;
    bad.block_tables = (__bridge void *)tiny;
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bad, (__bridge void *)xb,
                                          (__bridge void *)ob, &pnat,
                                          NULL) == BM_ERR_ARG);
    bad = bn;
    bad.seq_lens = (__bridge void *)tiny;
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bad, (__bridge void *)xb,
                                          (__bridge void *)ob, &pnat,
                                          NULL) == BM_ERR_ARG);
    bad = bn;
    bad.pos_offsets = (__bridge void *)tiny;
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bad, (__bridge void *)xb,
                                          (__bridge void *)ob, &pnat,
                                          NULL) == BM_ERR_ARG);
    bad = bn;
    bad.k_scales = bq.k_scales; // forbidden on NATIVE
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bad, (__bridge void *)xb,
                                          (__bridge void *)ob, &pnat,
                                          NULL) == BM_ERR_ARG);

    // Missing/undersized scales & zeros on Q4 affine, and forbidden zeros when
    // kv_has_zeros == 0
    bad = bq;
    bad.k_scales = NULL;
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bad, (__bridge void *)xb,
                                          (__bridge void *)ob, &pq4,
                                          NULL) == BM_ERR_ARG);
    bad = bq;
    bad.v_scales = (__bridge void *)tiny;
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bad, (__bridge void *)xb,
                                          (__bridge void *)ob, &pq4,
                                          NULL) == BM_ERR_ARG);
    bad = bq;
    bad.k_zeros = NULL;
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bad, (__bridge void *)xb,
                                          (__bridge void *)ob, &pq4,
                                          NULL) == BM_ERR_ARG);
    bad = bq;
    bad.v_zeros = (__bridge void *)tiny;
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bad, (__bridge void *)xb,
                                          (__bridge void *)ob, &pq4,
                                          NULL) == BM_ERR_ARG);

    bm_transformer_bitnet_paged_kv_desc pq4_sym = pq4;
    pq4_sym.kv_has_zeros = 0;
    CHECK(bm_transformer_bitnet_paged_run(layer, &bw, &bq, (__bridge void *)xb,
                                          (__bridge void *)ob, &pq4_sym,
                                          NULL) == BM_ERR_ARG);

    // MTLStorageModePrivate acceptance across all paged buffers (including
    // private pos_offsets -> grows RoPE table to desc.max_seq_len)
    {
        id<MTLBuffer> px =
            [dev newBufferWithLength:(size_t)4u * 256u * 2u
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> po =
            [dev newBufferWithLength:(size_t)4u * 256u * 2u
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pk =
            [dev newBufferWithLength:kq.plan.k_cache_bytes
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pv =
            [dev newBufferWithLength:kq.plan.v_cache_bytes
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pks =
            [dev newBufferWithLength:kq.plan.k_scale_bytes
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pvs =
            [dev newBufferWithLength:kq.plan.v_scale_bytes
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pkz =
            [dev newBufferWithLength:kq.plan.k_zero_bytes
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pvz =
            [dev newBufferWithLength:kq.plan.v_zero_bytes
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pbt =
            [dev newBufferWithLength:kq.plan.block_table_bytes
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> psl =
            [dev newBufferWithLength:kq.plan.seq_lens_bytes
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> ppo =
            [dev newBufferWithLength:2u * sizeof(uint32_t)
                             options:MTLResourceStorageModePrivate];
        // Initialize private metadata via blit from valid shared buffers
        ((uint32_t *)kq.seqLens.contents)[0] = 4u;
        ((uint32_t *)kq.seqLens.contents)[1] = 6u;
        ((uint32_t *)kq.posOffsets.contents)[0] = 10u;
        ((uint32_t *)kq.posOffsets.contents)[1] = 20u;
        id<MTLCommandBuffer> bcb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
        [blit copyFromBuffer:kq.blockTables
                 sourceOffset:0
                     toBuffer:pbt
            destinationOffset:0
                         size:kq.plan.block_table_bytes];
        [blit copyFromBuffer:kq.seqLens
                 sourceOffset:0
                     toBuffer:psl
            destinationOffset:0
                         size:kq.plan.seq_lens_bytes];
        [blit copyFromBuffer:kq.posOffsets
                 sourceOffset:0
                     toBuffer:ppo
            destinationOffset:0
                         size:2u * sizeof(uint32_t)];
        [blit endEncoding];
        [bcb commit];
        [bcb waitUntilCompleted];
        bm_transformer_bitnet_paged_kv_buffers priv_kv = {
            .k_cache = (__bridge void *)pk,
            .v_cache = (__bridge void *)pv,
            .k_scales = (__bridge void *)pks,
            .v_scales = (__bridge void *)pvs,
            .k_zeros = (__bridge void *)pkz,
            .v_zeros = (__bridge void *)pvz,
            .block_tables = (__bridge void *)pbt,
            .seq_lens = (__bridge void *)psl,
            .pos_offsets = (__bridge void *)ppo,
        };
        CHECK(bm_transformer_bitnet_paged_run(
                  layer, &bw, &priv_kv, (__bridge void *)px,
                  (__bridge void *)po, &pq4, NULL) == BM_OK);
    }

    // 4-thread concurrent shared-handle TSan stress mixing paged NATIVE/I8/Q4
    // and contiguous GPU runs on ONE shared bm_transformer_bitnet * handle.
    pthread_t th[4];
    bn_paged_stress_arg args[4] = {
        {dev, q, layer, bnd, desc, BM_SDPA_KV_NATIVE, 0, 0u, 0},
        {dev, q, layer, bnd, desc, BM_SDPA_KV_I8, 0, 1u, 0},
        {dev, q, layer, bnd, desc, BM_SDPA_KV_Q4, 0, 2u, 0},
        {dev, q, layer, bnd, desc, BM_SDPA_KV_NATIVE, 1, 3u, 0},
    };
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&th[i], NULL, bn_paged_stress_worker, &args[i]) ==
              0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].bad == 0);
    }

    bm_transformer_bitnet_free(layer);
}

static void run_hw_tests(void)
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

        test_tiefree_and_zero_rows(dev, q);
        test_matrix_configs(dev, q);
        test_autoregressive_equivalence(dev, q);
        test_gpu_vs_hetero_parity(dev, q);
        test_two_layer_stacked_encode(dev, q);
        test_strided_kv_poison(dev, q);
        test_mpsgraph_parity_case(dev, q, BM_BITNET_A8, 0, 1u, 64u,
                                  "mpsgraph A8 decode no-sub");
        test_mpsgraph_parity_case(dev, q, BM_BITNET_A8, 1, 16u, 16u,
                                  "mpsgraph A8 prefill sub");
        test_mpsgraph_parity_case(dev, q, BM_BITNET_A4, 0, 1u, 64u,
                                  "mpsgraph A4 decode no-sub");
        test_mpsgraph_parity_case(dev, q, BM_BITNET_A4, 1, 16u, 16u,
                                  "mpsgraph A4 prefill sub");
        test_buffer_validation_strict(dev, q);
        test_concurrency_stress(dev, q);
        test_paged_native_vs_contiguous(dev, q);
        test_paged_quant_bitexact_and_ng1(dev, q);
        test_paged_heterogeneous_poison_and_oob(dev, q);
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
