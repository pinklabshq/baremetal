// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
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
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw_tests();
    } else {
        test_desc_validation();
        test_concat_weights();
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
