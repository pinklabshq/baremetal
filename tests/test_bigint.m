// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/bigint.h>

static int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_fail++;                                                          \
        }                                                                      \
    } while (0)

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static void fill_rand_u32(uint32_t *dst, size_t n, uint64_t *rng)
{
    for (size_t i = 0u; i < n; i++) dst[i] = (uint32_t)splitmix64(rng);
}

// ---------------------------------------------------------------------------
// Independent Pure-C Reference Primitives (Zero Shared Code With Engine)
// ---------------------------------------------------------------------------

static int ref_cmp(const uint32_t *a, uint32_t na, const uint32_t *b,
                   uint32_t nb)
{
    while (na > 0u && a[na - 1u] == 0u) na--;
    while (nb > 0u && b[nb - 1u] == 0u) nb--;
    if (na != nb) return na > nb ? 1 : -1;
    for (uint32_t i = na; i > 0u; i--) {
        if (a[i - 1u] != b[i - 1u]) return a[i - 1u] > b[i - 1u] ? 1 : -1;
    }
    return 0;
}

static void ref_mul(const uint32_t *a, uint32_t na, const uint32_t *b,
                    uint32_t nb, uint32_t *out)
{
    memset(out, 0, (size_t)(na + nb) * sizeof(uint32_t));
    for (uint32_t i = 0u; i < na; i++) {
        uint64_t c = 0ull;
        const uint64_t ai = a[i];
        for (uint32_t j = 0u; j < nb; j++) {
            c += ai * (uint64_t)b[j] + (uint64_t)out[i + j];
            out[i + j] = (uint32_t)c;
            c >>= 32;
        }
        uint32_t k = i + nb;
        while (c != 0ull && k < na + nb) {
            c += (uint64_t)out[k];
            out[k] = (uint32_t)c;
            c >>= 32;
            k++;
        }
    }
}

static uint32_t ref_add(uint32_t *dst, const uint32_t *a, uint32_t na,
                        const uint32_t *b, uint32_t nb, uint32_t nd)
{
    uint64_t c = 0ull;
    for (uint32_t i = 0u; i < nd; i++) {
        c += (i < na ? (uint64_t)a[i] : 0ull) +
             (i < nb ? (uint64_t)b[i] : 0ull);
        dst[i] = (uint32_t)c;
        c >>= 32;
    }
    return (uint32_t)c;
}

static uint32_t ref_sub(uint32_t *dst, const uint32_t *a, uint32_t na,
                        const uint32_t *b, uint32_t nb, uint32_t nd)
{
    uint64_t br = 0ull;
    for (uint32_t i = 0u; i < nd; i++) {
        const uint64_t av = (i < na ? (uint64_t)a[i] : 0ull);
        const uint64_t bv = (i < nb ? (uint64_t)b[i] : 0ull) + br;
        dst[i] = (uint32_t)(av - bv);
        br = (av < bv) ? 1ull : 0ull;
    }
    return (uint32_t)br;
}

// Bitwise long division reference (completely independent of Knuth / Newton)
static void ref_divrem(const uint32_t *a, uint32_t na, const uint32_t *b,
                       uint32_t nb, uint32_t *q, uint32_t *r)
{
    memset(q, 0, (size_t)na * 4u);
    memset(r, 0, (size_t)nb * 4u);
    uint32_t ea = na;
    while (ea > 0u && a[ea - 1u] == 0u) ea--;
    if (ea == 0u) return;
    uint32_t *rem = (uint32_t *)calloc((size_t)nb + 2u, 4u);
    const uint32_t bits = ea * 32u;
    for (int32_t bi = (int32_t)bits - 1; bi >= 0; bi--) {
        uint32_t bit = (a[(uint32_t)bi >> 5] >> ((uint32_t)bi & 31u)) & 1u;
        uint32_t c = bit;
        for (uint32_t i = 0u; i <= nb; i++) {
            uint32_t v = rem[i];
            rem[i] = (v << 1) | c;
            c = v >> 31;
        }
        if (ref_cmp(rem, nb + 1u, b, nb) >= 0) {
            ref_sub(rem, rem, nb + 1u, b, nb, nb + 1u);
            q[(uint32_t)bi >> 5] |= 1u << ((uint32_t)bi & 31u);
        }
    }
    memcpy(r, rem, (size_t)nb * 4u);
    free(rem);
}

// Independent binary square-and-multiply modular exponentiation reference
static void ref_modexp(const uint32_t *a, const uint32_t *e, const uint32_t *m,
                       uint32_t *out, uint32_t w)
{
    uint32_t *acc = (uint32_t *)calloc(w, 4u);
    uint32_t *base = (uint32_t *)calloc(w, 4u);
    uint32_t *prod = (uint32_t *)calloc(2u * w, 4u);
    uint32_t *qtmp = (uint32_t *)calloc(2u * w, 4u);
    uint32_t *rtmp = (uint32_t *)calloc(w, 4u);
    // acc = 1 mod m
    uint32_t one = 1u;
    ref_divrem(&one, 1u, m, w, qtmp, acc);
    // base = a mod m
    ref_divrem(a, w, m, w, qtmp, base);
    for (uint32_t bit = 0u; bit < w * 32u; bit++) {
        if (((e[bit >> 5] >> (bit & 31u)) & 1u) != 0u) {
            ref_mul(acc, w, base, w, prod);
            ref_divrem(prod, 2u * w, m, w, qtmp, acc);
        }
        ref_mul(base, w, base, w, prod);
        ref_divrem(prod, 2u * w, m, w, qtmp, base);
    }
    memcpy(out, acc, (size_t)w * 4u);
    free(acc);
    free(base);
    free(prod);
    free(qtmp);
    free(rtmp);
}

// Independent classic Euclidean GCD reference using ref_divrem
static void ref_gcd(const uint32_t *a, const uint32_t *b, uint32_t *g,
                    uint32_t w)
{
    uint32_t *u = (uint32_t *)malloc((size_t)w * 4u);
    uint32_t *v = (uint32_t *)malloc((size_t)w * 4u);
    uint32_t *q = (uint32_t *)malloc((size_t)w * 4u);
    uint32_t *r = (uint32_t *)malloc((size_t)w * 4u);
    memcpy(u, a, (size_t)w * 4u);
    memcpy(v, b, (size_t)w * 4u);
    uint32_t zero = 0u;
    while (ref_cmp(v, w, &zero, 1u) != 0) {
        ref_divrem(u, w, v, w, q, r);
        memcpy(u, v, (size_t)w * 4u);
        memcpy(v, r, (size_t)w * 4u);
    }
    memcpy(g, u, (size_t)w * 4u);
    free(u);
    free(v);
    free(q);
    free(r);
}

// ---------------------------------------------------------------------------
// Non-HW Test Cases
// ---------------------------------------------------------------------------

static void test_helpers_and_validation(void)
{
    CHECK(bm_bigint_mul_out_limbs(0u, 5u) == 0u, "mul_out_limbs(0,5)");
    CHECK(bm_bigint_mul_out_limbs(10u, 20u) == 30u, "mul_out_limbs(10,20)");
    CHECK(bm_bigint_mul_out_limbs(BM_BIGINT_MAX_MUL_LIMBS + 1u, 1u) == 0u,
          "mul_out_limbs ovf");
    CHECK(bm_bigint_divrem_q_limbs(16u, 8u) == 16u, "divrem_q_limbs");
    CHECK(bm_bigint_divrem_r_limbs(16u, 8u) == 8u, "divrem_r_limbs");
    CHECK(bm_bigint_divrem_q_limbs(0u, 8u) == 0u, "divrem_q_limbs(0)");
    CHECK(bm_bigint_isqrt_s_limbs(1u) == 1u, "isqrt_s(1)");
    CHECK(bm_bigint_isqrt_s_limbs(2u) == 1u, "isqrt_s(2)");
    CHECK(bm_bigint_isqrt_s_limbs(3u) == 2u, "isqrt_s(3)");
    CHECK(bm_bigint_isqrt_r_limbs(2u) == 2u, "isqrt_r(2)");
    CHECK(bm_bigint_isqrt_r_limbs(0u) == 0u, "isqrt_r(0)");

    bm_bigint_params p_ok = {0u, 0u};
    bm_bigint_params p_tbad = {BM_BIGINT_MAX_THREADS + 1u, 0u};
    bm_bigint_params p_fbad = {0u, 2u};
    bm_bigint_params p_bpsw = {4u, BM_BIGINT_FLAG_BPSW};
    CHECK(bm_bigint_params_check(NULL, 0u) == BM_OK, "params NULL");
    CHECK(bm_bigint_params_check(&p_ok, 0u) == BM_OK, "params ok");
    CHECK(bm_bigint_params_check(&p_tbad, 0u) == BM_ERR_RANGE, "params tbad");
    CHECK(bm_bigint_params_check(&p_fbad, BM_BIGINT_FLAG_BPSW) == BM_ERR_RANGE,
          "params fbad");
    CHECK(bm_bigint_params_check(&p_bpsw, 0u) == BM_ERR_RANGE,
          "params bpsw disallowed");
    CHECK(bm_bigint_params_check(&p_bpsw, BM_BIGINT_FLAG_BPSW) == BM_OK,
          "params bpsw ok");

    uint32_t buf[64] = {1u};
    uint8_t out8[64] = {0};
    // NULL / zero / range / overlap checks across all 6 CPU functions
    CHECK(bm_cpu_bigint_mul_u32(NULL, 4u, buf, 4u, buf + 8, 1u, NULL, NULL) ==
              BM_ERR_ARG,
          "mul NULL a");
    CHECK(bm_cpu_bigint_mul_u32(buf, 0u, buf, 4u, buf + 8, 1u, NULL, NULL) ==
              BM_ERR_ARG,
          "mul n_a=0");
    CHECK(bm_cpu_bigint_mul_u32(buf, BM_BIGINT_MAX_MUL_LIMBS + 1u, buf, 1u,
                                buf + 8, 1u, NULL, NULL) == BM_ERR_RANGE,
          "mul range");
    CHECK(bm_cpu_bigint_mul_u32(buf, 4u, buf + 4, 4u, buf + 2, 1u, NULL,
                                NULL) == BM_ERR_ARG,
          "mul overlap");
    CHECK(bm_cpu_bigint_divrem_u32(buf, 4u, buf + 4, 4u, buf + 8, buf + 8, NULL,
                                   NULL) == BM_ERR_ARG,
          "divrem q/r overlap");
    uint32_t z4[4] = {0, 0, 0, 0};
    CHECK(bm_cpu_bigint_divrem_u32(buf, 4u, z4, 4u, buf + 8, buf + 16, NULL,
                                   NULL) == BM_ERR_RANGE,
          "divrem b==0");
    CHECK(bm_cpu_bigint_isqrt_u32(buf, 4u, buf, NULL, NULL, NULL) == BM_ERR_ARG,
          "isqrt overlap");
    CHECK(bm_cpu_bigint_isqrt_u32(buf, BM_BIGINT_MAX_ISQRT_LIMBS + 1u, buf + 8,
                                  NULL, NULL, NULL) == BM_ERR_RANGE,
          "isqrt range");
    CHECK(bm_cpu_bigint_modexp_u32(buf, buf, buf, buf + 16, 1u, 15u, NULL,
                                   NULL) == BM_ERR_RANGE,
          "modexp bad width");
    uint32_t even_m[16] = {2u};
    CHECK(bm_cpu_bigint_modexp_u32(buf, buf, even_m, buf + 16, 1u, 16u, NULL,
                                   NULL) == BM_ERR_RANGE,
          "modexp even m");
    CHECK(bm_cpu_bigint_gcd_u32(buf, buf, buf + 16, NULL, 1u, 3u, NULL, NULL) ==
              BM_ERR_RANGE,
          "gcd w<4");
    CHECK(bm_cpu_bigint_gcd_u32(buf, buf, buf + 16, buf + 16, 1u, 4u, NULL,
                                NULL) == BM_ERR_ARG,
          "gcd g/inv overlap");
    CHECK(bm_cpu_bigint_is_prime_u32(buf, out8, 1u, 1u, 0u, NULL, NULL) ==
              BM_ERR_RANGE,
          "prime w<2");
    CHECK(bm_cpu_bigint_is_prime_u32(buf, out8, 1u, 4u,
                                     BM_BIGINT_PRIME_MAX_WITNESSES + 1u, NULL,
                                     NULL) == BM_ERR_RANGE,
          "prime wit>64");
}

static void test_cpu_mul(void)
{
    uint64_t rng = 0x1122334455667788ull;
    const uint32_t shapes[][3] = {
        {1, 1, 1},       {3, 5, 1},       {16, 16, 17},    {33, 65, 1},
        {64, 64, 1},     {128, 128, 7},   {257, 513, 1},   {1024, 1024, 3},
        {2048, 2048, 1}, {1, 513, 1},     {513, 1, 1},     {3000, 1500, 1},
    };
    for (size_t s = 0u; s < sizeof shapes / sizeof shapes[0]; s++) {
        const uint32_t na = shapes[s][0];
        const uint32_t nb = shapes[s][1];
        const uint32_t batch = shapes[s][2];
        const uint32_t no = na + nb;
        uint32_t *a = (uint32_t *)malloc((size_t)batch * na * 4u);
        uint32_t *b = (uint32_t *)malloc((size_t)batch * nb * 4u);
        uint32_t *o_got = (uint32_t *)malloc((size_t)batch * no * 4u);
        uint32_t *o_1t = (uint32_t *)malloc((size_t)batch * no * 4u);
        uint32_t *o_ref = (uint32_t *)malloc((size_t)no * 4u);
        fill_rand_u32(a, (size_t)batch * na, &rng);
        fill_rand_u32(b, (size_t)batch * nb, &rng);
        bm_bigint_info info;
        bm_status st =
            bm_cpu_bigint_mul_u32(a, na, b, nb, o_got, batch, NULL, &info);
        CHECK(st == BM_OK, "mul shape %zu st=%d", s, (int)st);
        CHECK(info.cpu_items == batch, "mul info items");
        bm_bigint_params p1 = {1u, 0u};
        st = bm_cpu_bigint_mul_u32(a, na, b, nb, o_1t, batch, &p1, NULL);
        CHECK(st == BM_OK && memcmp(o_got, o_1t, (size_t)batch * no * 4u) == 0,
              "mul 1T==MT shape %zu", s);
        for (uint32_t bi = 0u; bi < batch; bi++) {
            ref_mul(a + bi * na, na, b + bi * nb, nb, o_ref);
            CHECK(memcmp(o_got + bi * no, o_ref, (size_t)no * 4u) == 0,
                  "mul ref mismatch shape %zu item %u", s, bi);
        }
        // Squaring fast path (b == a && nb == na)
        if (na == nb) {
            st = bm_cpu_bigint_mul_u32(a, na, a, na, o_got, batch, NULL, NULL);
            CHECK(st == BM_OK, "sq shape %zu", s);
            for (uint32_t bi = 0u; bi < batch; bi++) {
                ref_mul(a + bi * na, na, a + bi * na, na, o_ref);
                CHECK(memcmp(o_got + bi * no, o_ref, (size_t)no * 4u) == 0,
                      "sq ref mismatch shape %zu item %u", s, bi);
            }
        }
        free(a);
        free(b);
        free(o_got);
        free(o_1t);
        free(o_ref);
    }

    // Carry-chain stress: (2^(32*L) - 1)^2 = 2^(64*L) - 2^(32*L + 1) + 1
    // Limbs: out[0] = 1, out[1..L-1] = 0, out[L] = 0xFFFFFFFE,
    //        out[L+1..2L-1] = 0xFFFFFFFF
    const uint32_t carry_lens[] = {1, 16, 64, 256, 2048, 4096, 8192, 65536};
    for (size_t ci = 0u; ci < sizeof carry_lens / sizeof carry_lens[0]; ci++) {
        const uint32_t L = carry_lens[ci];
        uint32_t *a = (uint32_t *)malloc((size_t)L * 4u);
        uint32_t *o = (uint32_t *)malloc((size_t)(2u * L) * 4u);
        memset(a, 0xFF, (size_t)L * 4u);
        bm_status st = bm_cpu_bigint_mul_u32(a, L, a, L, o, 1u, NULL, NULL);
        CHECK(st == BM_OK, "carry sq L=%u", L);
        int ok = (o[0] == 1u && o[L] == 0xFFFFFFFEu);
        for (uint32_t i = 1u; i < L && ok; i++) {
            if (o[i] != 0u) ok = 0;
        }
        for (uint32_t i = L + 1u; i < 2u * L && ok; i++) {
            if (o[i] != 0xFFFFFFFFu) ok = 0;
        }
        CHECK(ok, "carry chain (beta^L-1)^2 failed at L=%u", L);
        // Also test non-squaring path a * b with distinct pointers!
        uint32_t *b = (uint32_t *)malloc((size_t)L * 4u);
        memcpy(b, a, (size_t)L * 4u);
        uint32_t *o2 = (uint32_t *)malloc((size_t)(2u * L) * 4u);
        st = bm_cpu_bigint_mul_u32(a, L, b, L, o2, 1u, NULL, NULL);
        CHECK(st == BM_OK && memcmp(o, o2, (size_t)(2u * L) * 4u) == 0,
              "carry mul a*b == a^2 at L=%u", L);
        free(a);
        free(b);
        free(o);
        free(o2);
    }

    // Algebraic identities on Four-Step NTT sizes: a*(b+c) == a*b + a*c
    {
        const uint32_t L = 4096u;
        uint32_t *a = (uint32_t *)malloc((size_t)L * 4u);
        uint32_t *b = (uint32_t *)malloc((size_t)L * 4u);
        uint32_t *c = (uint32_t *)malloc((size_t)L * 4u);
        uint32_t *bc = (uint32_t *)malloc((size_t)(L + 1u) * 4u);
        uint32_t *lhs = (uint32_t *)malloc((size_t)(2u * L + 1u) * 4u);
        uint32_t *ab = (uint32_t *)malloc((size_t)(2u * L) * 4u);
        uint32_t *ac = (uint32_t *)malloc((size_t)(2u * L) * 4u);
        uint32_t *rhs = (uint32_t *)malloc((size_t)(2u * L + 1u) * 4u);
        fill_rand_u32(a, L, &rng);
        fill_rand_u32(b, L, &rng);
        fill_rand_u32(c, L, &rng);
        ref_add(bc, b, L, c, L, L + 1u);
        CHECK(bm_cpu_bigint_mul_u32(a, L, bc, L + 1u, lhs, 1u, NULL, NULL) ==
                  BM_OK,
              "distrib lhs");
        CHECK(bm_cpu_bigint_mul_u32(a, L, b, L, ab, 1u, NULL, NULL) == BM_OK,
              "distrib ab");
        CHECK(bm_cpu_bigint_mul_u32(a, L, c, L, ac, 1u, NULL, NULL) == BM_OK,
              "distrib ac");
        ref_add(rhs, ab, 2u * L, ac, 2u * L, 2u * L + 1u);
        CHECK(memcmp(lhs, rhs, (size_t)(2u * L + 1u) * 4u) == 0,
              "a*(b+c) == a*b + a*c at L=4096");
        // Commutativity a*b == b*a
        uint32_t *ba = (uint32_t *)malloc((size_t)(2u * L) * 4u);
        CHECK(bm_cpu_bigint_mul_u32(b, L, a, L, ba, 1u, NULL, NULL) == BM_OK,
              "commut ba");
        CHECK(memcmp(ab, ba, (size_t)(2u * L) * 4u) == 0,
              "a*b == b*a at L=4096");
        free(a);
        free(b);
        free(c);
        free(bc);
        free(lhs);
        free(ab);
        free(ac);
        free(rhs);
        free(ba);
    }
}

static void verify_divrem_identity(const uint32_t *a, uint32_t na,
                                   const uint32_t *b, uint32_t nb,
                                   const uint32_t *q, const uint32_t *r,
                                   const char *tag)
{
    CHECK(ref_cmp(r, nb, b, nb) < 0, "%s: r >= b", tag);
    uint32_t *qb = (uint32_t *)malloc((size_t)(na + nb) * 4u);
    uint32_t *sum = (uint32_t *)malloc((size_t)(na + nb + 1u) * 4u);
    CHECK(bm_cpu_bigint_mul_u32(q, na, b, nb, qb, 1u, NULL, NULL) == BM_OK,
          "%s: mul q*b", tag);
    ref_add(sum, qb, na + nb, r, nb, na + nb + 1u);
    CHECK(ref_cmp(sum, na + nb + 1u, a, na) == 0, "%s: q*b + r != a", tag);
    free(qb);
    free(sum);
}

static void test_cpu_divrem(void)
{
    uint64_t rng = 0x2233445566778899ull;
    // Small sizes against independent bitwise long division
    const uint32_t small[][2] = {{1, 1},   {4, 1},   {8, 3},   {16, 8},
                                 {32, 17}, {64, 32}, {100, 50}};
    for (size_t s = 0u; s < sizeof small / sizeof small[0]; s++) {
        const uint32_t na = small[s][0], nb = small[s][1];
        uint32_t *a = (uint32_t *)malloc((size_t)na * 4u);
        uint32_t *b = (uint32_t *)malloc((size_t)nb * 4u);
        uint32_t *q = (uint32_t *)malloc((size_t)na * 4u);
        uint32_t *r = (uint32_t *)malloc((size_t)nb * 4u);
        uint32_t *qr = (uint32_t *)malloc((size_t)na * 4u);
        uint32_t *rr = (uint32_t *)malloc((size_t)nb * 4u);
        fill_rand_u32(a, na, &rng);
        fill_rand_u32(b, nb, &rng);
        b[nb - 1u] |= 1u;
        CHECK(bm_cpu_bigint_divrem_u32(a, na, b, nb, q, r, NULL, NULL) == BM_OK,
              "divrem small %zu", s);
        ref_divrem(a, na, b, nb, qr, rr);
        CHECK(memcmp(q, qr, (size_t)na * 4u) == 0, "divrem small q %zu", s);
        CHECK(memcmp(r, rr, (size_t)nb * 4u) == 0, "divrem small r %zu", s);
        free(a);
        free(b);
        free(q);
        free(r);
        free(qr);
        free(rr);
    }

    // Large Newton-Raphson shapes + adversarial divisors + padded b == 1
    const uint32_t large[][2] = {
        {130, 65},   {256, 128},  {512, 256},  {1024, 128},
        {2048, 1024}, {4096, 2048}, {8192, 4096}, {200, 300}};
    for (size_t s = 0u; s < sizeof large / sizeof large[0]; s++) {
        const uint32_t na = large[s][0], nb = large[s][1];
        uint32_t *a = (uint32_t *)malloc((size_t)na * 4u);
        uint32_t *b = (uint32_t *)malloc((size_t)nb * 4u);
        uint32_t *q = (uint32_t *)malloc((size_t)na * 4u);
        uint32_t *r = (uint32_t *)malloc((size_t)nb * 4u);
        // Random full-width
        fill_rand_u32(a, na, &rng);
        fill_rand_u32(b, nb, &rng);
        b[nb - 1u] |= 1u;
        CHECK(bm_cpu_bigint_divrem_u32(a, na, b, nb, q, r, NULL, NULL) == BM_OK,
              "divrem large %zu", s);
        verify_divrem_identity(a, na, b, nb, q, r, "divrem-rand");
        // Adversarial divisor: 2^(32*nb - 1) + 2^(32*(nb/2)) - 1
        memset(a, 0xFF, (size_t)na * 4u);
        memset(b, 0, (size_t)nb * 4u);
        b[nb - 1u] = 0x80000000u;
        for (uint32_t i = 0u; i < nb / 2u; i++) b[i] = 0xFFFFFFFFu;
        CHECK(bm_cpu_bigint_divrem_u32(a, na, b, nb, q, r, NULL, NULL) == BM_OK,
              "divrem adv %zu", s);
        verify_divrem_identity(a, na, b, nb, q, r, "divrem-adv");
        // Padded b = 1 (quotient occupies full n_a limbs!)
        memset(b, 0, (size_t)nb * 4u);
        b[0] = 1u;
        fill_rand_u32(a, na, &rng);
        CHECK(bm_cpu_bigint_divrem_u32(a, na, b, nb, q, r, NULL, NULL) == BM_OK,
              "divrem b==1 %zu", s);
        CHECK(memcmp(q, a, (size_t)na * 4u) == 0, "divrem b==1 q==a");
        uint32_t zero = 0u;
        CHECK(ref_cmp(r, nb, &zero, 1u) == 0, "divrem b==1 r==0");
        free(a);
        free(b);
        free(q);
        free(r);
    }
}

static void verify_isqrt_identity(const uint32_t *a, uint32_t na,
                                  const uint32_t *s, const uint32_t *r,
                                  const char *tag)
{
    const uint32_t ns = bm_bigint_isqrt_s_limbs(na);
    const uint32_t nr = bm_bigint_isqrt_r_limbs(na);
    uint32_t *s2 = (uint32_t *)malloc((size_t)(2u * ns) * 4u);
    CHECK(bm_cpu_bigint_mul_u32(s, ns, s, ns, s2, 1u, NULL, NULL) == BM_OK,
          "%s: s^2", tag);
    CHECK(ref_cmp(s2, 2u * ns, a, na) <= 0, "%s: s^2 > a", tag);
    // Check 2*s + 1 > a - s^2
    uint32_t *two_s1 = (uint32_t *)calloc((size_t)(ns + 1u), 4u);
    uint32_t c = 1u;
    for (uint32_t i = 0u; i < ns; i++) {
        two_s1[i] = (s[i] << 1) | c;
        c = s[i] >> 31;
    }
    two_s1[ns] = c;
    uint32_t *diff = (uint32_t *)malloc((size_t)na * 4u);
    ref_sub(diff, a, na, s2, 2u * ns, na);
    CHECK(ref_cmp(diff, na, two_s1, ns + 1u) < 0, "%s: a - s^2 >= 2*s+1", tag);
    if (r != NULL) {
        CHECK(ref_cmp(r, nr, diff, na) == 0, "%s: r != a - s^2", tag);
    }
    free(s2);
    free(two_s1);
    free(diff);
}

static void test_cpu_isqrt(void)
{
    uint64_t rng = 0x33445566778899AAull;
    const uint32_t lens[] = {1, 2, 3, 4, 63, 64, 65, 128, 257, 1024, 4096};
    for (size_t li = 0u; li < sizeof lens / sizeof lens[0]; li++) {
        const uint32_t na = lens[li];
        const uint32_t ns = bm_bigint_isqrt_s_limbs(na);
        const uint32_t nr = bm_bigint_isqrt_r_limbs(na);
        uint32_t *a = (uint32_t *)calloc(na, 4u);
        uint32_t *s = (uint32_t *)malloc((size_t)ns * 4u);
        uint32_t *r = (uint32_t *)malloc((size_t)nr * 4u);
        // Zero
        CHECK(bm_cpu_bigint_isqrt_u32(a, na, s, r, NULL, NULL) == BM_OK,
              "isqrt 0 na=%u", na);
        verify_isqrt_identity(a, na, s, r, "isqrt-0");
        // All 0xFFFFFFFF (forces max remainder = 2*s, testing ((na+1)/2)+1!)
        memset(a, 0xFF, (size_t)na * 4u);
        CHECK(bm_cpu_bigint_isqrt_u32(a, na, s, r, NULL, NULL) == BM_OK,
              "isqrt max na=%u", na);
        verify_isqrt_identity(a, na, s, r, "isqrt-max");
        // Random
        fill_rand_u32(a, na, &rng);
        CHECK(bm_cpu_bigint_isqrt_u32(a, na, s, r, NULL, NULL) == BM_OK,
              "isqrt rand na=%u", na);
        verify_isqrt_identity(a, na, s, r, "isqrt-rand");
        // Exact square boundary (2^(16*na) - 1)^2, +0, -1, +1
        if (na >= 2u) {
            uint32_t *root = (uint32_t *)calloc(ns, 4u);
            root[ns - 1u] = ((na & 1u) != 0u) ? 0x4000u : 0x40000000u;
            uint32_t *sq = (uint32_t *)malloc((size_t)(2u * ns) * 4u);
            CHECK(bm_cpu_bigint_mul_u32(root, ns, root, ns, sq, 1u, NULL,
                                        NULL) == BM_OK,
                  "isqrt sq build");
            memcpy(a, sq, (size_t)na * 4u);
            CHECK(bm_cpu_bigint_isqrt_u32(a, na, s, r, NULL, NULL) == BM_OK,
                  "isqrt exact sq");
            verify_isqrt_identity(a, na, s, r, "isqrt-exact");
            uint32_t one = 1u;
            ref_sub(a, sq, na, &one, 1u, na);
            CHECK(bm_cpu_bigint_isqrt_u32(a, na, s, r, NULL, NULL) == BM_OK,
                  "isqrt sq-1");
            verify_isqrt_identity(a, na, s, r, "isqrt-sq-1");
            ref_add(a, sq, na, &one, 1u, na);
            CHECK(bm_cpu_bigint_isqrt_u32(a, na, s, NULL, NULL, NULL) == BM_OK,
                  "isqrt sq+1 NULL r");
            verify_isqrt_identity(a, na, s, NULL, "isqrt-sq+1");
            free(root);
            free(sq);
        }
        free(a);
        free(s);
        free(r);
    }
}

static void test_cpu_modexp(void)
{
    uint64_t rng = 0x445566778899AABBull;
    const uint32_t widths[4] = {16u, 32u, 64u, 128u};
    for (int wi = 0; wi < 4; wi++) {
        const uint32_t w = widths[wi];
        const uint32_t batch = (w <= 32u) ? 8u : 4u;
        uint32_t *a = (uint32_t *)calloc((size_t)batch * w, 4u);
        uint32_t *e = (uint32_t *)calloc((size_t)batch * w, 4u);
        uint32_t *m = (uint32_t *)calloc((size_t)batch * w, 4u);
        uint32_t *o = (uint32_t *)calloc((size_t)batch * w, 4u);
        uint32_t *o1 = (uint32_t *)calloc((size_t)batch * w, 4u);
        uint32_t *ref = (uint32_t *)calloc(w, 4u);
        fill_rand_u32(a, (size_t)batch * w, &rng);
        fill_rand_u32(e, (size_t)batch * w, &rng);
        fill_rand_u32(m, (size_t)batch * w, &rng);
        for (uint32_t i = 0u; i < batch; i++) m[i * w] |= 1u;
        // Edge items: item 0 has m == 1 (-> 0), item 1 has e == 0 (-> 1),
        // item 2 has a >= m and small odd m == 3, item 3 has full-width a >= m
        memset(m + 0 * w, 0, (size_t)w * 4u);
        m[0 * w] = 1u;
        memset(e + 1 * w, 0, (size_t)w * 4u);
        memset(m + 2 * w, 0, (size_t)w * 4u);
        m[2 * w] = 3u;
        a[3 * w + w - 1u] = 0xFFFFFFFFu;
        m[3 * w + w - 1u] &= 0x7FFFFFFFu;
        bm_bigint_params p1 = {1u, 0u};
        CHECK(bm_cpu_bigint_modexp_u32(a, e, m, o, batch, w, NULL, NULL) ==
                  BM_OK,
              "modexp w=%u", w);
        CHECK(bm_cpu_bigint_modexp_u32(a, e, m, o1, batch, w, &p1, NULL) ==
                  BM_OK,
              "modexp 1T w=%u", w);
        CHECK(memcmp(o, o1, (size_t)batch * w * 4u) == 0, "modexp 1T==MT w=%u",
              w);
        for (uint32_t i = 0u; i < batch; i++) {
            ref_modexp(a + i * w, e + i * w, m + i * w, ref, w);
            CHECK(memcmp(o + i * w, ref, (size_t)w * 4u) == 0,
                  "modexp ref mismatch w=%u item=%u", w, i);
        }
        // Even modulus in last slot must return BM_ERR_RANGE
        m[(batch - 1u) * w] &= ~1u;
        CHECK(bm_cpu_bigint_modexp_u32(a, e, m, o, batch, w, NULL, NULL) ==
                  BM_ERR_RANGE,
              "modexp even last slot w=%u", w);
        free(a);
        free(e);
        free(m);
        free(o);
        free(o1);
        free(ref);
    }

    // Fermat's Little Theorem on Mersenne prime p = 2^521 - 1 (in 1024-bit slot)
    {
        const uint32_t w = 32u;
        uint32_t a[32] = {0}, e[32] = {0}, m[32] = {0}, o[32] = {0};
        fill_rand_u32(a, 16u, &rng);
        a[0] |= 2u;
        for (int i = 0; i < 16; i++) m[i] = 0xFFFFFFFFu;
        m[16] = 0x1FFu; // 2^521 - 1
        memcpy(e, m, sizeof e);
        e[0] -= 1u; // p - 1
        CHECK(bm_cpu_bigint_modexp_u32(a, e, m, o, 1u, w, NULL, NULL) == BM_OK,
              "FLT M521");
        uint32_t one[32] = {1u};
        CHECK(memcmp(o, one, sizeof o) == 0, "a^(M521-1) == 1 mod M521");
    }

    // Genuine 512-bit RSA encrypt/decrypt cycle: (msg^e)^d == msg mod N
    {
        uint32_t p[8] = {0}, q[8] = {0};
        bm_bigint_params pbpsw = {0u, BM_BIGINT_FLAG_BPSW};
        for (int which = 0; which < 2; which++) {
            uint32_t *dst = which == 0 ? p : q;
            fill_rand_u32(dst, 8u, &rng);
            dst[0] |= 1u;
            dst[7] |= 0xC0000000u;
            int found = 0;
            for (uint32_t step = 0u; step < 4096u; step++) {
                uint8_t ip = 0u;
                CHECK(bm_cpu_bigint_is_prime_u32(dst, &ip, 1u, 8u, 0u, &pbpsw,
                                                 NULL) == BM_OK,
                      "RSA prime search");
                if (ip != 0u) {
                    found = 1;
                    break;
                }
                uint64_t c = 2ull;
                for (uint32_t k = 0u; k < 8u && c; k++) {
                    c += dst[k];
                    dst[k] = (uint32_t)c;
                    c >>= 32;
                }
            }
            CHECK(found, "RSA 256-bit prime found (%d)", which);
        }
        uint32_t N[16] = {0}, phi[16] = {0}, pm1[8], qm1[8];
        memcpy(pm1, p, sizeof pm1);
        memcpy(qm1, q, sizeof qm1);
        pm1[0] -= 1u;
        qm1[0] -= 1u;
        CHECK(bm_cpu_bigint_mul_u32(p, 8u, q, 8u, N, 1u, NULL, NULL) == BM_OK,
              "RSA N=p*q");
        CHECK(bm_cpu_bigint_mul_u32(pm1, 8u, qm1, 8u, phi, 1u, NULL, NULL) ==
                  BM_OK,
              "RSA phi=(p-1)*(q-1)");
        uint32_t e_pub[16] = {65537u}, g[16] = {0}, d_priv[16] = {0};
        CHECK(bm_cpu_bigint_gcd_u32(e_pub, phi, g, d_priv, 1u, 16u, NULL,
                                    NULL) == BM_OK,
              "RSA d=e^-1 mod phi");
        CHECK(g[0] == 1u, "RSA gcd(65537, phi) == 1");
        uint32_t msg[16] = {0}, ct[16] = {0}, pt[16] = {0};
        fill_rand_u32(msg, 16u, &rng);
        msg[15] &= 0x3FFFFFFFu; // strictly < N
        CHECK(bm_cpu_bigint_modexp_u32(msg, e_pub, N, ct, 1u, 16u, NULL,
                                       NULL) == BM_OK,
              "RSA encrypt");
        CHECK(bm_cpu_bigint_modexp_u32(ct, d_priv, N, pt, 1u, 16u, NULL,
                                       NULL) == BM_OK,
              "RSA decrypt");
        CHECK(memcmp(pt, msg, sizeof msg) == 0, "RSA (msg^e)^d == msg mod N");
    }
}

static void verify_modinv_item(const uint32_t *a, const uint32_t *b,
                               const uint32_t *g, const uint32_t *inv,
                               uint32_t w, const char *tag)
{
    uint32_t one = 1u, zero = 0u;
    const int coprime = (ref_cmp(g, w, &one, 1u) == 0);
    const int b_gt_1 = (ref_cmp(b, w, &one, 1u) > 0);
    if (!coprime || !b_gt_1) {
        CHECK(ref_cmp(inv, w, &zero, 1u) == 0, "%s: inv should be 0", tag);
        return;
    }
    CHECK(ref_cmp(inv, w, b, w) < 0, "%s: inv >= b", tag);
    uint32_t *prod = (uint32_t *)malloc((size_t)(2u * w) * 4u);
    uint32_t *q = (uint32_t *)malloc((size_t)(2u * w) * 4u);
    uint32_t *r = (uint32_t *)malloc((size_t)w * 4u);
    ref_mul(a, w, inv, w, prod);
    ref_divrem(prod, 2u * w, b, w, q, r);
    CHECK(ref_cmp(r, w, &one, 1u) == 0, "%s: (a*inv) mod b != 1", tag);
    free(prod);
    free(q);
    free(r);
}

static void test_cpu_gcd(void)
{
    uint64_t rng = 0x5566778899AABBCCull;
    const uint32_t widths[] = {4u, 5u, 8u, 12u, 16u, 24u, 32u};
    for (size_t wi = 0u; wi < sizeof widths / sizeof widths[0]; wi++) {
        const uint32_t w = widths[wi];
        const uint32_t batch = 16u;
        uint32_t *a = (uint32_t *)calloc((size_t)batch * w, 4u);
        uint32_t *b = (uint32_t *)calloc((size_t)batch * w, 4u);
        uint32_t *g = (uint32_t *)calloc((size_t)batch * w, 4u);
        uint32_t *inv = (uint32_t *)calloc((size_t)batch * w, 4u);
        uint32_t *g_noinv = (uint32_t *)calloc((size_t)batch * w, 4u);
        uint32_t *g_ref = (uint32_t *)calloc(w, 4u);
        fill_rand_u32(a, (size_t)batch * w, &rng);
        fill_rand_u32(b, (size_t)batch * w, &rng);
        // Edge items:
        // 0: (0, 0), 1: (a, 0), 2: (0, b), 3: (a, 1)
        memset(a + 0 * w, 0, (size_t)w * 4u);
        memset(b + 0 * w, 0, (size_t)w * 4u);
        memset(b + 1 * w, 0, (size_t)w * 4u);
        memset(a + 2 * w, 0, (size_t)w * 4u);
        memset(b + 3 * w, 0, (size_t)w * 4u);
        b[3 * w] = 1u;
        // 4: pure power of 2 modulus b = 2^(32*(w-1)+7), odd a
        memset(b + 4 * w, 0, (size_t)w * 4u);
        b[4 * w + w - 1u] = 1u << 7;
        a[4 * w] |= 1u;
        // 5: even composite b = 2^37 * b_odd, odd a
        b[5 * w] = 0u;
        b[5 * w + 1u] &= ~0x1Fu;
        b[5 * w + 1u] |= 0x20u;
        a[5 * w] |= 1u;
        // 6: shared large factor (even) -> gcd > 1
        memcpy(a + 6 * w, b + 6 * w, (size_t)w * 4u);
        a[6 * w] |= 2u;
        b[6 * w] |= 2u;
        // 7: consecutive Fibonacci numbers filling w limbs (worst-case GCD!)
        {
            uint32_t *f0 = (uint32_t *)calloc(w, 4u);
            uint32_t *f1 = (uint32_t *)calloc(w, 4u);
            uint32_t *fn = (uint32_t *)calloc(w, 4u);
            f0[0] = 1u;
            f1[0] = 1u;
            for (;;) {
                if (ref_add(fn, f0, w, f1, w, w) != 0u) break;
                memcpy(f0, f1, (size_t)w * 4u);
                memcpy(f1, fn, (size_t)w * 4u);
            }
            memcpy(a + 7 * w, f1, (size_t)w * 4u);
            memcpy(b + 7 * w, f0, (size_t)w * 4u);
            free(f0);
            free(f1);
            free(fn);
        }
        // 8..11: odd b, 12..15: even b
        for (uint32_t i = 8u; i < 12u; i++) b[i * w] |= 1u;
        for (uint32_t i = 12u; i < 16u; i++) {
            b[i * w] &= ~1u;
            a[i * w] |= 1u;
        }

        bm_bigint_info info1, info2;
        CHECK(bm_cpu_bigint_gcd_u32(a, b, g, inv, batch, w, NULL, &info1) ==
                  BM_OK,
              "gcd+inv w=%u", w);
        CHECK(bm_cpu_bigint_gcd_u32(a, b, g_noinv, NULL, batch, w, NULL,
                                    &info2) == BM_OK,
              "gcd only w=%u", w);
        CHECK(memcmp(g, g_noinv, (size_t)batch * w * 4u) == 0,
              "gcd==gcd_ext w=%u", w);
        CHECK(info1.events == info2.events, "gcd coprime count w=%u", w);
        for (uint32_t i = 0u; i < batch; i++) {
            ref_gcd(a + i * w, b + i * w, g_ref, w);
            CHECK(memcmp(g + i * w, g_ref, (size_t)w * 4u) == 0,
                  "gcd ref mismatch w=%u item=%u", w, i);
            verify_modinv_item(a + i * w, b + i * w, g + i * w, inv + i * w, w,
                               "cpu-modinv");
        }
        free(a);
        free(b);
        free(g);
        free(inv);
        free(g_noinv);
        free(g_ref);
    }
}

static void test_cpu_is_prime(void)
{
    // Exact prime-counting proof: pi(10^6) == 78498
    {
        const uint32_t N = 1000000u;
        uint32_t *cands = (uint32_t *)calloc((size_t)N * 2u, 4u);
        uint8_t *out = (uint8_t *)malloc(N);
        for (uint32_t i = 0u; i < N; i++) cands[i * 2u] = i + 1u;
        bm_bigint_info info;
        CHECK(bm_cpu_bigint_is_prime_u32(cands, out, N, 2u, 0u, NULL, &info) ==
                  BM_OK,
              "pi(1e6) call");
        uint32_t cnt = 0u;
        for (uint32_t i = 0u; i < N; i++) cnt += out[i];
        CHECK(cnt == 78498u && info.events == 78498u,
              "pi(10^6) expected 78498 got %u (events=%u)", cnt, info.events);
        free(cands);
        free(out);
    }

    // Known Carmichael numbers, small primes, 64-bit primes, Mersenne primes,
    // composites, and prime squares under both MR and BPSW
    {
        const uint64_t carmichaels[] = {
            561ull, 1105ull, 1729ull, 2465ull, 2821ull, 6601ull,
            8911ull, 41041ull, 341550071728321ull, 3825123056546413051ull};
        const size_t nc = sizeof carmichaels / sizeof carmichaels[0];
        uint32_t *cands = (uint32_t *)calloc(nc * 2u, 4u);
        uint8_t out[16];
        for (size_t i = 0u; i < nc; i++) {
            cands[i * 2u] = (uint32_t)carmichaels[i];
            cands[i * 2u + 1u] = (uint32_t)(carmichaels[i] >> 32);
        }
        bm_bigint_params pbpsw = {0u, BM_BIGINT_FLAG_BPSW};
        CHECK(bm_cpu_bigint_is_prime_u32(cands, out, (uint32_t)nc, 2u, 0u,
                                         &pbpsw, NULL) == BM_OK,
              "carmichael bpsw");
        for (size_t i = 0u; i < nc; i++) {
            CHECK(out[i] == 0u, "Carmichael %llu falsely prime",
                  (unsigned long long)carmichaels[i]);
        }
        free(cands);
    }

    // Multi-limb Mersenne primes: M61, M89, M107, M127, M521, M607 (prime) vs
    // M67, M257, M127^2 (composite) in W = 20 (640-bit) and W = 32 (1024-bit)
    {
        const uint32_t W = 32u;
        const uint32_t B = 9u;
        uint32_t *cands = (uint32_t *)calloc((size_t)B * W, 4u);
        const uint32_t m_exp[8] = {61u, 89u, 107u, 127u, 521u, 607u, 67u, 257u};
        const uint8_t expect[9] = {1u, 1u, 1u, 1u, 1u, 1u, 0u, 0u, 0u};
        for (uint32_t i = 0u; i < 8u; i++) {
            uint32_t *dst = cands + i * W;
            const uint32_t k = m_exp[i];
            for (uint32_t w = 0u; w < k / 32u; w++) dst[w] = 0xFFFFFFFFu;
            if ((k & 31u) != 0u) dst[k / 32u] = (1u << (k & 31u)) - 1u;
        }
        // Item 8: M127^2 (perfect square of a 127-bit prime!)
        uint32_t m127[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x7FFFFFFFu};
        ref_mul(m127, 4u, m127, 4u, cands + 8u * W);

        uint8_t out_mr[9], out_bpsw[9];
        bm_bigint_params pbpsw = {0u, BM_BIGINT_FLAG_BPSW};
        CHECK(bm_cpu_bigint_is_prime_u32(cands, out_mr, B, W, 0u, NULL, NULL) ==
                  BM_OK,
              "Mersenne MR");
        CHECK(bm_cpu_bigint_is_prime_u32(cands, out_bpsw, B, W, 0u, &pbpsw,
                                         NULL) == BM_OK,
              "Mersenne BPSW");
        CHECK(memcmp(out_mr, expect, B) == 0, "Mersenne MR mismatch");
        CHECK(memcmp(out_bpsw, expect, B) == 0, "Mersenne BPSW mismatch");
        free(cands);
    }
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int errs;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *A = (cpu_tsan_arg *)varg;
    uint64_t rng = 0x9988776655443322ull ^ ((uint64_t)A->tid * 0x100000001B3ull);
    bm_bigint_params p2 = {2u, 0u};
    uint32_t a[64], b[64], e[64], m[64], o[128], q[64], r[64], s[33], sr[34];
    uint8_t pr[8];
    fill_rand_u32(a, 64u, &rng);
    fill_rand_u32(b, 64u, &rng);
    fill_rand_u32(e, 64u, &rng);
    fill_rand_u32(m, 64u, &rng);
    for (int i = 0; i < 4; i++) m[i * 16] |= 1u;
    b[31] |= 1u;
    for (int it = 0; it < 4; it++) {
        if (bm_cpu_bigint_mul_u32(a, 64u, b, 64u, o, 1u, &p2, NULL) != BM_OK) {
            A->errs++;
        }
        if (bm_cpu_bigint_divrem_u32(a, 64u, b, 32u, q, r, &p2, NULL) !=
            BM_OK) {
            A->errs++;
        }
        if (bm_cpu_bigint_isqrt_u32(a, 64u, s, sr, &p2, NULL) != BM_OK) {
            A->errs++;
        }
        if (bm_cpu_bigint_modexp_u32(a, e, m, o, 4u, 16u, &p2, NULL) != BM_OK) {
            A->errs++;
        }
        if (bm_cpu_bigint_gcd_u32(a, b, q, r, 4u, 8u, &p2, NULL) != BM_OK) {
            A->errs++;
        }
        if (bm_cpu_bigint_is_prime_u32(a, pr, 8u, 4u, 4u, &p2, NULL) != BM_OK) {
            A->errs++;
        }
    }
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = (uint32_t)i;
        args[i].errs = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].errs == 0, "cpu tsan worker %d errs=%d", i, args[i].errs);
    }
}


// ---------------------------------------------------------------------------
// Metal Hardware Test Helpers
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes,
                                 const void *init)
{
    id<MTLBuffer> b = [dev newBufferWithLength:bytes
                                       options:MTLResourceStorageModeShared];
    if (b != nil && init != NULL) memcpy(b.contents, init, bytes);
    return b;
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev,
                                       id<MTLCommandQueue> q,
                                       const void *src, size_t bytes)
{
    id<MTLBuffer> sh = make_shared(dev, bytes, src);
    id<MTLBuffer> pr = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:sh sourceOffset:0 toBuffer:pr destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return pr;
}

static void read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         id<MTLBuffer> pr, void *dst, size_t bytes)
{
    id<MTLBuffer> sh = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pr sourceOffset:0 toBuffer:sh destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, sh.contents, bytes);
}

static bm_bigint_buf bb(id<MTLBuffer> b, size_t off)
{
    bm_bigint_buf r = {(__bridge void *)b, off};
    return r;
}

static int check_canary(const uint8_t *p, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_lifecycle(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_bigint *ctx = NULL;
    CHECK(bm_gpu_bigint_create(NULL, NULL, BM_BIGINT_GPU, NULL, msg,
                               sizeof msg) == BM_ERR_ARG,
          "create NULL out");
    CHECK(bm_gpu_bigint_create(NULL, NULL, (bm_bigint_mode)99, &ctx, msg,
                               sizeof msg) == BM_ERR_ARG,
          "create bad mode");
    CHECK(bm_gpu_bigint_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIGINT_HETERO, &ctx, msg, sizeof msg) ==
              BM_OK &&
              ctx != NULL,
          "create hetero: %s", msg);
    CHECK(bm_gpu_bigint_set_split(NULL, 0.5f) == BM_ERR_ARG, "split NULL");
    CHECK(bm_gpu_bigint_set_split(ctx, -0.1f) == BM_ERR_RANGE, "split <0");
    CHECK(bm_gpu_bigint_set_split(ctx, 1.0f) == BM_ERR_RANGE, "split 1.0");
    CHECK(bm_gpu_bigint_set_split(ctx, NAN) == BM_ERR_RANGE, "split NaN");
    CHECK(bm_gpu_bigint_set_split(ctx, 0.5f) == BM_OK, "split 0.5");
    CHECK(bm_gpu_bigint_set_split(ctx, 0.0f) == BM_OK, "split 0.0");
    bm_gpu_bigint_free(ctx);
    bm_gpu_bigint_free(NULL);
}

static void test_hw_parity_all_ops(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    uint64_t rng = 0xCAFEBABE12345678ull;
    char msg[256];
    bm_gpu_bigint *eng_gpu = NULL, *eng_het = NULL, *eng_auto = NULL,
                  *eng_cpu = NULL;
    CHECK(bm_gpu_bigint_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIGINT_GPU, &eng_gpu, msg, sizeof msg) ==
              BM_OK,
          "create gpu: %s", msg);
    CHECK(bm_gpu_bigint_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIGINT_HETERO, &eng_het, msg, sizeof msg) ==
              BM_OK,
          "create het: %s", msg);
    CHECK(bm_gpu_bigint_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIGINT_AUTO, &eng_auto, msg, sizeof msg) ==
              BM_OK,
          "create auto: %s", msg);
    CHECK(bm_gpu_bigint_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIGINT_CPU, &eng_cpu, msg, sizeof msg) ==
              BM_OK,
          "create cpu: %s", msg);
    bm_gpu_bigint *engs[4] = {eng_gpu, eng_het, eng_auto, eng_cpu};

    // 1. Mul parity: schoolbook, small NTT, batched NTT, Four-Step NTT (N=8192
    // & N=65536 hetero 3-prime split), squaring, and 0xFF carry-chain stress
    const uint32_t mul_shapes[][3] = {
        {16, 16, 17},     {256, 256, 13},   {1024, 1024, 9},
        {4096, 4096, 1},  {32768, 32768, 1}};
    for (size_t s = 0u; s < sizeof mul_shapes / sizeof mul_shapes[0]; s++) {
        const uint32_t na = mul_shapes[s][0], nb = mul_shapes[s][1],
                       batch = mul_shapes[s][2];
        const uint32_t no = na + nb;
        const size_t ab = (size_t)batch * na * 4u;
        const size_t b_b = (size_t)batch * nb * 4u;
        const size_t ob = (size_t)batch * no * 4u;
        id<MTLBuffer> ba = make_shared(dev, ab, NULL);
        id<MTLBuffer> bb_buf = make_shared(dev, b_b, NULL);
        id<MTLBuffer> bo = make_shared(dev, ob, NULL);
        fill_rand_u32((uint32_t *)ba.contents, (size_t)batch * na, &rng);
        fill_rand_u32((uint32_t *)bb_buf.contents, (size_t)batch * nb, &rng);
        if (s == 3u || s == 4u) {
            // Mix random + carry-chain stress on last run
            if (s == 3u) {
                memset(ba.contents, 0xFF, ab);
                memset(bb_buf.contents, 0xFF, b_b);
            }
        }
        uint32_t *ref = (uint32_t *)malloc(ob);
        CHECK(bm_cpu_bigint_mul_u32((const uint32_t *)ba.contents, na,
                                    (const uint32_t *)bb_buf.contents, nb, ref,
                                    batch, NULL, NULL) == BM_OK,
              "hw mul cpu ref s=%zu", s);
        for (int e = 0; e < 4; e++) {
            memset(bo.contents, 0x5A, ob);
            bm_bigint_info info;
            CHECK(bm_gpu_bigint_mul_u32(engs[e], bb(ba, 0), na, bb(bb_buf, 0),
                                        nb, bb(bo, 0), batch, NULL, &info) ==
                      BM_OK,
                  "hw mul mode=%d s=%zu", e, s);
            CHECK(memcmp(bo.contents, ref, ob) == 0,
                  "hw mul mismatch mode=%d s=%zu", e, s);
        }
        // Squaring (b == a)
        CHECK(bm_cpu_bigint_mul_u32((const uint32_t *)ba.contents, na,
                                    (const uint32_t *)ba.contents, na, ref,
                                    batch, NULL, NULL) == BM_OK,
              "hw sq cpu ref s=%zu", s);
        memset(bo.contents, 0x5A, ob);
        CHECK(bm_gpu_bigint_mul_u32(eng_gpu, bb(ba, 0), na, bb(ba, 0), na,
                                    bb(bo, 0), batch, NULL, NULL) == BM_OK,
              "hw sq gpu s=%zu", s);
        CHECK(memcmp(bo.contents, ref, ob) == 0, "hw sq gpu mismatch s=%zu", s);
        free(ref);
    }

    // 2. DivRem parity: small Knuth + large Newton (512/256, 4096/2048,
    // multi-chunk 1024/128, n_a < n_b 10/100, min-Newton 129/1, padded b==1,
    // zero divisor -> BM_ERR_RANGE)
    const uint32_t div_shapes[][2] = {
        {64, 32},   {10, 100},  {129, 1},
        {512, 256}, {1024, 128}, {4096, 2048}};
    for (size_t s = 0u; s < sizeof div_shapes / sizeof div_shapes[0]; s++) {
        const uint32_t na = div_shapes[s][0], nb = div_shapes[s][1];
        id<MTLBuffer> ba = make_shared(dev, (size_t)na * 4u, NULL);
        id<MTLBuffer> bb_buf = make_shared(dev, (size_t)nb * 4u, NULL);
        id<MTLBuffer> bq = make_shared(dev, (size_t)na * 4u, NULL);
        id<MTLBuffer> br = make_shared(dev, (size_t)nb * 4u, NULL);
        fill_rand_u32((uint32_t *)ba.contents, na, &rng);
        fill_rand_u32((uint32_t *)bb_buf.contents, nb, &rng);
        ((uint32_t *)bb_buf.contents)[nb - 1u] |= 1u;
        uint32_t *qref = (uint32_t *)malloc((size_t)na * 4u);
        uint32_t *rref = (uint32_t *)malloc((size_t)nb * 4u);
        CHECK(bm_cpu_bigint_divrem_u32((const uint32_t *)ba.contents, na,
                                       (const uint32_t *)bb_buf.contents, nb,
                                       qref, rref, NULL, NULL) == BM_OK,
              "hw div cpu ref s=%zu", s);
        for (int e = 0; e < 4; e++) {
            memset(bq.contents, 0x5A, (size_t)na * 4u);
            memset(br.contents, 0x5A, (size_t)nb * 4u);
            CHECK(bm_gpu_bigint_divrem_u32(engs[e], bb(ba, 0), na,
                                           bb(bb_buf, 0), nb, bb(bq, 0),
                                           bb(br, 0), NULL, NULL) == BM_OK,
                  "hw div mode=%d s=%zu", e, s);
            CHECK(memcmp(bq.contents, qref, (size_t)na * 4u) == 0,
                  "hw div q mismatch mode=%d s=%zu", e, s);
            CHECK(memcmp(br.contents, rref, (size_t)nb * 4u) == 0,
                  "hw div r mismatch mode=%d s=%zu", e, s);
        }
        // b == 0 must return BM_ERR_RANGE on GPU
        memset(bb_buf.contents, 0, (size_t)nb * 4u);
        CHECK(bm_gpu_bigint_divrem_u32(eng_gpu, bb(ba, 0), na, bb(bb_buf, 0),
                                       nb, bb(bq, 0), bb(br, 0), NULL, NULL) ==
                  BM_ERR_RANGE,
              "hw div b==0 s=%zu", s);
        free(qref);
        free(rref);
    }

    // 3. ISqrt parity: small + large Newton + zero + exact square boundaries
    const uint32_t sq_lens[] = {2u, 64u, 65u, 512u, 4096u};
    for (size_t s = 0u; s < sizeof sq_lens / sizeof sq_lens[0]; s++) {
        const uint32_t na = sq_lens[s];
        const uint32_t ns = bm_bigint_isqrt_s_limbs(na);
        const uint32_t nr = bm_bigint_isqrt_r_limbs(na);
        id<MTLBuffer> ba = make_shared(dev, (size_t)na * 4u, NULL);
        id<MTLBuffer> bs = make_shared(dev, (size_t)ns * 4u, NULL);
        id<MTLBuffer> br = make_shared(dev, (size_t)nr * 4u, NULL);
        fill_rand_u32((uint32_t *)ba.contents, na, &rng);
        if (s == 2u) memset(ba.contents, 0xFF, (size_t)na * 4u);
        uint32_t *sref = (uint32_t *)malloc((size_t)ns * 4u);
        uint32_t *rref = (uint32_t *)malloc((size_t)nr * 4u);
        CHECK(bm_cpu_bigint_isqrt_u32((const uint32_t *)ba.contents, na, sref,
                                      rref, NULL, NULL) == BM_OK,
              "hw isqrt cpu ref s=%zu", s);
        for (int e = 0; e < 4; e++) {
            memset(bs.contents, 0x5A, (size_t)ns * 4u);
            memset(br.contents, 0x5A, (size_t)nr * 4u);
            CHECK(bm_gpu_bigint_isqrt_u32(engs[e], bb(ba, 0), na, bb(bs, 0),
                                          bb(br, 0), NULL, NULL) == BM_OK,
                  "hw isqrt mode=%d s=%zu", e, s);
            CHECK(memcmp(bs.contents, sref, (size_t)ns * 4u) == 0,
                  "hw isqrt s mismatch mode=%d s=%zu", e, s);
            CHECK(memcmp(br.contents, rref, (size_t)nr * 4u) == 0,
                  "hw isqrt r mismatch mode=%d s=%zu", e, s);
        }
        // Zero input + NULL r_out
        memset(ba.contents, 0, (size_t)na * 4u);
        memset(bs.contents, 0x5A, (size_t)ns * 4u);
        bm_bigint_buf nil_b = {NULL, 0u};
        CHECK(bm_gpu_bigint_isqrt_u32(eng_gpu, bb(ba, 0), na, bb(bs, 0), nil_b,
                                      NULL, NULL) == BM_OK,
              "hw isqrt zero s=%zu", s);
        int zok = 1;
        for (uint32_t i = 0u; i < ns; i++) {
            if (((const uint32_t *)bs.contents)[i] != 0u) zok = 0;
        }
        CHECK(zok, "hw isqrt zero out s=%zu", s);
        free(sref);
        free(rref);
    }

    // 4. ModExp parity across all 4 widths (512, 1024, 2048, 4096) + even m
    const uint32_t me_w[4] = {16u, 32u, 64u, 128u};
    const uint32_t me_b[4] = {257u, 129u, 65u, 33u};
    for (int wi = 0; wi < 4; wi++) {
        const uint32_t w = me_w[wi], batch = me_b[wi];
        const size_t bytes = (size_t)batch * w * 4u;
        id<MTLBuffer> ba = make_shared(dev, bytes, NULL);
        id<MTLBuffer> be = make_shared(dev, bytes, NULL);
        id<MTLBuffer> bm = make_shared(dev, bytes, NULL);
        id<MTLBuffer> bo = make_shared(dev, bytes, NULL);
        fill_rand_u32((uint32_t *)ba.contents, (size_t)batch * w, &rng);
        fill_rand_u32((uint32_t *)be.contents, (size_t)batch * w, &rng);
        fill_rand_u32((uint32_t *)bm.contents, (size_t)batch * w, &rng);
        uint32_t *pm = (uint32_t *)bm.contents;
        for (uint32_t i = 0u; i < batch; i++) pm[i * w] |= 1u;
        // Edge items: m==1, e==0, m==3
        memset(pm + 0 * w, 0, (size_t)w * 4u);
        pm[0] = 1u;
        memset((uint32_t *)be.contents + 1 * w, 0, (size_t)w * 4u);
        memset(pm + 2 * w, 0, (size_t)w * 4u);
        pm[2 * w] = 3u;
        uint32_t *ref = (uint32_t *)malloc(bytes);
        CHECK(bm_cpu_bigint_modexp_u32(
                  (const uint32_t *)ba.contents, (const uint32_t *)be.contents,
                  (const uint32_t *)bm.contents, ref, batch, w, NULL, NULL) ==
                  BM_OK,
              "hw modexp cpu ref w=%u", w);
        for (int e = 0; e < 4; e++) {
            memset(bo.contents, 0x5A, bytes);
            CHECK(bm_gpu_bigint_modexp_u32(engs[e], bb(ba, 0), bb(be, 0),
                                           bb(bm, 0), bb(bo, 0), batch, w, NULL,
                                           NULL) == BM_OK,
                  "hw modexp mode=%d w=%u", e, w);
            CHECK(memcmp(bo.contents, ref, bytes) == 0,
                  "hw modexp mismatch mode=%d w=%u", e, w);
        }
        // Even modulus in GPU slice (index 3) and CPU slice (index batch-1)
        pm[3 * w] &= ~1u;
        CHECK(bm_gpu_bigint_modexp_u32(eng_gpu, bb(ba, 0), bb(be, 0), bb(bm, 0),
                                       bb(bo, 0), batch, w, NULL, NULL) ==
                  BM_ERR_RANGE,
              "hw modexp even gpu w=%u", w);
        CHECK(bm_gpu_bigint_modexp_u32(eng_het, bb(ba, 0), bb(be, 0), bb(bm, 0),
                                       bb(bo, 0), batch, w, NULL, NULL) ==
                  BM_ERR_RANGE,
              "hw modexp even het gpu-side w=%u", w);
        pm[3 * w] |= 1u;
        pm[(batch - 1u) * w] &= ~1u;
        CHECK(bm_gpu_bigint_modexp_u32(eng_het, bb(ba, 0), bb(be, 0), bb(bm, 0),
                                       bb(bo, 0), batch, w, NULL, NULL) ==
                  BM_ERR_RANGE,
              "hw modexp even het cpu-side w=%u", w);
        free(ref);
    }

    // 5. GCD + ModInv parity across widths 4, 5, 8, 16, 32 (odd & even b)
    const uint32_t gcd_w[] = {4u, 5u, 8u, 16u, 32u};
    for (size_t wi = 0u; wi < sizeof gcd_w / sizeof gcd_w[0]; wi++) {
        const uint32_t w = gcd_w[wi], batch = 257u;
        const size_t bytes = (size_t)batch * w * 4u;
        id<MTLBuffer> ba = make_shared(dev, bytes, NULL);
        id<MTLBuffer> bb_buf = make_shared(dev, bytes, NULL);
        id<MTLBuffer> bg = make_shared(dev, bytes, NULL);
        id<MTLBuffer> bi = make_shared(dev, bytes, NULL);
        fill_rand_u32((uint32_t *)ba.contents, (size_t)batch * w, &rng);
        fill_rand_u32((uint32_t *)bb_buf.contents, (size_t)batch * w, &rng);
        uint32_t *pa = (uint32_t *)ba.contents;
        uint32_t *pb = (uint32_t *)bb_buf.contents;
        // Edge items: (0,0), (a,0), (0,b), (a,1), pure 2^k, even composite b
        memset(pa, 0, (size_t)w * 4u);
        memset(pb, 0, (size_t)w * 4u);
        memset(pb + 1 * w, 0, (size_t)w * 4u);
        memset(pa + 2 * w, 0, (size_t)w * 4u);
        memset(pb + 3 * w, 0, (size_t)w * 4u);
        pb[3 * w] = 1u;
        memset(pb + 4 * w, 0, (size_t)w * 4u);
        pb[4 * w + w - 1u] = 1u << 11;
        pa[4 * w] |= 1u;
        pb[5 * w] = 0u;
        pb[5 * w + 1u] = (pb[5 * w + 1u] & ~7u) | 8u;
        pa[5 * w] |= 1u;
        uint32_t *gref = (uint32_t *)malloc(bytes);
        uint32_t *iref = (uint32_t *)malloc(bytes);
        bm_bigint_info cref;
        CHECK(bm_cpu_bigint_gcd_u32(pa, pb, gref, iref, batch, w, NULL,
                                    &cref) == BM_OK,
              "hw gcd cpu ref w=%u", w);
        for (int e = 0; e < 4; e++) {
            memset(bg.contents, 0x5A, bytes);
            memset(bi.contents, 0x5A, bytes);
            bm_bigint_info info;
            CHECK(bm_gpu_bigint_gcd_u32(engs[e], bb(ba, 0), bb(bb_buf, 0),
                                        bb(bg, 0), bb(bi, 0), batch, w, NULL,
                                        &info) == BM_OK,
                  "hw gcd+inv mode=%d w=%u", e, w);
            CHECK(memcmp(bg.contents, gref, bytes) == 0,
                  "hw gcd g mismatch mode=%d w=%u", e, w);
            CHECK(memcmp(bi.contents, iref, bytes) == 0,
                  "hw gcd inv mismatch mode=%d w=%u", e, w);
            CHECK(info.events == cref.events,
                  "hw gcd coprime count mode=%d w=%u (%u vs %u)", e, w,
                  info.events, cref.events);
            // Also gcd-only (inv_out == NULL) to exercise W8 / W16 fast kernels
            memset(bg.contents, 0x5A, bytes);
            bm_bigint_buf nil_b = {NULL, 0u};
            CHECK(bm_gpu_bigint_gcd_u32(engs[e], bb(ba, 0), bb(bb_buf, 0),
                                        bb(bg, 0), nil_b, batch, w, NULL,
                                        &info) == BM_OK,
                  "hw gcd-only mode=%d w=%u", e, w);
            CHECK(memcmp(bg.contents, gref, bytes) == 0,
                  "hw gcd-only mismatch mode=%d w=%u", e, w);
            CHECK(info.events == cref.events, "hw gcd-only events mode=%d w=%u",
                  e, w);
        }
        free(gref);
        free(iref);
    }

    // 6. IsPrime parity across widths 2, 4, 8, 16, 32 with MR and BPSW
    const uint32_t pr_w[] = {2u, 4u, 8u, 16u, 32u};
    for (size_t wi = 0u; wi < sizeof pr_w / sizeof pr_w[0]; wi++) {
        const uint32_t w = pr_w[wi], batch = 513u;
        const size_t ab = (size_t)batch * w * 4u;
        id<MTLBuffer> ba = make_shared(dev, ab, NULL);
        id<MTLBuffer> bo = make_shared(dev, batch, NULL);
        fill_rand_u32((uint32_t *)ba.contents, (size_t)batch * w, &rng);
        uint32_t *pa = (uint32_t *)ba.contents;
        for (uint32_t i = 0u; i < batch; i++) pa[i * w] |= 1u;
        // Inject known primes, small values, Carmichael 561, Mersenne primes
        memset(pa + 0 * w, 0, (size_t)w * 4u);
        pa[0 * w] = 0u;
        memset(pa + 1 * w, 0, (size_t)w * 4u);
        pa[1 * w] = 2u;
        memset(pa + 2 * w, 0, (size_t)w * 4u);
        pa[2 * w] = 561u;
        memset(pa + 3 * w, 0, (size_t)w * 4u);
        pa[3 * w] = 104729u;
        memset(pa + 6 * w, 0, (size_t)w * 4u);
        pa[6 * w] = 101u;
        memset(pa + 7 * w, 0, (size_t)w * 4u);
        pa[7 * w] = 211u;
        memset(pa + 8 * w, 0, (size_t)w * 4u);
        pa[8 * w] = 10201u; // 101^2 (composite)
        memset(pa + 9 * w, 0, (size_t)w * 4u);
        pa[9 * w] = 10223u; // prime > 101^2 (exercises BPSW eff==1)
        if (w >= 4u) {
            memset(pa + 4 * w, 0, (size_t)w * 4u);
            pa[4 * w + 0] = 0xFFFFFFFFu;
            pa[4 * w + 1] = 0xFFFFFFFFu;
            pa[4 * w + 2] = 0xFFFFFFFFu;
            pa[4 * w + 3] = 0x7FFFFFFFu; // M127 (prime)
        }
        if (w >= 20u) {
            memset(pa + 5 * w, 0, (size_t)w * 4u);
            for (int k = 0; k < 16; k++) pa[5 * w + k] = 0xFFFFFFFFu;
            pa[5 * w + 16] = 0x1FFu; // M521 (prime)
        }
        uint8_t *ref = (uint8_t *)malloc(batch);
        for (int f = 0; f < 2; f++) {
            bm_bigint_params prm = {0u, f ? BM_BIGINT_FLAG_BPSW
                                          : BM_BIGINT_FLAG_NONE};
            bm_bigint_info cref;
            CHECK(bm_cpu_bigint_is_prime_u32(pa, ref, batch, w, 0u, &prm,
                                             &cref) == BM_OK,
                  "hw prime cpu ref w=%u f=%d", w, f);
            for (int e = 0; e < 4; e++) {
                memset(bo.contents, 0x5A, batch);
                bm_bigint_info info;
                CHECK(bm_gpu_bigint_is_prime_u32(engs[e], bb(ba, 0), bb(bo, 0),
                                                 batch, w, 0u, &prm, &info) ==
                          BM_OK,
                      "hw prime mode=%d w=%u f=%d", e, w, f);
                CHECK(memcmp(bo.contents, ref, batch) == 0,
                      "hw prime mismatch mode=%d w=%u f=%d", e, w, f);
                CHECK(info.events == cref.events,
                      "hw prime count mode=%d w=%u f=%d (%u vs %u)", e, w, f,
                      info.events, cref.events);
            }
        }
        free(ref);
    }

    for (int e = 0; e < 4; e++) bm_gpu_bigint_free(engs[e]);
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_bigint *eng_gpu = NULL, *eng_auto = NULL, *eng_cpu = NULL,
                  *eng_het = NULL;
    CHECK(bm_gpu_bigint_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIGINT_GPU, &eng_gpu, msg, sizeof msg) ==
              BM_OK,
          "priv gpu");
    CHECK(bm_gpu_bigint_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIGINT_AUTO, &eng_auto, msg, sizeof msg) ==
              BM_OK,
          "priv auto");
    CHECK(bm_gpu_bigint_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIGINT_CPU, &eng_cpu, msg, sizeof msg) ==
              BM_OK,
          "priv cpu");
    CHECK(bm_gpu_bigint_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIGINT_HETERO, &eng_het, msg, sizeof msg) ==
              BM_OK,
          "priv het");

    // Minimal shapes (n=1 / batch=1) to verify NO CPU small-N shortcut runs on
    // private buffers!
    uint32_t d16[16] = {123456789u, 987654321u, 111111111u, 222222222u, 3u};
    uint32_t e16[16] = {17u};
    uint32_t m16[16] = {0xFFFFFFFDu, 0x12345679u, 1u};
    id<MTLBuffer> sh_a = make_shared(dev, 64u, d16);
    id<MTLBuffer> sh_b = make_shared(dev, 64u, m16);
    id<MTLBuffer> sh_e = make_shared(dev, 64u, e16);
    id<MTLBuffer> sh_o = make_shared(dev, 128u, NULL);
    id<MTLBuffer> sh_o2 = make_shared(dev, 128u, NULL);

    id<MTLBuffer> pr_a = make_private_copy(dev, q, d16, 64u);
    id<MTLBuffer> pr_b = make_private_copy(dev, q, m16, 64u);
    id<MTLBuffer> pr_e = make_private_copy(dev, q, e16, 64u);
    id<MTLBuffer> pr_o =
        [dev newBufferWithLength:128u options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pr_o2 =
        [dev newBufferWithLength:128u options:MTLResourceStorageModePrivate];

    bm_gpu_bigint *reject[2] = {eng_cpu, eng_het};
    bm_gpu_bigint *accept[2] = {eng_gpu, eng_auto};

    // Mul (n_a=1, n_b=1, batch=1): test every active slot private
    for (int r = 0; r < 2; r++) {
        CHECK(bm_gpu_bigint_mul_u32(reject[r], bb(pr_a, 0), 1u, bb(sh_b, 0), 1u,
                                    bb(sh_o, 0), 1u, NULL, NULL) == BM_ERR_ARG,
              "priv mul a reject %d", r);
        CHECK(bm_gpu_bigint_mul_u32(reject[r], bb(sh_a, 0), 1u, bb(pr_b, 0), 1u,
                                    bb(sh_o, 0), 1u, NULL, NULL) == BM_ERR_ARG,
              "priv mul b reject %d", r);
        CHECK(bm_gpu_bigint_mul_u32(reject[r], bb(sh_a, 0), 1u, bb(sh_b, 0), 1u,
                                    bb(pr_o, 0), 1u, NULL, NULL) == BM_ERR_ARG,
              "priv mul o reject %d", r);
    }
    uint32_t ref_mul2[2], got_mul2[2];
    bm_cpu_bigint_mul_u32(d16, 1u, m16, 1u, ref_mul2, 1u, NULL, NULL);
    for (int a = 0; a < 2; a++) {
        CHECK(bm_gpu_bigint_mul_u32(accept[a], bb(pr_a, 0), 1u, bb(pr_b, 0), 1u,
                                    bb(pr_o, 0), 1u, NULL, NULL) == BM_OK,
              "priv mul accept %d", a);
        read_private(dev, q, pr_o, got_mul2, 8u);
        CHECK(memcmp(got_mul2, ref_mul2, 8u) == 0, "priv mul exact %d", a);
    }

    // DivRem (n_a=4, n_b=2): every active slot private
    for (int r = 0; r < 2; r++) {
        CHECK(bm_gpu_bigint_divrem_u32(reject[r], bb(pr_a, 0), 4u, bb(sh_b, 0),
                                       2u, bb(sh_o, 0), bb(sh_o2, 0), NULL,
                                       NULL) == BM_ERR_ARG,
              "priv div a reject %d", r);
        CHECK(bm_gpu_bigint_divrem_u32(reject[r], bb(sh_a, 0), 4u, bb(pr_b, 0),
                                       2u, bb(sh_o, 0), bb(sh_o2, 0), NULL,
                                       NULL) == BM_ERR_ARG,
              "priv div b reject %d", r);
        CHECK(bm_gpu_bigint_divrem_u32(reject[r], bb(sh_a, 0), 4u, bb(sh_b, 0),
                                       2u, bb(pr_o, 0), bb(sh_o2, 0), NULL,
                                       NULL) == BM_ERR_ARG,
              "priv div q reject %d", r);
        CHECK(bm_gpu_bigint_divrem_u32(reject[r], bb(sh_a, 0), 4u, bb(sh_b, 0),
                                       2u, bb(sh_o, 0), bb(pr_o2, 0), NULL,
                                       NULL) == BM_ERR_ARG,
              "priv div r reject %d", r);
    }
    uint32_t qref[4], rref[2], qgot[4], rgot[2];
    bm_cpu_bigint_divrem_u32(d16, 4u, m16, 2u, qref, rref, NULL, NULL);
    for (int a = 0; a < 2; a++) {
        CHECK(bm_gpu_bigint_divrem_u32(accept[a], bb(pr_a, 0), 4u, bb(pr_b, 0),
                                       2u, bb(pr_o, 0), bb(pr_o2, 0), NULL,
                                       NULL) == BM_OK,
              "priv div accept %d", a);
        read_private(dev, q, pr_o, qgot, 16u);
        read_private(dev, q, pr_o2, rgot, 8u);
        CHECK(memcmp(qgot, qref, 16u) == 0 && memcmp(rgot, rref, 8u) == 0,
              "priv div exact %d", a);
    }

    // ISqrt (n_a=4): every active slot private
    for (int r = 0; r < 2; r++) {
        CHECK(bm_gpu_bigint_isqrt_u32(reject[r], bb(pr_a, 0), 4u, bb(sh_o, 0),
                                      bb(sh_o2, 0), NULL, NULL) == BM_ERR_ARG,
              "priv isqrt a reject %d", r);
        CHECK(bm_gpu_bigint_isqrt_u32(reject[r], bb(sh_a, 0), 4u, bb(pr_o, 0),
                                      bb(sh_o2, 0), NULL, NULL) == BM_ERR_ARG,
              "priv isqrt s reject %d", r);
        CHECK(bm_gpu_bigint_isqrt_u32(reject[r], bb(sh_a, 0), 4u, bb(sh_o, 0),
                                      bb(pr_o2, 0), NULL, NULL) == BM_ERR_ARG,
              "priv isqrt r reject %d", r);
    }
    uint32_t sref[2], srref[3], sgot[2], srgot[3];
    bm_cpu_bigint_isqrt_u32(d16, 4u, sref, srref, NULL, NULL);
    for (int a = 0; a < 2; a++) {
        CHECK(bm_gpu_bigint_isqrt_u32(accept[a], bb(pr_a, 0), 4u, bb(pr_o, 0),
                                      bb(pr_o2, 0), NULL, NULL) == BM_OK,
              "priv isqrt accept %d", a);
        read_private(dev, q, pr_o, sgot, 8u);
        read_private(dev, q, pr_o2, srgot, 12u);
        CHECK(memcmp(sgot, sref, 8u) == 0 && memcmp(srgot, srref, 12u) == 0,
              "priv isqrt exact %d", a);
    }

    // ModExp (batch=1, n_limbs=16): every active slot private
    for (int r = 0; r < 2; r++) {
        CHECK(bm_gpu_bigint_modexp_u32(reject[r], bb(pr_a, 0), bb(sh_e, 0),
                                       bb(sh_b, 0), bb(sh_o, 0), 1u, 16u, NULL,
                                       NULL) == BM_ERR_ARG,
              "priv modexp a %d", r);
        CHECK(bm_gpu_bigint_modexp_u32(reject[r], bb(sh_a, 0), bb(pr_e, 0),
                                       bb(sh_b, 0), bb(sh_o, 0), 1u, 16u, NULL,
                                       NULL) == BM_ERR_ARG,
              "priv modexp e %d", r);
        CHECK(bm_gpu_bigint_modexp_u32(reject[r], bb(sh_a, 0), bb(sh_e, 0),
                                       bb(pr_b, 0), bb(sh_o, 0), 1u, 16u, NULL,
                                       NULL) == BM_ERR_ARG,
              "priv modexp m %d", r);
        CHECK(bm_gpu_bigint_modexp_u32(reject[r], bb(sh_a, 0), bb(sh_e, 0),
                                       bb(sh_b, 0), bb(pr_o, 0), 1u, 16u, NULL,
                                       NULL) == BM_ERR_ARG,
              "priv modexp o %d", r);
    }
    uint32_t meref[16], megot[16];
    bm_cpu_bigint_modexp_u32(d16, e16, m16, meref, 1u, 16u, NULL, NULL);
    for (int a = 0; a < 2; a++) {
        CHECK(bm_gpu_bigint_modexp_u32(accept[a], bb(pr_a, 0), bb(pr_e, 0),
                                       bb(pr_b, 0), bb(pr_o, 0), 1u, 16u, NULL,
                                       NULL) == BM_OK,
              "priv modexp accept %d", a);
        read_private(dev, q, pr_o, megot, 64u);
        CHECK(memcmp(megot, meref, 64u) == 0, "priv modexp exact %d", a);
    }

    // GCD (batch=1, n_limbs=4): every active slot private
    for (int r = 0; r < 2; r++) {
        CHECK(bm_gpu_bigint_gcd_u32(reject[r], bb(pr_a, 0), bb(sh_b, 0),
                                    bb(sh_o, 0), bb(sh_o2, 0), 1u, 4u, NULL,
                                    NULL) == BM_ERR_ARG,
              "priv gcd a %d", r);
        CHECK(bm_gpu_bigint_gcd_u32(reject[r], bb(sh_a, 0), bb(pr_b, 0),
                                    bb(sh_o, 0), bb(sh_o2, 0), 1u, 4u, NULL,
                                    NULL) == BM_ERR_ARG,
              "priv gcd b %d", r);
        CHECK(bm_gpu_bigint_gcd_u32(reject[r], bb(sh_a, 0), bb(sh_b, 0),
                                    bb(pr_o, 0), bb(sh_o2, 0), 1u, 4u, NULL,
                                    NULL) == BM_ERR_ARG,
              "priv gcd g %d", r);
        CHECK(bm_gpu_bigint_gcd_u32(reject[r], bb(sh_a, 0), bb(sh_b, 0),
                                    bb(sh_o, 0), bb(pr_o2, 0), 1u, 4u, NULL,
                                    NULL) == BM_ERR_ARG,
              "priv gcd inv %d", r);
    }
    uint32_t gref4[4], iref4[4], ggot4[4], igot4[4];
    bm_cpu_bigint_gcd_u32(d16, m16, gref4, iref4, 1u, 4u, NULL, NULL);
    for (int a = 0; a < 2; a++) {
        CHECK(bm_gpu_bigint_gcd_u32(accept[a], bb(pr_a, 0), bb(pr_b, 0),
                                    bb(pr_o, 0), bb(pr_o2, 0), 1u, 4u, NULL,
                                    NULL) == BM_OK,
              "priv gcd accept %d", a);
        read_private(dev, q, pr_o, ggot4, 16u);
        read_private(dev, q, pr_o2, igot4, 16u);
        CHECK(memcmp(ggot4, gref4, 16u) == 0 && memcmp(igot4, iref4, 16u) == 0,
              "priv gcd exact %d", a);
    }

    // IsPrime (batch=1, n_limbs=4): every active slot private
    for (int r = 0; r < 2; r++) {
        CHECK(bm_gpu_bigint_is_prime_u32(reject[r], bb(pr_a, 0), bb(sh_o, 0),
                                         1u, 4u, 0u, NULL, NULL) == BM_ERR_ARG,
              "priv prime a %d", r);
        CHECK(bm_gpu_bigint_is_prime_u32(reject[r], bb(sh_a, 0), bb(pr_o, 0),
                                         1u, 4u, 0u, NULL, NULL) == BM_ERR_ARG,
              "priv prime o %d", r);
    }
    uint8_t pref = 0u, pgot = 0x5Au;
    bm_cpu_bigint_is_prime_u32(d16, &pref, 1u, 4u, 0u, NULL, NULL);
    for (int a = 0; a < 2; a++) {
        CHECK(bm_gpu_bigint_is_prime_u32(accept[a], bb(pr_a, 0), bb(pr_o, 0),
                                         1u, 4u, 0u, NULL, NULL) == BM_OK,
              "priv prime accept %d", a);
        read_private(dev, q, pr_o, &pgot, 1u);
        CHECK(pgot == pref, "priv prime exact %d", a);
    }

    bm_gpu_bigint_free(eng_gpu);
    bm_gpu_bigint_free(eng_auto);
    bm_gpu_bigint_free(eng_cpu);
    bm_gpu_bigint_free(eng_het);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    uint64_t rng = 0xDEADBEEF00112233ull;
    char msg[256];
    bm_gpu_bigint *het = NULL;
    CHECK(bm_gpu_bigint_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIGINT_HETERO, &het, msg, sizeof msg) ==
              BM_OK,
          "het create");

    // Non-multiple GCD width W=5 (20 B stride -> cacheline step = 32), plus
    // offset = 4u to verify non-128B base offset safety!
    const uint32_t batch = 320u;
    const uint32_t w = 5u;
    const size_t bytes = (size_t)batch * w * 4u;
    id<MTLBuffer> ba = make_shared(dev, bytes + 16u, NULL);
    id<MTLBuffer> bb_buf = make_shared(dev, bytes + 16u, NULL);
    id<MTLBuffer> bg = make_shared(dev, bytes + 16u, NULL);
    id<MTLBuffer> bi = make_shared(dev, bytes + 16u, NULL);
    fill_rand_u32((uint32_t *)((uint8_t *)ba.contents + 4u), (size_t)batch * w,
                  &rng);
    fill_rand_u32((uint32_t *)((uint8_t *)bb_buf.contents + 4u),
                  (size_t)batch * w, &rng);
    uint32_t *gref = (uint32_t *)malloc(bytes);
    uint32_t *iref = (uint32_t *)malloc(bytes);
    bm_cpu_bigint_gcd_u32((const uint32_t *)((const uint8_t *)ba.contents + 4u),
                          (const uint32_t *)((const uint8_t *)bb_buf.contents + 4u),
                          gref, iref, batch, w, NULL, NULL);

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_bigint_set_split(het, splits[si]) == BM_OK, "set split");
        memset(bg.contents, 0xA5, bytes + 16u);
        memset(bi.contents, 0xA5, bytes + 16u);
        CHECK(bm_gpu_bigint_gcd_u32(het, bb(ba, 4u), bb(bb_buf, 4u), bb(bg, 4u),
                                    bb(bi, 4u), batch, w, NULL, NULL) == BM_OK,
              "het gcd off=4 split=%.2f", splits[si]);
        CHECK(memcmp((const uint8_t *)bg.contents + 4u, gref, bytes) == 0,
              "het gcd g mismatch split=%.2f", splits[si]);
        CHECK(memcmp((const uint8_t *)bi.contents + 4u, iref, bytes) == 0,
              "het gcd i mismatch split=%.2f", splits[si]);
        CHECK(check_canary((const uint8_t *)bg.contents, 4u) &&
                  check_canary((const uint8_t *)bg.contents + 4u + bytes, 12u),
              "het gcd canary split=%.2f", splits[si]);
    }

    // Extreme splits + 66-call adaptive recalibration with info == NULL on
    // modexp (512b) and is_prime (uint8_t, 128B stride)
    CHECK(bm_gpu_bigint_set_split(het, 0.0f) == BM_OK, "restore auto split");
    {
        const uint32_t mb = 512u, mw = 16u;
        const size_t mbytes = (size_t)mb * mw * 4u;
        id<MTLBuffer> ma = make_shared(dev, mbytes, NULL);
        id<MTLBuffer> me = make_shared(dev, mbytes, NULL);
        id<MTLBuffer> mm = make_shared(dev, mbytes, NULL);
        id<MTLBuffer> mo = make_shared(dev, mbytes, NULL);
        fill_rand_u32((uint32_t *)ma.contents, (size_t)mb * mw, &rng);
        fill_rand_u32((uint32_t *)me.contents, (size_t)mb * mw, &rng);
        fill_rand_u32((uint32_t *)mm.contents, (size_t)mb * mw, &rng);
        for (uint32_t i = 0u; i < mb; i++) {
            ((uint32_t *)mm.contents)[i * mw] |= 1u;
        }
        uint32_t *mref = (uint32_t *)malloc(mbytes);
        bm_cpu_bigint_modexp_u32((const uint32_t *)ma.contents,
                                 (const uint32_t *)me.contents,
                                 (const uint32_t *)mm.contents, mref, mb, mw,
                                 NULL, NULL);
        for (int c = 0; c < 66; c++) {
            CHECK(bm_gpu_bigint_modexp_u32(het, bb(ma, 0), bb(me, 0), bb(mm, 0),
                                           bb(mo, 0), mb, mw, NULL, NULL) ==
                      BM_OK,
                  "het modexp 66-call %d", c);
        }
        CHECK(memcmp(mo.contents, mref, mbytes) == 0,
              "het modexp 66-call exact");
        free(mref);
    }
    {
        const uint32_t pb = 512u, pw = 4u;
        id<MTLBuffer> pa = make_shared(dev, (size_t)pb * pw * 4u, NULL);
        id<MTLBuffer> po = make_shared(dev, pb + 16u, NULL);
        fill_rand_u32((uint32_t *)pa.contents, (size_t)pb * pw, &rng);
        for (uint32_t i = 0u; i < pb; i++) {
            ((uint32_t *)pa.contents)[i * pw] |= 1u;
        }
        uint8_t *pref = (uint8_t *)malloc(pb);
        bm_cpu_bigint_is_prime_u32((const uint32_t *)pa.contents, pref, pb, pw,
                                   4u, NULL, NULL);
        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_bigint_set_split(het, splits[si]) == BM_OK,
                  "prime split");
            memset(po.contents, 0xA5, pb + 16u);
            CHECK(bm_gpu_bigint_is_prime_u32(het, bb(pa, 0), bb(po, 4u), pb, pw,
                                             4u, NULL, NULL) == BM_OK,
                  "het prime off=4 split=%.2f", splits[si]);
            CHECK(memcmp((const uint8_t *)po.contents + 4u, pref, pb) == 0,
                  "het prime mismatch split=%.2f", splits[si]);
            CHECK(check_canary((const uint8_t *)po.contents, 4u) &&
                      check_canary((const uint8_t *)po.contents + 4u + pb, 12u),
                  "het prime canary split=%.2f", splits[si]);
        }
        CHECK(bm_gpu_bigint_set_split(het, 0.0f) == BM_OK, "prime auto");
        for (int c = 0; c < 66; c++) {
            CHECK(bm_gpu_bigint_is_prime_u32(het, bb(pa, 0), bb(po, 0), pb, pw,
                                             4u, NULL, NULL) == BM_OK,
                  "het prime 66-call %d", c);
        }
        CHECK(memcmp(po.contents, pref, pb) == 0, "het prime 66-call exact");
        free(pref);
    }

    free(gref);
    free(iref);
    bm_gpu_bigint_free(het);
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q)
{
    uint64_t rng = 0x1020304050607080ull;
    char msg[256];
    bm_gpu_bigint *eng = NULL;
    CHECK(bm_gpu_bigint_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIGINT_GPU, &eng, msg, sizeof msg) == BM_OK,
          "encode create");

    const size_t off4 = 4u;
    const size_t pad = 32u;

    // Prepare inputs for all 6 ops at off4 = 4u
    const uint32_t mul_n = 256u, mul_b = 4u;
    const size_t mul_in_b = (size_t)mul_b * mul_n * 4u;
    const size_t mul_out_b = (size_t)mul_b * (2u * mul_n) * 4u;
    id<MTLBuffer> ma = make_shared(dev, off4 + mul_in_b + pad, NULL);
    id<MTLBuffer> mb = make_shared(dev, off4 + mul_in_b + pad, NULL);
    id<MTLBuffer> mo = make_shared(dev, off4 + mul_out_b + pad, NULL);
    id<MTLBuffer> ms = make_shared(dev, off4 + 32u + pad, NULL);
    memset(mo.contents, 0xA5, mo.length);
    memset(ms.contents, 0xA5, ms.length);
    fill_rand_u32((uint32_t *)((uint8_t *)ma.contents + off4), mul_b * mul_n,
                  &rng);
    fill_rand_u32((uint32_t *)((uint8_t *)mb.contents + off4), mul_b * mul_n,
                  &rng);

    const uint32_t div_na = 512u, div_nb = 256u;
    id<MTLBuffer> da = make_shared(dev, off4 + div_na * 4u + pad, NULL);
    id<MTLBuffer> db = make_shared(dev, off4 + div_nb * 4u + pad, NULL);
    id<MTLBuffer> dq = make_shared(dev, off4 + div_na * 4u + pad, NULL);
    id<MTLBuffer> dr = make_shared(dev, off4 + div_nb * 4u + pad, NULL);
    id<MTLBuffer> ds = make_shared(dev, off4 + 32u + pad, NULL);
    memset(dq.contents, 0xA5, dq.length);
    memset(dr.contents, 0xA5, dr.length);
    memset(ds.contents, 0xA5, ds.length);
    fill_rand_u32((uint32_t *)((uint8_t *)da.contents + off4), div_na, &rng);
    fill_rand_u32((uint32_t *)((uint8_t *)db.contents + off4), div_nb, &rng);
    ((uint32_t *)((uint8_t *)db.contents + off4))[div_nb - 1u] |= 1u;

    const uint32_t sq_na = 256u;
    const uint32_t sq_ns = bm_bigint_isqrt_s_limbs(sq_na);
    const uint32_t sq_nr = bm_bigint_isqrt_r_limbs(sq_na);
    id<MTLBuffer> qa = make_shared(dev, off4 + sq_na * 4u + pad, NULL);
    id<MTLBuffer> qs = make_shared(dev, off4 + sq_ns * 4u + pad, NULL);
    id<MTLBuffer> qr = make_shared(dev, off4 + sq_nr * 4u + pad, NULL);
    id<MTLBuffer> qsum = make_shared(dev, off4 + 32u + pad, NULL);
    memset(qs.contents, 0xA5, qs.length);
    memset(qr.contents, 0xA5, qr.length);
    memset(qsum.contents, 0xA5, qsum.length);
    fill_rand_u32((uint32_t *)((uint8_t *)qa.contents + off4), sq_na, &rng);

    const uint32_t me_b = 32u, me_w = 16u;
    const size_t me_bytes = (size_t)me_b * me_w * 4u;
    id<MTLBuffer> ea = make_shared(dev, off4 + me_bytes + pad, NULL);
    id<MTLBuffer> ee = make_shared(dev, off4 + me_bytes + pad, NULL);
    id<MTLBuffer> em = make_shared(dev, off4 + me_bytes + pad, NULL);
    id<MTLBuffer> eo = make_shared(dev, off4 + me_bytes + pad, NULL);
    id<MTLBuffer> es = make_shared(dev, off4 + 32u + pad, NULL);
    memset(eo.contents, 0xA5, eo.length);
    memset(es.contents, 0xA5, es.length);
    fill_rand_u32((uint32_t *)((uint8_t *)ea.contents + off4), me_b * me_w,
                  &rng);
    fill_rand_u32((uint32_t *)((uint8_t *)ee.contents + off4), me_b * me_w,
                  &rng);
    fill_rand_u32((uint32_t *)((uint8_t *)em.contents + off4), me_b * me_w,
                  &rng);
    for (uint32_t i = 0u; i < me_b; i++) {
        ((uint32_t *)((uint8_t *)em.contents + off4))[i * me_w] |= 1u;
    }

    const uint32_t g_b = 32u, g_w = 8u;
    const size_t g_bytes = (size_t)g_b * g_w * 4u;
    id<MTLBuffer> ga = make_shared(dev, off4 + g_bytes + pad, NULL);
    id<MTLBuffer> gb = make_shared(dev, off4 + g_bytes + pad, NULL);
    id<MTLBuffer> go = make_shared(dev, off4 + g_bytes + pad, NULL);
    id<MTLBuffer> gi = make_shared(dev, off4 + g_bytes + pad, NULL);
    id<MTLBuffer> gs = make_shared(dev, off4 + 32u + pad, NULL);
    memset(go.contents, 0xA5, go.length);
    memset(gi.contents, 0xA5, gi.length);
    memset(gs.contents, 0xA5, gs.length);
    fill_rand_u32((uint32_t *)((uint8_t *)ga.contents + off4), g_b * g_w, &rng);
    fill_rand_u32((uint32_t *)((uint8_t *)gb.contents + off4), g_b * g_w, &rng);

    const uint32_t p_b = 64u, p_w = 8u;
    const size_t p_in = (size_t)p_b * p_w * 4u;
    id<MTLBuffer> pa = make_shared(dev, off4 + p_in + pad, NULL);
    id<MTLBuffer> po = make_shared(dev, off4 + p_b + pad, NULL);
    id<MTLBuffer> ps = make_shared(dev, off4 + 32u + pad, NULL);
    memset(po.contents, 0xA5, po.length);
    memset(ps.contents, 0xA5, ps.length);
    fill_rand_u32((uint32_t *)((uint8_t *)pa.contents + off4), p_b * p_w, &rng);
    for (uint32_t i = 0u; i < p_b; i++) {
        ((uint32_t *)((uint8_t *)pa.contents + off4))[i * p_w] |= 1u;
    }

    // Chain ALL SIX _encode calls into ONE single MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    void *vcb = (__bridge void *)cb;
    CHECK(bm_gpu_bigint_mul_u32_encode(eng, vcb, bb(ma, off4), mul_n,
                                       bb(mb, off4), mul_n, bb(mo, off4), mul_b,
                                       bb(ms, off4)) == BM_OK,
          "encode mul");
    CHECK(bm_gpu_bigint_divrem_u32_encode(eng, vcb, bb(da, off4), div_na,
                                          bb(db, off4), div_nb, bb(dq, off4),
                                          bb(dr, off4), bb(ds, off4)) == BM_OK,
          "encode divrem");
    CHECK(bm_gpu_bigint_isqrt_u32_encode(eng, vcb, bb(qa, off4), sq_na,
                                         bb(qs, off4), bb(qr, off4),
                                         bb(qsum, off4)) == BM_OK,
          "encode isqrt");
    CHECK(bm_gpu_bigint_modexp_u32_encode(eng, vcb, bb(ea, off4), bb(ee, off4),
                                          bb(em, off4), bb(eo, off4), me_b,
                                          me_w, bb(es, off4)) == BM_OK,
          "encode modexp");
    CHECK(bm_gpu_bigint_gcd_u32_encode(eng, vcb, bb(ga, off4), bb(gb, off4),
                                       bb(go, off4), bb(gi, off4), g_b, g_w,
                                       bb(gs, off4)) == BM_OK,
          "encode gcd");
    CHECK(bm_gpu_bigint_is_prime_u32_encode(
              eng, vcb, bb(pa, off4), bb(po, off4), p_b, p_w, 0u,
              BM_BIGINT_FLAG_BPSW, bb(ps, off4)) == BM_OK,
          "encode is_prime");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB completed");

    // Verify all 6 outputs match CPU bit-for-bit + ALL 0xA5 canaries intact!
    uint32_t *mref = (uint32_t *)malloc(mul_out_b);
    bm_cpu_bigint_mul_u32((const uint32_t *)((const uint8_t *)ma.contents + off4),
                          mul_n,
                          (const uint32_t *)((const uint8_t *)mb.contents + off4),
                          mul_n, mref, mul_b, NULL, NULL);
    CHECK(memcmp((const uint8_t *)mo.contents + off4, mref, mul_out_b) == 0,
          "encode mul exact");
    CHECK(check_canary((const uint8_t *)mo.contents, off4) &&
              check_canary((const uint8_t *)mo.contents + off4 + mul_out_b, pad),
          "encode mul canary");
    CHECK(check_canary((const uint8_t *)ms.contents, off4) &&
              check_canary((const uint8_t *)ms.contents + off4 + 32u, pad),
          "encode mul sum canary");
    const uint32_t *ms_w = (const uint32_t *)((const uint8_t *)ms.contents + off4);
    CHECK(ms_w[0] == mul_b && ms_w[1] == 2u * mul_n && ms_w[2] == 0u,
          "encode mul summary");

    uint32_t *dqref = (uint32_t *)malloc(div_na * 4u);
    uint32_t *drref = (uint32_t *)malloc(div_nb * 4u);
    bm_cpu_bigint_divrem_u32(
        (const uint32_t *)((const uint8_t *)da.contents + off4), div_na,
        (const uint32_t *)((const uint8_t *)db.contents + off4), div_nb, dqref,
        drref, NULL, NULL);
    CHECK(memcmp((const uint8_t *)dq.contents + off4, dqref, div_na * 4u) == 0 &&
              memcmp((const uint8_t *)dr.contents + off4, drref, div_nb * 4u) ==
                  0,
          "encode divrem exact");
    CHECK(check_canary((const uint8_t *)dq.contents, off4) &&
              check_canary((const uint8_t *)dq.contents + off4 + div_na * 4u,
                           pad) &&
              check_canary((const uint8_t *)dr.contents, off4) &&
              check_canary((const uint8_t *)dr.contents + off4 + div_nb * 4u,
                           pad) &&
              check_canary((const uint8_t *)ds.contents, off4) &&
              check_canary((const uint8_t *)ds.contents + off4 + 32u, pad),
          "encode divrem canaries");
    const uint32_t *ds_w = (const uint32_t *)((const uint8_t *)ds.contents + off4);
    CHECK(ds_w[0] == 1u && ds_w[1] == div_na && ds_w[2] == 0u,
          "encode divrem summary");

    uint32_t *qsref = (uint32_t *)malloc(sq_ns * 4u);
    uint32_t *qrref = (uint32_t *)malloc(sq_nr * 4u);
    bm_cpu_bigint_isqrt_u32(
        (const uint32_t *)((const uint8_t *)qa.contents + off4), sq_na, qsref,
        qrref, NULL, NULL);
    CHECK(memcmp((const uint8_t *)qs.contents + off4, qsref, sq_ns * 4u) == 0 &&
              memcmp((const uint8_t *)qr.contents + off4, qrref, sq_nr * 4u) ==
                  0,
          "encode isqrt exact");
    CHECK(check_canary((const uint8_t *)qs.contents, off4) &&
              check_canary((const uint8_t *)qs.contents + off4 + sq_ns * 4u,
                           pad) &&
              check_canary((const uint8_t *)qr.contents, off4) &&
              check_canary((const uint8_t *)qr.contents + off4 + sq_nr * 4u,
                           pad) &&
              check_canary((const uint8_t *)qsum.contents, off4) &&
              check_canary((const uint8_t *)qsum.contents + off4 + 32u, pad),
          "encode isqrt canaries");

    uint32_t *eref = (uint32_t *)malloc(me_bytes);
    bm_cpu_bigint_modexp_u32(
        (const uint32_t *)((const uint8_t *)ea.contents + off4),
        (const uint32_t *)((const uint8_t *)ee.contents + off4),
        (const uint32_t *)((const uint8_t *)em.contents + off4), eref, me_b,
        me_w, NULL, NULL);
    CHECK(memcmp((const uint8_t *)eo.contents + off4, eref, me_bytes) == 0,
          "encode modexp exact");
    CHECK(check_canary((const uint8_t *)eo.contents, off4) &&
              check_canary((const uint8_t *)eo.contents + off4 + me_bytes,
                           pad) &&
              check_canary((const uint8_t *)es.contents, off4) &&
              check_canary((const uint8_t *)es.contents + off4 + 32u, pad),
          "encode modexp canaries");
    const uint32_t *es_w = (const uint32_t *)((const uint8_t *)es.contents + off4);
    CHECK(es_w[0] == me_b && es_w[1] == me_w && es_w[2] == 0u,
          "encode modexp summary");

    uint32_t *gref = (uint32_t *)malloc(g_bytes);
    uint32_t *iref = (uint32_t *)malloc(g_bytes);
    bm_bigint_info gc_info;
    bm_cpu_bigint_gcd_u32((const uint32_t *)((const uint8_t *)ga.contents + off4),
                          (const uint32_t *)((const uint8_t *)gb.contents + off4),
                          gref, iref, g_b, g_w, NULL, &gc_info);
    CHECK(memcmp((const uint8_t *)go.contents + off4, gref, g_bytes) == 0 &&
              memcmp((const uint8_t *)gi.contents + off4, iref, g_bytes) == 0,
          "encode gcd exact");
    CHECK(check_canary((const uint8_t *)go.contents, off4) &&
              check_canary((const uint8_t *)go.contents + off4 + g_bytes, pad) &&
              check_canary((const uint8_t *)gi.contents, off4) &&
              check_canary((const uint8_t *)gi.contents + off4 + g_bytes, pad) &&
              check_canary((const uint8_t *)gs.contents, off4) &&
              check_canary((const uint8_t *)gs.contents + off4 + 32u, pad),
          "encode gcd canaries");
    const uint32_t *gs_w = (const uint32_t *)((const uint8_t *)gs.contents + off4);
    CHECK(gs_w[0] == g_b && gs_w[1] == g_w && gs_w[2] == 0u &&
              gs_w[3] == gc_info.events,
          "encode gcd summary");

    uint8_t *pref = (uint8_t *)malloc(p_b);
    bm_bigint_info pr_info;
    bm_bigint_params pr_p = {0u, BM_BIGINT_FLAG_BPSW};
    bm_cpu_bigint_is_prime_u32(
        (const uint32_t *)((const uint8_t *)pa.contents + off4), pref, p_b, p_w,
        0u, &pr_p, &pr_info);
    CHECK(memcmp((const uint8_t *)po.contents + off4, pref, p_b) == 0,
          "encode prime exact");
    CHECK(check_canary((const uint8_t *)po.contents, off4) &&
              check_canary((const uint8_t *)po.contents + off4 + p_b, pad) &&
              check_canary((const uint8_t *)ps.contents, off4) &&
              check_canary((const uint8_t *)ps.contents + off4 + 32u, pad),
          "encode prime canaries");
    const uint32_t *ps_w = (const uint32_t *)((const uint8_t *)ps.contents + off4);
    CHECK(ps_w[0] == p_b && ps_w[1] == p_w && ps_w[2] == 0u &&
              ps_w[3] == pr_info.events,
          "encode prime summary");

    // Verify _encode error summary[2] == 2 for divrem b==0 and modexp even m
    memset((uint8_t *)db.contents + off4, 0, div_nb * 4u);
    ((uint32_t *)((uint8_t *)em.contents + off4))[0] &= ~1u;
    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    CHECK(bm_gpu_bigint_divrem_u32_encode(eng, (__bridge void *)cb2,
                                          bb(da, off4), div_na, bb(db, off4),
                                          div_nb, bb(dq, off4), bb(dr, off4),
                                          bb(ds, off4)) == BM_OK,
          "encode divrem err");
    CHECK(bm_gpu_bigint_modexp_u32_encode(
              eng, (__bridge void *)cb2, bb(ea, off4), bb(ee, off4),
              bb(em, off4), bb(eo, off4), me_b, me_w, bb(es, off4)) == BM_OK,
          "encode modexp err");
    [cb2 commit];
    [cb2 waitUntilCompleted];
    CHECK(ds_w[2] == 2u, "encode divrem b==0 summary status=%u", ds_w[2]);
    CHECK(es_w[2] == 2u, "encode modexp even m summary status=%u", es_w[2]);

    free(mref);
    free(dqref);
    free(drref);
    free(qsref);
    free(qrref);
    free(eref);
    free(gref);
    free(iref);
    free(pref);
    bm_gpu_bigint_free(eng);
}

typedef struct hw_tsan_arg {
    bm_gpu_bigint *eng;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint32_t tid;
    int errs;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    @autoreleasepool {
        hw_tsan_arg *A = (hw_tsan_arg *)varg;
        uint64_t rng =
            0xABCD1234567890EFull ^ ((uint64_t)A->tid * 0x9E3779B97F4A7C15ull);
        const uint32_t b = 128u, w = 16u;
        const size_t bytes = (size_t)b * w * 4u;
        id<MTLBuffer> ba = make_shared(A->dev, bytes, NULL);
        id<MTLBuffer> be = make_shared(A->dev, bytes, NULL);
        id<MTLBuffer> bm = make_shared(A->dev, bytes, NULL);
        id<MTLBuffer> bo = make_shared(A->dev, bytes, NULL);
        id<MTLBuffer> bp = make_shared(A->dev, b, NULL);
        fill_rand_u32((uint32_t *)ba.contents, b * w, &rng);
        fill_rand_u32((uint32_t *)be.contents, b * w, &rng);
        fill_rand_u32((uint32_t *)bm.contents, b * w, &rng);
        for (uint32_t i = 0u; i < b; i++) {
            ((uint32_t *)bm.contents)[i * w] |= 1u;
        }
        bm_bigint_params p2 = {2u, 0u};
        bm_bigint_buf nil_b = {NULL, 0u};
        for (int it = 0; it < 4; it++) {
            if (bm_gpu_bigint_modexp_u32(A->eng, bb(ba, 0), bb(be, 0),
                                         bb(bm, 0), bb(bo, 0), b, w, &p2,
                                         NULL) != BM_OK) {
                A->errs++;
            }
            if (bm_gpu_bigint_gcd_u32(A->eng, bb(ba, 0), bb(bm, 0), bb(bo, 0),
                                      nil_b, b, 8u, &p2, NULL) != BM_OK) {
                A->errs++;
            }
            id<MTLCommandBuffer> cb = [A->q commandBuffer];
            if (bm_gpu_bigint_is_prime_u32_encode(
                    A->eng, (__bridge void *)cb, bb(ba, 0), bb(bp, 0), b, 4u,
                    4u, 0u, nil_b) != BM_OK) {
                A->errs++;
            }
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    return NULL;
}

static void test_hw_shared_handle_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_bigint *eng = NULL;
    CHECK(bm_gpu_bigint_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIGINT_HETERO, &eng, msg, sizeof msg) ==
              BM_OK,
          "hw tsan create");
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].eng = eng;
        args[i].dev = dev;
        args[i].q = q;
        args[i].tid = (uint32_t)i;
        args[i].errs = 0;
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].errs == 0, "hw tsan worker %d errs=%d", i, args[i].errs);
    }
    bm_gpu_bigint_free(eng);
}

static void test_hw_auto_route(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_bigint *eng_auto = NULL, *eng_cpu = NULL;
    CHECK(bm_gpu_bigint_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIGINT_AUTO, &eng_auto, msg, sizeof msg) ==
              BM_OK,
          "auto route create: %s", msg);
    CHECK(bm_gpu_bigint_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIGINT_CPU, &eng_cpu, msg, sizeof msg) ==
              BM_OK,
          "auto route create cpu: %s", msg);
    if (eng_auto == NULL || eng_cpu == NULL) return;

    // (n_a, n_b, batch, expect_cpu): unequal operands whose smaller side fits the
    // CPU schoolbook window must take the CPU arm, symmetric large products stay
    // on the GPU. The route is read from the info the engine reports: gpu_items
    // is 0 when no command buffer ran for the call.
    const uint32_t shapes[][4] = {
        {4096, 2, 16, 1},     // 2 limbs vs 4096: CPU schoolbook (2.8 us vs 2.1 ms)
        {4096, 2, 1, 1},      // below the old cut already
        {1, 16384, 4, 1},     // 1 limb
        {48, 4096, 16, 1},    // exactly the schoolbook limit
        {4096, 49, 4, 1},     // one limb past the limit, tiny product
        {32, 32, 64, 1},      // small symmetric product
        {2048, 2048, 64, 1},  // symmetric, inside the CPU's local NTT band
        {4096, 4096, 16, 0},  // symmetric but past the CPU's local NTT
        {96, 4096, 32, 0},    // lopsided past the schoolbook window: GPU
        {2048, 2048, 16, 1},  // band keeps it: 2^22 products per item, 16 items
        {1024, 1024, 64, 1},  // band keeps it: 2^20 per item, 64 items
        {512, 512, 64, 1},    // band keeps it at exactly 2^18 products per item
        {512, 512, 256, 0},   // 256 items is past the band's pool-task cap
        {256, 256, 128, 0},   // 2^16 products per item is under the band's floor
        {200, 200, 4096, 0},  // 4096 items: 3.6x slower on the pooled CPU arm
        {4096, 2, 256, 1},    // schoolbook keeps 2^13 products per item
        {64, 64, 2048, 1},    // schoolbook keeps an item of 2^12 up to 2048 items
        {32, 32, 2048, 0},    // item of 2^10 at batch 2048: past the small-item cap
        {8, 8, 4096, 0},      // item of 2^6 at batch 4096: 1.2x slower on the CPU
        {1, 1, 65536, 0},     // one-limb items at batch 65536: 3.0x slower on the CPU
    };
    for (size_t s = 0u; s < sizeof shapes / sizeof shapes[0]; s++) {
        const uint32_t na = shapes[s][0], nb = shapes[s][1],
                       batch = shapes[s][2];
        const int want_cpu = (int)shapes[s][3];
        const uint32_t no = na + nb;
        const size_t ab = (size_t)batch * na * 4u;
        const size_t ab_b = (size_t)batch * nb * 4u;
        const size_t ob = (size_t)batch * no * 4u;
        id<MTLBuffer> ba = make_shared(dev, ab, NULL);
        id<MTLBuffer> bb_buf = make_shared(dev, ab_b, NULL);
        id<MTLBuffer> bo = make_shared(dev, ob, NULL);
        id<MTLBuffer> bo_cpu = make_shared(dev, ob, NULL);
        uint64_t rng = 0x1234567890ABCDEFull + (uint64_t)s;
        fill_rand_u32((uint32_t *)ba.contents, (size_t)batch * na, &rng);
        fill_rand_u32((uint32_t *)bb_buf.contents, (size_t)batch * nb, &rng);
        memset(bo.contents, 0xA5, ob);
        memset(bo_cpu.contents, 0x5A, ob);

        bm_bigint_info info;
        memset(&info, 0, sizeof info);
        CHECK(bm_gpu_bigint_mul_u32(eng_auto, bb(ba, 0), na, bb(bb_buf, 0), nb,
                                    bb(bo, 0), batch, NULL, &info) == BM_OK,
              "auto mul %u x %u b%u", na, nb, batch);
        CHECK(bm_gpu_bigint_mul_u32(eng_cpu, bb(ba, 0), na, bb(bb_buf, 0), nb,
                                    bb(bo_cpu, 0), batch, NULL, NULL) == BM_OK,
              "cpu mul %u x %u b%u", na, nb, batch);
        // The product is exact integer arithmetic: every engine writes the same
        // limbs, so AUTO must match the bytes the CPU arm produced.
        CHECK(memcmp(bo.contents, bo_cpu.contents, ob) == 0,
              "auto mul %u x %u b%u differs from the CPU arm", na, nb, batch);
        if (want_cpu) {
            CHECK(info.gpu_items == 0u && info.gpu_ns == 0.0,
                  "auto mul %u x %u b%u took the GPU (gpu_items=%u gpu_ns=%g)",
                  na, nb, batch, info.gpu_items, info.gpu_ns);
        } else {
            CHECK(info.gpu_items > 0u || info.gpu_ns > 0.0,
                  "auto mul %u x %u b%u took the CPU", na, nb, batch);
        }
    }
    bm_gpu_bigint_free(eng_cpu);
    bm_gpu_bigint_free(eng_auto);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            test_hw_lifecycle(dev, q);
            test_hw_parity_all_ops(dev, q);
            test_hw_auto_route(dev, q);
            test_hw_private_matrix(dev, q);
            test_hw_hetero_splits_and_recal(dev, q);
            test_hw_single_cb_encode_canaries(dev, q);
            test_hw_shared_handle_tsan(dev, q);
            printf("test_bigint hw: %s (failures=%d)\n",
                   g_fail == 0 ? "PASS" : "FAIL", g_fail);
            return g_fail == 0 ? 0 : 1;
        }
        test_helpers_and_validation();
        test_cpu_mul();
        test_cpu_divrem();
        test_cpu_isqrt();
        test_cpu_modexp();
        test_cpu_gcd();
        test_cpu_is_prime();
        test_cpu_tsan_stress();
        printf("test_bigint cpu: %s (failures=%d)\n",
               g_fail == 0 ? "PASS" : "FAIL", g_fail);
        return g_fail == 0 ? 0 : 1;
    }
}
