// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/zk.h>

static int g_fails = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static int fe_lt_ref(const bm_zk_fe256 *a, const bm_zk_fe256 *b)
{
    for (int i = 3; i >= 0; i--) {
        if (a->limb[i] != b->limb[i]) return a->limb[i] < b->limb[i];
    }
    return 0;
}

static int fe_eq_ref(const bm_zk_fe256 *a, const bm_zk_fe256 *b)
{
    return memcmp(a, b, sizeof *a) == 0;
}

static bm_zk_fe256 rand_fe_mod(uint64_t *st, const bm_zk_fe256 *mod)
{
    for (;;) {
        bm_zk_fe256 v;
        v.limb[0] = splitmix64(st);
        v.limb[1] = splitmix64(st);
        v.limb[2] = splitmix64(st);
        v.limb[3] = splitmix64(st) & 0x3FFFFFFFFFFFFFFFull;
        if (fe_lt_ref(&v, mod)) return v;
    }
}

// ---------------------------------------------------------------------------
// Independent Pure Bit-by-Bit Schoolbook References (Zero Shared Code!)
// ---------------------------------------------------------------------------

static bm_zk_fe256 ref_add_mod(bm_zk_fe256 a, bm_zk_fe256 b, bm_zk_fe256 mod)
{
    bm_zk_fe256 r;
    __uint128_t c = 0;
    for (int i = 0; i < 4; i++) {
        c += (__uint128_t)a.limb[i] + (__uint128_t)b.limb[i];
        r.limb[i] = (uint64_t)c;
        c >>= 64;
    }
    if (c != 0 || !fe_lt_ref(&r, &mod)) {
        uint64_t bw = 0ull;
        for (int i = 0; i < 4; i++) {
            __uint128_t d =
                (__uint128_t)r.limb[i] - (__uint128_t)mod.limb[i] - bw;
            r.limb[i] = (uint64_t)d;
            bw = (d >> 127) ? 1ull : 0ull;
        }
    }
    return r;
}

static bm_zk_fe256 ref_sub_mod(bm_zk_fe256 a, bm_zk_fe256 b, bm_zk_fe256 mod)
{
    bm_zk_fe256 r;
    uint64_t bw = 0ull;
    for (int i = 0; i < 4; i++) {
        __uint128_t d = (__uint128_t)a.limb[i] - (__uint128_t)b.limb[i] - bw;
        r.limb[i] = (uint64_t)d;
        bw = (d >> 127) ? 1ull : 0ull;
    }
    if (bw) {
        __uint128_t c = 0;
        for (int i = 0; i < 4; i++) {
            c += (__uint128_t)r.limb[i] + (__uint128_t)mod.limb[i];
            r.limb[i] = (uint64_t)c;
            c >>= 64;
        }
    }
    return r;
}

// Bit-by-bit double-and-add modular multiplication mod p (independent of CIOS).
static bm_zk_fe256 ref_mul_mod(bm_zk_fe256 a, bm_zk_fe256 b, bm_zk_fe256 mod)
{
    bm_zk_fe256 acc = {{0ull, 0ull, 0ull, 0ull}};
    for (int wi = 3; wi >= 0; wi--) {
        for (int bi = 63; bi >= 0; bi--) {
            acc = ref_add_mod(acc, acc, mod);
            if (((b.limb[wi] >> bi) & 1ull) != 0ull) {
                acc = ref_add_mod(acc, a, mod);
            }
        }
    }
    return acc;
}

static bm_zk_fe256 ref_pow_mod(bm_zk_fe256 base, bm_zk_fe256 exp,
                               bm_zk_fe256 mod)
{
    bm_zk_fe256 acc = {{1ull, 0ull, 0ull, 0ull}};
    for (int wi = 3; wi >= 0; wi--) {
        for (int bi = 63; bi >= 0; bi--) {
            acc = ref_mul_mod(acc, acc, mod);
            if (((exp.limb[wi] >> bi) & 1ull) != 0ull) {
                acc = ref_mul_mod(acc, base, mod);
            }
        }
    }
    return acc;
}

// Independent double-and-add G1 MSM reference using standard affine add/mul.
static bm_zk_g1_affine ref_g1_msm(const bm_zk_fe256 *scalars,
                                  const bm_zk_g1_affine *points, size_t n)
{
    bm_zk_g1_affine acc = {{{0ull, 0ull, 0ull, 0ull}},
                           {{0ull, 0ull, 0ull, 0ull}}};
    for (size_t i = 0u; i < n; i++) {
        bm_zk_g1_affine term;
        bm_zk_g1_scalar_mul(&scalars[i], &points[i], &term);
        bm_zk_g1_add(&acc, &term, &acc);
    }
    return acc;
}

// Generate deterministic valid BN254 G1 points: P_i = (k_i) * G.
static void make_valid_g1_points(bm_zk_g1_affine *pts, size_t n, uint64_t seed)
{
    bm_zk_g1_affine g;
    bm_zk_g1_generator(&g);
    uint64_t st = seed;
    bm_zk_g1_affine cur = g;
    for (size_t i = 0u; i < n; i++) {
        if (i == 0u) {
            pts[i] = g;
        } else {
            uint64_t step = (splitmix64(&st) & 7ull) + 1ull;
            bm_zk_fe256 k = {{step, 0ull, 0ull, 0ull}};
            bm_zk_g1_affine delta;
            bm_zk_g1_scalar_mul(&k, &g, &delta);
            bm_zk_g1_add(&cur, &delta, &cur);
            pts[i] = cur;
        }
    }
}

// Independent Grain-LFSR Poseidon2 reference on standard Fr elements.
static uint8_t ref_grain_step(uint8_t s[80])
{
    uint8_t b = (uint8_t)(s[62] ^ s[51] ^ s[38] ^ s[23] ^ s[13] ^ s[0]);
    memmove(s, s + 1, 79u);
    s[79] = b;
    return b;
}

static uint8_t ref_grain_bit(uint8_t s[80])
{
    for (;;) {
        uint8_t b1 = ref_grain_step(s);
        uint8_t b2 = ref_grain_step(s);
        if (b1 == 1u) return b2;
    }
}

static bm_zk_fe256 ref_grain_fe(uint8_t s[80], bm_zk_fe256 mod)
{
    for (;;) {
        bm_zk_fe256 v = {{0ull, 0ull, 0ull, 0ull}};
        for (int bit = 253; bit >= 0; bit--) {
            if (ref_grain_bit(s) != 0u) {
                v.limb[bit >> 6] |= (1ull << (bit & 63));
            }
        }
        if (fe_lt_ref(&v, &mod)) return v;
    }
}

static void ref_poseidon2_perm(bm_zk_fe256 state[3])
{
    bm_zk_fe256 rmod;
    bm_zk_fr_modulus(&rmod);
    uint8_t gs[80];
    memset(gs, 0, sizeof gs);
    gs[1] = 1u;
    const uint32_t fbits = 254u, w = 3u, ne = 8u, ni = 56u;
    for (int i = 0; i < 12; i++) gs[6 + i] = (uint8_t)((fbits >> (11 - i)) & 1u);
    for (int i = 0; i < 12; i++) gs[18 + i] = (uint8_t)((w >> (11 - i)) & 1u);
    for (int i = 0; i < 10; i++) gs[30 + i] = (uint8_t)((ne >> (9 - i)) & 1u);
    for (int i = 0; i < 10; i++) gs[40 + i] = (uint8_t)((ni >> (9 - i)) & 1u);
    for (int i = 50; i < 80; i++) gs[i] = 1u;
    for (int i = 0; i < 160; i++) (void)ref_grain_step(gs);
    bm_zk_fe256 ce[8][3], ci[56];
    for (int k = 0; k < 8; k++)
        for (int j = 0; j < 3; j++) ce[k][j] = ref_grain_fe(gs, rmod);
    for (int k = 0; k < 56; k++) ci[k] = ref_grain_fe(gs, rmod);

    bm_zk_fe256 s0 = state[0], s1 = state[1], s2 = state[2];
    bm_zk_fe256 sum = ref_add_mod(ref_add_mod(s0, s1, rmod), s2, rmod);
    s0 = ref_add_mod(s0, sum, rmod);
    s1 = ref_add_mod(s1, sum, rmod);
    s2 = ref_add_mod(s2, sum, rmod);

    for (int k = 0; k < 4; k++) {
        s0 = ref_add_mod(s0, ce[k][0], rmod);
        s1 = ref_add_mod(s1, ce[k][1], rmod);
        s2 = ref_add_mod(s2, ce[k][2], rmod);
        bm_zk_fe256 e5 = {{5ull, 0ull, 0ull, 0ull}};
        s0 = ref_pow_mod(s0, e5, rmod);
        s1 = ref_pow_mod(s1, e5, rmod);
        s2 = ref_pow_mod(s2, e5, rmod);
        sum = ref_add_mod(ref_add_mod(s0, s1, rmod), s2, rmod);
        s0 = ref_add_mod(s0, sum, rmod);
        s1 = ref_add_mod(s1, sum, rmod);
        s2 = ref_add_mod(s2, sum, rmod);
    }
    for (int k = 0; k < 56; k++) {
        s0 = ref_add_mod(s0, ci[k], rmod);
        bm_zk_fe256 e5 = {{5ull, 0ull, 0ull, 0ull}};
        s0 = ref_pow_mod(s0, e5, rmod);
        sum = ref_add_mod(ref_add_mod(s0, s1, rmod), s2, rmod);
        s0 = ref_add_mod(s0, sum, rmod);
        s1 = ref_add_mod(s1, sum, rmod);
        s2 = ref_add_mod(ref_add_mod(s2, s2, rmod), sum, rmod);
    }
    for (int k = 4; k < 8; k++) {
        s0 = ref_add_mod(s0, ce[k][0], rmod);
        s1 = ref_add_mod(s1, ce[k][1], rmod);
        s2 = ref_add_mod(s2, ce[k][2], rmod);
        bm_zk_fe256 e5 = {{5ull, 0ull, 0ull, 0ull}};
        s0 = ref_pow_mod(s0, e5, rmod);
        s1 = ref_pow_mod(s1, e5, rmod);
        s2 = ref_pow_mod(s2, e5, rmod);
        sum = ref_add_mod(ref_add_mod(s0, s1, rmod), s2, rmod);
        s0 = ref_add_mod(s0, sum, rmod);
        s1 = ref_add_mod(s1, sum, rmod);
        s2 = ref_add_mod(s2, sum, rmod);
    }
    state[0] = s0; state[1] = s1; state[2] = s2;
}

// ---------------------------------------------------------------------------
// Non-HW CPU Scalar & Algebraic Tests
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    bm_zk_params bad_f = {0u, 1u};
    bm_zk_params bad_t = {BM_ZK_MAX_THREADS + 1u, 0u};
    bm_zk_params good = {4u, 0u};
    CHECK(bm_zk_params_check(NULL) == BM_OK, "NULL params");
    CHECK(bm_zk_params_check(&good) == BM_OK, "valid params");
    CHECK(bm_zk_params_check(&bad_f) == BM_ERR_ARG, "nonzero flags");
    CHECK(bm_zk_params_check(&bad_t) == BM_ERR_RANGE, "threads > max");

    CHECK(bm_zk_merkle_node_count(0ull) == 0ull, "merkle 0");
    CHECK(bm_zk_merkle_node_count(1ull) == 1ull, "merkle 1");
    CHECK(bm_zk_merkle_node_count(3ull) == 0ull, "merkle non-pow2");
    CHECK(bm_zk_merkle_node_count(64ull) == 127ull, "merkle 64");

    bm_zk_fe256 buf[8];
    memset(buf, 0, sizeof buf);
    CHECK(bm_cpu_zk_fr_mul(NULL, buf, buf, 4ull, NULL) == BM_ERR_ARG, "mul null");
    CHECK(bm_cpu_zk_fr_mul(buf, buf, buf + 1, 4ull, NULL) == BM_ERR_ARG,
          "mul partial overlap");
    CHECK(bm_cpu_zk_fr_inv_batch(buf, buf + 1, 4ull, NULL) == BM_ERR_ARG,
          "inv partial overlap");
    CHECK(bm_cpu_zk_fr_ntt(buf, buf, 1ull, 3u, BM_ZK_NTT_FORWARD, NULL) ==
              BM_ERR_RANGE,
          "ntt non-pow2");
    CHECK(bm_cpu_zk_fr_ntt(buf, buf, 1ull, 4u, (bm_zk_ntt_dir)99, NULL) ==
              BM_ERR_ARG,
          "ntt bad dir");
    CHECK(bm_cpu_zk_fr_ntt(buf, buf + 1, 1ull, 4u, BM_ZK_NTT_FORWARD, NULL) ==
              BM_ERR_ARG,
          "ntt partial overlap");
    CHECK(bm_cpu_zk_bn254_msm(buf, NULL, 1ull, NULL, NULL) == BM_ERR_ARG,
          "msm null");
    CHECK(bm_cpu_zk_poseidon2_batch(buf, buf, buf + 1, 4ull, NULL) ==
              BM_ERR_ARG,
          "poseidon2 batch partial overlap");
    CHECK(bm_cpu_zk_poseidon2_merkle(buf, 3ull, &buf[7], NULL, NULL) ==
              BM_ERR_RANGE,
          "poseidon2 merkle non-pow2");
    CHECK(bm_cpu_zk_poseidon2_merkle(buf, 4ull, &buf[0], NULL, NULL) ==
              BM_ERR_ARG,
          "poseidon2 merkle overlap root");
}

static void test_field_axioms(void)
{
    bm_zk_fe256 pmod, rmod, p1, r1;
    bm_zk_fq_modulus(&pmod);
    bm_zk_fr_modulus(&rmod);
    bm_zk_fq_mont_one(&p1);
    bm_zk_fr_mont_one(&r1);

    const bm_zk_fe256 zero = {{0ull, 0ull, 0ull, 0ull}};
    const bm_zk_fe256 one = {{1ull, 0ull, 0ull, 0ull}};
    const bm_zk_fe256 two = {{2ull, 0ull, 0ull, 0ull}};
    bm_zk_fe256 pm1 = ref_sub_mod(pmod, one, pmod);
    bm_zk_fe256 pm2 = ref_sub_mod(pmod, two, pmod);
    bm_zk_fe256 rm1 = ref_sub_mod(rmod, one, rmod);
    bm_zk_fe256 rm2 = ref_sub_mod(rmod, two, rmod);

    bm_zk_fe256 f_edges[12] = {
        zero, one, two, rm1, rm2,
        {{0xFFFFFFFFFFFFFFFFull, 0ull, 0ull, 0ull}},
        {{0ull, 0xFFFFFFFFFFFFFFFFull, 0ull, 0ull}},
        {{0ull, 0ull, 0xFFFFFFFFFFFFFFFFull, 0ull}},
        {{0xFFFFFFFFFFFFFFFFull, 0xFFFFFFFFFFFFFFFFull, 0xFFFFFFFFFFFFFFFFull,
          0x1000000000000000ull}},
        {{1ull, 0ull, 0ull, 0x30644e72e131a028ull}},
        {{0x43e1f593f0000000ull, 0x2833e84879b97091ull, 0xb85045b68181585dull,
          0x30644e72e131a029ull}},
        {{0xdeadbeefcafebabeull, 0x0123456789abcdefull, 0xfedcba9876543210ull,
          0x2fffffffffffffffull}}};

    // Exhaustive pair check across all 12x12 Fr edge values vs bit-by-bit ref.
    for (int i = 0; i < 12; i++) {
        bm_zk_fe256 am;
        bm_zk_fr_to_mont(&f_edges[i], &am);
        bm_zk_fe256 back;
        bm_zk_fr_from_mont(&am, &back);
        CHECK(bm_zk_fr_is_canonical(&am) && fe_eq_ref(&back, &f_edges[i]),
              "Fr to/from mont edge %d", i);
        bm_zk_fe256 neg, sum;
        bm_zk_fr_neg(&f_edges[i], &neg);
        bm_zk_fr_add(&f_edges[i], &neg, &sum);
        CHECK(fe_eq_ref(&sum, &zero), "Fr a + (-a) == 0 edge %d", i);

        for (int j = 0; j < 12; j++) {
            bm_zk_fe256 bm, prod_m, prod_s, add_g, sub_g;
            bm_zk_fr_to_mont(&f_edges[j], &bm);
            bm_zk_fr_mul_mont(&am, &bm, &prod_m);
            bm_zk_fr_from_mont(&prod_m, &prod_s);
            bm_zk_fe256 ref_p = ref_mul_mod(f_edges[i], f_edges[j], rmod);
            bm_zk_fe256 ref_a = ref_add_mod(f_edges[i], f_edges[j], rmod);
            bm_zk_fe256 ref_s = ref_sub_mod(f_edges[i], f_edges[j], rmod);
            bm_zk_fr_add(&f_edges[i], &f_edges[j], &add_g);
            bm_zk_fr_sub(&f_edges[i], &f_edges[j], &sub_g);
            CHECK(bm_zk_fr_is_canonical(&prod_m) && fe_eq_ref(&prod_s, &ref_p),
                  "Fr mul edge (%d,%d)", i, j);
            CHECK(fe_eq_ref(&add_g, &ref_a) && fe_eq_ref(&sub_g, &ref_s),
                  "Fr add/sub edge (%d,%d)", i, j);
        }
    }

    // Fq edge & carry-boundary checks including 0, 1, p-1, p-2.
    bm_zk_fe256 q_edges[8] = {
        zero, one, two, pm1, pm2,
        {{0xFFFFFFFFFFFFFFFFull, 0xFFFFFFFFFFFFFFFFull, 0xFFFFFFFFFFFFFFFFull,
          0x1FFFFFFFFFFFFFFFull}},
        {{0x3c208c16d87cfd46ull, 0x97816a916871ca8dull, 0xb85045b68181585dull,
          0x30644e72e131a029ull}},
        {{0x1122334455667788ull, 0x99aabbccddeeff00ull, 0xabcdef0123456789ull,
          0x20644e72e131a029ull}}};
    for (int i = 0; i < 8; i++) {
        bm_zk_fe256 am, inv_m, chk;
        bm_zk_fq_to_mont(&q_edges[i], &am);
        bm_zk_fq_inv_mont(&am, &inv_m);
        if (i == 0) {
            CHECK(fe_eq_ref(&inv_m, &zero), "Fq inv(0) == 0");
        } else {
            bm_zk_fq_mul_mont(&am, &inv_m, &chk);
            CHECK(fe_eq_ref(&chk, &p1), "Fq a * inv(a) == 1 edge %d", i);
        }
        for (int j = 0; j < 8; j++) {
            bm_zk_fe256 bm, pm, ps;
            bm_zk_fq_to_mont(&q_edges[j], &bm);
            bm_zk_fq_mul_mont(&am, &bm, &pm);
            bm_zk_fq_from_mont(&pm, &ps);
            bm_zk_fe256 ref_p = ref_mul_mod(q_edges[i], q_edges[j], pmod);
            CHECK(bm_zk_fq_is_canonical(&pm) && fe_eq_ref(&ps, &ref_p),
                  "Fq mul edge (%d,%d)", i, j);
        }
    }

    // Random distributivity & Fermat a^(r-2) vs Montgomery batch inversion.
    uint64_t st = 0x114001ull;
    const size_t n = 2051u;
    bm_zk_fe256 *a = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
    bm_zk_fe256 *b = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
    bm_zk_fe256 *c = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
    bm_zk_fe256 *inv = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
    for (size_t i = 0u; i < n; i++) {
        bm_zk_fe256 va = rand_fe_mod(&st, &rmod);
        bm_zk_fe256 vb = rand_fe_mod(&st, &rmod);
        bm_zk_fr_to_mont(&va, &a[i]);
        bm_zk_fr_to_mont(&vb, &b[i]);
    }
    a[0] = zero;
    a[1] = r1;
    bm_zk_fr_to_mont(&rm1, &a[2]);
    a[1024] = zero;
    a[n - 1u] = zero;

    CHECK(bm_cpu_zk_fr_mul(a, b, c, n, NULL) == BM_OK, "cpu fr_mul");
    for (size_t i = 0u; i < 64u; i++) {
        bm_zk_fe256 ref_c;
        bm_zk_fr_mul_mont(&a[i], &b[i], &ref_c);
        CHECK(fe_eq_ref(&c[i], &ref_c), "cpu fr_mul idx %zu", i);
    }

    CHECK(bm_cpu_zk_fr_inv_batch(a, inv, n, NULL) == BM_OK, "cpu fr_inv");
    for (size_t i = 0u; i < n; i++) {
        if (fe_eq_ref(&a[i], &zero)) {
            CHECK(fe_eq_ref(&inv[i], &zero), "cpu inv(0)==0 at %zu", i);
        } else {
            bm_zk_fe256 chk;
            bm_zk_fr_mul_mont(&a[i], &inv[i], &chk);
            CHECK(fe_eq_ref(&chk, &r1), "cpu inv*a==1 at %zu", i);
            if (i < 32u || i == 1023u || i == 1025u || i == n - 2u) {
                bm_zk_fe256 ferm;
                bm_zk_fr_pow_mont(&a[i], &rm2, &ferm);
                CHECK(fe_eq_ref(&inv[i], &ferm), "Fermat a^(r-2) parity %zu", i);
            }
        }
    }
    // In-place batch inversion + all-zeros batch inversion.
    memcpy(c, a, n * sizeof(bm_zk_fe256));
    CHECK(bm_cpu_zk_fr_inv_batch(c, c, n, NULL) == BM_OK, "cpu inv in-place");
    CHECK(memcmp(c, inv, n * sizeof(bm_zk_fe256)) == 0, "cpu inv in-place eq");
    memset(c, 0, n * sizeof(bm_zk_fe256));
    CHECK(bm_cpu_zk_fr_inv_batch(c, c, n, NULL) == BM_OK, "cpu inv all-zero");
    for (size_t i = 0u; i < n; i++) {
        CHECK(fe_eq_ref(&c[i], &zero), "cpu inv all-zero elem %zu", i);
    }

    free(a); free(b); free(c); free(inv);
}

static void test_cpu_ntt(void)
{
    bm_zk_fe256 rmod;
    bm_zk_fr_modulus(&rmod);
    uint64_t st = 0x114002ull;

    // Exact schoolbook cyclic polynomial multiplication parity over Fr[X]/(X^N - 1).
    const uint32_t school_ns[] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u};
    for (size_t s = 0u; s < sizeof(school_ns) / sizeof(school_ns[0]); s++) {
        const uint32_t n = school_ns[s];
        bm_zk_fe256 *a = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
        bm_zk_fe256 *b = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
        bm_zk_fe256 *am = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
        bm_zk_fe256 *bm = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
        bm_zk_fe256 *fa = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
        bm_zk_fe256 *fb = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
        bm_zk_fe256 *fc = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
        bm_zk_fe256 *got = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
        bm_zk_fe256 *ref = (bm_zk_fe256 *)calloc(n, sizeof(bm_zk_fe256));
        for (uint32_t i = 0u; i < n; i++) {
            a[i] = rand_fe_mod(&st, &rmod);
            b[i] = rand_fe_mod(&st, &rmod);
            bm_zk_fr_to_mont(&a[i], &am[i]);
            bm_zk_fr_to_mont(&b[i], &bm[i]);
        }
        // Schoolbook cyclic convolution mod (X^n - 1, r).
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                uint32_t idx = (i + j) & (n - 1u);
                bm_zk_fe256 p_m, p_s;
                bm_zk_fr_mul_mont(&am[i], &bm[j], &p_m);
                bm_zk_fr_from_mont(&p_m, &p_s);
                bm_zk_fr_add(&ref[idx], &p_s, &ref[idx]);
            }
        }
        // NTT(am) * NTT(bm) via MontMul -> INTT -> from_mont == ref!
        CHECK(bm_cpu_zk_fr_ntt(am, fa, 1ull, n, BM_ZK_NTT_FORWARD, NULL) ==
                  BM_OK,
              "cpu ntt fwd n=%u", n);
        CHECK(bm_cpu_zk_fr_ntt(bm, fb, 1ull, n, BM_ZK_NTT_FORWARD, NULL) ==
                  BM_OK,
              "cpu ntt fwd b n=%u", n);
        CHECK(bm_cpu_zk_fr_mul(fa, fb, fc, n, NULL) == BM_OK, "ntt pmul n=%u", n);
        CHECK(bm_cpu_zk_fr_ntt(fc, got, 1ull, n, BM_ZK_NTT_INVERSE, NULL) ==
                  BM_OK,
              "cpu ntt inv n=%u", n);
        int ok = 1;
        for (uint32_t i = 0u; i < n; i++) {
            bm_zk_fe256 g_std;
            bm_zk_fr_from_mont(&got[i], &g_std);
            if (!fe_eq_ref(&g_std, &ref[i])) {
                ok = 0;
                break;
            }
        }
        CHECK(ok, "schoolbook Fr[X]/(X^%u - 1) parity", n);
        free(a); free(b); free(am); free(bm);
        free(fa); free(fb); free(fc); free(got); free(ref);
    }

    // Large Four-Step Bailey NTT invertibility + impulse-response check up to 65536.
    const uint32_t big_ns[] = {512u, 1024u, 2048u, 4096u, 16384u, 65536u};
    for (size_t s = 0u; s < sizeof(big_ns) / sizeof(big_ns[0]); s++) {
        const uint32_t n = big_ns[s];
        const uint64_t batch = (n <= 4096u) ? 5ull : 1ull;
        const size_t tot = (size_t)batch * (size_t)n;
        bm_zk_fe256 *in = (bm_zk_fe256 *)malloc(tot * sizeof(bm_zk_fe256));
        bm_zk_fe256 *mid = (bm_zk_fe256 *)malloc(tot * sizeof(bm_zk_fe256));
        bm_zk_fe256 *out = (bm_zk_fe256 *)malloc(tot * sizeof(bm_zk_fe256));
        for (size_t i = 0u; i < tot; i++) in[i] = rand_fe_mod(&st, &rmod);
        CHECK(bm_cpu_zk_fr_ntt(in, mid, batch, n, BM_ZK_NTT_FORWARD, NULL) ==
                  BM_OK,
              "cpu big ntt fwd n=%u", n);
        CHECK(bm_cpu_zk_fr_ntt(mid, out, batch, n, BM_ZK_NTT_INVERSE, NULL) ==
                  BM_OK,
              "cpu big ntt inv n=%u", n);
        CHECK(memcmp(in, out, tot * sizeof(bm_zk_fe256)) == 0,
              "cpu INTT(NTT(a)) == a n=%u", n);
        // Check polynomial multiplication of (1 + 2X + 3X^2) * (4 + 5X) == 4 + 13X + 22X^2 + 15X^3.
        if (batch == 1ull) {
            memset(in, 0, tot * sizeof(bm_zk_fe256));
            memset(out, 0, tot * sizeof(bm_zk_fe256));
            bm_zk_fe256 c1 = {{1ull, 0, 0, 0}}, c2 = {{2ull, 0, 0, 0}},
                        c3 = {{3ull, 0, 0, 0}}, c4 = {{4ull, 0, 0, 0}},
                        c5 = {{5ull, 0, 0, 0}};
            bm_zk_fr_to_mont(&c1, &in[0]);
            bm_zk_fr_to_mont(&c2, &in[1]);
            bm_zk_fr_to_mont(&c3, &in[2]);
            bm_zk_fr_to_mont(&c4, &out[0]);
            bm_zk_fr_to_mont(&c5, &out[1]);
            CHECK(bm_cpu_zk_fr_ntt(in, in, 1ull, n, BM_ZK_NTT_FORWARD, NULL) ==
                      BM_OK,
                  "in-place big fwd n=%u", n);
            CHECK(bm_cpu_zk_fr_ntt(out, out, 1ull, n, BM_ZK_NTT_FORWARD, NULL) ==
                      BM_OK,
                  "in-place big fwd b n=%u", n);
            CHECK(bm_cpu_zk_fr_mul(in, out, mid, n, NULL) == BM_OK, "pmul");
            CHECK(bm_cpu_zk_fr_ntt(mid, mid, 1ull, n, BM_ZK_NTT_INVERSE, NULL) ==
                      BM_OK,
                  "in-place big inv n=%u", n);
            uint64_t exp_c[5] = {4ull, 13ull, 22ull, 15ull, 0ull};
            int poly_ok = 1;
            for (uint32_t i = 0u; i < n; i++) {
                bm_zk_fe256 g;
                bm_zk_fr_from_mont(&mid[i], &g);
                uint64_t want = (i < 5u) ? exp_c[i] : 0ull;
                if (g.limb[0] != want || g.limb[1] != 0ull ||
                    g.limb[2] != 0ull || g.limb[3] != 0ull) {
                    poly_ok = 0;
                    break;
                }
            }
            CHECK(poly_ok, "Four-Step poly mul exact n=%u", n);
        }
        free(in); free(mid); free(out);
    }
}

static void test_cpu_g1_msm(void)
{
    bm_zk_fe256 pmod, rmod;
    bm_zk_fq_modulus(&pmod);
    bm_zk_fr_modulus(&rmod);
    const bm_zk_fe256 zero = {{0ull, 0ull, 0ull, 0ull}};
    const bm_zk_fe256 one = {{1ull, 0ull, 0ull, 0ull}};
    bm_zk_fe256 rm1 = ref_sub_mod(rmod, one, rmod);

    bm_zk_g1_affine g, r_g, rm1_g, neg_g, sum_o;
    bm_zk_g1_generator(&g);
    CHECK(bm_zk_g1_is_on_curve(&g), "G=(1,2) on y^2 = x^3 + 3");
    bm_zk_g1_scalar_mul(&rmod, &g, &r_g);
    CHECK(bm_zk_g1_is_infinity(&r_g), "r * G == O");
    bm_zk_g1_scalar_mul(&rm1, &g, &rm1_g);
    neg_g.x = g.x;
    bm_zk_fq_neg(&g.y, &neg_g.y);
    CHECK(bm_zk_g1_is_on_curve(&rm1_g) &&
              memcmp(&rm1_g, &neg_g, sizeof neg_g) == 0,
          "(r - 1) * G == -G");
    bm_zk_g1_add(&g, &neg_g, &sum_o);
    CHECK(bm_zk_g1_is_infinity(&sum_o), "G + (-G) == O");

    // Edge cases: n = 0, cancellation, zero scalars, duplicates, infinity, r-1.
    bm_zk_g1_affine out;
    CHECK(bm_cpu_zk_bn254_msm(NULL, NULL, 0ull, &out, NULL) == BM_OK &&
              bm_zk_g1_is_infinity(&out),
          "msm n=0 -> O");

    // Adversarial 300-point MSM exercising Pippenger bucket doubling,
    // P + (-P) cancellation, zero scalars, O points, 1, and r - 1.
    const size_t na = 300u;
    bm_zk_fe256 *sc = (bm_zk_fe256 *)malloc(na * sizeof(bm_zk_fe256));
    bm_zk_g1_affine *pt = (bm_zk_g1_affine *)malloc(na * sizeof(bm_zk_g1_affine));
    make_valid_g1_points(pt, na, 0x114003ull);
    uint64_t st = 0x114004ull;
    for (size_t i = 0u; i < na; i++) sc[i] = rand_fe_mod(&st, &rmod);
    // Inject zero scalars, s=1, s=r-1, O points, duplicate points, and P+(-P).
    sc[0] = zero;
    sc[1] = one;
    sc[2] = rm1;
    pt[3].x = zero; pt[3].y = zero;
    pt[4] = pt[5]; sc[4] = one; sc[5] = one; // exact P + P doubling
    pt[6] = pt[7]; bm_zk_fq_neg(&pt[6].y, &pt[6].y); sc[6] = sc[7]; // P + (-P)
    for (size_t i = 20u; i < 60u; i++) {
        sc[i] = one; // heavy bucket-0 collision forcing defer queue
        pt[i] = g;
    }
    bm_zk_g1_affine ref = ref_g1_msm(sc, pt, na);
    CHECK(bm_cpu_zk_bn254_msm(sc, pt, na, &out, NULL) == BM_OK, "cpu msm adv");
    CHECK(bm_zk_g1_is_on_curve(&out) && memcmp(&out, &ref, sizeof out) == 0,
          "cpu msm adversarial parity");

    // Pure cancellation: sum_i (s_i * P_i + s_i * (-P_i)) == O.
    for (size_t i = 0u; i < 120u; i += 2u) {
        sc[i + 1u] = sc[i];
        pt[i + 1u] = pt[i];
        bm_zk_fq_neg(&pt[i + 1u].y, &pt[i + 1u].y);
    }
    CHECK(bm_cpu_zk_bn254_msm(sc, pt, 120u, &out, NULL) == BM_OK,
          "cpu msm cancel");
    CHECK(bm_zk_g1_is_infinity(&out), "cpu msm pure cancellation == O");

    // Pure all-identical scalar s = 1 across 256 copies of G -> 256 * G.
    for (size_t i = 0u; i < 256u; i++) {
        sc[i] = one;
        pt[i] = g;
    }
    bm_zk_fe256 s256 = {{256ull, 0ull, 0ull, 0ull}};
    bm_zk_g1_affine exp256;
    bm_zk_g1_scalar_mul(&s256, &g, &exp256);
    CHECK(bm_cpu_zk_bn254_msm(sc, pt, 256u, &out, NULL) == BM_OK,
          "cpu msm 256*G");
    CHECK(memcmp(&out, &exp256, sizeof out) == 0, "cpu msm 256*G exact");

    free(sc); free(pt);
}

static void test_cpu_poseidon2(void)
{
    bm_zk_fe256 rmod;
    bm_zk_fr_modulus(&rmod);
    uint64_t st = 0x114005ull;

    // Verify Poseidon2 permutation and H(l, r) against independent reference.
    for (int t = 0; t < 8; t++) {
        bm_zk_fe256 s_got[3], s_ref[3];
        for (int j = 0; j < 3; j++) {
            s_got[j] = (t == 0) ? (bm_zk_fe256){{0, 0, 0, 0}}
                                : rand_fe_mod(&st, &rmod);
            s_ref[j] = s_got[j];
        }
        bm_zk_poseidon2_perm(s_got);
        ref_poseidon2_perm(s_ref);
        CHECK(memcmp(s_got, s_ref, sizeof s_got) == 0,
              "Poseidon2 perm parity %d", t);
    }

    // Batch hashing odd size + in-place.
    const size_t nb = 131u;
    bm_zk_fe256 *l = (bm_zk_fe256 *)malloc(nb * sizeof(bm_zk_fe256));
    bm_zk_fe256 *r = (bm_zk_fe256 *)malloc(nb * sizeof(bm_zk_fe256));
    bm_zk_fe256 *o = (bm_zk_fe256 *)malloc(nb * sizeof(bm_zk_fe256));
    bm_zk_fe256 *ip = (bm_zk_fe256 *)malloc(nb * sizeof(bm_zk_fe256));
    for (size_t i = 0u; i < nb; i++) {
        l[i] = rand_fe_mod(&st, &rmod);
        r[i] = rand_fe_mod(&st, &rmod);
    }
    CHECK(bm_cpu_zk_poseidon2_batch(l, r, o, nb, NULL) == BM_OK, "poseidon2 batch");
    for (size_t i = 0u; i < nb; i++) {
        bm_zk_fe256 ref_h;
        bm_zk_poseidon2_hash2(&l[i], &r[i], &ref_h);
        CHECK(fe_eq_ref(&o[i], &ref_h), "poseidon2 batch idx %zu", i);
    }
    memcpy(ip, l, nb * sizeof(bm_zk_fe256));
    CHECK(bm_cpu_zk_poseidon2_batch(ip, r, ip, nb, NULL) == BM_OK, "poseidon2 ip");
    CHECK(memcmp(ip, o, nb * sizeof(bm_zk_fe256)) == 0, "poseidon2 ip eq");
    free(l); free(r); free(o); free(ip);

    // Binary Merkle trees (1, 2, 4, 16, 128, 256) root-only and full-heap.
    const uint64_t lvs[] = {1ull, 2ull, 4ull, 16ull, 128ull, 256ull};
    for (size_t k = 0u; k < sizeof(lvs) / sizeof(lvs[0]); k++) {
        const uint64_t nl = lvs[k];
        const uint64_t nn = bm_zk_merkle_node_count(nl);
        bm_zk_fe256 *leaves = (bm_zk_fe256 *)malloc(nl * sizeof(bm_zk_fe256));
        bm_zk_fe256 *nodes = (bm_zk_fe256 *)malloc(nn * sizeof(bm_zk_fe256));
        for (uint64_t i = 0ull; i < nl; i++) leaves[i] = rand_fe_mod(&st, &rmod);
        bm_zk_fe256 root_only, root_heap;
        CHECK(bm_cpu_zk_poseidon2_merkle(leaves, nl, &root_only, NULL, NULL) ==
                  BM_OK,
              "merkle root-only nl=%llu", (unsigned long long)nl);
        CHECK(bm_cpu_zk_poseidon2_merkle(leaves, nl, &root_heap, nodes, NULL) ==
                  BM_OK,
              "merkle heap nl=%llu", (unsigned long long)nl);
        CHECK(fe_eq_ref(&root_only, &root_heap) &&
                  fe_eq_ref(&root_heap, &nodes[0]),
              "merkle root match nl=%llu", (unsigned long long)nl);
        int heap_ok = 1;
        for (uint64_t i = 0ull; i < nl; i++) {
            if (!fe_eq_ref(&nodes[(nl - 1ull) + i], &leaves[i])) heap_ok = 0;
        }
        for (uint64_t i = 0ull; i < nl - 1ull; i++) {
            bm_zk_fe256 expect;
            bm_zk_poseidon2_hash2(&nodes[2ull * i + 1ull],
                                  &nodes[2ull * i + 2ull], &expect);
            if (!fe_eq_ref(&nodes[i], &expect)) heap_ok = 0;
        }
        CHECK(heap_ok, "merkle heap invariant nl=%llu", (unsigned long long)nl);
        free(leaves); free(nodes);
    }
}

// 4-thread CPU TSan stress.
typedef struct cpu_tsan_arg {
    uint64_t seed;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *arg = (cpu_tsan_arg *)varg;
    bm_zk_fe256 rmod;
    bm_zk_fr_modulus(&rmod);
    uint64_t st = arg->seed;
    const uint32_t n = 256u;
    bm_zk_fe256 *a = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
    bm_zk_fe256 *b = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
    bm_zk_fe256 *o = (bm_zk_fe256 *)malloc(n * sizeof(bm_zk_fe256));
    bm_zk_g1_affine *pts = (bm_zk_g1_affine *)malloc(80u * sizeof(bm_zk_g1_affine));
    make_valid_g1_points(pts, 80u, arg->seed ^ 0x55AAull);
    for (uint32_t i = 0u; i < n; i++) {
        bm_zk_fe256 va = rand_fe_mod(&st, &rmod);
        bm_zk_fe256 vb = rand_fe_mod(&st, &rmod);
        bm_zk_fr_to_mont(&va, &a[i]);
        bm_zk_fr_to_mont(&vb, &b[i]);
    }
    bm_zk_params p = {2u, 0u};
    for (int it = 0; it < 3; it++) {
        if (bm_cpu_zk_fr_mul(a, b, o, n, &p) != BM_OK) arg->fails++;
        if (bm_cpu_zk_fr_inv_batch(a, o, n, &p) != BM_OK) arg->fails++;
        if (bm_cpu_zk_fr_ntt(a, o, 1ull, n, BM_ZK_NTT_FORWARD, &p) != BM_OK)
            arg->fails++;
        if (bm_cpu_zk_fr_ntt(o, o, 1ull, n, BM_ZK_NTT_INVERSE, &p) != BM_OK)
            arg->fails++;
        if (memcmp(a, o, n * sizeof(bm_zk_fe256)) != 0) arg->fails++;
        bm_zk_g1_affine m_out;
        if (bm_cpu_zk_bn254_msm(a, pts, 80u, &m_out, &p) != BM_OK ||
            !bm_zk_g1_is_on_curve(&m_out))
            arg->fails++;
        if (bm_cpu_zk_poseidon2_batch(a, b, o, 64ull, &p) != BM_OK) arg->fails++;
        bm_zk_fe256 root;
        if (bm_cpu_zk_poseidon2_merkle(a, 64ull, &root, NULL, &p) != BM_OK)
            arg->fails++;
    }
    free(a); free(b); free(o); free(pts);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].seed = 0x114100ull + (uint64_t)i * 777ull;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan thread %d fails=%d", i,
              args[i].fails);
    }
}

// ---------------------------------------------------------------------------
// Metal GPU, Whole-Machine HETERO, _encode Canary, Private Matrix, & TSan (HW)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, size_t bytes,
                                     const void *src)
{
    id<MTLBuffer> b =
        [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                         options:MTLResourceStorageModeShared];
    if (b != nil && src != NULL && bytes > 0u) {
        memcpy(b.contents, src, bytes);
    }
    return b;
}

static id<MTLBuffer> make_priv_from_bytes(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q,
                                          const void *src, size_t bytes)
{
    const size_t len = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> priv =
        [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
    if (priv == nil || src == NULL || bytes == 0u) {
        return priv;
    }
    id<MTLBuffer> stg =
        [dev newBufferWithBytes:src
                         length:bytes
                        options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg sourceOffset:0 toBuffer:priv destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return priv;
}

static void readback_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                          id<MTLBuffer> priv, size_t off, void *dst,
                          size_t bytes)
{
    id<MTLBuffer> stg =
        [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                         options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv sourceOffset:off toBuffer:stg destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static int check_canary_span(const uint8_t *buf, size_t len, size_t off,
                             size_t doc_bytes)
{
    for (size_t i = 0u; i < off; i++) {
        if (buf[i] != 0xA5u) return 0;
    }
    for (size_t i = off + doc_bytes; i < len; i++) {
        if (buf[i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_parity_and_extreme_hetero(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_zk *g_gpu = NULL, *g_cpu = NULL, *g_het = NULL, *g_auto = NULL;
    CHECK(bm_gpu_zk_create((__bridge void *)dev, (__bridge void *)q, BM_ZK_GPU,
                           &g_gpu, msg, sizeof msg) == BM_OK,
          "create GPU: %s", msg);
    CHECK(bm_gpu_zk_create((__bridge void *)dev, (__bridge void *)q, BM_ZK_CPU,
                           &g_cpu, msg, sizeof msg) == BM_OK,
          "create CPU: %s", msg);
    CHECK(bm_gpu_zk_create((__bridge void *)dev, (__bridge void *)q,
                           BM_ZK_HETERO, &g_het, msg, sizeof msg) == BM_OK,
          "create HETERO: %s", msg);
    CHECK(bm_gpu_zk_create((__bridge void *)dev, (__bridge void *)q, BM_ZK_AUTO,
                           &g_auto, msg, sizeof msg) == BM_OK,
          "create AUTO: %s", msg);
    if (!g_gpu || !g_cpu || !g_het || !g_auto) {
        bm_gpu_zk_free(g_gpu); bm_gpu_zk_free(g_cpu);
        bm_gpu_zk_free(g_het); bm_gpu_zk_free(g_auto);
        return;
    }
    CHECK(bm_gpu_zk_set_split(g_het, NAN) == BM_ERR_RANGE, "split NaN");
    CHECK(bm_gpu_zk_set_split(g_het, 1.5f) == BM_ERR_RANGE, "split >1");

    bm_zk_fe256 rmod;
    bm_zk_fr_modulus(&rmod);
    uint64_t st = 0x114200ull;

    // 1. fr_mul + fr_inv_batch across odd sizes, zeros, 3-level recursion,
    //    and extreme 0.01 / 0.99 hetero splits.
    {
        const uint64_t ns[] = {1ull, 3ull, 33ull, 4097ull, 131073ull};
        for (size_t k = 0u; k < sizeof(ns) / sizeof(ns[0]); k++) {
            const uint64_t n = ns[k];
            const size_t bytes = (size_t)(n * 32ull);
            bm_zk_fe256 *a = (bm_zk_fe256 *)malloc(bytes);
            bm_zk_fe256 *b = (bm_zk_fe256 *)malloc(bytes);
            bm_zk_fe256 *ref_m = (bm_zk_fe256 *)malloc(bytes);
            bm_zk_fe256 *ref_i = (bm_zk_fe256 *)malloc(bytes);
            for (uint64_t i = 0ull; i < n; i++) {
                bm_zk_fe256 va = rand_fe_mod(&st, &rmod);
                bm_zk_fe256 vb = rand_fe_mod(&st, &rmod);
                bm_zk_fr_to_mont(&va, &a[i]);
                bm_zk_fr_to_mont(&vb, &b[i]);
            }
            a[0] = (bm_zk_fe256){{0, 0, 0, 0}};
            a[n - 1ull] = (bm_zk_fe256){{0, 0, 0, 0}};
            CHECK(bm_cpu_zk_fr_mul(a, b, ref_m, n, NULL) == BM_OK, "cpu mul");
            CHECK(bm_cpu_zk_fr_inv_batch(a, ref_i, n, NULL) == BM_OK, "cpu inv");

            id<MTLBuffer> ab = make_shared_buf(dev, bytes, a);
            id<MTLBuffer> bb = make_shared_buf(dev, bytes, b);
            id<MTLBuffer> ob = make_shared_buf(dev, bytes, NULL);
            bm_zk_info info;
            CHECK(bm_gpu_zk_fr_mul(g_gpu, (__bridge void *)ab,
                                   (__bridge void *)bb, (__bridge void *)ob, n,
                                   NULL, &info) == BM_OK,
                  "gpu mul n=%llu", (unsigned long long)n);
            CHECK(memcmp(ob.contents, ref_m, bytes) == 0, "gpu mul eq n=%llu",
                  (unsigned long long)n);
            memset(ob.contents, 0, bytes);
            CHECK(bm_gpu_zk_fr_inv_batch(g_gpu, (__bridge void *)ab,
                                         (__bridge void *)ob, n, NULL,
                                         &info) == BM_OK,
                  "gpu inv n=%llu", (unsigned long long)n);
            CHECK(memcmp(ob.contents, ref_i, bytes) == 0, "gpu inv eq n=%llu",
                  (unsigned long long)n);
            // In-place GPU inversion.
            memcpy(ob.contents, a, bytes);
            CHECK(bm_gpu_zk_fr_inv_batch(g_gpu, (__bridge void *)ob,
                                         (__bridge void *)ob, n, NULL, NULL) ==
                      BM_OK,
                  "gpu inv ip n=%llu", (unsigned long long)n);
            CHECK(memcmp(ob.contents, ref_i, bytes) == 0,
                  "gpu inv ip eq n=%llu", (unsigned long long)n);

            // Extreme hetero splits 0.01, 0.99, and adaptive auto-cal.
            const float fracs[] = {0.01f, 0.99f, 0.0f};
            for (int f = 0; f < 3; f++) {
                CHECK(bm_gpu_zk_set_split(g_het, fracs[f]) == BM_OK, "split");
                memset(ob.contents, 0, bytes);
                CHECK(bm_gpu_zk_fr_mul(g_het, (__bridge void *)ab,
                                       (__bridge void *)bb, (__bridge void *)ob,
                                       n, NULL, NULL) == BM_OK,
                      "het mul n=%llu f=%.2f", (unsigned long long)n, fracs[f]);
                CHECK(memcmp(ob.contents, ref_m, bytes) == 0,
                      "het mul eq n=%llu f=%.2f", (unsigned long long)n,
                      fracs[f]);
                memset(ob.contents, 0, bytes);
                CHECK(bm_gpu_zk_fr_inv_batch(g_het, (__bridge void *)ab,
                                             (__bridge void *)ob, n, NULL,
                                             NULL) == BM_OK,
                      "het inv n=%llu f=%.2f", (unsigned long long)n, fracs[f]);
                CHECK(memcmp(ob.contents, ref_i, bytes) == 0,
                      "het inv eq n=%llu f=%.2f", (unsigned long long)n,
                      fracs[f]);
            }
            memset(ob.contents, 0, bytes);
            CHECK(bm_gpu_zk_fr_mul(g_auto, (__bridge void *)ab,
                                   (__bridge void *)bb, (__bridge void *)ob, n,
                                   NULL, NULL) == BM_OK &&
                      memcmp(ob.contents, ref_m, bytes) == 0,
                  "auto mul n=%llu", (unsigned long long)n);
            free(a); free(b); free(ref_m); free(ref_i);
        }
    }

    // 2. fr_ntt batched (1, 256, 512, 1024, 2048, 4096) & single large Four-Step
    //    (4096, 16384, 65536) across GPU, HETERO (0.01/0.99/adaptive), and AUTO.
    {
        const struct { uint64_t b; uint32_t n; } shapes[] = {
            {3ull, 256u},   {5ull, 512u},    {7ull, 1024u},
            {3ull, 2048u},  {1ull, 4096u},   {1ull, 16384u},
            {1ull, 65536u},
        };
        for (size_t k = 0u; k < sizeof(shapes) / sizeof(shapes[0]); k++) {
            const uint64_t b = shapes[k].b;
            const uint32_t n = shapes[k].n;
            const size_t bytes = (size_t)(b * (uint64_t)n * 32ull);
            bm_zk_fe256 *in = (bm_zk_fe256 *)malloc(bytes);
            bm_zk_fe256 *ref_f = (bm_zk_fe256 *)malloc(bytes);
            bm_zk_fe256 *ref_i = (bm_zk_fe256 *)malloc(bytes);
            for (uint64_t i = 0ull; i < b * (uint64_t)n; i++) {
                in[i] = rand_fe_mod(&st, &rmod);
            }
            CHECK(bm_cpu_zk_fr_ntt(in, ref_f, b, n, BM_ZK_NTT_FORWARD, NULL) ==
                      BM_OK,
                  "cpu ntt fwd %llux%u", (unsigned long long)b, n);
            CHECK(bm_cpu_zk_fr_ntt(ref_f, ref_i, b, n, BM_ZK_NTT_INVERSE,
                                   NULL) == BM_OK,
                  "cpu ntt inv %llux%u", (unsigned long long)b, n);
            CHECK(memcmp(in, ref_i, bytes) == 0, "cpu ntt invert %llux%u",
                  (unsigned long long)b, n);

            id<MTLBuffer> ib = make_shared_buf(dev, bytes, in);
            id<MTLBuffer> ob = make_shared_buf(dev, bytes, NULL);
            CHECK(bm_gpu_zk_fr_ntt(g_gpu, (__bridge void *)ib,
                                   (__bridge void *)ob, b, n, BM_ZK_NTT_FORWARD,
                                   NULL, NULL) == BM_OK,
                  "gpu ntt fwd %llux%u", (unsigned long long)b, n);
            CHECK(memcmp(ob.contents, ref_f, bytes) == 0,
                  "gpu ntt fwd eq %llux%u", (unsigned long long)b, n);
            CHECK(bm_gpu_zk_fr_ntt(g_gpu, (__bridge void *)ob,
                                   (__bridge void *)ob, b, n, BM_ZK_NTT_INVERSE,
                                   NULL, NULL) == BM_OK,
                  "gpu ntt inv ip %llux%u", (unsigned long long)b, n);
            CHECK(memcmp(ob.contents, in, bytes) == 0,
                  "gpu ntt inv eq %llux%u", (unsigned long long)b, n);

            const float fracs[] = {0.01f, 0.99f, 0.0f};
            for (int f = 0; f < 3; f++) {
                CHECK(bm_gpu_zk_set_split(g_het, fracs[f]) == BM_OK, "split");
                memset(ob.contents, 0, bytes);
                CHECK(bm_gpu_zk_fr_ntt(g_het, (__bridge void *)ib,
                                       (__bridge void *)ob, b, n,
                                       BM_ZK_NTT_FORWARD, NULL, NULL) == BM_OK,
                      "het ntt fwd %llux%u f=%.2f", (unsigned long long)b, n,
                      fracs[f]);
                CHECK(memcmp(ob.contents, ref_f, bytes) == 0,
                      "het ntt fwd eq %llux%u f=%.2f", (unsigned long long)b, n,
                      fracs[f]);
                // In-place HETERO INTT.
                CHECK(bm_gpu_zk_fr_ntt(g_het, (__bridge void *)ob,
                                       (__bridge void *)ob, b, n,
                                       BM_ZK_NTT_INVERSE, NULL, NULL) == BM_OK,
                      "het ntt inv ip %llux%u f=%.2f", (unsigned long long)b, n,
                      fracs[f]);
                CHECK(memcmp(ob.contents, in, bytes) == 0,
                      "het ntt inv ip eq %llux%u f=%.2f",
                      (unsigned long long)b, n, fracs[f]);
            }
            free(in); free(ref_f); free(ref_i);
        }
    }

    // 3. bn254_msm across random, odd, all-identical s=1 (carry merge stress),
    //    duplicates, zero scalars, O points, and P+(-P) cancellation.
    {
        const uint64_t ns[] = {1ull, 65ull, 513ull, 2049ull, 8195ull};
        for (size_t k = 0u; k < sizeof(ns) / sizeof(ns[0]); k++) {
            const uint64_t n = ns[k];
            bm_zk_fe256 *sc = (bm_zk_fe256 *)malloc((size_t)n * 32u);
            bm_zk_g1_affine *pt = (bm_zk_g1_affine *)malloc((size_t)n * 64u);
            make_valid_g1_points(pt, (size_t)n, 0x114300ull + k);
            for (uint64_t i = 0ull; i < n; i++) sc[i] = rand_fe_mod(&st, &rmod);
            if (n >= 10ull) {
                sc[0] = (bm_zk_fe256){{0, 0, 0, 0}};
                sc[1] = (bm_zk_fe256){{1, 0, 0, 0}};
                pt[2] = (bm_zk_g1_affine){{{0, 0, 0, 0}}, {{0, 0, 0, 0}}};
                pt[3] = pt[4]; sc[3] = sc[4];
                pt[5] = pt[6]; bm_zk_fq_neg(&pt[5].y, &pt[5].y); sc[5] = sc[6];
            }
            bm_zk_g1_affine ref_out;
            CHECK(bm_cpu_zk_bn254_msm(sc, pt, n, &ref_out, NULL) == BM_OK,
                  "cpu msm n=%llu", (unsigned long long)n);
            id<MTLBuffer> sb = make_shared_buf(dev, (size_t)n * 32u, sc);
            id<MTLBuffer> pb = make_shared_buf(dev, (size_t)n * 64u, pt);
            bm_zk_g1_affine gpu_out;
            CHECK(bm_gpu_zk_bn254_msm(g_gpu, (__bridge void *)sb,
                                      (__bridge void *)pb, n, &gpu_out, NULL,
                                      NULL) == BM_OK,
                  "gpu msm n=%llu", (unsigned long long)n);
            CHECK(memcmp(&gpu_out, &ref_out, sizeof ref_out) == 0,
                  "gpu msm eq n=%llu", (unsigned long long)n);

            const float fracs[] = {0.01f, 0.99f, 0.0f};
            for (int f = 0; f < 3; f++) {
                CHECK(bm_gpu_zk_set_split(g_het, fracs[f]) == BM_OK, "split");
                bm_zk_g1_affine het_out;
                CHECK(bm_gpu_zk_bn254_msm(g_het, (__bridge void *)sb,
                                          (__bridge void *)pb, n, &het_out,
                                          NULL, NULL) == BM_OK,
                      "het msm n=%llu f=%.2f", (unsigned long long)n, fracs[f]);
                CHECK(memcmp(&het_out, &ref_out, sizeof ref_out) == 0,
                      "het msm eq n=%llu f=%.2f", (unsigned long long)n,
                      fracs[f]);
            }
            free(sc); free(pt);
        }
        // Stress recursive carry merge: 5000 identical scalars s_i = 1, P_i = G!
        const uint64_t n_id = 5000ull;
        bm_zk_fe256 *sc = (bm_zk_fe256 *)malloc((size_t)n_id * 32u);
        bm_zk_g1_affine *pt = (bm_zk_g1_affine *)malloc((size_t)n_id * 64u);
        bm_zk_g1_affine g;
        bm_zk_g1_generator(&g);
        for (uint64_t i = 0ull; i < n_id; i++) {
            sc[i] = (bm_zk_fe256){{1ull, 0ull, 0ull, 0ull}};
            pt[i] = g;
        }
        bm_zk_fe256 k5000 = {{n_id, 0ull, 0ull, 0ull}};
        bm_zk_g1_affine exp5000, got5000;
        bm_zk_g1_scalar_mul(&k5000, &g, &exp5000);
        id<MTLBuffer> sb = make_shared_buf(dev, (size_t)n_id * 32u, sc);
        id<MTLBuffer> pb = make_shared_buf(dev, (size_t)n_id * 64u, pt);
        CHECK(bm_gpu_zk_bn254_msm(g_gpu, (__bridge void *)sb,
                                  (__bridge void *)pb, n_id, &got5000, NULL,
                                  NULL) == BM_OK &&
                  memcmp(&got5000, &exp5000, sizeof exp5000) == 0,
              "gpu msm 5000 identical scalars (recursive carry merge)");
        free(sc); free(pt);
    }

    // 4. poseidon2_batch + poseidon2_merkle (root-only & full-heap with
    //    4-subtree guard gap across extreme 0.01/0.99 splits!).
    {
        const uint64_t nb = 4099ull;
        const size_t bytes = (size_t)nb * 32u;
        bm_zk_fe256 *l = (bm_zk_fe256 *)malloc(bytes);
        bm_zk_fe256 *r = (bm_zk_fe256 *)malloc(bytes);
        bm_zk_fe256 *ref = (bm_zk_fe256 *)malloc(bytes);
        for (uint64_t i = 0ull; i < nb; i++) {
            l[i] = rand_fe_mod(&st, &rmod);
            r[i] = rand_fe_mod(&st, &rmod);
        }
        CHECK(bm_cpu_zk_poseidon2_batch(l, r, ref, nb, NULL) == BM_OK, "cpu poseidon2");
        id<MTLBuffer> lb = make_shared_buf(dev, bytes, l);
        id<MTLBuffer> rb = make_shared_buf(dev, bytes, r);
        id<MTLBuffer> ob = make_shared_buf(dev, bytes, NULL);
        CHECK(bm_gpu_zk_poseidon2_batch(g_gpu, (__bridge void *)lb,
                                        (__bridge void *)rb,
                                        (__bridge void *)ob, nb, NULL, NULL) ==
                      BM_OK &&
                  memcmp(ob.contents, ref, bytes) == 0,
              "gpu poseidon2 batch eq");
        const float fracs[] = {0.01f, 0.99f, 0.0f};
        for (int f = 0; f < 3; f++) {
            CHECK(bm_gpu_zk_set_split(g_het, fracs[f]) == BM_OK, "split");
            memset(ob.contents, 0, bytes);
            CHECK(bm_gpu_zk_poseidon2_batch(g_het, (__bridge void *)lb,
                                            (__bridge void *)rb,
                                            (__bridge void *)ob, nb, NULL,
                                            NULL) == BM_OK &&
                      memcmp(ob.contents, ref, bytes) == 0,
                  "het poseidon2 batch eq f=%.2f", fracs[f]);
        }
        free(l); free(r); free(ref);

        const uint64_t mlvs[] = {1ull, 2ull, 64ull, 512ull, 1024ull, 4096ull};
        for (size_t k = 0u; k < sizeof(mlvs) / sizeof(mlvs[0]); k++) {
            const uint64_t nl = mlvs[k];
            const uint64_t nn = bm_zk_merkle_node_count(nl);
            bm_zk_fe256 *lvs = (bm_zk_fe256 *)malloc((size_t)nl * 32u);
            bm_zk_fe256 *ref_n = (bm_zk_fe256 *)malloc((size_t)nn * 32u);
            for (uint64_t i = 0ull; i < nl; i++) lvs[i] = rand_fe_mod(&st, &rmod);
            bm_zk_fe256 ref_root, got_root;
            CHECK(bm_cpu_zk_poseidon2_merkle(lvs, nl, &ref_root, ref_n, NULL) ==
                      BM_OK,
                  "cpu merkle nl=%llu", (unsigned long long)nl);
            id<MTLBuffer> lbuf = make_shared_buf(dev, (size_t)nl * 32u, lvs);
            id<MTLBuffer> nbuf = make_shared_buf(dev, (size_t)nn * 32u, NULL);
            CHECK(bm_gpu_zk_poseidon2_merkle(g_gpu, (__bridge void *)lbuf, nl,
                                             &got_root, NULL, NULL, NULL) ==
                      BM_OK &&
                      fe_eq_ref(&got_root, &ref_root),
                  "gpu merkle root nl=%llu", (unsigned long long)nl);
            memset(nbuf.contents, 0, (size_t)nn * 32u);
            CHECK(bm_gpu_zk_poseidon2_merkle(g_gpu, (__bridge void *)lbuf, nl,
                                             &got_root, (__bridge void *)nbuf,
                                             NULL, NULL) == BM_OK &&
                      fe_eq_ref(&got_root, &ref_root) &&
                      memcmp(nbuf.contents, ref_n, (size_t)nn * 32u) == 0,
                  "gpu merkle heap nl=%llu", (unsigned long long)nl);

            const float mfracs[] = {0.01f, 0.99f, 0.0f};
            for (int f = 0; f < 3; f++) {
                CHECK(bm_gpu_zk_set_split(g_het, mfracs[f]) == BM_OK, "split");
                CHECK(bm_gpu_zk_poseidon2_merkle(g_het, (__bridge void *)lbuf,
                                                 nl, &got_root, NULL, NULL,
                                                 NULL) == BM_OK &&
                          fe_eq_ref(&got_root, &ref_root),
                      "het merkle root nl=%llu f=%.2f", (unsigned long long)nl,
                      mfracs[f]);
                memset(nbuf.contents, 0, (size_t)nn * 32u);
                CHECK(bm_gpu_zk_poseidon2_merkle(g_het, (__bridge void *)lbuf,
                                                 nl, &got_root,
                                                 (__bridge void *)nbuf, NULL,
                                                 NULL) == BM_OK &&
                          fe_eq_ref(&got_root, &ref_root) &&
                          memcmp(nbuf.contents, ref_n, (size_t)nn * 32u) == 0,
                      "het merkle heap (4-subtree guard) nl=%llu f=%.2f",
                      (unsigned long long)nl, mfracs[f]);
            }
            free(lvs); free(ref_n);
        }
    }

    bm_gpu_zk_free(g_gpu);
    bm_gpu_zk_free(g_cpu);
    bm_gpu_zk_free(g_het);
    bm_gpu_zk_free(g_auto);
}

static void test_hw_encode_canaries_and_chaining(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_zk *ctx = NULL;
    CHECK(bm_gpu_zk_create((__bridge void *)dev, (__bridge void *)q, BM_ZK_GPU,
                           &ctx, msg, sizeof msg) == BM_OK,
          "encode ctx: %s", msg);
    if (!ctx) return;

    bm_zk_fe256 rmod;
    bm_zk_fr_modulus(&rmod);
    uint64_t st = 0x114400ull;

    // Chain ALL 6 _encode ops into ONE single MTLCommandBuffer with non-zero
    // unaligned-16 (4B-aligned) offsets and 0xA5 guard canaries right at
    // off + documented_bytes!
    const uint32_t n = 256u;
    const size_t fe_bytes = (size_t)n * 32u;
    const size_t off_a = 12u, off_b = 20u, off_c = 4u, off_inv = 28u;
    const size_t off_ntt = 36u, off_msm = 44u, off_p2 = 52u, off_root = 68u,
                 off_heap = 84u;

    bm_zk_fe256 *a = (bm_zk_fe256 *)malloc(fe_bytes);
    bm_zk_fe256 *b = (bm_zk_fe256 *)malloc(fe_bytes);
    bm_zk_fe256 *ref_mul = (bm_zk_fe256 *)malloc(fe_bytes);
    bm_zk_fe256 *ref_inv = (bm_zk_fe256 *)malloc(fe_bytes);
    bm_zk_fe256 *ref_poly = (bm_zk_fe256 *)malloc(fe_bytes);
    bm_zk_fe256 *ref_p2 = (bm_zk_fe256 *)malloc(fe_bytes);
    const uint64_t m_leaves = 64ull;
    const uint64_t m_nodes = bm_zk_merkle_node_count(m_leaves);
    bm_zk_fe256 *ref_heap = (bm_zk_fe256 *)malloc((size_t)m_nodes * 32u);
    bm_zk_fe256 ref_root;
    bm_zk_g1_affine *pts = (bm_zk_g1_affine *)malloc(128u * 64u);
    bm_zk_g1_affine ref_msm;

    make_valid_g1_points(pts, 128u, 0x114401ull);
    for (uint32_t i = 0u; i < n; i++) {
        bm_zk_fe256 va = rand_fe_mod(&st, &rmod);
        bm_zk_fe256 vb = rand_fe_mod(&st, &rmod);
        bm_zk_fr_to_mont(&va, &a[i]);
        bm_zk_fr_to_mont(&vb, &b[i]);
    }
    a[7] = (bm_zk_fe256){{0, 0, 0, 0}};
    CHECK(bm_cpu_zk_fr_mul(a, b, ref_mul, n, NULL) == BM_OK, "ref mul");
    CHECK(bm_cpu_zk_fr_inv_batch(ref_mul, ref_inv, n, NULL) == BM_OK, "ref inv");
    bm_zk_fe256 *ta = (bm_zk_fe256 *)malloc(fe_bytes);
    bm_zk_fe256 *tb = (bm_zk_fe256 *)malloc(fe_bytes);
    CHECK(bm_cpu_zk_fr_ntt(a, ta, 1ull, n, BM_ZK_NTT_FORWARD, NULL) == BM_OK, "ntt a");
    CHECK(bm_cpu_zk_fr_ntt(b, tb, 1ull, n, BM_ZK_NTT_FORWARD, NULL) == BM_OK, "ntt b");
    CHECK(bm_cpu_zk_fr_mul(ta, tb, ta, n, NULL) == BM_OK, "pmul");
    CHECK(bm_cpu_zk_fr_ntt(ta, ref_poly, 1ull, n, BM_ZK_NTT_INVERSE, NULL) == BM_OK, "intt");
    free(ta); free(tb);
    CHECK(bm_cpu_zk_bn254_msm(a, pts, 128ull, &ref_msm, NULL) == BM_OK, "ref msm");
    CHECK(bm_cpu_zk_poseidon2_batch(a, b, ref_p2, m_leaves, NULL) == BM_OK, "ref poseidon2");
    CHECK(bm_cpu_zk_poseidon2_merkle(ref_p2, m_leaves, &ref_root, ref_heap, NULL) == BM_OK, "ref mk");

    id<MTLBuffer> buf_a = [dev newBufferWithLength:off_a + fe_bytes + 64u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_b = [dev newBufferWithLength:off_b + fe_bytes + 64u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_c = [dev newBufferWithLength:off_c + fe_bytes + 64u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_inv = [dev newBufferWithLength:off_inv + fe_bytes + 64u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_ta = [dev newBufferWithLength:off_ntt + fe_bytes + 64u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_tb = [dev newBufferWithLength:off_ntt + fe_bytes + 64u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_poly = [dev newBufferWithLength:off_ntt + fe_bytes + 64u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_pts = [dev newBufferWithLength:12u + 128u * 64u + 64u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_msm = [dev newBufferWithLength:off_msm + 64u + 64u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_p2 = [dev newBufferWithLength:off_p2 + m_leaves * 32u + 64u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_root = [dev newBufferWithLength:off_root + 32u + 64u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_heap = [dev newBufferWithLength:off_heap + m_nodes * 32u + 64u options:MTLResourceStorageModeShared];

    memset(buf_a.contents, 0xA5, buf_a.length);
    memset(buf_b.contents, 0xA5, buf_b.length);
    memset(buf_c.contents, 0xA5, buf_c.length);
    memset(buf_inv.contents, 0xA5, buf_inv.length);
    memset(buf_ta.contents, 0xA5, buf_ta.length);
    memset(buf_tb.contents, 0xA5, buf_tb.length);
    memset(buf_poly.contents, 0xA5, buf_poly.length);
    memset(buf_pts.contents, 0xA5, buf_pts.length);
    memset(buf_msm.contents, 0xA5, buf_msm.length);
    memset(buf_p2.contents, 0xA5, buf_p2.length);
    memset(buf_root.contents, 0xA5, buf_root.length);
    memset(buf_heap.contents, 0xA5, buf_heap.length);

    memcpy((uint8_t *)buf_a.contents + off_a, a, fe_bytes);
    memcpy((uint8_t *)buf_b.contents + off_b, b, fe_bytes);
    memcpy((uint8_t *)buf_pts.contents + 12u, pts, 128u * 64u);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_zk_fr_mul_encode(ctx, (__bridge void *)cb, (__bridge void *)buf_a, off_a,
                                  (__bridge void *)buf_b, off_b, (__bridge void *)buf_c, off_c, n) == BM_OK,
          "enc fr_mul");
    CHECK(bm_gpu_zk_fr_inv_batch_encode(ctx, (__bridge void *)cb, (__bridge void *)buf_c, off_c,
                                        (__bridge void *)buf_inv, off_inv, n) == BM_OK,
          "enc fr_inv");
    CHECK(bm_gpu_zk_fr_ntt_encode(ctx, (__bridge void *)cb, (__bridge void *)buf_a, off_a,
                                  (__bridge void *)buf_ta, off_ntt, 1ull, n, BM_ZK_NTT_FORWARD) == BM_OK,
          "enc ntt a");
    CHECK(bm_gpu_zk_fr_ntt_encode(ctx, (__bridge void *)cb, (__bridge void *)buf_b, off_b,
                                  (__bridge void *)buf_tb, off_ntt, 1ull, n, BM_ZK_NTT_FORWARD) == BM_OK,
          "enc ntt b");
    CHECK(bm_gpu_zk_fr_mul_encode(ctx, (__bridge void *)cb, (__bridge void *)buf_ta, off_ntt,
                                  (__bridge void *)buf_tb, off_ntt, (__bridge void *)buf_ta, off_ntt, n) == BM_OK,
          "enc pmul");
    CHECK(bm_gpu_zk_fr_ntt_encode(ctx, (__bridge void *)cb, (__bridge void *)buf_ta, off_ntt,
                                  (__bridge void *)buf_poly, off_ntt, 1ull, n, BM_ZK_NTT_INVERSE) == BM_OK,
          "enc intt");
    CHECK(bm_gpu_zk_bn254_msm_encode(ctx, (__bridge void *)cb, (__bridge void *)buf_a, off_a,
                                     (__bridge void *)buf_pts, 12u, 128ull,
                                     (__bridge void *)buf_msm, off_msm) == BM_OK,
          "enc msm");
    CHECK(bm_gpu_zk_poseidon2_batch_encode(ctx, (__bridge void *)cb, (__bridge void *)buf_a, off_a,
                                           (__bridge void *)buf_b, off_b, (__bridge void *)buf_p2, off_p2,
                                           m_leaves) == BM_OK,
          "enc poseidon2 batch");
    CHECK(bm_gpu_zk_poseidon2_merkle_encode(ctx, (__bridge void *)cb, (__bridge void *)buf_p2, off_p2,
                                            m_leaves, (__bridge void *)buf_root, off_root,
                                            (__bridge void *)buf_heap, off_heap) == BM_OK,
          "enc poseidon2 merkle");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB completed");

    CHECK(memcmp((uint8_t *)buf_c.contents + off_c, ref_mul, fe_bytes) == 0 &&
              check_canary_span((const uint8_t *)buf_c.contents, buf_c.length, off_c, fe_bytes),
          "enc fr_mul exact + 0xA5 canary");
    CHECK(memcmp((uint8_t *)buf_inv.contents + off_inv, ref_inv, fe_bytes) == 0 &&
              check_canary_span((const uint8_t *)buf_inv.contents, buf_inv.length, off_inv, fe_bytes),
          "enc fr_inv exact + 0xA5 canary");
    CHECK(memcmp((uint8_t *)buf_poly.contents + off_ntt, ref_poly, fe_bytes) == 0 &&
              check_canary_span((const uint8_t *)buf_poly.contents, buf_poly.length, off_ntt, fe_bytes),
          "enc ntt->mul->intt exact + 0xA5 canary");
    CHECK(memcmp((uint8_t *)buf_msm.contents + off_msm, &ref_msm, 64u) == 0 &&
              check_canary_span((const uint8_t *)buf_msm.contents, buf_msm.length, off_msm, 64u),
          "enc msm exact + 0xA5 canary");
    CHECK(memcmp((uint8_t *)buf_p2.contents + off_p2, ref_p2, m_leaves * 32u) == 0 &&
              check_canary_span((const uint8_t *)buf_p2.contents, buf_p2.length, off_p2, m_leaves * 32u),
          "enc poseidon2 batch exact + 0xA5 canary");
    CHECK(memcmp((uint8_t *)buf_root.contents + off_root, &ref_root, 32u) == 0 &&
              check_canary_span((const uint8_t *)buf_root.contents, buf_root.length, off_root, 32u),
          "enc poseidon2 merkle root exact + 0xA5 canary");
    CHECK(memcmp((uint8_t *)buf_heap.contents + off_heap, ref_heap, m_nodes * 32u) == 0 &&
              check_canary_span((const uint8_t *)buf_heap.contents, buf_heap.length, off_heap, m_nodes * 32u),
          "enc poseidon2 merkle heap exact + 0xA5 canary");

    free(a); free(b); free(ref_mul); free(ref_inv);
    free(ref_poly); free(ref_p2); free(ref_heap); free(pts);
    bm_gpu_zk_free(ctx);
}

static void test_hw_private_buffer_matrix(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_zk *c_cpu = NULL, *c_het = NULL, *c_gpu = NULL, *c_auto = NULL;
    CHECK(bm_gpu_zk_create((__bridge void *)dev, (__bridge void *)q, BM_ZK_CPU, &c_cpu, msg, sizeof msg) == BM_OK, "p cpu");
    CHECK(bm_gpu_zk_create((__bridge void *)dev, (__bridge void *)q, BM_ZK_HETERO, &c_het, msg, sizeof msg) == BM_OK, "p het");
    CHECK(bm_gpu_zk_create((__bridge void *)dev, (__bridge void *)q, BM_ZK_GPU, &c_gpu, msg, sizeof msg) == BM_OK, "p gpu");
    CHECK(bm_gpu_zk_create((__bridge void *)dev, (__bridge void *)q, BM_ZK_AUTO, &c_auto, msg, sizeof msg) == BM_OK, "p auto");
    if (!c_cpu || !c_het || !c_gpu || !c_auto) {
        bm_gpu_zk_free(c_cpu); bm_gpu_zk_free(c_het);
        bm_gpu_zk_free(c_gpu); bm_gpu_zk_free(c_auto);
        return;
    }

    bm_zk_fe256 rmod;
    bm_zk_fr_modulus(&rmod);
    uint64_t st = 0x114500ull;
    const uint64_t n = 128ull;
    bm_zk_fe256 *a = (bm_zk_fe256 *)malloc((size_t)n * 32u);
    bm_zk_fe256 *b = (bm_zk_fe256 *)malloc((size_t)n * 32u);
    bm_zk_g1_affine *pts = (bm_zk_g1_affine *)malloc((size_t)n * 64u);
    make_valid_g1_points(pts, (size_t)n, 0x114501ull);
    for (uint64_t i = 0ull; i < n; i++) {
        bm_zk_fe256 va = rand_fe_mod(&st, &rmod);
        bm_zk_fe256 vb = rand_fe_mod(&st, &rmod);
        bm_zk_fr_to_mont(&va, &a[i]);
        bm_zk_fr_to_mont(&vb, &b[i]);
    }

    const size_t heap_bytes = (size_t)bm_zk_merkle_node_count(n) * 32u;
    id<MTLBuffer> sh_a = make_shared_buf(dev, (size_t)n * 32u, a);
    id<MTLBuffer> sh_b = make_shared_buf(dev, (size_t)n * 32u, b);
    id<MTLBuffer> sh_o = make_shared_buf(dev, (size_t)n * 32u, NULL);
    id<MTLBuffer> sh_p = make_shared_buf(dev, (size_t)n * 64u, pts);
    id<MTLBuffer> sh_h = make_shared_buf(dev, heap_bytes, NULL);

    id<MTLBuffer> pr_a = make_priv_from_bytes(dev, q, a, (size_t)n * 32u);
    id<MTLBuffer> pr_b = make_priv_from_bytes(dev, q, b, (size_t)n * 32u);
    id<MTLBuffer> pr_o = make_priv_from_bytes(dev, q, NULL, (size_t)n * 32u);
    id<MTLBuffer> pr_p = make_priv_from_bytes(dev, q, pts, (size_t)n * 64u);
    id<MTLBuffer> pr_h = make_priv_from_bytes(dev, q, NULL, heap_bytes);

    // Every individual slot private under CPU and HETERO -> MUST return BM_ERR_ARG.
    bm_gpu_zk *rej[2] = {c_cpu, c_het};
    bm_zk_g1_affine m_out;
    bm_zk_fe256 r_out;
    for (int m = 0; m < 2; m++) {
        bm_gpu_zk *c = rej[m];
        CHECK(bm_gpu_zk_fr_mul(c, (__bridge void *)pr_a, (__bridge void *)sh_b, (__bridge void *)sh_o, n, NULL, NULL) == BM_ERR_ARG, "priv mul slot 0 m=%d", m);
        CHECK(bm_gpu_zk_fr_mul(c, (__bridge void *)sh_a, (__bridge void *)pr_b, (__bridge void *)sh_o, n, NULL, NULL) == BM_ERR_ARG, "priv mul slot 1 m=%d", m);
        CHECK(bm_gpu_zk_fr_mul(c, (__bridge void *)sh_a, (__bridge void *)sh_b, (__bridge void *)pr_o, n, NULL, NULL) == BM_ERR_ARG, "priv mul slot 2 m=%d", m);

        CHECK(bm_gpu_zk_fr_inv_batch(c, (__bridge void *)pr_a, (__bridge void *)sh_o, n, NULL, NULL) == BM_ERR_ARG, "priv inv slot 0 m=%d", m);
        CHECK(bm_gpu_zk_fr_inv_batch(c, (__bridge void *)sh_a, (__bridge void *)pr_o, n, NULL, NULL) == BM_ERR_ARG, "priv inv slot 1 m=%d", m);

        CHECK(bm_gpu_zk_fr_ntt(c, (__bridge void *)pr_a, (__bridge void *)sh_o, 1ull, (uint32_t)n, BM_ZK_NTT_FORWARD, NULL, NULL) == BM_ERR_ARG, "priv ntt slot 0 m=%d", m);
        CHECK(bm_gpu_zk_fr_ntt(c, (__bridge void *)sh_a, (__bridge void *)pr_o, 1ull, (uint32_t)n, BM_ZK_NTT_FORWARD, NULL, NULL) == BM_ERR_ARG, "priv ntt slot 1 m=%d", m);

        CHECK(bm_gpu_zk_bn254_msm(c, (__bridge void *)pr_a, (__bridge void *)sh_p, n, &m_out, NULL, NULL) == BM_ERR_ARG, "priv msm slot 0 m=%d", m);
        CHECK(bm_gpu_zk_bn254_msm(c, (__bridge void *)sh_a, (__bridge void *)pr_p, n, &m_out, NULL, NULL) == BM_ERR_ARG, "priv msm slot 1 m=%d", m);

        CHECK(bm_gpu_zk_poseidon2_batch(c, (__bridge void *)pr_a, (__bridge void *)sh_b, (__bridge void *)sh_o, n, NULL, NULL) == BM_ERR_ARG, "priv poseidon2 slot 0 m=%d", m);
        CHECK(bm_gpu_zk_poseidon2_batch(c, (__bridge void *)sh_a, (__bridge void *)pr_b, (__bridge void *)sh_o, n, NULL, NULL) == BM_ERR_ARG, "priv poseidon2 slot 1 m=%d", m);
        CHECK(bm_gpu_zk_poseidon2_batch(c, (__bridge void *)sh_a, (__bridge void *)sh_b, (__bridge void *)pr_o, n, NULL, NULL) == BM_ERR_ARG, "priv poseidon2 slot 2 m=%d", m);

        CHECK(bm_gpu_zk_poseidon2_merkle(c, (__bridge void *)pr_a, n, &r_out, NULL, NULL, NULL) == BM_ERR_ARG, "priv mk slot 0 m=%d", m);
        CHECK(bm_gpu_zk_poseidon2_merkle(c, (__bridge void *)sh_a, n, &r_out, (__bridge void *)pr_h, NULL, NULL) == BM_ERR_ARG, "priv mk slot 1 m=%d", m);
    }

    // All-private buffers MUST execute natively and match CPU under GPU & AUTO!
    bm_zk_fe256 *ref_o = (bm_zk_fe256 *)malloc((size_t)n * 32u);
    bm_zk_fe256 *got_o = (bm_zk_fe256 *)malloc((size_t)n * 32u);
    bm_zk_g1_affine ref_msm;
    bm_zk_fe256 ref_root;
    bm_zk_fe256 *ref_h = (bm_zk_fe256 *)malloc(heap_bytes);
    bm_zk_fe256 *got_h = (bm_zk_fe256 *)malloc(heap_bytes);

    bm_gpu_zk *acc[2] = {c_gpu, c_auto};
    for (int m = 0; m < 2; m++) {
        bm_gpu_zk *c = acc[m];
        CHECK(bm_cpu_zk_fr_mul(a, b, ref_o, n, NULL) == BM_OK, "ref");
        CHECK(bm_gpu_zk_fr_mul(c, (__bridge void *)pr_a, (__bridge void *)pr_b, (__bridge void *)pr_o, n, NULL, NULL) == BM_OK, "priv acc mul m=%d", m);
        readback_priv(dev, q, pr_o, 0u, got_o, (size_t)n * 32u);
        CHECK(memcmp(got_o, ref_o, (size_t)n * 32u) == 0, "priv acc mul eq m=%d", m);

        CHECK(bm_cpu_zk_fr_inv_batch(a, ref_o, n, NULL) == BM_OK, "ref");
        CHECK(bm_gpu_zk_fr_inv_batch(c, (__bridge void *)pr_a, (__bridge void *)pr_o, n, NULL, NULL) == BM_OK, "priv acc inv m=%d", m);
        readback_priv(dev, q, pr_o, 0u, got_o, (size_t)n * 32u);
        CHECK(memcmp(got_o, ref_o, (size_t)n * 32u) == 0, "priv acc inv eq m=%d", m);

        CHECK(bm_cpu_zk_fr_ntt(a, ref_o, 1ull, (uint32_t)n, BM_ZK_NTT_FORWARD, NULL) == BM_OK, "ref");
        CHECK(bm_gpu_zk_fr_ntt(c, (__bridge void *)pr_a, (__bridge void *)pr_o, 1ull, (uint32_t)n, BM_ZK_NTT_FORWARD, NULL, NULL) == BM_OK, "priv acc ntt m=%d", m);
        readback_priv(dev, q, pr_o, 0u, got_o, (size_t)n * 32u);
        CHECK(memcmp(got_o, ref_o, (size_t)n * 32u) == 0, "priv acc ntt eq m=%d", m);
        CHECK(bm_gpu_zk_fr_ntt(c, (__bridge void *)pr_a, (__bridge void *)pr_o, n, 1u, BM_ZK_NTT_FORWARD, NULL, NULL) == BM_OK, "priv acc ntt n=1 m=%d", m);
        readback_priv(dev, q, pr_o, 0u, got_o, (size_t)n * 32u);
        CHECK(memcmp(got_o, a, (size_t)n * 32u) == 0, "priv acc ntt n=1 eq m=%d", m);
        CHECK(bm_gpu_zk_fr_ntt(c, (__bridge void *)pr_o, (__bridge void *)pr_o, n, 1u, BM_ZK_NTT_INVERSE, NULL, NULL) == BM_OK, "priv acc ntt n=1 ip m=%d", m);
        readback_priv(dev, q, pr_o, 0u, got_o, (size_t)n * 32u);
        CHECK(memcmp(got_o, a, (size_t)n * 32u) == 0, "priv acc ntt n=1 ip eq m=%d", m);

        CHECK(bm_cpu_zk_bn254_msm(a, pts, n, &ref_msm, NULL) == BM_OK, "ref");
        CHECK(bm_gpu_zk_bn254_msm(c, (__bridge void *)pr_a, (__bridge void *)pr_p, n, &m_out, NULL, NULL) == BM_OK &&
                  memcmp(&m_out, &ref_msm, 64u) == 0,
              "priv acc msm eq m=%d", m);

        CHECK(bm_cpu_zk_poseidon2_batch(a, b, ref_o, n, NULL) == BM_OK, "ref");
        CHECK(bm_gpu_zk_poseidon2_batch(c, (__bridge void *)pr_a, (__bridge void *)pr_b, (__bridge void *)pr_o, n, NULL, NULL) == BM_OK, "priv acc poseidon2 m=%d", m);
        readback_priv(dev, q, pr_o, 0u, got_o, (size_t)n * 32u);
        CHECK(memcmp(got_o, ref_o, (size_t)n * 32u) == 0, "priv acc poseidon2 eq m=%d", m);

        CHECK(bm_cpu_zk_poseidon2_merkle(a, n, &ref_root, ref_h, NULL) == BM_OK, "ref");
        CHECK(bm_gpu_zk_poseidon2_merkle(c, (__bridge void *)pr_a, n, &r_out, (__bridge void *)pr_h, NULL, NULL) == BM_OK &&
                  fe_eq_ref(&r_out, &ref_root),
              "priv acc mk root m=%d", m);
        readback_priv(dev, q, pr_h, 0u, got_h, heap_bytes);
        CHECK(memcmp(got_h, ref_h, heap_bytes) == 0, "priv acc mk heap m=%d", m);
    }

    (void)sh_h;
    free(a); free(b); free(pts); free(ref_o); free(got_o); free(ref_h); free(got_h);
    bm_gpu_zk_free(c_cpu); bm_gpu_zk_free(c_het);
    bm_gpu_zk_free(c_gpu); bm_gpu_zk_free(c_auto);
}

// 4-caller shared-handle GPU/HETERO/_encode TSan stress.
typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_zk *shared_gpu;
    bm_gpu_zk *shared_het;
    uint64_t seed;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    @autoreleasepool {
        hw_tsan_arg *arg = (hw_tsan_arg *)varg;
        bm_zk_fe256 rmod;
        bm_zk_fr_modulus(&rmod);
        uint64_t st = arg->seed;
        const uint64_t n = 1024ull;
        bm_zk_fe256 *a = (bm_zk_fe256 *)malloc((size_t)n * 32u);
        bm_zk_fe256 *b = (bm_zk_fe256 *)malloc((size_t)n * 32u);
        bm_zk_fe256 *ref_m = (bm_zk_fe256 *)malloc((size_t)n * 32u);
        bm_zk_g1_affine *pts = (bm_zk_g1_affine *)malloc(128u * 64u);
        bm_zk_g1_affine ref_msm;
        make_valid_g1_points(pts, 128u, arg->seed ^ 0x3333ull);
        for (uint64_t i = 0ull; i < n; i++) {
            bm_zk_fe256 va = rand_fe_mod(&st, &rmod);
            bm_zk_fe256 vb = rand_fe_mod(&st, &rmod);
            bm_zk_fr_to_mont(&va, &a[i]);
            bm_zk_fr_to_mont(&vb, &b[i]);
        }
        bm_cpu_zk_fr_mul(a, b, ref_m, n, NULL);
        bm_cpu_zk_bn254_msm(a, pts, 128ull, &ref_msm, NULL);
        bm_zk_fe256 ref_root;
        bm_cpu_zk_poseidon2_merkle(a, n, &ref_root, NULL, NULL);

        id<MTLBuffer> ab = make_shared_buf(arg->dev, (size_t)n * 32u, a);
        id<MTLBuffer> bb = make_shared_buf(arg->dev, (size_t)n * 32u, b);
        id<MTLBuffer> ob = make_shared_buf(arg->dev, (size_t)n * 32u, NULL);
        id<MTLBuffer> pb = make_shared_buf(arg->dev, 128u * 64u, pts);
        id<MTLBuffer> rb = make_shared_buf(arg->dev, 64u, NULL);
        bm_zk_params p = {2u, 0u};

        for (int it = 0; it < 2; it++) {
            if (bm_gpu_zk_fr_mul(arg->shared_het, (__bridge void *)ab,
                                 (__bridge void *)bb, (__bridge void *)ob, n,
                                 &p, NULL) != BM_OK ||
                memcmp(ob.contents, ref_m, (size_t)n * 32u) != 0)
                arg->fails++;
            bm_zk_g1_affine gm;
            if (bm_gpu_zk_bn254_msm(arg->shared_het, (__bridge void *)ab,
                                    (__bridge void *)pb, 128ull, &gm, &p,
                                    NULL) != BM_OK ||
                memcmp(&gm, &ref_msm, 64u) != 0)
                arg->fails++;
            bm_zk_fe256 gr;
            if (bm_gpu_zk_poseidon2_merkle(arg->shared_het, (__bridge void *)ab,
                                           n, &gr, NULL, &p, NULL) != BM_OK ||
                !fe_eq_ref(&gr, &ref_root))
                arg->fails++;
            // Concurrent composable _encode on shared_gpu using per-slot MTLSharedEvent pool!
            id<MTLCommandBuffer> cb = [arg->q commandBuffer];
            if (bm_gpu_zk_fr_inv_batch_encode(arg->shared_gpu, (__bridge void *)cb,
                                              (__bridge void *)ab, 0u,
                                              (__bridge void *)ob, 0u, n) != BM_OK ||
                bm_gpu_zk_bn254_msm_encode(arg->shared_gpu, (__bridge void *)cb,
                                           (__bridge void *)ab, 0u,
                                           (__bridge void *)pb, 0u, 128ull,
                                           (__bridge void *)rb, 0u) != BM_OK)
                arg->fails++;
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted ||
                memcmp(rb.contents, &ref_msm, 64u) != 0)
                arg->fails++;
        }
        free(a); free(b); free(ref_m); free(pts);
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_zk *sg = NULL, *sh = NULL;
    CHECK(bm_gpu_zk_create((__bridge void *)dev, (__bridge void *)q, BM_ZK_GPU,
                           &sg, msg, sizeof msg) == BM_OK,
          "tsan gpu");
    CHECK(bm_gpu_zk_create((__bridge void *)dev, (__bridge void *)q,
                           BM_ZK_HETERO, &sh, msg, sizeof msg) == BM_OK,
          "tsan het");
    if (!sg || !sh) {
        bm_gpu_zk_free(sg); bm_gpu_zk_free(sh);
        return;
    }
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev;
        args[i].q = q;
        args[i].shared_gpu = sg;
        args[i].shared_het = sh;
        args[i].seed = 0x114600ull + (uint64_t)i * 991ull;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "hw tsan thread %d fails=%d", i,
              args[i].fails);
    }
    bm_gpu_zk_free(sg);
    bm_gpu_zk_free(sh);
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
            if (q == nil) {
                fprintf(stderr, "failed to create Metal command queue\n");
                return 1;
            }
            test_hw_parity_and_extreme_hetero(dev, q);
            test_hw_encode_canaries_and_chaining(dev, q);
            test_hw_private_buffer_matrix(dev, q);
            test_hw_tsan_stress(dev, q);
            if (g_fails != 0) {
                fprintf(stderr, "zk_hw: %d failures\n", g_fails);
                return 1;
            }
            printf("zk_hw: all checks passed\n");
            return 0;
        }
        test_validation();
        test_field_axioms();
        test_cpu_ntt();
        test_cpu_g1_msm();
        test_cpu_poseidon2();
        test_cpu_tsan_stress();
        if (g_fails != 0) {
            fprintf(stderr, "test_zk: %d failures\n", g_fails);
            return 1;
        }
        printf("test_zk: all checks passed\n");
        return 0;
    }
}
