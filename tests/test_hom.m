// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/hom.h>

static int g_fails = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

#define REQUIRE(cond, ...)                                                     \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
            return;                                                            \
        }                                                                      \
    } while (0)

static inline uint64_t rng_next(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t q)
{
    return (uint64_t)(((__uint128_t)(a % q) * (b % q)) % q);
}

static uint64_t pow_mod_u64(uint64_t a, uint64_t e, uint64_t q)
{
    uint64_t r = 1ull;
    a %= q;
    while (e > 0ull) {
        if (e & 1ull) r = mul_mod_u64(r, a, q);
        a = mul_mod_u64(a, a, q);
        e >>= 1;
    }
    return r;
}

static uint64_t inv_mod_u64(uint64_t a, uint64_t q)
{
    return pow_mod_u64(a, q - 2ull, q);
}

// ---------------------------------------------------------------------------
// Independent Arbitrary-Precision Unsigned Integer (for CRT & Rescale Proofs)
// ---------------------------------------------------------------------------

#define BIGU_MAX 40

typedef struct bigu {
    uint64_t w[BIGU_MAX];
    int len;
} bigu;

static void bigu_zero(bigu *a)
{
    memset(a->w, 0, sizeof a->w);
    a->len = 0;
}

static void bigu_set_u64(bigu *a, uint64_t v)
{
    bigu_zero(a);
    if (v != 0ull) {
        a->w[0] = v;
        a->len = 1;
    }
}

static void bigu_norm(bigu *a)
{
    while (a->len > 0 && a->w[a->len - 1] == 0ull) a->len--;
}

static int bigu_cmp(const bigu *a, const bigu *b)
{
    if (a->len != b->len) return (a->len < b->len) ? -1 : 1;
    for (int i = a->len - 1; i >= 0; i--) {
        if (a->w[i] != b->w[i]) return (a->w[i] < b->w[i]) ? -1 : 1;
    }
    return 0;
}

static void bigu_mul_u64(bigu *a, uint64_t m)
{
    if (a->len == 0 || m == 0ull) {
        bigu_zero(a);
        return;
    }
    uint64_t carry = 0ull;
    for (int i = 0; i < a->len; i++) {
        __uint128_t prod = (__uint128_t)a->w[i] * m + carry;
        a->w[i] = (uint64_t)prod;
        carry = (uint64_t)(prod >> 64);
    }
    if (carry != 0ull) a->w[a->len++] = carry;
}

static void bigu_add(bigu *a, const bigu *b)
{
    int n = a->len > b->len ? a->len : b->len;
    __uint128_t carry = 0;
    for (int i = 0; i < n; i++) {
        __uint128_t s = (__uint128_t)a->w[i] + b->w[i] + carry;
        a->w[i] = (uint64_t)s;
        carry = s >> 64;
    }
    if (carry != 0) a->w[n++] = (uint64_t)carry;
    a->len = n;
    bigu_norm(a);
}

static void bigu_add_u64(bigu *a, uint64_t v)
{
    bigu b;
    bigu_set_u64(&b, v);
    bigu_add(a, &b);
}

static void bigu_sub(bigu *a, const bigu *b)
{
    uint64_t borrow = 0ull;
    for (int i = 0; i < a->len; i++) {
        uint64_t av = a->w[i];
        uint64_t bv = (i < b->len) ? b->w[i] : 0ull;
        __uint128_t diff = (__uint128_t)av - bv - borrow;
        a->w[i] = (uint64_t)diff;
        borrow = (diff >> 127) ? 1ull : 0ull;
    }
    bigu_norm(a);
}

static uint64_t bigu_divmod_u64(bigu *q_out, const bigu *a, uint64_t d)
{
    bigu q;
    bigu_zero(&q);
    uint64_t rem = 0ull;
    for (int i = a->len - 1; i >= 0; i--) {
        __uint128_t cur = ((__uint128_t)rem << 64) | a->w[i];
        q.w[i] = (uint64_t)(cur / d);
        rem = (uint64_t)(cur % d);
    }
    q.len = a->len;
    bigu_norm(&q);
    if (q_out != NULL) *q_out = q;
    return rem;
}

static uint64_t bigu_mod_u64(const bigu *a, uint64_t d)
{
    return bigu_divmod_u64(NULL, a, d);
}

// Reconstruct exact A in [0, Q) from residues r[0..L-1] mod primes[0..L-1]
static void bigu_crt(const uint64_t *r, const uint64_t *primes, uint32_t L,
                     bigu *A_out, bigu *Q_out)
{
    uint64_t mr[BM_HOM_MAX_Q_LIMBS];
    for (uint32_t i = 0u; i < L; i++) {
        uint64_t t = r[i] % primes[i];
        for (uint32_t j = 0u; j < i; j++) {
            uint64_t pj_mod = primes[j] % primes[i];
            uint64_t inv = inv_mod_u64(pj_mod, primes[i]);
            uint64_t mj = mr[j] % primes[i];
            uint64_t diff = (t >= mj) ? (t - mj) : (t + primes[i] - mj);
            t = mul_mod_u64(diff, inv, primes[i]);
        }
        mr[i] = t;
    }
    bigu_zero(A_out);
    bigu prod;
    bigu_set_u64(&prod, 1ull);
    for (uint32_t i = 0u; i < L; i++) {
        bigu term = prod;
        bigu_mul_u64(&term, mr[i]);
        bigu_add(A_out, &term);
        bigu_mul_u64(&prod, primes[i]);
    }
    if (Q_out != NULL) *Q_out = prod;
}

// Exact schoolbook negacyclic convolution mod (X^N + 1, q)
static void schoolbook_negacyclic(const uint64_t *a, const uint64_t *b,
                                  uint64_t *c, uint32_t N, uint64_t q)
{
    for (uint32_t k = 0u; k < N; k++) c[k] = 0ull;
    for (uint32_t i = 0u; i < N; i++) {
        uint64_t ai = a[i] % q;
        for (uint32_t j = 0u; j < N; j++) {
            uint64_t p = mul_mod_u64(ai, b[j] % q, q);
            uint32_t s = i + j;
            if (s < N) {
                uint64_t v = c[s] + p;
                c[s] = (v >= q) ? (v - q) : v;
            } else {
                uint32_t idx = s - N;
                c[idx] = (c[idx] >= p) ? (c[idx] - p) : (c[idx] + q - p);
            }
        }
    }
}

// Independent naive O(N^2) pure-double CKKS canonical embedding sigma(m)
static void naive_ckks_decode(const int64_t *coeff, uint32_t N, double scale,
                              double *slots_re_im)
{
    const uint32_t S = N >> 1;
    const uint32_t two_n = N << 1;
    const double pi = 3.141592653589793238462643383279502884;
    uint32_t p = 1u;
    for (uint32_t j = 0u; j < S; j++) {
        double re = 0.0, im = 0.0;
        for (uint32_t k = 0u; k < N; k++) {
            uint32_t e = (uint32_t)(((uint64_t)p * k) & (two_n - 1u));
            double ang = (2.0 * pi * (double)e) / (double)two_n;
            re += (double)coeff[k] * cos(ang);
            im += (double)coeff[k] * sin(ang);
        }
        slots_re_im[2u * j] = re / scale;
        slots_re_im[2u * j + 1u] = im / scale;
        p = (p * 5u) & (two_n - 1u);
    }
}

// Exact double Clenshaw evaluation of sum_{k=0..deg} a[k] * T_k(x)
static double eval_cheb_exact(const double *a, uint32_t deg, double x)
{
    if (deg == 0u) return a[0];
    double t0 = 1.0, t1 = x;
    double sum = a[0] * t0 + a[1] * t1;
    for (uint32_t k = 2u; k <= deg; k++) {
        double tk = 2.0 * x * t1 - t0;
        sum += a[k] * tk;
        t0 = t1;
        t1 = tk;
    }
    return sum;
}

// Helper to create a standard RLWE/CKKS test context
static bm_hom_context *make_test_ctx(uint32_t N, uint32_t L, uint32_t K,
                                     uint32_t alpha, uint32_t bits)
{
    uint64_t primes[BM_HOM_MAX_TOTAL_LIMBS];
    char msg[256] = {0};
    bm_status st =
        bm_hom_generate_primes(N, L + K, bits, NULL, 0u, primes);
    if (st != BM_OK) {
        fprintf(stderr, "make_test_ctx: generate_primes failed %d\n", (int)st);
        return NULL;
    }
    bm_hom_context_desc d;
    memset(&d, 0, sizeof d);
    d.ring_dim = N;
    d.q_count = L;
    d.p_count = K;
    d.dnum = (K > 0u && alpha > 0u) ? ((L + alpha - 1u) / alpha) : 0u;
    d.q_primes = primes;
    d.p_primes = (K > 0u) ? (primes + L) : NULL;
    bm_hom_context *ctx = NULL;
    st = bm_hom_context_create(&d, &ctx, msg, sizeof msg);
    if (st != BM_OK) {
        fprintf(stderr, "make_test_ctx: create failed %d: %s\n", (int)st, msg);
        return NULL;
    }
    return ctx;
}

// Build pre-rotated plaintext diagonals for Halevi-Shoup BSGS matvec on W (d x d)
static void build_bsgs_diags(const bm_hom_context *hom, const double *W,
                             uint32_t d, uint32_t n1, uint32_t level,
                             double scale, uint64_t *pt_diags)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t S = N >> 1;
    const uint32_t n2 = (d + n1 - 1u) / n1;
    double *slots = (double *)calloc((size_t)2u * S, sizeof(double));
    for (uint32_t j = 0u; j < n2; j++) {
        for (uint32_t i = 0u; i < n1; i++) {
            uint32_t r = j * n1 + i;
            if (r >= d) break;
            memset(slots, 0, (size_t)2u * S * sizeof(double));
            // Raw diagonal D_r[k] = W[k, (k + r) mod d] for k in [0..d-1]
            // Halevi-Shoup pre-rotates D_r RIGHT by j*n1 (i.e. shift -(j*n1)):
            // D'_r[t] = D_r[(t + j*n1) mod S]
            // Wait: if inner sum is sum_i D'_r * rot(x, i), then after rotating
            // inner_j LEFT by j*n1, slot k receives inner_j[(k + j*n1) mod S],
            // which equals sum_i D'_r[(k + j*n1) mod S] * x[(k + j*n1 + i) mod S]!
            // So we want D'_r[(k + j*n1) mod S] == D_r[k], i.e.:
            // D'_r[t] = D_r[(t - j*n1 + S) mod S]!
            for (uint32_t k = 0u; k < d; k++) {
                uint32_t t = (k + j * n1) % S;
                slots[2u * t] = W[(size_t)k * d + ((k + r) % d)];
                slots[2u * t + 1u] = 0.0;
            }
            bm_hom_params ep = {0u, BM_HOM_FLAG_NTT_OUT};
            bm_status st = bm_cpu_hom_ckks_encode_f64(
                hom, slots, pt_diags + (size_t)r * level * N, 1u, level, scale,
                &ep, NULL);
            CHECK(st == BM_OK, "build_bsgs_diags encode failed: %d", (int)st);
        }
    }
    free(slots);
}

// ---------------------------------------------------------------------------
// Non-HW Test 1: Argument, Range, Overflow, Overlap & NONFINITE>RANGE Checks
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    uint64_t p[64];
    CHECK(bm_hom_generate_primes(32u, 4u, 55u, NULL, 0u, p) == BM_ERR_RANGE,
          "ring_dim=32 rejected");
    CHECK(bm_hom_generate_primes(48u, 4u, 55u, NULL, 0u, p) == BM_ERR_RANGE,
          "non-pow2 ring_dim rejected");
    CHECK(bm_hom_generate_primes(131072u, 4u, 55u, NULL, 0u, p) == BM_ERR_RANGE,
          "ring_dim=131072 rejected");
    CHECK(bm_hom_generate_primes(256u, 4u, 19u, NULL, 0u, p) == BM_ERR_RANGE,
          "bit_width=19 rejected");
    CHECK(bm_hom_generate_primes(256u, 4u, 61u, NULL, 0u, p) == BM_ERR_RANGE,
          "bit_width=61 rejected");
    CHECK(bm_hom_generate_primes(256u, 0u, 55u, NULL, 0u, p) == BM_ERR_ARG,
          "count=0 rejected");
    CHECK(bm_hom_generate_primes(256u, 65u, 55u, NULL, 0u, p) == BM_ERR_RANGE,
          "count=65 rejected");
    CHECK(bm_hom_generate_primes(256u, 4u, 55u, NULL, 0u, NULL) == BM_ERR_ARG,
          "NULL out rejected");
    REQUIRE(bm_hom_generate_primes(256u, 8u, 55u, NULL, 0u, p) == BM_OK,
            "valid generate_primes");

    bm_hom_context *ctx = NULL;
    char msg[128] = {0};
    bm_hom_context_desc d;
    memset(&d, 0, sizeof d);
    d.ring_dim = 256u;
    d.q_count = 4u;
    d.p_count = 2u;
    d.dnum = 2u;
    d.q_primes = p;
    d.p_primes = p + 4;

    CHECK(bm_hom_context_create(NULL, &ctx, msg, sizeof msg) == BM_ERR_ARG,
          "NULL desc");
    CHECK(bm_hom_context_create(&d, NULL, msg, sizeof msg) == BM_ERR_ARG,
          "NULL out");

    // Duplicate prime rejection
    uint64_t dup[6] = {p[0], p[1], p[2], p[3], p[4], p[0]};
    d.q_primes = dup;
    d.p_primes = dup + 4;
    CHECK(bm_hom_context_create(&d, &ctx, msg, sizeof msg) == BM_ERR_RANGE,
          "duplicate prime rejected");

    // Composite modulus congruent to 1 mod 2N rejected
    uint64_t comp_q = (1ull << 52) + 1ull; // 2^52 + 1 = 17 * ... (composite!)
    uint64_t bad_c[4] = {comp_q, p[1], p[2], p[3]};
    d.q_primes = bad_c;
    d.p_count = 0u;
    d.dnum = 0u;
    d.p_primes = NULL;
    CHECK(bm_hom_context_create(&d, &ctx, msg, sizeof msg) == BM_ERR_RANGE,
          "composite modulus rejected");

    // Prime not congruent to 1 mod 2N rejected
    uint64_t not_ntt = (1ull << 52) + 21ull;
    uint64_t bad_m[4] = {not_ntt, p[1], p[2], p[3]};
    d.q_primes = bad_m;
    CHECK(bm_hom_context_create(&d, &ctx, msg, sizeof msg) == BM_ERR_RANGE,
          "non-NTT prime rejected");

    // Out-of-range prime (>= 2^60) rejected
    uint64_t big_p[4] = {(1ull << 60) + 513ull, p[1], p[2], p[3]};
    d.q_primes = big_p;
    CHECK(bm_hom_context_create(&d, &ctx, msg, sizeof msg) == BM_ERR_RANGE,
          "prime >= 2^60 rejected");

    // Valid p_count == 0 context rejects key-switching ops
    d.q_primes = p;
    d.q_count = 4u;
    d.p_count = 0u;
    d.dnum = 0u;
    REQUIRE(bm_hom_context_create(&d, &ctx, msg, sizeof msg) == BM_OK,
            "p_count=0 create");
    uint64_t dummy[2048] = {0};
    double c0[4] = {1.0, 0.5, 0.0, 0.0};
    CHECK(bm_cpu_hom_mul_relin_u64(ctx, dummy, dummy, dummy, dummy, 1u, 2u,
                                   NULL, NULL) == BM_ERR_RANGE,
          "mul_relin requires p_count>0");
    CHECK(bm_cpu_hom_rotate_u64(ctx, dummy, dummy, dummy, 1u, 2u, 5u, NULL,
                                NULL) == BM_ERR_RANGE,
          "rotate requires p_count>0");
    CHECK(bm_cpu_hom_eval_poly_u64(ctx, dummy, dummy, c0, 3u, dummy, 1u, 4u,
                                   1024.0, NULL, NULL) == BM_ERR_RANGE,
          "eval_poly deg>=2 requires p_count>0");
    CHECK(bm_cpu_hom_bsgs_matvec_u64(ctx, dummy, dummy, dummy, dummy, dummy, 1u,
                                     2u, 4u, 2u, NULL, NULL) == BM_ERR_RANGE,
          "bsgs requires p_count>0");
    bm_hom_context_free(ctx);

    // Full context validation
    ctx = make_test_ctx(256u, 6u, 2u, 2u, 52u);
    REQUIRE(ctx != NULL, "make_test_ctx(256,6,2,2)");
    CHECK(bm_hom_context_ring_dim(ctx) == 256u, "ring_dim");
    CHECK(bm_hom_context_q_count(ctx) == 6u, "q_count");
    CHECK(bm_hom_context_p_count(ctx) == 2u, "p_count");
    CHECK(bm_hom_context_digit_size(ctx) == 2u, "digit_size");
    CHECK(bm_hom_context_dnum(ctx) == 3u, "dnum");
    CHECK(bm_hom_eval_poly_depth(0u) == 0u, "depth 0");
    CHECK(bm_hom_eval_poly_depth(1u) == 1u, "depth 1");
    CHECK(bm_hom_eval_poly_depth(3u) == 3u, "depth 3");
    CHECK(bm_hom_eval_poly_depth(7u) == 4u, "depth 7");
    CHECK(bm_hom_eval_poly_depth(15u) == 5u, "depth 15");
    CHECK(bm_hom_eval_poly_depth(31u) == 6u, "depth 31");
    CHECK(bm_hom_galois_elt_for_step(256u, 0) == 1u, "step 0 -> 1");
    CHECK(bm_hom_galois_elt_for_step(256u, 1) == 5u, "step 1 -> 5");
    CHECK(((bm_hom_galois_elt_for_step(256u, 1) *
            bm_hom_galois_elt_for_step(256u, -1)) &
           511u) == 1u,
          "step 1 * step -1 == 1 mod 2N");

    // NTT partial overlap rejection
    CHECK(bm_cpu_hom_ntt_u64(ctx, dummy, dummy + 1, 1u, 0u, 2u, 0, NULL,
                             NULL) == BM_ERR_ARG,
          "ntt partial overlap rejected");
    // BConv conflicting flags & overlapping limb ranges
    bm_hom_params bp_bad = {0u, BM_HOM_FLAG_EXACT | BM_HOM_FLAG_CENTERED};
    CHECK(bm_cpu_hom_bconv_u64(ctx, dummy, dummy + 1024, 1u, 0u, 2u, 2u, 2u,
                               &bp_bad, NULL) == BM_ERR_ARG,
          "bconv EXACT|CENTERED rejected");
    CHECK(bm_cpu_hom_bconv_u64(ctx, dummy, dummy + 1024, 1u, 0u, 3u, 2u, 2u,
                               NULL, NULL) == BM_ERR_RANGE,
          "bconv overlapping limb index rejected");
    // Rescale level < 2
    CHECK(bm_cpu_hom_rescale_u64(ctx, dummy, dummy + 1024, 1u, 1u, NULL,
                                 NULL) == BM_ERR_RANGE,
          "rescale level=1 rejected");
    // Rotate even galois_elt
    CHECK(bm_cpu_hom_rotate_u64(ctx, dummy, dummy + 512, dummy + 1024, 1u, 2u,
                                4u, NULL, NULL) == BM_ERR_RANGE,
          "rotate even g rejected");
    // MulRelin CENTERED without RESCALE
    bm_hom_params mp_bad = {0u, BM_HOM_FLAG_CENTERED};
    CHECK(bm_cpu_hom_mul_relin_u64(ctx, dummy, dummy, dummy, dummy + 1024, 1u,
                                   2u, &mp_bad, NULL) == BM_ERR_ARG,
          "mul_relin CENTERED without RESCALE rejected");
    // CKKS NONFINITE > RANGE priority
    double slots[256] = {0};
    slots[0] = 1e20; // out of range
    uint64_t pt[1024] = {0};
    CHECK(bm_cpu_hom_ckks_encode_f64(ctx, slots, pt, 1u, 2u, (double)(1ull << 40),
                                     NULL, NULL) == BM_ERR_RANGE,
          "ckks huge slot -> BM_ERR_RANGE");
    slots[17] = NAN; // both huge and NaN -> NONFINITE wins!
    CHECK(bm_cpu_hom_ckks_encode_f64(ctx, slots, pt, 1u, 2u, (double)(1ull << 40),
                                     NULL, NULL) == BM_ERR_NONFINITE,
          "ckks NONFINITE > RANGE priority");
    slots[17] = INFINITY;
    CHECK(bm_cpu_hom_ckks_encode_f64(ctx, slots, pt, 1u, 2u, (double)(1ull << 40),
                                     NULL, NULL) == BM_ERR_NONFINITE,
          "ckks INF -> BM_ERR_NONFINITE");
    slots[0] = 0.0;
    slots[17] = 0.0;
    CHECK(bm_cpu_hom_ckks_encode_f64(ctx, slots, pt, 1u, 2u, NAN, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "ckks NaN scale -> BM_ERR_NONFINITE");
    CHECK(bm_cpu_hom_ckks_encode_f64(ctx, slots, pt, 1u, 2u, -1.0, NULL,
                                     NULL) == BM_ERR_RANGE,
          "ckks negative scale -> BM_ERR_RANGE");
    CHECK(bm_cpu_hom_ckks_decode_f64(ctx, pt, slots, 1u, 2u, 0.0, NULL, NULL) ==
              BM_ERR_RANGE,
          "ckks decode scale=0 -> BM_ERR_RANGE");
    double bad_cheb[4] = {1.0, NAN, 0.0, 0.0};
    CHECK(bm_cpu_hom_eval_poly_u64(ctx, dummy, dummy, bad_cheb, 3u,
                                   dummy + 1024, 1u, 4u, 1024.0, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "eval_poly NaN coeff -> BM_ERR_NONFINITE");
    CHECK(bm_cpu_hom_eval_poly_u64(ctx, dummy, dummy, c0, 32u, dummy + 1024, 1u,
                                   6u, 1024.0, NULL, NULL) == BM_ERR_RANGE,
          "eval_poly degree=32 -> BM_ERR_RANGE");

    bm_hom_context_free(ctx);
}

// ---------------------------------------------------------------------------
// Non-HW Test 2: Exact Negacyclic NTT vs Schoolbook Convolution (64..65536)
// ---------------------------------------------------------------------------

static void test_cpu_ntt(void)
{
    uint64_t rng = 0x1122334455667788ull;

    // Schoolbook convolution exact proof at N = 64 and N = 256 (50b & 60b primes)
    const uint32_t sb_ns[2] = {64u, 256u};
    const uint32_t sb_bits[2] = {50u, 60u};
    for (int ni = 0; ni < 2; ni++) {
        const uint32_t N = sb_ns[ni];
        bm_hom_context *ctx = make_test_ctx(N, 3u, 0u, 0u, sb_bits[ni]);
        REQUIRE(ctx != NULL, "ntt schoolbook ctx N=%u", N);
        uint64_t *a = (uint64_t *)malloc((size_t)3u * N * sizeof(uint64_t));
        uint64_t *b = (uint64_t *)malloc((size_t)3u * N * sizeof(uint64_t));
        uint64_t *fa = (uint64_t *)malloc((size_t)3u * N * sizeof(uint64_t));
        uint64_t *fb = (uint64_t *)malloc((size_t)3u * N * sizeof(uint64_t));
        uint64_t *prod = (uint64_t *)malloc((size_t)3u * N * sizeof(uint64_t));
        uint64_t *got = (uint64_t *)malloc((size_t)3u * N * sizeof(uint64_t));
        uint64_t *ref = (uint64_t *)malloc((size_t)N * sizeof(uint64_t));
        for (uint32_t j = 0u; j < 3u; j++) {
            const uint64_t q = bm_hom_context_prime(ctx, j);
            for (uint32_t i = 0u; i < N; i++) {
                if (j == 0u) {
                    a[j * N + i] = rng_next(&rng) % q;
                    b[j * N + i] = rng_next(&rng) % q;
                } else if (j == 1u) {
                    // Extreme q-1 and alternating 0/q-1
                    a[j * N + i] = (i & 1u) ? (q - 1ull) : 0ull;
                    b[j * N + i] = q - 1ull;
                } else {
                    // Unreduced inputs >= q
                    a[j * N + i] = (rng_next(&rng) % q) + q * 3ull;
                    b[j * N + i] = (rng_next(&rng) % q) + q * 5ull;
                }
            }
        }
        CHECK(bm_cpu_hom_ntt_u64(ctx, a, fa, 1u, 0u, 3u, 0, NULL, NULL) ==
                  BM_OK,
              "ntt fwd a");
        CHECK(bm_cpu_hom_ntt_u64(ctx, b, fb, 1u, 0u, 3u, 0, NULL, NULL) ==
                  BM_OK,
              "ntt fwd b");
        for (uint32_t j = 0u; j < 3u; j++) {
            const uint64_t q = bm_hom_context_prime(ctx, j);
            for (uint32_t i = 0u; i < N; i++) {
                CHECK(fa[j * N + i] < q && fb[j * N + i] < q,
                      "ntt output canonical");
                prod[j * N + i] = mul_mod_u64(fa[j * N + i], fb[j * N + i], q);
            }
        }
        CHECK(bm_cpu_hom_ntt_u64(ctx, prod, got, 1u, 0u, 3u, 1, NULL, NULL) ==
                  BM_OK,
              "ntt inv prod");
        for (uint32_t j = 0u; j < 3u; j++) {
            const uint64_t q = bm_hom_context_prime(ctx, j);
            schoolbook_negacyclic(a + j * N, b + j * N, ref, N, q);
            CHECK(memcmp(got + j * N, ref, (size_t)N * sizeof(uint64_t)) == 0,
                  "N=%u limb=%u schoolbook exact match", N, j);
        }
        free(a);
        free(b);
        free(fa);
        free(fb);
        free(prod);
        free(got);
        free(ref);
        bm_hom_context_free(ctx);
    }

    // Invertibility INTT(NTT(a)) == a mod q, in-place == out-of-place, 1T == MT
    // across ALL sizes 64..65536
    const uint32_t all_ns[] = {64u, 256u, 4096u, 8192u, 16384u, 32768u, 65536u};
    for (size_t ni = 0; ni < sizeof(all_ns) / sizeof(all_ns[0]); ni++) {
        const uint32_t N = all_ns[ni];
        const uint32_t L = (N <= 16384u) ? 4u : 2u;
        bm_hom_context *ctx = make_test_ctx(N, L, 0u, 0u, 58u);
        REQUIRE(ctx != NULL, "ntt inv ctx N=%u", N);
        const size_t total = (size_t)L * N;
        uint64_t *src = (uint64_t *)malloc(total * sizeof(uint64_t));
        uint64_t *fwd_1t = (uint64_t *)malloc(total * sizeof(uint64_t));
        uint64_t *fwd_mt = (uint64_t *)malloc(total * sizeof(uint64_t));
        uint64_t *inv_mt = (uint64_t *)malloc(total * sizeof(uint64_t));
        for (uint32_t j = 0u; j < L; j++) {
            const uint64_t q = bm_hom_context_prime(ctx, j);
            for (uint32_t i = 0u; i < N; i++) {
                src[(size_t)j * N + i] = rng_next(&rng) % q;
            }
        }
        bm_hom_params p1 = {1u, 0u};
        bm_hom_params pm = {10u, 0u};
        CHECK(bm_cpu_hom_ntt_u64(ctx, src, fwd_1t, 1u, 0u, L, 0, &p1, NULL) ==
                  BM_OK,
              "ntt 1T N=%u", N);
        memcpy(fwd_mt, src, total * sizeof(uint64_t));
        CHECK(bm_cpu_hom_ntt_u64(ctx, fwd_mt, fwd_mt, 1u, 0u, L, 0, &pm,
                                 NULL) == BM_OK,
              "ntt MT in-place N=%u", N);
        CHECK(memcmp(fwd_1t, fwd_mt, total * sizeof(uint64_t)) == 0,
              "ntt 1T == MT in-place N=%u", N);
        CHECK(bm_cpu_hom_ntt_u64(ctx, fwd_mt, inv_mt, 1u, 0u, L, 1, &pm,
                                 NULL) == BM_OK,
              "intt MT N=%u", N);
        CHECK(memcmp(inv_mt, src, total * sizeof(uint64_t)) == 0,
              "INTT(NTT(a)) == a N=%u", N);
        free(src);
        free(fwd_1t);
        free(fwd_mt);
        free(inv_mt);
        bm_hom_context_free(ctx);
    }
}

// ---------------------------------------------------------------------------
// Non-HW Test 3: Exact 128-bit FastBConv & Boundary Garner Tie-Breaker Proof
// ---------------------------------------------------------------------------

static void test_cpu_bconv(void)
{
    uint64_t rng = 0xCAFEBABE12345678ull;
    const uint32_t pairs[][2] = {{1u, 1u}, {3u, 5u}, {8u, 8u}, {16u, 16u},
                                 {32u, 32u}};
    for (size_t pi = 0; pi < sizeof(pairs) / sizeof(pairs[0]); pi++) {
        const uint32_t L = pairs[pi][0];
        const uint32_t K = pairs[pi][1];
        const uint32_t N = 64u;
        bm_hom_context *ctx = make_test_ctx(N, L, K, L, 55u);
        REQUIRE(ctx != NULL, "bconv ctx L=%u K=%u", L, K);

        uint64_t qp[32], pp[32];
        for (uint32_t i = 0u; i < L; i++) qp[i] = bm_hom_context_prime(ctx, i);
        for (uint32_t k = 0u; k < K; k++) {
            pp[k] = bm_hom_context_prime(ctx, L + k);
        }

        // Compute Q = prod(qp), Q-1, (Q-1)/2, (Q+1)/2
        bigu Q, Qm1, Qhalf_lo, Qhalf_hi, tmp;
        bigu_set_u64(&Q, 1ull);
        for (uint32_t i = 0u; i < L; i++) bigu_mul_u64(&Q, qp[i]);
        Qm1 = Q;
        bigu_set_u64(&tmp, 1ull);
        bigu_sub(&Qm1, &tmp);
        bigu_divmod_u64(&Qhalf_lo, &Qm1, 2ull); // (Q-1)/2
        Qhalf_hi = Qhalf_lo;
        bigu_add_u64(&Qhalf_hi, 1ull); // (Q+1)/2

        uint64_t *in = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
        uint64_t *out_unred =
            (uint64_t *)malloc((size_t)K * N * sizeof(uint64_t));
        uint64_t *out_exact =
            (uint64_t *)malloc((size_t)K * N * sizeof(uint64_t));
        uint64_t *out_cent =
            (uint64_t *)malloc((size_t)K * N * sizeof(uint64_t));

        // Slot 0..6: exact adversarial boundary integers!
        // 0: 0, 1: 1, 2: Q-1, 3: (Q-1)/2, 4: (Q+1)/2, 5: (Q-1)/2 - 1, 6: (Q+1)/2 + 1
        bigu traps[7];
        bigu_set_u64(&traps[0], 0ull);
        bigu_set_u64(&traps[1], 1ull);
        traps[2] = Qm1;
        traps[3] = Qhalf_lo;
        traps[4] = Qhalf_hi;
        traps[5] = Qhalf_lo;
        if (bigu_cmp(&traps[5], &traps[1]) >= 0) bigu_sub(&traps[5], &traps[1]);
        traps[6] = Qhalf_hi;
        if (bigu_cmp(&traps[6], &Qm1) < 0) bigu_add_u64(&traps[6], 1ull);

        for (uint32_t c = 0u; c < N; c++) {
            for (uint32_t i = 0u; i < L; i++) {
                if (c < 7u) {
                    in[(size_t)i * N + c] = bigu_mod_u64(&traps[c], qp[i]);
                } else {
                    in[(size_t)i * N + c] = rng_next(&rng) % qp[i];
                }
            }
        }

        bm_hom_params pu = {0u, BM_HOM_FLAG_NONE};
        bm_hom_params pe = {0u, BM_HOM_FLAG_EXACT};
        bm_hom_params pc = {0u, BM_HOM_FLAG_CENTERED};
        CHECK(bm_cpu_hom_bconv_u64(ctx, in, out_unred, 1u, 0u, L, L, K, &pu,
                                   NULL) == BM_OK,
              "bconv unred L=%u K=%u", L, K);
        CHECK(bm_cpu_hom_bconv_u64(ctx, in, out_exact, 1u, 0u, L, L, K, &pe,
                                   NULL) == BM_OK,
              "bconv exact L=%u K=%u", L, K);
        CHECK(bm_cpu_hom_bconv_u64(ctx, in, out_cent, 1u, 0u, L, L, K, &pc,
                                   NULL) == BM_OK,
              "bconv cent L=%u K=%u", L, K);

        // Verify EVERY coefficient against independent BigU CRT!
        for (uint32_t c = 0u; c < N; c++) {
            uint64_t r[32];
            for (uint32_t i = 0u; i < L; i++) r[i] = in[(size_t)i * N + c];
            bigu A;
            bigu_crt(r, qp, L, &A, NULL);
            const int neg = bigu_cmp(&A, &Qhalf_lo) > 0; // A > (Q-1)/2
            for (uint32_t k = 0u; k < K; k++) {
                const uint64_t pk = pp[k];
                const uint64_t a_mod = bigu_mod_u64(&A, pk);
                const uint64_t q_mod = bigu_mod_u64(&Q, pk);
                const uint64_t cent_ref =
                    neg ? ((a_mod >= q_mod) ? (a_mod - q_mod)
                                            : (a_mod + pk - q_mod))
                        : a_mod;
                CHECK(out_exact[(size_t)k * N + c] == a_mod,
                      "bconv EXACT L=%u K=%u c=%u k=%u got=%llu ref=%llu", L, K,
                      c, k, (unsigned long long)out_exact[(size_t)k * N + c],
                      (unsigned long long)a_mod);
                CHECK(out_cent[(size_t)k * N + c] == cent_ref,
                      "bconv CENTERED L=%u K=%u c=%u k=%u got=%llu ref=%llu", L,
                      K, c, k, (unsigned long long)out_cent[(size_t)k * N + c],
                      (unsigned long long)cent_ref);
                // Unreduced must equal (A + v*Q) mod pk for some v in [0, L]
                int ok_v = 0;
                for (uint32_t v = 0u; v <= L; v++) {
                    uint64_t cand = (a_mod + mul_mod_u64(v, q_mod, pk)) % pk;
                    if (out_unred[(size_t)k * N + c] == cand) {
                        ok_v = 1;
                        break;
                    }
                }
                CHECK(ok_v, "bconv UNRED L=%u K=%u c=%u k=%u not A+v*Q", L, K, c,
                      k);
            }
        }
        free(in);
        free(out_unred);
        free(out_exact);
        free(out_cent);
        bm_hom_context_free(ctx);
    }
}

// ---------------------------------------------------------------------------
// Non-HW Test 4: Exact CKKS Rescale (Floor and Centered) vs BigU Division
// ---------------------------------------------------------------------------

static void test_cpu_rescale(void)
{
    uint64_t rng = 0x55AA123499887766ull;
    const uint32_t N = 256u;
    const uint32_t L = 6u;
    bm_hom_context *ctx = make_test_ctx(N, L, 0u, 0u, 55u);
    REQUIRE(ctx != NULL, "rescale ctx");

    uint64_t qp[6];
    for (uint32_t i = 0u; i < L; i++) qp[i] = bm_hom_context_prime(ctx, i);

    uint64_t *coeff = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
    uint64_t *in_ntt = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
    uint64_t *out_ntt = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
    uint64_t *out_coeff = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));

    for (uint32_t level = 2u; level <= L; level += 2u) {
        for (uint32_t j = 0u; j < level; j++) {
            for (uint32_t i = 0u; i < N; i++) {
                coeff[(size_t)j * N + i] = rng_next(&rng) % qp[j];
            }
        }
        REQUIRE(bm_cpu_hom_ntt_u64(ctx, coeff, in_ntt, 1u, 0u, level, 0, NULL,
                                   NULL) == BM_OK,
                "rescale in ntt");
        for (int cent = 0; cent <= 1; cent++) {
            bm_hom_params rp = {0u, cent ? BM_HOM_FLAG_CENTERED : 0u};
            REQUIRE(bm_cpu_hom_rescale_u64(ctx, in_ntt, out_ntt, 1u, level, &rp,
                                           NULL) == BM_OK,
                    "rescale lv=%u cent=%d", level, cent);
            REQUIRE(bm_cpu_hom_ntt_u64(ctx, out_ntt, out_coeff, 1u, 0u,
                                       level - 1u, 1, NULL, NULL) == BM_OK,
                    "rescale out intt");
            const uint64_t qtop = qp[level - 1u];
            const uint64_t half_top = qtop >> 1;
            for (uint32_t i = 0u; i < N; i++) {
                uint64_t r[6];
                for (uint32_t j = 0u; j < level; j++) {
                    r[j] = coeff[(size_t)j * N + i];
                }
                bigu A, Q_div;
                bigu_crt(r, qp, level, &A, NULL);
                if (cent) bigu_add_u64(&A, half_top);
                bigu_divmod_u64(&Q_div, &A, qtop);
                for (uint32_t j = 0u; j < level - 1u; j++) {
                    uint64_t ref = bigu_mod_u64(&Q_div, qp[j]);
                    CHECK(out_coeff[(size_t)j * N + i] == ref,
                          "rescale lv=%u cent=%d j=%u i=%u got=%llu ref=%llu",
                          level, cent, j, i,
                          (unsigned long long)out_coeff[(size_t)j * N + i],
                          (unsigned long long)ref);
                }
            }
        }
    }

    free(coeff);
    free(in_ntt);
    free(out_ntt);
    free(out_coeff);
    bm_hom_context_free(ctx);
}

// ---------------------------------------------------------------------------
// Non-HW Test 5 & 6: CKKS Canonical Embedding + End-to-End RLWE MulRelin/Rotate
// ---------------------------------------------------------------------------

static void test_cpu_ckks_and_rlwe(void)
{
    uint64_t rng = 0xDEADBEEF00112233ull;

    // 5a: CKKS Encode/Decode vs independent naive O(N^2) pure-double DFT
    const uint32_t ckks_ns[2] = {64u, 256u};
    for (int ni = 0; ni < 2; ni++) {
        const uint32_t N = ckks_ns[ni];
        const uint32_t S = N >> 1;
        const uint32_t L = 4u;
        bm_hom_context *ctx = make_test_ctx(N, L, 2u, 2u, 52u);
        REQUIRE(ctx != NULL, "ckks ctx N=%u", N);

        double *slots = (double *)malloc((size_t)2u * S * sizeof(double));
        double *dec = (double *)malloc((size_t)2u * S * sizeof(double));
        double *naive = (double *)malloc((size_t)2u * S * sizeof(double));
        uint64_t *pt = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
        int64_t *c_i64 = (int64_t *)malloc((size_t)N * sizeof(int64_t));

        for (uint32_t j = 0u; j < S; j++) {
            slots[2u * j] =
                ((double)(int64_t)(rng_next(&rng) % 20001ull) - 10000.0) /
                10000.0;
            slots[2u * j + 1u] =
                ((double)(int64_t)(rng_next(&rng) % 20001ull) - 10000.0) /
                10000.0;
        }
        const double scale = (double)(1ull << 45);
        for (uint32_t lv = 1u; lv <= L; lv++) {
            // Coefficient path
            REQUIRE(bm_cpu_hom_ckks_encode_f64(ctx, slots, pt, 1u, lv, scale,
                                               NULL, NULL) == BM_OK,
                    "ckks enc coeff lv=%u", lv);
            const uint64_t q0 = bm_hom_context_prime(ctx, 0u);
            const uint64_t h0 = q0 >> 1;
            for (uint32_t k = 0u; k < N; k++) {
                uint64_t v = pt[k];
                c_i64[k] = (v > h0) ? (int64_t)(v - q0) : (int64_t)v;
            }
            naive_ckks_decode(c_i64, N, scale, naive);
            REQUIRE(bm_cpu_hom_ckks_decode_f64(ctx, pt, dec, 1u, lv, scale,
                                               NULL, NULL) == BM_OK,
                    "ckks dec coeff lv=%u", lv);
            double err_dft = 0.0, err_rt = 0.0;
            for (uint32_t j = 0u; j < 2u * S; j++) {
                double d1 = fabs(dec[j] - naive[j]);
                double d2 = fabs(dec[j] - slots[j]);
                if (d1 > err_dft) err_dft = d1;
                if (d2 > err_rt) err_rt = d2;
            }
            CHECK(err_dft < 1e-11, "N=%u lv=%u ckks vs naive DFT err=%.3e", N,
                  lv, err_dft);
            CHECK(err_rt < 1e-11, "N=%u lv=%u ckks invertibility err=%.3e", N,
                  lv, err_rt);

            // NTT path
            bm_hom_params pe = {0u, BM_HOM_FLAG_NTT_OUT};
            bm_hom_params pd = {0u, BM_HOM_FLAG_NTT_IN};
            REQUIRE(bm_cpu_hom_ckks_encode_f64(ctx, slots, pt, 1u, lv, scale,
                                               &pe, NULL) == BM_OK,
                    "ckks enc ntt lv=%u", lv);
            REQUIRE(bm_cpu_hom_ckks_decode_f64(ctx, pt, dec, 1u, lv, scale, &pd,
                                               NULL) == BM_OK,
                    "ckks dec ntt lv=%u", lv);
            double err_ntt = 0.0;
            for (uint32_t j = 0u; j < 2u * S; j++) {
                double d = fabs(dec[j] - slots[j]);
                if (d > err_ntt) err_ntt = d;
            }
            CHECK(err_ntt < 1e-11, "N=%u lv=%u ckks NTT err=%.3e", N, lv,
                  err_ntt);
        }

        free(slots);
        free(dec);
        free(naive);
        free(pt);
        free(c_i64);
        bm_hom_context_free(ctx);
    }

    // 5b: End-to-end RLWE encryption -> mul_relin (unfused & fused rescale)
    //     + rotate (left, right, conjugation) -> decrypt!
    const uint32_t N = 4096u;
    const uint32_t S = N >> 1;
    const uint32_t L = 6u;
    const uint32_t K = 3u;
    const uint32_t alpha = 2u;
    bm_hom_context *ctx = make_test_ctx(N, L, K, alpha, 51u);
    REQUIRE(ctx != NULL, "rlwe ctx 4096");
    const uint32_t M = L + K;
    const uint32_t dnum = bm_hom_context_dnum(ctx);
    const double scale = (double)(1ull << 50);

    uint64_t *sk = (uint64_t *)malloc((size_t)M * N * sizeof(uint64_t));
    uint64_t *evk_rel =
        (uint64_t *)malloc((size_t)dnum * 2u * M * N * sizeof(uint64_t));
    uint64_t *evk_rot =
        (uint64_t *)malloc((size_t)dnum * 2u * M * N * sizeof(uint64_t));
    uint64_t *pt1 = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
    uint64_t *pt2 = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
    uint64_t *pt_dec = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
    uint64_t *ct1 = (uint64_t *)malloc((size_t)2u * L * N * sizeof(uint64_t));
    uint64_t *ct2 = (uint64_t *)malloc((size_t)2u * L * N * sizeof(uint64_t));
    uint64_t *ct_mul =
        (uint64_t *)malloc((size_t)2u * L * N * sizeof(uint64_t));
    uint64_t *ct_rot =
        (uint64_t *)malloc((size_t)2u * L * N * sizeof(uint64_t));
    double *z1 = (double *)malloc((size_t)2u * S * sizeof(double));
    double *z2 = (double *)malloc((size_t)2u * S * sizeof(double));
    double *zout = (double *)malloc((size_t)2u * S * sizeof(double));

    REQUIRE(bm_hom_keygen_secret(ctx, 101ull, sk) == BM_OK, "keygen_secret");
    REQUIRE(bm_hom_keygen_relin(ctx, sk, 202ull, evk_rel) == BM_OK,
            "keygen_relin");

    for (uint32_t j = 0u; j < S; j++) {
        z1[2u * j] = 0.7 * cos(0.013 * (double)j);
        z1[2u * j + 1u] = 0.5 * sin(0.017 * (double)j);
        z2[2u * j] = -0.6 * sin(0.011 * (double)j);
        z2[2u * j + 1u] = 0.4 * cos(0.019 * (double)j);
    }
    bm_hom_params pe = {0u, BM_HOM_FLAG_NTT_OUT};
    bm_hom_params pd = {0u, BM_HOM_FLAG_NTT_IN};
    REQUIRE(bm_cpu_hom_ckks_encode_f64(ctx, z1, pt1, 1u, L, scale, &pe, NULL) ==
                BM_OK,
            "enc z1");
    REQUIRE(bm_cpu_hom_ckks_encode_f64(ctx, z2, pt2, 1u, L, scale, &pe, NULL) ==
                BM_OK,
            "enc z2");
    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt1, L, 303ull, 0, ct1) == BM_OK,
            "rlwe enc 1");
    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt2, L, 404ull, 0, ct2) == BM_OK,
            "rlwe enc 2");

    // Verify decrypt(encrypt(z1)) == z1
    REQUIRE(bm_hom_decrypt_rlwe(ctx, sk, ct1, L, pt_dec) == BM_OK, "dec 1");
    REQUIRE(bm_cpu_hom_ckks_decode_f64(ctx, pt_dec, zout, 1u, L, scale, &pd,
                                       NULL) == BM_OK,
            "decode 1");
    double max_err = 0.0;
    for (uint32_t j = 0u; j < 2u * S; j++) {
        double d = fabs(zout[j] - z1[j]);
        if (d > max_err) max_err = d;
    }
    CHECK(max_err < 1e-9, "RLWE decrypt(encrypt(z1)) err=%.3e", max_err);

    // Verify mul_relin + fused centered rescale decrypts to z1 * z2!
    bm_hom_params mp = {0u, BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED};
    REQUIRE(bm_cpu_hom_mul_relin_u64(ctx, ct1, ct2, evk_rel, ct_mul, 1u, L, &mp,
                                     NULL) == BM_OK,
            "mul_relin fused");
    REQUIRE(bm_hom_decrypt_rlwe(ctx, sk, ct_mul, L - 1u, pt_dec) == BM_OK,
            "dec mul");
    const double mul_scale =
        (scale * scale) / (double)bm_hom_context_prime(ctx, L - 1u);
    REQUIRE(bm_cpu_hom_ckks_decode_f64(ctx, pt_dec, zout, 1u, L - 1u, mul_scale,
                                       &pd, NULL) == BM_OK,
            "decode mul");
    max_err = 0.0;
    for (uint32_t j = 0u; j < S; j++) {
        double ref_re =
            z1[2u * j] * z2[2u * j] - z1[2u * j + 1u] * z2[2u * j + 1u];
        double ref_im =
            z1[2u * j] * z2[2u * j + 1u] + z1[2u * j + 1u] * z2[2u * j];
        double er = fabs(zout[2u * j] - ref_re);
        double ei = fabs(zout[2u * j + 1u] - ref_im);
        if (er > max_err) max_err = er;
        if (ei > max_err) max_err = ei;
    }
    CHECK(max_err < 1e-7, "RLWE mul_relin+rescale z1*z2 err=%.3e", max_err);

    // Verify unfused mul_relin -> separate rescale matches fused bit-for-bit!
    uint64_t *ct_unfused =
        (uint64_t *)malloc((size_t)2u * L * N * sizeof(uint64_t));
    uint64_t *ct_res =
        (uint64_t *)malloc((size_t)2u * L * N * sizeof(uint64_t));
    REQUIRE(bm_cpu_hom_mul_relin_u64(ctx, ct1, ct2, evk_rel, ct_unfused, 1u, L,
                                     NULL, NULL) == BM_OK,
            "mul_relin unfused");
    bm_hom_params rp = {0u, BM_HOM_FLAG_CENTERED};
    REQUIRE(bm_cpu_hom_rescale_u64(ctx, ct_unfused, ct_res, 2u, L, &rp, NULL) ==
                BM_OK,
            "separate rescale");
    CHECK(memcmp(ct_res, ct_mul, (size_t)2u * (L - 1u) * N * sizeof(uint64_t)) ==
              0,
          "fused mul_relin+rescale == unfused + rescale bit-exact");

    // Verify rotations (steps +1, -5, +17) and complex conjugation (g = 2N - 1)
    const int32_t steps[] = {1, -5, 17, 0};
    for (int si = 0; si < 4; si++) {
        const uint32_t g = (si == 3)
                               ? (2u * N - 1u)
                               : bm_hom_galois_elt_for_step(N, steps[si]);
        REQUIRE(bm_hom_keygen_rot(ctx, sk, g, 500ull + (uint64_t)si,
                                     evk_rot) == BM_OK,
                "keygen_galois g=%u", g);
        REQUIRE(bm_cpu_hom_rotate_u64(ctx, ct1, evk_rot, ct_rot, 1u, L, g, NULL,
                                      NULL) == BM_OK,
                "rotate g=%u", g);
        REQUIRE(bm_hom_decrypt_rlwe(ctx, sk, ct_rot, L, pt_dec) == BM_OK,
                "dec rot");
        REQUIRE(bm_cpu_hom_ckks_decode_f64(ctx, pt_dec, zout, 1u, L, scale, &pd,
                                           NULL) == BM_OK,
                "decode rot");
        max_err = 0.0;
        for (uint32_t j = 0u; j < S; j++) {
            double ref_re, ref_im;
            if (si == 3) {
                ref_re = z1[2u * j];
                ref_im = -z1[2u * j + 1u];
            } else {
                int64_t src = ((int64_t)j + steps[si]) % (int64_t)S;
                if (src < 0) src += (int64_t)S;
                ref_re = z1[2u * (uint32_t)src];
                ref_im = z1[2u * (uint32_t)src + 1u];
            }
            double er = fabs(zout[2u * j] - ref_re);
            double ei = fabs(zout[2u * j + 1u] - ref_im);
            if (er > max_err) max_err = er;
            if (ei > max_err) max_err = ei;
        }
        CHECK(max_err < 1e-8, "RLWE rotate g=%u (si=%d) err=%.3e", g, si,
              max_err);
    }

    free(ct_unfused);
    free(ct_res);
    free(sk);
    free(evk_rel);
    free(evk_rot);
    free(pt1);
    free(pt2);
    free(pt_dec);
    free(ct1);
    free(ct2);
    free(ct_mul);
    free(ct_rot);
    free(z1);
    free(z2);
    free(zout);
    bm_hom_context_free(ctx);
}

// ---------------------------------------------------------------------------
// Non-HW Test 7: Encrypted Chebyshev EvalPoly (Degrees 0..31)
// ---------------------------------------------------------------------------

static void test_cpu_eval_poly(void)
{
    const uint32_t N = 256u;
    const uint32_t S = N >> 1;
    const uint32_t L = 9u;
    const uint32_t K = 3u;
    const uint32_t alpha = 3u;
    bm_hom_context *ctx = make_test_ctx(N, L, K, alpha, 51u);
    REQUIRE(ctx != NULL, "eval_poly ctx");
    const uint32_t M = L + K;
    const uint32_t dnum = bm_hom_context_dnum(ctx);
    const double scale = (double)(1ull << 50);

    uint64_t *sk = (uint64_t *)malloc((size_t)M * N * sizeof(uint64_t));
    uint64_t *evk_rel =
        (uint64_t *)malloc((size_t)dnum * 2u * M * N * sizeof(uint64_t));
    uint64_t *pt = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
    uint64_t *pt_dec = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
    uint64_t *ct_in = (uint64_t *)malloc((size_t)2u * L * N * sizeof(uint64_t));
    uint64_t *ct_out =
        (uint64_t *)malloc((size_t)2u * L * N * sizeof(uint64_t));
    double *slots = (double *)calloc((size_t)2u * S, sizeof(double));
    double *zout = (double *)calloc((size_t)2u * S, sizeof(double));

    REQUIRE(bm_hom_keygen_secret(ctx, 777ull, sk) == BM_OK, "ep sk");
    REQUIRE(bm_hom_keygen_relin(ctx, sk, 888ull, evk_rel) == BM_OK, "ep rel");

    for (uint32_t j = 0u; j < S; j++) {
        slots[2u * j] = -0.9 + 1.8 * ((double)j / (double)(S - 1u));
        slots[2u * j + 1u] = 0.0;
    }
    bm_hom_params pe = {0u, BM_HOM_FLAG_NTT_OUT};
    bm_hom_params pd = {0u, BM_HOM_FLAG_NTT_IN};
    REQUIRE(bm_cpu_hom_ckks_encode_f64(ctx, slots, pt, 1u, L, scale, &pe,
                                       NULL) == BM_OK,
            "ep enc");
    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt, L, 999ull, 0, ct_in) == BM_OK,
            "ep rlwe");

    // Decaying Chebyshev coefficients (like smooth minimax SiLU / sin approx)
    double coeffs[32];
    for (uint32_t k = 0u; k < 32u; k++) {
        double sign = (k & 2u) ? -1.0 : 1.0;
        coeffs[k] = sign * 0.35 / (double)(1u + k * k);
    }

    const uint32_t degs[] = {0u, 1u, 2u, 3u, 5u, 7u, 15u, 31u};
    for (size_t di = 0; di < sizeof(degs) / sizeof(degs[0]); di++) {
        const uint32_t deg = degs[di];
        const uint32_t depth = bm_hom_eval_poly_depth(deg);
        const uint32_t out_l = L - depth;
        const double out_s =
            bm_hom_eval_poly_out_scale(ctx, L, scale, deg);
        REQUIRE(bm_cpu_hom_eval_poly_u64(ctx, ct_in, evk_rel, coeffs, deg,
                                         ct_out, 1u, L, scale, NULL, NULL) ==
                    BM_OK,
                "eval_poly deg=%u", deg);
        REQUIRE(bm_hom_decrypt_rlwe(ctx, sk, ct_out, out_l, pt_dec) == BM_OK,
                "ep dec deg=%u", deg);
        REQUIRE(bm_cpu_hom_ckks_decode_f64(ctx, pt_dec, zout, 1u, out_l, out_s,
                                           &pd, NULL) == BM_OK,
                "ep decode deg=%u", deg);
        double max_err = 0.0;
        for (uint32_t j = 0u; j < S; j++) {
            double ref = eval_cheb_exact(coeffs, deg, slots[2u * j]);
            double er = fabs(zout[2u * j] - ref);
            double ei = fabs(zout[2u * j + 1u]);
            if (er > max_err) max_err = er;
            if (ei > max_err) max_err = ei;
        }
        CHECK(max_err < 1e-5, "eval_poly deg=%u out_l=%u max_err=%.3e", deg,
              out_l, max_err);
    }

    free(sk);
    free(evk_rel);
    free(pt);
    free(pt_dec);
    free(ct_in);
    free(ct_out);
    free(slots);
    free(zout);
    bm_hom_context_free(ctx);
}

// ---------------------------------------------------------------------------
// Non-HW Test 8: Hoisted BSGS Halevi-Shoup Encrypted MatVec
// ---------------------------------------------------------------------------

static void test_cpu_bsgs(void)
{
    uint64_t rng = 0xB56500001234ABCDull;
    const uint32_t N = 256u;
    const uint32_t S = N >> 1; // 128 slots
    const uint32_t L = 6u;
    const uint32_t K = 2u;
    const uint32_t alpha = 2u;
    bm_hom_context *ctx = make_test_ctx(N, L, K, alpha, 51u);
    REQUIRE(ctx != NULL, "bsgs ctx");
    const uint32_t M = L + K;
    const uint32_t dnum = bm_hom_context_dnum(ctx);
    const size_t evk_elems = (size_t)dnum * 2u * M * N;
    const double scale = (double)(1ull << 50);

    uint64_t *sk = (uint64_t *)malloc((size_t)M * N * sizeof(uint64_t));
    REQUIRE(bm_hom_keygen_secret(ctx, 1234ull, sk) == BM_OK, "bsgs sk");

    const uint32_t dims[] = {16u, 64u, 13u};
    const uint32_t bsteps[] = {0u, 8u, 4u};
    for (int di = 0; di < 3; di++) {
        const uint32_t d = dims[di];
        const uint32_t n1 =
            (bsteps[di] != 0u) ? bsteps[di] : (uint32_t)ceil(sqrt((double)d));
        const uint32_t n2 = (d + n1 - 1u) / n1;

        double *W = (double *)malloc((size_t)d * d * sizeof(double));
        double *x = (double *)malloc((size_t)d * sizeof(double));
        double *y_ref = (double *)calloc((size_t)d, sizeof(double));
        double *slots = (double *)calloc((size_t)2u * S, sizeof(double));
        double *zout = (double *)calloc((size_t)2u * S, sizeof(double));

        for (uint32_t r = 0u; r < d; r++) {
            x[r] = ((double)(int64_t)(rng_next(&rng) % 2001ull) - 1000.0) /
                   1000.0;
            for (uint32_t c = 0u; c < d; c++) {
                W[(size_t)r * d + c] =
                    ((double)(int64_t)(rng_next(&rng) % 2001ull) - 1000.0) /
                    (1000.0 * sqrt((double)d));
            }
        }
        for (uint32_t r = 0u; r < d; r++) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < d; c++) acc += W[(size_t)r * d + c] * x[c];
            y_ref[r] = acc;
        }
        // Duplicate x periodically so slot (k + r) mod S == x[(k + r) mod d]
        for (uint32_t k = 0u; k < S; k++) {
            slots[2u * k] = x[k % d];
            slots[2u * k + 1u] = 0.0;
        }

        uint64_t *pt_x = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
        uint64_t *pt_dec = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
        uint64_t *ct_x =
            (uint64_t *)malloc((size_t)2u * L * N * sizeof(uint64_t));
        uint64_t *ct_y =
            (uint64_t *)malloc((size_t)2u * L * N * sizeof(uint64_t));
        uint64_t *pt_diags =
            (uint64_t *)malloc((size_t)d * L * N * sizeof(uint64_t));
        uint64_t *evk_baby = (n1 > 1u)
                                 ? (uint64_t *)malloc((size_t)(n1 - 1u) *
                                                      evk_elems * sizeof(uint64_t))
                                 : NULL;
        uint64_t *evk_giant = (n2 > 1u)
                                  ? (uint64_t *)malloc((size_t)(n2 - 1u) *
                                                       evk_elems * sizeof(uint64_t))
                                  : NULL;

        bm_hom_params pe = {0u, BM_HOM_FLAG_NTT_OUT};
        bm_hom_params pd = {0u, BM_HOM_FLAG_NTT_IN};
        REQUIRE(bm_cpu_hom_ckks_encode_f64(ctx, slots, pt_x, 1u, L, scale, &pe,
                                           NULL) == BM_OK,
                "bsgs enc x");
        REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt_x, L, 2000ull + (uint64_t)di, 0,
                                    ct_x) == BM_OK,
                "bsgs rlwe x");
        build_bsgs_diags(ctx, W, d, n1, L, scale, pt_diags);
        for (uint32_t i = 1u; i < n1; i++) {
            uint32_t g = bm_hom_galois_elt_for_step(N, (int32_t)i);
            REQUIRE(bm_hom_keygen_rot(ctx, sk, g, 3000ull + i,
                                         evk_baby + (size_t)(i - 1u) * evk_elems) ==
                        BM_OK,
                    "bsgs baby key");
        }
        for (uint32_t j = 1u; j < n2; j++) {
            uint32_t g = bm_hom_galois_elt_for_step(N, (int32_t)(j * n1));
            REQUIRE(bm_hom_keygen_rot(ctx, sk, g, 4000ull + j,
                                         evk_giant + (size_t)(j - 1u) * evk_elems) ==
                        BM_OK,
                    "bsgs giant key");
        }

        bm_hom_params bp = {0u, BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED};
        REQUIRE(bm_cpu_hom_bsgs_matvec_u64(ctx, ct_x, pt_diags, evk_baby,
                                           evk_giant, ct_y, 1u, L, d,
                                           bsteps[di], &bp, NULL) == BM_OK,
                "bsgs d=%u", d);
        REQUIRE(bm_hom_decrypt_rlwe(ctx, sk, ct_y, L - 1u, pt_dec) == BM_OK,
                "bsgs dec");
        const double out_s =
            (scale * scale) / (double)bm_hom_context_prime(ctx, L - 1u);
        REQUIRE(bm_cpu_hom_ckks_decode_f64(ctx, pt_dec, zout, 1u, L - 1u, out_s,
                                           &pd, NULL) == BM_OK,
                "bsgs decode");
        double max_err = 0.0;
        for (uint32_t r = 0u; r < d; r++) {
            double er = fabs(zout[2u * r] - y_ref[r]);
            double ei = fabs(zout[2u * r + 1u]);
            if (er > max_err) max_err = er;
            if (ei > max_err) max_err = ei;
        }
        CHECK(max_err < 1e-5, "bsgs d=%u n1=%u n2=%u max_err=%.3e", d, n1, n2,
              max_err);

        // Single-diagonal bit-exact equivalence with rotate!
        if (di == 0) {
            // Set diag 3 = constant 1 in NTT domain, all other diags = 0
            memset(pt_diags, 0, (size_t)d * L * N * sizeof(uint64_t));
            for (uint32_t lm = 0u; lm < L; lm++) {
                for (uint32_t c = 0u; c < N; c++) {
                    pt_diags[((size_t)3u * L + lm) * N + c] = 1ull;
                }
            }
            uint64_t *ct_bsgs_r =
                (uint64_t *)malloc((size_t)2u * L * N * sizeof(uint64_t));
            uint64_t *ct_rot_r =
                (uint64_t *)malloc((size_t)2u * L * N * sizeof(uint64_t));
            REQUIRE(bm_cpu_hom_bsgs_matvec_u64(ctx, ct_x, pt_diags, evk_baby,
                                               evk_giant, ct_bsgs_r, 1u, L, d,
                                               4u, NULL, NULL) == BM_OK,
                    "bsgs single diag");
            uint32_t g3 = bm_hom_galois_elt_for_step(N, 3);
            REQUIRE(bm_cpu_hom_rotate_u64(ctx, ct_x,
                                          evk_baby + 2u * evk_elems, ct_rot_r,
                                          1u, L, g3, NULL, NULL) == BM_OK,
                    "rotate step 3");
            CHECK(memcmp(ct_bsgs_r, ct_rot_r,
                         (size_t)2u * L * N * sizeof(uint64_t)) == 0,
                  "hoisted BSGS single-diagonal == direct rotate bit-exact");
            free(ct_bsgs_r);
            free(ct_rot_r);
        }

        free(W);
        free(x);
        free(y_ref);
        free(slots);
        free(zout);
        free(pt_x);
        free(pt_dec);
        free(ct_x);
        free(ct_y);
        free(pt_diags);
        free(evk_baby);
        free(evk_giant);
    }

    free(sk);
    bm_hom_context_free(ctx);
}

// ---------------------------------------------------------------------------
// Non-HW Test 9: 4-Thread CPU TSan Concurrency Stress
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    const bm_hom_context *ctx;
    const uint64_t *ct_a;
    const uint64_t *ct_b;
    const uint64_t *evk_rel;
    const uint64_t *evk_rot;
    const uint64_t *ref_mul;
    const uint64_t *ref_rot;
    const uint64_t *ref_ntt;
    uint32_t level;
    uint32_t g;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *v)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)v;
    const uint32_t N = bm_hom_context_ring_dim(a->ctx);
    const size_t ct_b = (size_t)2u * a->level * N * sizeof(uint64_t);
    const size_t out_b = (size_t)2u * (a->level - 1u) * N * sizeof(uint64_t);
    uint64_t *o_mul = (uint64_t *)malloc(out_b);
    uint64_t *o_rot = (uint64_t *)malloc(ct_b);
    uint64_t *o_ntt = (uint64_t *)malloc(ct_b);
    bm_hom_params mp = {2u, BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED};
    bm_hom_params p2 = {2u, 0u};
    for (int it = 0; it < 4; it++) {
        if (bm_cpu_hom_mul_relin_u64(a->ctx, a->ct_a, a->ct_b, a->evk_rel,
                                     o_mul, 1u, a->level, &mp, NULL) != BM_OK ||
            memcmp(o_mul, a->ref_mul, out_b) != 0) {
            a->fails++;
        }
        if (bm_cpu_hom_rotate_u64(a->ctx, a->ct_a, a->evk_rot, o_rot, 1u,
                                  a->level, a->g, &p2, NULL) != BM_OK ||
            memcmp(o_rot, a->ref_rot, ct_b) != 0) {
            a->fails++;
        }
        if (bm_cpu_hom_ntt_u64(a->ctx, a->ct_a, o_ntt, 2u, 0u, a->level, 1, &p2,
                               NULL) != BM_OK ||
            memcmp(o_ntt, a->ref_ntt, ct_b) != 0) {
            a->fails++;
        }
    }
    free(o_mul);
    free(o_rot);
    free(o_ntt);
    return NULL;
}

static void test_cpu_concurrency(void)
{
    const uint32_t N = 256u;
    const uint32_t L = 4u;
    const uint32_t K = 2u;
    bm_hom_context *ctx = make_test_ctx(N, L, K, 2u, 52u);
    REQUIRE(ctx != NULL, "cpu tsan ctx");
    const uint32_t M = L + K;
    const uint32_t dnum = bm_hom_context_dnum(ctx);
    const size_t ct_elems = (size_t)2u * L * N;
    uint64_t *sk = (uint64_t *)malloc((size_t)M * N * sizeof(uint64_t));
    uint64_t *evk_rel =
        (uint64_t *)malloc((size_t)dnum * 2u * M * N * sizeof(uint64_t));
    uint64_t *evk_rot =
        (uint64_t *)malloc((size_t)dnum * 2u * M * N * sizeof(uint64_t));
    uint64_t *pt = (uint64_t *)calloc((size_t)L * N, sizeof(uint64_t));
    uint64_t *ct_a = (uint64_t *)malloc(ct_elems * sizeof(uint64_t));
    uint64_t *ct_b = (uint64_t *)malloc(ct_elems * sizeof(uint64_t));
    uint64_t *ref_mul = (uint64_t *)malloc(ct_elems * sizeof(uint64_t));
    uint64_t *ref_rot = (uint64_t *)malloc(ct_elems * sizeof(uint64_t));
    uint64_t *ref_ntt = (uint64_t *)malloc(ct_elems * sizeof(uint64_t));

    REQUIRE(bm_hom_keygen_secret(ctx, 11ull, sk) == BM_OK, "tsan sk");
    REQUIRE(bm_hom_keygen_relin(ctx, sk, 22ull, evk_rel) == BM_OK, "tsan rel");
    const uint32_t g = bm_hom_galois_elt_for_step(N, 3);
    REQUIRE(bm_hom_keygen_rot(ctx, sk, g, 33ull, evk_rot) == BM_OK,
            "tsan rot");
    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt, L, 44ull, 0, ct_a) == BM_OK,
            "enc a");
    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt, L, 55ull, 0, ct_b) == BM_OK,
            "enc b");
    bm_hom_params mp = {1u, BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED};
    bm_hom_params p1 = {1u, 0u};
    REQUIRE(bm_cpu_hom_mul_relin_u64(ctx, ct_a, ct_b, evk_rel, ref_mul, 1u, L,
                                     &mp, NULL) == BM_OK,
            "ref mul");
    REQUIRE(bm_cpu_hom_rotate_u64(ctx, ct_a, evk_rot, ref_rot, 1u, L, g, &p1,
                                  NULL) == BM_OK,
            "ref rot");
    REQUIRE(bm_cpu_hom_ntt_u64(ctx, ct_a, ref_ntt, 2u, 0u, L, 1, &p1, NULL) ==
                BM_OK,
            "ref ntt");

    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (cpu_tsan_arg){ctx,     ct_a,    ct_b,    evk_rel, evk_rot,
                                 ref_mul, ref_rot, ref_ntt, L,       g,
                                 0};
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan thread %d fails=%d", i,
              args[i].fails);
    }

    free(sk);
    free(evk_rel);
    free(evk_rot);
    free(pt);
    free(ct_a);
    free(ct_b);
    free(ref_mul);
    free(ref_rot);
    free(ref_ntt);
    bm_hom_context_free(ctx);
}

// ---------------------------------------------------------------------------
// Metal Buffer Helpers for Hardware Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, const void *src,
                                     size_t bytes)
{
    size_t len = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:len
                                       options:MTLResourceStorageModeShared];
    if (b != nil && src != NULL && bytes > 0u) memcpy(b.contents, src, bytes);
    return b;
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev,
                                       id<MTLCommandQueue> q,
                                       id<MTLBuffer> src, size_t bytes)
{
    size_t len = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> p = [dev newBufferWithLength:len
                                       options:MTLResourceStorageModePrivate];
    if (p == nil) return nil;
    if (src != nil && bytes > 0u) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:src
              sourceOffset:0
                  toBuffer:p
         destinationOffset:0
                      size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return p;
}

static void copy_from_private(id<MTLCommandQueue> q, id<MTLBuffer> priv,
                              id<MTLBuffer> dst, size_t bytes)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv
          sourceOffset:0
              toBuffer:dst
     destinationOffset:0
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static inline bm_hom_buf mk_buf(id<MTLBuffer> b, size_t off)
{
    bm_hom_buf r = {(__bridge void *)b, off};
    return r;
}

// ---------------------------------------------------------------------------
// HW Test 1: Bit-Exact CPU == GPU == HETERO == AUTO Parity Across All 9 Ops
// ---------------------------------------------------------------------------

static void test_hw_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    uint64_t rng = 0x778899AABBCCDDEEull;
    bm_gpu_hom *eng[4] = {NULL, NULL, NULL, NULL};
    const bm_hom_mode modes[4] = {BM_HOM_CPU, BM_HOM_GPU, BM_HOM_HETERO,
                                  BM_HOM_AUTO};
    char msg[256] = {0};
    for (int m = 0; m < 4; m++) {
        REQUIRE(bm_gpu_hom_create((__bridge void *)dev, (__bridge void *)q,
                                  modes[m], &eng[m], msg, sizeof msg) == BM_OK,
                "create mode %d: %s", m, msg);
    }

    // 1. NTT: 1-pass (256, 2048) and 2-pass (4096, 8192, 16384, 32768)
    const uint32_t ntt_ns[] = {256u, 2048u, 4096u, 8192u, 16384u, 32768u};
    for (size_t ni = 0; ni < sizeof(ntt_ns) / sizeof(ntt_ns[0]); ni++) {
        const uint32_t N = ntt_ns[ni];
        const uint32_t L = (N <= 8192u) ? 4u : 2u;
        const uint32_t batch = (N <= 4096u) ? 4u : 2u;
        bm_hom_context *ctx = make_test_ctx(N, L, 2u, 2u, 58u);
        REQUIRE(ctx != NULL, "hw ntt ctx N=%u", N);
        const size_t bytes = (size_t)batch * L * N * sizeof(uint64_t);
        uint64_t *in_h = (uint64_t *)malloc(bytes);
        uint64_t *ref_fwd = (uint64_t *)malloc(bytes);
        uint64_t *ref_inv = (uint64_t *)malloc(bytes);
        for (uint32_t b = 0u; b < batch; b++) {
            for (uint32_t j = 0u; j < L; j++) {
                uint64_t qj = bm_hom_context_prime(ctx, j);
                for (uint32_t i = 0u; i < N; i++) {
                    // Mix canonical and unreduced inputs
                    uint64_t v = rng_next(&rng) % qj;
                    if (b == 1u && (i & 3u) == 0u) v += qj * 2ull;
                    in_h[((size_t)b * L + j) * N + i] = v;
                }
            }
        }
        REQUIRE(bm_cpu_hom_ntt_u64(ctx, in_h, ref_fwd, batch, 0u, L, 0, NULL,
                                   NULL) == BM_OK,
                "cpu ref fwd N=%u", N);
        REQUIRE(bm_cpu_hom_ntt_u64(ctx, ref_fwd, ref_inv, batch, 0u, L, 1, NULL,
                                   NULL) == BM_OK,
                "cpu ref inv N=%u", N);
        id<MTLBuffer> bi = make_shared_buf(dev, in_h, bytes);
        id<MTLBuffer> bo = make_shared_buf(dev, NULL, bytes);
        id<MTLBuffer> bo2 = make_shared_buf(dev, NULL, bytes);
        for (int m = 0; m < 4; m++) {
            memset(bo.contents, 0xCC, bytes);
            CHECK(bm_gpu_hom_ntt_u64(eng[m], ctx, mk_buf(bi, 0), mk_buf(bo, 0),
                                     batch, 0u, L, 0, NULL, NULL) == BM_OK,
                  "hw ntt fwd N=%u m=%d", N, m);
            CHECK(memcmp(bo.contents, ref_fwd, bytes) == 0,
                  "hw ntt fwd parity N=%u m=%d", N, m);
            // Inverse in-place test!
            memcpy(bo2.contents, ref_fwd, bytes);
            CHECK(bm_gpu_hom_ntt_u64(eng[m], ctx, mk_buf(bo2, 0),
                                     mk_buf(bo2, 0), batch, 0u, L, 1, NULL,
                                     NULL) == BM_OK,
                  "hw ntt inv inplace N=%u m=%d", N, m);
            CHECK(memcmp(bo2.contents, ref_inv, bytes) == 0,
                  "hw ntt inv inplace parity N=%u m=%d", N, m);
        }
        free(in_h);
        free(ref_fwd);
        free(ref_inv);
        bm_hom_context_free(ctx);
    }

    // 2. FastBConv (including exact Garner boundary traps on GPU!)
    {
        const uint32_t N = 256u, L = 12u, K = 12u, batch = 4u;
        bm_hom_context *ctx = make_test_ctx(N, L, K, 4u, 55u);
        REQUIRE(ctx != NULL, "hw bconv ctx");
        uint64_t qp[12];
        bigu Q, Qm1, Qhalf_lo, Qhalf_hi, one;
        bigu_set_u64(&Q, 1ull);
        bigu_set_u64(&one, 1ull);
        for (uint32_t i = 0u; i < L; i++) {
            qp[i] = bm_hom_context_prime(ctx, i);
            bigu_mul_u64(&Q, qp[i]);
        }
        Qm1 = Q;
        bigu_sub(&Qm1, &one);
        bigu_divmod_u64(&Qhalf_lo, &Qm1, 2ull);
        Qhalf_hi = Qhalf_lo;
        bigu_add_u64(&Qhalf_hi, 1ull);
        bigu traps[5];
        bigu_set_u64(&traps[0], 0ull);
        bigu_set_u64(&traps[1], 1ull);
        traps[2] = Qm1;
        traps[3] = Qhalf_lo;
        traps[4] = Qhalf_hi;

        const size_t in_b = (size_t)batch * L * N * sizeof(uint64_t);
        const size_t out_b = (size_t)batch * K * N * sizeof(uint64_t);
        uint64_t *in_h = (uint64_t *)malloc(in_b);
        uint64_t *ref_h = (uint64_t *)malloc(out_b);
        for (uint32_t b = 0u; b < batch; b++) {
            for (uint32_t c = 0u; c < N; c++) {
                for (uint32_t i = 0u; i < L; i++) {
                    in_h[((size_t)b * L + i) * N + c] =
                        (c < 5u) ? bigu_mod_u64(&traps[c], qp[i])
                                 : (rng_next(&rng) % qp[i]);
                }
            }
        }
        id<MTLBuffer> bi = make_shared_buf(dev, in_h, in_b);
        id<MTLBuffer> bo = make_shared_buf(dev, NULL, out_b);
        const uint32_t bflags[3] = {BM_HOM_FLAG_NONE, BM_HOM_FLAG_EXACT,
                                    BM_HOM_FLAG_CENTERED};
        for (int fi = 0; fi < 3; fi++) {
            bm_hom_params bp = {0u, bflags[fi]};
            REQUIRE(bm_cpu_hom_bconv_u64(ctx, in_h, ref_h, batch, 0u, L, L, K,
                                         &bp, NULL) == BM_OK,
                    "cpu bconv fi=%d", fi);
            for (int m = 0; m < 4; m++) {
                memset(bo.contents, 0xCC, out_b);
                CHECK(bm_gpu_hom_bconv_u64(eng[m], ctx, mk_buf(bi, 0),
                                           mk_buf(bo, 0), batch, 0u, L, L, K,
                                           &bp, NULL) == BM_OK,
                      "hw bconv fi=%d m=%d", fi, m);
                CHECK(memcmp(bo.contents, ref_h, out_b) == 0,
                      "hw bconv exact parity fi=%d m=%d", fi, m);
            }
        }
        free(in_h);
        free(ref_h);
        bm_hom_context_free(ctx);
    }

    // 3. Rescale, MulRelin (batch=1 collab & batch=4), Rotate (batch=1 collab & batch=4),
    //    CKKS Encode/Decode (1-pass N=256 & 2-pass N=4096 + NONFINITE>RANGE),
    //    EvalPoly (deg 0,1,3,7,15,31 at N=256 + deg 15 at N=4096),
    //    BSGS MatVec (N=256 & N=4096 batch=1 collab & batch=2)
    const uint32_t test_ns[2] = {256u, 4096u};
    for (int ni = 0; ni < 2; ni++) {
        const uint32_t N = test_ns[ni];
        const uint32_t S = N >> 1;
        const uint32_t L = (N == 256u) ? 9u : 7u;
        const uint32_t K = 3u;
        const uint32_t alpha = (N == 256u) ? 3u : 2u;
        bm_hom_context *ctx = make_test_ctx(N, L, K, alpha, 51u);
        REQUIRE(ctx != NULL, "hw main ctx N=%u", N);
        const uint32_t M = L + K;
        const uint32_t dnum = bm_hom_context_dnum(ctx);
        const size_t evk_b = (size_t)dnum * 2u * M * N * sizeof(uint64_t);
        const double scale = (double)(1ull << 50);

        uint64_t *sk = (uint64_t *)malloc((size_t)M * N * sizeof(uint64_t));
        uint64_t *evk_rel = (uint64_t *)malloc(evk_b);
        uint64_t *evk_rot = (uint64_t *)malloc(evk_b);
        REQUIRE(bm_hom_keygen_secret(ctx, 1001ull + N, sk) == BM_OK, "hw sk");
        REQUIRE(bm_hom_keygen_relin(ctx, sk, 2002ull + N, evk_rel) == BM_OK,
                "hw rel");
        const uint32_t g3 = bm_hom_galois_elt_for_step(N, 3);
        REQUIRE(bm_hom_keygen_rot(ctx, sk, g3, 3003ull + N, evk_rot) ==
                    BM_OK,
                "hw rot");

        // 3a. CKKS Encode & Decode (1-pass & 2-pass) + GPU NONFINITE > RANGE
        {
            const uint32_t batch = 2u;
            const size_t sl_b = (size_t)batch * 2u * S * sizeof(double);
            const size_t pt_b = (size_t)batch * L * N * sizeof(uint64_t);
            double *slots = (double *)malloc(sl_b);
            double *ref_dec = (double *)malloc(sl_b);
            uint64_t *ref_pt = (uint64_t *)malloc(pt_b);
            for (uint32_t i = 0u; i < batch * 2u * S; i++) {
                slots[i] =
                    ((double)(int64_t)(rng_next(&rng) % 16001ull) - 8000.0) /
                    10000.0;
            }
            bm_hom_params pe = {0u, BM_HOM_FLAG_NTT_OUT};
            bm_hom_params pd = {0u, BM_HOM_FLAG_NTT_IN};
            REQUIRE(bm_cpu_hom_ckks_encode_f64(ctx, slots, ref_pt, batch, L,
                                               scale, &pe, NULL) == BM_OK,
                    "cpu ckks enc N=%u", N);
            REQUIRE(bm_cpu_hom_ckks_decode_f64(ctx, ref_pt, ref_dec, batch, L,
                                               scale, &pd, NULL) == BM_OK,
                    "cpu ckks dec N=%u", N);

            id<MTLBuffer> b_sl = make_shared_buf(dev, slots, sl_b);
            id<MTLBuffer> b_pt = make_shared_buf(dev, NULL, pt_b);
            id<MTLBuffer> b_out = make_shared_buf(dev, NULL, sl_b);
            for (int m = 0; m < 4; m++) {
                memset(b_pt.contents, 0xCC, pt_b);
                CHECK(bm_gpu_hom_ckks_encode_f64(eng[m], ctx, mk_buf(b_sl, 0),
                                                 mk_buf(b_pt, 0), batch, L,
                                                 scale, &pe, NULL) == BM_OK,
                      "hw ckks enc N=%u m=%d", N, m);
                memset(b_out.contents, 0xCC, sl_b);
                CHECK(bm_gpu_hom_ckks_decode_f64(eng[m], ctx, mk_buf(b_pt, 0),
                                                 mk_buf(b_out, 0), batch, L,
                                                 scale, &pd, NULL) == BM_OK,
                      "hw ckks dec N=%u m=%d", N, m);
                const double *got_s = (const double *)b_out.contents;
                double max_e = 0.0, max_ref = 0.0;
                for (uint32_t i = 0u; i < batch * 2u * S; i++) {
                    double e1 = fabs(got_s[i] - slots[i]);
                    double e2 = fabs(got_s[i] - ref_dec[i]);
                    if (e1 > max_e) max_e = e1;
                    if (e2 > max_ref) max_ref = e2;
                }
                CHECK(max_e < 1e-11 && max_ref < 1e-11,
                      "hw ckks N=%u m=%d err=%.3e vs_cpu=%.3e", N, m, max_e,
                      max_ref);
            }
            // GPU NONFINITE > RANGE priority check
            double *bad_s = (double *)b_sl.contents;
            bad_s[0] = 1e20;
            CHECK(bm_gpu_hom_ckks_encode_f64(eng[1], ctx, mk_buf(b_sl, 0),
                                             mk_buf(b_pt, 0), 1u, L, scale, &pe,
                                             NULL) == BM_ERR_RANGE,
                  "gpu ckks huge slot -> BM_ERR_RANGE N=%u", N);
            bad_s[5] = NAN;
            CHECK(bm_gpu_hom_ckks_encode_f64(eng[1], ctx, mk_buf(b_sl, 0),
                                             mk_buf(b_pt, 0), 1u, L, scale, &pe,
                                             NULL) == BM_ERR_NONFINITE,
                  "gpu ckks NONFINITE > RANGE N=%u", N);

            free(slots);
            free(ref_dec);
            free(ref_pt);
        }

        // 3b. Rescale, MulRelin & Rotate (batch=1 collab AND batch=4)
        const uint32_t batches[2] = {1u, 4u};
        for (int bi_idx = 0; bi_idx < 2; bi_idx++) {
            const uint32_t batch = batches[bi_idx];
            const size_t ct_b = (size_t)batch * 2u * L * N * sizeof(uint64_t);
            const size_t ct_res_b =
                (size_t)batch * 2u * (L - 1u) * N * sizeof(uint64_t);
            uint64_t *cta = (uint64_t *)malloc(ct_b);
            uint64_t *ctb = (uint64_t *)malloc(ct_b);
            uint64_t *ref_res = (uint64_t *)malloc(ct_res_b);
            uint64_t *ref_mul = (uint64_t *)malloc(ct_res_b);
            uint64_t *ref_rot = (uint64_t *)malloc(ct_b);
            uint64_t *pt_tmp = (uint64_t *)calloc((size_t)L * N, sizeof(uint64_t));
            for (uint32_t b = 0u; b < batch; b++) {
                REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt_tmp, L, 4000ull + b, 0,
                                            cta + (size_t)b * 2u * L * N) ==
                            BM_OK,
                        "hw enc cta");
                REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt_tmp, L, 5000ull + b, 0,
                                            ctb + (size_t)b * 2u * L * N) ==
                            BM_OK,
                        "hw enc ctb");
            }
            bm_hom_params rp = {0u, BM_HOM_FLAG_CENTERED};
            bm_hom_params mp = {0u, BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED};
            REQUIRE(bm_cpu_hom_rescale_u64(ctx, cta, ref_res, batch * 2u, L,
                                           &rp, NULL) == BM_OK,
                    "cpu rescale");
            REQUIRE(bm_cpu_hom_mul_relin_u64(ctx, cta, ctb, evk_rel, ref_mul,
                                             batch, L, &mp, NULL) == BM_OK,
                    "cpu mul_relin");
            REQUIRE(bm_cpu_hom_rotate_u64(ctx, cta, evk_rot, ref_rot, batch, L,
                                          g3, NULL, NULL) == BM_OK,
                    "cpu rotate");

            id<MTLBuffer> ba = make_shared_buf(dev, cta, ct_b);
            id<MTLBuffer> bb = make_shared_buf(dev, ctb, ct_b);
            id<MTLBuffer> ber = make_shared_buf(dev, evk_rel, evk_b);
            id<MTLBuffer> beg = make_shared_buf(dev, evk_rot, evk_b);
            id<MTLBuffer> bo = make_shared_buf(dev, NULL, ct_b);

            for (int m = 0; m < 4; m++) {
                memset(bo.contents, 0xCC, ct_res_b);
                CHECK(bm_gpu_hom_rescale_u64(eng[m], ctx, mk_buf(ba, 0),
                                             mk_buf(bo, 0), batch * 2u, L, &rp,
                                             NULL) == BM_OK,
                      "hw rescale N=%u B=%u m=%d", N, batch, m);
                CHECK(memcmp(bo.contents, ref_res, ct_res_b) == 0,
                      "hw rescale parity N=%u B=%u m=%d", N, batch, m);

                memset(bo.contents, 0xCC, ct_res_b);
                CHECK(bm_gpu_hom_mul_relin_u64(
                          eng[m], ctx, mk_buf(ba, 0), mk_buf(bb, 0),
                          mk_buf(ber, 0), mk_buf(bo, 0), batch, L, &mp, NULL) ==
                          BM_OK,
                      "hw mul_relin N=%u B=%u m=%d", N, batch, m);
                CHECK(memcmp(bo.contents, ref_mul, ct_res_b) == 0,
                      "hw mul_relin parity N=%u B=%u m=%d", N, batch, m);

                memset(bo.contents, 0xCC, ct_b);
                CHECK(bm_gpu_hom_rotate_u64(eng[m], ctx, mk_buf(ba, 0),
                                            mk_buf(beg, 0), mk_buf(bo, 0),
                                            batch, L, g3, NULL, NULL) == BM_OK,
                      "hw rotate N=%u B=%u m=%d", N, batch, m);
                CHECK(memcmp(bo.contents, ref_rot, ct_b) == 0,
                      "hw rotate parity N=%u B=%u m=%d", N, batch, m);
            }
            free(cta);
            free(ctb);
            free(ref_res);
            free(ref_mul);
            free(ref_rot);
            free(pt_tmp);
        }

        // 3c. EvalPoly (degrees 0,1,3,7,15,31 at N=256; deg 15 at N=4096)
        {
            double coeffs[32];
            for (uint32_t k = 0u; k < 32u; k++) {
                coeffs[k] = ((k & 1u) ? -0.25 : 0.25) / (double)(1u + k * k);
            }
            const uint32_t batch = (N == 256u) ? 2u : 1u;
            const size_t ct_b = (size_t)batch * 2u * L * N * sizeof(uint64_t);
            uint64_t *ct_in = (uint64_t *)malloc(ct_b);
            uint64_t *ref_ep = (uint64_t *)malloc(ct_b);
            double *slots = (double *)calloc((size_t)2u * S, sizeof(double));
            uint64_t *pt = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
            for (uint32_t j = 0u; j < S; j++) {
                slots[2u * j] = -0.8 + 1.6 * ((double)j / (double)(S - 1u));
            }
            bm_hom_params pe = {0u, BM_HOM_FLAG_NTT_OUT};
            REQUIRE(bm_cpu_hom_ckks_encode_f64(ctx, slots, pt, 1u, L, scale,
                                               &pe, NULL) == BM_OK,
                    "ep hw enc");
            for (uint32_t b = 0u; b < batch; b++) {
                REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt, L, 6000ull + b, 0,
                                            ct_in + (size_t)b * 2u * L * N) ==
                            BM_OK,
                        "ep hw rlwe");
            }
            id<MTLBuffer> bi = make_shared_buf(dev, ct_in, ct_b);
            id<MTLBuffer> ber = make_shared_buf(dev, evk_rel, evk_b);
            id<MTLBuffer> bo = make_shared_buf(dev, NULL, ct_b);

            const uint32_t degs256[] = {0u, 1u, 3u, 7u, 15u, 31u};
            const uint32_t degs4096[] = {15u};
            const uint32_t *dlist = (N == 256u) ? degs256 : degs4096;
            const size_t dcnt = (N == 256u) ? 6u : 1u;
            for (size_t di = 0; di < dcnt; di++) {
                const uint32_t deg = dlist[di];
                const uint32_t out_l = L - bm_hom_eval_poly_depth(deg);
                const size_t out_b =
                    (size_t)batch * 2u * out_l * N * sizeof(uint64_t);
                REQUIRE(bm_cpu_hom_eval_poly_u64(ctx, ct_in, evk_rel, coeffs,
                                                 deg, ref_ep, batch, L, scale,
                                                 NULL, NULL) == BM_OK,
                        "cpu ep deg=%u N=%u", deg, N);
                for (int m = 0; m < 4; m++) {
                    memset(bo.contents, 0xCC, out_b);
                    CHECK(bm_gpu_hom_eval_poly_u64(
                              eng[m], ctx, mk_buf(bi, 0), mk_buf(ber, 0),
                              coeffs, deg, mk_buf(bo, 0), batch, L, scale, NULL,
                              NULL) == BM_OK,
                          "hw ep N=%u deg=%u m=%d", N, deg, m);
                    CHECK(memcmp(bo.contents, ref_ep, out_b) == 0,
                          "hw ep exact parity N=%u deg=%u m=%d", N, deg, m);
                }
            }
            free(ct_in);
            free(ref_ep);
            free(slots);
            free(pt);
        }

        // 3d. BSGS MatVec (batch=1 collab AND batch=2)
        {
            const uint32_t d = (N == 256u) ? 16u : 20u;
            const uint32_t n1 = 4u;
            const uint32_t n2 = (d + n1 - 1u) / n1;
            const uint32_t batch = 2u;
            const size_t ct_b = (size_t)batch * 2u * L * N * sizeof(uint64_t);
            const size_t out_b =
                (size_t)batch * 2u * (L - 1u) * N * sizeof(uint64_t);
            const size_t diag_b = (size_t)d * L * N * sizeof(uint64_t);
            const size_t baby_b = (size_t)(n1 - 1u) * evk_b;
            const size_t giant_b = (size_t)(n2 - 1u) * evk_b;

            double *W = (double *)malloc((size_t)d * d * sizeof(double));
            double *slots = (double *)calloc((size_t)2u * S, sizeof(double));
            for (uint32_t r = 0u; r < d; r++) {
                double xv = ((double)(int64_t)(rng_next(&rng) % 1001ull) - 500.0) /
                            500.0;
                for (uint32_t k = r; k < S; k += d) slots[2u * k] = xv;
                for (uint32_t c = 0u; c < d; c++) {
                    W[(size_t)r * d + c] =
                        ((double)(int64_t)(rng_next(&rng) % 1001ull) - 500.0) /
                        (500.0 * sqrt((double)d));
                }
            }
            uint64_t *pt_x = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
            uint64_t *ct_x = (uint64_t *)malloc(ct_b);
            uint64_t *ref_y = (uint64_t *)malloc(out_b);
            uint64_t *pt_diags = (uint64_t *)malloc(diag_b);
            uint64_t *evk_baby = (uint64_t *)malloc(baby_b);
            uint64_t *evk_giant = (uint64_t *)malloc(giant_b);
            bm_hom_params pe = {0u, BM_HOM_FLAG_NTT_OUT};
            REQUIRE(bm_cpu_hom_ckks_encode_f64(ctx, slots, pt_x, 1u, L, scale,
                                               &pe, NULL) == BM_OK,
                    "hw bsgs enc x");
            for (uint32_t b = 0u; b < batch; b++) {
                REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt_x, L, 7000ull + b, 0,
                                            ct_x + (size_t)b * 2u * L * N) ==
                            BM_OK,
                        "hw bsgs rlwe");
            }
            build_bsgs_diags(ctx, W, d, n1, L, scale, pt_diags);
            const size_t evk_elems = evk_b / sizeof(uint64_t);
            for (uint32_t i = 1u; i < n1; i++) {
                REQUIRE(bm_hom_keygen_rot(
                            ctx, sk, bm_hom_galois_elt_for_step(N, (int32_t)i),
                            8000ull + i,
                            evk_baby + (size_t)(i - 1u) * evk_elems) == BM_OK,
                        "hw bsgs bk");
            }
            for (uint32_t j = 1u; j < n2; j++) {
                REQUIRE(bm_hom_keygen_rot(
                            ctx, sk,
                            bm_hom_galois_elt_for_step(N, (int32_t)(j * n1)),
                            9000ull + j,
                            evk_giant + (size_t)(j - 1u) * evk_elems) == BM_OK,
                        "hw bsgs gk");
            }

            id<MTLBuffer> bi = make_shared_buf(dev, ct_x, ct_b);
            id<MTLBuffer> bd = make_shared_buf(dev, pt_diags, diag_b);
            id<MTLBuffer> bb = make_shared_buf(dev, evk_baby, baby_b);
            id<MTLBuffer> bg = make_shared_buf(dev, evk_giant, giant_b);
            id<MTLBuffer> bo = make_shared_buf(dev, NULL, out_b);

            bm_hom_params bp = {0u, BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED};
            for (uint32_t tb = 1u; tb <= batch; tb++) {
                const size_t cur_out =
                    (size_t)tb * 2u * (L - 1u) * N * sizeof(uint64_t);
                REQUIRE(bm_cpu_hom_bsgs_matvec_u64(ctx, ct_x, pt_diags, evk_baby,
                                                   evk_giant, ref_y, tb, L, d,
                                                   n1, &bp, NULL) == BM_OK,
                        "cpu bsgs N=%u B=%u", N, tb);
                for (int m = 0; m < 4; m++) {
                    memset(bo.contents, 0xCC, cur_out);
                    CHECK(bm_gpu_hom_bsgs_matvec_u64(
                              eng[m], ctx, mk_buf(bi, 0), mk_buf(bd, 0),
                              mk_buf(bb, 0), mk_buf(bg, 0), mk_buf(bo, 0), tb,
                              L, d, n1, &bp, NULL) == BM_OK,
                          "hw bsgs N=%u B=%u m=%d", N, tb, m);
                    CHECK(memcmp(bo.contents, ref_y, cur_out) == 0,
                          "hw bsgs parity N=%u B=%u m=%d", N, tb, m);
                }
            }

            free(W);
            free(slots);
            free(pt_x);
            free(ct_x);
            free(ref_y);
            free(pt_diags);
            free(evk_baby);
            free(evk_giant);
        }

        free(sk);
        free(evk_rel);
        free(evk_rot);
        bm_hom_context_free(ctx);
    }

    for (int m = 0; m < 4; m++) bm_gpu_hom_free(eng[m]);
}

// ---------------------------------------------------------------------------
// HW Test 2: Strict MTLStorageModePrivate Matrix & 32-bit Wraparound Guard
// ---------------------------------------------------------------------------

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const uint32_t N = 64u, S = 32u, L = 4u, K = 2u, alpha = 2u;
    bm_hom_context *ctx = make_test_ctx(N, L, K, alpha, 51u);
    REQUIRE(ctx != NULL, "priv ctx");
    const uint32_t M = L + K;
    const uint32_t dnum = bm_hom_context_dnum(ctx);
    const size_t poly_b = (size_t)L * N * sizeof(uint64_t);
    const size_t ct_b = (size_t)2u * L * N * sizeof(uint64_t);
    const size_t evk_b = (size_t)dnum * 2u * M * N * sizeof(uint64_t);
    const size_t sl_b = (size_t)2u * S * sizeof(double);
    const double scale = (double)(1ull << 45);

    bm_gpu_hom *eng[4] = {NULL};
    const bm_hom_mode modes[4] = {BM_HOM_CPU, BM_HOM_GPU, BM_HOM_HETERO,
                                  BM_HOM_AUTO};
    for (int m = 0; m < 4; m++) {
        REQUIRE(bm_gpu_hom_create((__bridge void *)dev, (__bridge void *)q,
                                  modes[m], &eng[m], NULL, 0u) == BM_OK,
                "priv create m=%d", m);
    }

    uint64_t *sk = (uint64_t *)malloc((size_t)M * N * sizeof(uint64_t));
    uint64_t *evk_rel = (uint64_t *)malloc(evk_b);
    uint64_t *evk_rot = (uint64_t *)malloc(evk_b);
    uint64_t *pt = (uint64_t *)calloc((size_t)L * N, sizeof(uint64_t));
    uint64_t *ct = (uint64_t *)malloc(ct_b);
    double *sl = (double *)calloc((size_t)2u * S, sizeof(double));
    sl[0] = 0.25;
    sl[2] = -0.5;
    REQUIRE(bm_hom_keygen_secret(ctx, 1ull, sk) == BM_OK, "priv sk");
    REQUIRE(bm_hom_keygen_relin(ctx, sk, 2ull, evk_rel) == BM_OK, "priv rel");
    const uint32_t g1 = bm_hom_galois_elt_for_step(N, 1);
    const uint32_t g2 = bm_hom_galois_elt_for_step(N, 2);
    REQUIRE(bm_hom_keygen_rot(ctx, sk, g1, 3ull, evk_rot) == BM_OK,
            "priv rot");
    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt, L, 4ull, 0, ct) == BM_OK,
            "priv enc");

    // Shared + Private counterparts for every buffer role
    id<MTLBuffer> sh_in = make_shared_buf(dev, ct, ct_b);
    id<MTLBuffer> sh_in2 = make_shared_buf(dev, ct, ct_b);
    id<MTLBuffer> sh_evk = make_shared_buf(dev, evk_rel, evk_b);
    id<MTLBuffer> sh_rot = make_shared_buf(dev, evk_rot, evk_b);
    uint64_t *evk_g2 = (uint64_t *)malloc(evk_b);
    REQUIRE(bm_hom_keygen_rot(ctx, sk, g2, 5ull, evk_g2) == BM_OK, "g2");
    id<MTLBuffer> sh_g2 = make_shared_buf(dev, evk_g2, evk_b);
    id<MTLBuffer> sh_diag = make_shared_buf(dev, NULL, 4u * poly_b);
    memset(sh_diag.contents, 0, 4u * poly_b);
    id<MTLBuffer> sh_sl = make_shared_buf(dev, sl, sl_b);
    uint64_t *pt_enc = (uint64_t *)malloc(poly_b);
    REQUIRE(bm_cpu_hom_ckks_encode_f64(ctx, sl, pt_enc, 1u, L, scale, NULL,
                                       NULL) == BM_OK,
            "priv pt_enc");
    id<MTLBuffer> sh_pt = make_shared_buf(dev, pt_enc, poly_b);
    id<MTLBuffer> sh_out = make_shared_buf(dev, NULL, ct_b);

    id<MTLBuffer> pr_in = make_private_copy(dev, q, sh_in, ct_b);
    id<MTLBuffer> pr_in2 = make_private_copy(dev, q, sh_in2, ct_b);
    id<MTLBuffer> pr_evk = make_private_copy(dev, q, sh_evk, evk_b);
    id<MTLBuffer> pr_rot = make_private_copy(dev, q, sh_rot, evk_b);
    id<MTLBuffer> pr_g2 = make_private_copy(dev, q, sh_g2, evk_b);
    id<MTLBuffer> pr_diag = make_private_copy(dev, q, sh_diag, 4u * poly_b);
    id<MTLBuffer> pr_sl = make_private_copy(dev, q, sh_sl, sl_b);
    id<MTLBuffer> pr_pt = make_private_copy(dev, q, sh_pt, poly_b);
    id<MTLBuffer> pr_out = make_private_copy(dev, q, NULL, ct_b);

    const double cheb3[4] = {0.1, 0.2, 0.05, -0.02};

    for (int m = 0; m < 4; m++) {
        const bm_status want =
            (modes[m] == BM_HOM_CPU || modes[m] == BM_HOM_HETERO) ? BM_ERR_ARG
                                                                  : BM_OK;
        // 1. NTT: 2 slots
        for (int slot = 0; slot < 2; slot++) {
            CHECK(bm_gpu_hom_ntt_u64(
                      eng[m], ctx, mk_buf(slot == 0 ? pr_in : sh_in, 0),
                      mk_buf(slot == 1 ? pr_out : sh_out, 0), 1u, 0u, L, 0,
                      NULL, NULL) == want,
                  "priv ntt m=%d slot=%d", m, slot);
        }
        // 2. BConv: 2 slots
        for (int slot = 0; slot < 2; slot++) {
            CHECK(bm_gpu_hom_bconv_u64(
                      eng[m], ctx, mk_buf(slot == 0 ? pr_in : sh_in, 0),
                      mk_buf(slot == 1 ? pr_out : sh_out, 0), 1u, 0u, L, L, K,
                      NULL, NULL) == want,
                  "priv bconv m=%d slot=%d", m, slot);
        }
        // 3. Rescale: 2 slots
        for (int slot = 0; slot < 2; slot++) {
            CHECK(bm_gpu_hom_rescale_u64(
                      eng[m], ctx, mk_buf(slot == 0 ? pr_in : sh_in, 0),
                      mk_buf(slot == 1 ? pr_out : sh_out, 0), 1u, L, NULL,
                      NULL) == want,
                  "priv rescale m=%d slot=%d", m, slot);
        }
        // 4. MulRelin: 4 slots
        for (int slot = 0; slot < 4; slot++) {
            CHECK(bm_gpu_hom_mul_relin_u64(
                      eng[m], ctx, mk_buf(slot == 0 ? pr_in : sh_in, 0),
                      mk_buf(slot == 1 ? pr_in2 : sh_in2, 0),
                      mk_buf(slot == 2 ? pr_evk : sh_evk, 0),
                      mk_buf(slot == 3 ? pr_out : sh_out, 0), 1u, L, NULL,
                      NULL) == want,
                  "priv mul_relin m=%d slot=%d", m, slot);
        }
        // 5. Rotate: 3 slots
        for (int slot = 0; slot < 3; slot++) {
            CHECK(bm_gpu_hom_rotate_u64(
                      eng[m], ctx, mk_buf(slot == 0 ? pr_in : sh_in, 0),
                      mk_buf(slot == 1 ? pr_rot : sh_rot, 0),
                      mk_buf(slot == 2 ? pr_out : sh_out, 0), 1u, L, g1, NULL,
                      NULL) == want,
                  "priv rotate m=%d slot=%d", m, slot);
        }
        // 6. CKKS Encode: 2 slots
        for (int slot = 0; slot < 2; slot++) {
            CHECK(bm_gpu_hom_ckks_encode_f64(
                      eng[m], ctx, mk_buf(slot == 0 ? pr_sl : sh_sl, 0),
                      mk_buf(slot == 1 ? pr_out : sh_out, 0), 1u, L, scale,
                      NULL, NULL) == want,
                  "priv ckks_enc m=%d slot=%d", m, slot);
        }
        // 7. CKKS Decode: 2 slots
        for (int slot = 0; slot < 2; slot++) {
            CHECK(bm_gpu_hom_ckks_decode_f64(
                      eng[m], ctx, mk_buf(slot == 0 ? pr_pt : sh_pt, 0),
                      mk_buf(slot == 1 ? pr_out : sh_out, 0), 1u, L, scale,
                      NULL, NULL) == want,
                  "priv ckks_dec m=%d slot=%d", m, slot);
        }
        // 8. EvalPoly: 3 slots
        for (int slot = 0; slot < 3; slot++) {
            CHECK(bm_gpu_hom_eval_poly_u64(
                      eng[m], ctx, mk_buf(slot == 0 ? pr_in : sh_in, 0),
                      mk_buf(slot == 1 ? pr_evk : sh_evk, 0), cheb3, 3u,
                      mk_buf(slot == 2 ? pr_out : sh_out, 0), 1u, L, scale,
                      NULL, NULL) == want,
                  "priv eval_poly m=%d slot=%d", m, slot);
        }
        // 9. BSGS MatVec: 5 slots (d=4, n1=2, n2=2 -> both baby and giant active!)
        for (int slot = 0; slot < 5; slot++) {
            CHECK(bm_gpu_hom_bsgs_matvec_u64(
                      eng[m], ctx, mk_buf(slot == 0 ? pr_in : sh_in, 0),
                      mk_buf(slot == 1 ? pr_diag : sh_diag, 0),
                      mk_buf(slot == 2 ? pr_rot : sh_rot, 0),
                      mk_buf(slot == 3 ? pr_g2 : sh_g2, 0),
                      mk_buf(slot == 4 ? pr_out : sh_out, 0), 1u, L, 4u, 2u,
                      NULL, NULL) == want,
                  "priv bsgs m=%d slot=%d", m, slot);
        }
    }

    // Verify private-output GPU result matches CPU bit-for-bit after blit!
    uint64_t *ref_ntt = (uint64_t *)malloc(poly_b);
    REQUIRE(bm_cpu_hom_ntt_u64(ctx, ct, ref_ntt, 1u, 0u, L, 0, NULL, NULL) ==
                BM_OK,
            "priv ref ntt");
    REQUIRE(bm_gpu_hom_ntt_u64(eng[1], ctx, mk_buf(pr_in, 0), mk_buf(pr_out, 0),
                               1u, 0u, L, 0, NULL, NULL) == BM_OK,
            "priv gpu ntt");
    copy_from_private(q, pr_out, sh_out, poly_b);
    CHECK(memcmp(sh_out.contents, ref_ntt, poly_b) == 0,
          "private-buffer GPU output exact match");

    // Undersized buffer & 32-bit offset wraparound guard checks
    id<MTLBuffer> tiny = make_shared_buf(dev, NULL, 128u);
    CHECK(bm_gpu_hom_ntt_u64(eng[1], ctx, mk_buf(tiny, 0), mk_buf(sh_out, 0),
                             1u, 0u, L, 0, NULL, NULL) == BM_ERR_ARG,
          "undersized buffer rejected");
    CHECK(bm_gpu_hom_ntt_u64(eng[1], ctx, mk_buf(sh_in, 2u), mk_buf(sh_out, 0),
                             1u, 0u, L, 0, NULL, NULL) == BM_ERR_ARG,
          "2-byte misaligned offset rejected");
    CHECK(bm_gpu_hom_ntt_u64(eng[1], ctx, mk_buf(sh_in, (size_t)UINT32_MAX - 4u),
                             mk_buf(sh_out, 0), 1u, 0u, L, 0, NULL, NULL) ==
              BM_ERR_ARG,
          "32-bit wraparound offset rejected");

    free(pt_enc);
    free(ref_ntt);
    free(sk);
    free(evk_rel);
    free(evk_rot);
    free(evk_g2);
    free(pt);
    free(ct);
    free(sl);
    for (int m = 0; m < 4; m++) bm_gpu_hom_free(eng[m]);
    bm_hom_context_free(ctx);
}

// ---------------------------------------------------------------------------
// HW Test 3: Extreme HETERO Splits (0.01/0.5/0.99), off4=4u & 66-Call Recal
// ---------------------------------------------------------------------------

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    uint64_t rng = 0x5151525253535454ull;
    const uint32_t N = 256u, S = 128u, L = 6u, K = 2u, alpha = 2u;
    bm_hom_context *ctx = make_test_ctx(N, L, K, alpha, 51u);
    REQUIRE(ctx != NULL, "split ctx");
    const uint32_t M = L + K;
    const uint32_t dnum = bm_hom_context_dnum(ctx);
    const size_t evk_b = (size_t)dnum * 2u * M * N * sizeof(uint64_t);
    const uint32_t batch = 8u;
    const size_t poly_b = (size_t)batch * L * N * sizeof(uint64_t);
    const size_t bconv_out_b = (size_t)batch * K * N * sizeof(uint64_t);
    const size_t ct_b = (size_t)batch * 2u * L * N * sizeof(uint64_t);
    const size_t sl_b = (size_t)batch * 2u * S * sizeof(double);
    const double scale = (double)(1ull << 48);

    bm_gpu_hom *het = NULL;
    REQUIRE(bm_gpu_hom_create((__bridge void *)dev, (__bridge void *)q,
                              BM_HOM_HETERO, &het, NULL, 0u) == BM_OK,
            "create het");

    uint64_t *sk = (uint64_t *)malloc((size_t)M * N * sizeof(uint64_t));
    uint64_t *evk_rel = (uint64_t *)malloc(evk_b);
    uint64_t *evk_rot = (uint64_t *)malloc(evk_b);
    uint64_t *in_poly = (uint64_t *)malloc(poly_b);
    uint64_t *ct_a = (uint64_t *)malloc(ct_b);
    uint64_t *ct_rhs = (uint64_t *)malloc(ct_b);
    double *sl = (double *)malloc(sl_b);
    REQUIRE(bm_hom_keygen_secret(ctx, 111ull, sk) == BM_OK, "s sk");
    REQUIRE(bm_hom_keygen_relin(ctx, sk, 222ull, evk_rel) == BM_OK, "s rel");
    const uint32_t g1 = bm_hom_galois_elt_for_step(N, 1);
    REQUIRE(bm_hom_keygen_rot(ctx, sk, g1, 333ull, evk_rot) == BM_OK,
            "s rot");

    for (uint32_t b = 0u; b < batch; b++) {
        for (uint32_t j = 0u; j < L; j++) {
            uint64_t qj = bm_hom_context_prime(ctx, j);
            for (uint32_t i = 0u; i < N; i++) {
                in_poly[((size_t)b * L + j) * N + i] = rng_next(&rng) % qj;
            }
        }
        for (uint32_t i = 0u; i < 2u * S; i++) {
            sl[(size_t)b * 2u * S + i] =
                ((double)(int64_t)(rng_next(&rng) % 2001ull) - 1000.0) / 2000.0;
        }
        uint64_t *pt = in_poly + (size_t)b * L * N;
        REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt, L, 400ull + b, 0,
                                    ct_a + (size_t)b * 2u * L * N) == BM_OK,
                "s enc a");
        REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt, L, 500ull + b, 0,
                                    ct_rhs + (size_t)b * 2u * L * N) == BM_OK,
                "s enc b");
    }

    // Golden CPU references
    uint64_t *ref_ntt = (uint64_t *)malloc(poly_b);
    uint64_t *ref_bc = (uint64_t *)malloc(bconv_out_b);
    uint64_t *ref_mul = (uint64_t *)malloc(ct_b);
    uint64_t *ref_rot = (uint64_t *)malloc(ct_b);
    bm_hom_params pc = {0u, BM_HOM_FLAG_CENTERED};
    REQUIRE(bm_cpu_hom_ntt_u64(ctx, in_poly, ref_ntt, batch, 0u, L, 0, NULL,
                               NULL) == BM_OK,
            "ref ntt");
    REQUIRE(bm_cpu_hom_bconv_u64(ctx, in_poly, ref_bc, batch, 0u, L, L, K, &pc,
                                 NULL) == BM_OK,
            "ref bc");
    REQUIRE(bm_cpu_hom_mul_relin_u64(ctx, ct_a, ct_rhs, evk_rel, ref_mul, batch,
                                     L, NULL, NULL) == BM_OK,
            "ref mul");
    REQUIRE(bm_cpu_hom_rotate_u64(ctx, ct_a, evk_rot, ref_rot, batch, L, g1,
                                  NULL, NULL) == BM_OK,
            "ref rot");

    id<MTLBuffer> bi = make_shared_buf(dev, in_poly, poly_b);
    id<MTLBuffer> ba = make_shared_buf(dev, ct_a, ct_b);
    id<MTLBuffer> bb = make_shared_buf(dev, ct_rhs, ct_b);
    id<MTLBuffer> ber = make_shared_buf(dev, evk_rel, evk_b);
    id<MTLBuffer> beg = make_shared_buf(dev, evk_rot, evk_b);
    id<MTLBuffer> bsl = make_shared_buf(dev, sl, sl_b);
    id<MTLBuffer> bo = make_shared_buf(dev, NULL, ct_b + 64u);

    // 3a. Extreme forced splits: 0.01f, 0.50f, 0.99f
    const float fracs[3] = {0.01f, 0.50f, 0.99f};
    for (int fi = 0; fi < 3; fi++) {
        CHECK(bm_gpu_hom_set_split(het, fracs[fi]) == BM_OK,
              "set split frac %.2f", fracs[fi]);
        memset(bo.contents, 0xCC, poly_b);
        CHECK(bm_gpu_hom_ntt_u64(het, ctx, mk_buf(bi, 0), mk_buf(bo, 0), batch,
                                 0u, L, 0, NULL, NULL) == BM_OK,
              "split ntt f=%.2f", fracs[fi]);
        CHECK(memcmp(bo.contents, ref_ntt, poly_b) == 0,
              "split ntt parity f=%.2f", fracs[fi]);

        memset(bo.contents, 0xCC, bconv_out_b);
        CHECK(bm_gpu_hom_bconv_u64(het, ctx, mk_buf(bi, 0), mk_buf(bo, 0),
                                   batch, 0u, L, L, K, &pc, NULL) == BM_OK,
              "split bconv f=%.2f", fracs[fi]);
        CHECK(memcmp(bo.contents, ref_bc, bconv_out_b) == 0,
              "split bconv parity f=%.2f", fracs[fi]);

        // Both batch == 1 collaborative digit split AND batch == 8 batch split!
        memset(bo.contents, 0xCC, ct_b);
        CHECK(bm_gpu_hom_mul_relin_u64(het, ctx, mk_buf(ba, 0), mk_buf(bb, 0),
                                       mk_buf(ber, 0), mk_buf(bo, 0), 1u, L,
                                       NULL, NULL) == BM_OK,
              "split mul B=1 f=%.2f", fracs[fi]);
        CHECK(memcmp(bo.contents, ref_mul, (size_t)2u * L * N * 8u) == 0,
              "split mul B=1 parity f=%.2f", fracs[fi]);

        memset(bo.contents, 0xCC, ct_b);
        CHECK(bm_gpu_hom_mul_relin_u64(het, ctx, mk_buf(ba, 0), mk_buf(bb, 0),
                                       mk_buf(ber, 0), mk_buf(bo, 0), batch, L,
                                       NULL, NULL) == BM_OK,
              "split mul B=8 f=%.2f", fracs[fi]);
        CHECK(memcmp(bo.contents, ref_mul, ct_b) == 0,
              "split mul B=8 parity f=%.2f", fracs[fi]);

        memset(bo.contents, 0xCC, ct_b);
        CHECK(bm_gpu_hom_rotate_u64(het, ctx, mk_buf(ba, 0), mk_buf(beg, 0),
                                    mk_buf(bo, 0), 1u, L, g1, NULL, NULL) ==
                  BM_OK,
              "split rot B=1 f=%.2f", fracs[fi]);
        CHECK(memcmp(bo.contents, ref_rot, (size_t)2u * L * N * 8u) == 0,
              "split rot B=1 parity f=%.2f", fracs[fi]);

        memset(bo.contents, 0xCC, ct_b);
        CHECK(bm_gpu_hom_rotate_u64(het, ctx, mk_buf(ba, 0), mk_buf(beg, 0),
                                    mk_buf(bo, 0), batch, L, g1, NULL, NULL) ==
                  BM_OK,
              "split rot B=8 f=%.2f", fracs[fi]);
        CHECK(memcmp(bo.contents, ref_rot, ct_b) == 0,
              "split rot B=8 parity f=%.2f", fracs[fi]);
    }
    // Check invalid split_frac rejection
    CHECK(bm_gpu_hom_set_split(het, -0.1f) == BM_ERR_RANGE,
          "negative split_frac rejected");
    CHECK(bm_gpu_hom_set_split(het, 1.0f) == BM_ERR_RANGE,
          "split_frac=1.0 rejected");
    CHECK(bm_gpu_hom_set_split(het, NAN) == BM_ERR_RANGE,
          "NaN split_frac rejected");
    CHECK(bm_gpu_hom_set_split(het, 0.0f) == BM_OK,
          "reset adaptive split_frac=0");

    // 3b. off4 = 4u synchronous misaligned offset check (UBSan-safe!)
    {
        id<MTLBuffer> bi4 = make_shared_buf(dev, NULL, poly_b + 64u);
        id<MTLBuffer> bo4 = make_shared_buf(dev, NULL, poly_b + 64u);
        memset(bo4.contents, 0xA5, poly_b + 64u);
        memcpy((uint8_t *)bi4.contents + 4u, in_poly, poly_b);
        CHECK(bm_gpu_hom_ntt_u64(het, ctx, mk_buf(bi4, 4u), mk_buf(bo4, 4u),
                                 batch, 0u, L, 0, NULL, NULL) == BM_OK,
              "sync off4=4u ntt");
        CHECK(memcmp((const uint8_t *)bo4.contents + 4u, ref_ntt, poly_b) == 0,
              "sync off4=4u ntt parity");
        for (size_t k = 0u; k < 4u; k++) {
            CHECK(((const uint8_t *)bo4.contents)[k] == 0xA5u,
                  "sync off4 lead canary");
        }
        for (size_t k = 4u + poly_b; k < 64u + poly_b; k++) {
            CHECK(((const uint8_t *)bo4.contents)[k] == 0xA5u,
                  "sync off4 tail canary");
        }
    }

    // 3c. 66-call adaptive HETERO periodic recalibration across calibration
    //     (1..8), steady state (9..64), and recalibration (65..66)!
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_hom_ntt_u64(het, ctx, mk_buf(bi, 0), mk_buf(bo, 0), batch,
                                 0u, L, 0, NULL, NULL) == BM_OK,
              "recal ntt call=%d", call);
        if (call == 0 || call == 8 || call == 64 || call == 65) {
            CHECK(memcmp(bo.contents, ref_ntt, poly_b) == 0,
                  "recal ntt parity call=%d", call);
        }
        CHECK(bm_gpu_hom_mul_relin_u64(het, ctx, mk_buf(ba, 0), mk_buf(bb, 0),
                                       mk_buf(ber, 0), mk_buf(bo, 0), 1u, L,
                                       NULL, NULL) == BM_OK,
              "recal collab mul call=%d", call);
        if (call == 0 || call == 8 || call == 64 || call == 65) {
            CHECK(memcmp(bo.contents, ref_mul, (size_t)2u * L * N * 8u) == 0,
                  "recal collab mul parity call=%d", call);
        }
    }
    // Tiny N=64 batch=2 66-call loop to exercise frac <= 0.0 CPU fallback tick!
    {
        bm_hom_context *tiny_ctx = make_test_ctx(64u, 2u, 0u, 0u, 51u);
        REQUIRE(tiny_ctx != NULL, "tiny recal ctx");
        const size_t tb = (size_t)2u * 2u * 64u * sizeof(uint64_t);
        uint64_t *ti = (uint64_t *)calloc(1u, tb);
        uint64_t *tr = (uint64_t *)calloc(1u, tb);
        ti[0] = 7ull;
        ti[1] = 13ull;
        REQUIRE(bm_cpu_hom_ntt_u64(tiny_ctx, ti, tr, 2u, 0u, 2u, 0, NULL,
                                   NULL) == BM_OK,
                "tiny ref");
        id<MTLBuffer> bti = make_shared_buf(dev, ti, tb);
        id<MTLBuffer> bto = make_shared_buf(dev, NULL, tb);
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_hom_ntt_u64(het, tiny_ctx, mk_buf(bti, 0),
                                     mk_buf(bto, 0), 2u, 0u, 2u, 0, NULL,
                                     NULL) == BM_OK,
                  "tiny recal call=%d", call);
        }
        CHECK(memcmp(bto.contents, tr, tb) == 0, "tiny recal parity");
        free(ti);
        free(tr);
        bm_hom_context_free(tiny_ctx);
    }

    // Exercise CKKS encode/decode with HETERO too
    id<MTLBuffer> b_pt = make_shared_buf(dev, NULL, poly_b);
    id<MTLBuffer> b_sl_out = make_shared_buf(dev, NULL, sl_b);
    CHECK(bm_gpu_hom_ckks_encode_f64(het, ctx, mk_buf(bsl, 0), mk_buf(b_pt, 0),
                                     batch, L, scale, NULL, NULL) == BM_OK,
          "het ckks enc");
    CHECK(bm_gpu_hom_ckks_decode_f64(het, ctx, mk_buf(b_pt, 0),
                                     mk_buf(b_sl_out, 0), batch, L, scale, NULL,
                                     NULL) == BM_OK,
          "het ckks dec");
    const double *so = (const double *)b_sl_out.contents;
    double err = 0.0;
    for (uint32_t i = 0u; i < batch * 2u * S; i++) {
        double d = fabs(so[i] - sl[i]);
        if (d > err) err = d;
    }
    CHECK(err < 1e-11, "het ckks err=%.3e", err);

    free(sk);
    free(evk_rel);
    free(evk_rot);
    free(in_poly);
    free(ct_a);
    free(ct_rhs);
    free(sl);
    free(ref_ntt);
    free(ref_bc);
    free(ref_mul);
    free(ref_rot);
    bm_gpu_hom_free(het);
    bm_hom_context_free(ctx);
}

// ---------------------------------------------------------------------------
// HW Test 4: Single-CB Composable Chaining of ALL 9 _encode APIs at off4=4u
//            with 0xA5 Guard Canaries on Every Output and Summary Buffer
// ---------------------------------------------------------------------------

static int check_canary(id<MTLBuffer> buf, size_t off, size_t payload_bytes)
{
    const uint8_t *p = (const uint8_t *)buf.contents;
    const size_t total = buf.length;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    for (size_t i = off + payload_bytes; i < total; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    return 1;
}

static id<MTLBuffer> make_canary_buf(id<MTLDevice> dev, size_t off,
                                     size_t payload_bytes)
{
    size_t len = off + payload_bytes + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:len
                                       options:MTLResourceStorageModeShared];
    if (b != nil) memset(b.contents, 0xA5, len);
    return b;
}

static void test_hw_single_cb_chain(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const uint32_t N = 256u, S = 128u, L = 6u, K = 2u, alpha = 2u;
    const size_t off4 = 4u;
    const size_t sum_b = (size_t)BM_HOM_SUMMARY_WORDS * sizeof(uint32_t);
    bm_hom_context *ctx = make_test_ctx(N, L, K, alpha, 51u);
    REQUIRE(ctx != NULL, "chain ctx");
    bm_gpu_hom *gpu = NULL;
    REQUIRE(bm_gpu_hom_create((__bridge void *)dev, (__bridge void *)q,
                              BM_HOM_GPU, &gpu, NULL, 0u) == BM_OK,
            "chain gpu");

    const uint32_t M = L + K;
    const uint32_t dnum = bm_hom_context_dnum(ctx);
    const size_t evk_b = (size_t)dnum * 2u * M * N * sizeof(uint64_t);
    const size_t poly_b = (size_t)L * N * sizeof(uint64_t);
    const size_t p_b = (size_t)K * N * sizeof(uint64_t);
    const size_t res_b = (size_t)(L - 1u) * N * sizeof(uint64_t);
    const size_t ct_b = (size_t)2u * L * N * sizeof(uint64_t);
    const size_t ep_out_l = L - bm_hom_eval_poly_depth(3u);
    const size_t ep_out_b = (size_t)2u * ep_out_l * N * sizeof(uint64_t);
    const size_t sl_b = (size_t)2u * S * sizeof(double);
    const double scale = (double)(1ull << 50);

    uint64_t *sk = (uint64_t *)malloc((size_t)M * N * sizeof(uint64_t));
    uint64_t *evk_rel = (uint64_t *)malloc(evk_b);
    uint64_t *evk_g1 = (uint64_t *)malloc(evk_b);
    uint64_t *evk_g2 = (uint64_t *)malloc(evk_b);
    REQUIRE(bm_hom_keygen_secret(ctx, 17ull, sk) == BM_OK, "ch sk");
    REQUIRE(bm_hom_keygen_relin(ctx, sk, 18ull, evk_rel) == BM_OK, "ch rel");
    const uint32_t g1 = bm_hom_galois_elt_for_step(N, 1);
    const uint32_t g2 = bm_hom_galois_elt_for_step(N, 2);
    REQUIRE(bm_hom_keygen_rot(ctx, sk, g1, 19ull, evk_g1) == BM_OK, "ch g1");
    REQUIRE(bm_hom_keygen_rot(ctx, sk, g2, 20ull, evk_g2) == BM_OK, "ch g2");

    double *sl = (double *)calloc((size_t)2u * S, sizeof(double));
    for (uint32_t j = 0u; j < S; j++) {
        sl[2u * j] = -0.6 + 1.2 * ((double)j / (double)(S - 1u));
        sl[2u * j + 1u] = 0.1 * sin(0.1 * (double)j);
    }
    uint64_t *pt_ntt = (uint64_t *)malloc(poly_b);
    bm_hom_params pe = {0u, BM_HOM_FLAG_NTT_OUT};
    REQUIRE(bm_cpu_hom_ckks_encode_f64(ctx, sl, pt_ntt, 1u, L, scale, &pe,
                                       NULL) == BM_OK,
            "ch pt");
    uint64_t *ct1 = (uint64_t *)malloc(ct_b);
    uint64_t *ct2 = (uint64_t *)malloc(ct_b);
    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt_ntt, L, 21ull, 0, ct1) == BM_OK,
            "ch ct1");
    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt_ntt, L, 22ull, 0, ct2) == BM_OK,
            "ch ct2");
    uint64_t *diags = (uint64_t *)calloc(4u, poly_b);
    for (uint32_t lm = 0u; lm < L; lm++) {
        for (uint32_t c = 0u; c < N; c++) {
            diags[(1u * L + lm) * N + c] = 1ull; // shift by 1
        }
    }
    const double cheb3[4] = {0.2, 0.3, -0.1, 0.05};

    // Prepare ALL input buffers at off4 = 4u!
    id<MTLBuffer> b_sl = make_canary_buf(dev, off4, sl_b);
    memcpy((uint8_t *)b_sl.contents + off4, sl, sl_b);
    id<MTLBuffer> b_ct1 = make_canary_buf(dev, off4, ct_b);
    memcpy((uint8_t *)b_ct1.contents + off4, ct1, ct_b);
    id<MTLBuffer> b_ct2 = make_canary_buf(dev, off4, ct_b);
    memcpy((uint8_t *)b_ct2.contents + off4, ct2, ct_b);
    id<MTLBuffer> b_rel = make_canary_buf(dev, off4, evk_b);
    memcpy((uint8_t *)b_rel.contents + off4, evk_rel, evk_b);
    id<MTLBuffer> b_g1 = make_canary_buf(dev, off4, evk_b);
    memcpy((uint8_t *)b_g1.contents + off4, evk_g1, evk_b);
    id<MTLBuffer> b_g2 = make_canary_buf(dev, off4, evk_b);
    memcpy((uint8_t *)b_g2.contents + off4, evk_g2, evk_b);
    id<MTLBuffer> b_diag = make_canary_buf(dev, off4, 4u * poly_b);
    memcpy((uint8_t *)b_diag.contents + off4, diags, 4u * poly_b);

    // Output + summary buffers (ALL at off4 = 4u with 0xA5 canaries!)
    id<MTLBuffer> o_enc = make_canary_buf(dev, off4, poly_b);
    id<MTLBuffer> o_ntt = make_canary_buf(dev, off4, poly_b);
    id<MTLBuffer> o_bc = make_canary_buf(dev, off4, p_b);
    id<MTLBuffer> o_res = make_canary_buf(dev, off4, res_b);
    id<MTLBuffer> o_mul = make_canary_buf(dev, off4, ct_b);
    id<MTLBuffer> o_rot = make_canary_buf(dev, off4, ct_b);
    id<MTLBuffer> o_ep = make_canary_buf(dev, off4, ep_out_b);
    id<MTLBuffer> o_bsgs = make_canary_buf(dev, off4, ct_b);
    id<MTLBuffer> o_dec = make_canary_buf(dev, off4, sl_b);
    id<MTLBuffer> sums[9];
    for (int i = 0; i < 9; i++) sums[i] = make_canary_buf(dev, off4, sum_b);

    // Encode ALL 9 operations into ONE SINGLE MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    void *cb_ptr = (__bridge void *)cb;
    // 1. CKKS Encode (coeff) -> o_enc
    REQUIRE(bm_gpu_hom_ckks_encode_f64_encode(
                gpu, cb_ptr, ctx, mk_buf(b_sl, off4), mk_buf(o_enc, off4), 1u,
                L, scale, 0u, mk_buf(sums[0], off4)) == BM_OK,
            "enc 0 ckks_encode");
    // 2. NTT (chained from o_enc!) -> o_ntt
    REQUIRE(bm_gpu_hom_ntt_u64_encode(gpu, cb_ptr, ctx, mk_buf(o_enc, off4),
                                      mk_buf(o_ntt, off4), 1u, 0u, L, 0,
                                      mk_buf(sums[1], off4)) == BM_OK,
            "enc 1 ntt");
    // 3. FastBConv (chained from o_enc coeff!) -> o_bc
    REQUIRE(bm_gpu_hom_bconv_u64_encode(
                gpu, cb_ptr, ctx, mk_buf(o_enc, off4), mk_buf(o_bc, off4), 1u,
                0u, L, L, K, BM_HOM_FLAG_CENTERED, mk_buf(sums[2], off4)) ==
                BM_OK,
            "enc 2 bconv");
    // 4. Rescale (chained from o_ntt!) -> o_res
    REQUIRE(bm_gpu_hom_rescale_u64_encode(
                gpu, cb_ptr, ctx, mk_buf(o_ntt, off4), mk_buf(o_res, off4), 1u,
                L, BM_HOM_FLAG_CENTERED, mk_buf(sums[3], off4)) == BM_OK,
            "enc 3 rescale");
    // 5. MulRelin -> o_mul
    REQUIRE(bm_gpu_hom_mul_relin_u64_encode(
                gpu, cb_ptr, ctx, mk_buf(b_ct1, off4), mk_buf(b_ct2, off4),
                mk_buf(b_rel, off4), mk_buf(o_mul, off4), 1u, L, 0u,
                mk_buf(sums[4], off4)) == BM_OK,
            "enc 4 mul_relin");
    // 6. Rotate (chained from o_mul!) -> o_rot
    REQUIRE(bm_gpu_hom_rotate_u64_encode(
                gpu, cb_ptr, ctx, mk_buf(o_mul, off4), mk_buf(b_g1, off4),
                mk_buf(o_rot, off4), 1u, L, g1, mk_buf(sums[5], off4)) == BM_OK,
            "enc 5 rotate");
    // 7. EvalPoly (deg 3) -> o_ep
    REQUIRE(bm_gpu_hom_eval_poly_u64_encode(
                gpu, cb_ptr, ctx, mk_buf(b_ct1, off4), mk_buf(b_rel, off4),
                cheb3, 3u, mk_buf(o_ep, off4), 1u, L, scale,
                mk_buf(sums[6], off4)) == BM_OK,
            "enc 6 eval_poly");
    // 8. BSGS MatVec (chained from o_mul! shift=1 so must equal o_rot bit-for-bit!)
    REQUIRE(bm_gpu_hom_bsgs_matvec_u64_encode(
                gpu, cb_ptr, ctx, mk_buf(o_mul, off4), mk_buf(b_diag, off4),
                mk_buf(b_g1, off4), mk_buf(b_g2, off4), mk_buf(o_bsgs, off4),
                1u, L, 4u, 2u, 0u, mk_buf(sums[7], off4)) == BM_OK,
            "enc 7 bsgs");
    // 9. CKKS Decode (chained from o_ntt!) -> o_dec
    REQUIRE(bm_gpu_hom_ckks_decode_f64_encode(
                gpu, cb_ptr, ctx, mk_buf(o_ntt, off4), mk_buf(o_dec, off4), 1u,
                L, scale, BM_HOM_FLAG_NTT_IN, mk_buf(sums[8], off4)) == BM_OK,
            "enc 8 ckks_decode");

    [cb commit];
    [cb waitUntilCompleted];
    REQUIRE(cb.status == MTLCommandBufferStatusCompleted, "single-CB completed");

    // Verify ALL 0xA5 canaries on every output and summary buffer!
    CHECK(check_canary(o_enc, off4, poly_b), "canary o_enc");
    CHECK(check_canary(o_ntt, off4, poly_b), "canary o_ntt");
    CHECK(check_canary(o_bc, off4, p_b), "canary o_bc");
    CHECK(check_canary(o_res, off4, res_b), "canary o_res");
    CHECK(check_canary(o_mul, off4, ct_b), "canary o_mul");
    CHECK(check_canary(o_rot, off4, ct_b), "canary o_rot");
    CHECK(check_canary(o_ep, off4, ep_out_b), "canary o_ep");
    CHECK(check_canary(o_bsgs, off4, ct_b), "canary o_bsgs");
    CHECK(check_canary(o_dec, off4, sl_b), "canary o_dec");
    const uint32_t want_lvl[9] = {L, L, K, L - 1u, L, L, (uint32_t)ep_out_l,
                                  L, L};
    for (int i = 0; i < 9; i++) {
        CHECK(check_canary(sums[i], off4, sum_b), "canary sum %d", i);
        uint32_t sw[8];
        memcpy(sw, (const uint8_t *)sums[i].contents + off4, sum_b);
        CHECK(sw[0] == 1u, "sum[%d] items==1 (got %u)", i, sw[0]);
        CHECK(sw[1] == want_lvl[i], "sum[%d] out_level==%u (got %u)", i,
              want_lvl[i], sw[1]);
        CHECK(sw[2] == 0u, "sum[%d] status==0 (got %u)", i, sw[2]);
    }

    // Verify chained outputs match standalone CPU references!
    uint64_t *ref_mul = (uint64_t *)malloc(ct_b);
    uint64_t *ref_rot = (uint64_t *)malloc(ct_b);
    uint64_t *ref_ep = (uint64_t *)malloc(ep_out_b);
    REQUIRE(bm_cpu_hom_mul_relin_u64(ctx, ct1, ct2, evk_rel, ref_mul, 1u, L,
                                     NULL, NULL) == BM_OK,
            "ch ref mul");
    REQUIRE(bm_cpu_hom_rotate_u64(ctx, ref_mul, evk_g1, ref_rot, 1u, L, g1,
                                  NULL, NULL) == BM_OK,
            "ch ref rot");
    REQUIRE(bm_cpu_hom_eval_poly_u64(ctx, ct1, evk_rel, cheb3, 3u, ref_ep, 1u,
                                     L, scale, NULL, NULL) == BM_OK,
            "ch ref ep");

    CHECK(memcmp((const uint8_t *)o_mul.contents + off4, ref_mul, ct_b) == 0,
          "chain mul_relin exact match");
    CHECK(memcmp((const uint8_t *)o_rot.contents + off4, ref_rot, ct_b) == 0,
          "chain rotate exact match");
    CHECK(memcmp((const uint8_t *)o_bsgs.contents + off4, ref_rot, ct_b) == 0,
          "chain bsgs == rotate exact match");
    CHECK(memcmp((const uint8_t *)o_ep.contents + off4, ref_ep, ep_out_b) == 0,
          "chain eval_poly exact match");

    double *got_dec = (double *)malloc(sl_b);
    memcpy(got_dec, (const uint8_t *)o_dec.contents + off4, sl_b);
    double max_err = 0.0;
    for (uint32_t j = 0u; j < 2u * S; j++) {
        double d = fabs(got_dec[j] - sl[j]);
        if (d > max_err) max_err = d;
    }
    CHECK(max_err < 1e-11, "chain ckks encode->ntt->decode err=%.3e", max_err);

    free(got_dec);
    free(ref_mul);
    free(ref_rot);
    free(ref_ep);
    free(sk);
    free(evk_rel);
    free(evk_g1);
    free(evk_g2);
    free(sl);
    free(pt_ntt);
    free(ct1);
    free(ct2);
    free(diags);
    bm_gpu_hom_free(gpu);
    bm_hom_context_free(ctx);
}

// ---------------------------------------------------------------------------
// HW Test 5: 4-Caller Shared-Handle GPU & HETERO TSan Concurrency Stress
// ---------------------------------------------------------------------------

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_hom *eng;
    const bm_hom_context *ctx;
    id<MTLBuffer> ba;
    id<MTLBuffer> bb;
    id<MTLBuffer> ber;
    id<MTLBuffer> beg;
    const uint64_t *ref_mul;
    const uint64_t *ref_rot;
    uint32_t level;
    uint32_t g;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_worker(void *v)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)v;
        const uint32_t N = bm_hom_context_ring_dim(a->ctx);
        const size_t ct_b = (size_t)2u * a->level * N * sizeof(uint64_t);
        id<MTLBuffer> o1 = make_shared_buf(a->dev, NULL, ct_b);
        id<MTLBuffer> o2 = make_shared_buf(a->dev, NULL, ct_b);
        for (int it = 0; it < 3; it++) {
            if (bm_gpu_hom_mul_relin_u64(a->eng, a->ctx, mk_buf(a->ba, 0),
                                         mk_buf(a->bb, 0), mk_buf(a->ber, 0),
                                         mk_buf(o1, 0), 1u, a->level, NULL,
                                         NULL) != BM_OK ||
                memcmp(o1.contents, a->ref_mul, ct_b) != 0) {
                a->fails++;
            }
            // Concurrent _encode on thread-private MTLCommandBuffer!
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_hom_rotate_u64_encode(
                    a->eng, (__bridge void *)cb, a->ctx, mk_buf(a->ba, 0),
                    mk_buf(a->beg, 0), mk_buf(o2, 0), 1u, a->level, a->g,
                    (bm_hom_buf){NULL, 0u}) != BM_OK) {
                a->fails++;
            } else {
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted ||
                    memcmp(o2.contents, a->ref_rot, ct_b) != 0) {
                    a->fails++;
                }
            }
        }
    }
    return NULL;
}

static void test_hw_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const uint32_t N = 256u, L = 4u, K = 2u;
    bm_hom_context *ctx = make_test_ctx(N, L, K, 2u, 52u);
    REQUIRE(ctx != NULL, "hw tsan ctx");
    const uint32_t M = L + K;
    const uint32_t dnum = bm_hom_context_dnum(ctx);
    const size_t ct_b = (size_t)2u * L * N * sizeof(uint64_t);
    const size_t evk_b = (size_t)dnum * 2u * M * N * sizeof(uint64_t);
    uint64_t *sk = (uint64_t *)malloc((size_t)M * N * sizeof(uint64_t));
    uint64_t *evk_rel = (uint64_t *)malloc(evk_b);
    uint64_t *evk_rot = (uint64_t *)malloc(evk_b);
    uint64_t *pt = (uint64_t *)calloc((size_t)L * N, sizeof(uint64_t));
    uint64_t *cta = (uint64_t *)malloc(ct_b);
    uint64_t *ctb = (uint64_t *)malloc(ct_b);
    uint64_t *ref_mul = (uint64_t *)malloc(ct_b);
    uint64_t *ref_rot = (uint64_t *)malloc(ct_b);
    REQUIRE(bm_hom_keygen_secret(ctx, 91ull, sk) == BM_OK, "hts sk");
    REQUIRE(bm_hom_keygen_relin(ctx, sk, 92ull, evk_rel) == BM_OK, "hts rel");
    const uint32_t g = bm_hom_galois_elt_for_step(N, 5);
    REQUIRE(bm_hom_keygen_rot(ctx, sk, g, 93ull, evk_rot) == BM_OK,
            "hts rot");
    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt, L, 94ull, 0, cta) == BM_OK,
            "hts a");
    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt, L, 95ull, 0, ctb) == BM_OK,
            "hts b");
    REQUIRE(bm_cpu_hom_mul_relin_u64(ctx, cta, ctb, evk_rel, ref_mul, 1u, L,
                                     NULL, NULL) == BM_OK,
            "hts rmul");
    REQUIRE(bm_cpu_hom_rotate_u64(ctx, cta, evk_rot, ref_rot, 1u, L, g, NULL,
                                  NULL) == BM_OK,
            "hts rrot");

    id<MTLBuffer> ba = make_shared_buf(dev, cta, ct_b);
    id<MTLBuffer> bb = make_shared_buf(dev, ctb, ct_b);
    id<MTLBuffer> ber = make_shared_buf(dev, evk_rel, evk_b);
    id<MTLBuffer> beg = make_shared_buf(dev, evk_rot, evk_b);

    const bm_hom_mode tmodes[2] = {BM_HOM_GPU, BM_HOM_HETERO};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_hom *eng = NULL;
        REQUIRE(bm_gpu_hom_create((__bridge void *)dev, (__bridge void *)q,
                                  tmodes[mi], &eng, NULL, 0u) == BM_OK,
                "hts create mi=%d", mi);
        pthread_t th[4];
        hw_tsan_arg args[4];
        for (int i = 0; i < 4; i++) {
            args[i] = (hw_tsan_arg){dev,     q,       eng, ctx, ba, bb, ber,
                                    beg,     ref_mul, ref_rot, L, g, 0};
            pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
        }
        for (int i = 0; i < 4; i++) {
            pthread_join(th[i], NULL);
            CHECK(args[i].fails == 0, "hw tsan mi=%d th=%d fails=%d", mi, i,
                  args[i].fails);
        }
        bm_gpu_hom_free(eng);
    }

    free(sk);
    free(evk_rel);
    free(evk_rot);
    free(pt);
    free(cta);
    free(ctb);
    free(ref_mul);
    free(ref_rot);
    bm_hom_context_free(ctx);
}

static void test_cpu_hardening(void)
{
    const uint32_t N = 64u, L = 6u, K = 2u;
    bm_hom_context *ctx = make_test_ctx(N, L, K, 2u, 48u);
    REQUIRE(ctx != NULL, "hardening ctx");
    const uint32_t M = L + K;
    const uint32_t dnum = bm_hom_context_dnum(ctx);
    const size_t sk_w = (size_t)M * N;
    const size_t ct_w = (size_t)2u * L * N;
    const size_t evk_w = (size_t)dnum * 2u * M * N;

    uint64_t *sk = (uint64_t *)malloc(sk_w * sizeof(uint64_t));
    uint64_t *sk_unred = (uint64_t *)malloc(sk_w * sizeof(uint64_t));
    uint64_t *evk_rel = (uint64_t *)malloc(evk_w * sizeof(uint64_t));
    uint64_t *evk_rel_u = (uint64_t *)malloc(evk_w * sizeof(uint64_t));
    uint64_t *evk_rot = (uint64_t *)malloc(evk_w * sizeof(uint64_t));
    uint64_t *evk_rot_u = (uint64_t *)malloc(evk_w * sizeof(uint64_t));
    uint64_t *pt = (uint64_t *)calloc((size_t)L * N, sizeof(uint64_t));
    uint64_t *cta = (uint64_t *)malloc(ct_w * sizeof(uint64_t));
    uint64_t *cta_u = (uint64_t *)malloc(ct_w * sizeof(uint64_t));
    uint64_t *ctb = (uint64_t *)malloc(ct_w * sizeof(uint64_t));
    uint64_t *out1 = (uint64_t *)malloc(ct_w * sizeof(uint64_t));
    uint64_t *out2 = (uint64_t *)malloc(ct_w * sizeof(uint64_t));
    uint64_t *dec1 = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
    uint64_t *dec2 = (uint64_t *)malloc((size_t)L * N * sizeof(uint64_t));
    REQUIRE(sk && sk_unred && evk_rel && evk_rel_u && evk_rot && evk_rot_u &&
                pt && cta && cta_u && ctb && out1 && out2 && dec1 && dec2,
            "hardening alloc");

    REQUIRE(bm_hom_keygen_secret(ctx, 501ull, sk) == BM_OK, "h sk");
    for (uint32_t m = 0u; m < M; m++) {
        const uint64_t q = bm_hom_context_prime(ctx, m);
        for (uint32_t i = 0u; i < N; i++) {
            sk_unred[(size_t)m * N + i] = sk[(size_t)m * N + i] + 3ull * q;
        }
    }
    const uint32_t g = bm_hom_galois_elt_for_step(N, 3);
    REQUIRE(bm_hom_keygen_relin(ctx, sk, 502ull, evk_rel) == BM_OK, "h rel");
    REQUIRE(bm_hom_keygen_relin(ctx, sk_unred, 502ull, evk_rel_u) == BM_OK,
            "h rel u");
    CHECK(memcmp(evk_rel, evk_rel_u, evk_w * sizeof(uint64_t)) == 0,
          "unreduced sk keygen_relin bit-exact");
    REQUIRE(bm_hom_keygen_rot(ctx, sk, g, 503ull, evk_rot) == BM_OK, "h rot");
    REQUIRE(bm_hom_keygen_rot(ctx, sk_unred, g, 503ull, evk_rot_u) == BM_OK,
            "h rot u");
    CHECK(memcmp(evk_rot, evk_rot_u, evk_w * sizeof(uint64_t)) == 0,
          "unreduced sk keygen_rot bit-exact");

    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt, L, 504ull, 0, cta) == BM_OK,
            "h enc");
    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk_unred, pt, L, 504ull, 0, cta_u) == BM_OK,
            "h enc u");
    CHECK(memcmp(cta, cta_u, ct_w * sizeof(uint64_t)) == 0,
          "unreduced sk encrypt bit-exact");
    REQUIRE(bm_hom_decrypt_rlwe(ctx, sk, cta, L, dec1) == BM_OK, "h dec");
    REQUIRE(bm_hom_decrypt_rlwe(ctx, sk_unred, cta, L, dec2) == BM_OK,
            "h dec u");
    CHECK(memcmp(dec1, dec2, (size_t)L * N * sizeof(uint64_t)) == 0,
          "unreduced sk decrypt bit-exact");

    // Unreduced evk (+5*q) must match reduced evk bit-for-bit on CPU
    for (uint32_t d = 0u; d < 2u * dnum; d++) {
        for (uint32_t m = 0u; m < M; m++) {
            const uint64_t q = bm_hom_context_prime(ctx, m);
            for (uint32_t i = 0u; i < N; i++) {
                const size_t idx = ((size_t)d * M + m) * N + i;
                evk_rel_u[idx] = evk_rel[idx] + 5ull * q;
                evk_rot_u[idx] = evk_rot[idx] + 5ull * q;
            }
        }
    }
    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt, L, 505ull, 0, ctb) == BM_OK,
            "h enc b");
    REQUIRE(bm_cpu_hom_mul_relin_u64(ctx, cta, ctb, evk_rel, out1, 1u, L, NULL,
                                     NULL) == BM_OK,
            "h mul ref");
    REQUIRE(bm_cpu_hom_mul_relin_u64(ctx, cta, ctb, evk_rel_u, out2, 1u, L,
                                     NULL, NULL) == BM_OK,
            "h mul unred");
    CHECK(memcmp(out1, out2, ct_w * sizeof(uint64_t)) == 0,
          "cpu mul_relin unreduced evk bit-exact");
    REQUIRE(bm_cpu_hom_rotate_u64(ctx, cta, evk_rot, out1, 1u, L, g, NULL,
                                  NULL) == BM_OK,
            "h rot ref");
    REQUIRE(bm_cpu_hom_rotate_u64(ctx, cta, evk_rot_u, out2, 1u, L, g, NULL,
                                  NULL) == BM_OK,
            "h rot unred");
    CHECK(memcmp(out1, out2, ct_w * sizeof(uint64_t)) == 0,
          "cpu rotate unreduced evk bit-exact");

    // eval_poly extreme scale / coefficient overflow guards + NONFINITE > RANGE
    const double c_ok[5] = {0.5, 0.25, -0.1, 0.05, 0.02};
    const double c_huge[5] = {1e250, 0.0, 0.0, 0.0, 0.0};
    const double c_nan[5] = {0.5, NAN, 0.0, 0.0, 0.0};
    CHECK(bm_cpu_hom_eval_poly_u64(ctx, cta, evk_rel, c_ok, 4u, out1, 1u, L,
                                   1e200, NULL, NULL) == BM_ERR_RANGE,
          "cpu eval_poly huge in_scale -> RANGE");
    CHECK(bm_cpu_hom_eval_poly_u64(ctx, cta, evk_rel, c_ok, 4u, out1, 1u, L,
                                   1e-100, NULL, NULL) == BM_ERR_RANGE,
          "cpu eval_poly tiny in_scale -> RANGE");
    CHECK(bm_cpu_hom_eval_poly_u64(ctx, cta, evk_rel, c_huge, 4u, out1, 1u, L,
                                   1e100, NULL, NULL) == BM_ERR_RANGE,
          "cpu eval_poly huge coeff*scale -> RANGE");
    CHECK(bm_cpu_hom_eval_poly_u64(ctx, cta, evk_rel, c_nan, 4u, out1, 1u, L,
                                   1e200, NULL, NULL) == BM_ERR_NONFINITE,
          "cpu eval_poly NONFINITE > RANGE");

    // Subnormal CKKS decode scale on zero plaintext must not produce 0 * INF = NaN
    double *slots = (double *)malloc((size_t)N * sizeof(double));
    REQUIRE(slots != NULL, "h slots");
    CHECK(bm_cpu_hom_ckks_decode_f64(ctx, pt, slots, 1u, 1u, 1e-320, NULL,
                                     NULL) == BM_OK,
          "cpu ckks_decode subnormal scale zero pt -> OK");
    int all_zero = 1;
    for (uint32_t i = 0u; i < N; i++) {
        if (slots[i] != 0.0) all_zero = 0;
    }
    CHECK(all_zero, "cpu ckks_decode subnormal scale zero pt == 0.0");

    // Exact 2^61 boundary vs 2^61 + 1024 (> 2^61)
    for (uint32_t j = 0u; j < (N >> 1); j++) {
        slots[2u * j] = 2305843009213693952.0; // exact 2^61
        slots[2u * j + 1u] = 0.0;
    }
    CHECK(bm_cpu_hom_ckks_encode_f64(ctx, slots, dec1, 1u, 2u, 1.0, NULL,
                                     NULL) == BM_OK,
          "cpu ckks_encode exact 2^61 -> OK");
    for (uint32_t j = 0u; j < (N >> 1); j++) {
        slots[2u * j] = 2305843009213693952.0 + 1024.0;
    }
    CHECK(bm_cpu_hom_ckks_encode_f64(ctx, slots, dec1, 1u, 2u, 1.0, NULL,
                                     NULL) == BM_ERR_RANGE,
          "cpu ckks_encode 2^61+1024 -> RANGE");

    free(slots);
    free(sk);
    free(sk_unred);
    free(evk_rel);
    free(evk_rel_u);
    free(evk_rot);
    free(evk_rot_u);
    free(pt);
    free(cta);
    free(cta_u);
    free(ctb);
    free(out1);
    free(out2);
    free(dec1);
    free(dec2);
    bm_hom_context_free(ctx);
}

static void test_hw_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const uint32_t N = 64u, L = 6u, K = 2u;
    bm_hom_context *ctx = make_test_ctx(N, L, K, 2u, 48u);
    REQUIRE(ctx != NULL, "hw hardening ctx");
    const uint32_t M = L + K;
    const uint32_t dnum = bm_hom_context_dnum(ctx);
    const size_t ct_w = (size_t)2u * L * N;
    const size_t ct_b = ct_w * sizeof(uint64_t);
    const size_t evk_w = (size_t)dnum * 2u * M * N;
    const size_t evk_b = evk_w * sizeof(uint64_t);

    uint64_t *sk = (uint64_t *)malloc((size_t)M * N * sizeof(uint64_t));
    uint64_t *evk_rel = (uint64_t *)malloc(evk_b);
    uint64_t *evk_rot = (uint64_t *)malloc(evk_b);
    uint64_t *pt = (uint64_t *)calloc((size_t)L * N, sizeof(uint64_t));
    uint64_t *cta = (uint64_t *)malloc(ct_b);
    uint64_t *ctb = (uint64_t *)malloc(ct_b);
    uint64_t *ref_mul = (uint64_t *)malloc(ct_b);
    uint64_t *ref_rot = (uint64_t *)malloc(ct_b);
    REQUIRE(sk && evk_rel && evk_rot && pt && cta && ctb && ref_mul && ref_rot,
            "hw h alloc");

    const uint32_t g = bm_hom_galois_elt_for_step(N, 3);
    REQUIRE(bm_hom_keygen_secret(ctx, 601ull, sk) == BM_OK, "hw h sk");
    REQUIRE(bm_hom_keygen_relin(ctx, sk, 602ull, evk_rel) == BM_OK, "hw h rel");
    REQUIRE(bm_hom_keygen_rot(ctx, sk, g, 603ull, evk_rot) == BM_OK, "hw h rot");
    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt, L, 604ull, 0, cta) == BM_OK,
            "hw h cta");
    REQUIRE(bm_hom_encrypt_rlwe(ctx, sk, pt, L, 605ull, 0, ctb) == BM_OK,
            "hw h ctb");
    // Unreduced evk (+5*q)
    for (uint32_t d = 0u; d < 2u * dnum; d++) {
        for (uint32_t m = 0u; m < M; m++) {
            const uint64_t qm = bm_hom_context_prime(ctx, m);
            for (uint32_t i = 0u; i < N; i++) {
                const size_t idx = ((size_t)d * M + m) * N + i;
                evk_rel[idx] += 5ull * qm;
                evk_rot[idx] += 5ull * qm;
            }
        }
    }
    REQUIRE(bm_cpu_hom_mul_relin_u64(ctx, cta, ctb, evk_rel, ref_mul, 1u, L,
                                     NULL, NULL) == BM_OK,
            "hw h cpu mul");
    REQUIRE(bm_cpu_hom_rotate_u64(ctx, cta, evk_rot, ref_rot, 1u, L, g, NULL,
                                  NULL) == BM_OK,
            "hw h cpu rot");

    bm_gpu_hom *eng_g = NULL, *eng_h = NULL;
    REQUIRE(bm_gpu_hom_create((__bridge void *)dev, (__bridge void *)q,
                              BM_HOM_GPU, &eng_g, NULL, 0u) == BM_OK,
            "hw h eng g");
    REQUIRE(bm_gpu_hom_create((__bridge void *)dev, (__bridge void *)q,
                              BM_HOM_HETERO, &eng_h, NULL, 0u) == BM_OK,
            "hw h eng h");

    id<MTLBuffer> ba = make_shared_buf(dev, cta, ct_b);
    id<MTLBuffer> bb = make_shared_buf(dev, ctb, ct_b);
    id<MTLBuffer> ber = make_shared_buf(dev, evk_rel, evk_b);
    id<MTLBuffer> beg = make_shared_buf(dev, evk_rot, evk_b);
    id<MTLBuffer> bo = [dev newBufferWithLength:ct_b
                                        options:MTLResourceStorageModeShared];

    CHECK(bm_gpu_hom_mul_relin_u64(eng_g, ctx, mk_buf(ba, 0), mk_buf(bb, 0),
                                   mk_buf(ber, 0), mk_buf(bo, 0), 1u, L, NULL,
                                   NULL) == BM_OK,
          "gpu mul unred evk");
    CHECK(memcmp(bo.contents, ref_mul, ct_b) == 0,
          "gpu == cpu mul unred evk");
    CHECK(bm_gpu_hom_mul_relin_u64(eng_h, ctx, mk_buf(ba, 0), mk_buf(bb, 0),
                                   mk_buf(ber, 0), mk_buf(bo, 0), 1u, L, NULL,
                                   NULL) == BM_OK,
          "hetero mul unred evk");
    CHECK(memcmp(bo.contents, ref_mul, ct_b) == 0,
          "hetero == cpu mul unred evk");
    CHECK(bm_gpu_hom_rotate_u64(eng_g, ctx, mk_buf(ba, 0), mk_buf(beg, 0),
                                mk_buf(bo, 0), 1u, L, g, NULL, NULL) == BM_OK,
          "gpu rot unred evk");
    CHECK(memcmp(bo.contents, ref_rot, ct_b) == 0,
          "gpu == cpu rot unred evk");

    // BSGS _encode summary overlapping evk_baby / evk_giant -> BM_ERR_ARG
    const uint32_t diag_cnt = 4u, n1 = 2u;
    id<MTLBuffer> bdiag = [dev newBufferWithLength:(size_t)diag_cnt * L * N * 8u
                                           options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_hom_bsgs_matvec_u64_encode(
              eng_g, (__bridge void *)cb, ctx, mk_buf(ba, 0), mk_buf(bdiag, 0),
              mk_buf(ber, 0), mk_buf(beg, 0), mk_buf(bo, 0), 1u, L, diag_cnt,
              n1, 0u, mk_buf(ber, 0)) == BM_ERR_ARG,
          "bsgs_encode summary overlaps evk_baby -> ARG");
    CHECK(bm_gpu_hom_bsgs_matvec_u64_encode(
              eng_g, (__bridge void *)cb, ctx, mk_buf(ba, 0), mk_buf(bdiag, 0),
              mk_buf(ber, 0), mk_buf(beg, 0), mk_buf(bo, 0), 1u, L, diag_cnt,
              n1, 0u, mk_buf(beg, 0)) == BM_ERR_ARG,
          "bsgs_encode summary overlaps evk_giant -> ARG");

    // eval_poly extreme scale / coeff guards on GPU sync & _encode
    const double c_ok[5] = {0.5, 0.25, -0.1, 0.05, 0.02};
    const double c_huge[5] = {1e250, 0.0, 0.0, 0.0, 0.0};
    const double c_nan[5] = {0.5, NAN, 0.0, 0.0, 0.0};
    CHECK(bm_gpu_hom_eval_poly_u64(eng_g, ctx, mk_buf(ba, 0), mk_buf(ber, 0),
                                   c_ok, 4u, mk_buf(bo, 0), 1u, L, 1e200, NULL,
                                   NULL) == BM_ERR_RANGE,
          "gpu eval_poly huge in_scale -> RANGE");
    CHECK(bm_gpu_hom_eval_poly_u64(eng_g, ctx, mk_buf(ba, 0), mk_buf(ber, 0),
                                   c_ok, 4u, mk_buf(bo, 0), 1u, L, 1e-100, NULL,
                                   NULL) == BM_ERR_RANGE,
          "gpu eval_poly tiny in_scale -> RANGE");
    CHECK(bm_gpu_hom_eval_poly_u64(eng_g, ctx, mk_buf(ba, 0), mk_buf(ber, 0),
                                   c_huge, 4u, mk_buf(bo, 0), 1u, L, 1e100,
                                   NULL, NULL) == BM_ERR_RANGE,
          "gpu eval_poly huge coeff*scale -> RANGE");
    CHECK(bm_gpu_hom_eval_poly_u64(eng_g, ctx, mk_buf(ba, 0), mk_buf(ber, 0),
                                   c_nan, 4u, mk_buf(bo, 0), 1u, L, 1e200, NULL,
                                   NULL) == BM_ERR_NONFINITE,
          "gpu eval_poly NONFINITE > RANGE");
    CHECK(bm_gpu_hom_eval_poly_u64_encode(
              eng_g, (__bridge void *)cb, ctx, mk_buf(ba, 0), mk_buf(ber, 0),
              c_ok, 4u, mk_buf(bo, 0), 1u, L, 1e200,
              (bm_hom_buf){NULL, 0u}) == BM_ERR_RANGE,
          "gpu eval_poly_encode huge in_scale -> RANGE");

    // CKKS extreme scales (1e40, 1e-35, subnormal 1e-320) & 2^61 boundary on GPU
    const double test_scales[2] = {1e40, 1e-35};
    const double slot_mags[2] = {1e-30, 1e45};
    id<MTLBuffer> bsl = [dev newBufferWithLength:(size_t)N * sizeof(double)
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bpt = [dev newBufferWithLength:(size_t)2u * N * sizeof(uint64_t)
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bdec = [dev newBufferWithLength:(size_t)N * sizeof(double)
                                          options:MTLResourceStorageModeShared];
    uint64_t *cpu_pt = (uint64_t *)malloc((size_t)2u * N * sizeof(uint64_t));
    double *cpu_dec = (double *)malloc((size_t)N * sizeof(double));
    REQUIRE(cpu_pt && cpu_dec, "hw h ckks alloc");

    for (int si = 0; si < 2; si++) {
        double *sp = (double *)bsl.contents;
        for (uint32_t j = 0u; j < (N >> 1); j++) {
            sp[2u * j] = slot_mags[si] * (0.25 + 0.03 * (double)(j % 7u));
            sp[2u * j + 1u] = slot_mags[si] * (-0.15 + 0.02 * (double)(j % 5u));
        }
        REQUIRE(bm_cpu_hom_ckks_encode_f64(ctx, sp, cpu_pt, 1u, 2u,
                                           test_scales[si], NULL, NULL) == BM_OK,
                "hw h cpu ckks enc si=%d", si);
        REQUIRE(bm_gpu_hom_ckks_encode_f64(eng_g, ctx, mk_buf(bsl, 0),
                                           mk_buf(bpt, 0), 1u, 2u,
                                           test_scales[si], NULL, NULL) == BM_OK,
                "hw h gpu ckks enc si=%d", si);
        CHECK(memcmp(bpt.contents, cpu_pt, (size_t)2u * N * sizeof(uint64_t)) ==
                  0,
              "gpu == cpu ckks_encode extreme scale si=%d", si);
        REQUIRE(bm_cpu_hom_ckks_decode_f64(ctx, cpu_pt, cpu_dec, 1u, 2u,
                                           test_scales[si], NULL, NULL) == BM_OK,
                "hw h cpu ckks dec si=%d", si);
        REQUIRE(bm_gpu_hom_ckks_decode_f64(eng_g, ctx, mk_buf(bpt, 0),
                                           mk_buf(bdec, 0), 1u, 2u,
                                           test_scales[si], NULL, NULL) == BM_OK,
                "hw h gpu ckks dec si=%d", si);
        const double *gd = (const double *)bdec.contents;
        double max_rel = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            const double rel =
                fabs(gd[i] - cpu_dec[i]) / (fabs(cpu_dec[i]) + slot_mags[si]);
            if (rel > max_rel) max_rel = rel;
        }
        CHECK(max_rel < 1e-11, "gpu == cpu ckks_decode extreme scale si=%d rel=%.3e",
              si, max_rel);
    }

    // Subnormal scale 1e-320 on zero plaintext -> OK with 0.0 slots on GPU
    memset(bpt.contents, 0, (size_t)2u * N * sizeof(uint64_t));
    CHECK(bm_gpu_hom_ckks_decode_f64(eng_g, ctx, mk_buf(bpt, 0), mk_buf(bdec, 0),
                                     1u, 1u, 1e-320, NULL, NULL) == BM_OK,
          "gpu ckks_decode subnormal scale zero pt -> OK");
    {
        const double *gd = (const double *)bdec.contents;
        int all_z = 1;
        for (uint32_t i = 0u; i < N; i++) {
            if (gd[i] != 0.0) all_z = 0;
        }
        CHECK(all_z, "gpu ckks_decode subnormal scale zero pt == 0.0");
    }

    // Exact 2^61 boundary vs 2^61 + 1024 on GPU
    {
        double *sp = (double *)bsl.contents;
        for (uint32_t j = 0u; j < (N >> 1); j++) {
            sp[2u * j] = 2305843009213693952.0;
            sp[2u * j + 1u] = 0.0;
        }
        CHECK(bm_gpu_hom_ckks_encode_f64(eng_g, ctx, mk_buf(bsl, 0),
                                         mk_buf(bpt, 0), 1u, 2u, 1.0, NULL,
                                         NULL) == BM_OK,
              "gpu ckks_encode exact 2^61 -> OK");
        for (uint32_t j = 0u; j < (N >> 1); j++) {
            sp[2u * j] = 2305843009213693952.0 + 1024.0;
        }
        CHECK(bm_gpu_hom_ckks_encode_f64(eng_g, ctx, mk_buf(bsl, 0),
                                         mk_buf(bpt, 0), 1u, 2u, 1.0, NULL,
                                         NULL) == BM_ERR_RANGE,
              "gpu ckks_encode 2^61+1024 -> RANGE");
    }

    free(cpu_pt);
    free(cpu_dec);
    bm_gpu_hom_free(eng_g);
    bm_gpu_hom_free(eng_h);
    free(sk);
    free(evk_rel);
    free(evk_rot);
    free(pt);
    free(cta);
    free(ctb);
    free(ref_mul);
    free(ref_rot);
    bm_hom_context_free(ctx);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "No Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q == nil) {
                fprintf(stderr, "Failed to create MTLCommandQueue\n");
                return 1;
            }
            test_hw_parity(dev, q);
            test_hw_private_matrix(dev, q);
            test_hw_hetero_splits_and_recal(dev, q);
            test_hw_single_cb_chain(dev, q);
            test_hw_concurrency(dev, q);
            test_hw_hardening(dev, q);
            if (g_fails != 0) {
                fprintf(stderr, "test_hom hw: %d failures\n", g_fails);
                return 1;
            }
            printf("test_hom hw: PASS\n");
            return 0;
        }

        test_validation();
        test_cpu_ntt();
        test_cpu_bconv();
        test_cpu_rescale();
        test_cpu_ckks_and_rlwe();
        test_cpu_eval_poly();
        test_cpu_bsgs();
        test_cpu_concurrency();
        test_cpu_hardening();
        if (g_fails != 0) {
            fprintf(stderr, "test_hom: %d failures\n", g_fails);
            return 1;
        }
        printf("test_hom: PASS\n");
        return 0;
    }
}
