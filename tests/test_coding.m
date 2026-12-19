// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/coding.h>

static int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static uint32_t rng_below(uint64_t *s, uint32_t n)
{
    return (uint32_t)(rng_next(s) % n);
}

static void fill_rand(uint8_t *p, size_t n, uint64_t *s)
{
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        const uint64_t v = rng_next(s);
        memcpy(p + i, &v, 8u);
    }
    if (i < n) {
        const uint64_t v = rng_next(s);
        memcpy(p + i, &v, n - i);
    }
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n > 0u ? n : 1u);
    if (p == NULL) {
        fprintf(stderr, "test_coding: out of memory (%zu bytes)\n", n);
        exit(2);
    }
    return p;
}

static void *xcalloc(size_t n)
{
    void *p = calloc(n > 0u ? n : 1u, 1u);
    if (p == NULL) {
        fprintf(stderr, "test_coding: out of memory (%zu bytes)\n", n);
        exit(2);
    }
    return p;
}

// Distinct random indices in [0, total), in random order.
static void pick_distinct(uint32_t total, uint32_t count, uint32_t *out,
                          uint64_t *s)
{
    uint8_t *used = (uint8_t *)xcalloc(total);
    uint32_t c = 0u;
    while (c < count) {
        const uint32_t e = rng_below(s, total);
        if (used[e]) continue;
        used[e] = 1u;
        out[c++] = e;
    }
    free(used);
}

// ---------------------------------------------------------------------------
// Reference arithmetic from first principles: shift-and-add products, inverse
// by search, logarithms from a generator found by order counting, and Cantor
// coordinates as XOR sums of the library's basis (checked separately).
// ---------------------------------------------------------------------------

static uint8_t g_r8[256][256];
static uint8_t g_r8_inv[256];
static uint16_t g_r16_exp[2u * 65535u];
static uint16_t g_r16_log[65536];
static uint16_t g_r16_basis[16];
static uint16_t g_r16_to[65536];
static uint16_t g_r16_from[65536];
static int g_r16_basis_ok = 0;

static uint8_t r8_mul_slow(uint8_t a, uint8_t b)
{
    uint8_t r = 0u;
    while (b != 0u) {
        if (b & 1u) r ^= a;
        b >>= 1;
        a = (uint8_t)((a << 1) ^ ((a & 0x80u) ? 0x1Du : 0u));
    }
    return r;
}

static uint16_t r16_pmul_slow(uint16_t a, uint32_t b)
{
    uint32_t r = 0u, x = a;
    while (b != 0u) {
        if (b & 1u) r ^= x;
        b >>= 1;
        x <<= 1;
        if (x & 0x10000u) x ^= 0x1100Bu;
    }
    return (uint16_t)r;
}

static inline uint8_t r8(uint8_t a, uint8_t b) { return g_r8[a][b]; }

static inline uint16_t r16_pmul(uint16_t a, uint16_t b)
{
    if (a == 0u || b == 0u) return 0u;
    return g_r16_exp[(uint32_t)g_r16_log[a] + g_r16_log[b]];
}

static inline uint16_t r16_cmul(uint16_t a, uint16_t b)
{
    return g_r16_from[r16_pmul(g_r16_to[a], g_r16_to[b])];
}

static uint16_t r16_cinv(uint16_t a)
{
    if (a == 0u) return 0u;
    const uint16_t p = g_r16_to[a];
    return g_r16_from[g_r16_exp[(65535u - g_r16_log[p]) % 65535u]];
}

static void ref_init(void)
{
    for (uint32_t a = 0u; a < 256u; a++) {
        for (uint32_t b = 0u; b < 256u; b++) {
            g_r8[a][b] = r8_mul_slow((uint8_t)a, (uint8_t)b);
        }
    }
    g_r8_inv[0] = 0u;
    for (uint32_t a = 1u; a < 256u; a++) {
        for (uint32_t b = 1u; b < 256u; b++) {
            if (g_r8[a][b] == 1u) {
                g_r8_inv[a] = (uint8_t)b;
                break;
            }
        }
    }
    uint32_t gen = 0u;
    for (uint32_t g = 2u; g < 65536u && gen == 0u; g++) {
        uint16_t x = 1u;
        uint32_t ord = 0u;
        do {
            x = r16_pmul_slow(x, g);
            ord++;
        } while (x != 1u && ord < 65535u);
        if (ord == 65535u && x == 1u) gen = g;
    }
    uint16_t x = 1u;
    for (uint32_t i = 0u; i < 65535u; i++) {
        g_r16_exp[i] = x;
        g_r16_exp[i + 65535u] = x;
        g_r16_log[x] = (uint16_t)i;
        x = r16_pmul_slow(x, gen);
    }
    bm_coding_gf16_cantor_basis(g_r16_basis);
    uint8_t *seen = (uint8_t *)xcalloc(65536u);
    g_r16_basis_ok = 1;
    for (uint32_t c = 0u; c < 65536u; c++) {
        uint16_t v = 0u;
        for (uint32_t i = 0u; i < 16u; i++) {
            if ((c >> i) & 1u) v ^= g_r16_basis[i];
        }
        g_r16_to[c] = v;
        if (seen[v]) g_r16_basis_ok = 0;
        seen[v] = 1u;
        g_r16_from[v] = (uint16_t)c;
    }
    free(seen);
}

static uint32_t ref_rank8(uint32_t n, uint32_t cols, const uint8_t *a)
{
    uint8_t *m = (uint8_t *)xmalloc((size_t)n * cols);
    memcpy(m, a, (size_t)n * cols);
    uint32_t rank = 0u;
    for (uint32_t c = 0u; c < cols && rank < n; c++) {
        uint32_t p = rank;
        while (p < n && m[(size_t)p * cols + c] == 0u) p++;
        if (p == n) continue;
        for (uint32_t j = 0u; j < cols; j++) {
            const uint8_t t = m[(size_t)p * cols + j];
            m[(size_t)p * cols + j] = m[(size_t)rank * cols + j];
            m[(size_t)rank * cols + j] = t;
        }
        const uint8_t iv = g_r8_inv[m[(size_t)rank * cols + c]];
        for (uint32_t r = 0u; r < n; r++) {
            if (r == rank) continue;
            const uint8_t f = r8(m[(size_t)r * cols + c], iv);
            if (f == 0u) continue;
            for (uint32_t j = 0u; j < cols; j++) {
                m[(size_t)r * cols + j] ^= r8(f, m[(size_t)rank * cols + j]);
            }
        }
        rank++;
    }
    free(m);
    return rank;
}

// C = A (r x n) * B (n x cols), row-major.
static void ref_mm8(uint32_t r, uint32_t n, uint64_t cols, const uint8_t *a,
                    const uint8_t *b, uint8_t *c)
{
    memset(c, 0, (size_t)r * cols);
    for (uint32_t i = 0u; i < r; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            const uint8_t f = a[(size_t)i * n + j];
            if (f == 0u) continue;
            const uint8_t *src = b + (size_t)j * cols;
            uint8_t *dst = c + (size_t)i * cols;
            for (uint64_t q = 0u; q < cols; q++) dst[q] ^= r8(f, src[q]);
        }
    }
}

static void ref_cauchy(uint32_t k, uint32_t m, uint8_t *c)
{
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < k; j++) {
            c[(size_t)i * k + j] = g_r8_inv[(uint8_t)((k + i) ^ j)];
        }
    }
}

static void ref_rs_parity(uint32_t k, uint32_t m, uint64_t len,
                          const uint8_t *data, uint8_t *parity)
{
    uint8_t *c = (uint8_t *)xmalloc((size_t)k * m);
    ref_cauchy(k, m, c);
    ref_mm8(m, k, len, c, data, parity);
    free(c);
}

// Parity of the additive-FFT code by Lagrange interpolation through the data
// and zero positions [m_pow, n), evaluated at parity positions [0, m).
static void ref_fft_parity(uint32_t k, uint32_t m, uint64_t len,
                           const uint8_t *data, uint8_t *parity)
{
    uint32_t mp = 0u, n = 0u;
    (void)bm_coding_fft_rs_layout(k, m, &mp, &n);
    const uint32_t P = n - mp;
    uint16_t *w = (uint16_t *)xmalloc((size_t)m * k * 2u);
    uint16_t *dinv = (uint16_t *)xmalloc((size_t)k * 2u);
    for (uint32_t q = 0u; q < k; q++) {
        uint16_t den = 1u;
        for (uint32_t r = 0u; r < P; r++) {
            if (r != q) den = r16_cmul(den, (uint16_t)((mp + q) ^ (mp + r)));
        }
        dinv[q] = r16_cinv(den);
    }
    for (uint32_t j = 0u; j < m; j++) {
        uint16_t all = 1u;
        for (uint32_t r = 0u; r < P; r++) {
            all = r16_cmul(all, (uint16_t)(j ^ (mp + r)));
        }
        for (uint32_t q = 0u; q < k; q++) {
            const uint16_t num =
                r16_cmul(all, r16_cinv((uint16_t)(j ^ (mp + q))));
            w[(size_t)j * k + q] = r16_cmul(num, dinv[q]);
        }
    }
    for (uint32_t j = 0u; j < m; j++) {
        for (uint64_t c = 0u; c < len; c += 2u) {
            uint16_t acc = 0u;
            for (uint32_t q = 0u; q < k; q++) {
                const uint8_t *p = data + (size_t)q * len + c;
                acc ^= r16_cmul(w[(size_t)j * k + q],
                                (uint16_t)(p[0] | (p[1] << 8)));
            }
            parity[(size_t)j * len + c] = (uint8_t)acc;
            parity[(size_t)j * len + c + 1u] = (uint8_t)(acc >> 8);
        }
    }
    free(w);
    free(dinv);
}

static uint8_t r8_pow2(uint32_t e)
{
    uint8_t v = 1u;
    for (uint32_t i = 0u; i < e % 255u; i++) v = r8(v, 2u);
    return v;
}

static void ref_codeword(uint32_t n, uint32_t k, const uint8_t *msg,
                         uint8_t *cw)
{
    const uint32_t nsym = n - k;
    uint8_t g[256] = {1u};
    uint32_t deg = 0u;
    for (uint32_t j = 1u; j <= nsym; j++) {
        const uint8_t root = r8_pow2(j);
        g[deg + 1u] = 0u;
        for (uint32_t i = deg + 1u; i >= 1u; i--) g[i] ^= r8(root, g[i - 1u]);
        deg++;
    }
    uint8_t a[255];
    memcpy(a, msg, k);
    memset(a + k, 0, nsym);
    for (uint32_t i = 0u; i < k; i++) {
        const uint8_t f = a[i];
        if (f == 0u) continue;
        for (uint32_t j = 1u; j <= nsym; j++) a[i + j] ^= r8(f, g[j]);
    }
    memcpy(cw, msg, k);
    memcpy(cw + k, a + k, nsym);
}

static int ref_syndromes_zero(uint32_t n, uint32_t k, const uint8_t *cw)
{
    for (uint32_t j = 1u; j <= n - k; j++) {
        const uint8_t a = r8_pow2(j);
        uint8_t s = 0u;
        for (uint32_t i = 0u; i < n; i++) s = (uint8_t)(r8(s, a) ^ cw[i]);
        if (s != 0u) return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// CPU: field arithmetic and matrices
// ---------------------------------------------------------------------------

static void test_gf8(void)
{
    uint32_t bad = 0u;
    for (uint32_t a = 0u; a < 256u; a++) {
        for (uint32_t b = 0u; b < 256u; b++) {
            bad += bm_coding_gf8_mul((uint8_t)a, (uint8_t)b) != g_r8[a][b];
        }
    }
    CHECK(bad == 0u, "gf8 mul mismatches %u", bad);
    bad = 0u;
    for (uint32_t a = 0u; a < 256u; a++) {
        bad += bm_coding_gf8_inv((uint8_t)a) != g_r8_inv[a];
    }
    CHECK(bad == 0u && bm_coding_gf8_inv(0u) == 0u, "gf8 inv mismatches %u",
          bad);

    uint64_t s = 0x8F3Bull;
    const uint32_t ns[] = {1u, 2u, 3u, 7u, 16u, 64u, 255u};
    for (size_t t = 0u; t < sizeof ns / sizeof ns[0]; t++) {
        const uint32_t n = ns[t];
        uint8_t *a = (uint8_t *)xmalloc((size_t)n * n);
        uint8_t *inv = (uint8_t *)xmalloc((size_t)n * n);
        uint8_t *prod = (uint8_t *)xmalloc((size_t)n * n);
        do {
            fill_rand(a, (size_t)n * n, &s);
        } while (ref_rank8(n, n, a) != n);
        uint32_t rank = 0u;
        CHECK(bm_coding_gf8_invert(n, a, inv, &rank) == BM_OK && rank == n,
              "invert n=%u rank=%u", n, rank);
        int ident = 1;
        for (int side = 0; side < 2; side++) {
            if (side == 0) ref_mm8(n, n, n, a, inv, prod);
            else ref_mm8(n, n, n, inv, a, prod);
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = 0u; j < n; j++) {
                    ident &= prod[(size_t)i * n + j] == (i == j ? 1u : 0u);
                }
            }
        }
        CHECK(ident, "A inv(A) == inv(A) A == I n=%u", n);
        if (n >= 2u) {
            memcpy(a + (size_t)(n - 1u) * n, a, n);
            const uint32_t rr = ref_rank8(n, n, a);
            memset(inv, 0x77, (size_t)n * n);
            CHECK(bm_coding_gf8_invert(n, a, inv, &rank) == BM_ERR_RANGE &&
                      rank == rr,
                  "singular n=%u rank=%u ref=%u", n, rank, rr);
            uint32_t nz = 0u;
            for (size_t i = 0u; i < (size_t)n * n; i++) nz += inv[i] != 0u;
            CHECK(nz == 0u, "singular inverse zeroed n=%u", n);
        }
        memset(a, 0, (size_t)n * n);
        CHECK(bm_coding_gf8_invert(n, a, inv, &rank) == BM_ERR_RANGE &&
                  rank == 0u,
              "zero matrix n=%u", n);
        free(a);
        free(inv);
        free(prod);
    }
    uint8_t one = 1u, out = 0u;
    CHECK(bm_coding_gf8_invert(0u, &one, &out, NULL) == BM_ERR_RANGE, "n=0");
    CHECK(bm_coding_gf8_invert(256u, &one, &out, NULL) == BM_ERR_RANGE,
          "n=256");
    CHECK(bm_coding_gf8_invert(1u, NULL, &out, NULL) == BM_ERR_ARG, "a NULL");
    CHECK(bm_coding_gf8_invert(0u, &one, NULL, NULL) == BM_ERR_ARG,
          "inv NULL beats n=0");
}

static void test_rs_matrix_mds(void)
{
    const uint32_t km[][2] = {{1u, 1u}, {10u, 4u}, {200u, 55u}, {1u, 254u},
                              {254u, 1u}};
    for (size_t t = 0u; t < sizeof km / sizeof km[0]; t++) {
        const uint32_t k = km[t][0], m = km[t][1];
        uint8_t *c = (uint8_t *)xmalloc((size_t)k * m);
        uint8_t *r = (uint8_t *)xmalloc((size_t)k * m);
        CHECK(bm_coding_rs_matrix_u8(k, m, c) == BM_OK, "matrix k=%u m=%u", k,
              m);
        ref_cauchy(k, m, r);
        CHECK(memcmp(c, r, (size_t)k * m) == 0, "Cauchy k=%u m=%u", k, m);
        free(c);
        free(r);
    }
    uint8_t c1 = 0u;
    CHECK(bm_coding_rs_matrix_u8(0u, 1u, &c1) == BM_ERR_RANGE, "matrix k=0");
    CHECK(bm_coding_rs_matrix_u8(1u, 0u, &c1) == BM_ERR_RANGE, "matrix m=0");
    CHECK(bm_coding_rs_matrix_u8(200u, 56u, &c1) == BM_ERR_RANGE,
          "matrix k+m=256");
    CHECK(bm_coding_rs_matrix_u8(0u, 0u, NULL) == BM_ERR_ARG,
          "matrix NULL beats range");

    // Every k-row subset of [I; C] is invertible.
    const uint32_t mds[][2] = {{4u, 4u}, {6u, 3u}, {3u, 9u}, {8u, 5u}};
    for (size_t t = 0u; t < sizeof mds / sizeof mds[0]; t++) {
        const uint32_t k = mds[t][0], m = mds[t][1], tot = k + m;
        uint8_t gen[16 * 8], c[16 * 8], sub[8 * 8];
        CHECK(bm_coding_rs_matrix_u8(k, m, c) == BM_OK, "mds matrix");
        memset(gen, 0, sizeof gen);
        for (uint32_t i = 0u; i < k; i++) gen[i * k + i] = 1u;
        memcpy(gen + (size_t)k * k, c, (size_t)k * m);
        uint32_t subsets = 0u, singular = 0u;
        for (uint32_t mask = 0u; mask < (1u << tot); mask++) {
            if ((uint32_t)__builtin_popcount(mask) != k) continue;
            uint32_t r = 0u;
            for (uint32_t i = 0u; i < tot; i++) {
                if ((mask >> i) & 1u) memcpy(sub + (size_t)r++ * k, gen + (size_t)i * k, k);
            }
            subsets++;
            singular += ref_rank8(k, k, sub) != k;
        }
        CHECK(singular == 0u, "MDS k=%u m=%u: %u of %u subsets singular", k,
              m, singular, subsets);
    }
}

static void test_gf16(void)
{
    CHECK(g_r16_basis_ok, "Cantor basis is linearly independent");
    CHECK(g_r16_basis[0] == 1u, "b_0 = 1");
    for (uint32_t i = 1u; i < 16u; i++) {
        const uint16_t b = g_r16_basis[i];
        CHECK((uint16_t)(r16_pmul(b, b) ^ b) == g_r16_basis[i - 1u],
              "b_%u^2 + b_%u == b_%u", i, i, i - 1u);
    }
    uint64_t s = 0x16ull;
    uint32_t bad = 0u;
    for (uint32_t t = 0u; t < 200000u; t++) {
        const uint16_t a = (uint16_t)rng_next(&s), b = (uint16_t)rng_next(&s);
        bad += bm_coding_gf16_poly_mul(a, b) != r16_pmul_slow(a, b);
        bad += bm_coding_gf16_mul(a, b) != r16_cmul(a, b);
    }
    const uint16_t edge[] = {0u, 1u, 2u, 0x8000u, 0xFFFFu};
    for (size_t i = 0u; i < 5u; i++) {
        for (size_t j = 0u; j < 5u; j++) {
            bad += bm_coding_gf16_poly_mul(edge[i], edge[j]) !=
                   r16_pmul_slow(edge[i], edge[j]);
            bad += bm_coding_gf16_mul(edge[i], edge[j]) !=
                   r16_cmul(edge[i], edge[j]);
        }
    }
    CHECK(bad == 0u, "gf16 multiply mismatches %u", bad);
    bad = 0u;
    for (uint32_t c = 0u; c < 65536u; c++) {
        bad += bm_coding_gf16_to_poly((uint16_t)c) != g_r16_to[c];
        bad += bm_coding_gf16_from_poly((uint16_t)c) != g_r16_from[c];
        bad += bm_coding_gf16_from_poly(bm_coding_gf16_to_poly((uint16_t)c)) != c;
    }
    CHECK(bad == 0u, "Cantor conversions mismatches %u", bad);

    uint32_t mp = 0u, n = 0u;
    CHECK(bm_coding_fft_rs_layout(1u, 1u, &mp, &n) == BM_OK && mp == 1u &&
              n == 2u,
          "layout 1,1");
    CHECK(bm_coding_fft_rs_layout(100u, 50u, &mp, &n) == BM_OK && mp == 64u &&
              n == 256u,
          "layout 100,50");
    CHECK(bm_coding_fft_rs_layout(61440u, 4096u, &mp, &n) == BM_OK &&
              mp == 4096u && n == 65536u,
          "layout 61440,4096");
    CHECK(bm_coding_fft_rs_layout(61441u, 4096u, &mp, &n) == BM_ERR_RANGE,
          "layout over 65536");
    CHECK(bm_coding_fft_rs_layout(32768u, 32769u, NULL, NULL) == BM_ERR_RANGE,
          "layout m_pow 65536 + k");
    CHECK(bm_coding_fft_rs_layout(0u, 4u, NULL, NULL) == BM_ERR_RANGE,
          "layout k=0");
    CHECK(bm_coding_fft_rs_layout(4u, 0u, NULL, NULL) == BM_ERR_RANGE,
          "layout m=0");
}

// The transform maps novel-basis coefficients c_j to sum_j c_j X_j(x) where
// X_j = prod_{bit i of j} s_i and s_0 = x, s_i = s_(i-1)^2 + s_(i-1).
static void test_gf16_fft(void)
{
    uint64_t s = 0xFF7ull;
    const uint32_t sizes[][2] = {{1u, 0u},   {2u, 6u},     {4u, 0u},
                                 {16u, 48u}, {64u, 1024u}, {256u, 0u},
                                 {256u, 65280u}, {128u, 32768u}};
    uint32_t shift_bad = 0u;
    for (size_t t = 0u; t < sizeof sizes / sizeof sizes[0]; t++) {
        const uint32_t n = sizes[t][0], base = sizes[t][1];
        uint16_t *coef = (uint16_t *)xmalloc((size_t)n * 2u);
        uint16_t *val = (uint16_t *)xmalloc((size_t)n * 2u);
        uint16_t *ref = (uint16_t *)xmalloc((size_t)n * 2u);
        uint16_t *xj = (uint16_t *)xmalloc((size_t)n * 2u);
        for (uint32_t i = 0u; i < n; i++) coef[i] = (uint16_t)rng_next(&s);
        for (uint32_t p = 0u; p < n; p++) {
            const uint32_t pos = base + p;
            uint16_t si[16];
            si[0] = g_r16_to[pos];
            for (uint32_t i = 1u; i < 16u; i++) {
                si[i] = (uint16_t)(r16_pmul(si[i - 1u], si[i - 1u]) ^ si[i - 1u]);
            }
            for (uint32_t i = 0u; i < 16u; i++) {
                shift_bad += si[i] != g_r16_to[pos >> i];
            }
            xj[0] = 1u;
            uint16_t acc = r16_pmul(g_r16_to[coef[0]], xj[0]);
            for (uint32_t j = 1u; j < n; j++) {
                const uint32_t top = 31u - (uint32_t)__builtin_clz(j);
                xj[j] = r16_pmul(xj[j ^ (1u << top)], si[top]);
                acc ^= r16_pmul(g_r16_to[coef[j]], xj[j]);
            }
            ref[p] = g_r16_from[acc];
        }
        memcpy(val, coef, (size_t)n * 2u);
        CHECK(bm_coding_gf16_fft(val, n, base, 0) == BM_OK, "fft n=%u", n);
        CHECK(memcmp(val, ref, (size_t)n * 2u) == 0,
              "fft matches direct evaluation n=%u base=%u", n, base);
        CHECK(bm_coding_gf16_fft(ref, n, base, 1) == BM_OK, "ifft n=%u", n);
        CHECK(memcmp(ref, coef, (size_t)n * 2u) == 0,
              "ifft recovers coefficients n=%u base=%u", n, base);
        free(coef);
        free(val);
        free(ref);
        free(xj);
    }
    CHECK(shift_bad == 0u, "s_i(p) == p >> i in Cantor coordinates (%u bad)",
          shift_bad);

    const uint32_t rt[][2] = {{65536u, 0u}, {4096u, 8192u}, {32u, 65504u}};
    for (size_t t = 0u; t < 3u; t++) {
        const uint32_t n = rt[t][0], base = rt[t][1];
        uint16_t *a = (uint16_t *)xmalloc((size_t)n * 2u);
        uint16_t *b = (uint16_t *)xmalloc((size_t)n * 2u);
        fill_rand((uint8_t *)a, (size_t)n * 2u, &s);
        memcpy(b, a, (size_t)n * 2u);
        CHECK(bm_coding_gf16_fft(b, n, base, 1) == BM_OK &&
                  bm_coding_gf16_fft(b, n, base, 0) == BM_OK &&
                  memcmp(a, b, (size_t)n * 2u) == 0,
              "fft then inverse is the identity n=%u base=%u", n, base);
        free(a);
        free(b);
    }
    uint16_t d[4] = {0};
    CHECK(bm_coding_gf16_fft(d, 3u, 0u, 0) == BM_ERR_RANGE, "fft n=3");
    CHECK(bm_coding_gf16_fft(d, 0u, 0u, 0) == BM_ERR_RANGE, "fft n=0");
    CHECK(bm_coding_gf16_fft(d, 4u, 2u, 0) == BM_ERR_RANGE, "fft base not a multiple of n");
    CHECK(bm_coding_gf16_fft(d, 4u, 65536u, 0) == BM_ERR_RANGE,
          "fft past 65536");
    CHECK(bm_coding_gf16_fft(NULL, 3u, 0u, 0) == BM_ERR_ARG,
          "fft NULL beats n=3");
}

// ---------------------------------------------------------------------------
// CPU: Cauchy Reed-Solomon
// ---------------------------------------------------------------------------

static void rs_exhaustive(uint32_t k, uint32_t m, uint64_t len, uint64_t *s)
{
    const uint32_t tot = k + m;
    uint8_t *st = (uint8_t *)xmalloc((size_t)tot * len);
    uint8_t *ref = (uint8_t *)xmalloc((size_t)m * len);
    uint8_t *cp = (uint8_t *)xmalloc((size_t)tot * len);
    uint8_t *out = (uint8_t *)xmalloc((size_t)m * len);
    fill_rand(st, (size_t)k * len, s);
    CHECK(bm_cpu_coding_rs_encode_u8(k, m, len, st, st + (size_t)k * len,
                                     NULL) == BM_OK,
          "rs encode k=%u m=%u", k, m);
    ref_rs_parity(k, m, len, st, ref);
    CHECK(memcmp(ref, st + (size_t)k * len, (size_t)m * len) == 0,
          "rs parity matches Cauchy reference k=%u m=%u", k, m);
    uint32_t patterns = 0u, bad = 0u;
    for (uint32_t mask = 0u; mask < (1u << tot); mask++) {
        const uint32_t ne = (uint32_t)__builtin_popcount(mask);
        if (ne > m) continue;
        uint32_t er[16], c = 0u;
        for (uint32_t i = 0u; i < tot; i++) {
            if ((mask >> i) & 1u) er[c++] = i;
        }
        for (uint32_t i = ne; i > 1u; i--) {
            const uint32_t j = rng_below(s, i);
            const uint32_t t = er[i - 1u];
            er[i - 1u] = er[j];
            er[j] = t;
        }
        memcpy(cp, st, (size_t)tot * len);
        for (uint32_t q = 0u; q < ne; q++) {
            memset(cp + (size_t)er[q] * len, 0x5A, len);
        }
        memset(out, 0, (size_t)m * len);
        const bm_status r =
            bm_cpu_coding_rs_reconstruct_u8(k, m, len, cp, er, ne, out, NULL);
        int ok = r == BM_OK;
        for (uint32_t q = 0u; q < ne && ok; q++) {
            ok = memcmp(out + (size_t)q * len, st + (size_t)er[q] * len, len) == 0;
        }
        bad += !ok;
        patterns++;
    }
    CHECK(bad == 0u, "rs exhaustive k=%u m=%u: %u of %u patterns failed", k,
          m, bad, patterns);
    free(st);
    free(ref);
    free(cp);
    free(out);
}

static void test_cpu_rs(void)
{
    uint64_t s = 0x5253ull;
    rs_exhaustive(5u, 3u, 200u, &s);
    rs_exhaustive(4u, 4u, 131u, &s);
    rs_exhaustive(1u, 6u, 9u, &s);
    rs_exhaustive(9u, 1u, 1u, &s);

    const uint32_t sh[][3] = {{16u, 4u, (1u << 20) + 37u}, {200u, 54u, 129u},
                              {1u, 254u, 64u},           {254u, 1u, 64u},
                              {32u, 8u, 65536u},         {191u, 64u, 96u},
                              {1u, 64u, 33u}};
    for (size_t t = 0u; t < sizeof sh / sizeof sh[0]; t++) {
        const uint32_t k = sh[t][0], m = sh[t][1];
        const uint64_t len = sh[t][2];
        uint8_t *st = (uint8_t *)xmalloc((size_t)(k + m) * len);
        uint8_t *ref = (uint8_t *)xmalloc((size_t)m * len);
        uint8_t *p1 = (uint8_t *)xmalloc((size_t)m * len);
        fill_rand(st, (size_t)k * len, &s);
        const bm_coding_params one = {1u, 0u}, ten = {10u, 0u};
        CHECK(bm_cpu_coding_rs_encode_u8(k, m, len, st, st + (size_t)k * len,
                                         &ten) == BM_OK,
              "encode 10 threads");
        CHECK(bm_cpu_coding_rs_encode_u8(k, m, len, st, p1, &one) == BM_OK &&
                  memcmp(p1, st + (size_t)k * len, (size_t)m * len) == 0,
              "encode thread-count invariant k=%u m=%u", k, m);
        if ((uint64_t)k * m * len <= (64ull << 20)) {
            ref_rs_parity(k, m, len, st, ref);
            CHECK(memcmp(ref, p1, (size_t)m * len) == 0,
                  "encode matches reference k=%u m=%u len=%llu", k, m,
                  (unsigned long long)len);
        }
        uint32_t er[255];
        pick_distinct(k + m, m, er, &s);
        uint8_t *out = (uint8_t *)xmalloc((size_t)m * len);
        CHECK(bm_cpu_coding_rs_reconstruct_u8(k, m, len, st, er, m, out,
                                              &ten) == BM_OK,
              "reconstruct k=%u m=%u", k, m);
        uint32_t bad = 0u;
        for (uint32_t q = 0u; q < m; q++) {
            bad += memcmp(out + (size_t)q * len, st + (size_t)er[q] * len,
                          len) != 0;
        }
        CHECK(bad == 0u, "reconstruct max erasures k=%u m=%u bad=%u", k, m,
              bad);
        free(st);
        free(ref);
        free(p1);
        free(out);
    }
    // Encoding is linear: the parity of d1 ^ d2 is the XOR of their parities.
    {
        const uint32_t k = 12u, m = 5u;
        const uint64_t len = 4099u;
        uint8_t *d1 = (uint8_t *)xmalloc((size_t)k * len);
        uint8_t *d2 = (uint8_t *)xmalloc((size_t)k * len);
        uint8_t *dx = (uint8_t *)xmalloc((size_t)k * len);
        uint8_t *p1 = (uint8_t *)xmalloc((size_t)m * len);
        uint8_t *p2 = (uint8_t *)xmalloc((size_t)m * len);
        uint8_t *px = (uint8_t *)xmalloc((size_t)m * len);
        fill_rand(d1, (size_t)k * len, &s);
        fill_rand(d2, (size_t)k * len, &s);
        for (size_t i = 0u; i < (size_t)k * len; i++) dx[i] = d1[i] ^ d2[i];
        CHECK(bm_cpu_coding_rs_encode_u8(k, m, len, d1, p1, NULL) == BM_OK &&
                  bm_cpu_coding_rs_encode_u8(k, m, len, d2, p2, NULL) == BM_OK &&
                  bm_cpu_coding_rs_encode_u8(k, m, len, dx, px, NULL) == BM_OK,
              "linearity encodes");
        uint32_t bad = 0u;
        for (size_t i = 0u; i < (size_t)m * len; i++) bad += (p1[i] ^ p2[i]) != px[i];
        CHECK(bad == 0u, "rs encode is linear (%u bytes differ)", bad);
        free(d1);
        free(d2);
        free(dx);
        free(p1);
        free(p2);
        free(px);
    }
    uint8_t d[64] = {0}, p[64] = {0};
    CHECK(bm_cpu_coding_rs_encode_u8(4u, 2u, 0u, d, p, NULL) == BM_OK,
          "len 0");
    CHECK(bm_cpu_coding_rs_reconstruct_u8(4u, 2u, 8u, d, NULL, 0u, p, NULL) ==
              BM_OK,
          "no erasures");
}

// ---------------------------------------------------------------------------
// CPU: additive-FFT Reed-Solomon over GF(2^16)
// ---------------------------------------------------------------------------

static void fft_roundtrip(uint32_t k, uint32_t m, uint64_t len, int with_ref,
                          int trials, uint64_t *s)
{
    const size_t sb = (size_t)(k + m) * len;
    uint8_t *st = (uint8_t *)xmalloc(sb);
    uint8_t *cp = (uint8_t *)xmalloc(sb);
    uint8_t *out = (uint8_t *)xmalloc((size_t)m * len);
    uint32_t *er = (uint32_t *)xmalloc((size_t)m * 4u);
    fill_rand(st, (size_t)k * len, s);
    const bm_coding_params ten = {10u, 0u}, one = {1u, 0u};
    CHECK(bm_cpu_coding_fft_rs_encode_u16(k, m, len, st, st + (size_t)k * len,
                                          &ten) == BM_OK,
          "fft encode k=%u m=%u", k, m);
    if (with_ref) {
        uint8_t *ref = (uint8_t *)xmalloc((size_t)m * len);
        ref_fft_parity(k, m, len, st, ref);
        CHECK(memcmp(ref, st + (size_t)k * len, (size_t)m * len) == 0,
              "fft parity matches Lagrange reference k=%u m=%u len=%llu", k,
              m, (unsigned long long)len);
        CHECK(bm_cpu_coding_fft_rs_encode_u16(k, m, len, st, ref, &one) ==
                      BM_OK &&
                  memcmp(ref, st + (size_t)k * len, (size_t)m * len) == 0,
              "fft encode thread-count invariant k=%u m=%u", k, m);
        free(ref);
    }
    uint32_t bad = 0u;
    for (int tr = 0; tr < trials; tr++) {
        const uint32_t ne = tr == 0 ? m : rng_below(s, m + 1u);
        pick_distinct(k + m, ne, er, s);
        memcpy(cp, st, sb);
        for (uint32_t q = 0u; q < ne; q++) {
            memset(cp + (size_t)er[q] * len, 0xEE, len);
        }
        const bm_status r = bm_cpu_coding_fft_rs_reconstruct_u16(
            k, m, len, cp, er, ne, out, (tr & 1) ? &one : &ten);
        int ok = r == BM_OK;
        for (uint32_t q = 0u; q < ne && ok; q++) {
            ok = memcmp(out + (size_t)q * len, st + (size_t)er[q] * len, len) == 0;
        }
        bad += !ok;
    }
    CHECK(bad == 0u, "fft reconstruct k=%u m=%u len=%llu: %u of %d failed", k,
          m, (unsigned long long)len, bad, trials);
    free(st);
    free(cp);
    free(out);
    free(er);
}

// The code polynomial at position x by Lagrange interpolation through the
// data and zero positions [m_pow, n).
static uint16_t ref_fft_eval(uint32_t k, uint32_t m, const uint16_t *d,
                             uint32_t x)
{
    uint32_t mp = 0u, n = 0u;
    (void)bm_coding_fft_rs_layout(k, m, &mp, &n);
    const uint32_t P = n - mp;
    uint16_t acc = 0u;
    for (uint32_t q = 0u; q < k; q++) {
        uint16_t num = 1u, den = 1u;
        for (uint32_t r = 0u; r < P; r++) {
            if (r == q) continue;
            num = r16_cmul(num, (uint16_t)(x ^ (mp + r)));
            den = r16_cmul(den, (uint16_t)((mp + q) ^ (mp + r)));
        }
        acc ^= r16_cmul(r16_cmul(num, r16_cinv(den)), d[q]);
    }
    return acc;
}

// A codeword's novel-basis coefficients vanish from degree n - m_pow up.
static void test_fft_code_membership(void)
{
    uint64_t s = 0xC0DEull;
    const uint32_t km[][2] = {{1u, 1u}, {5u, 3u}, {33u, 1u}, {100u, 50u},
                              {3u, 13u}};
    for (size_t t = 0u; t < sizeof km / sizeof km[0]; t++) {
        const uint32_t k = km[t][0], m = km[t][1];
        uint32_t mp = 0u, n = 0u;
        (void)bm_coding_fft_rs_layout(k, m, &mp, &n);
        uint16_t *d = (uint16_t *)xmalloc((size_t)k * 2u);
        uint16_t *par = (uint16_t *)xmalloc((size_t)m * 2u);
        uint16_t *v = (uint16_t *)xcalloc((size_t)n * 2u);
        fill_rand((uint8_t *)d, (size_t)k * 2u, &s);
        CHECK(bm_cpu_coding_fft_rs_encode_u16(k, m, 2u, (const uint8_t *)d,
                                              (uint8_t *)par, NULL) == BM_OK,
              "membership encode");
        for (uint32_t p = 0u; p < mp; p++) v[p] = ref_fft_eval(k, m, d, p);
        for (uint32_t q = 0u; q < k; q++) v[mp + q] = d[q];
        CHECK(memcmp(v, par, (size_t)m * 2u) == 0,
              "parity equals the code polynomial k=%u m=%u", k, m);
        CHECK(bm_coding_gf16_fft(v, n, 0u, 1) == BM_OK, "membership ifft");
        uint32_t nz = 0u;
        for (uint32_t c = n - mp; c < n; c++) nz += v[c] != 0u;
        CHECK(nz == 0u, "codeword degree < n - m_pow k=%u m=%u (%u nonzero)",
              k, m, nz);
        free(d);
        free(par);
        free(v);
    }
}

static void test_cpu_fft_rs(void)
{
    uint64_t s = 0xFF16ull;
    const uint32_t sh[][3] = {{1u, 1u, 64u},    {3u, 2u, 70u},    {5u, 3u, 128u},
                              {10u, 6u, 96u},   {64u, 32u, 256u}, {100u, 50u, 130u},
                              {200u, 56u, 66u}, {33u, 1u, 64u},   {1u, 40u, 32u},
                              {7u, 9u, 2u},     {250u, 6u, 4098u}};
    for (size_t t = 0u; t < sizeof sh / sizeof sh[0]; t++) {
        fft_roundtrip(sh[t][0], sh[t][1], sh[t][2], 1, 12, &s);
    }
    fft_roundtrip(4096u, 1024u, 128u, 0, 3, &s);
    fft_roundtrip(61440u, 4096u, 2u, 0, 2, &s);
    fft_roundtrip(2048u, 512u, 1024u, 0, 2, &s);

    // Every erasure pattern of a small code.
    const uint32_t k = 5u, m = 3u;
    const uint64_t len = 34u;
    uint8_t st[8 * 34], cp[8 * 34], out[3 * 34];
    fill_rand(st, (size_t)k * len, &s);
    CHECK(bm_cpu_coding_fft_rs_encode_u16(k, m, len, st, st + k * len, NULL) ==
              BM_OK,
          "fft small encode");
    uint32_t bad = 0u;
    for (uint32_t mask = 0u; mask < 256u; mask++) {
        const uint32_t ne = (uint32_t)__builtin_popcount(mask);
        if (ne > m) continue;
        uint32_t er[8], c = 0u;
        for (uint32_t i = 0u; i < 8u; i++) {
            if ((mask >> (7u - i)) & 1u) er[c++] = 7u - i;
        }
        memcpy(cp, st, sizeof st);
        for (uint32_t q = 0u; q < ne; q++) memset(cp + er[q] * len, 0x11, len);
        int ok = bm_cpu_coding_fft_rs_reconstruct_u16(k, m, len, cp, er, ne,
                                                      out, NULL) == BM_OK;
        for (uint32_t q = 0u; q < ne && ok; q++) {
            ok = memcmp(out + q * len, st + er[q] * len, len) == 0;
        }
        bad += !ok;
    }
    CHECK(bad == 0u, "fft exhaustive 5+3: %u patterns failed", bad);
}

// ---------------------------------------------------------------------------
// CPU: errors-and-erasures decoding
// ---------------------------------------------------------------------------

typedef struct dec_set {
    uint32_t n, k;
    uint64_t batch;
    uint8_t *cw;
    uint8_t *rx;
    uint8_t *mask;
    int32_t *expect;
} dec_set;

// expect[b] >= 0: correctable with that many changed bytes; -2: beyond the
// decoding radius.
static dec_set mk_dec_set(uint32_t n, uint32_t k, uint64_t batch,
                          int with_mask, uint64_t *s)
{
    dec_set d;
    d.n = n;
    d.k = k;
    d.batch = batch;
    d.cw = (uint8_t *)xmalloc((size_t)batch * n);
    d.rx = (uint8_t *)xmalloc((size_t)batch * n);
    d.mask = with_mask ? (uint8_t *)xcalloc((size_t)batch * n) : NULL;
    d.expect = (int32_t *)xmalloc((size_t)batch * 4u);
    const uint32_t nsym = n - k;
    for (uint64_t b = 0u; b < batch; b++) {
        uint8_t msg[255];
        fill_rand(msg, k, s);
        uint8_t *cw = d.cw + b * n, *rx = d.rx + b * n;
        if (bm_coding_rs_codeword_u8(n, k, msg, cw) != BM_OK) memset(cw, 0, n);
        memcpy(rx, cw, n);
        uint32_t se = with_mask ? rng_below(s, nsym + 1u) : 0u;
        uint32_t te = rng_below(s, (nsym - se) / 2u + 1u);
        if (b % 5u == 1u) {
            if (with_mask && ((nsym - se) & 1u) != 0u) se++;
            te = (nsym - se) / 2u;
        }
        int beyond = 0;
        if (b % 9u == 4u) {
            se = 0u;
            te = nsym / 2u + 1u;
            beyond = 1;
        }
        if (b % 13u == 7u) se = 0u, te = 0u;
        uint8_t used[255] = {0};
        int32_t changed = 0;
        for (uint32_t q = 0u; q < se; q++) {
            uint32_t p;
            do p = rng_below(s, n); while (used[p]);
            used[p] = 1u;
            d.mask[b * n + p] = 1u;
            const uint8_t e = (uint8_t)rng_next(s);
            rx[p] ^= e;
            changed += e != 0u;
        }
        for (uint32_t q = 0u; q < te && q + se < n; q++) {
            uint32_t p;
            do p = rng_below(s, n); while (used[p]);
            used[p] = 1u;
            rx[p] ^= (uint8_t)(rng_below(s, 255u) + 1u);
            changed++;
        }
        d.expect[b] = beyond ? -2 : changed;
    }
    return d;
}

static void free_dec_set(dec_set *d)
{
    free(d->cw);
    free(d->rx);
    free(d->mask);
    free(d->expect);
}

// Checks one decoder output against the generated errors. Returns the number
// of beyond-radius words that were flagged uncorrectable.
static uint64_t check_dec(const dec_set *d, const uint8_t *out,
                          const int32_t *cor, const char *tag)
{
    const uint32_t n = d->n, k = d->k;
    uint64_t detected = 0u, bad = 0u, miscorrect = 0u;
    for (uint64_t b = 0u; b < d->batch; b++) {
        const uint8_t *o = out + b * n, *rx = d->rx + b * n;
        if (d->expect[b] == -2) {
            if (cor[b] < 0) {
                detected++;
                bad += memcmp(o, rx, n) != 0;
            } else {
                uint32_t dist = 0u;
                for (uint32_t i = 0u; i < n; i++) dist += o[i] != rx[i];
                bad += !ref_syndromes_zero(n, k, o) ||
                       dist > (n - k) / 2u || (int32_t)dist != cor[b];
                miscorrect++;
            }
            continue;
        }
        bad += cor[b] != d->expect[b] || memcmp(o, d->cw + b * n, n) != 0;
    }
    CHECK(bad == 0u, "%s n=%u k=%u: %llu wrong of %llu", tag, n, k,
          (unsigned long long)bad, (unsigned long long)d->batch);
    CHECK(miscorrect * 10u <= detected + miscorrect,
          "%s n=%u k=%u: %llu miscorrections vs %llu detections", tag, n, k,
          (unsigned long long)miscorrect, (unsigned long long)detected);
    return detected;
}

static void test_cpu_decode(void)
{
    uint64_t s = 0xDEC0DEull;
    // Encoder against an independent long division.
    const uint32_t cw_shapes[][2] = {{255u, 223u}, {255u, 239u}, {255u, 1u},
                                     {255u, 254u}, {7u, 3u},     {2u, 1u}};
    for (size_t t = 0u; t < sizeof cw_shapes / sizeof cw_shapes[0]; t++) {
        const uint32_t n = cw_shapes[t][0], k = cw_shapes[t][1];
        for (int it = 0; it < 20; it++) {
            uint8_t msg[255], a[255], b[255];
            fill_rand(msg, k, &s);
            CHECK(bm_coding_rs_codeword_u8(n, k, msg, a) == BM_OK, "cw");
            ref_codeword(n, k, msg, b);
            CHECK(memcmp(a, b, n) == 0 && ref_syndromes_zero(n, k, a),
                  "codeword n=%u k=%u", n, k);
        }
    }
    uint8_t m1[4] = {0}, c1[8];
    CHECK(bm_coding_rs_codeword_u8(4u, 4u, m1, c1) == BM_ERR_RANGE, "n == k");
    CHECK(bm_coding_rs_codeword_u8(256u, 4u, m1, c1) == BM_ERR_RANGE, "n=256");
    CHECK(bm_coding_rs_codeword_u8(4u, 0u, m1, c1) == BM_ERR_RANGE, "k=0");
    CHECK(bm_coding_rs_codeword_u8(4u, 0u, NULL, c1) == BM_ERR_ARG,
          "NULL beats range");

    const uint32_t sh[][3] = {{255u, 223u, 3000u}, {255u, 239u, 2000u},
                              {40u, 20u, 1500u},   {7u, 3u, 999u},
                              {255u, 1u, 200u},    {255u, 254u, 300u},
                              {2u, 1u, 100u}};
    for (size_t t = 0u; t < sizeof sh / sizeof sh[0]; t++) {
        const uint32_t n = sh[t][0], k = sh[t][1];
        const uint64_t batch = sh[t][2];
        for (int wm = 0; wm < 2; wm++) {
            dec_set d = mk_dec_set(n, k, batch, wm, &s);
            uint8_t *out = (uint8_t *)xmalloc((size_t)batch * n);
            uint8_t *out1 = (uint8_t *)xmalloc((size_t)batch * n);
            int32_t *cor = (int32_t *)xmalloc((size_t)batch * 4u);
            int32_t *cor1 = (int32_t *)xmalloc((size_t)batch * 4u);
            const bm_coding_params one = {1u, 0u};
            CHECK(bm_cpu_coding_rs_decode_errors_u8(n, k, batch, d.rx, d.mask,
                                                    out, cor, NULL) == BM_OK,
                  "decode n=%u k=%u", n, k);
            const uint64_t det = check_dec(&d, out, cor, "decode");
            uint64_t beyond = 0u;
            for (uint64_t b = 0u; b < batch; b++) beyond += d.expect[b] == -2;
            CHECK(det * 10u >= beyond * 9u,
                  "decode n=%u k=%u detects %llu of %llu beyond radius", n, k,
                  (unsigned long long)det, (unsigned long long)beyond);
            CHECK(bm_cpu_coding_rs_decode_errors_u8(n, k, batch, d.rx, d.mask,
                                                    out1, cor1, &one) == BM_OK &&
                      memcmp(out, out1, (size_t)batch * n) == 0 &&
                      memcmp(cor, cor1, (size_t)batch * 4u) == 0,
                  "decode thread-count invariant n=%u k=%u", n, k);
            memcpy(out1, d.rx, (size_t)batch * n);
            CHECK(bm_cpu_coding_rs_decode_errors_u8(n, k, batch, out1, d.mask,
                                                    out1, cor1, NULL) == BM_OK &&
                      memcmp(out, out1, (size_t)batch * n) == 0,
                  "decode in place n=%u k=%u", n, k);
            CHECK(bm_cpu_coding_rs_decode_errors_u8(n, k, batch, d.rx, d.mask,
                                                    out1, NULL, NULL) ==
                      (det != 0u ? BM_ERR_RANGE : BM_OK),
                  "decode without corrected n=%u k=%u", n, k);
            free_dec_set(&d);
            free(out);
            free(out1);
            free(cor);
            free(cor1);
        }
    }

    // More than n - k erasures can never be corrected.
    for (int it = 0; it < 20; it++) {
        const uint32_t n = 255u, k = 239u;
        uint8_t msg[255], cw[255], mk[255], out[255];
        int32_t cor = 0;
        fill_rand(msg, k, &s);
        CHECK(bm_coding_rs_codeword_u8(n, k, msg, cw) == BM_OK, "cw");
        memset(mk, 0, n);
        uint32_t er[32];
        pick_distinct(n, n - k + 1u, er, &s);
        for (uint32_t q = 0u; q <= n - k; q++) mk[er[q]] = 1u;
        cw[er[0]] ^= 0x5Au;
        CHECK(bm_cpu_coding_rs_decode_errors_u8(n, k, 1u, cw, mk, out, &cor,
                                                NULL) == BM_OK &&
                  cor == -1 && memcmp(out, cw, n) == 0,
              "n - k + 1 erasures flagged it=%d cor=%d", it, cor);
    }

    // n - k erasures and nothing else.
    for (int it = 0; it < 50; it++) {
        const uint32_t n = 255u, k = 223u;
        uint8_t msg[255], cw[255], rx[255], mk[255], out[255];
        int32_t cor = 0;
        fill_rand(msg, k, &s);
        CHECK(bm_coding_rs_codeword_u8(n, k, msg, cw) == BM_OK, "cw");
        memcpy(rx, cw, n);
        memset(mk, 0, n);
        uint32_t er[32];
        pick_distinct(n, n - k, er, &s);
        int32_t changed = 0;
        for (uint32_t q = 0u; q < n - k; q++) {
            mk[er[q]] = 1u;
            const uint8_t e = (uint8_t)rng_next(&s);
            rx[er[q]] ^= e;
            changed += e != 0u;
        }
        CHECK(bm_cpu_coding_rs_decode_errors_u8(n, k, 1u, rx, mk, out, &cor,
                                                NULL) == BM_OK &&
                  cor == changed && memcmp(out, cw, n) == 0,
              "erasure-only decode it=%d cor=%d", it, cor);
    }
}

// ---------------------------------------------------------------------------
// CPU: RLNC block solves
// ---------------------------------------------------------------------------

typedef struct rlnc_set {
    uint32_t k;
    uint64_t len, batch;
    uint8_t *a, *x, *y;
    uint32_t *rank;
} rlnc_set;

static rlnc_set mk_rlnc_set(uint32_t k, uint64_t len, uint64_t batch,
                            uint64_t *s)
{
    rlnc_set r;
    r.k = k;
    r.len = len;
    r.batch = batch;
    const size_t kk = (size_t)k * k, kl = (size_t)k * len;
    r.a = (uint8_t *)xmalloc(batch * kk);
    r.x = (uint8_t *)xmalloc(batch * kl);
    r.y = (uint8_t *)xmalloc(batch * kl);
    r.rank = (uint32_t *)xmalloc(batch * 4u);
    fill_rand(r.a, batch * kk, s);
    fill_rand(r.x, batch * kl, s);
    for (uint64_t b = 0u; b < batch; b++) {
        uint8_t *a = r.a + b * kk;
        switch (b % 11u) {
        case 1u: {
            uint32_t perm[64];
            for (uint32_t i = 0u; i < k; i++) perm[i] = i;
            for (uint32_t i = k; i > 1u; i--) {
                const uint32_t j = rng_below(s, i);
                const uint32_t t = perm[i - 1u];
                perm[i - 1u] = perm[j];
                perm[j] = t;
            }
            memset(a, 0, kk);
            for (uint32_t i = 0u; i < k; i++) a[(size_t)i * k + perm[i]] = 1u;
            break;
        }
        case 3u:
            if (k > 1u) memcpy(a + kk - k, a, k);
            else a[0] = 0u;
            break;
        case 5u:
            memset(a, 0, kk);
            for (uint32_t i = 0u; i < k; i++) a[(size_t)i * k + i] = 1u;
            break;
        case 7u:
            memset(a, 0, kk);
            break;
        case 9u:
            for (uint32_t i = 0u; i < k; i++) a[(size_t)i * k] = 0u;
            break;
        default:
            break;
        }
        ref_mm8(k, k, len, a, r.x + b * kl, r.y + b * kl);
        r.rank[b] = ref_rank8(k, k, a);
    }
    return r;
}

static void free_rlnc_set(rlnc_set *r)
{
    free(r->a);
    free(r->x);
    free(r->y);
    free(r->rank);
}

static uint64_t check_rlnc(const rlnc_set *r, const uint8_t *out,
                           const uint32_t *rank, const char *tag)
{
    const size_t kl = (size_t)r->k * r->len;
    uint64_t bad = 0u, deficient = 0u;
    for (uint64_t b = 0u; b < r->batch; b++) {
        if (rank[b] != r->rank[b]) {
            bad++;
            continue;
        }
        if (r->rank[b] == r->k) {
            bad += memcmp(out + b * kl, r->x + b * kl, kl) != 0;
        } else {
            deficient++;
            for (size_t i = 0u; i < kl; i++) {
                if (out[b * kl + i] != 0u) {
                    bad++;
                    break;
                }
            }
        }
    }
    CHECK(bad == 0u, "%s k=%u len=%llu: %llu wrong of %llu", tag, r->k,
          (unsigned long long)r->len, (unsigned long long)bad,
          (unsigned long long)r->batch);
    return deficient;
}

static void test_cpu_rlnc(void)
{
    uint64_t s = 0x41ACull;
    for (uint32_t k = 1u; k <= BM_CODING_RLNC_MAX_K; k++) {
        rlnc_set r = mk_rlnc_set(k, 33u, 12u, &s);
        uint8_t *out = (uint8_t *)xmalloc((size_t)12u * k * 33u);
        uint32_t rk[12];
        CHECK(bm_cpu_coding_rlnc_solve_u8(k, 33u, 12u, r.a, r.y, out, rk,
                                          NULL) == BM_OK,
              "rlnc tier k=%u", k);
        (void)check_rlnc(&r, out, rk, "rlnc tier");
        free_rlnc_set(&r);
        free(out);
    }
    const uint32_t sh[][3] = {{1u, 64u, 12u},    {5u, 1001u, 77u},
                              {16u, 4096u, 40u}, {32u, 4133u, 23u},
                              {64u, 100u, 12u},  {64u, 4096u, 6u},
                              {2u, 1u, 30u}};
    for (size_t t = 0u; t < sizeof sh / sizeof sh[0]; t++) {
        const uint32_t k = sh[t][0];
        const uint64_t len = sh[t][1], batch = sh[t][2];
        rlnc_set r = mk_rlnc_set(k, len, batch, &s);
        const size_t pb = (size_t)batch * k * len;
        uint8_t *out = (uint8_t *)xmalloc(pb), *out1 = (uint8_t *)xmalloc(pb);
        uint32_t *rk = (uint32_t *)xmalloc(batch * 4u);
        uint32_t *rk1 = (uint32_t *)xmalloc(batch * 4u);
        memset(out, 0x33, pb);
        CHECK(bm_cpu_coding_rlnc_solve_u8(k, len, batch, r.a, r.y, out, rk,
                                          NULL) == BM_OK,
              "rlnc k=%u", k);
        const uint64_t def = check_rlnc(&r, out, rk, "rlnc");
        CHECK(def > 0u, "rlnc set has rank-deficient blocks k=%u", k);
        const bm_coding_params one = {1u, 0u}, ten = {10u, 0u};
        CHECK(bm_cpu_coding_rlnc_solve_u8(k, len, batch, r.a, r.y, out1, rk1,
                                          &one) == BM_OK &&
                  memcmp(out, out1, pb) == 0 &&
                  memcmp(rk, rk1, batch * 4u) == 0,
              "rlnc thread-count invariant k=%u", k);
        CHECK(bm_cpu_coding_rlnc_solve_u8(k, len, batch, r.a, r.y, out1, NULL,
                                          &ten) == BM_ERR_RANGE,
              "rlnc deficient without rank_out k=%u", k);
        // Full-rank blocks only: rank_out may be NULL.
        uint64_t b0 = 0u;
        while (b0 < batch && r.rank[b0] != k) b0++;
        if (b0 < batch) {
            CHECK(bm_cpu_coding_rlnc_solve_u8(k, len, 1u, r.a + b0 * k * k,
                                              r.y + b0 * k * len, out1, NULL,
                                              NULL) == BM_OK &&
                      memcmp(out1, r.x + b0 * k * len, (size_t)k * len) == 0,
                  "rlnc full rank without rank_out k=%u", k);
        }
        free_rlnc_set(&r);
        free(out);
        free(out1);
        free(rk);
        free(rk1);
    }
}

// ---------------------------------------------------------------------------
// CPU: argument checks and status priority
// ---------------------------------------------------------------------------

static void test_cpu_status(void)
{
    uint8_t buf[4096];
    memset(buf, 1, sizeof buf);
    uint8_t *d = buf, *p = buf + 2048;
    uint32_t er[4] = {0u, 1u, 2u, 3u};
    const bm_coding_params bad_t = {17u, 0u}, bad_f = {1u, 1u}, ok16 = {16u, 0u};
    int32_t cor[8];
    uint32_t rk[8];

    CHECK(bm_coding_params_check(NULL) == BM_OK, "params NULL");
    CHECK(bm_coding_params_check(&ok16) == BM_OK, "threads 16");
    CHECK(bm_coding_params_check(&bad_t) == BM_ERR_RANGE, "threads 17");
    CHECK(bm_coding_params_check(&bad_f) == BM_ERR_RANGE, "flags");

    // rs_encode
    CHECK(bm_cpu_coding_rs_encode_u8(0u, 0u, 1u, NULL, p, &bad_t) == BM_ERR_ARG,
          "enc NULL first");
    CHECK(bm_cpu_coding_rs_encode_u8(0u, 2u, 8u, d, p, &bad_f) == BM_ERR_RANGE,
          "enc params");
    CHECK(bm_cpu_coding_rs_encode_u8(0u, 2u, 8u, d, d, NULL) == BM_ERR_RANGE,
          "enc k=0 beats overlap");
    CHECK(bm_cpu_coding_rs_encode_u8(4u, 0u, 8u, d, p, NULL) == BM_ERR_RANGE,
          "enc m=0");
    CHECK(bm_cpu_coding_rs_encode_u8(200u, 56u, 1u, d, p, NULL) ==
              BM_ERR_RANGE,
          "enc k+m=256");
    CHECK(bm_cpu_coding_rs_encode_u8(4u, 2u, UINT64_MAX / 3u, d, p, NULL) ==
              BM_ERR_RANGE,
          "enc byte count overflow");
    CHECK(bm_cpu_coding_rs_encode_u8(4u, 2u, 8u, d, d + 31, NULL) == BM_ERR_ARG,
          "enc overlap");
    CHECK(bm_cpu_coding_rs_encode_u8(4u, 2u, 8u, d, d + 32, NULL) == BM_OK,
          "enc adjacent");

    // rs_reconstruct
    CHECK(bm_cpu_coding_rs_reconstruct_u8(4u, 2u, 8u, d, NULL, 1u, p, NULL) ==
              BM_ERR_ARG,
          "rec erased NULL");
    CHECK(bm_cpu_coding_rs_reconstruct_u8(4u, 2u, 8u, d, er, 3u, p, NULL) ==
              BM_ERR_RANGE,
          "rec too many erasures");
    CHECK(bm_cpu_coding_rs_reconstruct_u8(4u, 2u, 8u, d, er, 3u, d, NULL) ==
              BM_ERR_RANGE,
          "rec too many beats overlap");
    uint32_t bad_er[2] = {6u, 0u}, dup_er[2] = {1u, 1u};
    CHECK(bm_cpu_coding_rs_reconstruct_u8(4u, 2u, 8u, d, bad_er, 2u, p, NULL) ==
              BM_ERR_RANGE,
          "rec index out of range");
    CHECK(bm_cpu_coding_rs_reconstruct_u8(4u, 2u, 8u, d, dup_er, 2u, p, NULL) ==
              BM_ERR_RANGE,
          "rec repeated index");
    CHECK(bm_cpu_coding_rs_reconstruct_u8(4u, 2u, 8u, d, bad_er, 2u, d + 40,
                                          NULL) == BM_ERR_ARG,
          "rec overlap beats erased range");
    CHECK(bm_cpu_coding_rs_reconstruct_u8(4u, 2u, 8u, d, bad_er, 2u, p,
                                          &bad_t) == BM_ERR_RANGE,
          "rec params");

    // fft
    CHECK(bm_cpu_coding_fft_rs_encode_u16(4u, 2u, 7u, d, p, NULL) ==
              BM_ERR_RANGE,
          "fft odd len");
    CHECK(bm_cpu_coding_fft_rs_encode_u16(65536u, 1u, 2u, d, p, NULL) ==
              BM_ERR_RANGE,
          "fft too many points");
    CHECK(bm_cpu_coding_fft_rs_encode_u16(4u, 2u, 8u, NULL, p, NULL) ==
              BM_ERR_ARG,
          "fft NULL");
    CHECK(bm_cpu_coding_fft_rs_encode_u16(4u, 2u, 8u, d, d + 8, NULL) ==
              BM_ERR_ARG,
          "fft overlap");
    CHECK(bm_cpu_coding_fft_rs_reconstruct_u16(4u, 2u, 8u, d, er, 3u, p,
                                               NULL) == BM_ERR_RANGE,
          "fft rec too many erasures");
    CHECK(bm_cpu_coding_fft_rs_reconstruct_u16(4u, 2u, 8u, d, dup_er, 2u, p,
                                               NULL) == BM_ERR_RANGE,
          "fft rec repeated index");
    CHECK(bm_cpu_coding_fft_rs_reconstruct_u16(4u, 2u, 8u, d, dup_er, 2u, d,
                                               NULL) == BM_ERR_ARG,
          "fft rec overlap beats erased range");
    CHECK(bm_cpu_coding_fft_rs_reconstruct_u16(4u, 2u, 0u, d, er, 2u, p,
                                               NULL) == BM_OK,
          "fft rec len 0");

    // decode
    CHECK(bm_cpu_coding_rs_decode_errors_u8(255u, 223u, 1u, NULL, NULL, p, cor,
                                            NULL) == BM_ERR_ARG,
          "dec NULL in");
    CHECK(bm_cpu_coding_rs_decode_errors_u8(256u, 223u, 1u, d, NULL, p, cor,
                                            NULL) == BM_ERR_RANGE,
          "dec n=256");
    CHECK(bm_cpu_coding_rs_decode_errors_u8(10u, 10u, 1u, d, NULL, p, cor,
                                            NULL) == BM_ERR_RANGE,
          "dec n == k");
    CHECK(bm_cpu_coding_rs_decode_errors_u8(10u, 4u, 2u, d, NULL, d + 5, cor,
                                            NULL) == BM_ERR_ARG,
          "dec partial overlap");
    CHECK(bm_cpu_coding_rs_decode_errors_u8(10u, 4u, 2u, d, p, p, cor, NULL) ==
              BM_ERR_ARG,
          "dec mask overlaps out");
    CHECK(bm_cpu_coding_rs_decode_errors_u8(10u, 4u, 2u, d, NULL, p,
                                            (int32_t *)(void *)(p + 16), NULL) ==
              BM_ERR_ARG,
          "dec corrected overlaps out");
    CHECK(bm_cpu_coding_rs_decode_errors_u8(10u, 4u, UINT64_MAX / 8u, d, NULL,
                                            p, cor, NULL) == BM_ERR_RANGE,
          "dec byte count overflow");
    CHECK(bm_cpu_coding_rs_decode_errors_u8(10u, 4u, 0u, d, NULL, p, cor,
                                            &bad_f) == BM_ERR_RANGE,
          "dec params");
    CHECK(bm_cpu_coding_rs_decode_errors_u8(10u, 4u, 0u, d, NULL, p, cor,
                                            NULL) == BM_OK,
          "dec batch 0");

    // rlnc
    CHECK(bm_cpu_coding_rlnc_solve_u8(65u, 4u, 1u, d, d, p, rk, NULL) ==
              BM_ERR_RANGE,
          "rlnc k=65");
    CHECK(bm_cpu_coding_rlnc_solve_u8(0u, 4u, 1u, d, d, p, rk, NULL) ==
              BM_ERR_RANGE,
          "rlnc k=0");
    CHECK(bm_cpu_coding_rlnc_solve_u8(0u, 4u, 1u, d, NULL, p, rk, NULL) ==
              BM_ERR_ARG,
          "rlnc NULL beats k=0");
    CHECK(bm_cpu_coding_rlnc_solve_u8(4u, 16u, 1u, d, p, p + 63, rk, NULL) ==
              BM_ERR_ARG,
          "rlnc payload overlaps out");
    CHECK(bm_cpu_coding_rlnc_solve_u8(4u, 16u, 1u, p, d, p + 15, rk, NULL) ==
              BM_ERR_ARG,
          "rlnc coef overlaps out");
    CHECK(bm_cpu_coding_rlnc_solve_u8(4u, 16u, 1u, d, d + 100, p,
                                      (uint32_t *)(void *)(p + 60), NULL) ==
              BM_ERR_ARG,
          "rlnc rank overlaps out");
    CHECK(bm_cpu_coding_rlnc_solve_u8(4u, UINT64_MAX / 2u, 1u, d, d, p, rk,
                                      NULL) == BM_ERR_RANGE,
          "rlnc byte count overflow");
    CHECK(bm_cpu_coding_rlnc_solve_u8(4u, 16u, 0u, d, d, p, rk, &bad_t) ==
              BM_ERR_RANGE,
          "rlnc params");
}

// ---------------------------------------------------------------------------
// CPU: 4 callers sharing the worker pool
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    int tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    uint64_t s = 777ull + (uint64_t)a->tid * 1009ull;
    const bm_coding_params p = {2u + (uint32_t)(a->tid & 1), 0u};
    const uint32_t k = 12u, m = 4u;
    const uint64_t len = 65536u + 128u * (uint64_t)a->tid;
    uint8_t *st = (uint8_t *)xmalloc((size_t)(k + m) * len);
    uint8_t *ref = (uint8_t *)xmalloc((size_t)m * len);
    uint8_t *out = (uint8_t *)xmalloc((size_t)m * len);
    fill_rand(st, (size_t)k * len, &s);
    const bm_coding_params one = {1u, 0u};
    uint32_t er[4] = {1u, 5u, 13u, 2u};
    for (int it = 0; it < 4; it++) {
        if (bm_cpu_coding_rs_encode_u8(k, m, len, st, st + (size_t)k * len,
                                       &p) != BM_OK ||
            bm_cpu_coding_rs_encode_u8(k, m, len, st, ref, &one) != BM_OK ||
            memcmp(ref, st + (size_t)k * len, (size_t)m * len) != 0) {
            a->fails++;
        }
        if (bm_cpu_coding_rs_reconstruct_u8(k, m, len, st, er, 4u, out, &p) !=
            BM_OK) {
            a->fails++;
        }
        for (uint32_t q = 0u; q < 4u; q++) {
            if (memcmp(out + (size_t)q * len, st + (size_t)er[q] * len, len) != 0) {
                a->fails++;
            }
        }
        if (bm_cpu_coding_fft_rs_encode_u16(k, m, len, st, st + (size_t)k * len,
                                            &p) != BM_OK ||
            bm_cpu_coding_fft_rs_encode_u16(k, m, len, st, ref, &one) != BM_OK ||
            memcmp(ref, st + (size_t)k * len, (size_t)m * len) != 0) {
            a->fails++;
        }
        if (bm_cpu_coding_fft_rs_reconstruct_u16(k, m, len, st, er, 4u, out,
                                                 &p) != BM_OK) {
            a->fails++;
        }
        for (uint32_t q = 0u; q < 4u; q++) {
            if (memcmp(out + (size_t)q * len, st + (size_t)er[q] * len, len) != 0) {
                a->fails++;
            }
        }
    }
    free(st);
    free(ref);
    free(out);

    dec_set d = mk_dec_set(255u, 223u, 600u, a->tid & 1, &s);
    uint8_t *dout = (uint8_t *)xmalloc(600u * 255u);
    int32_t *cor = (int32_t *)xmalloc(600u * 4u);
    for (int it = 0; it < 3; it++) {
        if (bm_cpu_coding_rs_decode_errors_u8(255u, 223u, 600u, d.rx, d.mask,
                                              dout, cor, &p) != BM_OK) {
            a->fails++;
        }
        for (uint64_t b = 0u; b < 600u; b++) {
            if (d.expect[b] >= 0 &&
                (cor[b] != d.expect[b] || memcmp(dout + b * 255u, d.cw + b * 255u, 255u) != 0)) {
                a->fails++;
            }
        }
    }
    free_dec_set(&d);
    free(dout);
    free(cor);

    rlnc_set r = mk_rlnc_set(16u, 1024u, 40u, &s);
    uint8_t *rout = (uint8_t *)xmalloc(40u * 16u * 1024u);
    uint32_t *rk = (uint32_t *)xmalloc(40u * 4u);
    for (int it = 0; it < 3; it++) {
        if (bm_cpu_coding_rlnc_solve_u8(16u, 1024u, 40u, r.a, r.y, rout, rk,
                                        &p) != BM_OK) {
            a->fails++;
        }
        for (uint64_t b = 0u; b < 40u; b++) {
            if (rk[b] != r.rank[b] ||
                (r.rank[b] == 16u &&
                 memcmp(rout + b * 16384u, r.x + b * 16384u, 16384u) != 0)) {
                a->fails++;
            }
        }
    }
    free_rlnc_set(&r);
    free(rout);
    free(rk);
    return NULL;
}

static void test_cpu_tsan_4thread(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan caller %d fails=%d", i,
              args[i].fails);
    }
}

// ---------------------------------------------------------------------------
// Metal: one description for the six operations
// ---------------------------------------------------------------------------

enum { OP_ENC = 0, OP_REC = 1, OP_FENC = 2, OP_FREC = 3, OP_DEC = 4, OP_RLNC = 5 };

static const char *op_name(int op)
{
    static const char *names[6] = {"rs_encode", "rs_reconstruct", "fft_encode",
                                   "fft_reconstruct", "decode", "rlnc"};
    return names[op];
}

// a, b: k, m (stripes), n, k (decode), k (rlnc). in holds the data, stripe,
// received words or payload; aux the erasure mask or coefficients.
typedef struct cod_case {
    int op;
    int ok;
    uint32_t a, b;
    uint64_t len, batch;
    uint32_t ne;
    uint32_t *erased;
    size_t in_bytes, aux_bytes, out_bytes;
    uint64_t res_count;
    uint8_t *in, *aux, *ref;
    int32_t *ref_res;
} cod_case;

static cod_case mk_case(int op, uint32_t a, uint32_t b, uint64_t len,
                        uint64_t batch, uint32_t ne, int with_mask,
                        uint64_t *s)
{
    cod_case c;
    memset(&c, 0, sizeof c);
    c.op = op;
    c.ok = 1;
    c.a = a;
    c.b = b;
    c.len = len;
    c.batch = batch;
    c.ne = ne;
    if (op <= OP_FREC) {
        const int rec = op == OP_REC || op == OP_FREC;
        const int fft = op == OP_FENC || op == OP_FREC;
        const size_t kl = (size_t)a * len, ml = (size_t)b * len;
        c.in_bytes = rec ? kl + ml : kl;
        c.out_bytes = rec ? (size_t)ne * len : ml;
        c.in = (uint8_t *)xmalloc(kl + ml);
        c.ref = (uint8_t *)xmalloc(c.out_bytes);
        fill_rand(c.in, kl, s);
        if (!rec) {
            c.ok = (fft ? bm_cpu_coding_fft_rs_encode_u16(a, b, len, c.in, c.ref, NULL)
                        : bm_cpu_coding_rs_encode_u8(a, b, len, c.in, c.ref, NULL)) == BM_OK;
            return c;
        }
        c.ok = (fft ? bm_cpu_coding_fft_rs_encode_u16(a, b, len, c.in, c.in + kl, NULL)
                    : bm_cpu_coding_rs_encode_u8(a, b, len, c.in, c.in + kl, NULL)) == BM_OK;
        c.erased = (uint32_t *)xmalloc((size_t)(ne > 0u ? ne : 1u) * 4u);
        pick_distinct(a + b, ne, c.erased, s);
        for (uint32_t q = 0u; q < ne; q++) {
            memcpy(c.ref + (size_t)q * len, c.in + (size_t)c.erased[q] * len, len);
            memset(c.in + (size_t)c.erased[q] * len, 0xC3, len);
        }
        return c;
    }
    if (op == OP_DEC) {
        dec_set d = mk_dec_set(a, b, batch, with_mask, s);
        c.in = d.rx;
        c.aux = d.mask;
        c.in_bytes = c.out_bytes = (size_t)batch * a;
        c.aux_bytes = with_mask ? c.in_bytes : 0u;
        c.res_count = batch;
        c.ref = (uint8_t *)xmalloc(c.out_bytes);
        c.ref_res = (int32_t *)xmalloc((size_t)batch * 4u);
        c.ok = bm_cpu_coding_rs_decode_errors_u8(a, b, batch, c.in, c.aux, c.ref,
                                                 c.ref_res, NULL) == BM_OK;
        free(d.cw);
        free(d.expect);
        return c;
    }
    rlnc_set r = mk_rlnc_set(a, len, batch, s);
    c.in = r.y;
    c.aux = r.a;
    c.in_bytes = c.out_bytes = (size_t)batch * a * len;
    c.aux_bytes = (size_t)batch * a * a;
    c.res_count = batch;
    c.ref = (uint8_t *)xmalloc(c.out_bytes);
    c.ref_res = (int32_t *)xmalloc((size_t)batch * 4u);
    c.ok = bm_cpu_coding_rlnc_solve_u8(a, len, batch, c.aux, c.in, c.ref,
                                       (uint32_t *)c.ref_res, NULL) == BM_OK;
    for (uint64_t q = 0u; q < batch; q++) {
        c.ok &= (uint32_t)c.ref_res[q] == r.rank[q];
    }
    free(r.x);
    free(r.rank);
    return c;
}

static void case_free(cod_case *c)
{
    free(c->erased);
    free(c->in);
    free(c->aux);
    free(c->ref);
    free(c->ref_res);
    memset(c, 0, sizeof *c);
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0u) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t case_items(const cod_case *c)
{
    return c->op >= OP_DEC ? c->batch : c->len;
}

// Granule of a cache-line-disjoint split, 0 when there is none.
static uint64_t case_step(const cod_case *c)
{
    if (c->op <= OP_FREC) return (c->len % 128u) == 0u ? 128u : 0u;
    const uint64_t row = c->op == OP_DEC ? c->a : (uint64_t)c->a * c->len;
    const uint64_t cl = 128u / gcd_u64(row, 128u);
    return cl * 32u / gcd_u64(cl, 32u);
}

static bm_status case_sync(bm_gpu_coding *g, const cod_case *c,
                           id<MTLBuffer> in, id<MTLBuffer> aux,
                           id<MTLBuffer> out, int32_t *res,
                           const bm_coding_params *p, bm_coding_info *info)
{
    void *bi = (__bridge void *)in, *ba = (__bridge void *)aux;
    void *bo = (__bridge void *)out;
    switch (c->op) {
    case OP_ENC:
        return bm_gpu_coding_rs_encode_u8(g, c->a, c->b, c->len, bi, bo, p, info);
    case OP_REC:
        return bm_gpu_coding_rs_reconstruct_u8(g, c->a, c->b, c->len, bi,
                                               c->erased, c->ne, bo, p, info);
    case OP_FENC:
        return bm_gpu_coding_fft_rs_encode_u16(g, c->a, c->b, c->len, bi, bo, p,
                                               info);
    case OP_FREC:
        return bm_gpu_coding_fft_rs_reconstruct_u16(g, c->a, c->b, c->len, bi,
                                                    c->erased, c->ne, bo, p,
                                                    info);
    case OP_DEC:
        return bm_gpu_coding_rs_decode_errors_u8(g, c->a, c->b, c->batch, bi, ba,
                                                 bo, res, p, info);
    default:
        return bm_gpu_coding_rlnc_solve_u8(g, c->a, c->len, c->batch, ba, bi, bo,
                                           (uint32_t *)res, p, info);
    }
}

static int case_match(const cod_case *c, const void *out, const int32_t *res)
{
    if (memcmp(out, c->ref, c->out_bytes) != 0) return 0;
    if (c->res_count > 0u && res != NULL &&
        memcmp(res, c->ref_res, (size_t)c->res_count * 4u) != 0) {
        return 0;
    }
    return 1;
}

static id<MTLBuffer> mk_shared(id<MTLDevice> dev, size_t bytes)
{
    const size_t sz = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil, "newBufferWithLength shared %zu", sz);
    return b;
}

static id<MTLBuffer> mk_shared_from(id<MTLDevice> dev, const void *src,
                                    size_t bytes)
{
    id<MTLBuffer> b = mk_shared(dev, bytes);
    if (b != nil && src != NULL && bytes > 0u) memcpy(b.contents, src, bytes);
    return b;
}

static id<MTLBuffer> mk_private(id<MTLDevice> dev, size_t bytes)
{
    const size_t sz = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModePrivate];
    CHECK(b != nil, "newBufferWithLength private %zu", sz);
    return b;
}

static id<MTLBuffer> mk_shared_off4(id<MTLDevice> dev, size_t payload)
{
    id<MTLBuffer> b = [dev newBufferWithLength:payload + 8u
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil, "newBufferWithLength off4 %zu", payload);
    if (b != nil) memset(b.contents, 0xA5, payload + 8u);
    return b;
}

static void check_canaries(id<MTLBuffer> b, size_t payload, const char *tag)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < 4u; i++) {
        CHECK(p[i] == 0xA5u, "leading canary %s[%zu]=0x%02x", tag, i, p[i]);
        CHECK(p[4u + payload + i] == 0xA5u, "trailing canary %s[%zu]=0x%02x",
              tag, i, p[4u + payload + i]);
    }
}

static void blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src,
                      id<MTLBuffer> dst, size_t bytes)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src
             sourceOffset:0u
                 toBuffer:dst
        destinationOffset:0u
                     size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static const char *mode_name(int md)
{
    static const char *names[4] = {"AUTO", "GPU", "CPU", "HETERO"};
    return names[md];
}

// ---------------------------------------------------------------------------
// Metal: bit-exact parity of every mode with the CPU engine
// ---------------------------------------------------------------------------

typedef struct case_shape {
    int op;
    uint32_t a, b;
    uint64_t len, batch;
    uint32_t ne;
    int mask;
} case_shape;

static const case_shape k_parity_shapes[] = {
    {OP_ENC, 16u, 4u, 1u << 20, 0u, 0u, 0},
    {OP_ENC, 10u, 4u, 1000u, 0u, 0u, 0},
    {OP_ENC, 64u, 16u, 8192u + 128u, 0u, 0u, 0},
    {OP_ENC, 3u, 7u, 4096u, 0u, 0u, 0},
    {OP_ENC, 200u, 54u, 640u, 0u, 0u, 0},
    {OP_REC, 16u, 4u, 1u << 20, 0u, 4u, 0},
    {OP_REC, 10u, 4u, 1000u, 0u, 3u, 0},
    {OP_REC, 64u, 16u, 8192u + 128u, 0u, 16u, 0},
    {OP_REC, 200u, 54u, 640u, 0u, 54u, 0},
    {OP_FENC, 256u, 64u, 65536u, 0u, 0u, 0},
    {OP_FENC, 1u, 1u, 64u, 0u, 0u, 0},
    {OP_FENC, 5u, 3u, 130u, 0u, 0u, 0},
    {OP_FENC, 100u, 50u, 1026u, 0u, 0u, 0},
    {OP_FENC, 1000u, 300u, 2048u, 0u, 0u, 0},
    {OP_FENC, 4096u, 1024u, 256u, 0u, 0u, 0},
    {OP_FENC, 2048u, 512u, 8192u, 0u, 0u, 0},
    {OP_FREC, 256u, 64u, 65536u, 0u, 64u, 0},
    {OP_FREC, 1u, 1u, 64u, 0u, 1u, 0},
    {OP_FREC, 33u, 1u, 256u, 0u, 1u, 0},
    {OP_FREC, 100u, 50u, 1026u, 0u, 37u, 0},
    {OP_FREC, 1000u, 300u, 2048u, 0u, 300u, 0},
    {OP_FREC, 4096u, 1024u, 256u, 0u, 1024u, 0},
    {OP_FREC, 2048u, 512u, 8192u, 0u, 512u, 0},
    {OP_DEC, 255u, 223u, 0u, 5000u, 0u, 0},
    {OP_DEC, 255u, 223u, 0u, 5000u, 0u, 1},
    {OP_DEC, 255u, 239u, 0u, 3000u, 0u, 1},
    {OP_DEC, 40u, 20u, 0u, 1000u, 0u, 1},
    {OP_DEC, 255u, 1u, 0u, 300u, 0u, 0},
    {OP_DEC, 7u, 3u, 0u, 999u, 0u, 1},
    {OP_RLNC, 16u, 0u, 4096u, 256u, 0u, 0},
    {OP_RLNC, 32u, 0u, 4096u, 150u, 0u, 0},
    {OP_RLNC, 64u, 0u, 4096u, 40u, 0u, 0},
    {OP_RLNC, 5u, 0u, 1001u, 77u, 0u, 0},
    {OP_RLNC, 1u, 0u, 64u, 10u, 0u, 0},
    {OP_RLNC, 64u, 0u, 100u, 9u, 0u, 0},
};

static void test_hw_parity(id<MTLDevice> dev, bm_gpu_coding *const ctx[4])
{
    uint64_t s = 0x9A21ull;
    const float fixed[3] = {0.01f, 0.5f, 0.99f};
    for (size_t t = 0u; t < sizeof k_parity_shapes / sizeof k_parity_shapes[0];
         t++) {
        @autoreleasepool {
            const case_shape *sh = &k_parity_shapes[t];
            cod_case c = mk_case(sh->op, sh->a, sh->b, sh->len, sh->batch,
                                 sh->ne, sh->mask, &s);
            CHECK(c.ok, "parity setup %s", op_name(c.op));
            id<MTLBuffer> in = mk_shared_from(dev, c.in, c.in_bytes);
            id<MTLBuffer> aux = c.aux != NULL
                                    ? mk_shared_from(dev, c.aux, c.aux_bytes)
                                    : nil;
            id<MTLBuffer> out = mk_shared(dev, c.out_bytes);
            int32_t *res = (int32_t *)xmalloc((size_t)(c.res_count + 1u) * 4u);
            const uint64_t items = case_items(&c), step = case_step(&c);
            for (int md = 0; md < 4 + 3; md++) {
                const int mode = md < 4 ? md : BM_CODING_HETERO;
                if (md >= 4) {
                    CHECK(bm_gpu_coding_set_split(ctx[mode], fixed[md - 4]) ==
                              BM_OK,
                          "fixed split");
                }
                memset(out.contents, 0x77, c.out_bytes);
                memset(res, 0x55, (size_t)(c.res_count + 1u) * 4u);
                bm_coding_info info;
                const bm_status st =
                    case_sync(ctx[mode], &c, in, aux, out, res, NULL, &info);
                CHECK(st == BM_OK && case_match(&c, out.contents, res),
                      "parity %s %s a=%u b=%u len=%llu batch=%llu split=%.2f "
                      "st=%d gpu=%llu cpu=%llu",
                      op_name(c.op), mode_name(mode), c.a, c.b,
                      (unsigned long long)c.len, (unsigned long long)c.batch,
                      md >= 4 ? (double)fixed[md - 4] : 0.0, st,
                      (unsigned long long)info.gpu_items,
                      (unsigned long long)info.cpu_items);
                CHECK(info.gpu_items + info.cpu_items == items,
                      "parity %s %s items %llu + %llu != %llu", op_name(c.op),
                      mode_name(mode), (unsigned long long)info.gpu_items,
                      (unsigned long long)info.cpu_items,
                      (unsigned long long)items);
                if (mode == BM_CODING_GPU) {
                    CHECK(info.gpu_items == items && info.gpu_ns > 0.0,
                          "GPU mode runs on the GPU %s", op_name(c.op));
                }
                if (mode == BM_CODING_CPU) {
                    CHECK(info.cpu_items == items, "CPU mode runs on the CPU");
                }
                if (mode == BM_CODING_HETERO) {
                    if (step == 0u || items <= step) {
                        CHECK(info.gpu_items == 0u || info.cpu_items == 0u,
                              "no disjoint split runs whole %s len=%llu",
                              op_name(c.op), (unsigned long long)c.len);
                    } else if (md >= 4) {
                        CHECK(info.gpu_items > 0u && info.cpu_items > 0u &&
                                  info.gpu_items % step == 0u,
                              "fixed split %.2f %s gpu=%llu cpu=%llu step=%llu",
                              (double)fixed[md - 4], op_name(c.op),
                              (unsigned long long)info.gpu_items,
                              (unsigned long long)info.cpu_items,
                              (unsigned long long)step);
                    }
                }
            }
            CHECK(bm_gpu_coding_set_split(ctx[BM_CODING_HETERO], 0.0f) == BM_OK,
                  "adaptive split");
            if (c.op == OP_DEC || c.op == OP_RLNC) {
                for (int md = 0; md < 4; md++) {
                    memset(out.contents, 0x77, c.out_bytes);
                    const bm_status st =
                        case_sync(ctx[md], &c, in, aux, out, NULL, NULL, NULL);
                    int any_fail = 0;
                    for (uint64_t q = 0u; q < c.res_count; q++) {
                        any_fail |= c.op == OP_DEC ? c.ref_res[q] < 0
                                                   : (uint32_t)c.ref_res[q] != c.a;
                    }
                    CHECK(st == (any_fail ? BM_ERR_RANGE : BM_OK) &&
                              memcmp(out.contents, c.ref, c.out_bytes) == 0,
                          "%s %s without per-item output st=%d", op_name(c.op),
                          mode_name(md), st);
                }
            }
            if (c.op == OP_DEC) {
                id<MTLBuffer> io = mk_shared_from(dev, c.in, c.in_bytes);
                CHECK(case_sync(ctx[BM_CODING_GPU], &c, io, aux, io, res, NULL,
                                NULL) == BM_OK &&
                          case_match(&c, io.contents, res),
                      "decode in place GPU");
            }
            free(res);
            case_free(&c);
        }
    }
}

// ---------------------------------------------------------------------------
// Metal: MTLStorageModePrivate acceptance by mode
// ---------------------------------------------------------------------------

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                   bm_gpu_coding *const ctx[4])
{
    uint64_t s = 0x9417ull;
    cod_case cs[6];
    cs[0] = mk_case(OP_ENC, 4u, 2u, 256u, 0u, 0u, 0, &s);
    cs[1] = mk_case(OP_REC, 4u, 2u, 256u, 0u, 2u, 0, &s);
    cs[2] = mk_case(OP_FENC, 4u, 2u, 256u, 0u, 0u, 0, &s);
    cs[3] = mk_case(OP_FREC, 4u, 2u, 256u, 0u, 2u, 0, &s);
    cs[4] = mk_case(OP_DEC, 15u, 11u, 0u, 4u, 0u, 1, &s);
    cs[5] = mk_case(OP_RLNC, 4u, 0u, 64u, 3u, 0u, 0, &s);
    for (int i = 0; i < 6; i++) {
        @autoreleasepool {
            cod_case *c = &cs[i];
            CHECK(c->ok, "private setup %s", op_name(c->op));
            const int has_aux = c->aux != NULL;
            const size_t sz[3] = {c->in_bytes, c->aux_bytes, c->out_bytes};
            id<MTLBuffer> sh[3], pr[3];
            const void *src[3] = {c->in, c->aux, NULL};
            for (int k = 0; k < 3; k++) {
                if (k == 1 && !has_aux) {
                    sh[k] = pr[k] = nil;
                    continue;
                }
                sh[k] = mk_shared_from(dev, src[k], sz[k]);
                pr[k] = mk_private(dev, sz[k]);
                if (src[k] != NULL) blit_copy(q, sh[k], pr[k], sz[k]);
            }
            int32_t res[8];
            for (int slot = 0; slot < 3; slot++) {
                if (slot == 1 && !has_aux) continue;
                id<MTLBuffer> b[3];
                for (int k = 0; k < 3; k++) b[k] = k == slot ? pr[k] : sh[k];
                CHECK(case_sync(ctx[BM_CODING_CPU], c, b[0], b[1], b[2], res,
                                NULL, NULL) == BM_ERR_ARG,
                      "private %s CPU slot %d", op_name(c->op), slot);
                CHECK(case_sync(ctx[BM_CODING_HETERO], c, b[0], b[1], b[2], res,
                                NULL, NULL) == BM_ERR_ARG,
                      "private %s HETERO slot %d", op_name(c->op), slot);
            }
            const int two[2] = {BM_CODING_GPU, BM_CODING_AUTO};
            for (int k = 0; k < 2; k++) {
                memset(res, 0x55, sizeof res);
                CHECK(case_sync(ctx[two[k]], c, pr[0], pr[1], pr[2], res, NULL,
                                NULL) == BM_OK,
                      "private %s all slots %s", op_name(c->op),
                      mode_name(two[k]));
                id<MTLBuffer> back = mk_shared(dev, c->out_bytes);
                blit_copy(q, pr[2], back, c->out_bytes);
                CHECK(case_match(c, back.contents, res), "private %s parity %s",
                      op_name(c->op), mode_name(two[k]));
            }
        }
    }
    for (int i = 0; i < 6; i++) case_free(&cs[i]);
}

// ---------------------------------------------------------------------------
// Metal: six encodes in one command buffer at 4-byte offsets
// ---------------------------------------------------------------------------

static void test_hw_encode_chain(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                 bm_gpu_coding *g)
{
    const size_t off4 = 4u;
    uint64_t s = 0xC4A1ull;

    const uint32_t k = 10u, m = 4u;
    const uint64_t len = 4096u + 64u;
    const uint32_t er[3] = {2u, 11u, 7u};
    id<MTLBuffer> S = mk_shared_off4(dev, (k + m) * len);
    id<MTLBuffer> R = mk_shared_off4(dev, 3u * len);
    uint8_t *sp = (uint8_t *)S.contents + off4;
    fill_rand(sp, k * len, &s);
    uint8_t *rs_ref = (uint8_t *)xmalloc(m * len);
    CHECK(bm_cpu_coding_rs_encode_u8(k, m, len, sp, rs_ref, NULL) == BM_OK,
          "chain rs reference");

    const uint32_t fk = 40u, fm = 24u;
    const uint64_t flen = 1024u + 8u;
    uint32_t fer[24];
    pick_distinct(fk + fm, fm, fer, &s);
    id<MTLBuffer> F = mk_shared_off4(dev, (fk + fm) * flen);
    id<MTLBuffer> RF = mk_shared_off4(dev, fm * flen);
    uint8_t *fp = (uint8_t *)F.contents + off4;
    fill_rand(fp, fk * flen, &s);
    uint8_t *fft_ref = (uint8_t *)xmalloc(fm * flen);
    CHECK(bm_cpu_coding_fft_rs_encode_u16(fk, fm, flen, fp, fft_ref, NULL) ==
              BM_OK,
          "chain fft reference");

    cod_case dc = mk_case(OP_DEC, 255u, 223u, 0u, 777u, 0u, 1, &s);
    id<MTLBuffer> D = mk_shared_off4(dev, dc.in_bytes);
    id<MTLBuffer> M = mk_shared_off4(dev, dc.aux_bytes);
    id<MTLBuffer> C = mk_shared_off4(dev, dc.res_count * 4u);
    memcpy((uint8_t *)D.contents + off4, dc.in, dc.in_bytes);
    memcpy((uint8_t *)M.contents + off4, dc.aux, dc.aux_bytes);

    cod_case lc = mk_case(OP_RLNC, 8u, 0u, 512u + 4u, 33u, 0u, 0, &s);
    id<MTLBuffer> A = mk_shared_off4(dev, lc.aux_bytes);
    id<MTLBuffer> Y = mk_shared_off4(dev, lc.in_bytes);
    id<MTLBuffer> X = mk_shared_off4(dev, lc.out_bytes);
    id<MTLBuffer> RK = mk_shared_off4(dev, lc.res_count * 4u);
    memcpy((uint8_t *)A.contents + off4, lc.aux, lc.aux_bytes);
    memcpy((uint8_t *)Y.contents + off4, lc.in, lc.in_bytes);
    CHECK(dc.ok && lc.ok, "chain decode and rlnc references");

    id<MTLCommandBuffer> cb = [q commandBuffer];
    void *vcb = (__bridge void *)cb;
    CHECK(bm_gpu_coding_rs_encode_u8_encode(g, vcb, k, m, len, (__bridge void *)S,
                                            off4, (__bridge void *)S,
                                            off4 + k * len) == BM_OK,
          "chain rs encode");
    CHECK(bm_gpu_coding_rs_reconstruct_u8_encode(g, vcb, k, m, len,
                                                 (__bridge void *)S, off4, er, 3u,
                                                 (__bridge void *)R, off4) == BM_OK,
          "chain rs reconstruct");
    CHECK(bm_gpu_coding_fft_rs_encode_u16_encode(g, vcb, fk, fm, flen,
                                                 (__bridge void *)F, off4,
                                                 (__bridge void *)F,
                                                 off4 + fk * flen) == BM_OK,
          "chain fft encode");
    CHECK(bm_gpu_coding_fft_rs_reconstruct_u16_encode(
              g, vcb, fk, fm, flen, (__bridge void *)F, off4, fer, fm,
              (__bridge void *)RF, off4) == BM_OK,
          "chain fft reconstruct");
    CHECK(bm_gpu_coding_rs_decode_errors_u8_encode(
              g, vcb, 255u, 223u, dc.batch, (__bridge void *)D, off4,
              (__bridge void *)M, off4, (__bridge void *)D, off4,
              (__bridge void *)C, off4) == BM_OK,
          "chain decode in place");
    CHECK(bm_gpu_coding_rlnc_solve_u8_encode(
              g, vcb, lc.a, lc.len, lc.batch, (__bridge void *)A, off4,
              (__bridge void *)Y, off4, (__bridge void *)X, off4,
              (__bridge void *)RK, off4) == BM_OK,
          "chain rlnc");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chain status %ld",
          (long)cb.status);

    CHECK(memcmp(sp + k * len, rs_ref, m * len) == 0, "chain rs parity");
    int ok = 1;
    for (uint32_t i = 0u; i < 3u; i++) {
        const uint8_t *want = er[i] < k ? sp + er[i] * len
                                        : rs_ref + (er[i] - k) * len;
        ok &= memcmp((uint8_t *)R.contents + off4 + i * len, want, len) == 0;
    }
    CHECK(ok, "chain rs reconstruct reads parity from the same buffer");
    CHECK(memcmp(fp + fk * flen, fft_ref, fm * flen) == 0, "chain fft parity");
    ok = 1;
    for (uint32_t i = 0u; i < fm; i++) {
        const uint8_t *want = fer[i] < fk ? fp + fer[i] * flen
                                          : fft_ref + (fer[i] - fk) * flen;
        ok &= memcmp((uint8_t *)RF.contents + off4 + i * flen, want, flen) == 0;
    }
    CHECK(ok, "chain fft reconstruct");
    CHECK(case_match(&dc, (uint8_t *)D.contents + off4,
                     (const int32_t *)(const void *)((uint8_t *)C.contents + off4)),
          "chain decode");
    CHECK(case_match(&lc, (uint8_t *)X.contents + off4,
                     (const int32_t *)(const void *)((uint8_t *)RK.contents + off4)),
          "chain rlnc");
    check_canaries(S, (k + m) * len, "S");
    check_canaries(R, 3u * len, "R");
    check_canaries(F, (fk + fm) * flen, "F");
    check_canaries(RF, fm * flen, "RF");
    check_canaries(D, dc.in_bytes, "D");
    check_canaries(M, dc.aux_bytes, "M");
    check_canaries(C, dc.res_count * 4u, "C");
    check_canaries(A, lc.aux_bytes, "A");
    check_canaries(Y, lc.in_bytes, "Y");
    check_canaries(X, lc.out_bytes, "X");
    check_canaries(RK, lc.res_count * 4u, "RK");
    free(rs_ref);
    free(fft_ref);
    case_free(&dc);
    case_free(&lc);
}

static void test_hw_encode_args(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                bm_gpu_coding *g)
{
    id<MTLBuffer> a = mk_shared(dev, 8192u), b = mk_shared(dev, 8192u);
    id<MTLBuffer> c = mk_shared(dev, 8192u), small = mk_shared(dev, 64u);
    void *va = (__bridge void *)a, *vb = (__bridge void *)b;
    void *vc = (__bridge void *)c, *vs = (__bridge void *)small;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    void *vcb = (__bridge void *)cb;
    const uint32_t er[2] = {0u, 5u}, dup[2] = {3u, 3u};

    CHECK(bm_gpu_coding_rs_encode_u8_encode(NULL, vcb, 4u, 2u, 64u, va, 0u, vb,
                                            0u) == BM_ERR_ARG,
          "encode NULL ctx");
    CHECK(bm_gpu_coding_rs_encode_u8_encode(g, NULL, 4u, 2u, 64u, va, 0u, vb,
                                            0u) == BM_ERR_ARG,
          "encode NULL command buffer");
    CHECK(bm_gpu_coding_rs_encode_u8_encode(g, NULL, 0u, 2u, 64u, va, 0u, vb,
                                            0u) == BM_ERR_ARG,
          "NULL command buffer beats k=0");
    CHECK(bm_gpu_coding_rs_encode_u8_encode(g, vcb, 0u, 2u, 64u, vs, 0u, vb,
                                            0u) == BM_ERR_RANGE,
          "k=0 beats small buffer");
    CHECK(bm_gpu_coding_rs_encode_u8_encode(g, vcb, 4u, 2u, 64u, vs, 0u, vb,
                                            0u) == BM_ERR_ARG,
          "encode buffer too small");
    CHECK(bm_gpu_coding_rs_encode_u8_encode(g, vcb, 4u, 2u, 64u, va, 2u, vb,
                                            0u) == BM_ERR_ARG,
          "encode offset not a multiple of 4");
    CHECK(bm_gpu_coding_rs_encode_u8_encode(g, vcb, 4u, 2u, 64u, va, 0u, va,
                                            252u) == BM_ERR_ARG,
          "encode overlap");
    CHECK(bm_gpu_coding_rs_encode_u8_encode(g, vcb, 4u, 2u, 64u, va, 0u, va,
                                            256u) == BM_OK,
          "encode adjacent in one buffer");
    CHECK(bm_gpu_coding_rs_reconstruct_u8_encode(g, vcb, 4u, 2u, 64u, va, 0u,
                                                 dup, 2u, vb, 0u) ==
              BM_ERR_RANGE,
          "reconstruct repeated index");
    CHECK(bm_gpu_coding_rs_reconstruct_u8_encode(g, vcb, 4u, 2u, 64u, va, 0u,
                                                 dup, 2u, vs, 2u) == BM_ERR_ARG,
          "misaligned output beats repeated index");
    CHECK(bm_gpu_coding_rs_reconstruct_u8_encode(g, vcb, 4u, 2u, 64u, va, 0u,
                                                 er, 3u, vb, 0u) == BM_ERR_RANGE,
          "reconstruct too many erasures");
    CHECK(bm_gpu_coding_rs_reconstruct_u8_encode(g, vcb, 4u, 2u, 64u, va, 0u,
                                                 NULL, 2u, vb, 0u) == BM_ERR_ARG,
          "reconstruct NULL erased");
    CHECK(bm_gpu_coding_fft_rs_encode_u16_encode(g, vcb, 4u, 2u, 63u, va, 0u, vb,
                                                 0u) == BM_ERR_RANGE,
          "fft odd length");
    CHECK(bm_gpu_coding_fft_rs_reconstruct_u16_encode(g, vcb, 4u, 2u, 64u, va,
                                                      0u, er, 2u, va, 64u) ==
              BM_ERR_ARG,
          "fft reconstruct overlap");
    CHECK(bm_gpu_coding_rs_decode_errors_u8_encode(g, vcb, 255u, 223u, 4u, va,
                                                   0u, NULL, 0u, vb, 0u, NULL,
                                                   0u) == BM_ERR_ARG,
          "decode corrected_buf nil");
    CHECK(bm_gpu_coding_rs_decode_errors_u8_encode(g, vcb, 255u, 223u, 4u, va,
                                                   0u, NULL, 0u, va, 4u, vc,
                                                   0u) == BM_ERR_ARG,
          "decode partial overlap");
    CHECK(bm_gpu_coding_rs_decode_errors_u8_encode(g, vcb, 255u, 223u, 4u, va,
                                                   0u, vb, 0u, vb, 0u, vc,
                                                   0u) == BM_ERR_ARG,
          "decode mask is out");
    CHECK(bm_gpu_coding_rs_decode_errors_u8_encode(g, vcb, 255u, 255u, 4u, va,
                                                   0u, NULL, 0u, vb, 0u, vc,
                                                   0u) == BM_ERR_RANGE,
          "decode n == k");
    CHECK(bm_gpu_coding_rs_decode_errors_u8_encode(g, vcb, 255u, 223u, 4u, va,
                                                   0u, NULL, 0u, vb, 0u, vc,
                                                   2u) == BM_ERR_ARG,
          "decode corrected offset");
    CHECK(bm_gpu_coding_rlnc_solve_u8_encode(g, vcb, 4u, 64u, 2u, va, 0u, vb, 0u,
                                             vc, 0u, NULL, 0u) == BM_ERR_ARG,
          "rlnc rank_buf nil");
    CHECK(bm_gpu_coding_rlnc_solve_u8_encode(g, vcb, 65u, 64u, 2u, va, 0u, vb,
                                             0u, vc, 0u, vs, 0u) == BM_ERR_RANGE,
          "rlnc k=65");
    CHECK(bm_gpu_coding_rlnc_solve_u8_encode(g, vcb, 4u, 64u, 2u, va, 0u, vb, 0u,
                                             vc, 0u, vc, 508u) == BM_ERR_ARG,
          "rlnc rank overlaps out");
    CHECK(bm_gpu_coding_rlnc_solve_u8_encode(g, vcb, 4u, 64u, 2u, va, 0u, vb, 0u,
                                             vc, 0u, vc, 4096u) == BM_OK,
          "rlnc rank after out in one buffer");
    CHECK(bm_gpu_coding_rlnc_solve_u8_encode(g, vcb, 4u, 64u, 0u, va, 0u, vb, 0u,
                                             vc, 0u, vs, 0u) == BM_OK,
          "rlnc batch 0");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "args command buffer");
}

// More encodes in flight than the pool keeps: every slot stays private to
// its command buffer until that buffer signals.
static void test_hw_pool_back_to_back(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                      bm_gpu_coding *g)
{
    enum { N = 12 };
    uint64_t s = 0xB2Bull;
    const uint32_t k = 8u, m = 4u;
    const uint64_t len = 65536u;
    id<MTLBuffer> D[N], P[N], DI[N], DO[N], DC[N], RY[N], RX[N], RR[N];
    uint8_t *pref[N];
    cod_case dc[N], lc[N];
    id<MTLCommandBuffer> cbs[N];
    for (int i = 0; i < N; i++) {
        D[i] = mk_shared(dev, k * len);
        P[i] = mk_shared(dev, m * len);
        fill_rand((uint8_t *)D[i].contents, k * len, &s);
        pref[i] = (uint8_t *)xmalloc(m * len);
        CHECK(bm_cpu_coding_rs_encode_u8(k, m, len, D[i].contents, pref[i],
                                         NULL) == BM_OK,
              "pool reference");
        dc[i] = mk_case(OP_DEC, 255u, 223u, 0u, 300u + 64u * (uint64_t)i, 0u,
                        0, &s);
        DI[i] = mk_shared_from(dev, dc[i].in, dc[i].in_bytes);
        DO[i] = mk_shared(dev, dc[i].out_bytes);
        DC[i] = mk_shared(dev, dc[i].res_count * 4u);
        lc[i] = mk_case(OP_RLNC, 16u, 0u, 256u, 20u + (uint64_t)i, 0u, 0, &s);
        RY[i] = mk_shared_from(dev, lc[i].in, lc[i].in_bytes);
        RX[i] = mk_shared(dev, lc[i].out_bytes);
        RR[i] = mk_shared(dev, lc[i].res_count * 4u);
        CHECK(dc[i].ok && lc[i].ok, "pool case setup");
    }
    for (int i = 0; i < N; i++) {
        id<MTLBuffer> A = mk_shared_from(dev, lc[i].aux, lc[i].aux_bytes);
        cbs[i] = [q commandBuffer];
        void *vcb = (__bridge void *)cbs[i];
        CHECK(bm_gpu_coding_rs_encode_u8_encode(g, vcb, k, m, len,
                                                (__bridge void *)D[i], 0u,
                                                (__bridge void *)P[i], 0u) ==
                  BM_OK,
              "pool rs encode %d", i);
        CHECK(bm_gpu_coding_rs_decode_errors_u8_encode(
                  g, vcb, 255u, 223u, dc[i].batch, (__bridge void *)DI[i], 0u,
                  NULL, 0u, (__bridge void *)DO[i], 0u, (__bridge void *)DC[i],
                  0u) == BM_OK,
              "pool decode %d", i);
        CHECK(bm_gpu_coding_rlnc_solve_u8_encode(
                  g, vcb, 16u, 256u, lc[i].batch, (__bridge void *)A, 0u,
                  (__bridge void *)RY[i], 0u, (__bridge void *)RX[i], 0u,
                  (__bridge void *)RR[i], 0u) == BM_OK,
              "pool rlnc %d", i);
        [cbs[i] commit];
    }
    for (int i = 0; i < N; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted,
              "pool command buffer %d", i);
        CHECK(memcmp(P[i].contents, pref[i], m * len) == 0, "pool parity %d", i);
        CHECK(case_match(&dc[i], DO[i].contents,
                         (const int32_t *)DC[i].contents),
              "pool decode %d", i);
        CHECK(case_match(&lc[i], RX[i].contents,
                         (const int32_t *)RR[i].contents),
              "pool rlnc %d", i);
        free(pref[i]);
        case_free(&dc[i]);
        case_free(&lc[i]);
    }
}

// ---------------------------------------------------------------------------
// Metal: synchronous status priority
// ---------------------------------------------------------------------------

static void test_hw_status_priority(id<MTLDevice> dev, bm_gpu_coding *const ctx[4])
{
    bm_gpu_coding *gg = ctx[BM_CODING_GPU], *gc = ctx[BM_CODING_CPU];
    id<MTLBuffer> a = mk_shared(dev, 8192u), b = mk_shared(dev, 8192u);
    id<MTLBuffer> pa = mk_private(dev, 8192u), small = mk_shared(dev, 64u);
    void *va = (__bridge void *)a, *vb = (__bridge void *)b;
    void *vp = (__bridge void *)pa, *vs = (__bridge void *)small;
    const bm_coding_params bad = {17u, 0u};
    const uint32_t dup[2] = {1u, 1u};
    int32_t cor[8];

    CHECK(bm_gpu_coding_rs_encode_u8(NULL, 4u, 2u, 64u, va, vb, NULL, NULL) ==
              BM_ERR_ARG,
          "sync NULL ctx");
    CHECK(bm_gpu_coding_rs_encode_u8(gg, 4u, 2u, 64u, NULL, vb, &bad, NULL) ==
              BM_ERR_ARG,
          "sync NULL buffer beats params");
    CHECK(bm_gpu_coding_rs_encode_u8(gg, 0u, 2u, 64u, va, vb, &bad, NULL) ==
              BM_ERR_RANGE,
          "sync params");
    CHECK(bm_gpu_coding_rs_encode_u8(gc, 0u, 2u, 64u, vp, vb, NULL, NULL) ==
              BM_ERR_RANGE,
          "sync shape beats private");
    CHECK(bm_gpu_coding_rs_reconstruct_u8(gc, 4u, 2u, 64u, vp, dup, 2u, vb, NULL,
                                          NULL) == BM_ERR_ARG,
          "sync private beats repeated index");
    CHECK(bm_gpu_coding_rs_reconstruct_u8(gg, 4u, 2u, 64u, va, dup, 2u, vb, NULL,
                                          NULL) == BM_ERR_RANGE,
          "sync repeated index");
    CHECK(bm_gpu_coding_rs_reconstruct_u8(gg, 4u, 2u, 64u, va, dup, 2u, vs, NULL,
                                          NULL) == BM_ERR_ARG,
          "sync small out beats repeated index");
    CHECK(bm_gpu_coding_rs_encode_u8(gg, 4u, 2u, 64u, vs, vb, NULL, NULL) ==
              BM_ERR_ARG,
          "sync buffer too small");
    CHECK(bm_gpu_coding_rs_encode_u8(gg, 4u, 2u, 64u, va, va, NULL, NULL) ==
              BM_ERR_ARG,
          "sync in == out");
    CHECK(bm_gpu_coding_fft_rs_encode_u16(gg, 4u, 2u, 65u, va, vb, NULL, NULL) ==
              BM_ERR_RANGE,
          "sync fft odd length");
    CHECK(bm_gpu_coding_rs_decode_errors_u8(gg, 255u, 223u, 4u, va, NULL, vb,
                                            (int32_t *)a.contents, NULL,
                                            NULL) == BM_ERR_ARG,
          "sync corrected overlaps input");
    CHECK(bm_gpu_coding_rs_decode_errors_u8(gg, 255u, 223u, 4u, va, vb, vb, cor,
                                            NULL, NULL) == BM_ERR_ARG,
          "sync mask is out");
    CHECK(bm_gpu_coding_rs_decode_errors_u8(gg, 1u, 1u, 4u, va, NULL, vb, cor,
                                            NULL, NULL) == BM_ERR_RANGE,
          "sync decode n == k");
    CHECK(bm_gpu_coding_rlnc_solve_u8(gg, 65u, 4u, 1u, va, va, vb, NULL, NULL,
                                      NULL) == BM_ERR_RANGE,
          "sync rlnc k=65");
    CHECK(bm_gpu_coding_rlnc_solve_u8(gg, 4u, 64u, 2u, va, vb, vb, NULL, NULL,
                                      NULL) == BM_ERR_ARG,
          "sync rlnc payload is out");
    CHECK(bm_gpu_coding_rlnc_solve_u8(gg, 4u, 64u, 0u, va, va, vb, NULL, NULL,
                                      NULL) == BM_OK,
          "sync rlnc batch 0");
}

// ---------------------------------------------------------------------------
// Metal: HETERO split control and recalibration
// ---------------------------------------------------------------------------

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            bm_gpu_coding *g_het)
{
    CHECK(bm_gpu_coding_set_split(g_het, -0.1f) == BM_ERR_ARG, "split -0.1");
    CHECK(bm_gpu_coding_set_split(g_het, 1.0f) == BM_ERR_ARG, "split 1.0");
    CHECK(bm_gpu_coding_set_split(g_het, NAN) == BM_ERR_ARG, "split NaN");
    CHECK(bm_gpu_coding_set_split(g_het, INFINITY) == BM_ERR_ARG, "split inf");
    CHECK(bm_gpu_coding_set_split(NULL, 0.5f) == BM_ERR_ARG, "split NULL");
    CHECK(bm_gpu_coding_set_split(g_het, 0.0f) == BM_OK, "adaptive");

    uint64_t s = 0x4E7ull;
    const case_shape shapes[6] = {
        {OP_ENC, 16u, 4u, 1u << 20, 0u, 0u, 0},
        {OP_REC, 16u, 4u, 1u << 20, 0u, 4u, 0},
        {OP_FENC, 256u, 64u, 16384u, 0u, 0u, 0},
        {OP_FREC, 256u, 64u, 16384u, 0u, 64u, 0},
        {OP_DEC, 255u, 223u, 0u, 20000u, 0u, 1},
        {OP_RLNC, 16u, 0u, 4096u, 64u, 0u, 0},
    };
    for (int t = 0; t < 6; t++) {
        @autoreleasepool {
            const case_shape *sh = &shapes[t];
            cod_case c = mk_case(sh->op, sh->a, sh->b, sh->len, sh->batch,
                                 sh->ne, sh->mask, &s);
            CHECK(c.ok, "recal setup");
            id<MTLBuffer> in = mk_shared_from(dev, c.in, c.in_bytes);
            id<MTLBuffer> aux = c.aux != NULL
                                    ? mk_shared_from(dev, c.aux, c.aux_bytes)
                                    : nil;
            id<MTLBuffer> out = mk_shared(dev, c.out_bytes);
            int32_t *res = (int32_t *)xmalloc((size_t)(c.res_count + 1u) * 4u);
            const uint64_t step = case_step(&c);
            int bad = 0;
            // Keep info == NULL across all 66 consecutive calls so the tracker
            // key stays stable through calibration (0..3), steady state, the
            // call-32 CPU-alone probe, and the call-64 recalibration window.
            for (int it = 0; it < 66; it++) {
                memset(out.contents, 0, c.out_bytes);
                const bm_status st =
                    case_sync(g_het, &c, in, aux, out, res, NULL, NULL);
                bad += st != BM_OK || !case_match(&c, out.contents, res);
            }
            CHECK(bad == 0, "66-call recalibration %s: %d bad", op_name(c.op),
                  bad);
            int info_bad = 0;
            for (int it = 0; it < 8; it++) {
                memset(out.contents, 0, c.out_bytes);
                bm_coding_info info;
                const bm_status st =
                    case_sync(g_het, &c, in, aux, out, res, NULL, &info);
                info_bad += st != BM_OK || !case_match(&c, out.contents, res);
                info_bad += info.gpu_items + info.cpu_items != case_items(&c);
                info_bad += step != 0u && info.gpu_items % step != 0u;
            }
            CHECK(info_bad == 0, "8-call hetero info split %s: %d bad",
                  op_name(c.op), info_bad);
            free(res);
            case_free(&c);
        }
    }

    // A stripe whose shard stride is not a multiple of 128 bytes runs whole.
    cod_case c = mk_case(OP_ENC, 16u, 4u, (1u << 20) + 64u, 0u, 0u, 0, &s);
    id<MTLBuffer> in = mk_shared_from(dev, c.in, c.in_bytes);
    id<MTLBuffer> out = mk_shared(dev, c.out_bytes);
    for (int it = 0; it < 6; it++) {
        bm_coding_info info;
        CHECK(case_sync(g_het, &c, in, nil, out, NULL, NULL, &info) == BM_OK &&
                  case_match(&c, out.contents, NULL) &&
                  (info.gpu_items == 0u || info.cpu_items == 0u),
              "unaligned stride runs whole iter %d gpu=%llu cpu=%llu", it,
              (unsigned long long)info.gpu_items,
              (unsigned long long)info.cpu_items);
    }
    case_free(&c);
}

// ---------------------------------------------------------------------------
// Metal: 4 threads sharing GPU and HETERO handles
// ---------------------------------------------------------------------------

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    bm_gpu_coding *g_gpu;
    bm_gpu_coding *g_het;
    int tid;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)varg;
        uint64_t s = 5000ull + (uint64_t)a->tid * 31ull;
        cod_case cs[5];
        cs[0] = mk_case(OP_ENC, 8u, 4u, 65536u, 0u, 0u, 0, &s);
        cs[1] = mk_case(OP_REC, 8u, 4u, 65536u, 0u, 3u, 0, &s);
        cs[2] = mk_case(OP_FENC, 64u, 32u, 4096u, 0u, 0u, 0, &s);
        cs[3] = mk_case(OP_DEC, 255u, 239u, 0u, 1000u, 0u, a->tid & 1, &s);
        cs[4] = mk_case(OP_RLNC, 16u, 0u, 1024u, 64u, 0u, 0, &s);
        const bm_coding_params p = {2u, 0u};
        for (int i = 0; i < 5; i++) {
            if (!cs[i].ok) a->fails++;
            id<MTLBuffer> in = [a->dev newBufferWithLength:cs[i].in_bytes
                                                   options:MTLResourceStorageModeShared];
            id<MTLBuffer> aux =
                cs[i].aux != NULL
                    ? [a->dev newBufferWithLength:cs[i].aux_bytes
                                          options:MTLResourceStorageModeShared]
                    : nil;
            id<MTLBuffer> out = [a->dev newBufferWithLength:cs[i].out_bytes
                                                    options:MTLResourceStorageModeShared];
            memcpy(in.contents, cs[i].in, cs[i].in_bytes);
            if (aux != nil) memcpy(aux.contents, cs[i].aux, cs[i].aux_bytes);
            int32_t *res = (int32_t *)xmalloc((size_t)(cs[i].res_count + 1u) * 4u);
            for (int it = 0; it < 4; it++) {
                bm_gpu_coding *g = (it & 1) ? a->g_het : a->g_gpu;
                bm_coding_info info;
                memset(out.contents, 0, cs[i].out_bytes);
                if (case_sync(g, &cs[i], in, aux, out, res, &p,
                              (it & 2) ? &info : NULL) != BM_OK ||
                    !case_match(&cs[i], out.contents, res)) {
                    a->fails++;
                }
            }
            free(res);
        }
        for (int i = 0; i < 5; i++) case_free(&cs[i]);
    }
    return NULL;
}

static void test_hw_tsan_4caller(id<MTLDevice> dev, bm_gpu_coding *g_gpu,
                                 bm_gpu_coding *g_het)
{
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev;
        args[i].g_gpu = g_gpu;
        args[i].g_het = g_het;
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "hw tsan caller %d fails=%d", i,
              args[i].fails);
    }
}

static void test_hw_rlnc_zero_payload(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                      bm_gpu_coding *const ctx[4])
{
    uint64_t s = 0x51530001ull;
    const uint32_t k = 16u;
    const uint64_t batch = 64u;
    uint8_t *coef = (uint8_t *)xmalloc((size_t)(batch * k * k));
    uint32_t ref_rk[64];
    for (uint64_t b = 0u; b < batch; b++) {
        uint8_t *A = coef + b * k * k;
        fill_rand(A, (size_t)k * k, &s);
        if ((b % 8u) == 3u) {
            // Make one row a linear combination of two others so rank < k.
            for (uint32_t j = 0u; j < k; j++) {
                A[(size_t)(k - 1u) * k + j] = (uint8_t)(A[j] ^ A[k + j]);
            }
        }
        ref_rk[b] = ref_rank8(k, k, A);
    }
    uint8_t pad = 0u;
    uint32_t cpu_rk[64] = {0};
    CHECK(bm_cpu_coding_rlnc_solve_u8(k, 0u, batch, coef, &pad, &pad, cpu_rk,
                                      NULL) == BM_OK &&
              memcmp(cpu_rk, ref_rk, sizeof ref_rk) == 0,
          "cpu rlnc len=0 rank_out != NULL");
    CHECK(bm_cpu_coding_rlnc_solve_u8(k, 0u, batch, coef, &pad, &pad, NULL,
                                      NULL) == BM_ERR_RANGE,
          "cpu rlnc len=0 singular rank_out == NULL -> BM_ERR_RANGE");

    id<MTLBuffer> cbuf = mk_shared_from(dev, coef, batch * k * k);
    id<MTLBuffer> dummy = mk_shared(dev, 64u);
    id<MTLBuffer> rbuf = mk_shared(dev, batch * 4u);
    for (int md = 0; md < 4; md++) {
        uint32_t rk[64] = {0};
        CHECK(bm_gpu_coding_rlnc_solve_u8(ctx[md], k, 0u, batch,
                                          (__bridge void *)cbuf,
                                          (__bridge void *)dummy,
                                          (__bridge void *)dummy, rk, NULL,
                                          NULL) == BM_OK &&
                  memcmp(rk, ref_rk, sizeof ref_rk) == 0,
              "hw rlnc len=0 mode=%s rank_out != NULL", mode_name(md));
        CHECK(bm_gpu_coding_rlnc_solve_u8(ctx[md], k, 0u, batch,
                                          (__bridge void *)cbuf,
                                          (__bridge void *)dummy,
                                          (__bridge void *)dummy, NULL, NULL,
                                          NULL) == BM_ERR_RANGE,
              "hw rlnc len=0 mode=%s singular rank_out == NULL", mode_name(md));
    }
    memset(rbuf.contents, 0, batch * 4u);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_coding_rlnc_solve_u8_encode(
              ctx[BM_CODING_GPU], (__bridge void *)cb, k, 0u, batch,
              (__bridge void *)cbuf, 0u, (__bridge void *)dummy, 0u,
              (__bridge void *)dummy, 0u, (__bridge void *)rbuf, 0u) == BM_OK,
          "hw rlnc len=0 encode");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted &&
              memcmp(rbuf.contents, ref_rk, sizeof ref_rk) == 0,
          "hw rlnc len=0 encode rank parity");
    free(coef);
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil, "MTLCreateSystemDefaultDevice");
        if (dev == nil) return;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "newCommandQueue");
        if (q == nil) return;

        bm_gpu_coding *ctx[4] = {NULL, NULL, NULL, NULL};
        bm_gpu_coding *tmp = NULL;
        char msg[256] = {0};
        CHECK(bm_gpu_coding_create((__bridge void *)dev, NULL, (bm_coding_mode)7,
                                   &tmp, msg, sizeof msg) == BM_ERR_ARG &&
                  tmp == NULL,
              "create invalid mode");
        CHECK(bm_gpu_coding_create((__bridge void *)dev, NULL, BM_CODING_GPU,
                                   NULL, msg, sizeof msg) == BM_ERR_ARG,
              "create NULL out");
        CHECK(bm_gpu_coding_create(NULL, NULL, BM_CODING_GPU, &tmp, msg,
                                   sizeof msg) == BM_OK &&
                  tmp != NULL,
              "create default device: %s", msg);
        bm_gpu_coding_free(tmp);
        bm_gpu_coding_free(NULL);
        for (int md = 0; md < 4; md++) {
            CHECK(bm_gpu_coding_create((__bridge void *)dev,
                                       md == BM_CODING_HETERO ? NULL
                                                              : (__bridge void *)q,
                                       (bm_coding_mode)md, &ctx[md], msg,
                                       sizeof msg) == BM_OK,
                  "create %s: %s", mode_name(md), msg);
        }
        if (ctx[0] && ctx[1] && ctx[2] && ctx[3]) {
            test_hw_parity(dev, ctx);
            test_hw_private_matrix(dev, q, ctx);
            test_hw_encode_chain(dev, q, ctx[BM_CODING_GPU]);
            test_hw_encode_args(dev, q, ctx[BM_CODING_GPU]);
            test_hw_pool_back_to_back(dev, q, ctx[BM_CODING_GPU]);
            test_hw_status_priority(dev, ctx);
            test_hw_hetero_splits_and_recal(dev, ctx[BM_CODING_HETERO]);
            test_hw_rlnc_zero_payload(dev, q, ctx);
            test_hw_tsan_4caller(dev, ctx[BM_CODING_GPU], ctx[BM_CODING_HETERO]);
        }
        for (int md = 0; md < 4; md++) bm_gpu_coding_free(ctx[md]);
    }
}

int main(int argc, char **argv)
{
    const int hw = argc >= 2 && strcmp(argv[1], "hw") == 0;
    ref_init();
    if (hw) {
        run_hw_tests();
    } else {
        test_gf8();
        test_rs_matrix_mds();
        test_gf16();
        test_gf16_fft();
        test_cpu_rs();
        test_cpu_fft_rs();
        test_fft_code_membership();
        test_cpu_decode();
        test_cpu_rlnc();
        test_cpu_status();
        test_cpu_tsan_4thread();
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_coding: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_coding (%s): PASS\n", hw ? "hw" : "cpu");
    return 0;
}
