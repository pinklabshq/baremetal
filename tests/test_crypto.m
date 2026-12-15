// SPDX-License-Identifier: Apache-2.0
#import <CommonCrypto/CommonCryptor.h>
#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/crypto.h>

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

static void fill_bytes(uint8_t *buf, size_t n, uint64_t seed)
{
    uint64_t st = seed;
    size_t i = 0u;
    while (i + 8u <= n) {
        uint64_t v = splitmix64(&st);
        memcpy(buf + i, &v, 8u);
        i += 8u;
    }
    while (i < n) {
        buf[i++] = (uint8_t)splitmix64(&st);
    }
}

static int hex_val(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static size_t parse_hex(const char *hex, uint8_t *out, size_t cap)
{
    const size_t len = strlen(hex);
    if ((len & 1u) != 0u || (len >> 1) > cap) {
        return 0u;
    }
    for (size_t i = 0u; i < (len >> 1); i++) {
        int hi = hex_val(hex[2u * i]);
        int lo = hex_val(hex[2u * i + 1u]);
        if (hi < 0 || lo < 0) {
            return 0u;
        }
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return len >> 1;
}

// ---------------------------------------------------------------------------
// Independent Reference Implementations for Cross-Checking
// ---------------------------------------------------------------------------

static void ref_cc_aes256_ctr(const uint8_t key[32], const uint8_t iv[16],
                              const uint8_t *in, uint8_t *out, size_t n)
{
    if (n == 0u) return;
    CCCryptorRef cr = NULL;
    CCCryptorStatus cs = CCCryptorCreateWithMode(
        kCCEncrypt, kCCModeCTR, kCCAlgorithmAES, ccNoPadding, iv, key, 32u,
        NULL, 0u, 0, kCCModeOptionCTR_BE, &cr);
    CHECK(cs == kCCSuccess && cr != NULL, "CommonCrypto AES-CTR create failed");
    if (cr == NULL) return;
    size_t moved = 0u;
    cs = CCCryptorUpdate(cr, in, n, out, n, &moved);
    CHECK(cs == kCCSuccess && moved == n, "CommonCrypto AES-CTR update failed");
    CCCryptorRelease(cr);
}

static void ref_cc_aes256_ecb_blk(const uint8_t key[32], const uint8_t in[16],
                                  uint8_t out[16])
{
    size_t moved = 0u;
    CCCryptorStatus cs = CCCrypt(kCCEncrypt, kCCAlgorithmAES,
                                 kCCOptionECBMode, key, 32u, NULL, in, 16u, out,
                                 16u, &moved);
    CHECK(cs == kCCSuccess && moved == 16u, "CommonCrypto AES-ECB failed");
}

static void ref_gf128_mul(const uint8_t x[16], const uint8_t y[16],
                          uint8_t out[16])
{
    uint8_t z[16];
    uint8_t v[16];
    memset(z, 0, 16u);
    memcpy(v, y, 16u);
    for (int i = 0; i < 128; i++) {
        if (((x[i >> 3] >> (7 - (i & 7))) & 1u) != 0u) {
            for (int j = 0; j < 16; j++) z[j] ^= v[j];
        }
        const uint8_t lsb = v[15] & 1u;
        for (int j = 15; j > 0; j--) {
            v[j] = (uint8_t)((v[j] >> 1) | (v[j - 1] << 7));
        }
        v[0] = (uint8_t)((v[0] >> 1) ^ (lsb ? 0xE1u : 0u));
    }
    memcpy(out, z, 16u);
}

static void ref_aes256_gcm_enc(const uint8_t key[32], const uint8_t iv[12],
                               const uint8_t *aad, size_t aad_len,
                               const uint8_t *pt, uint8_t *ct, size_t n,
                               uint8_t tag[16])
{
    uint8_t zero[16], h[16], j0[16], ej0[16], ctr2[16];
    memset(zero, 0, 16u);
    ref_cc_aes256_ecb_blk(key, zero, h);
    memcpy(j0, iv, 12u);
    j0[12] = 0u; j0[13] = 0u; j0[14] = 0u; j0[15] = 1u;
    ref_cc_aes256_ecb_blk(key, j0, ej0);
    memcpy(ctr2, iv, 12u);
    ctr2[12] = 0u; ctr2[13] = 0u; ctr2[14] = 0u; ctr2[15] = 2u;
    if (n > 0u) {
        ref_cc_aes256_ctr(key, ctr2, pt, ct, n);
    }
    uint8_t g[16];
    memset(g, 0, 16u);
    for (size_t pos = 0u; pos < aad_len; pos += 16u) {
        uint8_t blk[16];
        memset(blk, 0, 16u);
        size_t take = (aad_len - pos < 16u) ? (aad_len - pos) : 16u;
        memcpy(blk, aad + pos, take);
        for (int j = 0; j < 16; j++) g[j] ^= blk[j];
        ref_gf128_mul(g, h, g);
    }
    for (size_t pos = 0u; pos < n; pos += 16u) {
        uint8_t blk[16];
        memset(blk, 0, 16u);
        size_t take = (n - pos < 16u) ? (n - pos) : 16u;
        memcpy(blk, ct + pos, take);
        for (int j = 0; j < 16; j++) g[j] ^= blk[j];
        ref_gf128_mul(g, h, g);
    }
    uint8_t len_blk[16];
    uint64_t ab = (uint64_t)aad_len << 3;
    uint64_t cb = (uint64_t)n << 3;
    for (int i = 0; i < 8; i++) {
        len_blk[i] = (uint8_t)(ab >> (56 - 8 * i));
        len_blk[8 + i] = (uint8_t)(cb >> (56 - 8 * i));
    }
    for (int j = 0; j < 16; j++) g[j] ^= len_blk[j];
    ref_gf128_mul(g, h, g);
    for (int j = 0; j < 16; j++) tag[j] = g[j] ^ ej0[j];
}

static inline uint32_t rotl32_ref(uint32_t x, uint32_t n)
{
    return (x << n) | (x >> (32u - n));
}

static void ref_chacha20(const uint8_t key[32], const uint8_t nonce[12],
                         uint32_t ctr, const uint8_t *in, uint8_t *out,
                         size_t n)
{
    uint32_t st[16];
    st[0] = 0x61707865u; st[1] = 0x3320646eu;
    st[2] = 0x79622d32u; st[3] = 0x6b206574u;
    for (int i = 0; i < 8; i++) memcpy(&st[4 + i], key + i * 4, 4u);
    for (int i = 0; i < 3; i++) memcpy(&st[13 + i], nonce + i * 4, 4u);
    size_t pos = 0u;
    while (pos < n) {
        st[12] = ctr++;
        uint32_t x[16];
        memcpy(x, st, sizeof x);
#define RQR(a, b, c, d)                                                        \
    do {                                                                       \
        x[a] += x[b]; x[d] = rotl32_ref(x[d] ^ x[a], 16u);                     \
        x[c] += x[d]; x[b] = rotl32_ref(x[b] ^ x[c], 12u);                     \
        x[a] += x[b]; x[d] = rotl32_ref(x[d] ^ x[a], 8u);                      \
        x[c] += x[d]; x[b] = rotl32_ref(x[b] ^ x[c], 7u);                      \
    } while (0)
        for (int p = 0; p < 10; p++) {
            RQR(0, 4, 8, 12);  RQR(1, 5, 9, 13);
            RQR(2, 6, 10, 14); RQR(3, 7, 11, 15);
            RQR(0, 5, 10, 15); RQR(1, 6, 11, 12);
            RQR(2, 7, 8, 13);  RQR(3, 4, 9, 14);
        }
#undef RQR
        uint8_t ks[64];
        for (int i = 0; i < 16; i++) {
            uint32_t v = x[i] + st[i];
            memcpy(ks + i * 4, &v, 4u);
        }
        size_t take = (n - pos < 64u) ? (n - pos) : 64u;
        for (size_t j = 0u; j < take; j++) out[pos + j] = in[pos + j] ^ ks[j];
        pos += take;
    }
}

static void ref_poly1305_mac(const uint8_t otk[32], const uint8_t *msg,
                             size_t len, uint8_t tag[16])
{
    uint8_t rk[16];
    memcpy(rk, otk, 16u);
    rk[3] &= 15u; rk[7] &= 15u; rk[11] &= 15u; rk[15] &= 15u;
    rk[4] &= 252u; rk[8] &= 252u; rk[12] &= 252u;
    __uint128_t r_lo = 0, s_val = 0;
    for (int i = 0; i < 16; i++) {
        r_lo |= ((__uint128_t)rk[i]) << (8 * i);
        s_val |= ((__uint128_t)otk[16 + i]) << (8 * i);
    }
    const __uint128_t p_lo = ((__uint128_t)0xFFFFFFFFFFFFFFFFull << 64) |
                             0xFFFFFFFFFFFFFFFBull; // (2^130 - 5) low 128b
    // Exact schoolbook 3-limb mod (2^130 - 5) using radix-2^26 reference:
    uint32_t w0, w1, w2, w3;
    memcpy(&w0, rk + 0, 4u); memcpy(&w1, rk + 4, 4u);
    memcpy(&w2, rk + 8, 4u); memcpy(&w3, rk + 12, 4u);
    uint64_t r0 = w0 & 0x3FFFFFFu;
    uint64_t r1 = ((w0 >> 26) | (w1 << 6)) & 0x3FFFFFFu;
    uint64_t r2 = ((w1 >> 20) | (w2 << 12)) & 0x3FFFFFFu;
    uint64_t r3 = ((w2 >> 14) | (w3 << 18)) & 0x3FFFFFFu;
    uint64_t r4 = w3 >> 8;
    uint64_t s1 = r1 * 5u, s2 = r2 * 5u, s3 = r3 * 5u, s4 = r4 * 5u;
    uint64_t h0 = 0, h1 = 0, h2 = 0, h3 = 0, h4 = 0;
    (void)r_lo; (void)p_lo;
    for (size_t pos = 0u; pos < len; pos += 16u) {
        uint8_t blk[17];
        memset(blk, 0, sizeof blk);
        size_t take = (len - pos < 16u) ? (len - pos) : 16u;
        memcpy(blk, msg + pos, take);
        blk[take] = 1u;
        uint32_t m0, m1, m2, m3;
        memcpy(&m0, blk + 0, 4u); memcpy(&m1, blk + 4, 4u);
        memcpy(&m2, blk + 8, 4u); memcpy(&m3, blk + 12, 4u);
        h0 += m0 & 0x3FFFFFFu;
        h1 += ((m0 >> 26) | (m1 << 6)) & 0x3FFFFFFu;
        h2 += ((m1 >> 20) | (m2 << 12)) & 0x3FFFFFFu;
        h3 += ((m2 >> 14) | (m3 << 18)) & 0x3FFFFFFu;
        h4 += (m3 >> 8) | ((uint32_t)blk[16] << 24);
        uint64_t d0 = h0*r0 + h1*s4 + h2*s3 + h3*s2 + h4*s1;
        uint64_t d1 = h0*r1 + h1*r0 + h2*s4 + h3*s3 + h4*s2;
        uint64_t d2 = h0*r2 + h1*r1 + h2*r0 + h3*s4 + h4*s3;
        uint64_t d3 = h0*r3 + h1*r2 + h2*r1 + h3*r0 + h4*s4;
        uint64_t d4 = h0*r4 + h1*r3 + h2*r2 + h3*r1 + h4*r0;
        uint64_t c;
        c = d0 >> 26; h0 = d0 & 0x3FFFFFFu;
        d1 += c; c = d1 >> 26; h1 = d1 & 0x3FFFFFFu;
        d2 += c; c = d2 >> 26; h2 = d2 & 0x3FFFFFFu;
        d3 += c; c = d3 >> 26; h3 = d3 & 0x3FFFFFFu;
        d4 += c; c = d4 >> 26; h4 = d4 & 0x3FFFFFFu;
        h0 += c * 5u; c = h0 >> 26; h0 &= 0x3FFFFFFu; h1 += c;
    }
    uint64_t c;
    c = h1 >> 26; h1 &= 0x3FFFFFFu; h2 += c;
    c = h2 >> 26; h2 &= 0x3FFFFFFu; h3 += c;
    c = h3 >> 26; h3 &= 0x3FFFFFFu; h4 += c;
    c = h4 >> 26; h4 &= 0x3FFFFFFu; h0 += c * 5u;
    c = h0 >> 26; h0 &= 0x3FFFFFFu; h1 += c;
    uint64_t g0 = h0 + 5u; c = g0 >> 26; g0 &= 0x3FFFFFFu;
    uint64_t g1 = h1 + c;  c = g1 >> 26; g1 &= 0x3FFFFFFu;
    uint64_t g2 = h2 + c;  c = g2 >> 26; g2 &= 0x3FFFFFFu;
    uint64_t g3 = h3 + c;  c = g3 >> 26; g3 &= 0x3FFFFFFu;
    uint64_t g4 = h4 + c - (1ull << 26);
    if ((g4 >> 63) == 0ull) { h0 = g0; h1 = g1; h2 = g2; h3 = g3; h4 = g4; }
    __uint128_t hv = (__uint128_t)h0 | ((__uint128_t)h1 << 26) |
                     ((__uint128_t)h2 << 52) | ((__uint128_t)h3 << 78) |
                     ((__uint128_t)h4 << 104);
    __uint128_t out = hv + s_val;
    for (int i = 0; i < 16; i++) tag[i] = (uint8_t)(out >> (8 * i));
}

static void ref_chacha20_poly1305_enc(const uint8_t key[32],
                                      const uint8_t nonce[12],
                                      const uint8_t *aad, size_t aad_len,
                                      const uint8_t *pt, uint8_t *ct, size_t n,
                                      uint8_t tag[16])
{
    uint8_t zero[64], otk[64];
    memset(zero, 0, sizeof zero);
    ref_chacha20(key, nonce, 0u, zero, otk, 64u);
    if (n > 0u) ref_chacha20(key, nonce, 1u, pt, ct, n);
    size_t pad_a = (16u - (aad_len & 15u)) & 15u;
    size_t pad_c = (16u - (n & 15u)) & 15u;
    size_t total = aad_len + pad_a + n + pad_c + 16u;
    uint8_t *mac_in = (uint8_t *)calloc(1u, total);
    CHECK(mac_in != NULL, "ref mac alloc failed");
    if (mac_in == NULL) return;
    if (aad_len > 0u) memcpy(mac_in, aad, aad_len);
    if (n > 0u) memcpy(mac_in + aad_len + pad_a, ct, n);
    uint64_t al = (uint64_t)aad_len, cl = (uint64_t)n;
    memcpy(mac_in + total - 16u, &al, 8u);
    memcpy(mac_in + total - 8u, &cl, 8u);
    ref_poly1305_mac(otk, mac_in, total, tag);
    free(mac_in);
}

static void ref_merkle_sha256(const uint8_t *leaves, uint64_t n_leaves,
                              size_t leaf_bytes, uint8_t root_out[32],
                              uint8_t *nodes_out)
{
    const uint64_t n_nodes = bm_crypto_merkle_node_count(n_leaves);
    uint8_t *buf = nodes_out != NULL ? nodes_out : (uint8_t *)malloc((size_t)n_nodes * 32u);
    CHECK(buf != NULL, "ref merkle alloc");
    if (buf == NULL) return;
    for (uint64_t i = 0ull; i < n_leaves; i++) {
        CC_SHA256(leaf_bytes > 0u ? leaves + i * leaf_bytes : (const uint8_t *)"",
                  (CC_LONG)leaf_bytes, buf + ((n_leaves - 1ull) + i) * 32ull);
    }
    for (uint64_t lvl = n_leaves >> 1; lvl >= 1ull; lvl >>= 1) {
        for (uint64_t i = 0ull; i < lvl; i++) {
            uint8_t pair[64];
            uint64_t lc = (2ull * lvl - 1ull) + 2ull * i;
            memcpy(pair, buf + lc * 32ull, 32u);
            memcpy(pair + 32u, buf + (lc + 1ull) * 32ull, 32u);
            CC_SHA256(pair, 64u, buf + ((lvl - 1ull) + i) * 32ull);
        }
    }
    memcpy(root_out, buf, 32u);
    if (nodes_out == NULL) free(buf);
}

static void ref_schoolbook_kyber(const int16_t a[256], const int16_t b[256],
                                 int16_t out[256])
{
    int64_t acc[256];
    memset(acc, 0, sizeof acc);
    for (int i = 0; i < 256; i++) {
        int64_t ai = ((int64_t)a[i] % 3329 + 3329) % 3329;
        for (int j = 0; j < 256; j++) {
            int64_t bj = ((int64_t)b[j] % 3329 + 3329) % 3329;
            int k = i + j;
            if (k < 256) acc[k] += ai * bj;
            else acc[k - 256] -= ai * bj;
        }
    }
    for (int i = 0; i < 256; i++) {
        int64_t v = acc[i] % 3329;
        if (v < 0) v += 3329;
        out[i] = (int16_t)v;
    }
}

static void ref_schoolbook_u32(const uint32_t *a, const uint32_t *b,
                               uint32_t *out, uint32_t n, uint32_t q)
{
    uint64_t *pos = (uint64_t *)calloc(n, sizeof(uint64_t));
    uint64_t *neg = (uint64_t *)calloc(n, sizeof(uint64_t));
    CHECK(pos != NULL && neg != NULL, "schoolbook alloc");
    if (!pos || !neg) { free(pos); free(neg); return; }
    for (uint32_t i = 0u; i < n; i++) {
        uint64_t ai = (uint64_t)a[i] % q;
        for (uint32_t j = 0u; j < n; j++) {
            uint64_t bj = (uint64_t)b[j] % q;
            uint64_t prod = (ai * bj) % q;
            uint32_t k = i + j;
            if (k < n) pos[k] += prod;
            else neg[k - n] += prod;
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint64_t p = pos[i] % q;
        uint64_t m = neg[i] % q;
        out[i] = (uint32_t)(p >= m ? (p - m) : (p + q - m));
    }
    free(pos);
    free(neg);
}

// ---------------------------------------------------------------------------
// Non-HW Tests: Validation, Official KATs, Odd Sizes, Schoolbook NTT, TSan
// ---------------------------------------------------------------------------

static bm_status make_u32_desc(uint32_t n, uint32_t q,
                               bm_crypto_ntt_u32_desc *out)
{
    uint32_t psi = 0u;
    bm_status st = bm_crypto_ntt_u32_find_psi(n, q, &psi);
    if (st != BM_OK) {
        return st;
    }
    return bm_crypto_ntt_u32_desc_init(n, q, psi, out);
}

static void test_validation_and_helpers(void)
{
    // bm_crypto_params_check
    CHECK(bm_crypto_params_check(NULL) == BM_OK, "NULL params must be OK");
    bm_crypto_params p = {0u, 0u};
    CHECK(bm_crypto_params_check(&p) == BM_OK, "zero params OK");
    p.threads = 10u;
    CHECK(bm_crypto_params_check(&p) == BM_OK, "10 threads OK");
    p.threads = 65u;
    CHECK(bm_crypto_params_check(&p) == BM_ERR_RANGE, "threads>64 -> RANGE");
    p.threads = 1u; p.flags = 1u;
    CHECK(bm_crypto_params_check(&p) == BM_ERR_ARG, "nonzero flags -> ARG");

    // bm_crypto_merkle_node_count
    CHECK(bm_crypto_merkle_node_count(0ull) == 0ull, "merkle 0 -> 0");
    CHECK(bm_crypto_merkle_node_count(3ull) == 0ull, "merkle 3 -> 0");
    CHECK(bm_crypto_merkle_node_count(1ull) == 1ull, "merkle 1 -> 1");
    CHECK(bm_crypto_merkle_node_count(2ull) == 3ull, "merkle 2 -> 3");
    CHECK(bm_crypto_merkle_node_count(1024ull) == 2047ull, "merkle 1024");
    CHECK(bm_crypto_merkle_node_count(1ull << 63) == 0ull, "merkle ovf -> 0");

    // bm_crypto_ct_equal
    uint8_t eq_a[16], eq_b[16];
    fill_bytes(eq_a, 16u, 111ull);
    memcpy(eq_b, eq_a, 16u);
    CHECK(bm_crypto_ct_equal(eq_a, eq_b, 16u) == 1, "ct_equal identical");
    CHECK(bm_crypto_ct_equal(NULL, NULL, 0u) == 1, "ct_equal 0 len");
    CHECK(bm_crypto_ct_equal(NULL, eq_b, 16u) == 0, "ct_equal NULL -> 0");
    eq_b[0] ^= 0x80u;
    CHECK(bm_crypto_ct_equal(eq_a, eq_b, 16u) == 0, "ct_equal diff byte 0");
    eq_b[0] ^= 0x80u; eq_b[15] ^= 0x01u;
    CHECK(bm_crypto_ct_equal(eq_a, eq_b, 16u) == 0, "ct_equal diff byte 15");

    // bm_crypto_ntt_u32_desc_*
    bm_crypto_ntt_u32_desc d;
    CHECK(make_u32_desc(1024u, 998244353u, &d) == BM_OK, "init 998244353");
    CHECK(bm_crypto_ntt_u32_desc_check(&d) == BM_OK, "check valid desc");
    CHECK(make_u32_desc(128u, 998244353u, &d) == BM_ERR_RANGE, "n=128 invalid");
    CHECK(make_u32_desc(8192u, 998244353u, &d) == BM_ERR_RANGE, "n=8192 invalid");
    CHECK(make_u32_desc(300u, 998244353u, &d) == BM_ERR_RANGE, "n=300 invalid");
    CHECK(make_u32_desc(256u, 12288u, &d) == BM_ERR_RANGE, "even q invalid");
    CHECK(make_u32_desc(256u, 15u, &d) == BM_ERR_ARG, "composite q invalid");
    CHECK(make_u32_desc(4096u, 12289u, &d) == BM_ERR_ARG, "2n not dividing q-1");
    CHECK(make_u32_desc(256u, 0x80000001u, &d) == BM_ERR_RANGE, "q>2^31-1");
    CHECK(make_u32_desc(256u, 12289u, &d) == BM_OK, "init 12289");
    CHECK(bm_crypto_ntt_u32_desc_init(256u, 12289u, 1u, &d) == BM_ERR_ARG, "psi=1 rejected");
    CHECK(bm_crypto_ntt_u32_desc_init(256u, 12289u, 12288u, &d) == BM_ERR_ARG, "psi=q-1 rejected");

    // NULL and partial-overlap rejections on CPU APIs
    uint8_t k32[32] = {0}, iv16[16] = {0}, buf[128] = {0}, tag[16] = {0};
    CHECK(bm_cpu_crypto_aes256_ctr(NULL, iv16, buf, buf, 16u, NULL) == BM_ERR_ARG, "aes ctr NULL key");
    CHECK(bm_cpu_crypto_aes256_ctr(k32, iv16, buf, buf + 1, 16u, NULL) == BM_ERR_ARG, "aes ctr partial overlap");
    CHECK(bm_cpu_crypto_aes256_ctr(k32, iv16, NULL, NULL, 0u, NULL) == BM_OK, "aes ctr 0B OK");
    CHECK(bm_cpu_crypto_aes256_gcm_enc(k32, iv16, buf, 16u, buf, buf, 16u, tag, NULL) == BM_ERR_ARG, "gcm aad==ct");
    CHECK(bm_cpu_crypto_aes256_gcm_dec(k32, iv16, buf, 16u, buf + 32, buf, 16u, tag, NULL) == BM_ERR_ARG, "gcm dec aad==pt");
    CHECK(bm_cpu_crypto_chacha20(k32, iv16, 0u, buf, buf + 1, 64u, NULL) == BM_ERR_ARG, "chacha partial overlap");
    CHECK(bm_cpu_crypto_chacha20_poly1305_enc(k32, iv16, buf, 16u, buf + 32, buf, 16u, tag, NULL) == BM_ERR_ARG, "ccpoly aad==ct");
    CHECK(bm_cpu_crypto_sha256_batch(buf, 1ull, 32u, buf, NULL) == BM_ERR_ARG, "sha overlap");
    CHECK(bm_cpu_crypto_merkle_sha256(buf, 3ull, 32u, buf, NULL, NULL) == BM_ERR_RANGE, "merkle non-pow2");
    CHECK(bm_cpu_crypto_ntt_kyber(NULL, NULL, 1ull, (bm_crypto_ntt_dir)9, NULL) == BM_ERR_ARG, "kyber bad dir");
    CHECK(bm_cpu_crypto_ntt_u32(&d, NULL, NULL, 0ull, BM_CRYPTO_NTT_FORWARD, NULL) == BM_OK, "ntt_u32 batch=0 OK");
}

static void test_aes256_kats_and_odd(void)
{
    // Official NIST SP 800-38A F.5.5 AES-256-CTR KAT
    uint8_t key[32], iv16[16], pt[64], exp_ct[64], got_ct[64], got_pt[64];
    parse_hex("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4", key, 32u);
    parse_hex("f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff", iv16, 16u);
    parse_hex("6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e51"
              "30c81c46a35ce411e5fbc1191a0a52eff69f2445df4f9b17ad2b417be66c3710", pt, 64u);
    parse_hex("601ec313775789a5b7a7f504bbf3d228f443e3ca4d62b59aca84e990cacaf5c5"
              "2b0930daa23de94ce87017ba2d84988ddfc9c58db67aada613c2dd08457941a6", exp_ct, 64u);
    CHECK(bm_cpu_crypto_aes256_ctr(key, iv16, pt, got_ct, 64u, NULL) == BM_OK, "SP800-38A CTR");
    CHECK(memcmp(got_ct, exp_ct, 64u) == 0, "SP800-38A F.5.5 AES-256-CTR mismatch");
    CHECK(bm_cpu_crypto_aes256_ctr(key, iv16, got_ct, got_pt, 64u, NULL) == BM_OK, "SP800-38A CTR inv");
    CHECK(memcmp(got_pt, pt, 64u) == 0, "SP800-38A CTR invert mismatch");

    // 128-bit big-endian counter carry across 32-bit and 64-bit boundaries
    // (exact NIST SP 800-38A full 128-bit increment verified via AES-256-ECB)
    uint8_t wrap_iv[16] = {0,0,0,0, 0,0,0,0, 0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFE};
    uint8_t wrap_in[128], wrap_ours[128], wrap_ref[128];
    fill_bytes(wrap_in, sizeof wrap_in, 0xAE5128ull);
    CHECK(bm_cpu_crypto_aes256_ctr(key, wrap_iv, wrap_in, wrap_ours, sizeof wrap_in, NULL) == BM_OK, "CTR wrap");
    uint8_t cur_ctr[16];
    memcpy(cur_ctr, wrap_iv, 16u);
    for (size_t off = 0u; off < sizeof wrap_in; off += 16u) {
        uint8_t ks[16];
        ref_cc_aes256_ecb_blk(key, cur_ctr, ks);
        for (int j = 0; j < 16; j++) wrap_ref[off + (size_t)j] = wrap_in[off + (size_t)j] ^ ks[j];
        for (int j = 15; j >= 0; j--) {
            if (++cur_ctr[j] != 0u) break;
        }
    }
    CHECK(memcmp(wrap_ours, wrap_ref, sizeof wrap_in) == 0, "128-bit BE CTR carry vs NIST ECB");

    // Official NIST SP 800-38D AES-256-GCM Test Cases 13, 14, 15, 16
    uint8_t zkey[32] = {0}, ziv[12] = {0}, zpt[16] = {0};
    uint8_t tag[16], exp_tag[16];
    // TC 13: empty PT, empty AAD
    parse_hex("530f8afbc74536b9a963b4f1c4cb738b", exp_tag, 16u);
    CHECK(bm_cpu_crypto_aes256_gcm_enc(zkey, ziv, NULL, 0u, NULL, NULL, 0u, tag, NULL) == BM_OK, "GCM TC13 enc");
    CHECK(memcmp(tag, exp_tag, 16u) == 0, "GCM TC13 tag mismatch");
    CHECK(bm_cpu_crypto_aes256_gcm_dec(zkey, ziv, NULL, 0u, NULL, NULL, 0u, tag, NULL) == BM_OK, "GCM TC13 dec");
    tag[0] ^= 1u;
    CHECK(bm_cpu_crypto_aes256_gcm_dec(zkey, ziv, NULL, 0u, NULL, NULL, 0u, tag, NULL) == BM_ERR_ARG, "GCM TC13 forged");

    // TC 14: 16 zero bytes PT, empty AAD
    parse_hex("cea7403d4d606b6e074ec5d3baf39d18", exp_ct, 16u);
    parse_hex("d0d1c8a799996bf0265b98b5d48ab919", exp_tag, 16u);
    CHECK(bm_cpu_crypto_aes256_gcm_enc(zkey, ziv, NULL, 0u, zpt, got_ct, 16u, tag, NULL) == BM_OK, "GCM TC14 enc");
    CHECK(memcmp(got_ct, exp_ct, 16u) == 0, "GCM TC14 ct mismatch");
    CHECK(memcmp(tag, exp_tag, 16u) == 0, "GCM TC14 tag mismatch");

    // TC 15: 64B PT, empty AAD
    uint8_t gkey[32], giv[12], gpt[64], gct_exp[64], gaad[20];
    parse_hex("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308", gkey, 32u);
    parse_hex("cafebabefacedbaddecaf888", giv, 12u);
    parse_hex("d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72"
              "1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255", gpt, 64u);
    parse_hex("522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa"
              "8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662898015ad", gct_exp, 64u);
    parse_hex("b094dac5d93471bdec1a502270e3cc6c", exp_tag, 16u);
    CHECK(bm_cpu_crypto_aes256_gcm_enc(gkey, giv, NULL, 0u, gpt, got_ct, 64u, tag, NULL) == BM_OK, "GCM TC15 enc");
    CHECK(memcmp(got_ct, gct_exp, 64u) == 0, "GCM TC15 ct mismatch");
    CHECK(memcmp(tag, exp_tag, 16u) == 0, "GCM TC15 tag mismatch");

    // TC 16: 60B PT, 20B AAD
    parse_hex("feedfacedeadbeeffeedfacedeadbeefabaddad2", gaad, 20u);
    parse_hex("76fc6ece0f4e1768cddf8853bb2d551b", exp_tag, 16u);
    CHECK(bm_cpu_crypto_aes256_gcm_enc(gkey, giv, gaad, 20u, gpt, got_ct, 60u, tag, NULL) == BM_OK, "GCM TC16 enc");
    CHECK(memcmp(got_ct, gct_exp, 60u) == 0, "GCM TC16 ct mismatch");
    CHECK(memcmp(tag, exp_tag, 16u) == 0, "GCM TC16 tag mismatch");
    CHECK(bm_cpu_crypto_aes256_gcm_dec(gkey, giv, gaad, 20u, got_ct, got_pt, 60u, tag, NULL) == BM_OK, "GCM TC16 dec");
    CHECK(memcmp(got_pt, gpt, 60u) == 0, "GCM TC16 pt mismatch");

    // Odd & large lengths + tampered-tag non-leakage (out-of-place & in-place)
    const size_t lens[] = {0u, 1u, 15u, 16u, 17u, 63u, 64u, 65u, 127u, 128u,
                           129u, 2045u, 2047u, 2048u, 2049u, 4097u, 8191u,
                           8193u, 65537u, 262145u};
    const size_t aad_lens[] = {0u, 1u, 15u, 16u, 17u, 33u, 257u};
    const size_t max_n = 262145u;
    uint8_t *in_b = (uint8_t *)malloc(max_n);
    uint8_t *ct_b = (uint8_t *)malloc(max_n);
    uint8_t *pt_b = (uint8_t *)malloc(max_n);
    uint8_t *ref_ct = (uint8_t *)malloc(max_n);
    uint8_t aad_b[257];
    CHECK(in_b && ct_b && pt_b && ref_ct, "aes odd alloc");
    if (!in_b || !ct_b || !pt_b || !ref_ct) {
        free(in_b); free(ct_b); free(pt_b); free(ref_ct); return;
    }
    fill_bytes(in_b, max_n, 0xAE50DDull);
    fill_bytes(aad_b, sizeof aad_b, 0xAAD001ull);
    for (size_t li = 0u; li < sizeof(lens) / sizeof(lens[0]); li++) {
        const size_t n = lens[li];
        const size_t al = aad_lens[li % (sizeof(aad_lens) / sizeof(aad_lens[0]))];
        uint8_t o_tag[16], r_tag[16];
        CHECK(bm_cpu_crypto_aes256_gcm_enc(gkey, giv, al ? aad_b : NULL, al,
                                           n ? in_b : NULL, n ? ct_b : NULL, n,
                                           o_tag, NULL) == BM_OK,
              "cpu gcm enc n=%zu", n);
        if (n <= 8193u) {
            ref_aes256_gcm_enc(gkey, giv, aad_b, al, in_b, ref_ct, n, r_tag);
            CHECK(memcmp(ct_b, ref_ct, n) == 0, "cpu gcm ct vs ref n=%zu", n);
            CHECK(memcmp(o_tag, r_tag, 16u) == 0, "cpu gcm tag vs ref n=%zu", n);
        } else {
            uint8_t ctr2[16];
            memcpy(ctr2, giv, 12u);
            ctr2[12]=0; ctr2[13]=0; ctr2[14]=0; ctr2[15]=2;
            ref_cc_aes256_ctr(gkey, ctr2, in_b, ref_ct, n);
            CHECK(memcmp(ct_b, ref_ct, n) == 0, "cpu gcm large ct vs CC n=%zu", n);
            // Cross-check single-thread vs 10-core tag
            bm_crypto_params p1 = {1u, 0u};
            CHECK(bm_cpu_crypto_aes256_gcm_enc(gkey, giv, al ? aad_b : NULL, al,
                                               in_b, ref_ct, n, r_tag, &p1) == BM_OK,
                  "cpu gcm 1t n=%zu", n);
            CHECK(memcmp(o_tag, r_tag, 16u) == 0, "cpu gcm 10c vs 1t tag n=%zu", n);
        }
        // Forged tag must return BM_ERR_ARG and NOT touch pt_b (sentinel 0xA5)
        uint8_t bad_tag[16];
        memcpy(bad_tag, o_tag, 16u);
        bad_tag[li & 15u] ^= 0x40u;
        if (n > 0u) memset(pt_b, 0xA5, n);
        CHECK(bm_cpu_crypto_aes256_gcm_dec(gkey, giv, al ? aad_b : NULL, al,
                                           n ? ct_b : NULL, n ? pt_b : NULL, n,
                                           bad_tag, NULL) == BM_ERR_ARG,
              "cpu gcm forged tag n=%zu", n);
        for (size_t k = 0u; k < n; k++) {
            if (pt_b[k] != 0xA5u) {
                CHECK(0, "cpu gcm forged tag leaked plaintext at %zu (n=%zu)", k, n);
                break;
            }
        }
        // Valid decrypt (out-of-place)
        CHECK(bm_cpu_crypto_aes256_gcm_dec(gkey, giv, al ? aad_b : NULL, al,
                                           n ? ct_b : NULL, n ? pt_b : NULL, n,
                                           o_tag, NULL) == BM_OK,
              "cpu gcm dec n=%zu", n);
        CHECK(n == 0u || memcmp(pt_b, in_b, n) == 0, "cpu gcm dec pt n=%zu", n);
        // In-place encrypt + forged in-place decrypt (must keep ct intact!) + valid in-place decrypt
        if (n > 0u) {
            memcpy(pt_b, in_b, n);
            uint8_t ip_tag[16];
            CHECK(bm_cpu_crypto_aes256_gcm_enc(gkey, giv, al ? aad_b : NULL, al,
                                               pt_b, pt_b, n, ip_tag, NULL) == BM_OK,
                  "cpu gcm inplace enc n=%zu", n);
            CHECK(memcmp(pt_b, ct_b, n) == 0 && memcmp(ip_tag, o_tag, 16u) == 0,
                  "cpu gcm inplace enc match n=%zu", n);
            CHECK(bm_cpu_crypto_aes256_gcm_dec(gkey, giv, al ? aad_b : NULL, al,
                                               pt_b, pt_b, n, bad_tag, NULL) == BM_ERR_ARG,
                  "cpu gcm inplace forged n=%zu", n);
            CHECK(memcmp(pt_b, ct_b, n) == 0, "cpu gcm inplace forged altered buf n=%zu", n);
            CHECK(bm_cpu_crypto_aes256_gcm_dec(gkey, giv, al ? aad_b : NULL, al,
                                               pt_b, pt_b, n, ip_tag, NULL) == BM_OK,
                  "cpu gcm inplace dec n=%zu", n);
            CHECK(memcmp(pt_b, in_b, n) == 0, "cpu gcm inplace dec match n=%zu", n);
        }
    }
    free(in_b); free(ct_b); free(pt_b); free(ref_ct);
}

static void test_chacha20_kats_and_odd(void)
{
    static const char kRfcPt[] =
        "Ladies and Gentlemen of the class of '99: If I could offer you only "
        "one tip for the future, sunscreen would be it.";
    const size_t pt_len = strlen(kRfcPt); // 114
    CHECK(pt_len == 114u, "RFC 8439 PT len");

    // Official RFC 8439 Section 2.4.2 ChaCha20 KAT
    uint8_t key[32], nonce[12], exp_ct[114], got_ct[114], got_pt[114];
    parse_hex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f", key, 32u);
    parse_hex("000000000000004a00000000", nonce, 12u);
    parse_hex("6e2e359a2568f98041ba0728dd0d6981e97e7aec1d4360c20a27afccfd9fae0b"
              "f91b65c5524733ab8f593dabcd62b3571639d624e65152ab8f530c359f0861d8"
              "07ca0dbf500d6a6156a38e088a22b65e52bc514d16ccf806818ce91ab7793736"
              "5af90bbf74a35be6b40b8eedf2785e42874d", exp_ct, 114u);
    CHECK(bm_cpu_crypto_chacha20(key, nonce, 1u, (const uint8_t *)kRfcPt,
                                 got_ct, pt_len, NULL) == BM_OK, "RFC8439 ChaCha20");
    CHECK(memcmp(got_ct, exp_ct, pt_len) == 0, "RFC8439 2.4.2 ChaCha20 CT mismatch");
    CHECK(bm_cpu_crypto_chacha20(key, nonce, 1u, got_ct, got_pt, pt_len, NULL) == BM_OK, "ChaCha20 inv");
    CHECK(memcmp(got_pt, kRfcPt, pt_len) == 0, "ChaCha20 invert mismatch");

    // Official RFC 8439 Section 2.8.2 ChaCha20-Poly1305 AEAD KAT
    uint8_t akey[32], anonce[12], aad[12], exp_act[114], exp_tag[16], tag[16];
    parse_hex("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f", akey, 32u);
    parse_hex("070000004041424344454647", anonce, 12u);
    parse_hex("50515253c0c1c2c3c4c5c6c7", aad, 12u);
    parse_hex("d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6"
              "3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b36"
              "92ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc"
              "3ff4def08e4b7a9de576d26586cec64b6116", exp_act, 114u);
    parse_hex("1ae10b594f09e26a7e902ecbd0600691", exp_tag, 16u);
    CHECK(bm_cpu_crypto_chacha20_poly1305_enc(akey, anonce, aad, 12u,
                                              (const uint8_t *)kRfcPt, got_ct,
                                              pt_len, tag, NULL) == BM_OK,
          "RFC8439 AEAD enc");
    CHECK(memcmp(got_ct, exp_act, pt_len) == 0, "RFC8439 2.8.2 AEAD CT mismatch");
    CHECK(memcmp(tag, exp_tag, 16u) == 0, "RFC8439 2.8.2 AEAD tag mismatch");
    CHECK(bm_cpu_crypto_chacha20_poly1305_dec(akey, anonce, aad, 12u, got_ct,
                                              got_pt, pt_len, tag, NULL) == BM_OK,
          "RFC8439 AEAD dec");
    CHECK(memcmp(got_pt, kRfcPt, pt_len) == 0, "RFC8439 2.8.2 AEAD PT mismatch");

    // Odd & large lengths + tampered-tag non-leakage
    const size_t lens[] = {0u, 1u, 15u, 16u, 17u, 63u, 64u, 65u, 127u, 128u,
                           129u, 255u, 256u, 257u, 2045u, 4097u, 8191u, 8193u,
                           65537u, 262145u};
    const size_t aad_lens[] = {0u, 1u, 15u, 16u, 17u, 33u, 257u};
    const size_t max_n = 262145u;
    uint8_t *in_b = (uint8_t *)malloc(max_n);
    uint8_t *ct_b = (uint8_t *)malloc(max_n);
    uint8_t *pt_b = (uint8_t *)malloc(max_n);
    uint8_t *ref_ct = (uint8_t *)malloc(max_n);
    uint8_t aad_b[257];
    CHECK(in_b && ct_b && pt_b && ref_ct, "chacha odd alloc");
    if (!in_b || !ct_b || !pt_b || !ref_ct) {
        free(in_b); free(ct_b); free(pt_b); free(ref_ct); return;
    }
    fill_bytes(in_b, max_n, 0xCC200DDull);
    fill_bytes(aad_b, sizeof aad_b, 0xAAD002ull);
    for (size_t li = 0u; li < sizeof(lens) / sizeof(lens[0]); li++) {
        const size_t n = lens[li];
        const size_t al = aad_lens[li % (sizeof(aad_lens) / sizeof(aad_lens[0]))];
        uint8_t o_tag[16], r_tag[16];
        CHECK(bm_cpu_crypto_chacha20_poly1305_enc(akey, anonce, al ? aad_b : NULL,
                                                  al, n ? in_b : NULL,
                                                  n ? ct_b : NULL, n, o_tag,
                                                  NULL) == BM_OK,
              "cpu ccpoly enc n=%zu", n);
        ref_chacha20_poly1305_enc(akey, anonce, aad_b, al, in_b, ref_ct, n, r_tag);
        CHECK(memcmp(ct_b, ref_ct, n) == 0, "cpu ccpoly ct vs ref n=%zu", n);
        CHECK(memcmp(o_tag, r_tag, 16u) == 0, "cpu ccpoly tag vs ref n=%zu", n);

        // Forged tag must not touch pt_b
        uint8_t bad_tag[16];
        memcpy(bad_tag, o_tag, 16u);
        bad_tag[li & 15u] ^= 0x08u;
        if (n > 0u) memset(pt_b, 0xA5, n);
        CHECK(bm_cpu_crypto_chacha20_poly1305_dec(akey, anonce, al ? aad_b : NULL,
                                                  al, n ? ct_b : NULL,
                                                  n ? pt_b : NULL, n, bad_tag,
                                                  NULL) == BM_ERR_ARG,
              "cpu ccpoly forged n=%zu", n);
        for (size_t k = 0u; k < n; k++) {
            if (pt_b[k] != 0xA5u) {
                CHECK(0, "cpu ccpoly forged leaked plaintext at %zu (n=%zu)", k, n);
                break;
            }
        }
        // Valid decrypt + in-place check
        CHECK(bm_cpu_crypto_chacha20_poly1305_dec(akey, anonce, al ? aad_b : NULL,
                                                  al, n ? ct_b : NULL,
                                                  n ? pt_b : NULL, n, o_tag,
                                                  NULL) == BM_OK,
              "cpu ccpoly dec n=%zu", n);
        CHECK(n == 0u || memcmp(pt_b, in_b, n) == 0, "cpu ccpoly dec pt n=%zu", n);
        if (n > 0u) {
            memcpy(pt_b, in_b, n);
            uint8_t ip_tag[16];
            CHECK(bm_cpu_crypto_chacha20_poly1305_enc(akey, anonce, al ? aad_b : NULL,
                                                      al, pt_b, pt_b, n, ip_tag,
                                                      NULL) == BM_OK,
                  "cpu ccpoly inplace enc n=%zu", n);
            CHECK(memcmp(pt_b, ct_b, n) == 0 && memcmp(ip_tag, o_tag, 16u) == 0,
                  "cpu ccpoly inplace enc match n=%zu", n);
            CHECK(bm_cpu_crypto_chacha20_poly1305_dec(akey, anonce, al ? aad_b : NULL,
                                                      al, pt_b, pt_b, n, bad_tag,
                                                      NULL) == BM_ERR_ARG,
                  "cpu ccpoly inplace forged n=%zu", n);
            CHECK(memcmp(pt_b, ct_b, n) == 0, "cpu ccpoly inplace forged intact n=%zu", n);
            CHECK(bm_cpu_crypto_chacha20_poly1305_dec(akey, anonce, al ? aad_b : NULL,
                                                      al, pt_b, pt_b, n, ip_tag,
                                                      NULL) == BM_OK,
                  "cpu ccpoly inplace dec n=%zu", n);
            CHECK(memcmp(pt_b, in_b, n) == 0, "cpu ccpoly inplace dec match n=%zu", n);
        }
    }
    free(in_b); free(ct_b); free(pt_b); free(ref_ct);
}

static void test_sha256_and_merkle_kats(void)
{
    uint8_t dig[32], exp[32];
    // FIPS 180-4 KAT 1: ""
    parse_hex("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", exp, 32u);
    CHECK(bm_cpu_crypto_sha256_batch(NULL, 1ull, 0u, dig, NULL) == BM_OK, "SHA256 empty");
    CHECK(memcmp(dig, exp, 32u) == 0, "SHA256 empty KAT mismatch");

    // FIPS 180-4 KAT 2: "abc"
    parse_hex("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", exp, 32u);
    CHECK(bm_cpu_crypto_sha256_batch((const uint8_t *)"abc", 1ull, 3u, dig, NULL) == BM_OK, "SHA256 abc");
    CHECK(memcmp(dig, exp, 32u) == 0, "SHA256 abc KAT mismatch");

    // FIPS 180-4 KAT 3: 56-byte message (2-block padding boundary)
    static const char kSha56[] = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    parse_hex("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", exp, 32u);
    CHECK(bm_cpu_crypto_sha256_batch((const uint8_t *)kSha56, 1ull, 56u, dig, NULL) == BM_OK, "SHA256 56B");
    CHECK(memcmp(dig, exp, 32u) == 0, "SHA256 56B KAT mismatch");

    // FIPS 180-4 KAT 4: 1,000,000 x 'a'
    uint8_t *mil = (uint8_t *)malloc(1000000u);
    CHECK(mil != NULL, "sha 1M alloc");
    if (mil != NULL) {
        memset(mil, 'a', 1000000u);
        parse_hex("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", exp, 32u);
        CHECK(bm_cpu_crypto_sha256_batch(mil, 1ull, 1000000u, dig, NULL) == BM_OK, "SHA256 1M a");
        CHECK(memcmp(dig, exp, 32u) == 0, "SHA256 1M a KAT mismatch");
        free(mil);
    }

    // Multi-buffer batched SHA-256 across odd lengths & batch sizes vs CC_SHA256
    const size_t mlens[] = {0u, 1u, 15u, 55u, 56u, 63u, 64u, 65u, 119u, 120u, 128u, 256u, 1025u};
    const uint64_t batches[] = {1ull, 2ull, 3ull, 7ull, 17ull, 129ull, 2051ull};
    for (size_t mi = 0u; mi < sizeof(mlens) / sizeof(mlens[0]); mi++) {
        const size_t ml = mlens[mi];
        const uint64_t b = batches[mi % (sizeof(batches) / sizeof(batches[0]))];
        uint8_t *msgs = (ml > 0u) ? (uint8_t *)malloc((size_t)(b * ml)) : NULL;
        uint8_t *ours = (uint8_t *)malloc((size_t)(b * 32ull));
        if ((ml > 0u && !msgs) || !ours) { free(msgs); free(ours); CHECK(0, "sha batch alloc"); return; }
        if (ml > 0u) fill_bytes(msgs, (size_t)(b * ml), 0x5A256000ull + mi);
        CHECK(bm_cpu_crypto_sha256_batch(msgs, b, ml, ours, NULL) == BM_OK,
              "sha batch b=%llu ml=%zu", (unsigned long long)b, ml);
        for (uint64_t i = 0ull; i < b; i++) {
            uint8_t cc[32];
            CC_SHA256(ml > 0u ? msgs + i * ml : (const uint8_t *)"", (CC_LONG)ml, cc);
            if (memcmp(ours + i * 32ull, cc, 32u) != 0) {
                CHECK(0, "sha batch mismatch i=%llu b=%llu ml=%zu",
                      (unsigned long long)i, (unsigned long long)b, ml);
                break;
            }
        }
        free(msgs); free(ours);
    }

    // Binary Merkle Tree across power-of-2 leaf counts & odd leaf sizes
    const uint64_t lcnts[] = {1ull, 2ull, 4ull, 8ull, 16ull, 128ull, 256ull, 1024ull, 4096ull};
    const size_t llens[] = {0u, 1u, 17u, 64u, 128u, 257u};
    for (size_t ci = 0u; ci < sizeof(lcnts) / sizeof(lcnts[0]); ci++) {
        const uint64_t nl = lcnts[ci];
        const size_t lb = llens[ci % (sizeof(llens) / sizeof(llens[0]))];
        const uint64_t nn = bm_crypto_merkle_node_count(nl);
        uint8_t *leaves = (lb > 0u) ? (uint8_t *)malloc((size_t)(nl * lb)) : NULL;
        uint8_t *nodes_o = (uint8_t *)malloc((size_t)(nn * 32ull));
        uint8_t *nodes_r = (uint8_t *)malloc((size_t)(nn * 32ull));
        if ((lb > 0u && !leaves) || !nodes_o || !nodes_r) {
            free(leaves); free(nodes_o); free(nodes_r); CHECK(0, "merkle alloc"); return;
        }
        if (lb > 0u) fill_bytes(leaves, (size_t)(nl * lb), 0x3E8C1E00ull + ci);
        uint8_t root_o1[32], root_o2[32], root_r[32];
        ref_merkle_sha256(leaves, nl, lb, root_r, nodes_r);
        CHECK(bm_cpu_crypto_merkle_sha256(leaves, nl, lb, root_o1, NULL, NULL) == BM_OK,
              "merkle root-only nl=%llu", (unsigned long long)nl);
        CHECK(memcmp(root_o1, root_r, 32u) == 0,
              "merkle root-only mismatch nl=%llu lb=%zu", (unsigned long long)nl, lb);
        CHECK(bm_cpu_crypto_merkle_sha256(leaves, nl, lb, root_o2, nodes_o, NULL) == BM_OK,
              "merkle full nl=%llu", (unsigned long long)nl);
        CHECK(memcmp(root_o2, root_r, 32u) == 0,
              "merkle full root mismatch nl=%llu", (unsigned long long)nl);
        CHECK(memcmp(nodes_o, nodes_r, (size_t)(nn * 32ull)) == 0,
              "merkle full nodes mismatch nl=%llu lb=%zu", (unsigned long long)nl, lb);
        free(leaves); free(nodes_o); free(nodes_r);
    }
}

static void test_ntt_kyber_and_u32(void)
{
    // 1. FIPS 203 ML-KEM Kyber (n=256, q=3329): exact schoolbook polynomial multiplication!
    const uint64_t kb = 17ull;
    int16_t *ka = (int16_t *)malloc((size_t)kb * 256u * sizeof(int16_t));
    int16_t *kb_p = (int16_t *)malloc((size_t)kb * 256u * sizeof(int16_t));
    int16_t *ka_hat = (int16_t *)malloc((size_t)kb * 256u * sizeof(int16_t));
    int16_t *kb_hat = (int16_t *)malloc((size_t)kb * 256u * sizeof(int16_t));
    int16_t *kc_hat = (int16_t *)malloc((size_t)kb * 256u * sizeof(int16_t));
    int16_t *kc = (int16_t *)malloc((size_t)kb * 256u * sizeof(int16_t));
    int16_t *k_inv = (int16_t *)malloc((size_t)kb * 256u * sizeof(int16_t));
    CHECK(ka && kb_p && ka_hat && kb_hat && kc_hat && kc && k_inv, "kyber alloc");
    if (!ka || !kb_p || !ka_hat || !kb_hat || !kc_hat || !kc || !k_inv) {
        free(ka); free(kb_p); free(ka_hat); free(kb_hat); free(kc_hat); free(kc); free(k_inv);
        return;
    }
    uint64_t st = 0xC7BE8111ull;
    for (uint64_t p = 0ull; p < kb; p++) {
        for (int i = 0; i < 256; i++) {
            if (p == 0ull) {
                ka[p * 256 + i] = (i == 0) ? 1 : 0; // identity 1
                kb_p[p * 256 + i] = (int16_t)(i * 13 - 1500);
            } else if (p == 1ull) {
                ka[p * 256 + i] = (i == 1) ? 1 : 0; // X (tests X^256 = -1)
                kb_p[p * 256 + i] = (i == 255) ? 1 : (int16_t)(i - 128);
            } else if (p == 2ull) {
                // Full signed int16 extremes [-32768, 32767]
                ka[p * 256 + i] = (int16_t)(splitmix64(&st) & 0xFFFFu);
                kb_p[p * 256 + i] = (int16_t)(splitmix64(&st) & 0xFFFFu);
            } else {
                ka[p * 256 + i] = (int16_t)((int)(splitmix64(&st) % 3329u));
                kb_p[p * 256 + i] = (int16_t)((int)(splitmix64(&st) % 3329u));
            }
        }
    }
    CHECK(bm_cpu_crypto_ntt_kyber(ka, ka_hat, kb, BM_CRYPTO_NTT_FORWARD, NULL) == BM_OK, "kyber fwd a");
    CHECK(bm_cpu_crypto_ntt_kyber(kb_p, kb_hat, kb, BM_CRYPTO_NTT_FORWARD, NULL) == BM_OK, "kyber fwd b");
    CHECK(bm_cpu_crypto_ntt_kyber_basemul(ka_hat, kb_hat, kc_hat, kb, NULL) == BM_OK, "kyber basemul");
    CHECK(bm_cpu_crypto_ntt_kyber(kc_hat, kc, kb, BM_CRYPTO_NTT_INVERSE, NULL) == BM_OK, "kyber inv c");
    CHECK(bm_cpu_crypto_ntt_kyber(ka_hat, k_inv, kb, BM_CRYPTO_NTT_INVERSE, NULL) == BM_OK, "kyber inv a");

    for (uint64_t p = 0ull; p < kb; p++) {
        int16_t ref[256];
        ref_schoolbook_kyber(ka + p * 256, kb_p + p * 256, ref);
        for (int i = 0; i < 256; i++) {
            int16_t h = ka_hat[p * 256 + i];
            CHECK(h >= 0 && h < 3329, "kyber fwd canonical p=%llu i=%d v=%d",
                  (unsigned long long)p, i, h);
            int16_t bm_v = kc_hat[p * 256 + i];
            CHECK(bm_v >= 0 && bm_v < 3329, "kyber basemul canonical");
            int16_t exp_a = (int16_t)(((int)ka[p * 256 + i] % 3329 + 3329) % 3329);
            if (k_inv[p * 256 + i] != exp_a) {
                CHECK(0, "kyber INTT(NTT(a)) mismatch p=%llu i=%d got=%d exp=%d",
                      (unsigned long long)p, i, k_inv[p * 256 + i], exp_a);
                break;
            }
            if (kc[p * 256 + i] != ref[i]) {
                CHECK(0, "kyber schoolbook poly mul mismatch p=%llu i=%d got=%d exp=%d",
                      (unsigned long long)p, i, kc[p * 256 + i], ref[i]);
                break;
            }
        }
    }
    // In-place Kyber NTT -> INTT parity on parallel batch (513 polys)
    const uint64_t big_kb = 513ull;
    int16_t *kip = (int16_t *)malloc((size_t)big_kb * 256u * sizeof(int16_t));
    int16_t *korig = (int16_t *)malloc((size_t)big_kb * 256u * sizeof(int16_t));
    if (kip && korig) {
        for (uint64_t i = 0ull; i < big_kb * 256ull; i++) {
            korig[i] = (int16_t)(splitmix64(&st) % 3329u);
            kip[i] = korig[i];
        }
        CHECK(bm_cpu_crypto_ntt_kyber(kip, kip, big_kb, BM_CRYPTO_NTT_FORWARD, NULL) == BM_OK, "kyber ip fwd");
        CHECK(bm_cpu_crypto_ntt_kyber(kip, kip, big_kb, BM_CRYPTO_NTT_INVERSE, NULL) == BM_OK, "kyber ip inv");
        CHECK(memcmp(kip, korig, (size_t)big_kb * 512u) == 0, "kyber 513 inplace parity");
    }
    free(kip); free(korig);
    free(ka); free(kb_p); free(ka_hat); free(kb_hat); free(kc_hat); free(kc); free(k_inv);

    // 2. 32-bit FHE Negacyclic NTT across ALL n in {256, 512, 1024, 2048, 4096}
    //    and multiple primes including q >= 2^30 (2013265921)!
    typedef struct u32_case { uint32_t n; uint32_t q; } u32_case;
    const u32_case ucases[] = {
        {256u,  12289u},
        {512u,  12289u},
        {1024u, 12289u},
        {2048u, 12289u},
        {256u,  65537u},
        {4096u, 65537u},
        {256u,  998244353u},
        {512u,  998244353u},
        {1024u, 998244353u},
        {2048u, 998244353u},
        {4096u, 998244353u},
        {256u,  2013265921u}, // q >= 2^30 path!
        {1024u, 2013265921u},
        {4096u, 2013265921u},
    };
    for (size_t ci = 0u; ci < sizeof(ucases) / sizeof(ucases[0]); ci++) {
        bm_crypto_ntt_u32_desc desc;
        CHECK(make_u32_desc(ucases[ci].n, ucases[ci].q, &desc) == BM_OK,
              "desc_init n=%u q=%u", ucases[ci].n, ucases[ci].q);
        const uint32_t n = desc.n, q = desc.q;
        const uint64_t batch = (n <= 1024u) ? 5ull : 3ull;
        uint32_t *a = (uint32_t *)malloc((size_t)batch * n * 4u);
        uint32_t *b = (uint32_t *)malloc((size_t)batch * n * 4u);
        uint32_t *ah = (uint32_t *)malloc((size_t)batch * n * 4u);
        uint32_t *bh = (uint32_t *)malloc((size_t)batch * n * 4u);
        uint32_t *ch = (uint32_t *)malloc((size_t)batch * n * 4u);
        uint32_t *c = (uint32_t *)malloc((size_t)batch * n * 4u);
        uint32_t *ref = (uint32_t *)malloc((size_t)n * 4u);
        if (!a || !b || !ah || !bh || !ch || !c || !ref) {
            free(a); free(b); free(ah); free(bh); free(ch); free(c); free(ref);
            CHECK(0, "u32 ntt alloc"); return;
        }
        for (uint64_t p = 0ull; p < batch; p++) {
            for (uint32_t i = 0u; i < n; i++) {
                if (p == 0ull) {
                    // Test unreduced uint32 inputs >= q including 0xFFFFFFFF
                    a[p * n + i] = (i == 0u) ? 0xFFFFFFFFu : (uint32_t)splitmix64(&st);
                    b[p * n + i] = (i == n - 1u) ? (q - 1u) : (uint32_t)splitmix64(&st);
                } else {
                    a[p * n + i] = (uint32_t)(splitmix64(&st) % q);
                    b[p * n + i] = (uint32_t)(splitmix64(&st) % q);
                }
            }
        }
        CHECK(bm_cpu_crypto_ntt_u32(&desc, a, ah, batch, BM_CRYPTO_NTT_FORWARD, NULL) == BM_OK,
              "u32 fwd n=%u q=%u", n, q);
        CHECK(bm_cpu_crypto_ntt_u32(&desc, b, bh, batch, BM_CRYPTO_NTT_FORWARD, NULL) == BM_OK,
              "u32 fwd b n=%u q=%u", n, q);
        CHECK(bm_cpu_crypto_ntt_u32_pointmul(&desc, ah, bh, ch, batch, NULL) == BM_OK,
              "u32 pm n=%u q=%u", n, q);
        CHECK(bm_cpu_crypto_ntt_u32(&desc, ch, c, batch, BM_CRYPTO_NTT_INVERSE, NULL) == BM_OK,
              "u32 inv c n=%u q=%u", n, q);
        // Check schoolbook multiplication on poly 0 (unreduced) and poly 1
        for (uint64_t p = 0ull; p < 2ull; p++) {
            ref_schoolbook_u32(a + p * n, b + p * n, ref, n, q);
            for (uint32_t i = 0u; i < n; i++) {
                CHECK(ah[p * n + i] < q && ch[p * n + i] < q && c[p * n + i] < q,
                      "u32 canonical n=%u q=%u", n, q);
                if (c[p * n + i] != ref[i]) {
                    CHECK(0, "u32 schoolbook mismatch n=%u q=%u p=%llu i=%u got=%u exp=%u",
                          n, q, (unsigned long long)p, i, c[p * n + i], ref[i]);
                    break;
                }
            }
        }
        // In-place forward + inverse check
        memcpy(ah, a, (size_t)batch * n * 4u);
        CHECK(bm_cpu_crypto_ntt_u32(&desc, ah, ah, batch, BM_CRYPTO_NTT_FORWARD, NULL) == BM_OK, "u32 ip fwd");
        CHECK(bm_cpu_crypto_ntt_u32(&desc, ah, ah, batch, BM_CRYPTO_NTT_INVERSE, NULL) == BM_OK, "u32 ip inv");
        for (uint64_t i = 0ull; i < batch * n; i++) {
            if (ah[i] != (a[i] % q)) {
                CHECK(0, "u32 inplace mismatch n=%u q=%u idx=%llu", n, q, (unsigned long long)i);
                break;
            }
        }
        free(a); free(b); free(ah); free(bh); free(ch); free(c); free(ref);
    }
}

typedef struct cpu_tsan_arg {
    int tid;
    int errs;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_arg *ta = (cpu_tsan_arg *)arg;
    const size_t n = 4096u + (size_t)ta->tid * 137u;
    uint8_t key[32], iv[12], aad[33], tag[16];
    uint8_t *pt = (uint8_t *)malloc(n);
    uint8_t *ct = (uint8_t *)malloc(n);
    uint8_t *dec = (uint8_t *)malloc(n);
    if (!pt || !ct || !dec) {
        free(pt); free(ct); free(dec); ta->errs++; return NULL;
    }
    fill_bytes(key, 32u, 0x75A000ull + (uint64_t)ta->tid);
    fill_bytes(iv, 12u, 0x75A100ull + (uint64_t)ta->tid);
    fill_bytes(aad, 33u, 0x75A200ull + (uint64_t)ta->tid);
    fill_bytes(pt, n, 0x75A300ull + (uint64_t)ta->tid);

    bm_crypto_ntt_u32_desc desc;
    make_u32_desc(512u, (ta->tid & 1) ? 998244353u : 2013265921u, &desc);
    uint32_t u_in[512 * 4], u_mid[512 * 4], u_out[512 * 4];
    for (int i = 0; i < 512 * 4; i++) u_in[i] = (uint32_t)((i * 2654435761u + (uint32_t)ta->tid) % desc.q);
    int16_t k_in[256 * 4], k_mid[256 * 4], k_out[256 * 4];
    for (int i = 0; i < 256 * 4; i++) k_in[i] = (int16_t)((i * 37 + ta->tid) % 3329);

    for (int it = 0; it < 4; it++) {
        if (bm_cpu_crypto_aes256_gcm_enc(key, iv, aad, 33u, pt, ct, n, tag, NULL) != BM_OK ||
            bm_cpu_crypto_aes256_gcm_dec(key, iv, aad, 33u, ct, dec, n, tag, NULL) != BM_OK ||
            memcmp(pt, dec, n) != 0) {
            ta->errs++;
        }
        if (bm_cpu_crypto_chacha20_poly1305_enc(key, iv, aad, 33u, pt, ct, n, tag, NULL) != BM_OK ||
            bm_cpu_crypto_chacha20_poly1305_dec(key, iv, aad, 33u, ct, dec, n, tag, NULL) != BM_OK ||
            memcmp(pt, dec, n) != 0) {
            ta->errs++;
        }
        uint8_t root[32];
        if (bm_cpu_crypto_merkle_sha256(pt, 64ull, 64u, root, NULL, NULL) != BM_OK) {
            ta->errs++;
        }
        if (bm_cpu_crypto_ntt_kyber(k_in, k_mid, 4ull, BM_CRYPTO_NTT_FORWARD, NULL) != BM_OK ||
            bm_cpu_crypto_ntt_kyber(k_mid, k_out, 4ull, BM_CRYPTO_NTT_INVERSE, NULL) != BM_OK ||
            memcmp(k_in, k_out, sizeof k_in) != 0) {
            ta->errs++;
        }
        if (bm_cpu_crypto_ntt_u32(&desc, u_in, u_mid, 4ull, BM_CRYPTO_NTT_FORWARD, NULL) != BM_OK ||
            bm_cpu_crypto_ntt_u32(&desc, u_mid, u_out, 4ull, BM_CRYPTO_NTT_INVERSE, NULL) != BM_OK ||
            memcmp(u_in, u_out, sizeof u_in) != 0) {
            ta->errs++;
        }
    }
    free(pt); free(ct); free(dec);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].errs = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0, "pthread_create cpu");
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].errs == 0, "cpu tsan worker %d errs=%d", i, args[i].errs);
    }
}

// ---------------------------------------------------------------------------
// Hardware Tests: Parity, Extreme Splits, Shape-Key Reuse, Single-CB 0xA5
// Canaries, Every-Slot MTLStorageModePrivate Matrix, & 4-Caller GPU TSan
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 0u ? bytes : 16u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                       const void *src, size_t bytes)
{
    size_t sz = bytes > 0u ? bytes : 16u;
    id<MTLBuffer> pb = [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (pb == nil) return nil;
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> sb = [dev newBufferWithBytes:src length:bytes
                                           options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:sb sourceOffset:0 toBuffer:pb destinationOffset:0 size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return pb;
}

static void read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         id<MTLBuffer> pb, size_t off, void *dst, size_t bytes)
{
    if (bytes == 0u) return;
    id<MTLBuffer> sb = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pb sourceOffset:off toBuffer:sb destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, sb.contents, bytes);
}

static void check_canaries(const uint8_t *buf, size_t total, size_t off,
                           size_t len, const char *label)
{
    for (size_t i = 0u; i < off; i++) {
        if (buf[i] != 0xA5u) {
            CHECK(0, "canary lo clobbered (%s) at byte %zu (off=%zu)", label, i, off);
            return;
        }
    }
    for (size_t i = off + len; i < total; i++) {
        if (buf[i] != 0xA5u) {
            CHECK(0, "canary hi clobbered (%s) at byte %zu (off+len=%zu)", label, i, off + len);
            return;
        }
    }
}

static void test_hw_parity_all_modes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_crypto *c_cpu = NULL, *c_gpu = NULL, *c_het = NULL, *c_auto = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_crypto_create((__bridge void *)dev, (__bridge void *)q, BM_CRYPTO_CPU, &c_cpu, msg, sizeof msg) == BM_OK, "create CPU: %s", msg);
    CHECK(bm_gpu_crypto_create((__bridge void *)dev, (__bridge void *)q, BM_CRYPTO_GPU, &c_gpu, msg, sizeof msg) == BM_OK, "create GPU: %s", msg);
    CHECK(bm_gpu_crypto_create((__bridge void *)dev, (__bridge void *)q, BM_CRYPTO_HETERO, &c_het, msg, sizeof msg) == BM_OK, "create HETERO: %s", msg);
    CHECK(bm_gpu_crypto_create((__bridge void *)dev, (__bridge void *)q, BM_CRYPTO_AUTO, &c_auto, msg, sizeof msg) == BM_OK, "create AUTO: %s", msg);
    if (!c_cpu || !c_gpu || !c_het || !c_auto) return;
    bm_gpu_crypto *ctxs[4] = {c_cpu, c_gpu, c_het, c_auto};
    const char *mnames[4] = {"CPU", "GPU", "HETERO", "AUTO"};

    // 1. AES-256-CTR, AES-256-GCM, ChaCha20, ChaCha20-Poly1305 across odd sizes
    const size_t lens[] = {0u, 1u, 15u, 16u, 17u, 63u, 64u, 65u, 2045u, 2048u,
                           4097u, 8191u, 8193u, 65537u, 131073u};
    const size_t max_n = 131073u;
    id<MTLBuffer> in_b = make_shared(dev, max_n);
    id<MTLBuffer> ct_b = make_shared(dev, max_n);
    id<MTLBuffer> pt_b = make_shared(dev, max_n);
    id<MTLBuffer> aad_b = make_shared(dev, 73u);
    uint8_t *ref_ct = (uint8_t *)malloc(max_n);
    uint8_t key[32], iv16[16], nonce[12];
    fill_bytes(key, 32u, 0x111001ull);
    fill_bytes(iv16, 16u, 0x111002ull);
    fill_bytes(nonce, 12u, 0x111003ull);
    fill_bytes((uint8_t *)in_b.contents, max_n, 0x111004ull);
    fill_bytes((uint8_t *)aad_b.contents, 73u, 0x111005ull);

    for (size_t li = 0u; li < sizeof(lens) / sizeof(lens[0]); li++) {
        const size_t n = lens[li];
        const size_t al = (li & 1u) ? 73u : 0u;
        uint8_t ref_tag[16], got_tag[16];

        // AES-256-CTR
        CHECK(bm_cpu_crypto_aes256_ctr(key, iv16, (const uint8_t *)in_b.contents, ref_ct, n, NULL) == BM_OK, "ref ctr");
        for (int m = 0; m < 4; m++) {
            memset(ct_b.contents, 0x5A, n);
            CHECK(bm_gpu_crypto_aes256_ctr(ctxs[m], key, iv16, (__bridge void *)in_b,
                                           (__bridge void *)ct_b, n, NULL, NULL) == BM_OK,
                  "aes ctr %s n=%zu", mnames[m], n);
            CHECK(n == 0u || memcmp(ct_b.contents, ref_ct, n) == 0,
                  "aes ctr mismatch %s n=%zu", mnames[m], n);
        }

        // AES-256-GCM enc + valid dec + forged dec (no plaintext leak!)
        CHECK(bm_cpu_crypto_aes256_gcm_enc(key, nonce, al ? (const uint8_t *)aad_b.contents : NULL, al,
                                           n ? (const uint8_t *)in_b.contents : NULL,
                                           n ? ref_ct : NULL, n, ref_tag, NULL) == BM_OK, "ref gcm");
        for (int m = 0; m < 4; m++) {
            memset(ct_b.contents, 0x5A, n);
            memset(got_tag, 0, 16u);
            CHECK(bm_gpu_crypto_aes256_gcm_enc(ctxs[m], key, nonce,
                                               al ? (__bridge void *)aad_b : NULL, al,
                                               n ? (__bridge void *)in_b : NULL,
                                               n ? (__bridge void *)ct_b : NULL, n,
                                               got_tag, NULL, NULL) == BM_OK,
                  "gcm enc %s n=%zu", mnames[m], n);
            CHECK(n == 0u || memcmp(ct_b.contents, ref_ct, n) == 0,
                  "gcm ct mismatch %s n=%zu", mnames[m], n);
            CHECK(memcmp(got_tag, ref_tag, 16u) == 0,
                  "gcm tag mismatch %s n=%zu", mnames[m], n);

            // Forged tag must return BM_ERR_ARG and leave pt_b filled with 0xA5
            uint8_t bad_tag[16];
            memcpy(bad_tag, got_tag, 16u);
            bad_tag[15] ^= 0x01u;
            if (n > 0u) memset(pt_b.contents, 0xA5, n);
            CHECK(bm_gpu_crypto_aes256_gcm_dec(ctxs[m], key, nonce,
                                               al ? (__bridge void *)aad_b : NULL, al,
                                               n ? (__bridge void *)ct_b : NULL,
                                               n ? (__bridge void *)pt_b : NULL, n,
                                               bad_tag, NULL, NULL) == BM_ERR_ARG,
                  "gcm forged %s n=%zu", mnames[m], n);
            const uint8_t *pp = (const uint8_t *)pt_b.contents;
            for (size_t k = 0u; k < n; k++) {
                if (pp[k] != 0xA5u) {
                    CHECK(0, "gcm forged leaked pt %s n=%zu at %zu", mnames[m], n, k);
                    break;
                }
            }
            CHECK(bm_gpu_crypto_aes256_gcm_dec(ctxs[m], key, nonce,
                                               al ? (__bridge void *)aad_b : NULL, al,
                                               n ? (__bridge void *)ct_b : NULL,
                                               n ? (__bridge void *)pt_b : NULL, n,
                                               got_tag, NULL, NULL) == BM_OK,
                  "gcm dec %s n=%zu", mnames[m], n);
            CHECK(n == 0u || memcmp(pt_b.contents, in_b.contents, n) == 0,
                  "gcm dec pt mismatch %s n=%zu", mnames[m], n);
        }

        // ChaCha20
        CHECK(bm_cpu_crypto_chacha20(key, nonce, 7u, (const uint8_t *)in_b.contents, ref_ct, n, NULL) == BM_OK, "ref cc");
        for (int m = 0; m < 4; m++) {
            memset(ct_b.contents, 0x5A, n);
            CHECK(bm_gpu_crypto_chacha20(ctxs[m], key, nonce, 7u, (__bridge void *)in_b,
                                         (__bridge void *)ct_b, n, NULL, NULL) == BM_OK,
                  "chacha %s n=%zu", mnames[m], n);
            CHECK(n == 0u || memcmp(ct_b.contents, ref_ct, n) == 0,
                  "chacha mismatch %s n=%zu", mnames[m], n);
        }

        // ChaCha20-Poly1305 enc + forged dec + valid dec
        CHECK(bm_cpu_crypto_chacha20_poly1305_enc(key, nonce, al ? (const uint8_t *)aad_b.contents : NULL, al,
                                                  n ? (const uint8_t *)in_b.contents : NULL,
                                                  n ? ref_ct : NULL, n, ref_tag, NULL) == BM_OK, "ref ccpoly");
        for (int m = 0; m < 4; m++) {
            memset(ct_b.contents, 0x5A, n);
            memset(got_tag, 0, 16u);
            CHECK(bm_gpu_crypto_chacha20_poly1305_enc(ctxs[m], key, nonce,
                                                      al ? (__bridge void *)aad_b : NULL, al,
                                                      n ? (__bridge void *)in_b : NULL,
                                                      n ? (__bridge void *)ct_b : NULL, n,
                                                      got_tag, NULL, NULL) == BM_OK,
                  "ccpoly enc %s n=%zu", mnames[m], n);
            CHECK(n == 0u || memcmp(ct_b.contents, ref_ct, n) == 0,
                  "ccpoly ct mismatch %s n=%zu", mnames[m], n);
            CHECK(memcmp(got_tag, ref_tag, 16u) == 0,
                  "ccpoly tag mismatch %s n=%zu", mnames[m], n);
            uint8_t bad_tag[16];
            memcpy(bad_tag, got_tag, 16u);
            bad_tag[0] ^= 0x80u;
            if (n > 0u) memset(pt_b.contents, 0xA5, n);
            CHECK(bm_gpu_crypto_chacha20_poly1305_dec(ctxs[m], key, nonce,
                                                      al ? (__bridge void *)aad_b : NULL, al,
                                                      n ? (__bridge void *)ct_b : NULL,
                                                      n ? (__bridge void *)pt_b : NULL, n,
                                                      bad_tag, NULL, NULL) == BM_ERR_ARG,
                  "ccpoly forged %s n=%zu", mnames[m], n);
            const uint8_t *pp = (const uint8_t *)pt_b.contents;
            for (size_t k = 0u; k < n; k++) {
                if (pp[k] != 0xA5u) {
                    CHECK(0, "ccpoly forged leaked pt %s n=%zu at %zu", mnames[m], n, k);
                    break;
                }
            }
            CHECK(bm_gpu_crypto_chacha20_poly1305_dec(ctxs[m], key, nonce,
                                                      al ? (__bridge void *)aad_b : NULL, al,
                                                      n ? (__bridge void *)ct_b : NULL,
                                                      n ? (__bridge void *)pt_b : NULL, n,
                                                      got_tag, NULL, NULL) == BM_OK,
                  "ccpoly dec %s n=%zu", mnames[m], n);
            CHECK(n == 0u || memcmp(pt_b.contents, in_b.contents, n) == 0,
                  "ccpoly dec pt mismatch %s n=%zu", mnames[m], n);
        }
    }
    free(ref_ct);

    // 2. SHA-256 Batch parity across fast (<=256B aligned) and general (>256B / odd / 0B)
    const struct { uint64_t b; size_t ml; } sha_cases[] = {
        {1ull, 0u}, {7ull, 1u}, {129ull, 56u}, {513ull, 64u}, {1025ull, 256u}, {257ull, 300u}
    };
    for (size_t si = 0u; si < sizeof(sha_cases) / sizeof(sha_cases[0]); si++) {
        const uint64_t b = sha_cases[si].b;
        const size_t ml = sha_cases[si].ml;
        id<MTLBuffer> mb = (ml > 0u) ? make_shared(dev, (size_t)(b * ml)) : nil;
        id<MTLBuffer> db = make_shared(dev, (size_t)(b * 32ull));
        uint8_t *ref_d = (uint8_t *)malloc((size_t)(b * 32ull));
        if (ml > 0u) fill_bytes((uint8_t *)mb.contents, (size_t)(b * ml), 0x5A0000ull + si);
        CHECK(bm_cpu_crypto_sha256_batch(ml > 0u ? (const uint8_t *)mb.contents : NULL,
                                         b, ml, ref_d, NULL) == BM_OK, "ref sha batch");
        for (int m = 0; m < 4; m++) {
            memset(db.contents, 0x33, (size_t)(b * 32ull));
            CHECK(bm_gpu_crypto_sha256_batch(ctxs[m], (__bridge void *)mb, b, ml,
                                             (__bridge void *)db, NULL, NULL) == BM_OK,
                  "sha batch %s b=%llu ml=%zu", mnames[m], (unsigned long long)b, ml);
            CHECK(memcmp(db.contents, ref_d, (size_t)(b * 32ull)) == 0,
                  "sha batch mismatch %s b=%llu ml=%zu", mnames[m], (unsigned long long)b, ml);
        }
        free(ref_d);
    }

    // 3. Binary Merkle Tree parity (with & without nodes_out, up to 4096 leaves)
    const struct { uint64_t nl; size_t lb; } mk_cases[] = {
        {1ull, 0u}, {2ull, 17u}, {16ull, 64u}, {128ull, 128u},
        {256ull, 64u}, {1024ull, 64u}, {2048ull, 64u}, {4096ull, 128u}
    };
    for (size_t mi = 0u; mi < sizeof(mk_cases) / sizeof(mk_cases[0]); mi++) {
        const uint64_t nl = mk_cases[mi].nl;
        const size_t lb = mk_cases[mi].lb;
        const uint64_t nn = bm_crypto_merkle_node_count(nl);
        id<MTLBuffer> lbuf = (lb > 0u) ? make_shared(dev, (size_t)(nl * lb)) : nil;
        id<MTLBuffer> nbuf = make_shared(dev, (size_t)(nn * 32ull));
        uint8_t *ref_n = (uint8_t *)malloc((size_t)(nn * 32ull));
        uint8_t ref_r[32], got_r[32];
        if (lb > 0u) fill_bytes((uint8_t *)lbuf.contents, (size_t)(nl * lb), 0x3E0000ull + mi);
        CHECK(bm_cpu_crypto_merkle_sha256(lb > 0u ? (const uint8_t *)lbuf.contents : NULL,
                                          nl, lb, ref_r, ref_n, NULL) == BM_OK, "ref merkle");
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_crypto_merkle_sha256(ctxs[m], (__bridge void *)lbuf, nl, lb,
                                              got_r, NULL, NULL, NULL) == BM_OK,
                  "merkle root %s nl=%llu", mnames[m], (unsigned long long)nl);
            CHECK(memcmp(got_r, ref_r, 32u) == 0, "merkle root mismatch %s nl=%llu",
                  mnames[m], (unsigned long long)nl);
            memset(nbuf.contents, 0x77, (size_t)(nn * 32ull));
            CHECK(bm_gpu_crypto_merkle_sha256(ctxs[m], (__bridge void *)lbuf, nl, lb,
                                              got_r, (__bridge void *)nbuf, NULL, NULL) == BM_OK,
                  "merkle nodes %s nl=%llu", mnames[m], (unsigned long long)nl);
            CHECK(memcmp(got_r, ref_r, 32u) == 0 &&
                  memcmp(nbuf.contents, ref_n, (size_t)(nn * 32ull)) == 0,
                  "merkle nodes mismatch %s nl=%llu", mnames[m], (unsigned long long)nl);
        }
        free(ref_n);
    }

    // 4. Kyber NTT + BaseMul + INTT parity across all 4 modes
    {
        const uint64_t b = 257ull;
        const size_t bytes = (size_t)(b * 512ull);
        id<MTLBuffer> ab = make_shared(dev, bytes);
        id<MTLBuffer> bb = make_shared(dev, bytes);
        id<MTLBuffer> ob = make_shared(dev, bytes);
        int16_t *ref_f = (int16_t *)malloc(bytes);
        int16_t *ref_bm = (int16_t *)malloc(bytes);
        int16_t *ref_i = (int16_t *)malloc(bytes);
        uint64_t st = 0xC7BE8222ull;
        int16_t *ap = (int16_t *)ab.contents, *bp = (int16_t *)bb.contents;
        for (uint64_t i = 0ull; i < b * 256ull; i++) {
            ap[i] = (int16_t)(splitmix64(&st) & 0xFFFFu);
            bp[i] = (int16_t)(splitmix64(&st) % 3329u);
        }
        CHECK(bm_cpu_crypto_ntt_kyber(ap, ref_f, b, BM_CRYPTO_NTT_FORWARD, NULL) == BM_OK, "ref kfwd");
        CHECK(bm_cpu_crypto_ntt_kyber_basemul(ref_f, bp, ref_bm, b, NULL) == BM_OK, "ref kbm");
        CHECK(bm_cpu_crypto_ntt_kyber(ref_f, ref_i, b, BM_CRYPTO_NTT_INVERSE, NULL) == BM_OK, "ref kinv");
        for (int m = 0; m < 4; m++) {
            memset(ob.contents, 0x11, bytes);
            CHECK(bm_gpu_crypto_ntt_kyber(ctxs[m], (__bridge void *)ab, (__bridge void *)ob,
                                          b, BM_CRYPTO_NTT_FORWARD, NULL, NULL) == BM_OK, "kyber fwd %s", mnames[m]);
            CHECK(memcmp(ob.contents, ref_f, bytes) == 0, "kyber fwd parity %s", mnames[m]);
            CHECK(bm_gpu_crypto_ntt_kyber_basemul(ctxs[m], (__bridge void *)ob, (__bridge void *)bb,
                                                  (__bridge void *)ob, b, NULL, NULL) == BM_OK, "kyber bm %s", mnames[m]);
            CHECK(memcmp(ob.contents, ref_bm, bytes) == 0, "kyber bm parity %s", mnames[m]);
            memcpy(ob.contents, ref_f, bytes);
            CHECK(bm_gpu_crypto_ntt_kyber(ctxs[m], (__bridge void *)ob, (__bridge void *)ob,
                                          b, BM_CRYPTO_NTT_INVERSE, NULL, NULL) == BM_OK, "kyber inv %s", mnames[m]);
            CHECK(memcmp(ob.contents, ref_i, bytes) == 0, "kyber inv parity %s", mnames[m]);
        }
        free(ref_f); free(ref_bm); free(ref_i);
    }

    // 5. 32-bit FHE Negacyclic NTT + PointMul + INTT across ALL n=256..4096 & primes
    const struct { uint32_t n; uint32_t q; uint64_t b; } ntt_cases[] = {
        {256u,  12289u,      65ull},
        {512u,  998244353u,  33ull},
        {1024u, 998244353u,  33ull},
        {2048u, 998244353u,  17ull},
        {4096u, 998244353u,  17ull},
        {1024u, 2013265921u, 17ull},
        {4096u, 2013265921u, 9ull},
    };
    uint64_t ust = 0x97732222ull;
    for (size_t ni = 0u; ni < sizeof(ntt_cases) / sizeof(ntt_cases[0]); ni++) {
        bm_crypto_ntt_u32_desc desc;
        CHECK(make_u32_desc(ntt_cases[ni].n, ntt_cases[ni].q, &desc) == BM_OK, "u32 desc");
        const uint64_t b = ntt_cases[ni].b;
        const size_t bytes = (size_t)(b * desc.n * 4ull);
        id<MTLBuffer> ab = make_shared(dev, bytes);
        id<MTLBuffer> bb = make_shared(dev, bytes);
        id<MTLBuffer> ob = make_shared(dev, bytes);
        uint32_t *ref_f = (uint32_t *)malloc(bytes);
        uint32_t *ref_pm = (uint32_t *)malloc(bytes);
        uint32_t *ref_i = (uint32_t *)malloc(bytes);
        uint32_t *ap = (uint32_t *)ab.contents, *bp = (uint32_t *)bb.contents;
        for (uint64_t i = 0ull; i < b * desc.n; i++) {
            ap[i] = (i < desc.n) ? (uint32_t)splitmix64(&ust) : (uint32_t)(splitmix64(&ust) % desc.q);
            bp[i] = (uint32_t)(splitmix64(&ust) % desc.q);
        }
        CHECK(bm_cpu_crypto_ntt_u32(&desc, ap, ref_f, b, BM_CRYPTO_NTT_FORWARD, NULL) == BM_OK, "ref u32 fwd");
        CHECK(bm_cpu_crypto_ntt_u32_pointmul(&desc, ref_f, bp, ref_pm, b, NULL) == BM_OK, "ref u32 pm");
        CHECK(bm_cpu_crypto_ntt_u32(&desc, ref_f, ref_i, b, BM_CRYPTO_NTT_INVERSE, NULL) == BM_OK, "ref u32 inv");
        for (int m = 0; m < 4; m++) {
            memset(ob.contents, 0x22, bytes);
            CHECK(bm_gpu_crypto_ntt_u32(ctxs[m], &desc, (__bridge void *)ab, (__bridge void *)ob,
                                        b, BM_CRYPTO_NTT_FORWARD, NULL, NULL) == BM_OK,
                  "u32 fwd %s n=%u", mnames[m], desc.n);
            CHECK(memcmp(ob.contents, ref_f, bytes) == 0, "u32 fwd parity %s n=%u q=%u",
                  mnames[m], desc.n, desc.q);
            CHECK(bm_gpu_crypto_ntt_u32_pointmul(ctxs[m], &desc, (__bridge void *)ob,
                                                 (__bridge void *)bb, (__bridge void *)ob,
                                                 b, NULL, NULL) == BM_OK,
                  "u32 pm %s n=%u", mnames[m], desc.n);
            CHECK(memcmp(ob.contents, ref_pm, bytes) == 0, "u32 pm parity %s n=%u", mnames[m], desc.n);
            memcpy(ob.contents, ref_f, bytes);
            CHECK(bm_gpu_crypto_ntt_u32(ctxs[m], &desc, (__bridge void *)ob, (__bridge void *)ob,
                                        b, BM_CRYPTO_NTT_INVERSE, NULL, NULL) == BM_OK,
                  "u32 inv %s n=%u", mnames[m], desc.n);
            CHECK(memcmp(ob.contents, ref_i, bytes) == 0, "u32 inv parity %s n=%u q=%u",
                  mnames[m], desc.n, desc.q);
        }
        free(ref_f); free(ref_pm); free(ref_i);
    }

    bm_gpu_crypto_free(c_cpu);
    bm_gpu_crypto_free(c_gpu);
    bm_gpu_crypto_free(c_het);
    bm_gpu_crypto_free(c_auto);
}

static void test_hw_extreme_hetero_and_shape_reuse(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    bm_gpu_crypto *het = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_crypto_create((__bridge void *)dev, (__bridge void *)q, BM_CRYPTO_HETERO, &het, msg, sizeof msg) == BM_OK, "create het: %s", msg);
    if (!het) return;

    const float splits[2] = {0.01f, 0.99f};
    const size_t n = 65537u;
    id<MTLBuffer> in_b = make_shared(dev, n);
    id<MTLBuffer> ct_b = make_shared(dev, n);
    id<MTLBuffer> pt_b = make_shared(dev, n);
    id<MTLBuffer> aad_b = make_shared(dev, 37u);
    uint8_t *ref_ct = (uint8_t *)malloc(n);
    uint8_t key[32], iv[16], ref_tag[16], got_tag[16];
    fill_bytes(key, 32u, 0xE10001ull);
    fill_bytes(iv, 16u, 0xE10002ull);
    fill_bytes((uint8_t *)in_b.contents, n, 0xE10003ull);
    fill_bytes((uint8_t *)aad_b.contents, 37u, 0xE10004ull);

    for (int si = 0; si < 2; si++) {
        CHECK(bm_gpu_crypto_set_split(het, splits[si]) == BM_OK, "set_split %.2f", splits[si]);
        // AES-GCM
        bm_cpu_crypto_aes256_gcm_enc(key, iv, (const uint8_t *)aad_b.contents, 37u,
                                     (const uint8_t *)in_b.contents, ref_ct, n, ref_tag, NULL);
        CHECK(bm_gpu_crypto_aes256_gcm_enc(het, key, iv, (__bridge void *)aad_b, 37u,
                                           (__bridge void *)in_b, (__bridge void *)ct_b,
                                           n, got_tag, NULL, NULL) == BM_OK, "het gcm %.2f", splits[si]);
        CHECK(memcmp(ct_b.contents, ref_ct, n) == 0 && memcmp(got_tag, ref_tag, 16u) == 0,
              "het gcm split %.2f mismatch", splits[si]);
        CHECK(bm_gpu_crypto_aes256_gcm_dec(het, key, iv, (__bridge void *)aad_b, 37u,
                                           (__bridge void *)ct_b, (__bridge void *)pt_b,
                                           n, got_tag, NULL, NULL) == BM_OK, "het gcm dec %.2f", splits[si]);
        CHECK(memcmp(pt_b.contents, in_b.contents, n) == 0, "het gcm dec %.2f match", splits[si]);

        // ChaCha20-Poly1305
        bm_cpu_crypto_chacha20_poly1305_enc(key, iv, (const uint8_t *)aad_b.contents, 37u,
                                            (const uint8_t *)in_b.contents, ref_ct, n, ref_tag, NULL);
        CHECK(bm_gpu_crypto_chacha20_poly1305_enc(het, key, iv, (__bridge void *)aad_b, 37u,
                                                  (__bridge void *)in_b, (__bridge void *)ct_b,
                                                  n, got_tag, NULL, NULL) == BM_OK, "het cc %.2f", splits[si]);
        CHECK(memcmp(ct_b.contents, ref_ct, n) == 0 && memcmp(got_tag, ref_tag, 16u) == 0,
              "het cc split %.2f mismatch", splits[si]);
        CHECK(bm_gpu_crypto_chacha20_poly1305_dec(het, key, iv, (__bridge void *)aad_b, 37u,
                                                  (__bridge void *)ct_b, (__bridge void *)pt_b,
                                                  n, got_tag, NULL, NULL) == BM_OK, "het cc dec %.2f", splits[si]);
        CHECK(memcmp(pt_b.contents, in_b.contents, n) == 0, "het cc dec %.2f match", splits[si]);

        // Merkle 4096 leaves WITH nodes_out (verifies 4-subtree cacheline guard gap!)
        const uint64_t nl = 4096ull;
        const uint64_t nn = bm_crypto_merkle_node_count(nl);
        id<MTLBuffer> lb = make_shared(dev, (size_t)(nl * 64ull));
        id<MTLBuffer> nb = make_shared(dev, (size_t)(nn * 32ull));
        uint8_t *rn = (uint8_t *)malloc((size_t)(nn * 32ull));
        uint8_t rr[32], gr[32];
        fill_bytes((uint8_t *)lb.contents, (size_t)(nl * 64ull), 0xE13E00ull + (uint64_t)si);
        bm_cpu_crypto_merkle_sha256((const uint8_t *)lb.contents, nl, 64u, rr, rn, NULL);
        CHECK(bm_gpu_crypto_merkle_sha256(het, (__bridge void *)lb, nl, 64u, gr,
                                          (__bridge void *)nb, NULL, NULL) == BM_OK,
              "het merkle %.2f", splits[si]);
        CHECK(memcmp(gr, rr, 32u) == 0 && memcmp(nb.contents, rn, (size_t)(nn * 32ull)) == 0,
              "het merkle split %.2f mismatch", splits[si]);
        free(rn);

        // Odd-batch Kyber & U32 NTT
        bm_crypto_ntt_u32_desc desc;
        make_u32_desc(1024u, 998244353u, &desc);
        const uint64_t nb_u = 129ull;
        id<MTLBuffer> ua = make_shared(dev, (size_t)(nb_u * 1024ull * 4ull));
        id<MTLBuffer> uo = make_shared(dev, (size_t)(nb_u * 1024ull * 4ull));
        uint32_t *ur = (uint32_t *)malloc((size_t)(nb_u * 1024ull * 4ull));
        uint64_t ust = 0xE19770ull + (uint64_t)si;
        for (uint64_t i = 0ull; i < nb_u * 1024ull; i++) ((uint32_t *)ua.contents)[i] = (uint32_t)(splitmix64(&ust) % desc.q);
        bm_cpu_crypto_ntt_u32(&desc, (const uint32_t *)ua.contents, ur, nb_u, BM_CRYPTO_NTT_FORWARD, NULL);
        CHECK(bm_gpu_crypto_ntt_u32(het, &desc, (__bridge void *)ua, (__bridge void *)uo,
                                    nb_u, BM_CRYPTO_NTT_FORWARD, NULL, NULL) == BM_OK,
              "het u32 %.2f", splits[si]);
        CHECK(memcmp(uo.contents, ur, (size_t)(nb_u * 1024ull * 4ull)) == 0,
              "het u32 split %.2f mismatch", splits[si]);
        free(ur);
    }

    // Shape-key reuse test (8 calls shape A -> 8 calls shape B -> 4 calls shape A)
    // Exercises cal_wait AND steady-state shared-event spin-wait on shared handle!
    CHECK(bm_gpu_crypto_set_split(het, 0.0f) == BM_OK, "reset adaptive split");
    const size_t shapeA = 32768u, shapeB = 65537u;
    uint8_t *refA = (uint8_t *)malloc(shapeA);
    uint8_t *refB = (uint8_t *)malloc(shapeB);
    uint8_t tagA[16], tagB[16];
    bm_cpu_crypto_chacha20_poly1305_enc(key, iv, NULL, 0u, (const uint8_t *)in_b.contents, refA, shapeA, tagA, NULL);
    bm_cpu_crypto_chacha20_poly1305_enc(key, iv, NULL, 0u, (const uint8_t *)in_b.contents, refB, shapeB, tagB, NULL);
    for (int it = 0; it < 20; it++) {
        const int useB = (it >= 8 && it < 16);
        const size_t sz = useB ? shapeB : shapeA;
        CHECK(bm_gpu_crypto_chacha20_poly1305_enc(het, key, iv, NULL, 0u,
                                                  (__bridge void *)in_b, (__bridge void *)ct_b,
                                                  sz, got_tag, NULL, NULL) == BM_OK,
              "shape reuse it=%d", it);
        CHECK(memcmp(ct_b.contents, useB ? refB : refA, sz) == 0 &&
              memcmp(got_tag, useB ? tagB : tagA, 16u) == 0,
              "shape reuse mismatch it=%d", it);
    }
    free(refA); free(refB); free(ref_ct);
    bm_gpu_crypto_free(het);
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q)
{
    bm_gpu_crypto *gpu = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_crypto_create((__bridge void *)dev, (__bridge void *)q, BM_CRYPTO_GPU, &gpu, msg, sizeof msg) == BM_OK, "create gpu: %s", msg);
    if (!gpu) return;

    uint8_t key[32], iv16[16], nonce[12];
    fill_bytes(key, 32u, 0xCA0001ull);
    fill_bytes(iv16, 16u, 0xCA0002ull);
    fill_bytes(nonce, 12u, 0xCA0003ull);

    // Prepare canary-padded buffers for ALL 12 public _encode APIs + 1 forged-tag dec!
    const size_t pad = 37u; // intentionally odd byte offset!
    const size_t n_sym = 4113u;
    const size_t aad_len = 29u;
    id<MTLBuffer> aad_b = make_shared(dev, pad + aad_len + pad);
    id<MTLBuffer> in_b = make_shared(dev, pad + n_sym + pad);
    id<MTLBuffer> aes_ctr_out = make_shared(dev, pad + n_sym + pad);
    id<MTLBuffer> gcm_ct = make_shared(dev, pad + n_sym + pad);
    id<MTLBuffer> gcm_tag = make_shared(dev, pad + 16u + pad);
    id<MTLBuffer> gcm_pt = make_shared(dev, pad + n_sym + pad);
    id<MTLBuffer> gcm_val = make_shared(dev, 40u + 4u + 40u); // 4B aligned
    id<MTLBuffer> gcm_bad_tag = make_shared(dev, pad + 16u + pad);
    id<MTLBuffer> gcm_bad_pt = make_shared(dev, pad + n_sym + pad);
    id<MTLBuffer> gcm_bad_val = make_shared(dev, 40u + 4u + 40u);
    id<MTLBuffer> cc_out = make_shared(dev, pad + n_sym + pad);
    id<MTLBuffer> ccp_ct = make_shared(dev, pad + n_sym + pad);
    id<MTLBuffer> ccp_tag = make_shared(dev, pad + 16u + pad);
    id<MTLBuffer> ccp_pt = make_shared(dev, pad + n_sym + pad);
    id<MTLBuffer> ccp_val = make_shared(dev, 40u + 4u + 40u);

    const uint64_t sha_b = 19ull; const size_t sha_ml = 73u;
    id<MTLBuffer> sha_in = make_shared(dev, pad + (size_t)sha_b * sha_ml + pad);
    id<MTLBuffer> sha_out = make_shared(dev, pad + (size_t)sha_b * 32u + pad);

    const uint64_t mk_nl = 256ull; const size_t mk_lb = 53u;
    const uint64_t mk_nn = bm_crypto_merkle_node_count(mk_nl);
    id<MTLBuffer> mk_in = make_shared(dev, pad + (size_t)mk_nl * mk_lb + pad);
    id<MTLBuffer> mk_root = make_shared(dev, pad + 32u + pad);
    id<MTLBuffer> mk_nodes = make_shared(dev, pad + (size_t)mk_nn * 32u + pad);

    const size_t k_off = 34u; // 2B aligned, non-4B aligned!
    const uint64_t k_b = 5ull; const size_t k_bytes = (size_t)k_b * 512u;
    id<MTLBuffer> k_a = make_shared(dev, k_off + k_bytes + k_off);
    id<MTLBuffer> k_b_buf = make_shared(dev, k_off + k_bytes + k_off);
    id<MTLBuffer> k_ah = make_shared(dev, k_off + k_bytes + k_off);
    id<MTLBuffer> k_bh = make_shared(dev, k_off + k_bytes + k_off);
    id<MTLBuffer> k_ch = make_shared(dev, k_off + k_bytes + k_off);
    id<MTLBuffer> k_c = make_shared(dev, k_off + k_bytes + k_off);

    bm_crypto_ntt_u32_desc udesc;
    make_u32_desc(1024u, 998244353u, &udesc);
    const size_t u_off = 36u; // 4B aligned
    const uint64_t u_b = 3ull; const size_t u_bytes = (size_t)u_b * 1024u * 4u;
    id<MTLBuffer> u_a = make_shared(dev, u_off + u_bytes + u_off);
    id<MTLBuffer> u_b_buf = make_shared(dev, u_off + u_bytes + u_off);
    id<MTLBuffer> u_ah = make_shared(dev, u_off + u_bytes + u_off);
    id<MTLBuffer> u_bh = make_shared(dev, u_off + u_bytes + u_off);
    id<MTLBuffer> u_ch = make_shared(dev, u_off + u_bytes + u_off);
    id<MTLBuffer> u_c = make_shared(dev, u_off + u_bytes + u_off);

    // Poison ALL buffers with 0xA5, then fill input slices
    id<MTLBuffer> all_bufs[] = {
        aad_b, in_b, aes_ctr_out, gcm_ct, gcm_tag, gcm_pt, gcm_val,
        gcm_bad_tag, gcm_bad_pt, gcm_bad_val, cc_out, ccp_ct, ccp_tag, ccp_pt,
        ccp_val, sha_in, sha_out, mk_in, mk_root, mk_nodes,
        k_a, k_b_buf, k_ah, k_bh, k_ch, k_c, u_a, u_b_buf, u_ah, u_bh, u_ch, u_c
    };
    for (size_t i = 0u; i < sizeof(all_bufs) / sizeof(all_bufs[0]); i++) {
        memset(all_bufs[i].contents, 0xA5, all_bufs[i].length);
    }
    fill_bytes((uint8_t *)aad_b.contents + pad, aad_len, 0xCA1001ull);
    fill_bytes((uint8_t *)in_b.contents + pad, n_sym, 0xCA1002ull);
    fill_bytes((uint8_t *)sha_in.contents + pad, (size_t)sha_b * sha_ml, 0xCA1003ull);
    fill_bytes((uint8_t *)mk_in.contents + pad, (size_t)mk_nl * mk_lb, 0xCA1004ull);
    fill_bytes((uint8_t *)gcm_bad_tag.contents + pad, 16u, 0xBAD7A6ull);
    uint64_t nst = 0xCA1005ull;
    int16_t *kap = (int16_t *)((uint8_t *)k_a.contents + k_off);
    int16_t *kbp = (int16_t *)((uint8_t *)k_b_buf.contents + k_off);
    for (uint64_t i = 0ull; i < k_b * 256ull; i++) {
        kap[i] = (int16_t)(splitmix64(&nst) % 3329u);
        kbp[i] = (int16_t)(splitmix64(&nst) % 3329u);
    }
    uint32_t *uap = (uint32_t *)((uint8_t *)u_a.contents + u_off);
    uint32_t *ubp = (uint32_t *)((uint8_t *)u_b_buf.contents + u_off);
    for (uint64_t i = 0ull; i < u_b * 1024ull; i++) {
        uap[i] = (uint32_t)(splitmix64(&nst) % udesc.q);
        ubp[i] = (uint32_t)(splitmix64(&nst) % udesc.q);
    }

    // Chain ALL 12 public _encode APIs (+ forged GCM dec) inside ONE MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    void *cbp = (__bridge void *)cb;
    CHECK(bm_gpu_crypto_aes256_ctr_encode(gpu, cbp, key, iv16, (__bridge void *)in_b, pad,
                                          (__bridge void *)aes_ctr_out, pad, n_sym) == BM_OK, "enc aes_ctr");
    CHECK(bm_gpu_crypto_aes256_gcm_enc_encode(gpu, cbp, key, nonce, (__bridge void *)aad_b, pad, aad_len,
                                              (__bridge void *)in_b, pad, (__bridge void *)gcm_ct, pad, n_sym,
                                              (__bridge void *)gcm_tag, pad) == BM_OK, "enc gcm_enc");
    CHECK(bm_gpu_crypto_aes256_gcm_dec_encode(gpu, cbp, key, nonce, (__bridge void *)aad_b, pad, aad_len,
                                              (__bridge void *)gcm_ct, pad, (__bridge void *)gcm_pt, pad, n_sym,
                                              (__bridge void *)gcm_tag, pad, (__bridge void *)gcm_val, 40u) == BM_OK, "enc gcm_dec");
    CHECK(bm_gpu_crypto_aes256_gcm_dec_encode(gpu, cbp, key, nonce, (__bridge void *)aad_b, pad, aad_len,
                                              (__bridge void *)gcm_ct, pad, (__bridge void *)gcm_bad_pt, pad, n_sym,
                                              (__bridge void *)gcm_bad_tag, pad, (__bridge void *)gcm_bad_val, 40u) == BM_OK, "enc gcm_dec forged");
    CHECK(bm_gpu_crypto_chacha20_encode(gpu, cbp, key, nonce, 3u, (__bridge void *)in_b, pad,
                                        (__bridge void *)cc_out, pad, n_sym) == BM_OK, "enc chacha");
    CHECK(bm_gpu_crypto_chacha20_poly1305_enc_encode(gpu, cbp, key, nonce, (__bridge void *)aad_b, pad, aad_len,
                                                     (__bridge void *)in_b, pad, (__bridge void *)ccp_ct, pad, n_sym,
                                                     (__bridge void *)ccp_tag, pad) == BM_OK, "enc ccp_enc");
    CHECK(bm_gpu_crypto_chacha20_poly1305_dec_encode(gpu, cbp, key, nonce, (__bridge void *)aad_b, pad, aad_len,
                                                     (__bridge void *)ccp_ct, pad, (__bridge void *)ccp_pt, pad, n_sym,
                                                     (__bridge void *)ccp_tag, pad, (__bridge void *)ccp_val, 40u) == BM_OK, "enc ccp_dec");
    CHECK(bm_gpu_crypto_sha256_batch_encode(gpu, cbp, (__bridge void *)sha_in, pad, sha_b, sha_ml,
                                            (__bridge void *)sha_out, pad) == BM_OK, "enc sha_batch");
    CHECK(bm_gpu_crypto_merkle_sha256_encode(gpu, cbp, (__bridge void *)mk_in, pad, mk_nl, mk_lb,
                                             (__bridge void *)mk_root, pad, (__bridge void *)mk_nodes, pad) == BM_OK, "enc merkle");
    CHECK(bm_gpu_crypto_ntt_kyber_encode(gpu, cbp, (__bridge void *)k_a, k_off, (__bridge void *)k_ah, k_off,
                                         k_b, BM_CRYPTO_NTT_FORWARD) == BM_OK, "enc k_fwd_a");
    CHECK(bm_gpu_crypto_ntt_kyber_encode(gpu, cbp, (__bridge void *)k_b_buf, k_off, (__bridge void *)k_bh, k_off,
                                         k_b, BM_CRYPTO_NTT_FORWARD) == BM_OK, "enc k_fwd_b");
    CHECK(bm_gpu_crypto_ntt_kyber_basemul_encode(gpu, cbp, (__bridge void *)k_ah, k_off, (__bridge void *)k_bh, k_off,
                                                 (__bridge void *)k_ch, k_off, k_b) == BM_OK, "enc k_bm");
    CHECK(bm_gpu_crypto_ntt_kyber_encode(gpu, cbp, (__bridge void *)k_ch, k_off, (__bridge void *)k_c, k_off,
                                         k_b, BM_CRYPTO_NTT_INVERSE) == BM_OK, "enc k_inv");
    CHECK(bm_gpu_crypto_ntt_u32_encode(gpu, cbp, &udesc, (__bridge void *)u_a, u_off, (__bridge void *)u_ah, u_off,
                                       u_b, BM_CRYPTO_NTT_FORWARD) == BM_OK, "enc u_fwd_a");
    CHECK(bm_gpu_crypto_ntt_u32_encode(gpu, cbp, &udesc, (__bridge void *)u_b_buf, u_off, (__bridge void *)u_bh, u_off,
                                       u_b, BM_CRYPTO_NTT_FORWARD) == BM_OK, "enc u_fwd_b");
    CHECK(bm_gpu_crypto_ntt_u32_pointmul_encode(gpu, cbp, &udesc, (__bridge void *)u_ah, u_off, (__bridge void *)u_bh, u_off,
                                                (__bridge void *)u_ch, u_off, u_b) == BM_OK, "enc u_pm");
    CHECK(bm_gpu_crypto_ntt_u32_encode(gpu, cbp, &udesc, (__bridge void *)u_ch, u_off, (__bridge void *)u_c, u_off,
                                       u_b, BM_CRYPTO_NTT_INVERSE) == BM_OK, "enc u_inv");

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB encode completed");

    // Verify 0xA5 canaries immediately before off AND at off + documented_bytes on EVERY output!
    check_canaries((const uint8_t *)aes_ctr_out.contents, aes_ctr_out.length, pad, n_sym, "aes_ctr_out");
    check_canaries((const uint8_t *)gcm_ct.contents, gcm_ct.length, pad, n_sym, "gcm_ct");
    check_canaries((const uint8_t *)gcm_tag.contents, gcm_tag.length, pad, 16u, "gcm_tag");
    check_canaries((const uint8_t *)gcm_pt.contents, gcm_pt.length, pad, n_sym, "gcm_pt");
    check_canaries((const uint8_t *)gcm_val.contents, gcm_val.length, 40u, 4u, "gcm_val");
    check_canaries((const uint8_t *)gcm_bad_val.contents, gcm_bad_val.length, 40u, 4u, "gcm_bad_val");
    check_canaries((const uint8_t *)gcm_bad_pt.contents, gcm_bad_pt.length, 0u, 0u, "gcm_bad_pt untouched");
    check_canaries((const uint8_t *)cc_out.contents, cc_out.length, pad, n_sym, "cc_out");
    check_canaries((const uint8_t *)ccp_ct.contents, ccp_ct.length, pad, n_sym, "ccp_ct");
    check_canaries((const uint8_t *)ccp_tag.contents, ccp_tag.length, pad, 16u, "ccp_tag");
    check_canaries((const uint8_t *)ccp_pt.contents, ccp_pt.length, pad, n_sym, "ccp_pt");
    check_canaries((const uint8_t *)ccp_val.contents, ccp_val.length, 40u, 4u, "ccp_val");
    check_canaries((const uint8_t *)sha_out.contents, sha_out.length, pad, (size_t)sha_b * 32u, "sha_out");
    check_canaries((const uint8_t *)mk_root.contents, mk_root.length, pad, 32u, "mk_root");
    check_canaries((const uint8_t *)mk_nodes.contents, mk_nodes.length, pad, (size_t)mk_nn * 32u, "mk_nodes");
    check_canaries((const uint8_t *)k_ah.contents, k_ah.length, k_off, k_bytes, "k_ah");
    check_canaries((const uint8_t *)k_ch.contents, k_ch.length, k_off, k_bytes, "k_ch");
    check_canaries((const uint8_t *)k_c.contents, k_c.length, k_off, k_bytes, "k_c");
    check_canaries((const uint8_t *)u_ah.contents, u_ah.length, u_off, u_bytes, "u_ah");
    check_canaries((const uint8_t *)u_ch.contents, u_ch.length, u_off, u_bytes, "u_ch");
    check_canaries((const uint8_t *)u_c.contents, u_c.length, u_off, u_bytes, "u_c");

    // Verify exact values of all chained results!
    uint32_t v_ok1 = 0u, v_bad = 99u, v_ok2 = 0u;
    memcpy(&v_ok1, (const uint8_t *)gcm_val.contents + 40u, 4u);
    memcpy(&v_bad, (const uint8_t *)gcm_bad_val.contents + 40u, 4u);
    memcpy(&v_ok2, (const uint8_t *)ccp_val.contents + 40u, 4u);
    CHECK(v_ok1 == 1u && v_bad == 0u && v_ok2 == 1u, "encode valid flags: %u %u %u", v_ok1, v_bad, v_ok2);
    CHECK(memcmp((const uint8_t *)gcm_pt.contents + pad, (const uint8_t *)in_b.contents + pad, n_sym) == 0, "chained gcm pt");
    CHECK(memcmp((const uint8_t *)ccp_pt.contents + pad, (const uint8_t *)in_b.contents + pad, n_sym) == 0, "chained ccp pt");

    uint8_t *ref = (uint8_t *)malloc(n_sym);
    bm_cpu_crypto_aes256_ctr(key, iv16, (const uint8_t *)in_b.contents + pad, ref, n_sym, NULL);
    CHECK(memcmp((const uint8_t *)aes_ctr_out.contents + pad, ref, n_sym) == 0, "chained aes_ctr");
    bm_cpu_crypto_chacha20(key, nonce, 3u, (const uint8_t *)in_b.contents + pad, ref, n_sym, NULL);
    CHECK(memcmp((const uint8_t *)cc_out.contents + pad, ref, n_sym) == 0, "chained chacha20");
    free(ref);

    uint8_t *sha_ref = (uint8_t *)malloc((size_t)sha_b * 32u);
    bm_cpu_crypto_sha256_batch((const uint8_t *)sha_in.contents + pad, sha_b, sha_ml, sha_ref, NULL);
    CHECK(memcmp((const uint8_t *)sha_out.contents + pad, sha_ref, (size_t)sha_b * 32u) == 0, "chained sha_batch");
    free(sha_ref);

    uint8_t mk_rr[32];
    uint8_t *mk_rn = (uint8_t *)malloc((size_t)mk_nn * 32u);
    bm_cpu_crypto_merkle_sha256((const uint8_t *)mk_in.contents + pad, mk_nl, mk_lb, mk_rr, mk_rn, NULL);
    CHECK(memcmp((const uint8_t *)mk_root.contents + pad, mk_rr, 32u) == 0 &&
          memcmp((const uint8_t *)mk_nodes.contents + pad, mk_rn, (size_t)mk_nn * 32u) == 0, "chained merkle");
    free(mk_rn);

    int16_t kref[256];
    ref_schoolbook_kyber(kap, kbp, kref);
    CHECK(memcmp((const uint8_t *)k_c.contents + k_off, kref, 512u) == 0, "chained kyber schoolbook");
    uint32_t uref[1024];
    ref_schoolbook_u32(uap, ubp, uref, 1024u, udesc.q);
    CHECK(memcmp((const uint8_t *)u_c.contents + u_off, uref, 4096u) == 0, "chained u32 schoolbook");

    bm_gpu_crypto_free(gpu);
}

static void test_hw_private_buffer_matrix(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_gpu_crypto *c_cpu = NULL, *c_gpu = NULL, *c_het = NULL, *c_auto = NULL;
    char msg[256] = {0};
    bm_gpu_crypto_create((__bridge void *)dev, (__bridge void *)q, BM_CRYPTO_CPU, &c_cpu, msg, sizeof msg);
    bm_gpu_crypto_create((__bridge void *)dev, (__bridge void *)q, BM_CRYPTO_GPU, &c_gpu, msg, sizeof msg);
    bm_gpu_crypto_create((__bridge void *)dev, (__bridge void *)q, BM_CRYPTO_HETERO, &c_het, msg, sizeof msg);
    bm_gpu_crypto_create((__bridge void *)dev, (__bridge void *)q, BM_CRYPTO_AUTO, &c_auto, msg, sizeof msg);
    if (!c_cpu || !c_gpu || !c_het || !c_auto) { CHECK(0, "priv create"); return; }

    uint8_t key[32], iv[16], aad[32], pt[4096], ct_g[4096], tag_g[16], ct_c[4096], tag_c[16];
    fill_bytes(key, 32u, 0x981001ull);
    fill_bytes(iv, 16u, 0x981002ull);
    fill_bytes(aad, 32u, 0x981003ull);
    fill_bytes(pt, sizeof pt, 0x981004ull);
    bm_cpu_crypto_aes256_gcm_enc(key, iv, aad, 32u, pt, ct_g, sizeof pt, tag_g, NULL);
    bm_cpu_crypto_chacha20_poly1305_enc(key, iv, aad, 32u, pt, ct_c, sizeof pt, tag_c, NULL);

    id<MTLBuffer> sh_pt = make_shared(dev, sizeof pt); memcpy(sh_pt.contents, pt, sizeof pt);
    id<MTLBuffer> sh_out = make_shared(dev, sizeof pt);
    id<MTLBuffer> sh_aad = make_shared(dev, 32u); memcpy(sh_aad.contents, aad, 32u);
    id<MTLBuffer> sh_ctg = make_shared(dev, sizeof pt); memcpy(sh_ctg.contents, ct_g, sizeof pt);
    id<MTLBuffer> sh_ctc = make_shared(dev, sizeof pt); memcpy(sh_ctc.contents, ct_c, sizeof pt);

    id<MTLBuffer> pr_pt = make_private_copy(dev, q, pt, sizeof pt);
    id<MTLBuffer> pr_out = make_private_copy(dev, q, NULL, sizeof pt);
    id<MTLBuffer> pr_aad = make_private_copy(dev, q, aad, 32u);
    id<MTLBuffer> pr_ctg = make_private_copy(dev, q, ct_g, sizeof pt);
    id<MTLBuffer> pr_ctc = make_private_copy(dev, q, ct_c, sizeof pt);

    uint8_t verify[4096], got_tag[16];
    // 1. AES-256-CTR (2 slots: in, out)
    for (int slot = 0; slot < 2; slot++) {
        id<MTLBuffer> b0 = (slot == 0) ? pr_pt : sh_pt;
        id<MTLBuffer> b1 = (slot == 1) ? pr_out : sh_out;
        CHECK(bm_gpu_crypto_aes256_ctr(c_cpu, key, iv, (__bridge void *)b0, (__bridge void *)b1, sizeof pt, NULL, NULL) == BM_ERR_ARG, "priv ctr cpu s=%d", slot);
        CHECK(bm_gpu_crypto_aes256_ctr(c_het, key, iv, (__bridge void *)b0, (__bridge void *)b1, sizeof pt, NULL, NULL) == BM_ERR_ARG, "priv ctr het s=%d", slot);
        CHECK(bm_gpu_crypto_aes256_ctr(c_gpu, key, iv, (__bridge void *)b0, (__bridge void *)b1, sizeof pt, NULL, NULL) == BM_OK, "priv ctr gpu s=%d", slot);
        CHECK(bm_gpu_crypto_aes256_ctr(c_auto, key, iv, (__bridge void *)b0, (__bridge void *)b1, sizeof pt, NULL, NULL) == BM_OK, "priv ctr auto s=%d", slot);
    }
    // 2. AES-256-GCM enc (3 slots: aad, pt, ct) & dec (3 slots: aad, ct, pt)
    for (int slot = 0; slot < 3; slot++) {
        id<MTLBuffer> ba = (slot == 0) ? pr_aad : sh_aad;
        id<MTLBuffer> bp = (slot == 1) ? pr_pt : sh_pt;
        id<MTLBuffer> bc = (slot == 2) ? pr_out : sh_out;
        CHECK(bm_gpu_crypto_aes256_gcm_enc(c_cpu, key, iv, (__bridge void *)ba, 32u, (__bridge void *)bp, (__bridge void *)bc, sizeof pt, got_tag, NULL, NULL) == BM_ERR_ARG, "priv gcm_e cpu s=%d", slot);
        CHECK(bm_gpu_crypto_aes256_gcm_enc(c_het, key, iv, (__bridge void *)ba, 32u, (__bridge void *)bp, (__bridge void *)bc, sizeof pt, got_tag, NULL, NULL) == BM_ERR_ARG, "priv gcm_e het s=%d", slot);
        CHECK(bm_gpu_crypto_aes256_gcm_enc(c_gpu, key, iv, (__bridge void *)ba, 32u, (__bridge void *)bp, (__bridge void *)bc, sizeof pt, got_tag, NULL, NULL) == BM_OK && memcmp(got_tag, tag_g, 16u) == 0, "priv gcm_e gpu s=%d", slot);
        CHECK(bm_gpu_crypto_aes256_gcm_enc(c_auto, key, iv, (__bridge void *)ba, 32u, (__bridge void *)bp, (__bridge void *)bc, sizeof pt, got_tag, NULL, NULL) == BM_OK && memcmp(got_tag, tag_g, 16u) == 0, "priv gcm_e auto s=%d", slot);

        id<MTLBuffer> dc = (slot == 1) ? pr_ctg : sh_ctg;
        id<MTLBuffer> dp = (slot == 2) ? pr_out : sh_out;
        CHECK(bm_gpu_crypto_aes256_gcm_dec(c_cpu, key, iv, (__bridge void *)ba, 32u, (__bridge void *)dc, (__bridge void *)dp, sizeof pt, tag_g, NULL, NULL) == BM_ERR_ARG, "priv gcm_d cpu s=%d", slot);
        CHECK(bm_gpu_crypto_aes256_gcm_dec(c_het, key, iv, (__bridge void *)ba, 32u, (__bridge void *)dc, (__bridge void *)dp, sizeof pt, tag_g, NULL, NULL) == BM_ERR_ARG, "priv gcm_d het s=%d", slot);
        CHECK(bm_gpu_crypto_aes256_gcm_dec(c_gpu, key, iv, (__bridge void *)ba, 32u, (__bridge void *)dc, (__bridge void *)dp, sizeof pt, tag_g, NULL, NULL) == BM_OK, "priv gcm_d gpu s=%d", slot);
        CHECK(bm_gpu_crypto_aes256_gcm_dec(c_auto, key, iv, (__bridge void *)ba, 32u, (__bridge void *)dc, (__bridge void *)dp, sizeof pt, tag_g, NULL, NULL) == BM_OK, "priv gcm_d auto s=%d", slot);
        if (slot == 2) {
            read_private(dev, q, pr_out, 0u, verify, sizeof pt);
            CHECK(memcmp(verify, pt, sizeof pt) == 0, "priv gcm_d blit verify");
        }
    }
    // 3. ChaCha20 (2 slots) & ChaCha20-Poly1305 enc/dec (3 slots each)
    for (int slot = 0; slot < 2; slot++) {
        id<MTLBuffer> b0 = (slot == 0) ? pr_pt : sh_pt;
        id<MTLBuffer> b1 = (slot == 1) ? pr_out : sh_out;
        CHECK(bm_gpu_crypto_chacha20(c_cpu, key, iv, 1u, (__bridge void *)b0, (__bridge void *)b1, sizeof pt, NULL, NULL) == BM_ERR_ARG, "priv cc cpu s=%d", slot);
        CHECK(bm_gpu_crypto_chacha20(c_het, key, iv, 1u, (__bridge void *)b0, (__bridge void *)b1, sizeof pt, NULL, NULL) == BM_ERR_ARG, "priv cc het s=%d", slot);
        CHECK(bm_gpu_crypto_chacha20(c_gpu, key, iv, 1u, (__bridge void *)b0, (__bridge void *)b1, sizeof pt, NULL, NULL) == BM_OK, "priv cc gpu s=%d", slot);
        CHECK(bm_gpu_crypto_chacha20(c_auto, key, iv, 1u, (__bridge void *)b0, (__bridge void *)b1, sizeof pt, NULL, NULL) == BM_OK, "priv cc auto s=%d", slot);
    }
    for (int slot = 0; slot < 3; slot++) {
        id<MTLBuffer> ba = (slot == 0) ? pr_aad : sh_aad;
        id<MTLBuffer> bp = (slot == 1) ? pr_pt : sh_pt;
        id<MTLBuffer> bc = (slot == 2) ? pr_out : sh_out;
        CHECK(bm_gpu_crypto_chacha20_poly1305_enc(c_cpu, key, iv, (__bridge void *)ba, 32u, (__bridge void *)bp, (__bridge void *)bc, sizeof pt, got_tag, NULL, NULL) == BM_ERR_ARG, "priv ccp_e cpu s=%d", slot);
        CHECK(bm_gpu_crypto_chacha20_poly1305_enc(c_het, key, iv, (__bridge void *)ba, 32u, (__bridge void *)bp, (__bridge void *)bc, sizeof pt, got_tag, NULL, NULL) == BM_ERR_ARG, "priv ccp_e het s=%d", slot);
        CHECK(bm_gpu_crypto_chacha20_poly1305_enc(c_gpu, key, iv, (__bridge void *)ba, 32u, (__bridge void *)bp, (__bridge void *)bc, sizeof pt, got_tag, NULL, NULL) == BM_OK && memcmp(got_tag, tag_c, 16u) == 0, "priv ccp_e gpu s=%d", slot);
        CHECK(bm_gpu_crypto_chacha20_poly1305_enc(c_auto, key, iv, (__bridge void *)ba, 32u, (__bridge void *)bp, (__bridge void *)bc, sizeof pt, got_tag, NULL, NULL) == BM_OK && memcmp(got_tag, tag_c, 16u) == 0, "priv ccp_e auto s=%d", slot);

        id<MTLBuffer> dc = (slot == 1) ? pr_ctc : sh_ctc;
        id<MTLBuffer> dp = (slot == 2) ? pr_out : sh_out;
        CHECK(bm_gpu_crypto_chacha20_poly1305_dec(c_cpu, key, iv, (__bridge void *)ba, 32u, (__bridge void *)dc, (__bridge void *)dp, sizeof pt, tag_c, NULL, NULL) == BM_ERR_ARG, "priv ccp_d cpu s=%d", slot);
        CHECK(bm_gpu_crypto_chacha20_poly1305_dec(c_het, key, iv, (__bridge void *)ba, 32u, (__bridge void *)dc, (__bridge void *)dp, sizeof pt, tag_c, NULL, NULL) == BM_ERR_ARG, "priv ccp_d het s=%d", slot);
        CHECK(bm_gpu_crypto_chacha20_poly1305_dec(c_gpu, key, iv, (__bridge void *)ba, 32u, (__bridge void *)dc, (__bridge void *)dp, sizeof pt, tag_c, NULL, NULL) == BM_OK, "priv ccp_d gpu s=%d", slot);
        CHECK(bm_gpu_crypto_chacha20_poly1305_dec(c_auto, key, iv, (__bridge void *)ba, 32u, (__bridge void *)dc, (__bridge void *)dp, sizeof pt, tag_c, NULL, NULL) == BM_OK, "priv ccp_d auto s=%d", slot);
    }
    // 4. SHA-256 batch (2 slots) & Merkle (2 slots: leaves, nodes_out)
    for (int slot = 0; slot < 2; slot++) {
        id<MTLBuffer> b0 = (slot == 0) ? pr_pt : sh_pt;
        id<MTLBuffer> b1 = (slot == 1) ? pr_out : sh_out;
        CHECK(bm_gpu_crypto_sha256_batch(c_cpu, (__bridge void *)b0, 64ull, 64u, (__bridge void *)b1, NULL, NULL) == BM_ERR_ARG, "priv sha cpu s=%d", slot);
        CHECK(bm_gpu_crypto_sha256_batch(c_het, (__bridge void *)b0, 64ull, 64u, (__bridge void *)b1, NULL, NULL) == BM_ERR_ARG, "priv sha het s=%d", slot);
        CHECK(bm_gpu_crypto_sha256_batch(c_gpu, (__bridge void *)b0, 64ull, 64u, (__bridge void *)b1, NULL, NULL) == BM_OK, "priv sha gpu s=%d", slot);
        CHECK(bm_gpu_crypto_sha256_batch(c_auto, (__bridge void *)b0, 64ull, 64u, (__bridge void *)b1, NULL, NULL) == BM_OK, "priv sha auto s=%d", slot);

        uint8_t root_r[32], root_g[32];
        bm_cpu_crypto_merkle_sha256(pt, 64ull, 64u, root_r, NULL, NULL);
        CHECK(bm_gpu_crypto_merkle_sha256(c_cpu, (__bridge void *)b0, 64ull, 64u, root_g, (__bridge void *)b1, NULL, NULL) == BM_ERR_ARG, "priv mk cpu s=%d", slot);
        CHECK(bm_gpu_crypto_merkle_sha256(c_het, (__bridge void *)b0, 64ull, 64u, root_g, (__bridge void *)b1, NULL, NULL) == BM_ERR_ARG, "priv mk het s=%d", slot);
        CHECK(bm_gpu_crypto_merkle_sha256(c_gpu, (__bridge void *)b0, 64ull, 64u, root_g, (__bridge void *)b1, NULL, NULL) == BM_OK && memcmp(root_g, root_r, 32u) == 0, "priv mk gpu s=%d", slot);
        CHECK(bm_gpu_crypto_merkle_sha256(c_auto, (__bridge void *)b0, 64ull, 64u, root_g, (__bridge void *)b1, NULL, NULL) == BM_OK && memcmp(root_g, root_r, 32u) == 0, "priv mk auto s=%d", slot);
    }
    // 5. Kyber NTT (2 slots), Kyber BaseMul (3 slots), U32 NTT (2 slots), U32 PointMul (3 slots)
    bm_crypto_ntt_u32_desc udesc;
    make_u32_desc(256u, 998244353u, &udesc);
    for (int slot = 0; slot < 2; slot++) {
        id<MTLBuffer> b0 = (slot == 0) ? pr_pt : sh_pt;
        id<MTLBuffer> b1 = (slot == 1) ? pr_out : sh_out;
        CHECK(bm_gpu_crypto_ntt_kyber(c_cpu, (__bridge void *)b0, (__bridge void *)b1, 4ull, BM_CRYPTO_NTT_FORWARD, NULL, NULL) == BM_ERR_ARG, "priv kyber cpu s=%d", slot);
        CHECK(bm_gpu_crypto_ntt_kyber(c_het, (__bridge void *)b0, (__bridge void *)b1, 4ull, BM_CRYPTO_NTT_FORWARD, NULL, NULL) == BM_ERR_ARG, "priv kyber het s=%d", slot);
        CHECK(bm_gpu_crypto_ntt_kyber(c_gpu, (__bridge void *)b0, (__bridge void *)b1, 4ull, BM_CRYPTO_NTT_FORWARD, NULL, NULL) == BM_OK, "priv kyber gpu s=%d", slot);
        CHECK(bm_gpu_crypto_ntt_kyber(c_auto, (__bridge void *)b0, (__bridge void *)b1, 4ull, BM_CRYPTO_NTT_FORWARD, NULL, NULL) == BM_OK, "priv kyber auto s=%d", slot);

        CHECK(bm_gpu_crypto_ntt_u32(c_cpu, &udesc, (__bridge void *)b0, (__bridge void *)b1, 4ull, BM_CRYPTO_NTT_FORWARD, NULL, NULL) == BM_ERR_ARG, "priv u32 cpu s=%d", slot);
        CHECK(bm_gpu_crypto_ntt_u32(c_het, &udesc, (__bridge void *)b0, (__bridge void *)b1, 4ull, BM_CRYPTO_NTT_FORWARD, NULL, NULL) == BM_ERR_ARG, "priv u32 het s=%d", slot);
        CHECK(bm_gpu_crypto_ntt_u32(c_gpu, &udesc, (__bridge void *)b0, (__bridge void *)b1, 4ull, BM_CRYPTO_NTT_FORWARD, NULL, NULL) == BM_OK, "priv u32 gpu s=%d", slot);
        CHECK(bm_gpu_crypto_ntt_u32(c_auto, &udesc, (__bridge void *)b0, (__bridge void *)b1, 4ull, BM_CRYPTO_NTT_FORWARD, NULL, NULL) == BM_OK, "priv u32 auto s=%d", slot);
    }
    for (int slot = 0; slot < 3; slot++) {
        id<MTLBuffer> b0 = (slot == 0) ? pr_pt : sh_pt;
        id<MTLBuffer> b1 = (slot == 1) ? pr_ctg : sh_ctg;
        id<MTLBuffer> b2 = (slot == 2) ? pr_out : sh_out;
        CHECK(bm_gpu_crypto_ntt_kyber_basemul(c_cpu, (__bridge void *)b0, (__bridge void *)b1, (__bridge void *)b2, 4ull, NULL, NULL) == BM_ERR_ARG, "priv kbm cpu s=%d", slot);
        CHECK(bm_gpu_crypto_ntt_kyber_basemul(c_het, (__bridge void *)b0, (__bridge void *)b1, (__bridge void *)b2, 4ull, NULL, NULL) == BM_ERR_ARG, "priv kbm het s=%d", slot);
        CHECK(bm_gpu_crypto_ntt_kyber_basemul(c_gpu, (__bridge void *)b0, (__bridge void *)b1, (__bridge void *)b2, 4ull, NULL, NULL) == BM_OK, "priv kbm gpu s=%d", slot);
        CHECK(bm_gpu_crypto_ntt_kyber_basemul(c_auto, (__bridge void *)b0, (__bridge void *)b1, (__bridge void *)b2, 4ull, NULL, NULL) == BM_OK, "priv kbm auto s=%d", slot);

        CHECK(bm_gpu_crypto_ntt_u32_pointmul(c_cpu, &udesc, (__bridge void *)b0, (__bridge void *)b1, (__bridge void *)b2, 4ull, NULL, NULL) == BM_ERR_ARG, "priv upm cpu s=%d", slot);
        CHECK(bm_gpu_crypto_ntt_u32_pointmul(c_het, &udesc, (__bridge void *)b0, (__bridge void *)b1, (__bridge void *)b2, 4ull, NULL, NULL) == BM_ERR_ARG, "priv upm het s=%d", slot);
        CHECK(bm_gpu_crypto_ntt_u32_pointmul(c_gpu, &udesc, (__bridge void *)b0, (__bridge void *)b1, (__bridge void *)b2, 4ull, NULL, NULL) == BM_OK, "priv upm gpu s=%d", slot);
        CHECK(bm_gpu_crypto_ntt_u32_pointmul(c_auto, &udesc, (__bridge void *)b0, (__bridge void *)b1, (__bridge void *)b2, 4ull, NULL, NULL) == BM_OK, "priv upm auto s=%d", slot);
    }

    // All-private composable _encode test + blit-back verification
    id<MTLBuffer> pr_tag = make_private_copy(dev, q, NULL, 16u);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_crypto_aes256_gcm_enc_encode(c_gpu, (__bridge void *)cb, key, iv,
                                              (__bridge void *)pr_aad, 0u, 32u,
                                              (__bridge void *)pr_pt, 0u,
                                              (__bridge void *)pr_out, 0u, sizeof pt,
                                              (__bridge void *)pr_tag, 0u) == BM_OK, "all-priv gcm encode");
    [cb commit];
    [cb waitUntilCompleted];
    read_private(dev, q, pr_out, 0u, verify, sizeof pt);
    read_private(dev, q, pr_tag, 0u, got_tag, 16u);
    CHECK(memcmp(verify, ct_g, sizeof pt) == 0 && memcmp(got_tag, tag_g, 16u) == 0,
          "all-priv gcm encode blit match");

    bm_gpu_crypto_free(c_cpu);
    bm_gpu_crypto_free(c_gpu);
    bm_gpu_crypto_free(c_het);
    bm_gpu_crypto_free(c_auto);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> __unsafe_unretained dev;
    id<MTLCommandQueue> __unsafe_unretained q;
    bm_gpu_crypto *gpu;
    bm_gpu_crypto *het;
    int tid;
    int errs;
} hw_tsan_arg;

static void *hw_tsan_worker(void *arg)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)arg;
        const size_t n = 32768u + (size_t)a->tid * 257u;
        id<MTLBuffer> in_b = make_shared(a->dev, n);
        id<MTLBuffer> ct_b = make_shared(a->dev, n);
        id<MTLBuffer> pt_b = make_shared(a->dev, n);
        id<MTLBuffer> tag_b = make_shared(a->dev, 32u);
        uint8_t key[32], iv[12], tag[16];
        fill_bytes(key, 32u, 0x9975A0ull + (uint64_t)a->tid);
        fill_bytes(iv, 12u, 0x9975B0ull + (uint64_t)a->tid);
        fill_bytes((uint8_t *)in_b.contents, n, 0x9975C0ull + (uint64_t)a->tid);

        bm_crypto_ntt_u32_desc udesc;
        make_u32_desc(512u, (a->tid & 1) ? 998244353u : 2013265921u, &udesc);
        id<MTLBuffer> u_in = make_shared(a->dev, 8u * 512u * 4u);
        id<MTLBuffer> u_mid = make_shared(a->dev, 8u * 512u * 4u);
        id<MTLBuffer> u_out = make_shared(a->dev, 8u * 512u * 4u);
        for (uint32_t i = 0u; i < 8u * 512u; i++) {
            ((uint32_t *)u_in.contents)[i] = (i * 17u + (uint32_t)a->tid) % udesc.q;
        }

        for (int it = 0; it < 3; it++) {
            // Concurrent HETERO ChaCha20-Poly1305 enc + dec on shared handle
            if (bm_gpu_crypto_chacha20_poly1305_enc(a->het, key, iv, NULL, 0u,
                                                    (__bridge void *)in_b, (__bridge void *)ct_b,
                                                    n, tag, NULL, NULL) != BM_OK ||
                bm_gpu_crypto_chacha20_poly1305_dec(a->het, key, iv, NULL, 0u,
                                                    (__bridge void *)ct_b, (__bridge void *)pt_b,
                                                    n, tag, NULL, NULL) != BM_OK ||
                memcmp(in_b.contents, pt_b.contents, n) != 0) {
                a->errs++;
            }
            // Concurrent composable _encode on shared GPU handle (per-slot MTLSharedEvent pool!)
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_crypto_aes256_gcm_enc_encode(a->gpu, (__bridge void *)cb, key, iv,
                                                    NULL, 0u, 0u, (__bridge void *)in_b, 0u,
                                                    (__bridge void *)ct_b, 0u, n,
                                                    (__bridge void *)tag_b, 0u) != BM_OK ||
                bm_gpu_crypto_ntt_u32_encode(a->gpu, (__bridge void *)cb, &udesc,
                                             (__bridge void *)u_in, 0u, (__bridge void *)u_mid, 0u,
                                             8ull, BM_CRYPTO_NTT_FORWARD) != BM_OK ||
                bm_gpu_crypto_ntt_u32_encode(a->gpu, (__bridge void *)cb, &udesc,
                                             (__bridge void *)u_mid, 0u, (__bridge void *)u_out, 0u,
                                             8ull, BM_CRYPTO_NTT_INVERSE) != BM_OK) {
                a->errs++;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted ||
                memcmp(u_in.contents, u_out.contents, 8u * 512u * 4u) != 0) {
                a->errs++;
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_crypto *gpu = NULL, *het = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_crypto_create((__bridge void *)dev, (__bridge void *)q, BM_CRYPTO_GPU, &gpu, msg, sizeof msg) == BM_OK, "tsan gpu");
    CHECK(bm_gpu_crypto_create((__bridge void *)dev, (__bridge void *)q, BM_CRYPTO_HETERO, &het, msg, sizeof msg) == BM_OK, "tsan het");
    if (!gpu || !het) return;

    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev; args[i].q = q; args[i].gpu = gpu; args[i].het = het;
        args[i].tid = i; args[i].errs = 0;
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0, "pthread_create hw");
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].errs == 0, "hw tsan worker %d errs=%d", i, args[i].errs);
    }
    bm_gpu_crypto_free(gpu);
    bm_gpu_crypto_free(het);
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
                fprintf(stderr, "failed to create Metal queue\n");
                return 1;
            }
            test_hw_parity_all_modes(dev, q);
            test_hw_extreme_hetero_and_shape_reuse(dev, q);
            test_hw_single_cb_encode_canaries(dev, q);
            test_hw_private_buffer_matrix(dev, q);
            test_hw_tsan_stress(dev, q);
        } else {
            test_validation_and_helpers();
            test_aes256_kats_and_odd();
            test_chacha20_kats_and_odd();
            test_sha256_and_merkle_kats();
            test_ntt_kyber_and_u32();
            test_cpu_tsan_stress();
        }
        if (g_fails != 0) {
            fprintf(stderr, "test_crypto: %d failure(s)\n", g_fails);
            return 1;
        }
        printf("test_crypto%s: PASS\n",
               (argc > 1 && strcmp(argv[1], "hw") == 0) ? " hw" : "");
        return 0;
    }
}
