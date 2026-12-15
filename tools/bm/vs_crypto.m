// SPDX-License-Identifier: Apache-2.0
#import <CommonCrypto/CommonCryptor.h>
#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/crypto.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define CRVS_CPU_THREADS 10u
#define CRVS_TRIAL_SAMPLES 5
#define CRVS_TRIAL_WARM_NS 12000000ull
#define CRVS_MAX_CANDS 4
#define CRVS_NTT_U32_Q 998244353u

typedef enum crvs_kind {
    CRVS_CPU_AES256_GCM = 0,
    CRVS_HETERO_CHACHA20 = 1,
    CRVS_GPU_SHA256_BATCH = 2,
    CRVS_HETERO_MERKLE = 3,
    CRVS_HETERO_NTT_KYBER = 4,
    CRVS_HETERO_NTT_U32 = 5,
} crvs_kind;

typedef enum crvs_cand_id {
    CR_CC_GCM_10C = 0,
    CR_CC_GCM_1T = 1,
    CR_GCD_CCPOLY_10C = 2,
    CR_CPU_CCPOLY_1T = 3,
    CR_CC_SHA_10C = 4,
    CR_CC_SHA_1T = 5,
    CR_CC_MERKLE_10C = 6,
    CR_CC_MERKLE_1T = 7,
    CR_GCD_KYBER_10C = 8,
    CR_CPU_KYBER_1T = 9,
    CR_GCD_NTT32_10C = 10,
    CR_CPU_NTT32_1T = 11,
} crvs_cand_id;

static id<MTLDevice> g_crvs_dev;
static id<MTLCommandQueue> g_crvs_q;

static bm_status crvs_open_metal(char *message, size_t message_size)
{
    if (g_crvs_dev != nil) {
        return BM_OK;
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (q == nil) {
        snprintf(message, message_size, "Metal refused command queue");
        return BM_ERR_METAL;
    }
    g_crvs_dev = dev;
    g_crvs_q = q;
    return BM_OK;
}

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

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static inline uint32_t load_be32_v(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline void store_be32_v(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static inline uint32_t load_le32_v(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4u);
    return v;
}

static inline uint32_t rotl32_v(uint32_t x, uint32_t n)
{
    return (x << n) | (x >> (32u - n));
}

// ---------------------------------------------------------------------------
// Portable Reference Primitives for Baselines (Zero Malloc in Timed Loops!)
// ---------------------------------------------------------------------------

typedef struct ghash_tables {
    uint32_t h[4];
    uint32_t ej0[4];
    uint32_t m0[256][4];
    uint16_t rtab[256];
} ghash_tables;

static void gf128_mul_bit_v(const uint32_t x[4], const uint32_t y[4],
                            uint32_t out[4])
{
    uint32_t z[4] = {0u, 0u, 0u, 0u};
    uint32_t v[4] = {y[0], y[1], y[2], y[3]};
    for (int wi = 0; wi < 4; wi++) {
        uint32_t w = x[wi];
        for (int bi = 0; bi < 32; bi++) {
            if (((w >> (31 - bi)) & 1u) != 0u) {
                z[0] ^= v[0]; z[1] ^= v[1]; z[2] ^= v[2]; z[3] ^= v[3];
            }
            const uint32_t lsb = v[3] & 1u;
            v[3] = (v[3] >> 1) | (v[2] << 31);
            v[2] = (v[2] >> 1) | (v[1] << 31);
            v[1] = (v[1] >> 1) | (v[0] << 31);
            v[0] = (v[0] >> 1) ^ (lsb ? 0xE1000000u : 0u);
        }
    }
    memcpy(out, z, 16u);
}

static void gf128_pow_bit_v(const uint32_t h[4], uint64_t exp, uint32_t out[4])
{
    uint32_t res[4] = {0x80000000u, 0u, 0u, 0u};
    uint32_t base[4] = {h[0], h[1], h[2], h[3]};
    while (exp > 0ull) {
        if ((exp & 1ull) != 0ull) {
            gf128_mul_bit_v(res, base, res);
        }
        exp >>= 1;
        if (exp > 0ull) {
            gf128_mul_bit_v(base, base, base);
        }
    }
    memcpy(out, res, 16u);
}

static void ghash_tables_init(ghash_tables *gt, const uint8_t key[32],
                              const uint8_t iv[12])
{
    uint8_t zero[16] = {0}, h_b[16], j0[16], ej0_b[16];
    size_t moved = 0u;
    (void)CCCrypt(kCCEncrypt, kCCAlgorithmAES, kCCOptionECBMode, key, 32u, NULL,
                  zero, 16u, h_b, 16u, &moved);
    memcpy(j0, iv, 12u);
    j0[12] = 0u; j0[13] = 0u; j0[14] = 0u; j0[15] = 1u;
    (void)CCCrypt(kCCEncrypt, kCCAlgorithmAES, kCCOptionECBMode, key, 32u, NULL,
                  j0, 16u, ej0_b, 16u, &moved);
    for (int i = 0; i < 4; i++) {
        gt->h[i] = load_be32_v(h_b + i * 4);
        gt->ej0[i] = load_be32_v(ej0_b + i * 4);
    }
    for (uint32_t i = 0u; i < 256u; i++) {
        uint16_t z = (uint16_t)i;
        for (int b = 0; b < 8; b++) {
            uint16_t lsb = z & 1u;
            z >>= 1;
            if (lsb) z ^= 0xE100u;
        }
        gt->rtab[i] = z;
    }
    uint32_t basis[8][4];
    memcpy(basis[0], gt->h, 16u);
    for (int b = 1; b < 8; b++) {
        uint32_t w0 = basis[b - 1][0], w1 = basis[b - 1][1];
        uint32_t w2 = basis[b - 1][2], w3 = basis[b - 1][3];
        uint32_t lsb = w3 & 1u;
        basis[b][3] = (w3 >> 1) | (w2 << 31);
        basis[b][2] = (w2 >> 1) | (w1 << 31);
        basis[b][1] = (w1 >> 1) | (w0 << 31);
        basis[b][0] = (w0 >> 1) ^ (lsb ? 0xE1000000u : 0u);
    }
    for (uint32_t x = 0u; x < 256u; x++) {
        uint32_t z0 = 0u, z1 = 0u, z2 = 0u, z3 = 0u;
        for (int b = 0; b < 8; b++) {
            if (((x >> (7 - b)) & 1u) != 0u) {
                z0 ^= basis[b][0]; z1 ^= basis[b][1];
                z2 ^= basis[b][2]; z3 ^= basis[b][3];
            }
        }
        gt->m0[x][0] = z0; gt->m0[x][1] = z1;
        gt->m0[x][2] = z2; gt->m0[x][3] = z3;
    }
}

static inline void ghash_shoup_mul(const ghash_tables *gt, uint32_t x[4])
{
    uint32_t z0 = gt->m0[x[3] & 255u][0], z1 = gt->m0[x[3] & 255u][1];
    uint32_t z2 = gt->m0[x[3] & 255u][2], z3 = gt->m0[x[3] & 255u][3];
#define VSH(bv)                                                                \
    do {                                                                       \
        uint32_t idx = z3 & 255u;                                              \
        z3 = (z3 >> 8) | (z2 << 24);                                           \
        z2 = (z2 >> 8) | (z1 << 24);                                           \
        z1 = (z1 >> 8) | (z0 << 24);                                           \
        z0 = (z0 >> 8) ^ ((uint32_t)gt->rtab[idx] << 16);                      \
        const uint32_t *m = gt->m0[(bv)];                                      \
        z0 ^= m[0]; z1 ^= m[1]; z2 ^= m[2]; z3 ^= m[3];                        \
    } while (0)
    VSH((x[3] >> 8) & 255u); VSH((x[3] >> 16) & 255u); VSH(x[3] >> 24);
    VSH(x[2] & 255u); VSH((x[2] >> 8) & 255u); VSH((x[2] >> 16) & 255u); VSH(x[2] >> 24);
    VSH(x[1] & 255u); VSH((x[1] >> 8) & 255u); VSH((x[1] >> 16) & 255u); VSH(x[1] >> 24);
    VSH(x[0] & 255u); VSH((x[0] >> 8) & 255u); VSH((x[0] >> 16) & 255u); VSH(x[0] >> 24);
#undef VSH
    x[0] = z0; x[1] = z1; x[2] = z2; x[3] = z3;
}

static void ghash_range_shoup(const ghash_tables *gt, const uint8_t *data,
                              size_t len, uint32_t acc[4])
{
    acc[0] = acc[1] = acc[2] = acc[3] = 0u;
    size_t pos = 0u;
    while (pos + 16u <= len) {
        acc[0] ^= load_be32_v(data + pos + 0u);
        acc[1] ^= load_be32_v(data + pos + 4u);
        acc[2] ^= load_be32_v(data + pos + 8u);
        acc[3] ^= load_be32_v(data + pos + 12u);
        ghash_shoup_mul(gt, acc);
        pos += 16u;
    }
    if (pos < len) {
        uint8_t tail[16];
        memset(tail, 0, 16u);
        memcpy(tail, data + pos, len - pos);
        acc[0] ^= load_be32_v(tail + 0u);
        acc[1] ^= load_be32_v(tail + 4u);
        acc[2] ^= load_be32_v(tail + 8u);
        acc[3] ^= load_be32_v(tail + 12u);
        ghash_shoup_mul(gt, acc);
    }
}

typedef struct v_p26 { uint32_t l[5]; } v_p26;

static inline v_p26 vp26_carry(uint64_t d0, uint64_t d1, uint64_t d2,
                               uint64_t d3, uint64_t d4)
{
    uint64_t c;
    v_p26 r;
    c = d0 >> 26; r.l[0] = (uint32_t)d0 & 0x3FFFFFFu;
    d1 += c; c = d1 >> 26; r.l[1] = (uint32_t)d1 & 0x3FFFFFFu;
    d2 += c; c = d2 >> 26; r.l[2] = (uint32_t)d2 & 0x3FFFFFFu;
    d3 += c; c = d3 >> 26; r.l[3] = (uint32_t)d3 & 0x3FFFFFFu;
    d4 += c; c = d4 >> 26; r.l[4] = (uint32_t)d4 & 0x3FFFFFFu;
    uint64_t t0 = (uint64_t)r.l[0] + c * 5ull;
    r.l[0] = (uint32_t)t0 & 0x3FFFFFFu;
    uint64_t t1 = (uint64_t)r.l[1] + (t0 >> 26);
    r.l[1] = (uint32_t)t1 & 0x3FFFFFFu;
    r.l[2] += (uint32_t)(t1 >> 26);
    return r;
}

static inline v_p26 vp26_canon(v_p26 h)
{
    uint32_t c;
    for (int p = 0; p < 2; p++) {
        c = h.l[1] >> 26; h.l[1] &= 0x3FFFFFFu; h.l[2] += c;
        c = h.l[2] >> 26; h.l[2] &= 0x3FFFFFFu; h.l[3] += c;
        c = h.l[3] >> 26; h.l[3] &= 0x3FFFFFFu; h.l[4] += c;
        c = h.l[4] >> 26; h.l[4] &= 0x3FFFFFFu; h.l[0] += c * 5u;
        c = h.l[0] >> 26; h.l[0] &= 0x3FFFFFFu; h.l[1] += c;
    }
    uint32_t g0 = h.l[0] + 5u; c = g0 >> 26; g0 &= 0x3FFFFFFu;
    uint32_t g1 = h.l[1] + c;  c = g1 >> 26; g1 &= 0x3FFFFFFu;
    uint32_t g2 = h.l[2] + c;  c = g2 >> 26; g2 &= 0x3FFFFFFu;
    uint32_t g3 = h.l[3] + c;  c = g3 >> 26; g3 &= 0x3FFFFFFu;
    uint32_t g4 = h.l[4] + c - (1u << 26);
    uint32_t mask = (g4 >> 31) - 1u;
    v_p26 o;
    o.l[0] = (h.l[0] & ~mask) | (g0 & mask);
    o.l[1] = (h.l[1] & ~mask) | (g1 & mask);
    o.l[2] = (h.l[2] & ~mask) | (g2 & mask);
    o.l[3] = (h.l[3] & ~mask) | (g3 & mask);
    o.l[4] = (h.l[4] & ~mask) | (g4 & mask);
    return o;
}

static inline v_p26 vp26_add(v_p26 a, v_p26 b)
{
    return vp26_carry((uint64_t)a.l[0] + b.l[0], (uint64_t)a.l[1] + b.l[1],
                      (uint64_t)a.l[2] + b.l[2], (uint64_t)a.l[3] + b.l[3],
                      (uint64_t)a.l[4] + b.l[4]);
}

static inline v_p26 vp26_mul(v_p26 a, v_p26 b)
{
    uint64_t s1 = (uint64_t)b.l[1] * 5ull, s2 = (uint64_t)b.l[2] * 5ull;
    uint64_t s3 = (uint64_t)b.l[3] * 5ull, s4 = (uint64_t)b.l[4] * 5ull;
    uint64_t d0 = (uint64_t)a.l[0]*b.l[0] + (uint64_t)a.l[1]*s4 + (uint64_t)a.l[2]*s3 + (uint64_t)a.l[3]*s2 + (uint64_t)a.l[4]*s1;
    uint64_t d1 = (uint64_t)a.l[0]*b.l[1] + (uint64_t)a.l[1]*b.l[0] + (uint64_t)a.l[2]*s4 + (uint64_t)a.l[3]*s3 + (uint64_t)a.l[4]*s2;
    uint64_t d2 = (uint64_t)a.l[0]*b.l[2] + (uint64_t)a.l[1]*b.l[1] + (uint64_t)a.l[2]*b.l[0] + (uint64_t)a.l[3]*s4 + (uint64_t)a.l[4]*s3;
    uint64_t d3 = (uint64_t)a.l[0]*b.l[3] + (uint64_t)a.l[1]*b.l[2] + (uint64_t)a.l[2]*b.l[1] + (uint64_t)a.l[3]*b.l[0] + (uint64_t)a.l[4]*s4;
    uint64_t d4 = (uint64_t)a.l[0]*b.l[4] + (uint64_t)a.l[1]*b.l[3] + (uint64_t)a.l[2]*b.l[2] + (uint64_t)a.l[3]*b.l[1] + (uint64_t)a.l[4]*b.l[0];
    return vp26_carry(d0, d1, d2, d3, d4);
}

static v_p26 vp26_pow(v_p26 r, uint64_t exp)
{
    v_p26 res = {{1u, 0u, 0u, 0u, 0u}};
    v_p26 base = vp26_canon(r);
    while (exp > 0ull) {
        if ((exp & 1ull) != 0ull) res = vp26_canon(vp26_mul(res, base));
        exp >>= 1;
        if (exp > 0ull) base = vp26_canon(vp26_mul(base, base));
    }
    return res;
}

static inline v_p26 vp26_from_blk16(const uint8_t b[16])
{
    uint32_t w0 = load_le32_v(b + 0u), w1 = load_le32_v(b + 4u);
    uint32_t w2 = load_le32_v(b + 8u), w3 = load_le32_v(b + 12u);
    v_p26 m;
    m.l[0] = w0 & 0x3FFFFFFu;
    m.l[1] = ((w0 >> 26) | (w1 << 6)) & 0x3FFFFFFu;
    m.l[2] = ((w1 >> 20) | (w2 << 12)) & 0x3FFFFFFu;
    m.l[3] = ((w2 >> 14) | (w3 << 18)) & 0x3FFFFFFu;
    m.l[4] = (w3 >> 8) | (1u << 24);
    return m;
}

static void scalar_chacha20_block(const uint32_t st[16], uint8_t ks[64])
{
    uint32_t x[16];
    memcpy(x, st, sizeof x);
#define VQR(a, b, c, d)                                                        \
    do {                                                                       \
        x[a] += x[b]; x[d] = rotl32_v(x[d] ^ x[a], 16u);                       \
        x[c] += x[d]; x[b] = rotl32_v(x[b] ^ x[c], 12u);                       \
        x[a] += x[b]; x[d] = rotl32_v(x[d] ^ x[a], 8u);                        \
        x[c] += x[d]; x[b] = rotl32_v(x[b] ^ x[c], 7u);                        \
    } while (0)
    for (int p = 0; p < 10; p++) {
        VQR(0, 4, 8, 12);  VQR(1, 5, 9, 13);
        VQR(2, 6, 10, 14); VQR(3, 7, 11, 15);
        VQR(0, 5, 10, 15); VQR(1, 6, 11, 12);
        VQR(2, 7, 8, 13);  VQR(3, 4, 9, 14);
    }
#undef VQR
    for (int i = 0; i < 16; i++) {
        uint32_t v = x[i] + st[i];
        memcpy(ks + i * 4, &v, 4u);
    }
}

static v_p26 scalar_ccpoly_slice(const uint32_t key_w[8],
                                 const uint32_t nonce_w[3], v_p26 r1,
                                 const uint8_t *in, uint8_t *out, size_t lo,
                                 size_t hi)
{
    uint32_t st[16] = {0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
                       key_w[0],    key_w[1],    key_w[2],    key_w[3],
                       key_w[4],    key_w[5],    key_w[6],    key_w[7],
                       1u + (uint32_t)(lo >> 6), nonce_w[0],  nonce_w[1],
                       nonce_w[2]};
    v_p26 h = {{0u, 0u, 0u, 0u, 0u}};
    size_t pos = lo;
    while (pos < hi) {
        uint8_t ks[64], ct64[64];
        scalar_chacha20_block(st, ks);
        st[12]++;
        size_t take = (hi - pos < 64u) ? (hi - pos) : 64u;
        if (take == 64u) {
            for (size_t j = 0u; j < 64u; j++) {
                uint8_t cb = in[pos + j] ^ ks[j];
                out[pos + j] = cb;
                ct64[j] = cb;
            }
            h = vp26_mul(vp26_add(h, vp26_from_blk16(ct64 + 0u)), r1);
            h = vp26_mul(vp26_add(h, vp26_from_blk16(ct64 + 16u)), r1);
            h = vp26_mul(vp26_add(h, vp26_from_blk16(ct64 + 32u)), r1);
            h = vp26_mul(vp26_add(h, vp26_from_blk16(ct64 + 48u)), r1);
        } else {
            memset(ct64, 0, 64u);
            for (size_t j = 0u; j < take; j++) {
                uint8_t cb = in[pos + j] ^ ks[j];
                out[pos + j] = cb;
                ct64[j] = cb;
            }
            size_t nb16 = (take + 15u) >> 4;
            for (size_t bi = 0u; bi < nb16; bi++) {
                h = vp26_mul(vp26_add(h, vp26_from_blk16(ct64 + bi * 16u)), r1);
            }
        }
        pos += take;
    }
    return vp26_canon(h);
}

static uint32_t vs_mod_pow(uint32_t base, uint32_t exp, uint32_t mod)
{
    uint64_t r = 1ull, b = base % mod;
    while (exp > 0u) {
        if ((exp & 1u) != 0u) r = (r * b) % mod;
        b = (b * b) % mod;
        exp >>= 1;
    }
    return (uint32_t)r;
}

static uint32_t vs_bitrev(uint32_t x, uint32_t bits)
{
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < bits; i++) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

static void scalar_kyber_ntt_intt_one(const int16_t *in, int16_t *mid,
                                      int16_t *out, const uint32_t zetas[128])
{
    uint32_t a[256];
    for (int i = 0; i < 256; i++) {
        int32_t x = (int32_t)in[i] % 3329;
        a[i] = (uint32_t)(x < 0 ? x + 3329 : x);
    }
    // Forward FIPS 203 Alg 9
    uint32_t k = 1u;
    for (uint32_t len = 128u; len >= 2u; len >>= 1) {
        for (uint32_t start = 0u; start < 256u; start += 2u * len) {
            const uint32_t z = zetas[k++];
            for (uint32_t j = start; j < start + len; j++) {
                uint32_t t = (a[j + len] * z) % 3329u;
                uint32_t u = a[j];
                a[j + len] = (u >= t) ? (u - t) : (u + 3329u - t);
                uint32_t s = u + t;
                a[j] = (s >= 3329u) ? (s - 3329u) : s;
            }
        }
    }
    for (int i = 0; i < 256; i++) mid[i] = (int16_t)a[i];
    // Inverse FIPS 203 Alg 10
    k = 127u;
    for (uint32_t len = 2u; len <= 128u; len <<= 1) {
        for (uint32_t start = 0u; start < 256u; start += 2u * len) {
            const uint32_t z = zetas[k--];
            for (uint32_t j = start; j < start + len; j++) {
                uint32_t u = a[j], v = a[j + len];
                uint32_t s = u + v;
                a[j] = (s >= 3329u) ? (s - 3329u) : s;
                uint32_t d = (v >= u) ? (v - u) : (v + 3329u - u);
                a[j + len] = (d * z) % 3329u;
            }
        }
    }
    for (int i = 0; i < 256; i++) out[i] = (int16_t)((a[i] * 3303u) % 3329u);
}

static void scalar_ntt_u32_fwd_one(const uint32_t *in, uint32_t *out,
                                   uint32_t n, uint32_t q, const uint32_t *w)
{
    for (uint32_t i = 0u; i < n; i++) {
        out[i] = in[i] >= q ? (in[i] % q) : in[i];
    }
    uint32_t m = 1u;
    for (uint32_t len = n >> 1; len >= 1u; len >>= 1, m <<= 1) {
        for (uint32_t b = 0u; b < m; b++) {
            const uint64_t tw = (uint64_t)w[m + b];
            const uint32_t start = b * (2u * len);
            for (uint32_t j = start; j < start + len; j++) {
                const uint32_t u = out[j];
                const uint32_t t = (uint32_t)(((uint64_t)out[j + len] * tw) % q);
                const uint32_t s = u + t;
                out[j] = (s >= q) ? (s - q) : s;
                out[j + len] = (u >= t) ? (u - t) : (u + q - t);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shootout State, Runners, Verification, & Prepare Entry Point
// ---------------------------------------------------------------------------

typedef struct crvs_state {
    crvs_kind kind;
    crvs_cand_id base_cand;
    int corrupt;
    uint64_t dim0; // N_bytes, B, or N_leaves
    uint64_t dim1; // msg_bytes, leaf_bytes, or N_poly

    bm_gpu_crypto *eng;
    bm_crypto_ntt_u32_desc u32_desc;

    uint8_t key[32];
    uint8_t nonce[12];
    uint32_t key_w[8];
    uint32_t nonce_w[3];

    // Metal buffers for ours
    id<MTLBuffer> ours_in;
    id<MTLBuffer> ours_mid;
    id<MTLBuffer> ours_out;
    uint8_t ours_tag[32];

    // Host buffers for base (separate copies, pre-allocated outside timing!)
    uint8_t *base_in;
    uint8_t *base_mid;
    uint8_t *base_out;
    uint8_t base_tag[32];

    // Pre-allocated baseline scratch (zero malloc in timed loops!)
    CCCryptorRef cc_ctr[CRVS_CPU_THREADS];
    ghash_tables ghash_tab;
    uint8_t *merkle_a;
    uint8_t *merkle_b;
    uint32_t kyber_zetas[128];
    uint32_t *u32_tw;
} crvs_state;

static void crvs_release(void *ptr)
{
    crvs_state *s = (crvs_state *)ptr;
    if (s == NULL) {
        return;
    }
    for (uint32_t t = 0u; t < CRVS_CPU_THREADS; t++) {
        if (s->cc_ctr[t] != NULL) {
            CCCryptorRelease(s->cc_ctr[t]);
            s->cc_ctr[t] = NULL;
        }
    }
    bm_gpu_crypto_free(s->eng);
    s->ours_in = nil;
    s->ours_mid = nil;
    s->ours_out = nil;
    free(s->base_in);
    free(s->base_mid);
    free(s->base_out);
    free(s->merkle_a);
    free(s->merkle_b);
    free(s->u32_tw);
    free(s);
}

static bm_status crvs_run_ours_once(crvs_state *s)
{
    switch (s->kind) {
    case CRVS_CPU_AES256_GCM:
        return bm_cpu_crypto_aes256_gcm_enc(
            s->key, s->nonce, NULL, 0u, (const uint8_t *)s->ours_in.contents,
            (uint8_t *)s->ours_out.contents, (size_t)s->dim0, s->ours_tag, NULL);
    case CRVS_HETERO_CHACHA20:
        return bm_gpu_crypto_chacha20_poly1305_enc(
            s->eng, s->key, s->nonce, NULL, 0u, (__bridge void *)s->ours_in,
            (__bridge void *)s->ours_out, (size_t)s->dim0, s->ours_tag, NULL,
            NULL);
    case CRVS_GPU_SHA256_BATCH:
        return bm_gpu_crypto_sha256_batch(s->eng, (__bridge void *)s->ours_in,
                                          s->dim0, (size_t)s->dim1,
                                          (__bridge void *)s->ours_out, NULL,
                                          NULL);
    case CRVS_HETERO_MERKLE:
        return bm_gpu_crypto_merkle_sha256(s->eng, (__bridge void *)s->ours_in,
                                           s->dim0, (size_t)s->dim1,
                                           s->ours_tag, NULL, NULL, NULL);
    case CRVS_HETERO_NTT_KYBER: {
        bm_status st = bm_gpu_crypto_ntt_kyber(
            s->eng, (__bridge void *)s->ours_in, (__bridge void *)s->ours_mid,
            s->dim0, BM_CRYPTO_NTT_FORWARD, NULL, NULL);
        if (st != BM_OK) return st;
        return bm_gpu_crypto_ntt_kyber(s->eng, (__bridge void *)s->ours_mid,
                                       (__bridge void *)s->ours_out, s->dim0,
                                       BM_CRYPTO_NTT_INVERSE, NULL, NULL);
    }
    case CRVS_HETERO_NTT_U32:
        return bm_gpu_crypto_ntt_u32(s->eng, &s->u32_desc,
                                     (__bridge void *)s->ours_in,
                                     (__bridge void *)s->ours_out, s->dim0,
                                     BM_CRYPTO_NTT_FORWARD, NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status crvs_run_base_cand(crvs_state *s, crvs_cand_id cid)
{
    dispatch_queue_t gq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    switch (cid) {
    case CR_CC_GCM_10C: {
        const size_t n = (size_t)s->dim0;
        uint32_t part_g[CRVS_CPU_THREADS][4];
        uint64_t part_b[CRVS_CPU_THREADS];
        uint32_t (*pg)[4] = part_g;
        uint64_t *pb = part_b;
        __block int cc_err = 0;
        dispatch_apply(CRVS_CPU_THREADS, gq, ^(size_t t) {
            const size_t lo = ((n * t) / CRVS_CPU_THREADS) & ~(size_t)15u;
            const size_t hi =
                (t + 1u == CRVS_CPU_THREADS)
                    ? n
                    : (((n * (t + 1u)) / CRVS_CPU_THREADS) & ~(size_t)15u);
            const size_t len = (hi > lo) ? (hi - lo) : 0u;
            pb[t] = ((uint64_t)len + 15ull) >> 4;
            if (len == 0u) {
                pg[t][0] = pg[t][1] = pg[t][2] = pg[t][3] = 0u;
                return;
            }
            uint8_t iv16[16];
            memcpy(iv16, s->nonce, 12u);
            store_be32_v(iv16 + 12u, 2u + (uint32_t)(lo >> 4));
            size_t moved = 0u;
            if (CCCryptorReset(s->cc_ctr[t], iv16) != kCCSuccess ||
                CCCryptorUpdate(s->cc_ctr[t], s->base_in + lo, len,
                                s->base_out + lo, len, &moved) != kCCSuccess ||
                moved != len) {
                __atomic_store_n(&cc_err, 1, __ATOMIC_RELAXED);
                return;
            }
            ghash_range_shoup(&s->ghash_tab, s->base_out + lo, len, pg[t]);
        });
        if (cc_err) return BM_ERR_ARG;
        uint32_t g[4] = {0u, 0u, 0u, 0u};
        for (uint32_t t = 0u; t < CRVS_CPU_THREADS; t++) {
            if (part_b[t] == 0ull) continue;
            if ((g[0] | g[1] | g[2] | g[3]) != 0u) {
                uint32_t hp[4];
                gf128_pow_bit_v(s->ghash_tab.h, part_b[t], hp);
                gf128_mul_bit_v(g, hp, g);
            }
            g[0] ^= part_g[t][0]; g[1] ^= part_g[t][1];
            g[2] ^= part_g[t][2]; g[3] ^= part_g[t][3];
        }
        const uint64_t cbits = (uint64_t)n << 3;
        g[2] ^= (uint32_t)(cbits >> 32);
        g[3] ^= (uint32_t)cbits;
        ghash_shoup_mul(&s->ghash_tab, g);
        for (int i = 0; i < 4; i++) {
            store_be32_v(s->base_tag + i * 4, g[i] ^ s->ghash_tab.ej0[i]);
        }
        return BM_OK;
    }
    case CR_CC_GCM_1T: {
        const size_t n = (size_t)s->dim0;
        uint8_t iv16[16];
        memcpy(iv16, s->nonce, 12u);
        store_be32_v(iv16 + 12u, 2u);
        size_t moved = 0u;
        if (CCCryptorReset(s->cc_ctr[0], iv16) != kCCSuccess ||
            CCCryptorUpdate(s->cc_ctr[0], s->base_in, n, s->base_out, n,
                            &moved) != kCCSuccess ||
            moved != n) {
            return BM_ERR_ARG;
        }
        uint32_t g[4];
        ghash_range_shoup(&s->ghash_tab, s->base_out, n, g);
        const uint64_t cbits = (uint64_t)n << 3;
        g[2] ^= (uint32_t)(cbits >> 32);
        g[3] ^= (uint32_t)cbits;
        ghash_shoup_mul(&s->ghash_tab, g);
        for (int i = 0; i < 4; i++) {
            store_be32_v(s->base_tag + i * 4, g[i] ^ s->ghash_tab.ej0[i]);
        }
        return BM_OK;
    }
    case CR_GCD_CCPOLY_10C:
    case CR_CPU_CCPOLY_1T: {
        const size_t n = (size_t)s->dim0;
        uint32_t otk_st[16] = {
            0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
            s->key_w[0], s->key_w[1], s->key_w[2], s->key_w[3],
            s->key_w[4], s->key_w[5], s->key_w[6], s->key_w[7],
            0u,          s->nonce_w[0], s->nonce_w[1], s->nonce_w[2]};
        uint8_t otk[64];
        scalar_chacha20_block(otk_st, otk);
        otk[3] &= 15u; otk[7] &= 15u; otk[11] &= 15u; otk[15] &= 15u;
        otk[4] &= 252u; otk[8] &= 252u; otk[12] &= 252u;
        uint32_t w0 = load_le32_v(otk + 0u), w1 = load_le32_v(otk + 4u);
        uint32_t w2 = load_le32_v(otk + 8u), w3 = load_le32_v(otk + 12u);
        v_p26 r1;
        r1.l[0] = w0 & 0x3FFFFFFu;
        r1.l[1] = ((w0 >> 26) | (w1 << 6)) & 0x3FFFFFFu;
        r1.l[2] = ((w1 >> 20) | (w2 << 12)) & 0x3FFFFFFu;
        r1.l[3] = ((w2 >> 14) | (w3 << 18)) & 0x3FFFFFFu;
        r1.l[4] = w3 >> 8;

        v_p26 h = {{0u, 0u, 0u, 0u, 0u}};
        if (cid == CR_CPU_CCPOLY_1T) {
            h = scalar_ccpoly_slice(s->key_w, s->nonce_w, r1, s->base_in,
                                    s->base_out, 0u, n);
        } else {
            v_p26 part_h[CRVS_CPU_THREADS];
            uint64_t part_b[CRVS_CPU_THREADS];
            v_p26 *ph = part_h;
            uint64_t *pb = part_b;
            dispatch_apply(CRVS_CPU_THREADS, gq, ^(size_t t) {
                const size_t lo = ((n * t) / CRVS_CPU_THREADS) & ~(size_t)63u;
                const size_t hi =
                    (t + 1u == CRVS_CPU_THREADS)
                        ? n
                        : (((n * (t + 1u)) / CRVS_CPU_THREADS) & ~(size_t)63u);
                pb[t] = (hi > lo) ? (((uint64_t)(hi - lo) + 15ull) >> 4) : 0ull;
                ph[t] = (hi > lo)
                            ? scalar_ccpoly_slice(s->key_w, s->nonce_w, r1,
                                                  s->base_in, s->base_out, lo,
                                                  hi)
                            : (v_p26){{0u, 0u, 0u, 0u, 0u}};
            });
            for (uint32_t t = 0u; t < CRVS_CPU_THREADS; t++) {
                if (part_b[t] == 0ull) continue;
                if ((h.l[0] | h.l[1] | h.l[2] | h.l[3] | h.l[4]) != 0u) {
                    h = vp26_mul(h, vp26_pow(r1, part_b[t]));
                }
                h = vp26_canon(vp26_add(h, part_h[t]));
            }
        }
        uint8_t len16[16];
        memset(len16, 0, 16u);
        uint64_t cl = (uint64_t)n;
        memcpy(len16 + 8u, &cl, 8u);
        h = vp26_canon(vp26_mul(vp26_add(h, vp26_from_blk16(len16)), r1));
        uint32_t f0 = h.l[0] | (h.l[1] << 26);
        uint32_t f1 = (h.l[1] >> 6) | (h.l[2] << 20);
        uint32_t f2 = (h.l[2] >> 12) | (h.l[3] << 14);
        uint32_t f3 = (h.l[3] >> 18) | (h.l[4] << 8);
        uint64_t t0 = (uint64_t)f0 + load_le32_v(otk + 16u);
        uint64_t t1 = (uint64_t)f1 + load_le32_v(otk + 20u) + (t0 >> 32);
        uint64_t t2 = (uint64_t)f2 + load_le32_v(otk + 24u) + (t1 >> 32);
        uint64_t t3 = (uint64_t)f3 + load_le32_v(otk + 28u) + (t2 >> 32);
        uint32_t tw[4] = {(uint32_t)t0, (uint32_t)t1, (uint32_t)t2,
                          (uint32_t)t3};
        memcpy(s->base_tag, tw, 16u);
        return BM_OK;
    }
    case CR_CC_SHA_10C: {
        const uint64_t b = s->dim0;
        const size_t ml = (size_t)s->dim1;
        dispatch_apply(CRVS_CPU_THREADS, gq, ^(size_t t) {
            const uint64_t lo = (b * (uint64_t)t) / CRVS_CPU_THREADS;
            const uint64_t hi = (b * (uint64_t)(t + 1u)) / CRVS_CPU_THREADS;
            for (uint64_t i = lo; i < hi; i++) {
                CC_SHA256(s->base_in + i * ml, (CC_LONG)ml,
                          s->base_out + i * 32ull);
            }
        });
        return BM_OK;
    }
    case CR_CC_SHA_1T: {
        const uint64_t b = s->dim0;
        const size_t ml = (size_t)s->dim1;
        for (uint64_t i = 0ull; i < b; i++) {
            CC_SHA256(s->base_in + i * ml, (CC_LONG)ml, s->base_out + i * 32ull);
        }
        return BM_OK;
    }
    case CR_CC_MERKLE_10C:
    case CR_CC_MERKLE_1T: {
        const uint64_t nl = s->dim0;
        const size_t lb = (size_t)s->dim1;
        if (cid == CR_CC_MERKLE_10C) {
            dispatch_apply(CRVS_CPU_THREADS, gq, ^(size_t t) {
                const uint64_t lo = (nl * (uint64_t)t) / CRVS_CPU_THREADS;
                const uint64_t hi =
                    (nl * (uint64_t)(t + 1u)) / CRVS_CPU_THREADS;
                for (uint64_t i = lo; i < hi; i++) {
                    CC_SHA256(s->base_in + i * lb, (CC_LONG)lb,
                              s->merkle_a + i * 32ull);
                }
            });
        } else {
            for (uint64_t i = 0ull; i < nl; i++) {
                CC_SHA256(s->base_in + i * lb, (CC_LONG)lb,
                          s->merkle_a + i * 32ull);
            }
        }
        uint8_t *src = s->merkle_a;
        uint8_t *dst = s->merkle_b;
        uint64_t cur = nl;
        while (cur > 1ull) {
            const uint64_t pairs = cur >> 1;
            if (cid == CR_CC_MERKLE_10C && pairs >= 64ull) {
                uint8_t *sp = src;
                uint8_t *dp = dst;
                dispatch_apply(CRVS_CPU_THREADS, gq, ^(size_t t) {
                    const uint64_t lo = (pairs * (uint64_t)t) / CRVS_CPU_THREADS;
                    const uint64_t hi =
                        (pairs * (uint64_t)(t + 1u)) / CRVS_CPU_THREADS;
                    for (uint64_t i = lo; i < hi; i++) {
                        CC_SHA256(sp + i * 64ull, 64u, dp + i * 32ull);
                    }
                });
            } else {
                for (uint64_t i = 0ull; i < pairs; i++) {
                    CC_SHA256(src + i * 64ull, 64u, dst + i * 32ull);
                }
            }
            uint8_t *tmp = src;
            src = dst;
            dst = tmp;
            cur = pairs;
        }
        memcpy(s->base_tag, src, 32u);
        return BM_OK;
    }
    case CR_GCD_KYBER_10C: {
        const uint64_t b = s->dim0;
        const int16_t *in_p = (const int16_t *)s->base_in;
        int16_t *mid_p = (int16_t *)s->base_mid;
        int16_t *out_p = (int16_t *)s->base_out;
        dispatch_apply(CRVS_CPU_THREADS, gq, ^(size_t t) {
            const uint64_t lo = (b * (uint64_t)t) / CRVS_CPU_THREADS;
            const uint64_t hi = (b * (uint64_t)(t + 1u)) / CRVS_CPU_THREADS;
            for (uint64_t i = lo; i < hi; i++) {
                scalar_kyber_ntt_intt_one(in_p + i * 256ull, mid_p + i * 256ull,
                                          out_p + i * 256ull, s->kyber_zetas);
            }
        });
        return BM_OK;
    }
    case CR_CPU_KYBER_1T: {
        const uint64_t b = s->dim0;
        const int16_t *in_p = (const int16_t *)s->base_in;
        int16_t *mid_p = (int16_t *)s->base_mid;
        int16_t *out_p = (int16_t *)s->base_out;
        for (uint64_t i = 0ull; i < b; i++) {
            scalar_kyber_ntt_intt_one(in_p + i * 256ull, mid_p + i * 256ull,
                                      out_p + i * 256ull, s->kyber_zetas);
        }
        return BM_OK;
    }
    case CR_GCD_NTT32_10C: {
        const uint64_t b = s->dim0;
        const uint32_t n = (uint32_t)s->dim1;
        const uint32_t *in_p = (const uint32_t *)s->base_in;
        uint32_t *out_p = (uint32_t *)s->base_out;
        dispatch_apply(CRVS_CPU_THREADS, gq, ^(size_t t) {
            const uint64_t lo = (b * (uint64_t)t) / CRVS_CPU_THREADS;
            const uint64_t hi = (b * (uint64_t)(t + 1u)) / CRVS_CPU_THREADS;
            for (uint64_t i = lo; i < hi; i++) {
                scalar_ntt_u32_fwd_one(in_p + i * n, out_p + i * n, n,
                                       s->u32_desc.q, s->u32_tw);
            }
        });
        return BM_OK;
    }
    case CR_CPU_NTT32_1T: {
        const uint64_t b = s->dim0;
        const uint32_t n = (uint32_t)s->dim1;
        const uint32_t *in_p = (const uint32_t *)s->base_in;
        uint32_t *out_p = (uint32_t *)s->base_out;
        for (uint64_t i = 0ull; i < b; i++) {
            scalar_ntt_u32_fwd_one(in_p + i * n, out_p + i * n, n,
                                   s->u32_desc.q, s->u32_tw);
        }
        return BM_OK;
    }
    }
    return BM_ERR_ARG;
}

static bm_status crvs_sample(void *state, int side, uint32_t calls,
                             uint64_t *ns)
{
    crvs_state *s = (crvs_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status st = (side == VS_OURS) ? crvs_run_ours_once(s)
                                         : crvs_run_base_cand(s, s->base_cand);
        if (st != BM_OK) {
            return st;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static int crvs_verify_side(crvs_state *s, int side, char *detail, size_t dsz)
{
    if (s->kind == CRVS_CPU_AES256_GCM || s->kind == CRVS_HETERO_CHACHA20) {
        const size_t n = (size_t)s->dim0;
        uint8_t *ct = (side == VS_OURS) ? (uint8_t *)s->ours_out.contents
                                        : s->base_out;
        uint8_t *tag = (side == VS_OURS) ? s->ours_tag : s->base_tag;
        uint8_t *pt_check = (uint8_t *)malloc(n);
        if (pt_check == NULL) {
            snprintf(detail, dsz, "oom");
            return 0;
        }
        if (s->corrupt == side) {
            ct[0] ^= 1u;
        }
        // Independent AEAD decrypt + full plaintext check + cross-check tag!
        bm_status dst =
            (s->kind == CRVS_CPU_AES256_GCM)
                ? bm_cpu_crypto_aes256_gcm_dec(s->key, s->nonce, NULL, 0u, ct,
                                               pt_check, n, tag, NULL)
                : bm_cpu_crypto_chacha20_poly1305_dec(s->key, s->nonce, NULL,
                                                      0u, ct, pt_check, n, tag,
                                                      NULL);
        int ok = (dst == BM_OK && memcmp(pt_check, s->base_in, n) == 0);
        // Also require both sides produced identical ciphertext & 16B tag when
        // neither is corrupted (and when corrupt != other side).
        if (ok && s->corrupt == -1) {
            const uint8_t *other_ct = (side == VS_OURS)
                                          ? s->base_out
                                          : (const uint8_t *)s->ours_out.contents;
            const uint8_t *other_tag =
                (side == VS_OURS) ? s->base_tag : s->ours_tag;
            if (memcmp(ct, other_ct, n) != 0 ||
                memcmp(tag, other_tag, 16u) != 0) {
                ok = 0;
            }
        }
        free(pt_check);
        snprintf(detail, dsz, "exact=%s", ok ? "100%+16B" : "MISMATCH");
        return ok;
    }

    if (s->kind == CRVS_GPU_SHA256_BATCH) {
        const uint64_t b = s->dim0;
        const size_t ml = (size_t)s->dim1;
        const size_t total = (size_t)(b * 32ull);
        uint8_t *out = (side == VS_OURS) ? (uint8_t *)s->ours_out.contents
                                         : s->base_out;
        if (s->corrupt == side) {
            out[0] ^= 1u;
        }
        int ok = 1;
        // Verify 100% of all B digests directly against CC_SHA256!
        for (uint64_t i = 0ull; i < b; i++) {
            uint8_t ref[32];
            CC_SHA256(s->base_in + i * ml, (CC_LONG)ml, ref);
            if (memcmp(out + i * 32ull, ref, 32u) != 0) {
                ok = 0;
                break;
            }
        }
        if (ok && s->corrupt == -1) {
            const uint8_t *other = (side == VS_OURS)
                                       ? s->base_out
                                       : (const uint8_t *)s->ours_out.contents;
            if (memcmp(out, other, total) != 0) ok = 0;
        }
        snprintf(detail, dsz, "exact=%s", ok ? "100%" : "MISMATCH");
        return ok;
    }

    if (s->kind == CRVS_HETERO_MERKLE) {
        uint8_t *root = (side == VS_OURS) ? s->ours_tag : s->base_tag;
        uint8_t ref[32];
        if (bm_cpu_crypto_merkle_sha256(s->base_in, s->dim0, (size_t)s->dim1,
                                        ref, NULL, NULL) != BM_OK) {
            snprintf(detail, dsz, "ref_fail");
            return 0;
        }
        if (s->corrupt == side) {
            root[0] ^= 1u;
        }
        int ok = (memcmp(root, ref, 32u) == 0);
        if (ok && s->corrupt == -1) {
            const uint8_t *other =
                (side == VS_OURS) ? s->base_tag : s->ours_tag;
            if (memcmp(root, other, 32u) != 0) ok = 0;
        }
        snprintf(detail, dsz, "exact=%s", ok ? "32B_root" : "MISMATCH");
        return ok;
    }

    if (s->kind == CRVS_HETERO_NTT_KYBER) {
        const size_t bytes = (size_t)(s->dim0 * 512ull);
        int16_t *mid = (side == VS_OURS) ? (int16_t *)s->ours_mid.contents
                                         : (int16_t *)s->base_mid;
        int16_t *out = (side == VS_OURS) ? (int16_t *)s->ours_out.contents
                                         : (int16_t *)s->base_out;
        if (s->corrupt == side) {
            out[0] ^= 1;
        }
        int ok = (memcmp(out, s->base_in, bytes) == 0);
        // Also verify 100% of intermediate NTT(in) coefficients against CPU ref!
        int16_t *ref_mid = (int16_t *)malloc(bytes);
        if (ref_mid == NULL) {
            snprintf(detail, dsz, "oom");
            return 0;
        }
        if (ok && bm_cpu_crypto_ntt_kyber((const int16_t *)s->base_in, ref_mid,
                                          s->dim0, BM_CRYPTO_NTT_FORWARD,
                                          NULL) == BM_OK) {
            if (memcmp(mid, ref_mid, bytes) != 0) ok = 0;
        } else {
            ok = 0;
        }
        free(ref_mid);
        snprintf(detail, dsz, "exact=%s", ok ? "100%_ntt+intt" : "MISMATCH");
        return ok;
    }

    if (s->kind == CRVS_HETERO_NTT_U32) {
        const size_t bytes = (size_t)(s->dim0 * s->dim1 * 4ull);
        uint32_t *out = (side == VS_OURS) ? (uint32_t *)s->ours_out.contents
                                          : (uint32_t *)s->base_out;
        if (s->corrupt == side) {
            out[0] ^= 1u;
        }
        uint32_t *ref = (uint32_t *)malloc(bytes);
        if (ref == NULL) {
            snprintf(detail, dsz, "oom");
            return 0;
        }
        int ok = 0;
        if (bm_cpu_crypto_ntt_u32(&s->u32_desc, (const uint32_t *)s->base_in,
                                  ref, s->dim0, BM_CRYPTO_NTT_FORWARD,
                                  NULL) == BM_OK) {
            ok = (memcmp(out, ref, bytes) == 0);
        }
        free(ref);
        snprintf(detail, dsz, "exact=%s", ok ? "100%" : "MISMATCH");
        return ok;
    }

    return 0;
}

typedef struct crvs_cand_spec {
    crvs_cand_id id;
    const char *name;
} crvs_cand_spec;

static double crvs_trial_cand(crvs_state *s, crvs_cand_id cid)
{
    uint64_t t_end = bm_cpu_now_ns() + CRVS_TRIAL_WARM_NS;
    int warm = 0;
    while (warm < 1 || bm_cpu_now_ns() < t_end) {
        if (crvs_run_base_cand(s, cid) != BM_OK) {
            return INFINITY;
        }
        warm++;
        if (warm >= 4) break;
    }
    double samples[CRVS_TRIAL_SAMPLES];
    for (int i = 0; i < CRVS_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        if (crvs_run_base_cand(s, cid) != BM_OK) {
            return INFINITY;
        }
        samples[i] = (double)(bm_cpu_now_ns() - t0);
    }
    qsort(samples, CRVS_TRIAL_SAMPLES, sizeof samples[0], cmp_double);
    return samples[CRVS_TRIAL_SAMPLES / 2];
}

static inline int crvs_mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

bm_status vs_crypto_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    @autoreleasepool {
        bm_status st = crvs_open_metal(message, message_size);
        if (st != BM_OK) {
            return st;
        }

        crvs_kind kind;
        uint64_t dim0 = 0ull, dim1 = 0ull;
        if (strcmp(request->name, "cpu.crypto.aes256_gcm") == 0) {
            kind = CRVS_CPU_AES256_GCM;
            if (request->dim_count != 1 || request->dims[0] == 0ull ||
                request->dims[0] > (((1ull << 32) - 2ull) * 16ull)) {
                snprintf(message, message_size, "need valid N_bytes");
                return BM_ERR_ARG;
            }
            dim0 = request->dims[0];
        } else if (strcmp(request->name, "crypto.hetero.chacha20") == 0) {
            kind = CRVS_HETERO_CHACHA20;
            if (request->dim_count != 1 || request->dims[0] == 0ull ||
                request->dims[0] > (((1ull << 32) - 1ull) * 64ull)) {
                snprintf(message, message_size, "need valid N_bytes");
                return BM_ERR_ARG;
            }
            dim0 = request->dims[0];
        } else if (strcmp(request->name, "gpu.crypto.sha256.batch") == 0) {
            kind = CRVS_GPU_SHA256_BATCH;
            uint64_t tmp_in = 0ull, tmp_out = 0ull;
            if (request->dim_count != 2 || request->dims[0] == 0ull ||
                request->dims[1] == 0ull ||
                request->dims[1] > (uint64_t)UINT32_MAX ||
                crvs_mul_u64_ovf(request->dims[0], request->dims[1], &tmp_in) ||
                crvs_mul_u64_ovf(request->dims[0], 32ull, &tmp_out)) {
                snprintf(message, message_size,
                         "need BxMsgBytes (MsgBytes <= UINT32_MAX)");
                return BM_ERR_ARG;
            }
            dim0 = request->dims[0];
            dim1 = request->dims[1];
        } else if (strcmp(request->name, "crypto.hetero.merkle") == 0) {
            kind = CRVS_HETERO_MERKLE;
            uint64_t tmp_in = 0ull, tmp_out = 0ull;
            if (request->dim_count != 2 ||
                bm_crypto_merkle_node_count(request->dims[0]) == 0ull ||
                request->dims[1] == 0ull ||
                request->dims[1] > (uint64_t)UINT32_MAX ||
                crvs_mul_u64_ovf(request->dims[0], request->dims[1], &tmp_in) ||
                crvs_mul_u64_ovf(request->dims[0], 32ull, &tmp_out)) {
                snprintf(message, message_size,
                         "need Pow2LeavesxLeafBytes (LeafBytes <= UINT32_MAX)");
                return BM_ERR_ARG;
            }
            dim0 = request->dims[0];
            dim1 = request->dims[1];
        } else if (strcmp(request->name, "crypto.hetero.ntt.kyber") == 0) {
            kind = CRVS_HETERO_NTT_KYBER;
            uint64_t tmp_bytes = 0ull;
            if (request->dim_count != 1 || request->dims[0] == 0ull ||
                crvs_mul_u64_ovf(request->dims[0], 512ull, &tmp_bytes)) {
                snprintf(message, message_size, "need B polys");
                return BM_ERR_ARG;
            }
            dim0 = request->dims[0];
        } else if (strcmp(request->name, "crypto.hetero.ntt.u32") == 0) {
            kind = CRVS_HETERO_NTT_U32;
            uint64_t tmp_el = 0ull, tmp_bytes = 0ull;
            if (request->dim_count != 2 || request->dims[0] == 0ull ||
                request->dims[1] < 256ull || request->dims[1] > 4096ull ||
                (request->dims[1] & (request->dims[1] - 1ull)) != 0ull ||
                crvs_mul_u64_ovf(request->dims[0], request->dims[1], &tmp_el) ||
                crvs_mul_u64_ovf(tmp_el, 4ull, &tmp_bytes)) {
                snprintf(message, message_size, "need BxN with N in 256..4096");
                return BM_ERR_ARG;
            }
            dim0 = request->dims[0];
            dim1 = request->dims[1];
        } else {
            snprintf(message, message_size, "unknown crypto vs case: %s",
                     request->name);
            return BM_ERR_ARG;
        }

        crvs_state *s = (crvs_state *)calloc(1u, sizeof(crvs_state));
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        s->dim0 = dim0;
        s->dim1 = dim1;
        s->corrupt = request->corrupt;
        fill_bytes(s->key, 32u, 0xC8797001ull + dim0);
        fill_bytes(s->nonce, 12u, 0xC8797002ull + dim1);
        for (int i = 0; i < 8; i++) s->key_w[i] = load_le32_v(s->key + i * 4);
        for (int i = 0; i < 3; i++) s->nonce_w[i] = load_le32_v(s->nonce + i * 4);

        const bm_crypto_mode mode =
            (kind == CRVS_CPU_AES256_GCM)
                ? BM_CRYPTO_CPU
                : ((kind == CRVS_GPU_SHA256_BATCH) ? BM_CRYPTO_GPU
                                                   : BM_CRYPTO_HETERO);
        if (kind != CRVS_CPU_AES256_GCM) {
            st = bm_gpu_crypto_create((__bridge void *)g_crvs_dev,
                                      (__bridge void *)g_crvs_q, mode, &s->eng,
                                      message, message_size);
            if (st != BM_OK) {
                crvs_release(s);
                return st;
            }
        }

        // Pre-allocate ALL inputs, outputs, and baseline scratch strictly
        // outside timing with OOM null-checks on every single allocation!
        if (kind == CRVS_CPU_AES256_GCM || kind == CRVS_HETERO_CHACHA20) {
            const size_t n = (size_t)dim0;
            s->ours_in = [g_crvs_dev newBufferWithLength:n
                                                 options:MTLResourceStorageModeShared];
            s->ours_out = [g_crvs_dev newBufferWithLength:n
                                                  options:MTLResourceStorageModeShared];
            s->base_in = (uint8_t *)malloc(n);
            s->base_out = (uint8_t *)malloc(n);
            if (s->ours_in == nil || s->ours_out == nil || s->base_in == NULL ||
                s->base_out == NULL) {
                crvs_release(s);
                snprintf(message, message_size, "cipher buffer alloc failed");
                return BM_ERR_MEMORY;
            }
            fill_bytes(s->base_in, n, 0xAE5CC001ull + dim0);
            memcpy(s->ours_in.contents, s->base_in, n);
            if (kind == CRVS_CPU_AES256_GCM) {
                uint8_t iv16[16];
                memcpy(iv16, s->nonce, 12u);
                store_be32_v(iv16 + 12u, 2u);
                for (uint32_t t = 0u; t < CRVS_CPU_THREADS; t++) {
                    if (CCCryptorCreateWithMode(
                            kCCEncrypt, kCCModeCTR, kCCAlgorithmAES,
                            ccNoPadding, iv16, s->key, 32u, NULL, 0u, 0,
                            kCCModeOptionCTR_BE, &s->cc_ctr[t]) != kCCSuccess ||
                        s->cc_ctr[t] == NULL) {
                        crvs_release(s);
                        snprintf(message, message_size, "CommonCrypto init failed");
                        return BM_ERR_MEMORY;
                    }
                }
                ghash_tables_init(&s->ghash_tab, s->key, s->nonce);
            }
            pair->bytes = 2.0 * (double)n + 16.0;
            pair->flops = 0.0;
        } else if (kind == CRVS_GPU_SHA256_BATCH) {
            const size_t in_b = (size_t)(dim0 * dim1);
            const size_t out_b = (size_t)(dim0 * 32ull);
            s->ours_in = [g_crvs_dev newBufferWithLength:in_b
                                                 options:MTLResourceStorageModeShared];
            s->ours_out = [g_crvs_dev newBufferWithLength:out_b
                                                  options:MTLResourceStorageModeShared];
            s->base_in = (uint8_t *)malloc(in_b);
            s->base_out = (uint8_t *)malloc(out_b);
            if (s->ours_in == nil || s->ours_out == nil || s->base_in == NULL ||
                s->base_out == NULL) {
                crvs_release(s);
                snprintf(message, message_size, "sha batch buffer alloc failed");
                return BM_ERR_MEMORY;
            }
            fill_bytes(s->base_in, in_b, 0x5A256001ull + dim0 + dim1);
            memcpy(s->ours_in.contents, s->base_in, in_b);
            pair->bytes = (double)in_b + (double)out_b;
            pair->flops = 0.0;
        } else if (kind == CRVS_HETERO_MERKLE) {
            const size_t in_b = (size_t)(dim0 * dim1);
            const size_t cv_a = (size_t)(dim0 * 32ull);
            const size_t cv_b = (size_t)((dim0 > 1ull ? (dim0 >> 1) : 1ull) * 32ull);
            s->ours_in = [g_crvs_dev newBufferWithLength:in_b
                                                 options:MTLResourceStorageModeShared];
            s->base_in = (uint8_t *)malloc(in_b);
            s->merkle_a = (uint8_t *)malloc(cv_a);
            s->merkle_b = (uint8_t *)malloc(cv_b);
            if (s->ours_in == nil || s->base_in == NULL ||
                s->merkle_a == NULL || s->merkle_b == NULL) {
                crvs_release(s);
                snprintf(message, message_size, "merkle buffer alloc failed");
                return BM_ERR_MEMORY;
            }
            fill_bytes(s->base_in, in_b, 0x3E8C1E01ull + dim0 + dim1);
            memcpy(s->ours_in.contents, s->base_in, in_b);
            pair->bytes = (double)in_b + 32.0;
            pair->flops = 0.0;
        } else if (kind == CRVS_HETERO_NTT_KYBER) {
            const size_t bytes = (size_t)(dim0 * 512ull);
            s->ours_in = [g_crvs_dev newBufferWithLength:bytes
                                                 options:MTLResourceStorageModeShared];
            s->ours_mid = [g_crvs_dev newBufferWithLength:bytes
                                                  options:MTLResourceStorageModeShared];
            s->ours_out = [g_crvs_dev newBufferWithLength:bytes
                                                  options:MTLResourceStorageModeShared];
            s->base_in = (uint8_t *)malloc(bytes);
            s->base_mid = (uint8_t *)malloc(bytes);
            s->base_out = (uint8_t *)malloc(bytes);
            if (s->ours_in == nil || s->ours_mid == nil || s->ours_out == nil ||
                s->base_in == NULL || s->base_mid == NULL || s->base_out == NULL) {
                crvs_release(s);
                snprintf(message, message_size, "kyber buffer alloc failed");
                return BM_ERR_MEMORY;
            }
            uint64_t rng = 0xC7BE8001ull + dim0;
            int16_t *bp = (int16_t *)s->base_in;
            for (uint64_t i = 0ull; i < dim0 * 256ull; i++) {
                bp[i] = (int16_t)(splitmix64(&rng) % 3329u);
            }
            memcpy(s->ours_in.contents, s->base_in, bytes);
            for (uint32_t i = 0u; i < 128u; i++) {
                s->kyber_zetas[i] = vs_mod_pow(17u, vs_bitrev(i, 7u), 3329u);
            }
            pair->bytes = 4.0 * (double)bytes;
            pair->flops = 0.0;
        } else {
            // CRVS_HETERO_NTT_U32
            const uint32_t n = (uint32_t)dim1;
            uint32_t psi = 0u;
            st = bm_crypto_ntt_u32_find_psi(n, CRVS_NTT_U32_Q, &psi);
            if (st == BM_OK) {
                st = bm_crypto_ntt_u32_desc_init(n, CRVS_NTT_U32_Q, psi,
                                                 &s->u32_desc);
            }
            if (st != BM_OK) {
                crvs_release(s);
                snprintf(message, message_size, "u32 ntt desc init failed");
                return st;
            }
            const size_t bytes = (size_t)(dim0 * dim1 * 4ull);
            s->ours_in = [g_crvs_dev newBufferWithLength:bytes
                                                 options:MTLResourceStorageModeShared];
            s->ours_out = [g_crvs_dev newBufferWithLength:bytes
                                                  options:MTLResourceStorageModeShared];
            s->base_in = (uint8_t *)malloc(bytes);
            s->base_out = (uint8_t *)malloc(bytes);
            s->u32_tw = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
            if (s->ours_in == nil || s->ours_out == nil || s->base_in == NULL ||
                s->base_out == NULL || s->u32_tw == NULL) {
                crvs_release(s);
                snprintf(message, message_size, "u32 ntt buffer alloc failed");
                return BM_ERR_MEMORY;
            }
            uint64_t rng = 0x97732001ull + dim0 + dim1;
            uint32_t *bp = (uint32_t *)s->base_in;
            for (uint64_t i = 0ull; i < dim0 * dim1; i++) {
                bp[i] = (uint32_t)(splitmix64(&rng) % CRVS_NTT_U32_Q);
            }
            memcpy(s->ours_in.contents, s->base_in, bytes);
            uint32_t log_n = 0u;
            while ((1u << log_n) < n) log_n++;
            uint32_t *pows = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
            if (pows == NULL) {
                crvs_release(s);
                snprintf(message, message_size, "u32 twiddle temp alloc failed");
                return BM_ERR_MEMORY;
            }
            uint32_t cur = 1u;
            for (uint32_t i = 0u; i < n; i++) {
                pows[i] = cur;
                cur = (uint32_t)(((uint64_t)cur * psi) % CRVS_NTT_U32_Q);
            }
            for (uint32_t i = 0u; i < n; i++) {
                s->u32_tw[i] = pows[vs_bitrev(i, log_n)];
            }
            free(pows);
            pair->bytes = 2.0 * (double)bytes;
            pair->flops = 0.0;
        }

        // Trial all baseline candidates and pick the fastest (by shown_4g).
        crvs_cand_spec cands[CRVS_MAX_CANDS];
        int ncands = 0;
        if (kind == CRVS_CPU_AES256_GCM) {
            cands[ncands++] = (crvs_cand_spec){CR_CC_GCM_10C, "cc.gcm.10c"};
            cands[ncands++] = (crvs_cand_spec){CR_CC_GCM_1T, "cc.gcm.1t"};
        } else if (kind == CRVS_HETERO_CHACHA20) {
            cands[ncands++] = (crvs_cand_spec){CR_GCD_CCPOLY_10C, "gcd.ccpoly.10c"};
            cands[ncands++] = (crvs_cand_spec){CR_CPU_CCPOLY_1T, "cpu.ccpoly.1t"};
        } else if (kind == CRVS_GPU_SHA256_BATCH) {
            cands[ncands++] = (crvs_cand_spec){CR_CC_SHA_10C, "cc.sha256.10c"};
            cands[ncands++] = (crvs_cand_spec){CR_CC_SHA_1T, "cc.sha256.1t"};
        } else if (kind == CRVS_HETERO_MERKLE) {
            cands[ncands++] = (crvs_cand_spec){CR_CC_MERKLE_10C, "cc.merkle.10c"};
            cands[ncands++] = (crvs_cand_spec){CR_CC_MERKLE_1T, "cc.merkle.1t"};
        } else if (kind == CRVS_HETERO_NTT_KYBER) {
            cands[ncands++] = (crvs_cand_spec){CR_GCD_KYBER_10C, "gcd.kyber.10c"};
            cands[ncands++] = (crvs_cand_spec){CR_CPU_KYBER_1T, "cpu.kyber.1t"};
        } else {
            cands[ncands++] = (crvs_cand_spec){CR_GCD_NTT32_10C, "gcd.ntt32.10c"};
            cands[ncands++] = (crvs_cand_spec){CR_CPU_NTT32_1T, "cpu.ntt32.1t"};
        }

        double best_shown = INFINITY;
        int best_idx = 0;
        size_t tpos = 0u;
        pair->trials[0] = '\0';
        for (int i = 0; i < ncands; i++) {
            const double med = crvs_trial_cand(s, cands[i].id);
            const double sh = shown_4g(med);
            tpos += (size_t)snprintf(
                pair->trials + tpos,
                tpos < sizeof pair->trials ? sizeof pair->trials - tpos : 0u,
                "%s%s=%.4g", i > 0 ? " " : "", cands[i].name, med);
            if (sh < best_shown) {
                best_shown = sh;
                best_idx = i;
            }
        }
        s->base_cand = cands[best_idx].id;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cands[best_idx].name);

        // Warm ours (5 calls so hetero calibration converges!) and run base once.
        for (int w = 0; w < 5; w++) {
            st = crvs_run_ours_once(s);
            if (st != BM_OK) {
                crvs_release(s);
                snprintf(message, message_size, "ours run failed: %s",
                         bm_status_str(st));
                return st;
            }
        }
        st = crvs_run_base_cand(s, s->base_cand);
        if (st != BM_OK) {
            crvs_release(s);
            snprintf(message, message_size, "base run failed: %s",
                     bm_status_str(st));
            return st;
        }

        pair->check_pass[VS_OURS] = crvs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
        pair->check_pass[VS_BASE] = crvs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        pair->state = s;
        pair->sample = crvs_sample;
        pair->release = crvs_release;
        pair->calls = 1u;
        return BM_OK;
    }
}
