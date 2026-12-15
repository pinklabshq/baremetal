// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/crypto.h>

#include "sme_pool.h"

#define CRYPTO_SCRATCH_CAP_BYTES ((size_t)32u << 20)
#define CRYPTO_SCRATCH_SLOTS 2
#define CRYPTO_AES_PAR_MIN ((size_t)32768u)
#define CRYPTO_CHACHA_PAR_MIN ((size_t)32768u)
#define CRYPTO_SHA_PAR_MIN_MSGS 32u
#define CRYPTO_MERKLE_PAR_MIN_LEAVES 64u
#define CRYPTO_NTT_KYBER_PAR_MIN 32u
#define CRYPTO_NTT_U32_PAR_MIN 16u

// ---------------------------------------------------------------------------
// Core Detection, Helpers, & Bounded Thread-Safe Scratch Cache (<= 32 MiB)
// ---------------------------------------------------------------------------

static pthread_once_t g_crypto_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_crypto_pcores = 2u;

static void crypto_detect_pcores(void)
{
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        g_crypto_pcores = 2u;
        return;
    }
    uint32_t c = (uint32_t)raw;
    if (c > BM_CRYPTO_MAX_THREADS) {
        c = BM_CRYPTO_MAX_THREADS;
    }
    g_crypto_pcores = c;
}

static uint32_t crypto_pcores(void)
{
    pthread_once(&g_crypto_pcores_once, crypto_detect_pcores);
    return g_crypto_pcores;
}

static uint32_t crypto_resolve_threads(uint32_t requested)
{
    const uint32_t pc = crypto_pcores();
    if (requested == 0u) {
        return pc;
    }
    return requested < pc ? requested : pc;
}

static inline size_t crypto_align_up(size_t x, size_t a)
{
    return (x + a - 1u) & ~(a - 1u);
}

static inline int crypto_mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int crypto_ranges_overlap(const void *a, size_t a_bytes,
                                        const void *b, size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

static inline int crypto_bad_partial_overlap(const void *a, size_t a_bytes,
                                             const void *b, size_t b_bytes)
{
    if (a == b) {
        return 0;
    }
    return crypto_ranges_overlap(a, a_bytes, b, b_bytes);
}

static inline uint32_t load_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline void store_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static inline uint32_t load_le32(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4u);
    return v;
}

static inline void store_le32(uint8_t *p, uint32_t v)
{
    memcpy(p, &v, 4u);
}

static inline uint64_t load_le64(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, 8u);
    return v;
}

static inline void store_le64(uint8_t *p, uint64_t v)
{
    memcpy(p, &v, 8u);
}

static inline void store_be64(uint8_t *p, uint64_t v)
{
    store_be32(p, (uint32_t)(v >> 32));
    store_be32(p + 4u, (uint32_t)v);
}

static inline uint64_t load_be64(const uint8_t *p)
{
    return ((uint64_t)load_be32(p) << 32) | (uint64_t)load_be32(p + 4u);
}

typedef struct crypto_scratch_slot {
    void *ptr;
    size_t bytes;
} crypto_scratch_slot;

static pthread_mutex_t g_crypto_scratch_mu = PTHREAD_MUTEX_INITIALIZER;
static crypto_scratch_slot g_crypto_scratch[CRYPTO_SCRATCH_SLOTS];

static void *crypto_scratch_acquire(size_t need, size_t *out_bytes)
{
    const size_t cap = crypto_align_up(need > 0u ? need : 128u, 128u);
    if (cap <= CRYPTO_SCRATCH_CAP_BYTES &&
        pthread_mutex_trylock(&g_crypto_scratch_mu) == 0) {
        int best = -1;
        for (int i = 0; i < CRYPTO_SCRATCH_SLOTS; i++) {
            if (g_crypto_scratch[i].ptr != NULL &&
                g_crypto_scratch[i].bytes >= cap) {
                if (best < 0 || g_crypto_scratch[i].bytes <
                                    g_crypto_scratch[best].bytes) {
                    best = i;
                }
            }
        }
        if (best >= 0) {
            void *p = g_crypto_scratch[best].ptr;
            *out_bytes = g_crypto_scratch[best].bytes;
            g_crypto_scratch[best].ptr = NULL;
            g_crypto_scratch[best].bytes = 0u;
            pthread_mutex_unlock(&g_crypto_scratch_mu);
            return p;
        }
        pthread_mutex_unlock(&g_crypto_scratch_mu);
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 128u, cap) != 0) {
        *out_bytes = 0u;
        return NULL;
    }
    *out_bytes = cap;
    return raw;
}

static void crypto_scratch_release(void *ptr, size_t bytes)
{
    if (ptr == NULL) {
        return;
    }
    void *evict = ptr;
    if (bytes <= CRYPTO_SCRATCH_CAP_BYTES &&
        pthread_mutex_trylock(&g_crypto_scratch_mu) == 0) {
        size_t total = 0u;
        int empty = -1;
        int smallest = 0;
        for (int i = 0; i < CRYPTO_SCRATCH_SLOTS; i++) {
            total += g_crypto_scratch[i].bytes;
            if (g_crypto_scratch[i].ptr == NULL && empty < 0) {
                empty = i;
            }
            if (g_crypto_scratch[i].bytes < g_crypto_scratch[smallest].bytes) {
                smallest = i;
            }
        }
        if (empty >= 0 && total + bytes <= CRYPTO_SCRATCH_CAP_BYTES) {
            g_crypto_scratch[empty].ptr = ptr;
            g_crypto_scratch[empty].bytes = bytes;
            evict = NULL;
        } else if (empty < 0 && bytes > g_crypto_scratch[smallest].bytes &&
                   (total - g_crypto_scratch[smallest].bytes + bytes) <=
                       CRYPTO_SCRATCH_CAP_BYTES) {
            evict = g_crypto_scratch[smallest].ptr;
            g_crypto_scratch[smallest].ptr = ptr;
            g_crypto_scratch[smallest].bytes = bytes;
        }
        pthread_mutex_unlock(&g_crypto_scratch_mu);
    }
    free(evict);
}

static void crypto_ntt_cache_fini(void);

__attribute__((destructor)) static void crypto_cpu_fini(void)
{
    pthread_mutex_lock(&g_crypto_scratch_mu);
    for (int i = 0; i < CRYPTO_SCRATCH_SLOTS; i++) {
        free(g_crypto_scratch[i].ptr);
        g_crypto_scratch[i].ptr = NULL;
        g_crypto_scratch[i].bytes = 0u;
    }
    pthread_mutex_unlock(&g_crypto_scratch_mu);
    crypto_ntt_cache_fini();
}

// ---------------------------------------------------------------------------
// Public Validators, Helpers, & Constant-Time Equality
// ---------------------------------------------------------------------------

bm_status bm_crypto_params_check(const bm_crypto_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_CRYPTO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (params->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

static uint32_t mod_pow_u32(uint32_t base, uint32_t exp, uint32_t mod)
{
    uint64_t r = 1ull;
    uint64_t b = base % mod;
    while (exp > 0u) {
        if ((exp & 1u) != 0u) {
            r = (r * b) % mod;
        }
        b = (b * b) % mod;
        exp >>= 1;
    }
    return (uint32_t)r;
}

static int is_prime_u32(uint32_t n)
{
    if (n < 2u) {
        return 0;
    }
    if ((n & 1u) == 0u) {
        return n == 2u;
    }
    static const uint32_t witnesses[3] = {2u, 7u, 61u};
    uint32_t d = n - 1u;
    uint32_t s = 0u;
    while ((d & 1u) == 0u) {
        d >>= 1;
        s++;
    }
    for (int i = 0; i < 3; i++) {
        uint32_t a = witnesses[i] % n;
        if (a == 0u) {
            continue;
        }
        uint64_t x = mod_pow_u32(a, d, n);
        if (x == 1ull || x == (uint64_t)(n - 1u)) {
            continue;
        }
        int comp = 1;
        for (uint32_t r = 1u; r < s; r++) {
            x = (x * x) % n;
            if (x == (uint64_t)(n - 1u)) {
                comp = 0;
                break;
            }
        }
        if (comp) {
            return 0;
        }
    }
    return 1;
}

bm_status bm_crypto_ntt_u32_desc_check(const bm_crypto_ntt_u32_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t n = desc->n;
    if (n < BM_CRYPTO_NTT_U32_MIN_N || n > BM_CRYPTO_NTT_U32_MAX_N ||
        (n & (n - 1u)) != 0u) {
        return BM_ERR_RANGE;
    }
    const uint32_t q = desc->q;
    if (q < 3u || q > 0x7FFFFFFFu || (q & 1u) == 0u) {
        return BM_ERR_RANGE;
    }
    if (((q - 1u) % (2u * n)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!is_prime_u32(q)) {
        return BM_ERR_ARG;
    }
    if (desc->psi < 2u || desc->psi >= q) {
        return BM_ERR_ARG;
    }
    if (mod_pow_u32(desc->psi, n, q) != q - 1u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_crypto_ntt_u32_desc_init(uint32_t n, uint32_t q, uint32_t psi,
                                      bm_crypto_ntt_u32_desc *out)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    bm_crypto_ntt_u32_desc d;
    d.n = n;
    d.q = q;
    d.psi = psi;
    d.flags = 0u;
    bm_status st = bm_crypto_ntt_u32_desc_check(&d);
    if (st != BM_OK) {
        return st;
    }
    *out = d;
    return BM_OK;
}

bm_status bm_crypto_ntt_u32_find_psi(uint32_t n, uint32_t q, uint32_t *psi_out)
{
    if (psi_out == NULL) {
        return BM_ERR_ARG;
    }
    if (n < BM_CRYPTO_NTT_U32_MIN_N || n > BM_CRYPTO_NTT_U32_MAX_N ||
        (n & (n - 1u)) != 0u) {
        return BM_ERR_RANGE;
    }
    if (q < 3u || q > 0x7FFFFFFFu || (q & 1u) == 0u) {
        return BM_ERR_RANGE;
    }
    if (((q - 1u) % (2u * n)) != 0u || !is_prime_u32(q)) {
        return BM_ERR_ARG;
    }
    const uint32_t exp = (q - 1u) / (2u * n);
    for (uint32_t g = 2u; g < q; g++) {
        uint32_t psi = mod_pow_u32(g, exp, q);
        if (psi >= 2u && mod_pow_u32(psi, n, q) == q - 1u) {
            *psi_out = psi;
            return BM_OK;
        }
    }
    return BM_ERR_ARG;
}

uint64_t bm_crypto_merkle_node_count(uint64_t n_leaves)
{
    if (n_leaves == 0ull || (n_leaves & (n_leaves - 1ull)) != 0ull) {
        return 0ull;
    }
    if (n_leaves > (UINT64_MAX >> 1)) {
        return 0ull;
    }
    return 2ull * n_leaves - 1ull;
}

int bm_crypto_ct_equal(const void *a, const void *b, size_t n_bytes)
{
    if (n_bytes == 0u) {
        return 1;
    }
    if (a == NULL || b == NULL) {
        return 0;
    }
    const volatile uint8_t *pa = (const volatile uint8_t *)a;
    const volatile uint8_t *pb = (const volatile uint8_t *)b;
    uint32_t diff = 0u;
    for (size_t i = 0u; i < n_bytes; i++) {
        diff |= (uint32_t)(pa[i] ^ pb[i]);
    }
    return (int)((diff - 1u) >> 31);
}

// ---------------------------------------------------------------------------
// Domain 1: FIPS 197 + NIST SP 800-38A / 800-38D AES-256-CTR & AES-256-GCM
// (ARMv8.2 Crypto vaeseq/vaesmcq + vmull_p64 8-Way Aggregated Karatsuba GHASH)
// ---------------------------------------------------------------------------

static const uint8_t kAesSbox[256] = {
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b,
    0xfe, 0xd7, 0xab, 0x76, 0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0,
    0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0, 0xb7, 0xfd, 0x93, 0x26,
    0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2,
    0xeb, 0x27, 0xb2, 0x75, 0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0,
    0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84, 0x53, 0xd1, 0x00, 0xed,
    0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f,
    0x50, 0x3c, 0x9f, 0xa8, 0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5,
    0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2, 0xcd, 0x0c, 0x13, 0xec,
    0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14,
    0xde, 0x5e, 0x0b, 0xdb, 0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c,
    0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79, 0xe7, 0xc8, 0x37, 0x6d,
    0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f,
    0x4b, 0xbd, 0x8b, 0x8a, 0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e,
    0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e, 0xe1, 0xf8, 0x98, 0x11,
    0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f,
    0xb0, 0x54, 0xbb, 0x16};

static inline uint32_t aes_sub_word(uint32_t w)
{
    return ((uint32_t)kAesSbox[(w >> 24) & 0xFFu] << 24) |
           ((uint32_t)kAesSbox[(w >> 16) & 0xFFu] << 16) |
           ((uint32_t)kAesSbox[(w >> 8) & 0xFFu] << 8) |
           (uint32_t)kAesSbox[w & 0xFFu];
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_aes256_expand_key(const uint8_t key[32], uint8_t rk_bytes[240])
{
    static const uint8_t rcon[8] = {0x00, 0x01, 0x02, 0x04,
                                    0x08, 0x10, 0x20, 0x40};
    uint32_t w[60];
    for (int i = 0; i < 8; i++) {
        w[i] = load_be32(key + i * 4);
    }
    for (int i = 8; i < 60; i++) {
        uint32_t t = w[i - 1];
        if ((i & 7) == 0) {
            t = aes_sub_word((t << 8) | (t >> 24)) ^
                ((uint32_t)rcon[i >> 3] << 24);
        } else if ((i & 7) == 4) {
            t = aes_sub_word(t);
        }
        w[i] = w[i - 8] ^ t;
    }
    for (int i = 0; i < 60; i++) {
        store_be32(rk_bytes + i * 4, w[i]);
    }
}

static inline void aes256_load_rk(const uint8_t rk_bytes[240],
                                  uint8x16_t rk[15])
{
    for (int r = 0; r < 15; r++) {
        rk[r] = vld1q_u8(rk_bytes + r * 16);
    }
}

static inline uint8x16_t aes256_enc_block_v(uint8x16_t s,
                                            const uint8x16_t rk[15])
{
    for (int r = 0; r < 13; r++) {
        s = vaesmcq_u8(vaeseq_u8(s, rk[r]));
    }
    s = vaeseq_u8(s, rk[13]);
    return veorq_u8(s, rk[14]);
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_aes256_enc_block(const uint8_t rk_bytes[240],
                               const uint8_t in[16], uint8_t out[16])
{
    uint8x16_t rk[15];
    aes256_load_rk(rk_bytes, rk);
    uint8x16_t v = aes256_enc_block_v(vld1q_u8(in), rk);
    vst1q_u8(out, v);
}

static inline void ctr128_add(uint64_t hi0, uint64_t lo0, uint64_t delta,
                              uint64_t *hi_out, uint64_t *lo_out)
{
    uint64_t lo = lo0 + delta;
    uint64_t hi = hi0 + (lo < lo0 ? 1ull : 0ull);
    *hi_out = hi;
    *lo_out = lo;
}

static inline uint8x16_t ctr_be128_vec(uint64_t hi, uint64_t lo)
{
    uint64x2_t v = vcombine_u64(vcreate_u64(__builtin_bswap64(hi)),
                                vcreate_u64(__builtin_bswap64(lo)));
    return vreinterpretq_u8_u64(v);
}

static void aes256_ctr_range(const uint8x16_t rk[15], uint64_t iv_hi,
                             uint64_t iv_lo, const uint8_t *in, uint8_t *out,
                             size_t byte_start, size_t byte_end)
{
    size_t pos = byte_start;
    uint64_t blk = byte_start >> 4;
    while (pos + 128u <= byte_end) {
        uint64_t h0, l0, h1, l1, h2, l2, h3, l3;
        uint64_t h4, l4, h5, l5, h6, l6, h7, l7;
        ctr128_add(iv_hi, iv_lo, blk + 0ull, &h0, &l0);
        ctr128_add(iv_hi, iv_lo, blk + 1ull, &h1, &l1);
        ctr128_add(iv_hi, iv_lo, blk + 2ull, &h2, &l2);
        ctr128_add(iv_hi, iv_lo, blk + 3ull, &h3, &l3);
        ctr128_add(iv_hi, iv_lo, blk + 4ull, &h4, &l4);
        ctr128_add(iv_hi, iv_lo, blk + 5ull, &h5, &l5);
        ctr128_add(iv_hi, iv_lo, blk + 6ull, &h6, &l6);
        ctr128_add(iv_hi, iv_lo, blk + 7ull, &h7, &l7);
        uint8x16_t s0 = ctr_be128_vec(h0, l0);
        uint8x16_t s1 = ctr_be128_vec(h1, l1);
        uint8x16_t s2 = ctr_be128_vec(h2, l2);
        uint8x16_t s3 = ctr_be128_vec(h3, l3);
        uint8x16_t s4 = ctr_be128_vec(h4, l4);
        uint8x16_t s5 = ctr_be128_vec(h5, l5);
        uint8x16_t s6 = ctr_be128_vec(h6, l6);
        uint8x16_t s7 = ctr_be128_vec(h7, l7);
        for (int r = 0; r < 13; r++) {
            const uint8x16_t k = rk[r];
            s0 = vaesmcq_u8(vaeseq_u8(s0, k));
            s1 = vaesmcq_u8(vaeseq_u8(s1, k));
            s2 = vaesmcq_u8(vaeseq_u8(s2, k));
            s3 = vaesmcq_u8(vaeseq_u8(s3, k));
            s4 = vaesmcq_u8(vaeseq_u8(s4, k));
            s5 = vaesmcq_u8(vaeseq_u8(s5, k));
            s6 = vaesmcq_u8(vaeseq_u8(s6, k));
            s7 = vaesmcq_u8(vaeseq_u8(s7, k));
        }
        const uint8x16_t k13 = rk[13];
        const uint8x16_t k14 = rk[14];
        s0 = veor3q_u8(vaeseq_u8(s0, k13), k14, vld1q_u8(in + pos + 0u));
        s1 = veor3q_u8(vaeseq_u8(s1, k13), k14, vld1q_u8(in + pos + 16u));
        s2 = veor3q_u8(vaeseq_u8(s2, k13), k14, vld1q_u8(in + pos + 32u));
        s3 = veor3q_u8(vaeseq_u8(s3, k13), k14, vld1q_u8(in + pos + 48u));
        s4 = veor3q_u8(vaeseq_u8(s4, k13), k14, vld1q_u8(in + pos + 64u));
        s5 = veor3q_u8(vaeseq_u8(s5, k13), k14, vld1q_u8(in + pos + 80u));
        s6 = veor3q_u8(vaeseq_u8(s6, k13), k14, vld1q_u8(in + pos + 96u));
        s7 = veor3q_u8(vaeseq_u8(s7, k13), k14, vld1q_u8(in + pos + 112u));
        vst1q_u8(out + pos + 0u, s0);
        vst1q_u8(out + pos + 16u, s1);
        vst1q_u8(out + pos + 32u, s2);
        vst1q_u8(out + pos + 48u, s3);
        vst1q_u8(out + pos + 64u, s4);
        vst1q_u8(out + pos + 80u, s5);
        vst1q_u8(out + pos + 96u, s6);
        vst1q_u8(out + pos + 112u, s7);
        pos += 128u;
        blk += 8ull;
    }
    while (pos < byte_end) {
        uint64_t hi, lo;
        ctr128_add(iv_hi, iv_lo, blk, &hi, &lo);
        uint8x16_t ks = aes256_enc_block_v(ctr_be128_vec(hi, lo), rk);
        const size_t rem = byte_end - pos;
        if (rem >= 16u) {
            vst1q_u8(out + pos, veorq_u8(ks, vld1q_u8(in + pos)));
            pos += 16u;
        } else {
            uint8_t ksb[16];
            vst1q_u8(ksb, ks);
            for (size_t j = 0u; j < rem; j++) {
                out[pos + j] = in[pos + j] ^ ksb[j];
            }
            pos = byte_end;
        }
        blk++;
    }
}

typedef struct aes_ctr_job {
    uint8x16_t rk[15];
    uint64_t iv_hi;
    uint64_t iv_lo;
    const uint8_t *in;
    uint8_t *out;
    size_t start_byte;
    size_t end_byte;
    uint32_t parts;
} aes_ctr_job;

static void aes_ctr_worker(void *ctx, uint32_t tid)
{
    const aes_ctr_job *j = (const aes_ctr_job *)ctx;
    const size_t total = j->end_byte - j->start_byte;
    const size_t lo =
        j->start_byte + (((total * tid) / j->parts) & ~(size_t)127u);
    const size_t hi =
        (tid + 1u == j->parts)
            ? j->end_byte
            : (j->start_byte +
               (((total * (tid + 1u)) / j->parts) & ~(size_t)127u));
    if (hi > lo) {
        aes256_ctr_range(j->rk, j->iv_hi, j->iv_lo, j->in, j->out, lo, hi);
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_aes256_ctr_slice(const uint8_t key[32], const uint8_t iv[16],
                               const uint8_t *in, uint8_t *out,
                               size_t start_byte, size_t end_byte,
                               uint32_t threads)
{
    if (end_byte <= start_byte) {
        return;
    }
    uint8_t rk_bytes[240];
    bm_cpu_crypto_aes256_expand_key(key, rk_bytes);
    aes_ctr_job job;
    aes256_load_rk(rk_bytes, job.rk);
    job.iv_hi = load_be64(iv);
    job.iv_lo = load_be64(iv + 8u);
    job.in = in;
    job.out = out;
    job.start_byte = start_byte;
    job.end_byte = end_byte;
    const size_t len = end_byte - start_byte;
    uint32_t nt = crypto_resolve_threads(threads);
    if (len < CRYPTO_AES_PAR_MIN || nt <= 1u) {
        aes256_ctr_range(job.rk, job.iv_hi, job.iv_lo, in, out, start_byte,
                         end_byte);
        return;
    }
    const size_t max_parts = len >> 12;
    if (max_parts < nt) {
        nt = (uint32_t)(max_parts > 1u ? max_parts : 1u);
    }
    job.parts = nt;
    if (nt <= 1u) {
        aes256_ctr_range(job.rk, job.iv_hi, job.iv_lo, in, out, start_byte,
                         end_byte);
    } else {
        bm_sme_pool_run(aes_ctr_worker, &job, nt);
    }
}

bm_status bm_cpu_crypto_aes256_ctr(
    const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_AES_BLOCK_BYTES], const void *in, void *out,
    size_t n_bytes, const bm_crypto_params *params)
{
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (key == NULL || iv == NULL) {
        return BM_ERR_ARG;
    }
    if (n_bytes == 0u) {
        return BM_OK;
    }
    if (in == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    if (crypto_bad_partial_overlap(in, n_bytes, out, n_bytes)) {
        return BM_ERR_ARG;
    }
    bm_cpu_crypto_aes256_ctr_slice(key, iv, (const uint8_t *)in, (uint8_t *)out,
                                   0u, n_bytes,
                                   params != NULL ? params->threads : 0u);
    return BM_OK;
}

// --- GF(2^128) GHASH (Reflected Polynomial Representation + vmull_p64) ---

typedef struct ghash128 {
    uint64_t lo;
    uint64_t hi;
} ghash128;

static inline ghash128 ghash_from_bytes(const uint8_t b[16])
{
    ghash128 g;
    g.hi = load_be64(b);
    g.lo = load_be64(b + 8u);
    return g;
}

static inline void ghash_to_bytes(ghash128 g, uint8_t b[16])
{
    store_be64(b, g.hi);
    store_be64(b + 8u, g.lo);
}

static inline uint64x2_t ghash_vload(uint8x16_t raw)
{
    uint8x16_t r = vrev64q_u8(raw);
    return vreinterpretq_u64_u8(vextq_u8(r, r, 8));
}

static inline ghash128 ghash_preshift(ghash128 h)
{
    const uint64_t mask = (uint64_t)(-(int64_t)(h.hi >> 63));
    ghash128 r;
    r.hi = ((h.hi << 1) | (h.lo >> 63)) ^ (mask & 0xC200000000000000ull);
    r.lo = (h.lo << 1) ^ (mask & 1ull);
    return r;
}

static inline uint64x2_t ghash_reduce_256(uint64x2_t lo, uint64x2_t hi)
{
    const poly64_t poly = (poly64_t)0xC200000000000000ull;
    const uint64x2_t t0 =
        vreinterpretq_u64_p128(vmull_p64((poly64_t)vgetq_lane_u64(lo, 0), poly));
    const uint64_t lo_lo = vgetq_lane_u64(lo, 0);
    const uint64_t lo_hi = vgetq_lane_u64(lo, 1) ^ vgetq_lane_u64(t0, 0);
    const uint64x2_t t1 =
        vreinterpretq_u64_p128(vmull_p64((poly64_t)lo_hi, poly));
    const uint64_t r_lo =
        vgetq_lane_u64(hi, 0) ^ lo_lo ^ vgetq_lane_u64(t0, 1) ^
        vgetq_lane_u64(t1, 0);
    const uint64_t r_hi =
        vgetq_lane_u64(hi, 1) ^ lo_hi ^ vgetq_lane_u64(t1, 1);
    return vcombine_u64(vcreate_u64(r_lo), vcreate_u64(r_hi));
}

static inline uint64x2_t ghash_mul_pre_v(uint64x2_t a, uint64x2_t h1)
{
    const poly64_t a0 = (poly64_t)vgetq_lane_u64(a, 0);
    const poly64_t a1 = (poly64_t)vgetq_lane_u64(a, 1);
    const poly64_t h0 = (poly64_t)vgetq_lane_u64(h1, 0);
    const poly64_t h1p = (poly64_t)vgetq_lane_u64(h1, 1);
    const uint64x2_t lo = vreinterpretq_u64_p128(vmull_p64(a0, h0));
    const uint64x2_t hi = vreinterpretq_u64_p128(vmull_p64(a1, h1p));
    const uint64x2_t m = veor3q_u64(
        vreinterpretq_u64_p128(vmull_p64(a0 ^ a1, h0 ^ h1p)), lo, hi);
    const uint64x2_t z = vdupq_n_u64(0ull);
    const uint64x2_t plo = veorq_u64(lo, vextq_u64(z, m, 1));
    const uint64x2_t phi = veorq_u64(hi, vextq_u64(m, z, 1));
    return ghash_reduce_256(plo, phi);
}

static inline ghash128 ghash_mul(ghash128 a, ghash128 b)
{
    const ghash128 b1 = ghash_preshift(b);
    const uint64x2_t va = vcombine_u64(vcreate_u64(a.lo), vcreate_u64(a.hi));
    const uint64x2_t vb1 = vcombine_u64(vcreate_u64(b1.lo), vcreate_u64(b1.hi));
    const uint64x2_t r = ghash_mul_pre_v(va, vb1);
    ghash128 out;
    out.lo = vgetq_lane_u64(r, 0);
    out.hi = vgetq_lane_u64(r, 1);
    return out;
}

static inline ghash128 ghash_pow(ghash128 h, uint64_t exp)
{
    ghash128 res = {0ull, 0x8000000000000000ull}; // polynomial 1 (x^0)
    ghash128 base = h;
    while (exp > 0ull) {
        if ((exp & 1ull) != 0ull) {
            res = ghash_mul(res, base);
        }
        exp >>= 1;
        if (exp > 0ull) {
            base = ghash_mul(base, base);
        }
    }
    return res;
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_ghash_mul_bytes(const uint8_t a[16], const uint8_t b[16],
                              uint8_t out[16])
{
    ghash_to_bytes(ghash_mul(ghash_from_bytes(a), ghash_from_bytes(b)), out);
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_ghash_pow_bytes(const uint8_t h[16], uint64_t exp,
                              uint8_t out[16])
{
    ghash_to_bytes(ghash_pow(ghash_from_bytes(h), exp), out);
}

typedef struct ghash_table8 {
    uint64x2_t h1[8]; // h1[k] = preshift(H^(k+1))
    poly64_t hx[8];   // h1[k].lo ^ h1[k].hi for Karatsuba
} ghash_table8;

static void ghash_table8_init(ghash128 h, ghash_table8 *tab)
{
    ghash128 cur = h;
    for (int k = 0; k < 8; k++) {
        ghash128 p = ghash_preshift(cur);
        tab->h1[k] = vcombine_u64(vcreate_u64(p.lo), vcreate_u64(p.hi));
        tab->hx[k] = (poly64_t)(p.lo ^ p.hi);
        if (k < 7) {
            cur = ghash_mul(cur, h);
        }
    }
}

static inline uint64x2_t ghash_update8(uint64x2_t acc, const uint64x2_t b[8],
                                       const ghash_table8 *t)
{
    const uint64x2_t x0 = veorq_u64(acc, b[0]);
    const poly64_t x0l = (poly64_t)vgetq_lane_u64(x0, 0);
    const poly64_t x0h = (poly64_t)vgetq_lane_u64(x0, 1);
    uint64x2_t lo = vreinterpretq_u64_p128(
        vmull_p64(x0l, (poly64_t)vgetq_lane_u64(t->h1[7], 0)));
    uint64x2_t hi = vreinterpretq_u64_p128(
        vmull_p64(x0h, (poly64_t)vgetq_lane_u64(t->h1[7], 1)));
    uint64x2_t mid =
        vreinterpretq_u64_p128(vmull_p64(x0l ^ x0h, t->hx[7]));
    for (int k = 1; k < 8; k++) {
        const uint64x2_t xk = b[k];
        const poly64_t xl = (poly64_t)vgetq_lane_u64(xk, 0);
        const poly64_t xh = (poly64_t)vgetq_lane_u64(xk, 1);
        const int hi_idx = 7 - k;
        lo = veorq_u64(
            lo, vreinterpretq_u64_p128(
                    vmull_p64(xl, (poly64_t)vgetq_lane_u64(t->h1[hi_idx], 0))));
        hi = veorq_u64(
            hi, vreinterpretq_u64_p128(
                    vmull_p64(xh, (poly64_t)vgetq_lane_u64(t->h1[hi_idx], 1))));
        mid = veorq_u64(
            mid, vreinterpretq_u64_p128(vmull_p64(xl ^ xh, t->hx[hi_idx])));
    }
    mid = veor3q_u64(mid, lo, hi);
    const uint64x2_t z = vdupq_n_u64(0ull);
    const uint64x2_t plo = veorq_u64(lo, vextq_u64(z, mid, 1));
    const uint64x2_t phi = veorq_u64(hi, vextq_u64(mid, z, 1));
    return ghash_reduce_256(plo, phi);
}

static uint64x2_t ghash_bytes_range(uint64x2_t acc, const ghash_table8 *tab,
                                    const uint8_t *data, size_t n_bytes)
{
    size_t pos = 0u;
    while (pos + 128u <= n_bytes) {
        uint64x2_t b[8];
        for (int k = 0; k < 8; k++) {
            b[k] = ghash_vload(vld1q_u8(data + pos + (size_t)k * 16u));
        }
        acc = ghash_update8(acc, b, tab);
        pos += 128u;
    }
    while (pos + 16u <= n_bytes) {
        uint64x2_t blk = ghash_vload(vld1q_u8(data + pos));
        acc = ghash_mul_pre_v(veorq_u64(acc, blk), tab->h1[0]);
        pos += 16u;
    }
    if (pos < n_bytes) {
        uint8_t pad[16];
        memset(pad, 0, sizeof pad);
        memcpy(pad, data + pos, n_bytes - pos);
        uint64x2_t blk = ghash_vload(vld1q_u8(pad));
        acc = ghash_mul_pre_v(veorq_u64(acc, blk), tab->h1[0]);
    }
    return acc;
}

static inline uint8x16_t gcm_ctr_vec(uint32_t iv0, uint32_t iv1, uint32_t iv2,
                                     uint32_t ctr)
{
    uint32_t w[4] = {iv0, iv1, iv2, __builtin_bswap32(ctr)};
    return vreinterpretq_u8_u32(vld1q_u32(w));
}

// Fused single-pass AES-256-CTR + 8-way aggregated GHASH over [start, end).
static uint64x2_t aes256_gcm_enc_range(const uint8x16_t rk[15],
                                       const ghash_table8 *tab, uint32_t iv0,
                                       uint32_t iv1, uint32_t iv2,
                                       const uint8_t *pt, uint8_t *ct,
                                       size_t byte_start, size_t byte_end)
{
    uint64x2_t acc = vdupq_n_u64(0ull);
    size_t pos = byte_start;
    uint32_t ctr = 2u + (uint32_t)(byte_start >> 4);
    while (pos + 128u <= byte_end) {
        uint8x16_t s0 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 0u);
        uint8x16_t s1 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 1u);
        uint8x16_t s2 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 2u);
        uint8x16_t s3 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 3u);
        uint8x16_t s4 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 4u);
        uint8x16_t s5 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 5u);
        uint8x16_t s6 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 6u);
        uint8x16_t s7 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 7u);
        for (int r = 0; r < 13; r++) {
            const uint8x16_t k = rk[r];
            s0 = vaesmcq_u8(vaeseq_u8(s0, k));
            s1 = vaesmcq_u8(vaeseq_u8(s1, k));
            s2 = vaesmcq_u8(vaeseq_u8(s2, k));
            s3 = vaesmcq_u8(vaeseq_u8(s3, k));
            s4 = vaesmcq_u8(vaeseq_u8(s4, k));
            s5 = vaesmcq_u8(vaeseq_u8(s5, k));
            s6 = vaesmcq_u8(vaeseq_u8(s6, k));
            s7 = vaesmcq_u8(vaeseq_u8(s7, k));
        }
        const uint8x16_t k13 = rk[13];
        const uint8x16_t k14 = rk[14];
        s0 = veor3q_u8(vaeseq_u8(s0, k13), k14, vld1q_u8(pt + pos + 0u));
        s1 = veor3q_u8(vaeseq_u8(s1, k13), k14, vld1q_u8(pt + pos + 16u));
        s2 = veor3q_u8(vaeseq_u8(s2, k13), k14, vld1q_u8(pt + pos + 32u));
        s3 = veor3q_u8(vaeseq_u8(s3, k13), k14, vld1q_u8(pt + pos + 48u));
        s4 = veor3q_u8(vaeseq_u8(s4, k13), k14, vld1q_u8(pt + pos + 64u));
        s5 = veor3q_u8(vaeseq_u8(s5, k13), k14, vld1q_u8(pt + pos + 80u));
        s6 = veor3q_u8(vaeseq_u8(s6, k13), k14, vld1q_u8(pt + pos + 96u));
        s7 = veor3q_u8(vaeseq_u8(s7, k13), k14, vld1q_u8(pt + pos + 112u));
        vst1q_u8(ct + pos + 0u, s0);
        vst1q_u8(ct + pos + 16u, s1);
        vst1q_u8(ct + pos + 32u, s2);
        vst1q_u8(ct + pos + 48u, s3);
        vst1q_u8(ct + pos + 64u, s4);
        vst1q_u8(ct + pos + 80u, s5);
        vst1q_u8(ct + pos + 96u, s6);
        vst1q_u8(ct + pos + 112u, s7);
        uint64x2_t b[8] = {ghash_vload(s0), ghash_vload(s1), ghash_vload(s2),
                           ghash_vload(s3), ghash_vload(s4), ghash_vload(s5),
                           ghash_vload(s6), ghash_vload(s7)};
        acc = ghash_update8(acc, b, tab);
        pos += 128u;
        ctr += 8u;
    }
    while (pos < byte_end) {
        uint8x16_t ks =
            aes256_enc_block_v(gcm_ctr_vec(iv0, iv1, iv2, ctr), rk);
        const size_t rem = byte_end - pos;
        if (rem >= 16u) {
            uint8x16_t c = veorq_u8(ks, vld1q_u8(pt + pos));
            vst1q_u8(ct + pos, c);
            acc = ghash_mul_pre_v(veorq_u64(acc, ghash_vload(c)), tab->h1[0]);
            pos += 16u;
        } else {
            uint8_t ksb[16];
            uint8_t pad[16];
            vst1q_u8(ksb, ks);
            memset(pad, 0, sizeof pad);
            for (size_t j = 0u; j < rem; j++) {
                uint8_t cb = pt[pos + j] ^ ksb[j];
                ct[pos + j] = cb;
                pad[j] = cb;
            }
            acc = ghash_mul_pre_v(veorq_u64(acc, ghash_vload(vld1q_u8(pad))),
                                  tab->h1[0]);
            pos = byte_end;
        }
        ctr++;
    }
    return acc;
}

static void aes256_gcm_ctr_only_range(const uint8x16_t rk[15], uint32_t iv0,
                                      uint32_t iv1, uint32_t iv2,
                                      const uint8_t *in, uint8_t *out,
                                      size_t byte_start, size_t byte_end)
{
    size_t pos = byte_start;
    uint32_t ctr = 2u + (uint32_t)(byte_start >> 4);
    while (pos + 128u <= byte_end) {
        uint8x16_t s0 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 0u);
        uint8x16_t s1 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 1u);
        uint8x16_t s2 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 2u);
        uint8x16_t s3 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 3u);
        uint8x16_t s4 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 4u);
        uint8x16_t s5 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 5u);
        uint8x16_t s6 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 6u);
        uint8x16_t s7 = gcm_ctr_vec(iv0, iv1, iv2, ctr + 7u);
        for (int r = 0; r < 13; r++) {
            const uint8x16_t k = rk[r];
            s0 = vaesmcq_u8(vaeseq_u8(s0, k));
            s1 = vaesmcq_u8(vaeseq_u8(s1, k));
            s2 = vaesmcq_u8(vaeseq_u8(s2, k));
            s3 = vaesmcq_u8(vaeseq_u8(s3, k));
            s4 = vaesmcq_u8(vaeseq_u8(s4, k));
            s5 = vaesmcq_u8(vaeseq_u8(s5, k));
            s6 = vaesmcq_u8(vaeseq_u8(s6, k));
            s7 = vaesmcq_u8(vaeseq_u8(s7, k));
        }
        const uint8x16_t k13 = rk[13];
        const uint8x16_t k14 = rk[14];
        vst1q_u8(out + pos + 0u,
                 veor3q_u8(vaeseq_u8(s0, k13), k14, vld1q_u8(in + pos + 0u)));
        vst1q_u8(out + pos + 16u,
                 veor3q_u8(vaeseq_u8(s1, k13), k14, vld1q_u8(in + pos + 16u)));
        vst1q_u8(out + pos + 32u,
                 veor3q_u8(vaeseq_u8(s2, k13), k14, vld1q_u8(in + pos + 32u)));
        vst1q_u8(out + pos + 48u,
                 veor3q_u8(vaeseq_u8(s3, k13), k14, vld1q_u8(in + pos + 48u)));
        vst1q_u8(out + pos + 64u,
                 veor3q_u8(vaeseq_u8(s4, k13), k14, vld1q_u8(in + pos + 64u)));
        vst1q_u8(out + pos + 80u,
                 veor3q_u8(vaeseq_u8(s5, k13), k14, vld1q_u8(in + pos + 80u)));
        vst1q_u8(out + pos + 96u,
                 veor3q_u8(vaeseq_u8(s6, k13), k14, vld1q_u8(in + pos + 96u)));
        vst1q_u8(out + pos + 112u,
                 veor3q_u8(vaeseq_u8(s7, k13), k14, vld1q_u8(in + pos + 112u)));
        pos += 128u;
        ctr += 8u;
    }
    while (pos < byte_end) {
        uint8x16_t ks =
            aes256_enc_block_v(gcm_ctr_vec(iv0, iv1, iv2, ctr), rk);
        const size_t rem = byte_end - pos;
        if (rem >= 16u) {
            vst1q_u8(out + pos, veorq_u8(ks, vld1q_u8(in + pos)));
            pos += 16u;
        } else {
            uint8_t ksb[16];
            vst1q_u8(ksb, ks);
            for (size_t j = 0u; j < rem; j++) {
                out[pos + j] = in[pos + j] ^ ksb[j];
            }
            pos = byte_end;
        }
        ctr++;
    }
}

typedef struct gcm_par_job {
    uint8x16_t rk[15];
    ghash_table8 tab;
    uint32_t iv0;
    uint32_t iv1;
    uint32_t iv2;
    const uint8_t *in;
    uint8_t *out;
    size_t start_byte;
    size_t end_byte;
    uint32_t parts;
    int mode; // 0 = enc+ghash, 1 = ghash only, 2 = ctr only
    ghash128 part_hash[BM_CRYPTO_MAX_THREADS];
    uint64_t part_blocks[BM_CRYPTO_MAX_THREADS];
} gcm_par_job;

static void gcm_par_worker(void *ctx, uint32_t tid)
{
    gcm_par_job *j = (gcm_par_job *)ctx;
    const size_t total = j->end_byte - j->start_byte;
    const size_t lo =
        j->start_byte + (((total * tid) / j->parts) & ~(size_t)127u);
    const size_t hi =
        (tid + 1u == j->parts)
            ? j->end_byte
            : (j->start_byte +
               (((total * (tid + 1u)) / j->parts) & ~(size_t)127u));
    const size_t len = hi > lo ? (hi - lo) : 0u;
    j->part_blocks[tid] = (len + 15u) >> 4;
    if (len == 0u) {
        j->part_hash[tid].lo = 0ull;
        j->part_hash[tid].hi = 0ull;
        return;
    }
    if (j->mode == 0) {
        uint64x2_t acc = aes256_gcm_enc_range(j->rk, &j->tab, j->iv0, j->iv1,
                                              j->iv2, j->in, j->out, lo, hi);
        j->part_hash[tid].lo = vgetq_lane_u64(acc, 0);
        j->part_hash[tid].hi = vgetq_lane_u64(acc, 1);
    } else if (j->mode == 1) {
        uint64x2_t acc =
            ghash_bytes_range(vdupq_n_u64(0ull), &j->tab, j->in + lo, len);
        j->part_hash[tid].lo = vgetq_lane_u64(acc, 0);
        j->part_hash[tid].hi = vgetq_lane_u64(acc, 1);
    } else {
        aes256_gcm_ctr_only_range(j->rk, j->iv0, j->iv1, j->iv2, j->in, j->out,
                                  lo, hi);
    }
}

static ghash128 gcm_run_slice_internal(const uint8x16_t rk[15], ghash128 h,
                                       const ghash_table8 *tab, uint32_t iv0,
                                       uint32_t iv1, uint32_t iv2,
                                       const uint8_t *in, uint8_t *out,
                                       size_t start_byte, size_t end_byte,
                                       uint32_t threads, int mode)
{
    ghash128 zero = {0ull, 0ull};
    if (end_byte <= start_byte) {
        return zero;
    }
    const size_t len = end_byte - start_byte;
    uint32_t nt = crypto_resolve_threads(threads);
    if (len < CRYPTO_AES_PAR_MIN || nt <= 1u) {
        if (mode == 0) {
            uint64x2_t a = aes256_gcm_enc_range(rk, tab, iv0, iv1, iv2, in, out,
                                                start_byte, end_byte);
            ghash128 g = {vgetq_lane_u64(a, 0), vgetq_lane_u64(a, 1)};
            return g;
        }
        if (mode == 1) {
            uint64x2_t a =
                ghash_bytes_range(vdupq_n_u64(0ull), tab, in + start_byte, len);
            ghash128 g = {vgetq_lane_u64(a, 0), vgetq_lane_u64(a, 1)};
            return g;
        }
        aes256_gcm_ctr_only_range(rk, iv0, iv1, iv2, in, out, start_byte,
                                  end_byte);
        return zero;
    }
    const size_t max_parts = len >> 12;
    if (max_parts < nt) {
        nt = (uint32_t)(max_parts > 1u ? max_parts : 1u);
    }
    gcm_par_job job;
    memcpy(job.rk, rk, sizeof job.rk);
    job.tab = *tab;
    job.iv0 = iv0;
    job.iv1 = iv1;
    job.iv2 = iv2;
    job.in = in;
    job.out = out;
    job.start_byte = start_byte;
    job.end_byte = end_byte;
    job.parts = nt;
    job.mode = mode;
    bm_sme_pool_run(gcm_par_worker, &job, nt);
    if (mode == 2) {
        return zero;
    }
    ghash128 acc = zero;
    for (uint32_t t = 0u; t < nt; t++) {
        if (job.part_blocks[t] == 0ull) {
            continue;
        }
        if (acc.lo != 0ull || acc.hi != 0ull) {
            acc = ghash_mul(acc, ghash_pow(h, job.part_blocks[t]));
        }
        acc.lo ^= job.part_hash[t].lo;
        acc.hi ^= job.part_hash[t].hi;
    }
    return acc;
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_aes256_gcm_slice(const uint8_t key[32], const uint8_t iv[12],
                               const uint8_t *in, uint8_t *out,
                               size_t start_byte, size_t end_byte, int mode,
                               uint32_t threads, uint8_t ghash_out[16])
{
    uint8_t rk_bytes[240];
    bm_cpu_crypto_aes256_expand_key(key, rk_bytes);
    uint8x16_t rk[15];
    aes256_load_rk(rk_bytes, rk);
    uint8_t h_bytes[16];
    vst1q_u8(h_bytes, aes256_enc_block_v(vdupq_n_u8(0u), rk));
    ghash128 h = ghash_from_bytes(h_bytes);
    ghash_table8 tab;
    ghash_table8_init(h, &tab);
    uint32_t iv0, iv1, iv2;
    memcpy(&iv0, iv + 0u, 4u);
    memcpy(&iv1, iv + 4u, 4u);
    memcpy(&iv2, iv + 8u, 4u);
    ghash128 g = gcm_run_slice_internal(rk, h, &tab, iv0, iv1, iv2, in, out,
                                        start_byte, end_byte, threads, mode);
    if (ghash_out != NULL) {
        ghash_to_bytes(g, ghash_out);
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_aes256_gcm_finalize_tag(const uint8_t key[32],
                                      const uint8_t iv[12], const uint8_t *aad,
                                      size_t aad_bytes,
                                      const uint8_t ct_ghash[16],
                                      size_t ct_bytes, uint8_t tag_out[16])
{
    uint8_t rk_bytes[240];
    bm_cpu_crypto_aes256_expand_key(key, rk_bytes);
    uint8x16_t rk[15];
    aes256_load_rk(rk_bytes, rk);
    uint8_t h_bytes[16];
    vst1q_u8(h_bytes, aes256_enc_block_v(vdupq_n_u8(0u), rk));
    ghash128 h = ghash_from_bytes(h_bytes);
    ghash_table8 tab;
    ghash_table8_init(h, &tab);
    uint64x2_t acc = vdupq_n_u64(0ull);
    if (aad_bytes > 0u) {
        acc = ghash_bytes_range(acc, &tab, aad, aad_bytes);
    }
    ghash128 g = {vgetq_lane_u64(acc, 0), vgetq_lane_u64(acc, 1)};
    const uint64_t ct_blocks = (ct_bytes + 15u) >> 4;
    if (ct_blocks > 0ull) {
        if (g.lo != 0ull || g.hi != 0ull) {
            g = ghash_mul(g, ghash_pow(h, ct_blocks));
        }
        ghash128 cg = ghash_from_bytes(ct_ghash);
        g.lo ^= cg.lo;
        g.hi ^= cg.hi;
    }
    uint8_t len_blk[16];
    store_be64(len_blk, (uint64_t)aad_bytes * 8ull);
    store_be64(len_blk + 8u, (uint64_t)ct_bytes * 8ull);
    uint64x2_t gv = vcombine_u64(vcreate_u64(g.lo), vcreate_u64(g.hi));
    gv = ghash_mul_pre_v(veorq_u64(gv, ghash_vload(vld1q_u8(len_blk))),
                         tab.h1[0]);
    ghash128 fin = {vgetq_lane_u64(gv, 0), vgetq_lane_u64(gv, 1)};
    uint8_t s_bytes[16];
    ghash_to_bytes(fin, s_bytes);
    uint32_t iv0, iv1, iv2;
    memcpy(&iv0, iv + 0u, 4u);
    memcpy(&iv1, iv + 4u, 4u);
    memcpy(&iv2, iv + 8u, 4u);
    uint8x16_t j0_enc = aes256_enc_block_v(gcm_ctr_vec(iv0, iv1, iv2, 1u), rk);
    vst1q_u8(tag_out, veorq_u8(vld1q_u8(s_bytes), j0_enc));
}

bm_status bm_cpu_crypto_aes256_gcm_enc(
    const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_GCM_IV_BYTES], const void *aad, size_t aad_bytes,
    const void *pt, void *ct, size_t n_bytes,
    uint8_t tag_out[BM_CRYPTO_GCM_TAG_BYTES], const bm_crypto_params *params)
{
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (key == NULL || iv == NULL || tag_out == NULL) {
        return BM_ERR_ARG;
    }
    if (aad_bytes > 0u && aad == NULL) {
        return BM_ERR_ARG;
    }
    if (n_bytes > 0u && (pt == NULL || ct == NULL)) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)n_bytes > (((1ull << 32) - 2ull) * 16ull)) {
        return BM_ERR_RANGE;
    }
    if (crypto_bad_partial_overlap(pt, n_bytes, ct, n_bytes) ||
        crypto_ranges_overlap(aad, aad_bytes, ct, n_bytes) ||
        crypto_ranges_overlap(tag_out, BM_CRYPTO_GCM_TAG_BYTES, ct, n_bytes)) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    uint8_t ct_ghash[16];
    memset(ct_ghash, 0, sizeof ct_ghash);
    if (n_bytes > 0u) {
        bm_cpu_crypto_aes256_gcm_slice(key, iv, (const uint8_t *)pt,
                                       (uint8_t *)ct, 0u, n_bytes, 0, threads,
                                       ct_ghash);
    }
    bm_cpu_crypto_aes256_gcm_finalize_tag(key, iv, (const uint8_t *)aad,
                                          aad_bytes, ct_ghash, n_bytes,
                                          tag_out);
    return BM_OK;
}

bm_status bm_cpu_crypto_aes256_gcm_dec(
    const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_GCM_IV_BYTES], const void *aad, size_t aad_bytes,
    const void *ct, void *pt, size_t n_bytes,
    const uint8_t tag[BM_CRYPTO_GCM_TAG_BYTES], const bm_crypto_params *params)
{
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (key == NULL || iv == NULL || tag == NULL) {
        return BM_ERR_ARG;
    }
    if (aad_bytes > 0u && aad == NULL) {
        return BM_ERR_ARG;
    }
    if (n_bytes > 0u && (ct == NULL || pt == NULL)) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)n_bytes > (((1ull << 32) - 2ull) * 16ull)) {
        return BM_ERR_RANGE;
    }
    if (crypto_bad_partial_overlap(ct, n_bytes, pt, n_bytes) ||
        crypto_ranges_overlap(aad, aad_bytes, pt, n_bytes) ||
        crypto_ranges_overlap(tag, BM_CRYPTO_GCM_TAG_BYTES, pt, n_bytes)) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    uint8_t ct_ghash[16];
    memset(ct_ghash, 0, sizeof ct_ghash);
    if (n_bytes > 0u) {
        bm_cpu_crypto_aes256_gcm_slice(key, iv, (const uint8_t *)ct, NULL, 0u,
                                       n_bytes, 1, threads, ct_ghash);
    }
    uint8_t expected[16];
    bm_cpu_crypto_aes256_gcm_finalize_tag(key, iv, (const uint8_t *)aad,
                                          aad_bytes, ct_ghash, n_bytes,
                                          expected);
    if (!bm_crypto_ct_equal(expected, tag, BM_CRYPTO_GCM_TAG_BYTES)) {
        return BM_ERR_ARG;
    }
    if (n_bytes > 0u) {
        bm_cpu_crypto_aes256_gcm_slice(key, iv, (const uint8_t *)ct,
                                       (uint8_t *)pt, 0u, n_bytes, 2, threads,
                                       NULL);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Domain 2: RFC 8439 ChaCha20 & ChaCha20-Poly1305 AEAD
// (4-Block Transposed NEON ChaCha20 + 4-Way Radix-2^44 Associative Poly1305)
// ---------------------------------------------------------------------------

__extension__ typedef unsigned __int128 crypto_u128;

static inline uint32_t rotl32(uint32_t x, uint32_t n)
{
    return (x << n) | (x >> (32u - n));
}

static void chacha20_block_scalar(const uint32_t st[16], uint8_t out[64])
{
    uint32_t x[16];
    memcpy(x, st, sizeof x);
#define CC_QR(a, b, c, d)                                                      \
    do {                                                                       \
        x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], 16u);                         \
        x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], 12u);                         \
        x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], 8u);                          \
        x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], 7u);                          \
    } while (0)
    for (int i = 0; i < 10; i++) {
        CC_QR(0, 4, 8, 12);
        CC_QR(1, 5, 9, 13);
        CC_QR(2, 6, 10, 14);
        CC_QR(3, 7, 11, 15);
        CC_QR(0, 5, 10, 15);
        CC_QR(1, 6, 11, 12);
        CC_QR(2, 7, 8, 13);
        CC_QR(3, 4, 9, 14);
    }
#undef CC_QR
    for (int i = 0; i < 16; i++) {
        store_le32(out + i * 4, x[i] + st[i]);
    }
}

static inline uint32x4_t neon_rotl16_u32(uint32x4_t v)
{
    return vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(v)));
}

static inline uint32x4_t neon_rotl8_u32(uint32x4_t v, uint8x16_t tbl)
{
    return vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(v), tbl));
}

static inline uint32x4_t neon_rotl12_u32(uint32x4_t v)
{
    return vsriq_n_u32(vshlq_n_u32(v, 12), v, 20);
}

static inline uint32x4_t neon_rotl7_u32(uint32x4_t v)
{
    return vsriq_n_u32(vshlq_n_u32(v, 7), v, 25);
}

static inline void chacha20_4blocks_neon(const uint32_t key_w[8],
                                         const uint32_t nonce_w[3],
                                         uint32_t ctr0, const uint8_t *in,
                                         uint8_t *out)
{
    static const uint8_t kRot8Idx[16] = {3, 0, 1,  2,  7,  4,  5,  6,
                                         11, 8, 9, 10, 15, 12, 13, 14};
    const uint8x16_t rot8 = vld1q_u8(kRot8Idx);
    const uint32_t ctrs[4] = {ctr0, ctr0 + 1u, ctr0 + 2u, ctr0 + 3u};

    const uint32x4_t s0 = vdupq_n_u32(0x61707865u);
    const uint32x4_t s1 = vdupq_n_u32(0x3320646eu);
    const uint32x4_t s2 = vdupq_n_u32(0x79622d32u);
    const uint32x4_t s3 = vdupq_n_u32(0x6b206574u);
    const uint32x4_t s4 = vdupq_n_u32(key_w[0]);
    const uint32x4_t s5 = vdupq_n_u32(key_w[1]);
    const uint32x4_t s6 = vdupq_n_u32(key_w[2]);
    const uint32x4_t s7 = vdupq_n_u32(key_w[3]);
    const uint32x4_t s8 = vdupq_n_u32(key_w[4]);
    const uint32x4_t s9 = vdupq_n_u32(key_w[5]);
    const uint32x4_t s10 = vdupq_n_u32(key_w[6]);
    const uint32x4_t s11 = vdupq_n_u32(key_w[7]);
    const uint32x4_t s12 = vld1q_u32(ctrs);
    const uint32x4_t s13 = vdupq_n_u32(nonce_w[0]);
    const uint32x4_t s14 = vdupq_n_u32(nonce_w[1]);
    const uint32x4_t s15 = vdupq_n_u32(nonce_w[2]);

    uint32x4_t x0 = s0, x1 = s1, x2 = s2, x3 = s3;
    uint32x4_t x4 = s4, x5 = s5, x6 = s6, x7 = s7;
    uint32x4_t x8 = s8, x9 = s9, x10 = s10, x11 = s11;
    uint32x4_t x12 = s12, x13 = s13, x14 = s14, x15 = s15;

#define NEON_QR(a, b, c, d)                                                    \
    do {                                                                       \
        a = vaddq_u32(a, b); d = neon_rotl16_u32(veorq_u32(d, a));             \
        c = vaddq_u32(c, d); b = neon_rotl12_u32(veorq_u32(b, c));             \
        a = vaddq_u32(a, b); d = neon_rotl8_u32(veorq_u32(d, a), rot8);        \
        c = vaddq_u32(c, d); b = neon_rotl7_u32(veorq_u32(b, c));              \
    } while (0)

    for (int r = 0; r < 10; r++) {
        NEON_QR(x0, x4, x8, x12);
        NEON_QR(x1, x5, x9, x13);
        NEON_QR(x2, x6, x10, x14);
        NEON_QR(x3, x7, x11, x15);
        NEON_QR(x0, x5, x10, x15);
        NEON_QR(x1, x6, x11, x12);
        NEON_QR(x2, x7, x8, x13);
        NEON_QR(x3, x4, x9, x14);
    }
#undef NEON_QR

    x0 = vaddq_u32(x0, s0); x1 = vaddq_u32(x1, s1);
    x2 = vaddq_u32(x2, s2); x3 = vaddq_u32(x3, s3);
    x4 = vaddq_u32(x4, s4); x5 = vaddq_u32(x5, s5);
    x6 = vaddq_u32(x6, s6); x7 = vaddq_u32(x7, s7);
    x8 = vaddq_u32(x8, s8); x9 = vaddq_u32(x9, s9);
    x10 = vaddq_u32(x10, s10); x11 = vaddq_u32(x11, s11);
    x12 = vaddq_u32(x12, s12); x13 = vaddq_u32(x13, s13);
    x14 = vaddq_u32(x14, s14); x15 = vaddq_u32(x15, s15);

#define TRANSPOSE_XOR_4X4(v0, v1, v2, v3, off)                                 \
    do {                                                                       \
        uint32x4_t t0 = vtrn1q_u32(v0, v1);                                    \
        uint32x4_t t1 = vtrn2q_u32(v0, v1);                                    \
        uint32x4_t t2 = vtrn1q_u32(v2, v3);                                    \
        uint32x4_t t3 = vtrn2q_u32(v2, v3);                                    \
        uint64x2_t r0 =                                                        \
            vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2));  \
        uint64x2_t r1 =                                                        \
            vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3));  \
        uint64x2_t r2 =                                                        \
            vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2));  \
        uint64x2_t r3 =                                                        \
            vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3));  \
        vst1q_u8(out + 0u + (off),                                             \
                 veorq_u8(vreinterpretq_u8_u64(r0), vld1q_u8(in + 0u + (off))));\
        vst1q_u8(out + 64u + (off),                                            \
                 veorq_u8(vreinterpretq_u8_u64(r1), vld1q_u8(in + 64u + (off))));\
        vst1q_u8(out + 128u + (off),                                           \
                 veorq_u8(vreinterpretq_u8_u64(r2), vld1q_u8(in + 128u + (off))));\
        vst1q_u8(out + 192u + (off),                                           \
                 veorq_u8(vreinterpretq_u8_u64(r3), vld1q_u8(in + 192u + (off))));\
    } while (0)

    TRANSPOSE_XOR_4X4(x0, x1, x2, x3, 0u);
    TRANSPOSE_XOR_4X4(x4, x5, x6, x7, 16u);
    TRANSPOSE_XOR_4X4(x8, x9, x10, x11, 32u);
    TRANSPOSE_XOR_4X4(x12, x13, x14, x15, 48u);
#undef TRANSPOSE_XOR_4X4
}

static void chacha20_xor_range(const uint32_t key_w[8],
                               const uint32_t nonce_w[3], uint32_t init_ctr,
                               const uint8_t *in, uint8_t *out,
                               size_t byte_start, size_t byte_end)
{
    size_t pos = byte_start;
    uint32_t ctr = init_ctr + (uint32_t)(byte_start >> 6);
    while (pos + 256u <= byte_end) {
        chacha20_4blocks_neon(key_w, nonce_w, ctr, in + pos, out + pos);
        pos += 256u;
        ctr += 4u;
    }
    uint32_t st[16] = {0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
                       key_w[0],    key_w[1],    key_w[2],    key_w[3],
                       key_w[4],    key_w[5],    key_w[6],    key_w[7],
                       ctr,         nonce_w[0],  nonce_w[1],  nonce_w[2]};
    while (pos < byte_end) {
        uint8_t ks[64];
        st[12] = ctr++;
        chacha20_block_scalar(st, ks);
        const size_t rem = byte_end - pos;
        const size_t take = rem < 64u ? rem : 64u;
        for (size_t j = 0u; j < take; j++) {
            out[pos + j] = in[pos + j] ^ ks[j];
        }
        pos += take;
    }
}

typedef struct chacha_job {
    uint32_t key_w[8];
    uint32_t nonce_w[3];
    uint32_t init_ctr;
    const uint8_t *in;
    uint8_t *out;
    size_t start_byte;
    size_t end_byte;
    uint32_t parts;
} chacha_job;

static void chacha_worker(void *ctx, uint32_t tid)
{
    const chacha_job *j = (const chacha_job *)ctx;
    const size_t total = j->end_byte - j->start_byte;
    const size_t lo =
        j->start_byte + (((total * tid) / j->parts) & ~(size_t)255u);
    const size_t hi =
        (tid + 1u == j->parts)
            ? j->end_byte
            : (j->start_byte +
               (((total * (tid + 1u)) / j->parts) & ~(size_t)255u));
    if (hi > lo) {
        chacha20_xor_range(j->key_w, j->nonce_w, j->init_ctr, j->in, j->out, lo,
                           hi);
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_chacha20_slice(const uint8_t key[32], const uint8_t nonce[12],
                             uint32_t counter, const uint8_t *in, uint8_t *out,
                             size_t start_byte, size_t end_byte,
                             uint32_t threads)
{
    if (end_byte <= start_byte) {
        return;
    }
    chacha_job job;
    for (int i = 0; i < 8; i++) {
        job.key_w[i] = load_le32(key + i * 4);
    }
    for (int i = 0; i < 3; i++) {
        job.nonce_w[i] = load_le32(nonce + i * 4);
    }
    job.init_ctr = counter;
    job.in = in;
    job.out = out;
    job.start_byte = start_byte;
    job.end_byte = end_byte;
    const size_t len = end_byte - start_byte;
    uint32_t nt = crypto_resolve_threads(threads);
    if (len < CRYPTO_CHACHA_PAR_MIN || nt <= 1u) {
        chacha20_xor_range(job.key_w, job.nonce_w, counter, in, out, start_byte,
                           end_byte);
        return;
    }
    const size_t max_parts = len >> 12;
    if (max_parts < nt) {
        nt = (uint32_t)(max_parts > 1u ? max_parts : 1u);
    }
    job.parts = nt;
    if (nt <= 1u) {
        chacha20_xor_range(job.key_w, job.nonce_w, counter, in, out, start_byte,
                           end_byte);
    } else {
        bm_sme_pool_run(chacha_worker, &job, nt);
    }
}

bm_status bm_cpu_crypto_chacha20(
    const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], uint32_t counter,
    const void *in, void *out, size_t n_bytes, const bm_crypto_params *params)
{
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (key == NULL || nonce == NULL) {
        return BM_ERR_ARG;
    }
    if (n_bytes == 0u) {
        return BM_OK;
    }
    if (in == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    if (crypto_bad_partial_overlap(in, n_bytes, out, n_bytes)) {
        return BM_ERR_ARG;
    }
    bm_cpu_crypto_chacha20_slice(key, nonce, counter, (const uint8_t *)in,
                                 (uint8_t *)out, 0u, n_bytes,
                                 params != NULL ? params->threads : 0u);
    return BM_OK;
}

// --- Poly1305 Radix-2^44 Associative Field Arithmetic mod (2^130 - 5) ---

#define POLY_M44 0x00000FFFFFFFFFFFull
#define POLY_M42 0x000003FFFFFFFFFFull

typedef struct poly44 {
    uint64_t h0;
    uint64_t h1;
    uint64_t h2;
} poly44;

typedef struct poly44_key {
    uint64_t r0, r1, r2;
    uint64_t s1, s2; // 20*r1, 20*r2
} poly44_key;

static inline poly44 poly44_carry(crypto_u128 d0, crypto_u128 d1, crypto_u128 d2)
{
    uint64_t c = (uint64_t)(d0 >> 44);
    uint64_t h0 = (uint64_t)d0 & POLY_M44;
    d1 += c;
    c = (uint64_t)(d1 >> 44);
    uint64_t h1 = (uint64_t)d1 & POLY_M44;
    d2 += c;
    c = (uint64_t)(d2 >> 42);
    uint64_t h2 = (uint64_t)d2 & POLY_M42;
    h0 += c * 5ull;
    c = h0 >> 44;
    h0 &= POLY_M44;
    h1 += c;
    poly44 r = {h0, h1, h2};
    return r;
}

static inline poly44 poly44_canonical(poly44 h)
{
    uint64_t c = h.h1 >> 44;
    h.h1 &= POLY_M44;
    h.h2 += c;
    c = h.h2 >> 42;
    h.h2 &= POLY_M42;
    h.h0 += c * 5ull;
    c = h.h0 >> 44;
    h.h0 &= POLY_M44;
    h.h1 += c;
    c = h.h1 >> 44;
    h.h1 &= POLY_M44;
    h.h2 += c;
    c = h.h2 >> 42;
    h.h2 &= POLY_M42;
    h.h0 += c * 5ull;

    uint64_t g0 = h.h0 + 5ull;
    c = g0 >> 44;
    g0 &= POLY_M44;
    uint64_t g1 = h.h1 + c;
    c = g1 >> 44;
    g1 &= POLY_M44;
    uint64_t g2 = h.h2 + c - (1ull << 42);
    const uint64_t mask = (g2 >> 63) - 1ull;
    poly44 out;
    out.h0 = (h.h0 & ~mask) | (g0 & mask);
    out.h1 = (h.h1 & ~mask) | (g1 & mask);
    out.h2 = (h.h2 & ~mask) | (g2 & mask);
    return out;
}

static inline poly44 poly44_add(poly44 a, poly44 b)
{
    return poly44_carry((crypto_u128)a.h0 + b.h0, (crypto_u128)a.h1 + b.h1,
                        (crypto_u128)a.h2 + b.h2);
}

static inline poly44 poly44_mul_key(poly44 a, const poly44_key *k)
{
    const crypto_u128 d0 = (crypto_u128)a.h0 * k->r0 +
                           (crypto_u128)a.h1 * k->s2 +
                           (crypto_u128)a.h2 * k->s1;
    const crypto_u128 d1 = (crypto_u128)a.h0 * k->r1 +
                           (crypto_u128)a.h1 * k->r0 +
                           (crypto_u128)a.h2 * k->s2;
    const crypto_u128 d2 = (crypto_u128)a.h0 * k->r2 +
                           (crypto_u128)a.h1 * k->r1 +
                           (crypto_u128)a.h2 * k->r0;
    return poly44_carry(d0, d1, d2);
}

static inline poly44_key poly44_make_key(poly44 r)
{
    r = poly44_canonical(r);
    poly44_key k;
    k.r0 = r.h0;
    k.r1 = r.h1;
    k.r2 = r.h2;
    k.s1 = r.h1 * 20ull;
    k.s2 = r.h2 * 20ull;
    return k;
}

static inline poly44 poly44_mul(poly44 a, poly44 b)
{
    poly44_key bk = poly44_make_key(b);
    return poly44_mul_key(a, &bk);
}

static poly44 poly44_pow(poly44 r, uint64_t exp)
{
    poly44 res = {1ull, 0ull, 0ull};
    poly44 base = poly44_canonical(r);
    while (exp > 0ull) {
        if ((exp & 1ull) != 0ull) {
            res = poly44_mul(res, base);
        }
        exp >>= 1;
        if (exp > 0ull) {
            base = poly44_mul(base, base);
        }
    }
    return poly44_canonical(res);
}

static inline poly44 poly44_load_block16(const uint8_t b[16])
{
    const uint64_t lo = load_le64(b);
    const uint64_t hi = load_le64(b + 8u);
    poly44 m;
    m.h0 = lo & POLY_M44;
    m.h1 = ((lo >> 44) | (hi << 20)) & POLY_M44;
    m.h2 = (hi >> 24) | (1ull << 40);
    return m;
}

static void poly44_from_otk(const uint8_t otk[32], poly44 *r_out,
                            uint64_t *s_lo_out, uint64_t *s_hi_out)
{
    uint8_t rb[16];
    memcpy(rb, otk, 16u);
    rb[3] &= 15u;
    rb[7] &= 15u;
    rb[11] &= 15u;
    rb[15] &= 15u;
    rb[4] &= 252u;
    rb[8] &= 252u;
    rb[12] &= 252u;
    const uint64_t rlo = load_le64(rb);
    const uint64_t rhi = load_le64(rb + 8u);
    r_out->h0 = rlo & POLY_M44;
    r_out->h1 = ((rlo >> 44) | (rhi << 20)) & POLY_M44;
    r_out->h2 = rhi >> 24;
    *s_lo_out = load_le64(otk + 16u);
    *s_hi_out = load_le64(otk + 24u);
}

static poly44 poly44_update_bytes_padded16(poly44 h, const poly44_key rk[4],
                                           const uint8_t *data, size_t n_bytes)
{
    size_t pos = 0u;
    while (pos + 64u <= n_bytes) {
        const poly44 m0 = poly44_load_block16(data + pos + 0u);
        const poly44 m1 = poly44_load_block16(data + pos + 16u);
        const poly44 m2 = poly44_load_block16(data + pos + 32u);
        const poly44 m3 = poly44_load_block16(data + pos + 48u);
        const uint64_t a0 = h.h0 + m0.h0;
        const uint64_t a1 = h.h1 + m0.h1;
        const uint64_t a2 = h.h2 + m0.h2;
        const crypto_u128 d0 =
            (crypto_u128)a0 * rk[3].r0 + (crypto_u128)a1 * rk[3].s2 +
            (crypto_u128)a2 * rk[3].s1 + (crypto_u128)m1.h0 * rk[2].r0 +
            (crypto_u128)m1.h1 * rk[2].s2 + (crypto_u128)m1.h2 * rk[2].s1 +
            (crypto_u128)m2.h0 * rk[1].r0 + (crypto_u128)m2.h1 * rk[1].s2 +
            (crypto_u128)m2.h2 * rk[1].s1 + (crypto_u128)m3.h0 * rk[0].r0 +
            (crypto_u128)m3.h1 * rk[0].s2 + (crypto_u128)m3.h2 * rk[0].s1;
        const crypto_u128 d1 =
            (crypto_u128)a0 * rk[3].r1 + (crypto_u128)a1 * rk[3].r0 +
            (crypto_u128)a2 * rk[3].s2 + (crypto_u128)m1.h0 * rk[2].r1 +
            (crypto_u128)m1.h1 * rk[2].r0 + (crypto_u128)m1.h2 * rk[2].s2 +
            (crypto_u128)m2.h0 * rk[1].r1 + (crypto_u128)m2.h1 * rk[1].r0 +
            (crypto_u128)m2.h2 * rk[1].s2 + (crypto_u128)m3.h0 * rk[0].r1 +
            (crypto_u128)m3.h1 * rk[0].r0 + (crypto_u128)m3.h2 * rk[0].s2;
        const crypto_u128 d2 =
            (crypto_u128)a0 * rk[3].r2 + (crypto_u128)a1 * rk[3].r1 +
            (crypto_u128)a2 * rk[3].r0 + (crypto_u128)m1.h0 * rk[2].r2 +
            (crypto_u128)m1.h1 * rk[2].r1 + (crypto_u128)m1.h2 * rk[2].r0 +
            (crypto_u128)m2.h0 * rk[1].r2 + (crypto_u128)m2.h1 * rk[1].r1 +
            (crypto_u128)m2.h2 * rk[1].r0 + (crypto_u128)m3.h0 * rk[0].r2 +
            (crypto_u128)m3.h1 * rk[0].r1 + (crypto_u128)m3.h2 * rk[0].r0;
        h = poly44_carry(d0, d1, d2);
        pos += 64u;
    }
    while (pos + 16u <= n_bytes) {
        const poly44 m = poly44_load_block16(data + pos);
        poly44 a = {h.h0 + m.h0, h.h1 + m.h1, h.h2 + m.h2};
        h = poly44_mul_key(a, &rk[0]);
        pos += 16u;
    }
    if (pos < n_bytes) {
        uint8_t pad[16];
        memset(pad, 0, sizeof pad);
        memcpy(pad, data + pos, n_bytes - pos);
        const poly44 m = poly44_load_block16(pad);
        poly44 a = {h.h0 + m.h0, h.h1 + m.h1, h.h2 + m.h2};
        h = poly44_mul_key(a, &rk[0]);
    }
    return h;
}

static void poly44_make_powers4(poly44 r, poly44_key rk[4])
{
    poly44 cur = poly44_canonical(r);
    for (int i = 0; i < 4; i++) {
        rk[i] = poly44_make_key(cur);
        if (i < 3) {
            cur = poly44_mul_key(cur, &rk[0]);
        }
    }
}

static void chacha20_otk(const uint8_t key[32], const uint8_t nonce[12],
                         uint8_t otk[32])
{
    uint32_t st[16] = {0x61707865u,
                       0x3320646eu,
                       0x79622d32u,
                       0x6b206574u,
                       load_le32(key + 0u),
                       load_le32(key + 4u),
                       load_le32(key + 8u),
                       load_le32(key + 12u),
                       load_le32(key + 16u),
                       load_le32(key + 20u),
                       load_le32(key + 24u),
                       load_le32(key + 28u),
                       0u,
                       load_le32(nonce + 0u),
                       load_le32(nonce + 4u),
                       load_le32(nonce + 8u)};
    uint8_t blk0[64];
    chacha20_block_scalar(st, blk0);
    memcpy(otk, blk0, 32u);
}

typedef struct cc_aead_job {
    uint32_t key_w[8];
    uint32_t nonce_w[3];
    poly44_key rk[4];
    const uint8_t *in;
    uint8_t *out;
    size_t start_byte;
    size_t end_byte;
    uint32_t parts;
    int mode; // 0 = enc+poly, 1 = poly only, 2 = dec only
    poly44 part_h[BM_CRYPTO_MAX_THREADS];
    uint64_t part_blocks[BM_CRYPTO_MAX_THREADS];
} cc_aead_job;

static void cc_aead_worker(void *ctx, uint32_t tid)
{
    cc_aead_job *j = (cc_aead_job *)ctx;
    const size_t total = j->end_byte - j->start_byte;
    const size_t lo =
        j->start_byte + (((total * tid) / j->parts) & ~(size_t)255u);
    const size_t hi =
        (tid + 1u == j->parts)
            ? j->end_byte
            : (j->start_byte +
               (((total * (tid + 1u)) / j->parts) & ~(size_t)255u));
    const size_t len = hi > lo ? (hi - lo) : 0u;
    j->part_blocks[tid] = (len + 15u) >> 4;
    if (len == 0u) {
        j->part_h[tid] = (poly44){0ull, 0ull, 0ull};
        return;
    }
    if (j->mode == 0) {
        // Fused L1-resident chunked ChaCha20 + Poly1305 (4 KiB strips).
        poly44 h = {0ull, 0ull, 0ull};
        size_t p = lo;
        while (p < hi) {
            size_t step = hi - p;
            if (step > 4096u) {
                step = 4096u;
            }
            chacha20_xor_range(j->key_w, j->nonce_w, 1u, j->in, j->out, p,
                               p + step);
            h = poly44_update_bytes_padded16(h, j->rk, j->out + p, step);
            p += step;
        }
        j->part_h[tid] = poly44_canonical(h);
    } else if (j->mode == 1) {
        poly44 h = {0ull, 0ull, 0ull};
        h = poly44_update_bytes_padded16(h, j->rk, j->in + lo, len);
        j->part_h[tid] = poly44_canonical(h);
    } else {
        chacha20_xor_range(j->key_w, j->nonce_w, 1u, j->in, j->out, lo, hi);
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_chacha20_poly1305_slice(const uint8_t key[32],
                                      const uint8_t nonce[12],
                                      const uint8_t *in, uint8_t *out,
                                      size_t start_byte, size_t end_byte,
                                      int mode, uint32_t threads,
                                      uint64_t poly44_out[3])
{
    if (poly44_out != NULL) {
        poly44_out[0] = 0ull;
        poly44_out[1] = 0ull;
        poly44_out[2] = 0ull;
    }
    if (end_byte <= start_byte) {
        return;
    }
    uint8_t otk[32];
    chacha20_otk(key, nonce, otk);
    poly44 r;
    uint64_t slo, shi;
    poly44_from_otk(otk, &r, &slo, &shi);
    cc_aead_job job;
    for (int i = 0; i < 8; i++) {
        job.key_w[i] = load_le32(key + i * 4);
    }
    for (int i = 0; i < 3; i++) {
        job.nonce_w[i] = load_le32(nonce + i * 4);
    }
    poly44_make_powers4(r, job.rk);
    job.in = in;
    job.out = out;
    job.start_byte = start_byte;
    job.end_byte = end_byte;
    job.mode = mode;

    const size_t len = end_byte - start_byte;
    uint32_t nt = crypto_resolve_threads(threads);
    if (len < CRYPTO_CHACHA_PAR_MIN || nt <= 1u) {
        job.parts = 1u;
        cc_aead_worker(&job, 0u);
        if (poly44_out != NULL && mode != 2) {
            poly44_out[0] = job.part_h[0].h0;
            poly44_out[1] = job.part_h[0].h1;
            poly44_out[2] = job.part_h[0].h2;
        }
        return;
    }
    const size_t max_parts = len >> 12;
    if (max_parts < nt) {
        nt = (uint32_t)(max_parts > 1u ? max_parts : 1u);
    }
    job.parts = nt;
    bm_sme_pool_run(cc_aead_worker, &job, nt);
    if (poly44_out == NULL || mode == 2) {
        return;
    }
    poly44 acc = {0ull, 0ull, 0ull};
    for (uint32_t t = 0u; t < nt; t++) {
        if (job.part_blocks[t] == 0ull) {
            continue;
        }
        if ((acc.h0 | acc.h1 | acc.h2) != 0ull) {
            acc = poly44_mul(acc, poly44_pow(r, job.part_blocks[t]));
        }
        acc = poly44_add(acc, job.part_h[t]);
    }
    acc = poly44_canonical(acc);
    poly44_out[0] = acc.h0;
    poly44_out[1] = acc.h1;
    poly44_out[2] = acc.h2;
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_poly1305_combine(const uint8_t key[32], const uint8_t nonce[12],
                               const uint64_t h1_in[3], const uint64_t h2_in[3],
                               uint64_t n_blocks2, uint64_t out[3])
{
    uint8_t otk[32];
    chacha20_otk(key, nonce, otk);
    poly44 r;
    uint64_t slo, shi;
    poly44_from_otk(otk, &r, &slo, &shi);
    poly44 h1 = {h1_in[0], h1_in[1], h1_in[2]};
    poly44 h2 = {h2_in[0], h2_in[1], h2_in[2]};
    if (n_blocks2 > 0ull && (h1.h0 | h1.h1 | h1.h2) != 0ull) {
        h1 = poly44_mul(h1, poly44_pow(r, n_blocks2));
    }
    poly44 c = poly44_canonical(poly44_add(h1, h2));
    out[0] = c.h0;
    out[1] = c.h1;
    out[2] = c.h2;
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_poly1305_finalize_tag(const uint8_t key[32],
                                    const uint8_t nonce[12], const uint8_t *aad,
                                    size_t aad_bytes, const uint64_t ct_h[3],
                                    size_t ct_bytes, uint8_t tag_out[16])
{
    uint8_t otk[32];
    chacha20_otk(key, nonce, otk);
    poly44 r;
    uint64_t slo, shi;
    poly44_from_otk(otk, &r, &slo, &shi);
    poly44_key rk[4];
    poly44_make_powers4(r, rk);
    poly44 h = {0ull, 0ull, 0ull};
    if (aad_bytes > 0u) {
        h = poly44_update_bytes_padded16(h, rk, aad, aad_bytes);
    }
    const uint64_t ct_blocks = (ct_bytes + 15u) >> 4;
    if (ct_blocks > 0ull) {
        if ((h.h0 | h.h1 | h.h2) != 0ull) {
            h = poly44_mul(h, poly44_pow(r, ct_blocks));
        }
        poly44 ch = {ct_h[0], ct_h[1], ct_h[2]};
        h = poly44_add(h, ch);
    }
    uint8_t len_blk[16];
    store_le64(len_blk, (uint64_t)aad_bytes);
    store_le64(len_blk + 8u, (uint64_t)ct_bytes);
    poly44 lm = poly44_load_block16(len_blk);
    poly44 a = {h.h0 + lm.h0, h.h1 + lm.h1, h.h2 + lm.h2};
    h = poly44_canonical(poly44_mul_key(a, &rk[0]));
    const uint64_t f0 = h.h0 | (h.h1 << 44);
    const uint64_t f1 = (h.h1 >> 20) | (h.h2 << 24);
    const crypto_u128 tag128 =
        (((crypto_u128)f0) | (((crypto_u128)f1) << 64)) +
        (((crypto_u128)slo) | (((crypto_u128)shi) << 64));
    store_le64(tag_out, (uint64_t)tag128);
    store_le64(tag_out + 8u, (uint64_t)(tag128 >> 64));
}

bm_status bm_cpu_crypto_chacha20_poly1305_enc(
    const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], const void *aad,
    size_t aad_bytes, const void *pt, void *ct, size_t n_bytes,
    uint8_t tag_out[BM_CRYPTO_POLY1305_TAG_BYTES],
    const bm_crypto_params *params)
{
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (key == NULL || nonce == NULL || tag_out == NULL) {
        return BM_ERR_ARG;
    }
    if (aad_bytes > 0u && aad == NULL) {
        return BM_ERR_ARG;
    }
    if (n_bytes > 0u && (pt == NULL || ct == NULL)) {
        return BM_ERR_ARG;
    }
    if (crypto_bad_partial_overlap(pt, n_bytes, ct, n_bytes) ||
        crypto_ranges_overlap(aad, aad_bytes, ct, n_bytes) ||
        crypto_ranges_overlap(tag_out, BM_CRYPTO_POLY1305_TAG_BYTES, ct,
                              n_bytes)) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    uint64_t ct_h[3] = {0ull, 0ull, 0ull};
    if (n_bytes > 0u) {
        bm_cpu_crypto_chacha20_poly1305_slice(key, nonce, (const uint8_t *)pt,
                                              (uint8_t *)ct, 0u, n_bytes, 0,
                                              threads, ct_h);
    }
    bm_cpu_crypto_poly1305_finalize_tag(key, nonce, (const uint8_t *)aad,
                                        aad_bytes, ct_h, n_bytes, tag_out);
    return BM_OK;
}

bm_status bm_cpu_crypto_chacha20_poly1305_dec(
    const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], const void *aad,
    size_t aad_bytes, const void *ct, void *pt, size_t n_bytes,
    const uint8_t tag[BM_CRYPTO_POLY1305_TAG_BYTES],
    const bm_crypto_params *params)
{
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (key == NULL || nonce == NULL || tag == NULL) {
        return BM_ERR_ARG;
    }
    if (aad_bytes > 0u && aad == NULL) {
        return BM_ERR_ARG;
    }
    if (n_bytes > 0u && (ct == NULL || pt == NULL)) {
        return BM_ERR_ARG;
    }
    if (crypto_bad_partial_overlap(ct, n_bytes, pt, n_bytes) ||
        crypto_ranges_overlap(aad, aad_bytes, pt, n_bytes) ||
        crypto_ranges_overlap(tag, BM_CRYPTO_POLY1305_TAG_BYTES, pt, n_bytes)) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    uint64_t ct_h[3] = {0ull, 0ull, 0ull};
    if (n_bytes > 0u) {
        bm_cpu_crypto_chacha20_poly1305_slice(key, nonce, (const uint8_t *)ct,
                                              NULL, 0u, n_bytes, 1, threads,
                                              ct_h);
    }
    uint8_t expected[16];
    bm_cpu_crypto_poly1305_finalize_tag(key, nonce, (const uint8_t *)aad,
                                        aad_bytes, ct_h, n_bytes, expected);
    if (!bm_crypto_ct_equal(expected, tag, BM_CRYPTO_POLY1305_TAG_BYTES)) {
        return BM_ERR_ARG;
    }
    if (n_bytes > 0u) {
        bm_cpu_crypto_chacha20_poly1305_slice(key, nonce, (const uint8_t *)ct,
                                              (uint8_t *)pt, 0u, n_bytes, 2,
                                              threads, NULL);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Domain 3: FIPS 180-4 Multi-Buffer SHA-256 & Binary SHA-256 Merkle Tree
// (ARMv8.2 Hardware FEAT_SHA256 vsha256hq / vsha256h2q / vsha256su0 / su1)
// ---------------------------------------------------------------------------

static const uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

static const uint32_t kSha256Iv[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u,
                                      0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                                      0x1f83d9abu, 0x5be0cd19u};

static inline void sha256_compress_block(uint32x4_t *abcd, uint32x4_t *efgh,
                                         const uint8_t blk[64])
{
    uint32x4_t s0 = *abcd;
    uint32x4_t s1 = *efgh;
    uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 0u)));
    uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16u)));
    uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32u)));
    uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48u)));
    uint32x4_t tmp, old;

#define SHA256_R4(M0, M1, M2, M3, idx, upd)                                    \
    do {                                                                       \
        tmp = vaddq_u32(M0, vld1q_u32(kSha256K + (idx)));                      \
        old = s0;                                                              \
        s0 = vsha256hq_u32(s0, s1, tmp);                                       \
        s1 = vsha256h2q_u32(s1, old, tmp);                                     \
        if (upd) {                                                             \
            M0 = vsha256su1q_u32(vsha256su0q_u32(M0, M1), M2, M3);             \
        }                                                                      \
    } while (0)

    SHA256_R4(m0, m1, m2, m3, 0, 1);
    SHA256_R4(m1, m2, m3, m0, 4, 1);
    SHA256_R4(m2, m3, m0, m1, 8, 1);
    SHA256_R4(m3, m0, m1, m2, 12, 1);
    SHA256_R4(m0, m1, m2, m3, 16, 1);
    SHA256_R4(m1, m2, m3, m0, 20, 1);
    SHA256_R4(m2, m3, m0, m1, 24, 1);
    SHA256_R4(m3, m0, m1, m2, 28, 1);
    SHA256_R4(m0, m1, m2, m3, 32, 1);
    SHA256_R4(m1, m2, m3, m0, 36, 1);
    SHA256_R4(m2, m3, m0, m1, 40, 1);
    SHA256_R4(m3, m0, m1, m2, 44, 1);
    SHA256_R4(m0, m1, m2, m3, 48, 0);
    SHA256_R4(m1, m2, m3, m0, 52, 0);
    SHA256_R4(m2, m3, m0, m1, 56, 0);
    SHA256_R4(m3, m0, m1, m2, 60, 0);
#undef SHA256_R4

    *abcd = vaddq_u32(*abcd, s0);
    *efgh = vaddq_u32(*efgh, s1);
}

static inline void sha256_compress_2x(uint32x4_t *a0, uint32x4_t *e0,
                                      const uint8_t b0[64], uint32x4_t *a1,
                                      uint32x4_t *e1, const uint8_t b1[64])
{
    uint32x4_t s0 = *a0, t0 = *e0;
    uint32x4_t s1 = *a1, t1 = *e1;
    uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(b0 + 0u)));
    uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(b0 + 16u)));
    uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(b0 + 32u)));
    uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(b0 + 48u)));
    uint32x4_t n0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(b1 + 0u)));
    uint32x4_t n1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(b1 + 16u)));
    uint32x4_t n2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(b1 + 32u)));
    uint32x4_t n3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(b1 + 48u)));

#define SHA256_2X_R4(M0, M1, M2, M3, N0, N1, N2, N3, idx, upd)                 \
    do {                                                                       \
        uint32x4_t kv = vld1q_u32(kSha256K + (idx));                           \
        uint32x4_t w0 = vaddq_u32(M0, kv);                                     \
        uint32x4_t w1 = vaddq_u32(N0, kv);                                     \
        uint32x4_t o0 = s0, o1 = s1;                                           \
        s0 = vsha256hq_u32(s0, t0, w0);                                        \
        t0 = vsha256h2q_u32(t0, o0, w0);                                       \
        s1 = vsha256hq_u32(s1, t1, w1);                                        \
        t1 = vsha256h2q_u32(t1, o1, w1);                                       \
        if (upd) {                                                             \
            M0 = vsha256su1q_u32(vsha256su0q_u32(M0, M1), M2, M3);             \
            N0 = vsha256su1q_u32(vsha256su0q_u32(N0, N1), N2, N3);             \
        }                                                                      \
    } while (0)

    SHA256_2X_R4(m0, m1, m2, m3, n0, n1, n2, n3, 0, 1);
    SHA256_2X_R4(m1, m2, m3, m0, n1, n2, n3, n0, 4, 1);
    SHA256_2X_R4(m2, m3, m0, m1, n2, n3, n0, n1, 8, 1);
    SHA256_2X_R4(m3, m0, m1, m2, n3, n0, n1, n2, 12, 1);
    SHA256_2X_R4(m0, m1, m2, m3, n0, n1, n2, n3, 16, 1);
    SHA256_2X_R4(m1, m2, m3, m0, n1, n2, n3, n0, 20, 1);
    SHA256_2X_R4(m2, m3, m0, m1, n2, n3, n0, n1, 24, 1);
    SHA256_2X_R4(m3, m0, m1, m2, n3, n0, n1, n2, 28, 1);
    SHA256_2X_R4(m0, m1, m2, m3, n0, n1, n2, n3, 32, 1);
    SHA256_2X_R4(m1, m2, m3, m0, n1, n2, n3, n0, 36, 1);
    SHA256_2X_R4(m2, m3, m0, m1, n2, n3, n0, n1, 40, 1);
    SHA256_2X_R4(m3, m0, m1, m2, n3, n0, n1, n2, 44, 1);
    SHA256_2X_R4(m0, m1, m2, m3, n0, n1, n2, n3, 48, 0);
    SHA256_2X_R4(m1, m2, m3, m0, n1, n2, n3, n0, 52, 0);
    SHA256_2X_R4(m2, m3, m0, m1, n2, n3, n0, n1, 56, 0);
    SHA256_2X_R4(m3, m0, m1, m2, n3, n0, n1, n2, 60, 0);
#undef SHA256_2X_R4

    *a0 = vaddq_u32(*a0, s0);
    *e0 = vaddq_u32(*e0, t0);
    *a1 = vaddq_u32(*a1, s1);
    *e1 = vaddq_u32(*e1, t1);
}

static void sha256_one(const uint8_t *data, size_t len, uint8_t out[32])
{
    uint32x4_t abcd = vld1q_u32(kSha256Iv);
    uint32x4_t efgh = vld1q_u32(kSha256Iv + 4u);
    size_t pos = 0u;
    while (pos + 64u <= len) {
        sha256_compress_block(&abcd, &efgh, data + pos);
        pos += 64u;
    }
    uint8_t tail[128];
    memset(tail, 0, sizeof tail);
    const size_t rem = len - pos;
    if (rem > 0u) {
        memcpy(tail, data + pos, rem);
    }
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem >= 56u) ? 2u : 1u;
    store_be64(tail + pad_blocks * 64u - 8u, (uint64_t)len * 8ull);
    sha256_compress_block(&abcd, &efgh, tail);
    if (pad_blocks == 2u) {
        sha256_compress_block(&abcd, &efgh, tail + 64u);
    }
    vst1q_u8(out, vrev32q_u8(vreinterpretq_u8_u32(abcd)));
    vst1q_u8(out + 16u, vrev32q_u8(vreinterpretq_u8_u32(efgh)));
}

static void sha256_pair_same_len(const uint8_t *d0, const uint8_t *d1,
                                 size_t len, uint8_t o0[32], uint8_t o1[32])
{
    uint32x4_t a0 = vld1q_u32(kSha256Iv);
    uint32x4_t e0 = vld1q_u32(kSha256Iv + 4u);
    uint32x4_t a1 = a0;
    uint32x4_t e1 = e0;
    size_t pos = 0u;
    while (pos + 64u <= len) {
        sha256_compress_2x(&a0, &e0, d0 + pos, &a1, &e1, d1 + pos);
        pos += 64u;
    }
    uint8_t t0[128];
    uint8_t t1[128];
    memset(t0, 0, sizeof t0);
    memset(t1, 0, sizeof t1);
    const size_t rem = len - pos;
    if (rem > 0u) {
        memcpy(t0, d0 + pos, rem);
        memcpy(t1, d1 + pos, rem);
    }
    t0[rem] = 0x80u;
    t1[rem] = 0x80u;
    const size_t pad_blocks = (rem >= 56u) ? 2u : 1u;
    store_be64(t0 + pad_blocks * 64u - 8u, (uint64_t)len * 8ull);
    store_be64(t1 + pad_blocks * 64u - 8u, (uint64_t)len * 8ull);
    sha256_compress_2x(&a0, &e0, t0, &a1, &e1, t1);
    if (pad_blocks == 2u) {
        sha256_compress_2x(&a0, &e0, t0 + 64u, &a1, &e1, t1 + 64u);
    }
    vst1q_u8(o0, vrev32q_u8(vreinterpretq_u8_u32(a0)));
    vst1q_u8(o0 + 16u, vrev32q_u8(vreinterpretq_u8_u32(e0)));
    vst1q_u8(o1, vrev32q_u8(vreinterpretq_u8_u32(a1)));
    vst1q_u8(o1 + 16u, vrev32q_u8(vreinterpretq_u8_u32(e1)));
}

static inline void sha256_parent_pair(const uint8_t p0[64],
                                      const uint8_t p1[64], uint8_t o0[32],
                                      uint8_t o1[32])
{
    static const uint8_t kPad64[64] = {
        0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x02, 0x00};
    uint32x4_t a0 = vld1q_u32(kSha256Iv);
    uint32x4_t e0 = vld1q_u32(kSha256Iv + 4u);
    uint32x4_t a1 = a0;
    uint32x4_t e1 = e0;
    sha256_compress_2x(&a0, &e0, p0, &a1, &e1, p1);
    sha256_compress_2x(&a0, &e0, kPad64, &a1, &e1, kPad64);
    vst1q_u8(o0, vrev32q_u8(vreinterpretq_u8_u32(a0)));
    vst1q_u8(o0 + 16u, vrev32q_u8(vreinterpretq_u8_u32(e0)));
    vst1q_u8(o1, vrev32q_u8(vreinterpretq_u8_u32(a1)));
    vst1q_u8(o1 + 16u, vrev32q_u8(vreinterpretq_u8_u32(e1)));
}

typedef struct sha256_batch_job {
    const uint8_t *msgs;
    uint8_t *digests;
    uint64_t start_idx;
    uint64_t end_idx;
    size_t msg_bytes;
    uint32_t parts;
} sha256_batch_job;

static void sha256_batch_worker(void *ctx, uint32_t tid)
{
    const sha256_batch_job *j = (const sha256_batch_job *)ctx;
    const uint64_t total = j->end_idx - j->start_idx;
    const uint64_t lo = j->start_idx + (total * tid) / j->parts;
    const uint64_t hi = j->start_idx + (total * (tid + 1u)) / j->parts;
    uint64_t i = lo;
    while (i + 2ull <= hi) {
        sha256_pair_same_len(j->msgs + i * j->msg_bytes,
                             j->msgs + (i + 1ull) * j->msg_bytes, j->msg_bytes,
                             j->digests + i * 32ull,
                             j->digests + (i + 1ull) * 32ull);
        i += 2ull;
    }
    if (i < hi) {
        sha256_one(j->msgs + i * j->msg_bytes, j->msg_bytes,
                   j->digests + i * 32ull);
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_sha256_batch_slice(const uint8_t *msgs, uint8_t *digests,
                                 uint64_t start_idx, uint64_t end_idx,
                                 size_t msg_bytes, uint32_t threads)
{
    if (end_idx <= start_idx) {
        return;
    }
    sha256_batch_job job;
    job.msgs = msgs;
    job.digests = digests;
    job.start_idx = start_idx;
    job.end_idx = end_idx;
    job.msg_bytes = msg_bytes;
    const uint64_t n = end_idx - start_idx;
    uint32_t nt = crypto_resolve_threads(threads);
    if (n < CRYPTO_SHA_PAR_MIN_MSGS || nt <= 1u) {
        job.parts = 1u;
        sha256_batch_worker(&job, 0u);
        return;
    }
    if (n < (uint64_t)nt) {
        nt = (uint32_t)n;
    }
    job.parts = nt;
    bm_sme_pool_run(sha256_batch_worker, &job, nt);
}

bm_status bm_cpu_crypto_sha256_batch(const void *msgs, uint64_t batch,
                                     size_t msg_bytes, uint8_t *digests_out,
                                     const bm_crypto_params *params)
{
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    if (digests_out == NULL || (msg_bytes > 0u && msgs == NULL)) {
        return BM_ERR_ARG;
    }
    uint64_t in_bytes = 0ull, out_bytes = 0ull;
    if (crypto_mul_u64_ovf(batch, (uint64_t)msg_bytes, &in_bytes) ||
        crypto_mul_u64_ovf(batch, 32ull, &out_bytes)) {
        return BM_ERR_RANGE;
    }
    if (crypto_ranges_overlap(msgs, (size_t)in_bytes, digests_out,
                              (size_t)out_bytes)) {
        return BM_ERR_ARG;
    }
    bm_cpu_crypto_sha256_batch_slice((const uint8_t *)msgs, digests_out, 0ull,
                                     batch, msg_bytes,
                                     params != NULL ? params->threads : 0u);
    return BM_OK;
}

// --- Complete Binary SHA-256 Merkle Tree ---

static void merkle_subtree_root_only(const uint8_t *leaves, uint64_t n_leaves,
                                     size_t leaf_bytes, uint8_t out_root[32])
{
    if (n_leaves == 1ull) {
        sha256_one(leaves, leaf_bytes, out_root);
        return;
    }
    // Depth-first L1-resident stack reduction (max depth <= 60).
    uint8_t stack[64][32];
    uint32_t sp = 0u;
    for (uint64_t i = 0ull; i < n_leaves; i += 2ull) {
        uint8_t pair[64];
        sha256_pair_same_len(leaves + i * leaf_bytes,
                             leaves + (i + 1ull) * leaf_bytes, leaf_bytes, pair,
                             pair + 32u);
        uint8_t cur[32];
        sha256_one(pair, 64u, cur);
        uint64_t cnt = (i >> 1) + 1ull;
        while ((cnt & 1ull) == 0ull && sp > 0u) {
            uint8_t p[64];
            memcpy(p, stack[--sp], 32u);
            memcpy(p + 32u, cur, 32u);
            sha256_one(p, 64u, cur);
            cnt >>= 1;
        }
        memcpy(stack[sp++], cur, 32u);
    }
    memcpy(out_root, stack[0], 32u);
}

typedef struct merkle_sub_job {
    const uint8_t *leaves;
    uint8_t *sub_roots;
    uint8_t *nodes_out;
    uint64_t total_leaves;
    uint64_t sub_size;
    uint64_t start_sub;
    uint64_t end_sub;
    size_t leaf_bytes;
    uint32_t parts;
} merkle_sub_job;

static void merkle_sub_worker(void *ctx, uint32_t tid)
{
    const merkle_sub_job *j = (const merkle_sub_job *)ctx;
    const uint64_t n_sub = j->end_sub - j->start_sub;
    const uint64_t lo = j->start_sub + (n_sub * tid) / j->parts;
    const uint64_t hi = j->start_sub + (n_sub * (tid + 1u)) / j->parts;
    for (uint64_t s = lo; s < hi; s++) {
        const uint64_t leaf0 = s * j->sub_size;
        if (j->nodes_out == NULL) {
            merkle_subtree_root_only(j->leaves + leaf0 * j->leaf_bytes,
                                     j->sub_size, j->leaf_bytes,
                                     j->sub_roots + s * 32ull);
        } else {
            // Write leaf hashes into heap level [total_leaves - 1 + leaf0 ..].
            uint8_t *lvl = j->nodes_out + (j->total_leaves - 1ull + leaf0) * 32ull;
            uint64_t i = 0ull;
            while (i + 2ull <= j->sub_size) {
                sha256_pair_same_len(
                    j->leaves + (leaf0 + i) * j->leaf_bytes,
                    j->leaves + (leaf0 + i + 1ull) * j->leaf_bytes,
                    j->leaf_bytes, lvl + i * 32ull, lvl + (i + 1ull) * 32ull);
                i += 2ull;
            }
            if (i < j->sub_size) {
                sha256_one(j->leaves + (leaf0 + i) * j->leaf_bytes,
                           j->leaf_bytes, lvl + i * 32ull);
            }
            uint64_t cur_n = j->sub_size;
            uint64_t level_total = j->total_leaves;
            uint64_t level_off = leaf0;
            while (cur_n > 1ull) {
                const uint64_t next_total = level_total >> 1;
                const uint64_t next_off = level_off >> 1;
                const uint64_t next_n = cur_n >> 1;
                const uint8_t *src =
                    j->nodes_out + (level_total - 1ull + level_off) * 32ull;
                uint8_t *dst =
                    j->nodes_out + (next_total - 1ull + next_off) * 32ull;
                uint64_t p = 0ull;
                while (p + 2ull <= next_n) {
                    sha256_parent_pair(src + (p * 2ull) * 32ull,
                                       src + ((p + 1ull) * 2ull) * 32ull,
                                       dst + p * 32ull,
                                       dst + (p + 1ull) * 32ull);
                    p += 2ull;
                }
                if (p < next_n) {
                    sha256_one(src + (p * 2ull) * 32ull, 64u, dst + p * 32ull);
                }
                level_total = next_total;
                level_off = next_off;
                cur_n = next_n;
            }
            if (j->sub_roots != NULL) {
                memcpy(j->sub_roots + s * 32ull,
                       j->nodes_out + (level_total - 1ull + level_off) * 32ull,
                       32u);
            }
        }
    }
}

typedef struct merkle_lvl_job {
    const uint8_t *src;
    uint8_t *dst;
    uint64_t pairs;
    uint32_t parts;
} merkle_lvl_job;

static void merkle_lvl_worker(void *ctx, uint32_t tid)
{
    const merkle_lvl_job *j = (const merkle_lvl_job *)ctx;
    const uint64_t lo = (j->pairs * tid) / j->parts;
    const uint64_t hi = (j->pairs * (tid + 1u)) / j->parts;
    uint64_t p = lo;
    while (p + 2ull <= hi) {
        sha256_parent_pair(j->src + p * 64ull, j->src + (p + 1ull) * 64ull,
                           j->dst + p * 32ull, j->dst + (p + 1ull) * 32ull);
        p += 2ull;
    }
    if (p < hi) {
        sha256_one(j->src + p * 64ull, 64u, j->dst + p * 32ull);
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_merkle_reduce_top(uint8_t *nodes, uint64_t level_n,
                                uint8_t root_out[32], int is_heap_nodes,
                                uint32_t threads)
{
    if (level_n == 1ull) {
        memcpy(root_out, nodes, 32u);
        return;
    }
    const uint32_t nt = crypto_resolve_threads(threads);
    if (is_heap_nodes) {
        uint64_t cur = level_n;
        while (cur > 1ull) {
            const uint64_t next = cur >> 1;
            const uint8_t *src = nodes + (cur - 1ull) * 32ull;
            uint8_t *dst = nodes + (next - 1ull) * 32ull;
            if (next >= 64ull && nt > 1u) {
                merkle_lvl_job job = {src, dst, next, nt};
                bm_sme_pool_run(merkle_lvl_worker, &job, nt);
            } else {
                merkle_lvl_job job = {src, dst, next, 1u};
                merkle_lvl_worker(&job, 0u);
            }
            cur = next;
        }
        memcpy(root_out, nodes, 32u);
        return;
    }
    // In-place flat reduction of level_n 32-byte hashes down to 1 root.
    uint64_t cur = level_n;
    while (cur > 1ull) {
        const uint64_t next = cur >> 1;
        // Write into second half or separate scratch? Wait: dst[p] writes
        // bytes [32*p .. 32*p+31] while src reads [64*p .. 64*p+63] -> for
        // serial p = 0..next-1, dst[p] <= src[2*p] so sequential in-place is
        // safe; for parallel threads, use scratch!
        if (next >= 64ull && nt > 1u) {
            size_t sc_cap = 0u;
            uint8_t *tmp =
                (uint8_t *)crypto_scratch_acquire((size_t)(next * 32ull), &sc_cap);
            if (tmp != NULL) {
                merkle_lvl_job job = {nodes, tmp, next, nt};
                bm_sme_pool_run(merkle_lvl_worker, &job, nt);
                memcpy(nodes, tmp, (size_t)(next * 32ull));
                crypto_scratch_release(tmp, sc_cap);
                cur = next;
                continue;
            }
        }
        for (uint64_t p = 0ull; p < next; p++) {
            uint8_t h[32];
            sha256_one(nodes + p * 64ull, 64u, h);
            memcpy(nodes + p * 32ull, h, 32u);
        }
        cur = next;
    }
    memcpy(root_out, nodes, 32u);
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_merkle_subtrees_slice(const uint8_t *leaves,
                                    uint64_t total_leaves, size_t leaf_bytes,
                                    uint64_t sub_size, uint64_t start_sub,
                                    uint64_t end_sub, uint8_t *sub_roots,
                                    uint8_t *nodes_out, uint32_t threads)
{
    if (end_sub <= start_sub) {
        return;
    }
    merkle_sub_job job;
    job.leaves = leaves;
    job.sub_roots = sub_roots;
    job.nodes_out = nodes_out;
    job.total_leaves = total_leaves;
    job.sub_size = sub_size;
    job.start_sub = start_sub;
    job.end_sub = end_sub;
    job.leaf_bytes = leaf_bytes;
    const uint64_t n_sub = end_sub - start_sub;
    uint32_t nt = crypto_resolve_threads(threads);
    if (n_sub < 2ull || nt <= 1u) {
        job.parts = 1u;
        merkle_sub_worker(&job, 0u);
        return;
    }
    if (n_sub < (uint64_t)nt) {
        nt = (uint32_t)n_sub;
    }
    job.parts = nt;
    bm_sme_pool_run(merkle_sub_worker, &job, nt);
}

bm_status bm_cpu_crypto_merkle_sha256(
    const void *leaves, uint64_t n_leaves, size_t leaf_bytes,
    uint8_t root_out[BM_CRYPTO_SHA256_DIGEST_BYTES], uint8_t *nodes_out,
    const bm_crypto_params *params)
{
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (root_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint64_t n_nodes = bm_crypto_merkle_node_count(n_leaves);
    if (n_nodes == 0ull) {
        return BM_ERR_RANGE;
    }
    if (leaf_bytes > 0u && leaves == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t in_bytes = 0ull, node_bytes = 0ull;
    if (crypto_mul_u64_ovf(n_leaves, (uint64_t)leaf_bytes, &in_bytes) ||
        crypto_mul_u64_ovf(n_nodes, 32ull, &node_bytes)) {
        return BM_ERR_RANGE;
    }
    if (crypto_ranges_overlap(leaves, (size_t)in_bytes, root_out, 32u) ||
        (nodes_out != NULL &&
         (crypto_ranges_overlap(leaves, (size_t)in_bytes, nodes_out,
                                (size_t)node_bytes) ||
          crypto_ranges_overlap(root_out, 32u, nodes_out,
                                (size_t)node_bytes)))) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const uint32_t nt = crypto_resolve_threads(threads);
    if (n_leaves < CRYPTO_MERKLE_PAR_MIN_LEAVES || nt <= 1u) {
        if (nodes_out == NULL) {
            merkle_subtree_root_only((const uint8_t *)leaves, n_leaves,
                                     leaf_bytes, root_out);
        } else {
            bm_cpu_crypto_merkle_subtrees_slice(
                (const uint8_t *)leaves, n_leaves, leaf_bytes, n_leaves, 0ull,
                1ull, NULL, nodes_out, 1u);
            memcpy(root_out, nodes_out, 32u);
        }
        return BM_OK;
    }
    // Choose power-of-2 subtree count >= 4 * nt (at least 64 subtrees when
    // possible) so all 10 P-cores load-balance cleanly.
    uint64_t n_sub = 1ull;
    const uint64_t target_sub = (uint64_t)nt * 4ull;
    while (n_sub < target_sub && (n_sub << 1) <= n_leaves) {
        n_sub <<= 1;
    }
    const uint64_t sub_size = n_leaves / n_sub;
    if (nodes_out != NULL) {
        bm_cpu_crypto_merkle_subtrees_slice((const uint8_t *)leaves, n_leaves,
                                            leaf_bytes, sub_size, 0ull, n_sub,
                                            NULL, nodes_out, threads);
        bm_cpu_crypto_merkle_reduce_top(nodes_out, n_sub, root_out, 1, threads);
    } else {
        uint8_t stack_roots[128 * 32];
        size_t sc_cap = 0u;
        uint8_t *roots = stack_roots;
        if (n_sub > 128ull) {
            roots = (uint8_t *)crypto_scratch_acquire((size_t)(n_sub * 32ull),
                                                      &sc_cap);
            if (roots == NULL) {
                return BM_ERR_MEMORY;
            }
        }
        bm_cpu_crypto_merkle_subtrees_slice((const uint8_t *)leaves, n_leaves,
                                            leaf_bytes, sub_size, 0ull, n_sub,
                                            roots, NULL, threads);
        bm_cpu_crypto_merkle_reduce_top(roots, n_sub, root_out, 0, threads);
        if (roots != stack_roots) {
            crypto_scratch_release(roots, sc_cap);
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Domain 4A: FIPS 203 ML-KEM (Kyber) Batched NTT / INTT / BaseMul (q = 3329)
// ---------------------------------------------------------------------------

#define KYBER_Q 3329
#define KYBER_INV_128 3303
#define KYBER_BARRETT_V 20159

static pthread_once_t g_kyber_once = PTHREAD_ONCE_INIT;
static int16_t g_kyber_z[128];
static int16_t g_kyber_zt[128];
static int16_t g_kyber_inv_z[128];
static int16_t g_kyber_inv_zt[128];
static int16_t g_kyber_gamma[128];
static int16_t g_kyber_gammat[128];
static int16_t g_kyber_f_s;
static int16_t g_kyber_f_t;

static uint32_t bitrev_u32(uint32_t x, uint32_t bits)
{
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < bits; i++) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

static inline int16_t kyber_center(int32_t v)
{
    v %= KYBER_Q;
    if (v < 0) {
        v += KYBER_Q;
    }
    if (v > KYBER_Q / 2) {
        v -= KYBER_Q;
    }
    return (int16_t)v;
}

static inline int16_t kyber_twist(int16_t z)
{
    const int32_t num = (int32_t)z * 32768 + (z >= 0 ? (KYBER_Q / 2) : -(KYBER_Q / 2));
    return (int16_t)(num / KYBER_Q);
}

static void kyber_init_tables(void)
{
    for (uint32_t k = 0u; k < 128u; k++) {
        const uint32_t br = bitrev_u32(k, 7u);
        const uint32_t zp = mod_pow_u32(17u, br, KYBER_Q);
        const int16_t zs = kyber_center((int32_t)zp);
        g_kyber_z[k] = zs;
        g_kyber_zt[k] = kyber_twist(zs);
        const int16_t iz = kyber_center((int32_t)zp);
        g_kyber_inv_z[k] = iz;
        g_kyber_inv_zt[k] = kyber_twist(iz);
    }
    for (uint32_t i = 0u; i < 64u; i++) {
        const int16_t g = g_kyber_z[64u + i];
        g_kyber_gamma[2u * i] = g;
        g_kyber_gammat[2u * i] = kyber_twist(g);
        g_kyber_gamma[2u * i + 1u] = (int16_t)(-g);
        g_kyber_gammat[2u * i + 1u] = kyber_twist((int16_t)(-g));
    }
    g_kyber_f_s = kyber_center(KYBER_INV_128);
    g_kyber_f_t = kyber_twist(g_kyber_f_s);
}

static inline int16x8_t kyber_barrett_v(int16x8_t a)
{
    const int16x8_t vq = vdupq_n_s16(KYBER_Q);
    const int16x8_t t = vrshrq_n_s16(vqrdmulhq_s16(a, vdupq_n_s16(KYBER_BARRETT_V)), 11);
    return vmlsq_s16(a, t, vq);
}

static inline int16x8_t kyber_mul_v(int16x8_t a, int16x8_t z, int16x8_t zt)
{
    const int16x8_t vq = vdupq_n_s16(KYBER_Q);
    const int16x8_t t = vqrdmulhq_s16(a, zt);
    return vmlsq_s16(vmulq_s16(a, z), t, vq);
}

static inline int16x8_t kyber_canon_v(int16x8_t a)
{
    const int16x8_t vq = vdupq_n_s16(KYBER_Q);
    a = kyber_barrett_v(a);
    const int16x8_t neg = vreinterpretq_s16_u16(vcltzq_s16(a));
    a = vaddq_s16(a, vandq_s16(neg, vq));
    return a;
}

static inline int16_t kyber_mod_s(int32_t x)
{
    int32_t r = x % KYBER_Q;
    if (r < 0) {
        r += KYBER_Q;
    }
    return (int16_t)r;
}

static void kyber_ntt_fwd_one(const int16_t *in, int16_t *out)
{
    int16_t a[256];
    for (int i = 0; i < 256; i += 8) {
        vst1q_s16(a + i, kyber_barrett_v(vld1q_s16(in + i)));
    }
    uint32_t k = 1u;
    for (uint32_t len = 128u; len >= 8u; len >>= 1) {
        for (uint32_t start = 0u; start < 256u; start += 2u * len) {
            const int16x8_t vz = vdupq_n_s16(g_kyber_z[k]);
            const int16x8_t vzt = vdupq_n_s16(g_kyber_zt[k]);
            k++;
            for (uint32_t j = start; j < start + len; j += 8u) {
                const int16x8_t u = vld1q_s16(a + j);
                const int16x8_t v = vld1q_s16(a + j + len);
                const int16x8_t t = kyber_mul_v(v, vz, vzt);
                vst1q_s16(a + j, vaddq_s16(u, t));
                vst1q_s16(a + j + len, vsubq_s16(u, t));
            }
        }
        if (len == 16u) {
            for (int i = 0; i < 256; i += 8) {
                vst1q_s16(a + i, kyber_barrett_v(vld1q_s16(a + i)));
            }
        }
    }
    // Layer len = 4 (32 blocks of 8 elements: 2 blocks per 16 elements).
    for (uint32_t start = 0u; start < 256u; start += 16u) {
        const int16x8_t v0 = vld1q_s16(a + start);
        const int16x8_t v1 = vld1q_s16(a + start + 8u);
        const int16x8_t u = vcombine_s16(vget_low_s16(v0), vget_low_s16(v1));
        const int16x8_t v = vcombine_s16(vget_high_s16(v0), vget_high_s16(v1));
        const int16x8_t vz =
            vcombine_s16(vdup_n_s16(g_kyber_z[k]), vdup_n_s16(g_kyber_z[k + 1u]));
        const int16x8_t vzt = vcombine_s16(vdup_n_s16(g_kyber_zt[k]),
                                           vdup_n_s16(g_kyber_zt[k + 1u]));
        k += 2u;
        const int16x8_t t = kyber_mul_v(v, vz, vzt);
        const int16x8_t p = vaddq_s16(u, t);
        const int16x8_t m = vsubq_s16(u, t);
        vst1q_s16(a + start, vcombine_s16(vget_low_s16(p), vget_low_s16(m)));
        vst1q_s16(a + start + 8u,
                  vcombine_s16(vget_high_s16(p), vget_high_s16(m)));
    }
    // Layer len = 2 (64 blocks of 4 elements: 4 blocks per 16 elements).
    for (uint32_t start = 0u; start < 256u; start += 16u) {
        const int32x4_t w0 = vreinterpretq_s32_s16(vld1q_s16(a + start));
        const int32x4_t w1 = vreinterpretq_s32_s16(vld1q_s16(a + start + 8u));
        const int16x8_t u = vreinterpretq_s16_s32(vuzp1q_s32(w0, w1));
        const int16x8_t v = vreinterpretq_s16_s32(vuzp2q_s32(w0, w1));
        const int16_t zs[8] = {g_kyber_z[k],      g_kyber_z[k],
                               g_kyber_z[k + 1u], g_kyber_z[k + 1u],
                               g_kyber_z[k + 2u], g_kyber_z[k + 2u],
                               g_kyber_z[k + 3u], g_kyber_z[k + 3u]};
        const int16_t zts[8] = {g_kyber_zt[k],      g_kyber_zt[k],
                                g_kyber_zt[k + 1u], g_kyber_zt[k + 1u],
                                g_kyber_zt[k + 2u], g_kyber_zt[k + 2u],
                                g_kyber_zt[k + 3u], g_kyber_zt[k + 3u]};
        k += 4u;
        const int16x8_t t = kyber_mul_v(v, vld1q_s16(zs), vld1q_s16(zts));
        const int32x4_t p = vreinterpretq_s32_s16(kyber_canon_v(vaddq_s16(u, t)));
        const int32x4_t m = vreinterpretq_s32_s16(kyber_canon_v(vsubq_s16(u, t)));
        vst1q_s16(out + start, vreinterpretq_s16_s32(vzip1q_s32(p, m)));
        vst1q_s16(out + start + 8u, vreinterpretq_s16_s32(vzip2q_s32(p, m)));
    }
}

static void kyber_ntt_inv_one(const int16_t *in, int16_t *out)
{
    int16_t a[256];
    for (int i = 0; i < 256; i += 8) {
        vst1q_s16(a + i, kyber_barrett_v(vld1q_s16(in + i)));
    }
    uint32_t k = 127u;
    // Layer len = 2 (k = 127 down to 64).
    for (uint32_t start = 0u; start < 256u; start += 16u) {
        const int32x4_t w0 = vreinterpretq_s32_s16(vld1q_s16(a + start));
        const int32x4_t w1 = vreinterpretq_s32_s16(vld1q_s16(a + start + 8u));
        const int16x8_t u = vreinterpretq_s16_s32(vuzp1q_s32(w0, w1));
        const int16x8_t v = vreinterpretq_s16_s32(vuzp2q_s32(w0, w1));
        const int16_t zs[8] = {g_kyber_inv_z[k],      g_kyber_inv_z[k],
                               g_kyber_inv_z[k - 1u], g_kyber_inv_z[k - 1u],
                               g_kyber_inv_z[k - 2u], g_kyber_inv_z[k - 2u],
                               g_kyber_inv_z[k - 3u], g_kyber_inv_z[k - 3u]};
        const int16_t zts[8] = {g_kyber_inv_zt[k],      g_kyber_inv_zt[k],
                                g_kyber_inv_zt[k - 1u], g_kyber_inv_zt[k - 1u],
                                g_kyber_inv_zt[k - 2u], g_kyber_inv_zt[k - 2u],
                                g_kyber_inv_zt[k - 3u], g_kyber_inv_zt[k - 3u]};
        k -= 4u;
        const int32x4_t p = vreinterpretq_s32_s16(vaddq_s16(u, v));
        const int32x4_t m = vreinterpretq_s32_s16(
            kyber_mul_v(vsubq_s16(v, u), vld1q_s16(zs), vld1q_s16(zts)));
        vst1q_s16(a + start, vreinterpretq_s16_s32(vzip1q_s32(p, m)));
        vst1q_s16(a + start + 8u, vreinterpretq_s16_s32(vzip2q_s32(p, m)));
    }
    // Layer len = 4 (k = 63 down to 32).
    for (uint32_t start = 0u; start < 256u; start += 16u) {
        const int16x8_t v0 = vld1q_s16(a + start);
        const int16x8_t v1 = vld1q_s16(a + start + 8u);
        const int16x8_t u = vcombine_s16(vget_low_s16(v0), vget_low_s16(v1));
        const int16x8_t v = vcombine_s16(vget_high_s16(v0), vget_high_s16(v1));
        const int16x8_t vz = vcombine_s16(vdup_n_s16(g_kyber_inv_z[k]),
                                          vdup_n_s16(g_kyber_inv_z[k - 1u]));
        const int16x8_t vzt = vcombine_s16(vdup_n_s16(g_kyber_inv_zt[k]),
                                           vdup_n_s16(g_kyber_inv_zt[k - 1u]));
        k -= 2u;
        const int16x8_t p = vaddq_s16(u, v);
        const int16x8_t m = kyber_mul_v(vsubq_s16(v, u), vz, vzt);
        vst1q_s16(a + start, vcombine_s16(vget_low_s16(p), vget_low_s16(m)));
        vst1q_s16(a + start + 8u,
                  vcombine_s16(vget_high_s16(p), vget_high_s16(m)));
    }
    // Layers len = 8, 16, 32, 64, 128.
    for (uint32_t len = 8u; len <= 128u; len <<= 1) {
        for (uint32_t start = 0u; start < 256u; start += 2u * len) {
            const int16x8_t vz = vdupq_n_s16(g_kyber_inv_z[k]);
            const int16x8_t vzt = vdupq_n_s16(g_kyber_inv_zt[k]);
            k--;
            for (uint32_t j = start; j < start + len; j += 8u) {
                const int16x8_t u = vld1q_s16(a + j);
                const int16x8_t v = vld1q_s16(a + j + len);
                const int16x8_t sum = vaddq_s16(u, v);
                const int16x8_t diff = vsubq_s16(v, u);
                vst1q_s16(a + j, (len == 8u || len == 32u || len == 128u)
                                     ? kyber_barrett_v(sum)
                                     : sum);
                vst1q_s16(a + j + len, kyber_mul_v(diff, vz, vzt));
            }
        }
    }
    const int16x8_t vf = vdupq_n_s16(g_kyber_f_s);
    const int16x8_t vft = vdupq_n_s16(g_kyber_f_t);
    for (int i = 0; i < 256; i += 8) {
        vst1q_s16(out + i, kyber_canon_v(kyber_mul_v(vld1q_s16(a + i), vf, vft)));
    }
}

static void kyber_basemul_one(const int16_t *a, const int16_t *b, int16_t *out)
{
    for (uint32_t i = 0u; i < 128u; i++) {
        const int32_t a0 = kyber_mod_s(a[2u * i]);
        const int32_t a1 = kyber_mod_s(a[2u * i + 1u]);
        const int32_t b0 = kyber_mod_s(b[2u * i]);
        const int32_t b1 = kyber_mod_s(b[2u * i + 1u]);
        const int32_t g = (int32_t)g_kyber_gamma[i];
        const int32_t t = (a1 * b1) % KYBER_Q;
        const int32_t c0 = kyber_mod_s(a0 * b0 + t * g);
        const int32_t c1 = kyber_mod_s(a0 * b1 + a1 * b0);
        out[2u * i] = (int16_t)c0;
        out[2u * i + 1u] = (int16_t)c1;
    }
}

typedef struct kyber_ntt_job {
    const int16_t *in;
    const int16_t *b;
    int16_t *out;
    uint64_t start_poly;
    uint64_t end_poly;
    int op; // 0 = fwd, 1 = inv, 2 = basemul
    uint32_t parts;
} kyber_ntt_job;

static void kyber_ntt_worker(void *ctx, uint32_t tid)
{
    const kyber_ntt_job *j = (const kyber_ntt_job *)ctx;
    const uint64_t n = j->end_poly - j->start_poly;
    const uint64_t lo = j->start_poly + (n * tid) / j->parts;
    const uint64_t hi = j->start_poly + (n * (tid + 1u)) / j->parts;
    if (j->op == 0) {
        for (uint64_t p = lo; p < hi; p++) {
            kyber_ntt_fwd_one(j->in + p * 256ull, j->out + p * 256ull);
        }
    } else if (j->op == 1) {
        for (uint64_t p = lo; p < hi; p++) {
            kyber_ntt_inv_one(j->in + p * 256ull, j->out + p * 256ull);
        }
    } else {
        for (uint64_t p = lo; p < hi; p++) {
            kyber_basemul_one(j->in + p * 256ull, j->b + p * 256ull,
                              j->out + p * 256ull);
        }
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_ntt_kyber_slice(const int16_t *in, int16_t *out,
                              uint64_t start_poly, uint64_t end_poly,
                              bm_crypto_ntt_dir dir, uint32_t threads)
{
    if (end_poly <= start_poly) {
        return;
    }
    pthread_once(&g_kyber_once, kyber_init_tables);
    kyber_ntt_job job;
    job.in = in;
    job.b = NULL;
    job.out = out;
    job.start_poly = start_poly;
    job.end_poly = end_poly;
    job.op = (dir == BM_CRYPTO_NTT_INVERSE) ? 1 : 0;
    const uint64_t n = end_poly - start_poly;
    uint32_t nt = crypto_resolve_threads(threads);
    if (n < CRYPTO_NTT_KYBER_PAR_MIN || nt <= 1u) {
        job.parts = 1u;
        kyber_ntt_worker(&job, 0u);
        return;
    }
    if (n < (uint64_t)nt) {
        nt = (uint32_t)n;
    }
    job.parts = nt;
    bm_sme_pool_run(kyber_ntt_worker, &job, nt);
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_ntt_kyber_basemul_slice(const int16_t *a, const int16_t *b,
                                      int16_t *out, uint64_t start_poly,
                                      uint64_t end_poly, uint32_t threads)
{
    if (end_poly <= start_poly) {
        return;
    }
    pthread_once(&g_kyber_once, kyber_init_tables);
    kyber_ntt_job job = {a, b, out, start_poly, end_poly, 2, 1u};
    const uint64_t n = end_poly - start_poly;
    uint32_t nt = crypto_resolve_threads(threads);
    if (n < CRYPTO_NTT_KYBER_PAR_MIN || nt <= 1u) {
        kyber_ntt_worker(&job, 0u);
        return;
    }
    if (n < (uint64_t)nt) {
        nt = (uint32_t)n;
    }
    job.parts = nt;
    bm_sme_pool_run(kyber_ntt_worker, &job, nt);
}

bm_status bm_cpu_crypto_ntt_kyber(const int16_t *in, int16_t *out,
                                  uint64_t batch, bm_crypto_ntt_dir dir,
                                  const bm_crypto_params *params)
{
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (dir != BM_CRYPTO_NTT_FORWARD && dir != BM_CRYPTO_NTT_INVERSE) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    if (in == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t bytes = 0ull;
    if (crypto_mul_u64_ovf(batch, 512ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    if (crypto_bad_partial_overlap(in, (size_t)bytes, out, (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    bm_cpu_crypto_ntt_kyber_slice(in, out, 0ull, batch, dir,
                                  params != NULL ? params->threads : 0u);
    return BM_OK;
}

bm_status bm_cpu_crypto_ntt_kyber_basemul(const int16_t *a, const int16_t *b,
                                          int16_t *out, uint64_t batch,
                                          const bm_crypto_params *params)
{
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    if (a == NULL || b == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t bytes = 0ull;
    if (crypto_mul_u64_ovf(batch, 512ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    if (crypto_bad_partial_overlap(a, (size_t)bytes, out, (size_t)bytes) ||
        crypto_bad_partial_overlap(b, (size_t)bytes, out, (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    bm_cpu_crypto_ntt_kyber_basemul_slice(a, b, out, 0ull, batch,
                                          params != NULL ? params->threads : 0u);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Domain 4B: 32-Bit Prime Negacyclic NTT / INTT / PointMul (n in 256..4096)
// (Shoup Modular Multiplication: 3-inst NEON vqdmulhq_s32 for q < 2^30)
// ---------------------------------------------------------------------------

#define CRYPTO_NTT_CACHE_SLOTS 16

typedef struct ntt_u32_table {
    uint32_t n;
    uint32_t q;
    uint32_t psi;
    uint32_t log_n;
    uint32_t n_inv;
    uint32_t n_inv_q32;
    int32_t n_inv_q31;
    uint32_t *fwd_w;
    uint32_t *fwd_wq32;
    int32_t *fwd_wq31;
    uint32_t *inv_w;
    uint32_t *inv_wq32;
    int32_t *inv_wq31;
} ntt_u32_table;

static pthread_mutex_t g_ntt_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static ntt_u32_table g_ntt_cache[CRYPTO_NTT_CACHE_SLOTS];
static int g_ntt_cache_count = 0;

static void ntt_u32_table_free_fields(ntt_u32_table *t)
{
    free(t->fwd_w);
    free(t->fwd_wq32);
    free(t->fwd_wq31);
    free(t->inv_w);
    free(t->inv_wq32);
    free(t->inv_wq31);
    memset(t, 0, sizeof *t);
}

static void crypto_ntt_cache_fini(void)
{
    pthread_mutex_lock(&g_ntt_cache_mu);
    for (int i = 0; i < g_ntt_cache_count; i++) {
        ntt_u32_table_free_fields(&g_ntt_cache[i]);
    }
    g_ntt_cache_count = 0;
    pthread_mutex_unlock(&g_ntt_cache_mu);
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_ntt_u32_build_tables(uint32_t n, uint32_t q, uint32_t psi,
                                   uint32_t *fwd_w, uint32_t *fwd_wq32,
                                   uint32_t *inv_w, uint32_t *inv_wq32,
                                   uint32_t *n_inv_out,
                                   uint32_t *n_inv_q32_out);

static int ntt_u32_table_init(const bm_crypto_ntt_u32_desc *d,
                              ntt_u32_table *out)
{
    memset(out, 0, sizeof *out);
    out->n = d->n;
    out->q = d->q;
    out->psi = d->psi;
    while ((1u << out->log_n) < d->n) {
        out->log_n++;
    }
    out->fwd_w = (uint32_t *)malloc(d->n * sizeof(uint32_t));
    out->fwd_wq32 = (uint32_t *)malloc(d->n * sizeof(uint32_t));
    out->fwd_wq31 = (int32_t *)malloc(d->n * sizeof(int32_t));
    out->inv_w = (uint32_t *)malloc(d->n * sizeof(uint32_t));
    out->inv_wq32 = (uint32_t *)malloc(d->n * sizeof(uint32_t));
    out->inv_wq31 = (int32_t *)malloc(d->n * sizeof(int32_t));
    if (!out->fwd_w || !out->fwd_wq32 || !out->fwd_wq31 || !out->inv_w ||
        !out->inv_wq32 || !out->inv_wq31) {
        ntt_u32_table_free_fields(out);
        return 0;
    }
    bm_cpu_crypto_ntt_u32_build_tables(d->n, d->q, d->psi, out->fwd_w,
                                       out->fwd_wq32, out->inv_w, out->inv_wq32,
                                       &out->n_inv, &out->n_inv_q32);
    for (uint32_t i = 0u; i < d->n; i++) {
        out->fwd_wq31[i] = (int32_t)(((uint64_t)out->fwd_w[i] << 31) / d->q);
        out->inv_wq31[i] = (int32_t)(((uint64_t)out->inv_w[i] << 31) / d->q);
    }
    out->n_inv_q31 = (int32_t)(((uint64_t)out->n_inv << 31) / d->q);
    return 1;
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_ntt_u32_build_tables(uint32_t n, uint32_t q, uint32_t psi,
                                   uint32_t *fwd_w, uint32_t *fwd_wq32,
                                   uint32_t *inv_w, uint32_t *inv_wq32,
                                   uint32_t *n_inv_out, uint32_t *n_inv_q32_out)
{
    uint32_t log_n = 0u;
    while ((1u << log_n) < n) {
        log_n++;
    }
    const uint32_t psi_inv = mod_pow_u32(psi, 2u * n - 1u, q);
    uint32_t p_fwd = 1u;
    uint32_t p_inv = 1u;
    uint32_t pow_fwd[4096];
    uint32_t pow_inv[4096];
    for (uint32_t i = 0u; i < n; i++) {
        pow_fwd[i] = p_fwd;
        pow_inv[i] = p_inv;
        p_fwd = (uint32_t)(((uint64_t)p_fwd * psi) % q);
        p_inv = (uint32_t)(((uint64_t)p_inv * psi_inv) % q);
    }
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t br = bitrev_u32(i, log_n);
        const uint32_t wf = pow_fwd[br];
        const uint32_t wi = pow_inv[br];
        fwd_w[i] = wf;
        fwd_wq32[i] = (uint32_t)(((uint64_t)wf << 32) / q);
        inv_w[i] = wi;
        inv_wq32[i] = (uint32_t)(((uint64_t)wi << 32) / q);
    }
    const uint32_t n_inv = mod_pow_u32(n, q - 2u, q);
    *n_inv_out = n_inv;
    *n_inv_q32_out = (uint32_t)(((uint64_t)n_inv << 32) / q);
}

static const ntt_u32_table *ntt_u32_acquire_table(
    const bm_crypto_ntt_u32_desc *d, ntt_u32_table *local_out, int *is_local)
{
    *is_local = 0;
    pthread_mutex_lock(&g_ntt_cache_mu);
    for (int i = 0; i < g_ntt_cache_count; i++) {
        if (g_ntt_cache[i].n == d->n && g_ntt_cache[i].q == d->q &&
            g_ntt_cache[i].psi == d->psi) {
            const ntt_u32_table *hit = &g_ntt_cache[i];
            pthread_mutex_unlock(&g_ntt_cache_mu);
            return hit;
        }
    }
    if (g_ntt_cache_count < CRYPTO_NTT_CACHE_SLOTS) {
        ntt_u32_table tmp;
        if (!ntt_u32_table_init(d, &tmp)) {
            pthread_mutex_unlock(&g_ntt_cache_mu);
            return NULL;
        }
        g_ntt_cache[g_ntt_cache_count] = tmp;
        const ntt_u32_table *ret = &g_ntt_cache[g_ntt_cache_count++];
        pthread_mutex_unlock(&g_ntt_cache_mu);
        return ret;
    }
    pthread_mutex_unlock(&g_ntt_cache_mu);
    if (!ntt_u32_table_init(d, local_out)) {
        return NULL;
    }
    *is_local = 1;
    return local_out;
}

static inline uint32_t shoup_mul_u32(uint32_t b, uint32_t w, uint32_t wq32,
                                     uint32_t q)
{
    const uint32_t quot = (uint32_t)(((uint64_t)b * wq32) >> 32);
    uint32_t r = b * w - quot * q;
    if (r >= q) {
        r -= q;
    }
    return r;
}

static inline uint32x4_t shoup_mul_v_lt30(uint32x4_t b, uint32x4_t vw,
                                          int32x4_t vwq31, uint32x4_t vq)
{
    const int32x4_t quot = vqdmulhq_s32(vreinterpretq_s32_u32(b), vwq31);
    uint32x4_t r = vmlsq_u32(vmulq_u32(b, vw), vreinterpretq_u32_s32(quot), vq);
    const uint32x4_t ge = vcgeq_u32(r, vq);
    return vsubq_u32(r, vandq_u32(ge, vq));
}

static inline uint32x4_t shoup_mul_v_u32(uint32x4_t b, uint32x4_t vw,
                                         uint32x4_t vwq32, uint32x4_t vq)
{
    const uint64x2_t p0 = vmull_u32(vget_low_u32(b), vget_low_u32(vwq32));
    const uint64x2_t p1 = vmull_high_u32(b, vwq32);
    const uint32x4_t quot =
        vuzp2q_u32(vreinterpretq_u32_u64(p0), vreinterpretq_u32_u64(p1));
    uint32x4_t r = vmlsq_u32(vmulq_u32(b, vw), quot, vq);
    const uint32x4_t ge = vcgeq_u32(r, vq);
    return vsubq_u32(r, vandq_u32(ge, vq));
}

static inline uint32x4_t mod_add_v(uint32x4_t a, uint32x4_t b, uint32x4_t vq)
{
    const uint32x4_t s = vaddq_u32(a, b);
    return vsubq_u32(s, vandq_u32(vcgeq_u32(s, vq), vq));
}

static inline uint32x4_t mod_sub_v(uint32x4_t a, uint32x4_t b, uint32x4_t vq)
{
    const uint32x4_t d = vsubq_u32(a, b);
    return vaddq_u32(d, vandq_u32(vcltq_u32(a, b), vq));
}

static void ntt_u32_fwd_one(const ntt_u32_table *tab, const uint32_t *in,
                            uint32_t *out)
{
    const uint32_t n = tab->n;
    const uint32_t q = tab->q;
    const int fast30 = (q < (1u << 30));
    const uint32x4_t vq = vdupq_n_u32(q);
    uint32_t a[4096];
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t x = in[i];
        a[i] = x >= q ? (x % q) : x;
    }
    uint32_t m = 1u;
    for (uint32_t len = n >> 1; len >= 4u; len >>= 1, m <<= 1) {
        for (uint32_t i = 0u; i < m; i++) {
            const uint32_t start = i * (2u * len);
            const uint32_t w = tab->fwd_w[m + i];
            const uint32x4_t vw = vdupq_n_u32(w);
            if (fast30) {
                const int32x4_t vwq = vdupq_n_s32(tab->fwd_wq31[m + i]);
                for (uint32_t j = start; j < start + len; j += 4u) {
                    const uint32x4_t u = vld1q_u32(a + j);
                    const uint32x4_t v =
                        shoup_mul_v_lt30(vld1q_u32(a + j + len), vw, vwq, vq);
                    vst1q_u32(a + j, mod_add_v(u, v, vq));
                    vst1q_u32(a + j + len, mod_sub_v(u, v, vq));
                }
            } else {
                const uint32x4_t vwq = vdupq_n_u32(tab->fwd_wq32[m + i]);
                for (uint32_t j = start; j < start + len; j += 4u) {
                    const uint32x4_t u = vld1q_u32(a + j);
                    const uint32x4_t v =
                        shoup_mul_v_u32(vld1q_u32(a + j + len), vw, vwq, vq);
                    vst1q_u32(a + j, mod_add_v(u, v, vq));
                    vst1q_u32(a + j + len, mod_sub_v(u, v, vq));
                }
            }
        }
    }
    // len = 2 and len = 1 fused in registers (4-element groups).
    const uint32_t m2 = n >> 2;
    const uint32_t m1 = n >> 1;
    for (uint32_t i = 0u; i < m2; i++) {
        const uint32_t base = i * 4u;
        const uint32_t w2 = tab->fwd_w[m2 + i];
        const uint32_t w2q = tab->fwd_wq32[m2 + i];
        uint32_t x0 = a[base + 0u], x1 = a[base + 1u];
        uint32_t x2 = a[base + 2u], x3 = a[base + 3u];
        const uint32_t t2 = shoup_mul_u32(x2, w2, w2q, q);
        const uint32_t t3 = shoup_mul_u32(x3, w2, w2q, q);
        uint32_t y0 = x0 + t2; if (y0 >= q) y0 -= q;
        uint32_t y2 = x0 >= t2 ? (x0 - t2) : (x0 + q - t2);
        uint32_t y1 = x1 + t3; if (y1 >= q) y1 -= q;
        uint32_t y3 = x1 >= t3 ? (x1 - t3) : (x1 + q - t3);
        const uint32_t w1a = tab->fwd_w[m1 + 2u * i];
        const uint32_t w1aq = tab->fwd_wq32[m1 + 2u * i];
        const uint32_t w1b = tab->fwd_w[m1 + 2u * i + 1u];
        const uint32_t w1bq = tab->fwd_wq32[m1 + 2u * i + 1u];
        const uint32_t s1 = shoup_mul_u32(y1, w1a, w1aq, q);
        const uint32_t s3 = shoup_mul_u32(y3, w1b, w1bq, q);
        uint32_t o0 = y0 + s1; if (o0 >= q) o0 -= q;
        uint32_t o1 = y0 >= s1 ? (y0 - s1) : (y0 + q - s1);
        uint32_t o2 = y2 + s3; if (o2 >= q) o2 -= q;
        uint32_t o3 = y2 >= s3 ? (y2 - s3) : (y2 + q - s3);
        out[base + 0u] = o0;
        out[base + 1u] = o1;
        out[base + 2u] = o2;
        out[base + 3u] = o3;
    }
}

static void ntt_u32_inv_one(const ntt_u32_table *tab, const uint32_t *in,
                            uint32_t *out)
{
    const uint32_t n = tab->n;
    const uint32_t q = tab->q;
    const int fast30 = (q < (1u << 30));
    const uint32x4_t vq = vdupq_n_u32(q);
    uint32_t a[4096];
    // len = 1 and len = 2 fused from input.
    const uint32_t m1 = n >> 1;
    const uint32_t m2 = n >> 2;
    for (uint32_t i = 0u; i < m2; i++) {
        const uint32_t base = i * 4u;
        uint32_t x0 = in[base + 0u]; if (x0 >= q) x0 %= q;
        uint32_t x1 = in[base + 1u]; if (x1 >= q) x1 %= q;
        uint32_t x2 = in[base + 2u]; if (x2 >= q) x2 %= q;
        uint32_t x3 = in[base + 3u]; if (x3 >= q) x3 %= q;
        uint32_t y0 = x0 + x1; if (y0 >= q) y0 -= q;
        uint32_t d0 = x0 >= x1 ? (x0 - x1) : (x0 + q - x1);
        uint32_t y1 = shoup_mul_u32(d0, tab->inv_w[m1 + 2u * i],
                                    tab->inv_wq32[m1 + 2u * i], q);
        uint32_t y2 = x2 + x3; if (y2 >= q) y2 -= q;
        uint32_t d2 = x2 >= x3 ? (x2 - x3) : (x2 + q - x3);
        uint32_t y3 = shoup_mul_u32(d2, tab->inv_w[m1 + 2u * i + 1u],
                                    tab->inv_wq32[m1 + 2u * i + 1u], q);
        const uint32_t w2 = tab->inv_w[m2 + i];
        const uint32_t w2q = tab->inv_wq32[m2 + i];
        uint32_t z0 = y0 + y2; if (z0 >= q) z0 -= q;
        uint32_t dz0 = y0 >= y2 ? (y0 - y2) : (y0 + q - y2);
        uint32_t z2 = shoup_mul_u32(dz0, w2, w2q, q);
        uint32_t z1 = y1 + y3; if (z1 >= q) z1 -= q;
        uint32_t dz1 = y1 >= y3 ? (y1 - y3) : (y1 + q - y3);
        uint32_t z3 = shoup_mul_u32(dz1, w2, w2q, q);
        a[base + 0u] = z0;
        a[base + 1u] = z1;
        a[base + 2u] = z2;
        a[base + 3u] = z3;
    }
    for (uint32_t len = 4u, m = n >> 3; len < n; len <<= 1, m >>= 1) {
        for (uint32_t i = 0u; i < m; i++) {
            const uint32_t start = i * (2u * len);
            const uint32_t w = tab->inv_w[m + i];
            const uint32x4_t vw = vdupq_n_u32(w);
            if (fast30) {
                const int32x4_t vwq = vdupq_n_s32(tab->inv_wq31[m + i]);
                for (uint32_t j = start; j < start + len; j += 4u) {
                    const uint32x4_t u = vld1q_u32(a + j);
                    const uint32x4_t v = vld1q_u32(a + j + len);
                    vst1q_u32(a + j, mod_add_v(u, v, vq));
                    vst1q_u32(a + j + len,
                              shoup_mul_v_lt30(mod_sub_v(u, v, vq), vw, vwq, vq));
                }
            } else {
                const uint32x4_t vwq = vdupq_n_u32(tab->inv_wq32[m + i]);
                for (uint32_t j = start; j < start + len; j += 4u) {
                    const uint32x4_t u = vld1q_u32(a + j);
                    const uint32x4_t v = vld1q_u32(a + j + len);
                    vst1q_u32(a + j, mod_add_v(u, v, vq));
                    vst1q_u32(a + j + len,
                              shoup_mul_v_u32(mod_sub_v(u, v, vq), vw, vwq, vq));
                }
            }
        }
    }
    const uint32x4_t vn = vdupq_n_u32(tab->n_inv);
    if (fast30) {
        const int32x4_t vnq = vdupq_n_s32(tab->n_inv_q31);
        for (uint32_t i = 0u; i < n; i += 4u) {
            vst1q_u32(out + i, shoup_mul_v_lt30(vld1q_u32(a + i), vn, vnq, vq));
        }
    } else {
        const uint32x4_t vnq = vdupq_n_u32(tab->n_inv_q32);
        for (uint32_t i = 0u; i < n; i += 4u) {
            vst1q_u32(out + i, shoup_mul_v_u32(vld1q_u32(a + i), vn, vnq, vq));
        }
    }
}

typedef struct ntt_u32_job {
    const ntt_u32_table *tab;
    const uint32_t *a;
    const uint32_t *b;
    uint32_t *out;
    uint64_t start_poly;
    uint64_t end_poly;
    uint32_t n;
    uint32_t q;
    int op; // 0 = fwd, 1 = inv, 2 = pointmul
    uint32_t parts;
} ntt_u32_job;

static void ntt_u32_worker(void *ctx, uint32_t tid)
{
    const ntt_u32_job *j = (const ntt_u32_job *)ctx;
    const uint64_t total = j->end_poly - j->start_poly;
    const uint64_t lo = j->start_poly + (total * tid) / j->parts;
    const uint64_t hi = j->start_poly + (total * (tid + 1u)) / j->parts;
    const uint64_t stride = (uint64_t)j->n;
    if (j->op == 0) {
        for (uint64_t p = lo; p < hi; p++) {
            ntt_u32_fwd_one(j->tab, j->a + p * stride, j->out + p * stride);
        }
    } else if (j->op == 1) {
        for (uint64_t p = lo; p < hi; p++) {
            ntt_u32_inv_one(j->tab, j->a + p * stride, j->out + p * stride);
        }
    } else {
        const uint64_t q = j->q;
        const uint64_t el_lo = lo * stride;
        const uint64_t el_hi = hi * stride;
        for (uint64_t k = el_lo; k < el_hi; k++) {
            j->out[k] = (uint32_t)(((uint64_t)(j->a[k] % q) * (j->b[k] % q)) % q);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_crypto_ntt_u32_slice(const bm_crypto_ntt_u32_desc *desc,
                            const uint32_t *in, uint32_t *out,
                            uint64_t start_poly, uint64_t end_poly,
                            bm_crypto_ntt_dir dir, uint32_t threads)
{
    if (end_poly <= start_poly) {
        return BM_OK;
    }
    ntt_u32_table local_tab;
    int is_local = 0;
    const ntt_u32_table *tab = ntt_u32_acquire_table(desc, &local_tab, &is_local);
    if (tab == NULL) {
        return BM_ERR_MEMORY;
    }
    ntt_u32_job job;
    job.tab = tab;
    job.a = in;
    job.b = NULL;
    job.out = out;
    job.start_poly = start_poly;
    job.end_poly = end_poly;
    job.n = desc->n;
    job.q = desc->q;
    job.op = (dir == BM_CRYPTO_NTT_INVERSE) ? 1 : 0;
    const uint64_t count = end_poly - start_poly;
    uint32_t nt = crypto_resolve_threads(threads);
    if (count < CRYPTO_NTT_U32_PAR_MIN || nt <= 1u) {
        job.parts = 1u;
        ntt_u32_worker(&job, 0u);
        if (is_local) {
            ntt_u32_table_free_fields(&local_tab);
        }
        return BM_OK;
    }
    if (count < (uint64_t)nt) {
        nt = (uint32_t)count;
    }
    job.parts = nt;
    bm_sme_pool_run(ntt_u32_worker, &job, nt);
    if (is_local) {
        ntt_u32_table_free_fields(&local_tab);
    }
    return BM_OK;
}

__attribute__((visibility("hidden"))) void
bm_cpu_crypto_ntt_u32_pointmul_slice(const bm_crypto_ntt_u32_desc *desc,
                                     const uint32_t *a, const uint32_t *b,
                                     uint32_t *out, uint64_t start_poly,
                                     uint64_t end_poly, uint32_t threads)
{
    if (end_poly <= start_poly) {
        return;
    }
    ntt_u32_job job = {NULL,       a,       b,       out, start_poly,
                       end_poly,   desc->n, desc->q, 2,   1u};
    const uint64_t count = end_poly - start_poly;
    uint32_t nt = crypto_resolve_threads(threads);
    if (count < CRYPTO_NTT_U32_PAR_MIN || nt <= 1u) {
        ntt_u32_worker(&job, 0u);
        return;
    }
    if (count < (uint64_t)nt) {
        nt = (uint32_t)count;
    }
    job.parts = nt;
    bm_sme_pool_run(ntt_u32_worker, &job, nt);
}

bm_status bm_cpu_crypto_ntt_u32(const bm_crypto_ntt_u32_desc *desc,
                                const uint32_t *in, uint32_t *out,
                                uint64_t batch, bm_crypto_ntt_dir dir,
                                const bm_crypto_params *params)
{
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_crypto_ntt_u32_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (dir != BM_CRYPTO_NTT_FORWARD && dir != BM_CRYPTO_NTT_INVERSE) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    if (in == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t elems = 0ull, bytes = 0ull;
    if (crypto_mul_u64_ovf(batch, (uint64_t)desc->n, &elems) ||
        crypto_mul_u64_ovf(elems, 4ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    if (crypto_bad_partial_overlap(in, (size_t)bytes, out, (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_crypto_ntt_u32_slice(desc, in, out, 0ull, batch, dir,
                                       params != NULL ? params->threads : 0u);
}

bm_status bm_cpu_crypto_ntt_u32_pointmul(const bm_crypto_ntt_u32_desc *desc,
                                         const uint32_t *a, const uint32_t *b,
                                         uint32_t *out, uint64_t batch,
                                         const bm_crypto_params *params)
{
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_crypto_ntt_u32_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    if (a == NULL || b == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t elems = 0ull, bytes = 0ull;
    if (crypto_mul_u64_ovf(batch, (uint64_t)desc->n, &elems) ||
        crypto_mul_u64_ovf(elems, 4ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    if (crypto_bad_partial_overlap(a, (size_t)bytes, out, (size_t)bytes) ||
        crypto_bad_partial_overlap(b, (size_t)bytes, out, (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    bm_cpu_crypto_ntt_u32_pointmul_slice(desc, a, b, out, 0ull, batch,
                                         params != NULL ? params->threads : 0u);
    return BM_OK;
}
