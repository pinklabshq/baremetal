// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/poly.h>

#include "sme_pool.h"

#define POLY_HIDDEN __attribute__((visibility("hidden")))
#define POLY_NOINLINE __attribute__((noinline))

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define POLY_TW_CAP 65536u
#define POLY_POW_BITS 11u
#define POLY_POW_TAB (1u << POLY_POW_BITS)
#define POLY_POW_MASK (POLY_POW_TAB - 1u)
#define POLY_LEAF_TREE 32u
#define POLY_HGCD_LEAF 128u

// ---------------------------------------------------------------------------
// Internal NTT Context Structure (Shared with src/gpu_poly.m)
// ---------------------------------------------------------------------------

struct bm_poly_context {
    uint64_t ctx_id;
    uint64_t prime;
    uint32_t max_ntt_len;
    uint32_t max_lg;
    uint64_t prim_root;
    uint64_t omega_max;
    uint64_t omega_max_inv;

    // Barrett & Montgomery constants
    uint64_t mu;
    uint32_t s_m1;
    uint32_t sh_hi;
    uint64_t p_inv;     // -p^-1 mod 2^64
    uint64_t r_mod_p;   // 2^64 mod p
    uint64_t r2_mod_p;  // 2^128 mod p

    // Power-of-two inverse scaling tables for k in [0, 22]
    uint64_t n_inv[23];
    uint64_t n_inv_sh[23];
    uint64_t n_inv_r[23];    // (2^-k * 2^64) mod p (cancels 1 Montgomery mul)
    uint64_t n_inv_r_sh[23];

    // Prefix cyclic Harvey CT/GS twiddle tables (size tw_cap <= 65536)
    uint32_t tw_cap;
    uint64_t *tw_fwd;
    uint64_t *tw_fwd_sh;
    uint64_t *tw_inv;
    uint64_t *tw_inv_sh;

    // Split power tables for O(1) omega_max^e for any e in [0, 2^22)
    uint64_t pow_lo[POLY_POW_TAB];
    uint64_t pow_hi[POLY_POW_TAB];
    uint64_t ipow_lo[POLY_POW_TAB];
    uint64_t ipow_hi[POLY_POW_TAB];
};

static _Atomic uint64_t g_poly_ctx_seq = 1ull;

// ---------------------------------------------------------------------------
// Core Detection, Overflow, Alignment, and Exact 64-Bit Modular Arithmetic
// ---------------------------------------------------------------------------

static pthread_once_t g_poly_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_poly_pcores = 2u;

static void poly_detect_pcores(void)
{
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        g_poly_pcores = 2u;
        return;
    }
    uint32_t c = (uint32_t)raw;
    if (c > BM_POLY_MAX_THREADS) c = BM_POLY_MAX_THREADS;
    g_poly_pcores = c;
}

static uint32_t poly_pcores(void)
{
    pthread_once(&g_poly_pcores_once, poly_detect_pcores);
    return g_poly_pcores;
}

POLY_HIDDEN uint32_t bm_poly_resolve_threads(const bm_poly_params *params)
{
    const uint32_t pc = poly_pcores();
    const uint32_t t = (params != NULL) ? params->threads : 0u;
    if (t == 0u) return pc;
    return t < pc ? t : pc;
}

static void poly_set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int poly_mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int poly_ranges_overlap(const void *a, size_t a_bytes,
                                      const void *b, size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) return 0;
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

static inline int poly_is_pow2_u32(uint32_t n)
{
    return n != 0u && (n & (n - 1u)) == 0u;
}

static inline uint32_t poly_next_pow2_u32(uint32_t n)
{
    if (n <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < n) {
        if (p >= (1u << 31)) return 0u;
        p <<= 1;
    }
    return p;
}

static inline uint32_t poly_log2_u32(uint32_t n)
{
    uint32_t k = 0u;
    while ((1u << k) < n) k++;
    return k;
}

static inline uint32_t poly_bitrev_u32(uint32_t x, uint32_t bits)
{
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < bits; i++) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

static inline uint64_t poly_mulhi_u64(uint64_t a, uint64_t b)
{
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) >> 64);
}

static inline uint64_t poly_shoup_const(uint64_t w, uint64_t p)
{
    return (uint64_t)((((__uint128_t)w) << 64) / (__uint128_t)p);
}

static inline uint64_t poly_add_mod(uint64_t a, uint64_t b, uint64_t p)
{
    uint64_t s = a + b;
    return s >= p ? (s - p) : s;
}

static inline uint64_t poly_sub_mod(uint64_t a, uint64_t b, uint64_t p)
{
    return a >= b ? (a - b) : (a + p - b);
}

static inline uint64_t poly_neg_mod(uint64_t a, uint64_t p)
{
    return a == 0ull ? 0ull : (p - a);
}

static inline uint64_t poly_mul_shoup_lazy(uint64_t x, uint64_t w, uint64_t ws,
                                           uint64_t p)
{
    const uint64_t t = poly_mulhi_u64(x, ws);
    return x * w - t * p;
}

static inline uint64_t poly_mul_shoup(uint64_t x, uint64_t w, uint64_t ws,
                                      uint64_t p)
{
    uint64_t r = poly_mul_shoup_lazy(x, w, ws, p);
    return r >= p ? (r - p) : r;
}

static inline uint64_t poly_mod_u64_barrett(uint64_t x, uint64_t p, uint64_t mu,
                                            uint32_t s_m1)
{
    if (x < p) return x;
    const uint64_t quo = poly_mulhi_u64(x, mu) >> s_m1;
    uint64_t r = x - quo * p;
    return r >= p ? (r - p) : r;
}

static inline uint64_t poly_mul_barrett(uint64_t a, uint64_t b, uint64_t p,
                                        uint64_t mu, uint32_t s_m1,
                                        uint32_t sh_hi)
{
    const __uint128_t prod = (__uint128_t)a * (__uint128_t)b;
    const uint64_t pl = (uint64_t)prod;
    const uint64_t ph = (uint64_t)(prod >> 64);
    const uint64_t t = (ph << sh_hi) | (pl >> s_m1);
    const uint64_t quo = poly_mulhi_u64(t, mu);
    uint64_t r = pl - quo * p;
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    return r;
}

static inline uint64_t poly_mul_mont(uint64_t a, uint64_t b, uint64_t p,
                                     uint64_t p_inv)
{
    const __uint128_t prod = (__uint128_t)a * (__uint128_t)b;
    const uint64_t lo = (uint64_t)prod;
    const uint64_t hi = (uint64_t)(prod >> 64);
    const uint64_t m = lo * p_inv;
    const uint64_t t = poly_mulhi_u64(m, p);
    uint64_t r = hi + t + (lo != 0ull ? 1ull : 0ull);
    return r >= p ? (r - p) : r;
}

static inline uint64_t poly_mul_u128(uint64_t a, uint64_t b, uint64_t p)
{
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)p);
}

static uint64_t poly_pow_mod(uint64_t base, uint64_t exp, uint64_t p)
{
    uint64_t r = 1ull % p;
    uint64_t b = base % p;
    while (exp > 0ull) {
        if ((exp & 1ull) != 0ull) r = poly_mul_u128(r, b, p);
        b = poly_mul_u128(b, b, p);
        exp >>= 1;
    }
    return r;
}

static uint64_t poly_inv_mod(uint64_t a, uint64_t p)
{
    return poly_pow_mod(a % p, p - 2ull, p);
}

static inline uint64_t poly_omega_pow(const bm_poly_context *c, uint32_t e,
                                      int inv)
{
    const uint32_t em = e & (c->max_ntt_len - 1u);
    const uint64_t lo = inv ? c->ipow_lo[em & POLY_POW_MASK]
                            : c->pow_lo[em & POLY_POW_MASK];
    const uint32_t hi_i = em >> POLY_POW_BITS;
    if (hi_i == 0u) return lo;
    const uint64_t hi = inv ? c->ipow_hi[hi_i] : c->pow_hi[hi_i];
    return poly_mul_barrett(lo, hi, c->prime, c->mu, c->s_m1, c->sh_hi);
}

// ---------------------------------------------------------------------------
// Public Prime Validation, Context Lifecycle, and Accessors
// ---------------------------------------------------------------------------

int bm_poly_is_prime_u64(uint64_t n)
{
    if (n < 2ull) return 0;
    static const uint64_t kSmall[12] = {2ull,  3ull,  5ull,  7ull,
                                        11ull, 13ull, 17ull, 19ull,
                                        23ull, 29ull, 31ull, 37ull};
    for (int i = 0; i < 12; i++) {
        if (n == kSmall[i]) return 1;
        if (n % kSmall[i] == 0ull) return 0;
    }
    uint64_t d = n - 1ull;
    uint32_t s = 0u;
    while ((d & 1ull) == 0ull) {
        d >>= 1;
        s++;
    }
    static const uint64_t kSinclair[7] = {2ull,      325ull,     9375ull,
                                          28178ull,  450775ull,  9780504ull,
                                          1795265022ull};
    for (int i = 0; i < 7; i++) {
        const uint64_t a = kSinclair[i] % n;
        if (a == 0ull) continue;
        uint64_t x = poly_pow_mod(a, d, n);
        if (x == 1ull || x == n - 1ull) continue;
        int comp = 1;
        for (uint32_t r = 1u; r < s; r++) {
            x = poly_mul_u128(x, x, n);
            if (x == n - 1ull) {
                comp = 0;
                break;
            }
        }
        if (comp) return 0;
    }
    return 1;
}

bm_status bm_poly_validate_prime(uint64_t prime, uint32_t min_ntt_len)
{
    if (min_ntt_len != 0u &&
        (!poly_is_pow2_u32(min_ntt_len) || min_ntt_len > BM_POLY_MAX_NTT_LEN)) {
        return BM_ERR_ARG;
    }
    if (prime < BM_POLY_PRIME_MIN || prime >= BM_POLY_PRIME_MAX) {
        return BM_ERR_RANGE;
    }
    if ((prime & 1ull) == 0ull || !bm_poly_is_prime_u64(prime)) {
        return BM_ERR_RANGE;
    }
    if (min_ntt_len != 0u && ((prime - 1ull) % (uint64_t)min_ntt_len) != 0ull) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_poly_generate_prime(uint32_t bit_width, uint32_t min_ntt_len,
                                 uint64_t *prime_out)
{
    if (prime_out == NULL) return BM_ERR_ARG;
    if (bit_width < 20u || bit_width > 60u) return BM_ERR_RANGE;
    if (min_ntt_len == 0u || !poly_is_pow2_u32(min_ntt_len) ||
        min_ntt_len > BM_POLY_MAX_NTT_LEN) {
        return BM_ERR_ARG;
    }
    const uint64_t lo = (1ull << (bit_width - 1u)) + 1ull;
    const uint64_t hi = (1ull << bit_width) - 1ull;
    const uint64_t step = (uint64_t)min_ntt_len;
    if (step >= hi) return BM_ERR_RANGE;
    uint64_t k = (hi - 1ull) / step;
    while (k > 0ull) {
        const uint64_t cand = k * step + 1ull;
        if (cand < lo) break;
        if (bm_poly_is_prime_u64(cand)) {
            *prime_out = cand;
            return BM_OK;
        }
        k--;
    }
    return BM_ERR_RANGE;
}

static uint64_t poly_find_prim_root(uint64_t p)
{
    uint64_t factors[64];
    uint32_t nf = 0u;
    uint64_t phi = p - 1ull;
    uint64_t n = phi;
    if ((n & 1ull) == 0ull) {
        factors[nf++] = 2ull;
        while ((n & 1ull) == 0ull) n >>= 1;
    }
    for (uint64_t d = 3ull; d * d <= n; d += 2ull) {
        if (n % d == 0ull) {
            factors[nf++] = d;
            while (n % d == 0ull) n /= d;
        }
    }
    if (n > 1ull) factors[nf++] = n;

    for (uint64_t g = 2ull; g < p; g++) {
        int ok = 1;
        for (uint32_t i = 0u; i < nf; i++) {
            if (poly_pow_mod(g, phi / factors[i], p) == 1ull) {
                ok = 0;
                break;
            }
        }
        if (ok) return g;
    }
    return 0ull;
}

static uint64_t poly_mont_neg_inv(uint64_t p)
{
    uint64_t inv = 1ull;
    for (int i = 0; i < 6; i++) inv *= 2ull - p * inv;
    return (uint64_t)(0ull - inv);
}

bm_status bm_poly_context_create(uint64_t prime, uint32_t max_ntt_len,
                                 bm_poly_context **out, char *message,
                                 size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL) {
        poly_set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (max_ntt_len == 0u) {
        uint64_t pm1 = prime > 1ull ? (prime - 1ull) : 0ull;
        uint32_t tz = pm1 != 0ull ? (uint32_t)__builtin_ctzll(pm1) : 0u;
        if (tz > 22u) tz = 22u;
        max_ntt_len = tz >= 6u ? (1u << tz) : 64u;
    }
    if (!poly_is_pow2_u32(max_ntt_len) || max_ntt_len < 64u ||
        max_ntt_len > BM_POLY_MAX_NTT_LEN) {
        poly_set_msg(message, message_size,
                     "max_ntt_len must be a power of two in [64, 2^22]");
        return BM_ERR_ARG;
    }
    bm_status vst = bm_poly_validate_prime(prime, max_ntt_len);
    if (vst != BM_OK) {
        poly_set_msg(message, message_size,
                     "prime must be an NTT-friendly prime < 2^60");
        return vst;
    }
    bm_poly_context *c = (bm_poly_context *)calloc(1u, sizeof(bm_poly_context));
    if (c == NULL) {
        poly_set_msg(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    c->ctx_id =
        atomic_fetch_add_explicit(&g_poly_ctx_seq, 1ull, memory_order_relaxed);
    c->prime = prime;
    c->max_ntt_len = max_ntt_len;
    c->max_lg = poly_log2_u32(max_ntt_len);
    c->prim_root = poly_find_prim_root(prime);
    if (c->prim_root == 0ull) {
        free(c);
        poly_set_msg(message, message_size, "failed to find primitive root");
        return BM_ERR_RANGE;
    }
    c->omega_max =
        poly_pow_mod(c->prim_root, (prime - 1ull) / (uint64_t)max_ntt_len,
                     prime);
    c->omega_max_inv = poly_inv_mod(c->omega_max, prime);

    const uint32_t lz = (uint32_t)__builtin_clzll(prime);
    const uint32_t bits = 64u - lz;
    c->s_m1 = bits - 1u;
    c->sh_hi = 65u - bits;
    const __uint128_t num = ((__uint128_t)1u) << (bits + 63u);
    c->mu = (uint64_t)(num / (__uint128_t)prime);
    c->p_inv = poly_mont_neg_inv(prime);
    c->r_mod_p = (uint64_t)((((__uint128_t)1u) << 64) % (__uint128_t)prime);
    c->r2_mod_p = poly_mul_u128(c->r_mod_p, c->r_mod_p, prime);

    for (uint32_t k = 0u; k <= 22u; k++) {
        const uint64_t inv_n = poly_inv_mod(1ull << k, prime);
        const uint64_t inv_nr = poly_mul_u128(inv_n, c->r_mod_p, prime);
        c->n_inv[k] = inv_n;
        c->n_inv_sh[k] = poly_shoup_const(inv_n, prime);
        c->n_inv_r[k] = inv_nr;
        c->n_inv_r_sh[k] = poly_shoup_const(inv_nr, prime);
    }

    // Split power tables for O(1) omega_max^e for all e < 2^22
    c->pow_lo[0] = 1ull;
    c->ipow_lo[0] = 1ull;
    for (uint32_t i = 1u; i < POLY_POW_TAB; i++) {
        c->pow_lo[i] = poly_mul_u128(c->pow_lo[i - 1u], c->omega_max, prime);
        c->ipow_lo[i] =
            poly_mul_u128(c->ipow_lo[i - 1u], c->omega_max_inv, prime);
    }
    const uint64_t step_hi =
        poly_mul_u128(c->pow_lo[POLY_POW_TAB - 1u], c->omega_max, prime);
    const uint64_t istep_hi =
        poly_mul_u128(c->ipow_lo[POLY_POW_TAB - 1u], c->omega_max_inv, prime);
    c->pow_hi[0] = 1ull;
    c->ipow_hi[0] = 1ull;
    for (uint32_t i = 1u; i < POLY_POW_TAB; i++) {
        c->pow_hi[i] = poly_mul_u128(c->pow_hi[i - 1u], step_hi, prime);
        c->ipow_hi[i] = poly_mul_u128(c->ipow_hi[i - 1u], istep_hi, prime);
    }

    // Prefix cyclic Harvey CT/GS twiddle tables up to min(max_ntt_len, 65536)
    const uint32_t tw_cap =
        max_ntt_len < POLY_TW_CAP ? max_ntt_len : POLY_TW_CAP;
    c->tw_cap = tw_cap;
    c->tw_fwd = (uint64_t *)calloc(tw_cap, sizeof(uint64_t));
    c->tw_fwd_sh = (uint64_t *)calloc(tw_cap, sizeof(uint64_t));
    c->tw_inv = (uint64_t *)calloc(tw_cap, sizeof(uint64_t));
    c->tw_inv_sh = (uint64_t *)calloc(tw_cap, sizeof(uint64_t));
    if (c->tw_fwd == NULL || c->tw_fwd_sh == NULL || c->tw_inv == NULL ||
        c->tw_inv_sh == NULL) {
        bm_poly_context_free(c);
        poly_set_msg(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    c->tw_fwd[0] = 1ull;
    c->tw_fwd_sh[0] = poly_shoup_const(1ull, prime);
    c->tw_inv[0] = 1ull;
    c->tw_inv_sh[0] = poly_shoup_const(1ull, prime);
    const uint32_t tw_lg = poly_log2_u32(tw_cap);
    for (uint32_t s = 0u; s < tw_lg; s++) {
        const uint32_t m = 1u << s;
        const uint32_t shift = c->max_lg - 1u - s;
        for (uint32_t blk = 0u; blk < m; blk++) {
            const uint32_t exp = poly_bitrev_u32(blk, s) << shift;
            const uint64_t wf = poly_omega_pow(c, exp, 0);
            const uint64_t wi = poly_omega_pow(c, exp, 1);
            c->tw_fwd[m + blk] = wf;
            c->tw_fwd_sh[m + blk] = poly_shoup_const(wf, prime);
            c->tw_inv[m + blk] = wi;
            c->tw_inv_sh[m + blk] = poly_shoup_const(wi, prime);
        }
    }
    *out = c;
    return BM_OK;
}

void bm_poly_context_free(bm_poly_context *pctx)
{
    if (pctx == NULL) return;
    free(pctx->tw_fwd);
    free(pctx->tw_fwd_sh);
    free(pctx->tw_inv);
    free(pctx->tw_inv_sh);
    free(pctx);
}

uint64_t bm_poly_context_prime(const bm_poly_context *pctx)
{
    return pctx != NULL ? pctx->prime : 0ull;
}

uint32_t bm_poly_context_max_ntt_len(const bm_poly_context *pctx)
{
    return pctx != NULL ? pctx->max_ntt_len : 0u;
}

uint64_t bm_poly_context_primitive_root(const bm_poly_context *pctx)
{
    return pctx != NULL ? pctx->prim_root : 0ull;
}

bm_status bm_poly_params_check(const bm_poly_params *params,
                               uint32_t allowed_flags, int is_roots)
{
    if (params == NULL) return BM_OK;
    if (is_roots && !isfinite(params->tol)) return BM_ERR_NONFINITE;
    if (params->threads > BM_POLY_MAX_THREADS) return BM_ERR_RANGE;
    if ((params->flags & ~allowed_flags) != 0u) return BM_ERR_ARG;
    if (is_roots) {
        if (params->max_iters > BM_POLY_MAX_ROOTS_ITERS) return BM_ERR_RANGE;
        if (params->tol < 0.0f || params->tol > 0.1f) return BM_ERR_RANGE;
    }
    return BM_OK;
}

uint32_t bm_poly_mul_out_len(uint32_t len_a, uint32_t len_b)
{
    if (len_a == 0u || len_b == 0u) return 0u;
    const uint64_t s = (uint64_t)len_a + (uint64_t)len_b - 1ull;
    if (s > (uint64_t)BM_POLY_MAX_NTT_LEN) return 0u;
    return (uint32_t)s;
}

uint32_t bm_poly_gcd_out_len(uint32_t len_a, uint32_t len_b)
{
    if (len_a == 0u || len_b == 0u) return 0u;
    return len_a > len_b ? len_a : len_b;
}

// Hidden accessors for src/gpu_poly.m
POLY_HIDDEN uint64_t bm_poly_ctx_id(const bm_poly_context *c) { return c->ctx_id; }
POLY_HIDDEN uint64_t bm_poly_ctx_mu(const bm_poly_context *c) { return c->mu; }
POLY_HIDDEN uint32_t bm_poly_ctx_sm1(const bm_poly_context *c) { return c->s_m1; }
POLY_HIDDEN uint32_t bm_poly_ctx_shhi(const bm_poly_context *c) { return c->sh_hi; }
POLY_HIDDEN uint64_t bm_poly_ctx_pinv(const bm_poly_context *c) { return c->p_inv; }
POLY_HIDDEN uint64_t bm_poly_ctx_rmodp(const bm_poly_context *c) { return c->r_mod_p; }
POLY_HIDDEN uint64_t bm_poly_ctx_r2modp(const bm_poly_context *c) { return c->r2_mod_p; }
POLY_HIDDEN uint32_t bm_poly_ctx_max_lg(const bm_poly_context *c) { return c->max_lg; }
POLY_HIDDEN uint32_t bm_poly_ctx_tw_cap(const bm_poly_context *c) { return c->tw_cap; }
POLY_HIDDEN const uint64_t *bm_poly_ctx_ninv(const bm_poly_context *c) { return c->n_inv; }
POLY_HIDDEN const uint64_t *bm_poly_ctx_ninv_sh(const bm_poly_context *c) { return c->n_inv_sh; }
POLY_HIDDEN const uint64_t *bm_poly_ctx_ninv_r(const bm_poly_context *c) { return c->n_inv_r; }
POLY_HIDDEN const uint64_t *bm_poly_ctx_ninv_r_sh(const bm_poly_context *c) { return c->n_inv_r_sh; }
POLY_HIDDEN const uint64_t *bm_poly_ctx_tw_fwd(const bm_poly_context *c) { return c->tw_fwd; }
POLY_HIDDEN const uint64_t *bm_poly_ctx_tw_fwd_sh(const bm_poly_context *c) { return c->tw_fwd_sh; }
POLY_HIDDEN const uint64_t *bm_poly_ctx_tw_inv(const bm_poly_context *c) { return c->tw_inv; }
POLY_HIDDEN const uint64_t *bm_poly_ctx_tw_inv_sh(const bm_poly_context *c) { return c->tw_inv_sh; }
POLY_HIDDEN const uint64_t *bm_poly_ctx_pow_lo(const bm_poly_context *c) { return c->pow_lo; }
POLY_HIDDEN const uint64_t *bm_poly_ctx_pow_hi(const bm_poly_context *c) { return c->pow_hi; }
POLY_HIDDEN const uint64_t *bm_poly_ctx_ipow_lo(const bm_poly_context *c) { return c->ipow_lo; }
POLY_HIDDEN const uint64_t *bm_poly_ctx_ipow_hi(const bm_poly_context *c) { return c->ipow_hi; }

// ---------------------------------------------------------------------------
// 1. 64-Bit Cyclic Harvey/Montgomery NTT (Single-Thread & 10-Core Parallel)
// ---------------------------------------------------------------------------

// Forward cyclic CT NTT in place: normal order -> bit-reversed order.
// Output entries are canonical in [0, p) when reduce_final != 0, else [0, 2p).
static void poly_ntt_fwd_small(const bm_poly_context *c, uint64_t *a,
                               uint32_t n, int reduce_final)
{
    if (n <= 1u) {
        if (n == 1u && reduce_final) {
            a[0] = poly_mod_u64_barrett(a[0], c->prime, c->mu, c->s_m1);
        }
        return;
    }
    const uint64_t p = c->prime;
    const uint64_t p2 = p << 1;
    const uint64_t *tw = c->tw_fwd;
    const uint64_t *tws = c->tw_fwd_sh;
    const uint32_t lg = poly_log2_u32(n);

    for (uint32_t s = 0u; s < lg; s++) {
        const uint32_t m = 1u << s;
        const uint32_t t = n >> (s + 1u);
        for (uint32_t blk = 0u; blk < m; blk++) {
            const uint64_t w = tw[m + blk];
            const uint64_t ws = tws[m + blk];
            uint64_t *p0 = a + ((size_t)blk << (lg - s));
            uint64_t *p1 = p0 + t;
            if (w == 1ull) {
                for (uint32_t j = 0u; j < t; j++) {
                    uint64_t u = p0[j];
                    if (u >= p2) u -= p2;
                    uint64_t v = p1[j];
                    if (v >= p2) v -= p2;
                    p0[j] = u + v;
                    p1[j] = u + p2 - v;
                }
            } else {
                for (uint32_t j = 0u; j < t; j++) {
                    uint64_t u = p0[j];
                    if (u >= p2) u -= p2;
                    const uint64_t v = poly_mul_shoup_lazy(p1[j], w, ws, p);
                    p0[j] = u + v;
                    p1[j] = u + p2 - v;
                }
            }
        }
    }
    if (reduce_final) {
        for (uint32_t i = 0u; i < n; i++) {
            uint64_t r = a[i];
            if (r >= p2) r -= p2;
            if (r >= p) r -= p;
            a[i] = r;
        }
    } else {
        for (uint32_t i = 0u; i < n; i++) {
            uint64_t r = a[i];
            if (r >= p2) r -= p2;
            a[i] = r;
        }
    }
}

// Inverse cyclic GS NTT in place: bit-reversed order -> normal order.
// When use_mont_scale != 0, multiplies by n^-1 * 2^64 mod p (cancelling 1
// Montgomery pointwise product); otherwise multiplies by n^-1 mod p.
static void poly_ntt_inv_small(const bm_poly_context *c, uint64_t *a,
                               uint32_t n, int use_mont_scale)
{
    if (n <= 1u) {
        if (n == 1u) {
            const uint32_t k = 0u;
            const uint64_t sc = use_mont_scale ? c->n_inv_r[k] : c->n_inv[k];
            const uint64_t scs =
                use_mont_scale ? c->n_inv_r_sh[k] : c->n_inv_sh[k];
            a[0] = poly_mul_shoup(a[0], sc, scs, c->prime);
        }
        return;
    }
    const uint64_t p = c->prime;
    const uint64_t p2 = p << 1;
    const uint64_t *tw = c->tw_inv;
    const uint64_t *tws = c->tw_inv_sh;
    const uint32_t lg = poly_log2_u32(n);

    for (int s = (int)lg - 1; s >= 1; s--) {
        const uint32_t su = (uint32_t)s;
        const uint32_t m = 1u << su;
        const uint32_t t = n >> (su + 1u);
        for (uint32_t blk = 0u; blk < m; blk++) {
            const uint64_t w = tw[m + blk];
            const uint64_t ws = tws[m + blk];
            uint64_t *p0 = a + ((size_t)blk << (lg - su));
            uint64_t *p1 = p0 + t;
            if (w == 1ull) {
                for (uint32_t j = 0u; j < t; j++) {
                    const uint64_t u = p0[j];
                    const uint64_t v = p1[j];
                    uint64_t sum = u + v;
                    if (sum >= p2) sum -= p2;
                    uint64_t dif = u + p2 - v;
                    if (dif >= p2) dif -= p2;
                    p0[j] = sum;
                    p1[j] = dif;
                }
            } else {
                for (uint32_t j = 0u; j < t; j++) {
                    const uint64_t u = p0[j];
                    const uint64_t v = p1[j];
                    uint64_t sum = u + v;
                    if (sum >= p2) sum -= p2;
                    p0[j] = sum;
                    p1[j] = poly_mul_shoup_lazy(u + p2 - v, w, ws, p);
                }
            }
        }
    }
    // Final stage s == 0 (tw[1] == 1) fused with scaling
    const uint32_t h = n >> 1;
    const uint64_t sc = use_mont_scale ? c->n_inv_r[lg] : c->n_inv[lg];
    const uint64_t scs = use_mont_scale ? c->n_inv_r_sh[lg] : c->n_inv_sh[lg];
    for (uint32_t j = 0u; j < h; j++) {
        const uint64_t u = a[j];
        const uint64_t v = a[j + h];
        a[j] = poly_mul_shoup(u + v, sc, scs, p);
        a[j + h] = poly_mul_shoup(u + p2 - v, sc, scs, p);
    }
}

// Forward cyclic CT NTT for any power-of-two n <= max_ntt_len, using exact
// twisted sub-blocks of size sub_n <= 4096 when n > POLY_TW_CAP (or when
// n >= 8192 for L1 cache locality and multi-threading).
typedef struct poly_ntt_par_ctx {
    const bm_poly_context *c;
    uint64_t *a;
    uint32_t n;
    uint32_t lg;
    uint32_t k_top;
    uint32_t sub_n;
    uint32_t n_blocks;
    uint32_t stage_s;
    uint32_t threads;
    int reduce_final;
    int use_mont_scale;
} poly_ntt_par_ctx;

static void poly_ntt_top_stage_worker(void *vctx, uint32_t tid)
{
    const poly_ntt_par_ctx *x = (const poly_ntt_par_ctx *)vctx;
    const bm_poly_context *c = x->c;
    const uint64_t p = c->prime;
    const uint64_t p2 = p << 1;
    const uint32_t s = x->stage_s;
    const uint32_t m = 1u << s;
    const uint32_t t = x->n >> (s + 1u);
    const uint32_t total_bf = x->n >> 1;
    const uint32_t bf0 = (uint32_t)(((uint64_t)total_bf * tid) / x->threads);
    const uint32_t bf1 =
        (uint32_t)(((uint64_t)total_bf * (tid + 1u)) / x->threads);
    const uint32_t t_lg = x->lg - 1u - s;
    const uint32_t t_mask = t - 1u;
    for (uint32_t bf = bf0; bf < bf1;) {
        const uint32_t blk = bf >> t_lg;
        const uint32_t j0 = bf & t_mask;
        const uint32_t rem = t - j0;
        const uint32_t step = (bf1 - bf) < rem ? (bf1 - bf) : rem;
        const uint64_t w = c->tw_fwd[m + blk];
        const uint64_t ws = c->tw_fwd_sh[m + blk];
        uint64_t *p0 = x->a + ((size_t)blk << (t_lg + 1u)) + j0;
        uint64_t *p1 = p0 + t;
        if (w == 1ull) {
            for (uint32_t j = 0u; j < step; j++) {
                uint64_t u = p0[j];
                if (u >= p2) u -= p2;
                uint64_t v = p1[j];
                if (v >= p2) v -= p2;
                p0[j] = u + v;
                p1[j] = u + p2 - v;
            }
        } else {
            for (uint32_t j = 0u; j < step; j++) {
                uint64_t u = p0[j];
                if (u >= p2) u -= p2;
                const uint64_t v = poly_mul_shoup_lazy(p1[j], w, ws, p);
                p0[j] = u + v;
                p1[j] = u + p2 - v;
            }
        }
        bf += step;
    }
}

static void poly_ntt_fwd_sub_worker(void *vctx, uint32_t tid)
{
    const poly_ntt_par_ctx *x = (const poly_ntt_par_ctx *)vctx;
    const bm_poly_context *c = x->c;
    const uint64_t p = c->prime;
    const uint64_t p2 = p << 1;
    const uint32_t sub_n = x->sub_n;
    const uint32_t k_top = x->k_top;
    const uint32_t b0 = (uint32_t)(((uint64_t)x->n_blocks * tid) / x->threads);
    const uint32_t b1 =
        (uint32_t)(((uint64_t)x->n_blocks * (tid + 1u)) / x->threads);
    const uint32_t shift_max = c->max_lg - x->lg;

    for (uint32_t blk = b0; blk < b1; blk++) {
        uint64_t *ptr = x->a + (size_t)blk * sub_n;
        const uint32_t e0 = poly_bitrev_u32(blk, k_top) << shift_max;
        if (e0 != 0u) {
            const uint64_t alpha = poly_omega_pow(c, e0, 0);
            const uint64_t alpha_sh = poly_shoup_const(alpha, p);
            uint64_t cur = 1ull;
            uint64_t v0 = ptr[0];
            if (v0 >= p2) v0 -= p2;
            if (v0 >= p) v0 -= p;
            ptr[0] = v0;
            for (uint32_t j = 1u; j < sub_n; j++) {
                cur = poly_mul_shoup(cur, alpha, alpha_sh, p);
                uint64_t v = ptr[j];
                if (v >= p2) v -= p2;
                if (v >= p) v -= p;
                ptr[j] = poly_mul_barrett(v, cur, p, c->mu, c->s_m1, c->sh_hi);
            }
        }
        poly_ntt_fwd_small(c, ptr, sub_n, x->reduce_final);
    }
}

static void poly_ntt_inv_sub_worker(void *vctx, uint32_t tid)
{
    const poly_ntt_par_ctx *x = (const poly_ntt_par_ctx *)vctx;
    const bm_poly_context *c = x->c;
    const uint64_t p = c->prime;
    const uint64_t p2 = p << 1;
    const uint32_t sub_n = x->sub_n;
    const uint32_t sub_lg = poly_log2_u32(sub_n);
    const uint32_t k_top = x->k_top;
    const uint32_t b0 = (uint32_t)(((uint64_t)x->n_blocks * tid) / x->threads);
    const uint32_t b1 =
        (uint32_t)(((uint64_t)x->n_blocks * (tid + 1u)) / x->threads);
    const uint32_t shift_max = c->max_lg - x->lg;
    const uint64_t *tw = c->tw_inv;
    const uint64_t *tws = c->tw_inv_sh;

    for (uint32_t blk = b0; blk < b1; blk++) {
        uint64_t *ptr = x->a + (size_t)blk * sub_n;
        // Unscaled cyclic GS INTT on sub_n elements
        for (int s = (int)sub_lg - 1; s >= 0; s--) {
            const uint32_t su = (uint32_t)s;
            const uint32_t m = 1u << su;
            const uint32_t t = sub_n >> (su + 1u);
            for (uint32_t sb = 0u; sb < m; sb++) {
                const uint64_t w = tw[m + sb];
                const uint64_t ws = tws[m + sb];
                uint64_t *p0 = ptr + ((size_t)sb << (sub_lg - su));
                uint64_t *p1 = p0 + t;
                if (w == 1ull) {
                    for (uint32_t j = 0u; j < t; j++) {
                        const uint64_t u = p0[j];
                        const uint64_t v = p1[j];
                        uint64_t sum = u + v;
                        if (sum >= p2) sum -= p2;
                        uint64_t dif = u + p2 - v;
                        if (dif >= p2) dif -= p2;
                        p0[j] = sum;
                        p1[j] = dif;
                    }
                } else {
                    for (uint32_t j = 0u; j < t; j++) {
                        const uint64_t u = p0[j];
                        const uint64_t v = p1[j];
                        uint64_t sum = u + v;
                        if (sum >= p2) sum -= p2;
                        p0[j] = sum;
                        p1[j] = poly_mul_shoup_lazy(u + p2 - v, w, ws, p);
                    }
                }
            }
        }
        // Untwist by omega_max^-(j * e0)
        const uint32_t e0 = poly_bitrev_u32(blk, k_top) << shift_max;
        if (e0 != 0u) {
            const uint64_t ialpha = poly_omega_pow(c, e0, 1);
            const uint64_t ialpha_sh = poly_shoup_const(ialpha, p);
            uint64_t cur = 1ull;
            for (uint32_t j = 1u; j < sub_n; j++) {
                cur = poly_mul_shoup(cur, ialpha, ialpha_sh, p);
                uint64_t v = ptr[j];
                if (v >= p2) v -= p2;
                if (v >= p) v -= p;
                ptr[j] = poly_mul_barrett(v, cur, p, c->mu, c->s_m1, c->sh_hi);
            }
        }
    }
}

static void poly_ntt_inv_top_stage_worker(void *vctx, uint32_t tid)
{
    const poly_ntt_par_ctx *x = (const poly_ntt_par_ctx *)vctx;
    const bm_poly_context *c = x->c;
    const uint64_t p = c->prime;
    const uint64_t p2 = p << 1;
    const uint32_t s = x->stage_s;
    const uint32_t m = 1u << s;
    const uint32_t t = x->n >> (s + 1u);
    const uint32_t total_bf = x->n >> 1;
    const uint32_t bf0 = (uint32_t)(((uint64_t)total_bf * tid) / x->threads);
    const uint32_t bf1 =
        (uint32_t)(((uint64_t)total_bf * (tid + 1u)) / x->threads);
    const uint32_t t_lg = x->lg - 1u - s;
    const uint32_t t_mask = t - 1u;
    if (s == 0u) {
        const uint64_t sc =
            x->use_mont_scale ? c->n_inv_r[x->lg] : c->n_inv[x->lg];
        const uint64_t scs =
            x->use_mont_scale ? c->n_inv_r_sh[x->lg] : c->n_inv_sh[x->lg];
        for (uint32_t j = bf0; j < bf1; j++) {
            const uint64_t u = x->a[j];
            const uint64_t v = x->a[j + t];
            x->a[j] = poly_mul_shoup(u + v, sc, scs, p);
            x->a[j + t] = poly_mul_shoup(u + p2 - v, sc, scs, p);
        }
        return;
    }
    for (uint32_t bf = bf0; bf < bf1;) {
        const uint32_t blk = bf >> t_lg;
        const uint32_t j0 = bf & t_mask;
        const uint32_t rem = t - j0;
        const uint32_t step = (bf1 - bf) < rem ? (bf1 - bf) : rem;
        const uint64_t w = c->tw_inv[m + blk];
        const uint64_t ws = c->tw_inv_sh[m + blk];
        uint64_t *p0 = x->a + ((size_t)blk << (t_lg + 1u)) + j0;
        uint64_t *p1 = p0 + t;
        if (w == 1ull) {
            for (uint32_t j = 0u; j < step; j++) {
                const uint64_t u = p0[j];
                const uint64_t v = p1[j];
                uint64_t sum = u + v;
                if (sum >= p2) sum -= p2;
                uint64_t dif = u + p2 - v;
                if (dif >= p2) dif -= p2;
                p0[j] = sum;
                p1[j] = dif;
            }
        } else {
            for (uint32_t j = 0u; j < step; j++) {
                const uint64_t u = p0[j];
                const uint64_t v = p1[j];
                uint64_t sum = u + v;
                if (sum >= p2) sum -= p2;
                p0[j] = sum;
                p1[j] = poly_mul_shoup_lazy(u + p2 - v, w, ws, p);
            }
        }
        bf += step;
    }
}

static void poly_ntt_fwd(const bm_poly_context *c, uint64_t *a, uint32_t n,
                         uint32_t threads, int reduce_final)
{
    if (n <= 4096u || (n <= c->tw_cap && threads <= 1u)) {
        poly_ntt_fwd_small(c, a, n, reduce_final);
        return;
    }
    const uint32_t lg = poly_log2_u32(n);
    const uint32_t sub_n = 4096u;
    const uint32_t sub_lg = 12u;
    const uint32_t k_top = lg - sub_lg;
    const uint32_t n_blocks = 1u << k_top;
    uint32_t nt = threads < 1u ? 1u : threads;
    if (nt > n_blocks && n < 32768u) nt = n_blocks;

    poly_ntt_par_ctx ctx = {
        .c = c,
        .a = a,
        .n = n,
        .lg = lg,
        .k_top = k_top,
        .sub_n = sub_n,
        .n_blocks = n_blocks,
        .stage_s = 0u,
        .threads = nt,
        .reduce_final = reduce_final,
        .use_mont_scale = 0,
    };
    for (uint32_t s = 0u; s < k_top; s++) {
        ctx.stage_s = s;
        if (nt > 1u && n >= 16384u) {
            bm_sme_pool_run(poly_ntt_top_stage_worker, &ctx, nt);
        } else {
            ctx.threads = 1u;
            poly_ntt_top_stage_worker(&ctx, 0u);
            ctx.threads = nt;
        }
    }
    uint32_t sub_nt = nt < n_blocks ? nt : n_blocks;
    ctx.threads = sub_nt;
    if (sub_nt > 1u) {
        bm_sme_pool_run(poly_ntt_fwd_sub_worker, &ctx, sub_nt);
    } else {
        poly_ntt_fwd_sub_worker(&ctx, 0u);
    }
}

static void poly_ntt_inv(const bm_poly_context *c, uint64_t *a, uint32_t n,
                         uint32_t threads, int use_mont_scale)
{
    if (n <= 4096u || (n <= c->tw_cap && threads <= 1u)) {
        poly_ntt_inv_small(c, a, n, use_mont_scale);
        return;
    }
    const uint32_t lg = poly_log2_u32(n);
    const uint32_t sub_n = 4096u;
    const uint32_t sub_lg = 12u;
    const uint32_t k_top = lg - sub_lg;
    const uint32_t n_blocks = 1u << k_top;
    uint32_t nt = threads < 1u ? 1u : threads;
    if (nt > n_blocks && n < 32768u) nt = n_blocks;

    poly_ntt_par_ctx ctx = {
        .c = c,
        .a = a,
        .n = n,
        .lg = lg,
        .k_top = k_top,
        .sub_n = sub_n,
        .n_blocks = n_blocks,
        .stage_s = 0u,
        .threads = nt < n_blocks ? nt : n_blocks,
        .reduce_final = 1,
        .use_mont_scale = use_mont_scale,
    };
    if (ctx.threads > 1u) {
        bm_sme_pool_run(poly_ntt_inv_sub_worker, &ctx, ctx.threads);
    } else {
        poly_ntt_inv_sub_worker(&ctx, 0u);
    }
    ctx.threads = nt;
    for (int s = (int)k_top - 1; s >= 0; s--) {
        ctx.stage_s = (uint32_t)s;
        if (nt > 1u && n >= 16384u) {
            bm_sme_pool_run(poly_ntt_inv_top_stage_worker, &ctx, nt);
        } else {
            ctx.threads = 1u;
            poly_ntt_inv_top_stage_worker(&ctx, 0u);
            ctx.threads = nt;
        }
    }
}

// ---------------------------------------------------------------------------
// Core Single-Polynomial Operations (Mul, Inv, DivRem)
// ---------------------------------------------------------------------------

static void poly_mul_schoolbook(const bm_poly_context *c, const uint64_t *a,
                                uint32_t la, const uint64_t *b, uint32_t lb,
                                uint64_t *out)
{
    const uint64_t p = c->prime;
    const uint64_t mu = c->mu;
    const uint32_t sm1 = c->s_m1;
    const uint32_t lo = la + lb - 1u;
    for (uint32_t k = 0u; k < lo; k++) {
        const uint32_t i0 = (k >= lb) ? (k - lb + 1u) : 0u;
        const uint32_t i1 = (k < la) ? k : (la - 1u);
        __uint128_t acc = 0u;
        for (uint32_t i = i0; i <= i1; i++) {
            const uint64_t ai = poly_mod_u64_barrett(a[i], p, mu, sm1);
            const uint64_t bi = poly_mod_u64_barrett(b[k - i], p, mu, sm1);
            acc += (__uint128_t)ai * (__uint128_t)bi;
            // Flush every 16 terms so acc never approaches 2^128 (p < 2^60)
            if (((i - i0) & 15u) == 15u) acc %= (__uint128_t)p;
        }
        out[k] = (uint64_t)(acc % (__uint128_t)p);
    }
}

typedef struct poly_pw_ctx {
    const bm_poly_context *c;
    uint64_t *fa;
    const uint64_t *fb;
    uint32_t n;
    uint32_t threads;
    int is_sq;
} poly_pw_ctx;

static void poly_pw_mul_worker(void *vctx, uint32_t tid)
{
    const poly_pw_ctx *x = (const poly_pw_ctx *)vctx;
    const uint64_t p = x->c->prime;
    const uint64_t pinv = x->c->p_inv;
    const uint32_t i0 = (uint32_t)(((uint64_t)x->n * tid) / x->threads);
    const uint32_t i1 = (uint32_t)(((uint64_t)x->n * (tid + 1u)) / x->threads);
    if (x->is_sq) {
        for (uint32_t i = i0; i < i1; i++) {
            const uint64_t v = x->fa[i];
            x->fa[i] = poly_mul_mont(v, v, p, pinv);
        }
    } else {
        for (uint32_t i = i0; i < i1; i++) {
            x->fa[i] = poly_mul_mont(x->fa[i], x->fb[i], p, pinv);
        }
    }
}

// Single polynomial multiply using caller-provided scratch of 2*N words (or
// 1*N words when a == b && la == lb) if scratch != NULL.
static bm_status poly_mul_one(const bm_poly_context *c, const uint64_t *a,
                              uint32_t la, const uint64_t *b, uint32_t lb,
                              uint64_t *out, uint32_t threads,
                              uint64_t *scratch, uint32_t scratch_cap)
{
    const uint32_t lo = la + lb - 1u;
    if (la <= 32u || lb <= 32u || lo <= 64u) {
        poly_mul_schoolbook(c, a, la, b, lb, out);
        return BM_OK;
    }
    const uint32_t n = poly_next_pow2_u32(lo);
    if (n == 0u || n > c->max_ntt_len) return BM_ERR_RANGE;
    const int is_sq = (a == b && la == lb);
    const uint32_t need = is_sq ? n : (2u * n);
    uint64_t *buf = scratch;
    int owned = 0;
    if (buf == NULL || scratch_cap < need) {
        buf = (uint64_t *)malloc((size_t)need * sizeof(uint64_t));
        if (buf == NULL) return BM_ERR_MEMORY;
        owned = 1;
    }
    uint64_t *fa = buf;
    uint64_t *fb = is_sq ? fa : (buf + n);
    const uint64_t p = c->prime;
    const uint64_t mu = c->mu;
    const uint32_t sm1 = c->s_m1;

    for (uint32_t i = 0u; i < la; i++) {
        fa[i] = poly_mod_u64_barrett(a[i], p, mu, sm1);
    }
    memset(fa + la, 0, (size_t)(n - la) * sizeof(uint64_t));
    poly_ntt_fwd(c, fa, n, threads, 0);

    if (!is_sq) {
        for (uint32_t i = 0u; i < lb; i++) {
            fb[i] = poly_mod_u64_barrett(b[i], p, mu, sm1);
        }
        memset(fb + lb, 0, (size_t)(n - lb) * sizeof(uint64_t));
        poly_ntt_fwd(c, fb, n, threads, 0);
    }

    poly_pw_ctx pw = {c, fa, fb, n, threads > 1u ? threads : 1u, is_sq};
    if (pw.threads > 1u && n >= 16384u) {
        bm_sme_pool_run(poly_pw_mul_worker, &pw, pw.threads);
    } else {
        pw.threads = 1u;
        poly_pw_mul_worker(&pw, 0u);
    }
    poly_ntt_inv(c, fa, n, threads, 1);
    memcpy(out, fa, (size_t)lo * sizeof(uint64_t));
    if (owned) free(buf);
    return BM_OK;
}

// Single polynomial power-series inversion B = A^-1 mod (x^n_out, p) via
// O(m^2) base case up to 32 + cyclic-wrap Newton doubling (N = 2m).
static bm_status poly_inv_one(const bm_poly_context *c, const uint64_t *a,
                              uint32_t la, uint32_t n_out, uint64_t *out,
                              uint32_t threads)
{
    const uint64_t p = c->prime;
    const uint64_t mu = c->mu;
    const uint32_t sm1 = c->s_m1;
    const uint32_t shhi = c->sh_hi;
    const uint64_t pinv = c->p_inv;
    const uint64_t a0 = poly_mod_u64_barrett(a[0], p, mu, sm1);
    if (a0 == 0ull) return BM_ERR_RANGE;

    const uint64_t inv0 = poly_inv_mod(a0, p);
    const uint32_t base_m = n_out < 32u ? n_out : 32u;
    out[0] = inv0;
    for (uint32_t k = 1u; k < base_m; k++) {
        const uint32_t jmax = k < la ? k : (la - 1u);
        __uint128_t acc = 0u;
        for (uint32_t j = 1u; j <= jmax; j++) {
            const uint64_t aj = poly_mod_u64_barrett(a[j], p, mu, sm1);
            acc += (__uint128_t)aj * (__uint128_t)out[k - j];
            if ((j & 15u) == 15u) acc %= (__uint128_t)p;
        }
        const uint64_t s = (uint64_t)(acc % (__uint128_t)p);
        out[k] = poly_mul_barrett(poly_neg_mod(s, p), inv0, p, mu, sm1, shhi);
    }
    if (n_out <= base_m) return BM_OK;

    const uint32_t n_full = poly_next_pow2_u32(n_out);
    if (n_full == 0u || n_full > c->max_ntt_len) return BM_ERR_RANGE;
    uint64_t *ta = (uint64_t *)malloc((size_t)n_full * 3u * sizeof(uint64_t));
    if (ta == NULL) return BM_ERR_MEMORY;
    uint64_t *tb = ta + n_full;
    uint64_t *te = tb + n_full;

    uint32_t m = base_m;
    while (m < n_out) {
        const uint32_t n2 = m << 1;
        const uint32_t L = n2 < n_out ? n2 : n_out;
        const uint32_t alen = L < la ? L : la;

        // ta = NTT_{2m}(A[0..alen-1])
        for (uint32_t i = 0u; i < alen; i++) {
            ta[i] = poly_mod_u64_barrett(a[i], p, mu, sm1);
        }
        memset(ta + alen, 0, (size_t)(n2 - alen) * sizeof(uint64_t));
        poly_ntt_fwd(c, ta, n2, threads, 0);

        // tb = NTT_{2m}(B[0..m-1])
        memcpy(tb, out, (size_t)m * sizeof(uint64_t));
        memset(tb + m, 0, (size_t)m * sizeof(uint64_t));
        poly_ntt_fwd(c, tb, n2, threads, 0);

        // te = INTT_{2m}(ta * tb) -> high half [m..2m-1] is exact error E
        for (uint32_t i = 0u; i < n2; i++) {
            te[i] = poly_mul_mont(ta[i], tb[i], p, pinv);
        }
        poly_ntt_inv(c, te, n2, threads, 1);

        // Shift E into [0..m-1], zero [m..2m-1], NTT_{2m}(E)
        memcpy(te, te + m, (size_t)m * sizeof(uint64_t));
        memset(te + m, 0, (size_t)m * sizeof(uint64_t));
        poly_ntt_fwd(c, te, n2, threads, 0);

        // te = INTT_{2m}(-tb * te) -> [0..L-m-1] is B[m..L-1]
        for (uint32_t i = 0u; i < n2; i++) {
            uint64_t pr = poly_mul_mont(tb[i], te[i], p, pinv);
            te[i] = poly_neg_mod(pr, p);
        }
        poly_ntt_inv(c, te, n2, threads, 1);
        memcpy(out + m, te, (size_t)(L - m) * sizeof(uint64_t));
        m = n2;
    }
    free(ta);
    return BM_OK;
}

static int64_t poly_true_deg(const bm_poly_context *c, const uint64_t *a,
                             uint32_t len)
{
    const uint64_t p = c->prime;
    const uint64_t mu = c->mu;
    const uint32_t sm1 = c->s_m1;
    for (int64_t i = (int64_t)len - 1; i >= 0; i--) {
        if (poly_mod_u64_barrett(a[i], p, mu, sm1) != 0ull) return i;
    }
    return -1;
}

// Single polynomial Euclidean divrem: A = Q * B + R, deg(R) < deg(B).
// q_out has len_a words, r_out has len_b words (both zero-padded).
static bm_status poly_divrem_one(const bm_poly_context *c, const uint64_t *a,
                                 uint32_t la, const uint64_t *b, uint32_t lb,
                                 uint64_t *q_out, uint64_t *r_out,
                                 uint32_t threads)
{
    const uint64_t p = c->prime;
    const uint64_t mu = c->mu;
    const uint32_t sm1 = c->s_m1;
    const uint32_t shhi = c->sh_hi;

    const int64_t db = poly_true_deg(c, b, lb);
    if (db < 0) return BM_ERR_RANGE;
    const int64_t da = poly_true_deg(c, a, la);

    memset(q_out, 0, (size_t)la * sizeof(uint64_t));
    memset(r_out, 0, (size_t)lb * sizeof(uint64_t));

    if (da < 0) return BM_OK;
    if (da < db) {
        for (int64_t i = 0; i <= da; i++) {
            r_out[i] = poly_mod_u64_barrett(a[i], p, mu, sm1);
        }
        return BM_OK;
    }
    if (db == 0) {
        const uint64_t inv_b0 =
            poly_inv_mod(poly_mod_u64_barrett(b[0], p, mu, sm1), p);
        for (int64_t i = 0; i <= da; i++) {
            const uint64_t ai = poly_mod_u64_barrett(a[i], p, mu, sm1);
            q_out[i] = poly_mul_barrett(ai, inv_b0, p, mu, sm1, shhi);
        }
        return BM_OK;
    }

    const uint32_t u_da = (uint32_t)da;
    const uint32_t u_db = (uint32_t)db;
    const uint32_t q_len = u_da - u_db + 1u;

    // Small schoolbook long division when q_len <= 64 or u_db <= 32
    if (q_len <= 64u || u_db <= 32u) {
        uint64_t *rem = (uint64_t *)malloc((size_t)(u_da + 1u) * sizeof(uint64_t));
        if (rem == NULL) return BM_ERR_MEMORY;
        for (uint32_t i = 0u; i <= u_da; i++) {
            rem[i] = poly_mod_u64_barrett(a[i], p, mu, sm1);
        }
        const uint64_t lcb = poly_mod_u64_barrett(b[u_db], p, mu, sm1);
        const uint64_t inv_lcb = poly_inv_mod(lcb, p);
        for (int64_t i = (int64_t)q_len - 1; i >= 0; i--) {
            const uint64_t top = rem[(uint32_t)i + u_db];
            if (top == 0ull) continue;
            const uint64_t qi = poly_mul_barrett(top, inv_lcb, p, mu, sm1, shhi);
            q_out[i] = qi;
            for (uint32_t j = 0u; j <= u_db; j++) {
                const uint64_t bj = poly_mod_u64_barrett(b[j], p, mu, sm1);
                const uint64_t pr = poly_mul_barrett(qi, bj, p, mu, sm1, shhi);
                rem[(uint32_t)i + j] = poly_sub_mod(rem[(uint32_t)i + j], pr, p);
            }
        }
        memcpy(r_out, rem, (size_t)u_db * sizeof(uint64_t));
        free(rem);
        return BM_OK;
    }

    // Sieveking-Kung / Newton reciprocal division
    const uint32_t rev_b_len = q_len < (u_db + 1u) ? q_len : (u_db + 1u);
    const uint32_t q_mul_len = q_len + q_len - 1u;
    const uint32_t qb_len =
        (q_len < u_db ? q_len : u_db) + u_db - 1u;
    const size_t tmp_words =
        (size_t)q_len * 3u + (size_t)(q_mul_len > qb_len ? q_mul_len : qb_len);
    uint64_t *mem = (uint64_t *)malloc(tmp_words * sizeof(uint64_t));
    if (mem == NULL) return BM_ERR_MEMORY;
    uint64_t *rev_a = mem;
    uint64_t *rev_b = rev_a + q_len;
    uint64_t *inv_rb = rev_b + q_len;
    uint64_t *prod = inv_rb + q_len;

    for (uint32_t i = 0u; i < q_len; i++) {
        rev_a[i] = poly_mod_u64_barrett(a[u_da - i], p, mu, sm1);
    }
    for (uint32_t i = 0u; i < rev_b_len; i++) {
        rev_b[i] = poly_mod_u64_barrett(b[u_db - i], p, mu, sm1);
    }

    bm_status st = poly_inv_one(c, rev_b, rev_b_len, q_len, inv_rb, threads);
    if (st != BM_OK) {
        free(mem);
        return st;
    }
    st = poly_mul_one(c, rev_a, q_len, inv_rb, q_len, prod, threads, NULL, 0u);
    if (st != BM_OK) {
        free(mem);
        return st;
    }
    for (uint32_t i = 0u; i < q_len; i++) q_out[i] = prod[q_len - 1u - i];

    // Exact truncated remainder: R = A[0..db-1] - (Q[0..min(q_len,db)-1] *
    // B[0..db-1])[0..db-1] mod p
    const uint32_t q_tr = q_len < u_db ? q_len : u_db;
    st = poly_mul_one(c, q_out, q_tr, b, u_db, prod, threads, NULL, 0u);
    if (st != BM_OK) {
        free(mem);
        return st;
    }
    for (uint32_t i = 0u; i < u_db; i++) {
        const uint64_t ai = poly_mod_u64_barrett(a[i], p, mu, sm1);
        r_out[i] = poly_sub_mod(ai, prod[i], p);
    }
    free(mem);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3 & 4. Subproduct Tree, BLS Multipoint Evaluation, & Lagrange Interpolation
// ---------------------------------------------------------------------------

typedef struct poly_tree {
    uint32_t m;      // exact number of points
    uint32_t K;      // next_pow2(m) (>= 64)
    uint32_t lg_k;
    uint32_t l0;     // base leaf level (5 -> s = 32)
    uint64_t *coeff; // (lg_k - l0 + 1) * K words
    uint64_t *ntt;   // (lg_k - l0) * 2 * K words
} poly_tree;

static inline uint32_t tree_node_deg(uint32_t m, uint32_t s, uint32_t j)
{
    const uint32_t start = j * s;
    if (start >= m) return 0u;
    const uint32_t rem = m - start;
    return rem < s ? rem : s;
}

// Builds a monic polynomial prod_{i=0}^{d-1} (x - pts[i]) into out[0..d]
// (out[d] = 1). d in [0, 32].
static void poly_leaf_prod(const bm_poly_context *c, const uint64_t *pts,
                           uint32_t d, uint64_t *out)
{
    const uint64_t p = c->prime;
    const uint64_t mu = c->mu;
    const uint32_t sm1 = c->s_m1;
    const uint32_t shhi = c->sh_hi;
    out[0] = 1ull;
    for (uint32_t i = 0u; i < d; i++) {
        const uint64_t xi = poly_mod_u64_barrett(pts[i], p, mu, sm1);
        out[i + 1u] = 1ull;
        for (uint32_t j = i; j > 0u; j--) {
            const uint64_t pr = poly_mul_barrett(out[j], xi, p, mu, sm1, shhi);
            out[j] = poly_sub_mod(out[j - 1u], pr, p);
        }
        out[0] = poly_neg_mod(poly_mul_barrett(out[0], xi, p, mu, sm1, shhi), p);
    }
}

static void poly_tree_free(poly_tree *T)
{
    if (T == NULL) return;
    free(T->coeff);
    free(T->ntt);
    T->coeff = NULL;
    T->ntt = NULL;
}

typedef struct poly_tree_lvl_ctx {
    const bm_poly_context *c;
    const uint64_t *pts;
    poly_tree *T;
    uint32_t lvl;
    uint32_t threads;
    uint32_t inner_threads;
    _Atomic int err_code;
} poly_tree_lvl_ctx;

static void poly_tree_leaf_worker(void *vctx, uint32_t tid)
{
    const poly_tree_lvl_ctx *x = (const poly_tree_lvl_ctx *)vctx;
    const poly_tree *T = x->T;
    const uint32_t s = 1u << T->l0;
    const uint32_t n_nodes = T->K >> T->l0;
    const uint32_t j0 = (uint32_t)(((uint64_t)n_nodes * tid) / x->threads);
    const uint32_t j1 =
        (uint32_t)(((uint64_t)n_nodes * (tid + 1u)) / x->threads);
    uint64_t tmp[POLY_LEAF_TREE + 1u];

    for (uint32_t j = j0; j < j1; j++) {
        uint64_t *dst = T->coeff + (size_t)j * s;
        const uint32_t d = tree_node_deg(T->m, s, j);
        if (d == 0u) {
            memset(dst, 0, (size_t)s * sizeof(uint64_t));
            dst[0] = 1ull;
        } else {
            poly_leaf_prod(x->c, x->pts + (size_t)j * s, d, tmp);
            if (d == s) {
                memcpy(dst, tmp, (size_t)s * sizeof(uint64_t));
            } else {
                memcpy(dst, tmp, (size_t)(d + 1u) * sizeof(uint64_t));
                memset(dst + d + 1u, 0, (size_t)(s - d - 1u) * sizeof(uint64_t));
            }
        }
    }
}

static void poly_tree_up_worker(void *vctx, uint32_t tid)
{
    poly_tree_lvl_ctx *x = (poly_tree_lvl_ctx *)vctx;
    const bm_poly_context *c = x->c;
    const poly_tree *T = x->T;
    const uint32_t l = x->lvl;
    const uint32_t s = 1u << l;
    const uint32_t s2 = s << 1;
    const uint32_t n_par = T->K >> (l + 1u);
    const uint32_t j0 = (uint32_t)(((uint64_t)n_par * tid) / x->threads);
    const uint32_t j1 = (uint32_t)(((uint64_t)n_par * (tid + 1u)) / x->threads);
    const uint64_t *src_lvl = T->coeff + (size_t)(l - T->l0) * T->K;
    uint64_t *dst_lvl = T->coeff + (size_t)(l + 1u - T->l0) * T->K;
    uint64_t *ntt_lvl = T->ntt + (size_t)(l - T->l0) * (2u * T->K);
    const uint64_t p = c->prime;
    const uint64_t pinv = c->p_inv;
    const uint32_t inner_th = x->inner_threads;

    uint64_t *prod = (uint64_t *)malloc((size_t)s2 * sizeof(uint64_t));
    if (prod == NULL) {
        atomic_store_explicit(&x->err_code, (int)BM_ERR_MEMORY,
                              memory_order_relaxed);
        return;
    }

    for (uint32_t j = j0; j < j1; j++) {
        const uint32_t dL = tree_node_deg(T->m, s, 2u * j);
        const uint32_t dR = tree_node_deg(T->m, s, 2u * j + 1u);
        const uint32_t dV = dL + dR;
        uint64_t *dst = dst_lvl + (size_t)j * s2;
        if (dV == 0u) {
            memset(dst, 0, (size_t)s2 * sizeof(uint64_t));
            dst[0] = 1ull;
            continue;
        }
        const uint64_t *mL = src_lvl + (size_t)(2u * j) * s;
        if (dR == 0u) {
            if (dL == s) {
                memcpy(dst, mL, (size_t)s * sizeof(uint64_t));
                dst[s] = 1ull;
                memset(dst + s + 1u, 0, (size_t)(s - 1u) * sizeof(uint64_t));
            } else {
                memcpy(dst, mL, (size_t)(dL + 1u) * sizeof(uint64_t));
                memset(dst + dL + 1u, 0,
                       (size_t)(s2 - dL - 1u) * sizeof(uint64_t));
            }
            continue;
        }
        const uint64_t *mR = src_lvl + (size_t)(2u * j + 1u) * s;
        uint64_t *nL = ntt_lvl + (size_t)(2u * j) * s2;
        uint64_t *nR = ntt_lvl + (size_t)(2u * j + 1u) * s2;

        // dL is guaranteed == s when dR > 0
        memcpy(nL, mL, (size_t)s * sizeof(uint64_t));
        nL[s] = 1ull;
        memset(nL + s + 1u, 0, (size_t)(s - 1u) * sizeof(uint64_t));
        poly_ntt_fwd(c, nL, s2, inner_th, 0);

        if (dR == s) {
            memcpy(nR, mR, (size_t)s * sizeof(uint64_t));
            nR[s] = 1ull;
            memset(nR + s + 1u, 0, (size_t)(s - 1u) * sizeof(uint64_t));
        } else {
            memcpy(nR, mR, (size_t)(dR + 1u) * sizeof(uint64_t));
            memset(nR + dR + 1u, 0, (size_t)(s2 - dR - 1u) * sizeof(uint64_t));
        }
        poly_ntt_fwd(c, nR, s2, inner_th, 0);

        for (uint32_t k = 0u; k < s2; k++) {
            prod[k] = poly_mul_mont(nL[k], nR[k], p, pinv);
        }
        poly_ntt_inv(c, prod, s2, inner_th, 1);
        if (dV == s2) {
            prod[0] = poly_sub_mod(prod[0], 1ull, p);
        }
        memcpy(dst, prod, (size_t)s2 * sizeof(uint64_t));
    }
    free(prod);
}

static bm_status poly_tree_build(const bm_poly_context *c, const uint64_t *pts,
                                 uint32_t m, uint32_t threads, poly_tree *T)
{
    memset(T, 0, sizeof *T);
    const uint32_t K = poly_next_pow2_u32(m < 64u ? 64u : m);
    if (K == 0u || K > c->max_ntt_len) return BM_ERR_RANGE;
    const uint32_t lg_k = poly_log2_u32(K);
    const uint32_t l0 = 5u; // s = 32
    const uint32_t n_lvls = lg_k - l0 + 1u;
    T->m = m;
    T->K = K;
    T->lg_k = lg_k;
    T->l0 = l0;
    T->coeff = (uint64_t *)malloc((size_t)n_lvls * K * sizeof(uint64_t));
    T->ntt = (uint64_t *)malloc((size_t)(n_lvls - 1u) * 2u * K * sizeof(uint64_t));
    if (T->coeff == NULL || T->ntt == NULL) {
        poly_tree_free(T);
        return BM_ERR_MEMORY;
    }

    poly_tree_lvl_ctx ctx = {0};
    ctx.c = c;
    ctx.pts = pts;
    ctx.T = T;
    ctx.lvl = l0;
    ctx.inner_threads = 1u;
    atomic_init(&ctx.err_code, (int)BM_OK);
    const uint32_t n_leaves = K >> l0;
    const uint32_t t_eff = threads > 1u ? threads : 1u;
    const uint32_t lnt = t_eff < n_leaves ? t_eff : n_leaves;
    ctx.threads = lnt;
    if (lnt > 1u) {
        bm_sme_pool_run(poly_tree_leaf_worker, &ctx, lnt);
    } else {
        poly_tree_leaf_worker(&ctx, 0u);
    }

    for (uint32_t l = l0; l < lg_k; l++) {
        const uint32_t n_par = K >> (l + 1u);
        const uint32_t s2 = 1u << (l + 1u);
        ctx.lvl = l;
        if (t_eff > 1u && n_par * 2u <= t_eff && s2 >= 16384u) {
            // Top tree levels: parallelize inside each giant NTT with zero nesting
            ctx.threads = 1u;
            ctx.inner_threads = t_eff;
            poly_tree_up_worker(&ctx, 0u);
        } else {
            uint32_t nt = t_eff < n_par ? t_eff : n_par;
            ctx.threads = nt;
            ctx.inner_threads = 1u;
            if (nt > 1u) {
                bm_sme_pool_run(poly_tree_up_worker, &ctx, nt);
            } else {
                poly_tree_up_worker(&ctx, 0u);
            }
        }
        bm_status wst = (bm_status)atomic_load_explicit(&ctx.err_code,
                                                        memory_order_relaxed);
        if (wst != BM_OK) {
            poly_tree_free(T);
            return wst;
        }
    }
    return BM_OK;
}

// Local 5-level recursive BLS mulT descent on <= 32 points (zero malloc)
static void poly_leaf_eval_rec(const bm_poly_context *c, const uint64_t *pts,
                               const uint64_t *u, uint32_t d, uint64_t *out)
{
    if (d == 0u) return;
    if (d == 1u) {
        out[0] = u[0];
        return;
    }
    const uint64_t p = c->prime;
    const uint64_t mu = c->mu;
    const uint32_t sm1 = c->s_m1;
    const uint32_t shhi = c->sh_hi;
    if (d == 2u) {
        const uint64_t x0 = poly_mod_u64_barrett(pts[0], p, mu, sm1);
        const uint64_t x1 = poly_mod_u64_barrett(pts[1], p, mu, sm1);
        // uL[0] = u[0] - x1 * u[1], uR[0] = u[0] - x0 * u[1]
        out[0] =
            poly_sub_mod(u[0], poly_mul_barrett(u[1], x1, p, mu, sm1, shhi), p);
        out[1] =
            poly_sub_mod(u[0], poly_mul_barrett(u[1], x0, p, mu, sm1, shhi), p);
        return;
    }
    const uint32_t dL = d >> 1;
    const uint32_t dR = d - dL;
    uint64_t mL[17], mR[17], uL[16], uR[16];
    poly_leaf_prod(c, pts, dL, mL);
    poly_leaf_prod(c, pts + dL, dR, mR);

    for (uint32_t k = 0u; k < dL; k++) {
        __uint128_t acc = 0u;
        for (uint32_t r = 0u; r <= dR; r++) {
            acc += (__uint128_t)u[k + r] * (__uint128_t)mR[dR - r];
            if ((r & 15u) == 15u) acc %= (__uint128_t)p;
        }
        uL[k] = (uint64_t)(acc % (__uint128_t)p);
    }
    for (uint32_t k = 0u; k < dR; k++) {
        __uint128_t acc = 0u;
        for (uint32_t r = 0u; r <= dL; r++) {
            acc += (__uint128_t)u[k + r] * (__uint128_t)mL[dL - r];
            if ((r & 15u) == 15u) acc %= (__uint128_t)p;
        }
        uR[k] = (uint64_t)(acc % (__uint128_t)p);
    }
    poly_leaf_eval_rec(c, pts, uL, dL, out);
    poly_leaf_eval_rec(c, pts + dL, uR, dR, out + dL);
}

typedef struct poly_down_ctx {
    const bm_poly_context *c;
    const poly_tree *T;
    const uint64_t *pts;
    const uint64_t *u_in;
    uint64_t *u_out;
    uint32_t lvl;
    uint32_t threads;
    uint32_t inner_threads;
    _Atomic int err_code;
} poly_down_ctx;

static void poly_tree_down_worker(void *vctx, uint32_t tid)
{
    poly_down_ctx *x = (poly_down_ctx *)vctx;
    const bm_poly_context *c = x->c;
    const poly_tree *T = x->T;
    const uint32_t l = x->lvl;
    const uint32_t s = 1u << l;
    const uint32_t s2 = s << 1;
    const uint32_t n_par = T->K >> (l + 1u);
    const uint32_t j0 = (uint32_t)(((uint64_t)n_par * tid) / x->threads);
    const uint32_t j1 = (uint32_t)(((uint64_t)n_par * (tid + 1u)) / x->threads);
    const uint64_t *ntt_lvl = T->ntt + (size_t)(l - T->l0) * (2u * T->K);
    const uint64_t p = c->prime;
    const uint64_t pinv = c->p_inv;
    const uint32_t inner_th = x->inner_threads;

    uint64_t *tmp = (uint64_t *)malloc((size_t)s2 * 2u * sizeof(uint64_t));
    if (tmp == NULL) {
        atomic_store_explicit(&x->err_code, (int)BM_ERR_MEMORY,
                              memory_order_relaxed);
        return;
    }
    uint64_t *u_hat = tmp;
    uint64_t *w = tmp + s2;

    for (uint32_t j = j0; j < j1; j++) {
        const uint32_t dL = tree_node_deg(T->m, s, 2u * j);
        const uint32_t dR = tree_node_deg(T->m, s, 2u * j + 1u);
        const uint32_t dV = dL + dR;
        if (dV == 0u) continue;
        const uint64_t *uv = x->u_in + (size_t)j * s2;
        uint64_t *uL = x->u_out + (size_t)(2u * j) * s;
        uint64_t *uR = x->u_out + (size_t)(2u * j + 1u) * s;
        if (dR == 0u) {
            memcpy(uL, uv, (size_t)dL * sizeof(uint64_t));
            continue;
        }
        memcpy(u_hat, uv, (size_t)dV * sizeof(uint64_t));
        if (dV < s2) memset(u_hat + dV, 0, (size_t)(s2 - dV) * sizeof(uint64_t));
        poly_ntt_fwd(c, u_hat, s2, inner_th, 0);

        const uint64_t *nL = ntt_lvl + (size_t)(2u * j) * s2;
        const uint64_t *nR = ntt_lvl + (size_t)(2u * j + 1u) * s2;

        // Left child: coeff_{dR + k}(U_v * M_R)
        for (uint32_t k = 0u; k < s2; k++) {
            w[k] = poly_mul_mont(u_hat[k], nR[k], p, pinv);
        }
        poly_ntt_inv(c, w, s2, inner_th, 1);
        memcpy(uL, w + dR, (size_t)dL * sizeof(uint64_t));

        // Right child: coeff_{dL + k}(U_v * M_L)
        for (uint32_t k = 0u; k < s2; k++) {
            w[k] = poly_mul_mont(u_hat[k], nL[k], p, pinv);
        }
        poly_ntt_inv(c, w, s2, inner_th, 1);
        memcpy(uR, w + dL, (size_t)dR * sizeof(uint64_t));
    }
    free(tmp);
}

static void poly_tree_leaf_eval_worker(void *vctx, uint32_t tid)
{
    const poly_down_ctx *x = (const poly_down_ctx *)vctx;
    const poly_tree *T = x->T;
    const uint32_t s = 1u << T->l0;
    const uint32_t n_leaves = T->K >> T->l0;
    const uint32_t j0 = (uint32_t)(((uint64_t)n_leaves * tid) / x->threads);
    const uint32_t j1 =
        (uint32_t)(((uint64_t)n_leaves * (tid + 1u)) / x->threads);
    for (uint32_t j = j0; j < j1; j++) {
        const uint32_t d = tree_node_deg(T->m, s, j);
        if (d == 0u) continue;
        poly_leaf_eval_rec(x->c, x->pts + (size_t)j * s,
                           x->u_in + (size_t)j * s, d, x->u_out + (size_t)j * s);
    }
}

// Evaluates P (length len_p) at the m points already built into tree T.
static bm_status poly_eval_with_tree(const bm_poly_context *c,
                                     const poly_tree *T, const uint64_t *pts,
                                     const uint64_t *poly, uint32_t len_p,
                                     uint64_t *out, uint32_t threads)
{
    const uint32_t m = T->m;
    const uint32_t K = T->K;
    const uint64_t p = c->prime;
    const uint64_t mu = c->mu;
    const uint32_t sm1 = c->s_m1;

    // Extract explicit root polynomial M_root[0..m] (monic: M_root[m] = 1)
    const uint64_t *root_c = T->coeff + (size_t)(T->lg_k - T->l0) * K;
    uint64_t *m_root = (uint64_t *)malloc((size_t)(m + 1u) * sizeof(uint64_t));
    uint64_t *p_red = (uint64_t *)malloc((size_t)m * sizeof(uint64_t));
    uint64_t *rev_m = (uint64_t *)malloc((size_t)(m + 1u) * sizeof(uint64_t));
    uint64_t *inv_m = (uint64_t *)malloc((size_t)m * sizeof(uint64_t));
    uint64_t *inv_rev = (uint64_t *)malloc((size_t)m * sizeof(uint64_t));
    uint64_t *prod = (uint64_t *)malloc((size_t)(2u * m) * sizeof(uint64_t));
    uint64_t *u_ping = (uint64_t *)malloc((size_t)K * sizeof(uint64_t));
    uint64_t *u_pong = (uint64_t *)malloc((size_t)K * sizeof(uint64_t));
    if (!m_root || !p_red || !rev_m || !inv_m || !inv_rev || !prod || !u_ping ||
        !u_pong) {
        free(m_root);
        free(p_red);
        free(rev_m);
        free(inv_m);
        free(inv_rev);
        free(prod);
        free(u_ping);
        free(u_pong);
        return BM_ERR_MEMORY;
    }
    memcpy(m_root, root_c, (size_t)m * sizeof(uint64_t));
    m_root[m] = 1ull;

    bm_status st = BM_OK;
    if (len_p > m) {
        uint64_t *q_tmp = (uint64_t *)malloc((size_t)len_p * sizeof(uint64_t));
        uint64_t *r_tmp =
            (uint64_t *)malloc((size_t)(m + 1u) * sizeof(uint64_t));
        if (!q_tmp || !r_tmp) {
            free(q_tmp);
            free(r_tmp);
            st = BM_ERR_MEMORY;
        } else {
            st = poly_divrem_one(c, poly, len_p, m_root, m + 1u, q_tmp, r_tmp,
                                 threads);
            if (st == BM_OK) memcpy(p_red, r_tmp, (size_t)m * sizeof(uint64_t));
            free(q_tmp);
            free(r_tmp);
        }
    } else {
        for (uint32_t i = 0u; i < len_p; i++) {
            p_red[i] = poly_mod_u64_barrett(poly[i], p, mu, sm1);
        }
        if (len_p < m) {
            memset(p_red + len_p, 0, (size_t)(m - len_p) * sizeof(uint64_t));
        }
    }
    if (st == BM_OK) {
        for (uint32_t i = 0u; i <= m; i++) rev_m[i] = m_root[m - i];
        st = poly_inv_one(c, rev_m, m + 1u, m, inv_m, threads);
    }
    if (st == BM_OK) {
        for (uint32_t i = 0u; i < m; i++) inv_rev[i] = inv_m[m - 1u - i];
        st = poly_mul_one(c, p_red, m, inv_rev, m, prod, threads, NULL, 0u);
    }
    if (st == BM_OK) {
        memcpy(u_ping, prod + (m - 1u), (size_t)m * sizeof(uint64_t));
        if (m < K) memset(u_ping + m, 0, (size_t)(K - m) * sizeof(uint64_t));
        uint64_t *cur = u_ping;
        uint64_t *nxt = u_pong;
        const uint32_t t_eff = threads > 1u ? threads : 1u;
        for (int l = (int)T->lg_k - 1; l >= (int)T->l0 && st == BM_OK; l--) {
            const uint32_t n_par = K >> ((uint32_t)l + 1u);
            const uint32_t s2 = 1u << ((uint32_t)l + 1u);
            poly_down_ctx dctx = {0};
            dctx.c = c; dctx.T = T; dctx.pts = pts; dctx.u_in = cur;
            dctx.u_out = nxt; dctx.lvl = (uint32_t)l;
            atomic_init(&dctx.err_code, (int)BM_OK);
            if (t_eff > 1u && n_par * 2u <= t_eff && s2 >= 16384u) {
                dctx.threads = 1u;
                dctx.inner_threads = t_eff;
                poly_tree_down_worker(&dctx, 0u);
            } else {
                uint32_t nt = t_eff < n_par ? t_eff : n_par;
                dctx.threads = nt;
                dctx.inner_threads = 1u;
                if (nt > 1u) {
                    bm_sme_pool_run(poly_tree_down_worker, &dctx, nt);
                } else {
                    poly_tree_down_worker(&dctx, 0u);
                }
            }
            st = (bm_status)atomic_load_explicit(&dctx.err_code,
                                                 memory_order_relaxed);
            uint64_t *swp = cur;
            cur = nxt;
            nxt = swp;
        }
        if (st == BM_OK) {
            const uint32_t n_leaves = K >> T->l0;
            uint32_t lnt = t_eff < n_leaves ? t_eff : n_leaves;
            poly_down_ctx lctx = {0};
            lctx.c = c; lctx.T = T; lctx.pts = pts; lctx.u_in = cur;
            lctx.u_out = out; lctx.lvl = T->l0; lctx.threads = lnt;
            lctx.inner_threads = 1u;
            if (lnt > 1u) {
                bm_sme_pool_run(poly_tree_leaf_eval_worker, &lctx, lnt);
            } else {
                poly_tree_leaf_eval_worker(&lctx, 0u);
            }
        }
    }

    free(m_root);
    free(p_red);
    free(rev_m);
    free(inv_m);
    free(inv_rev);
    free(prod);
    free(u_ping);
    free(u_pong);
    return st;
}

static void poly_horner_eval(const bm_poly_context *c, const uint64_t *poly,
                             uint32_t len_p, const uint64_t *pts, uint32_t m,
                             uint64_t *out)
{
    const uint64_t p = c->prime;
    const uint64_t mu = c->mu;
    const uint32_t sm1 = c->s_m1;
    const uint32_t shhi = c->sh_hi;
    for (uint32_t j = 0u; j < m; j++) {
        const uint64_t x = poly_mod_u64_barrett(pts[j], p, mu, sm1);
        uint64_t acc = poly_mod_u64_barrett(poly[len_p - 1u], p, mu, sm1);
        for (uint32_t i = len_p - 1u; i > 0u; i--) {
            acc = poly_mul_barrett(acc, x, p, mu, sm1, shhi);
            const uint64_t ci = poly_mod_u64_barrett(poly[i - 1u], p, mu, sm1);
            acc = poly_add_mod(acc, ci, p);
        }
        out[j] = acc;
    }
}

static bm_status poly_eval_one(const bm_poly_context *c, const uint64_t *poly,
                               uint32_t len_p, const uint64_t *pts, uint32_t m,
                               uint64_t *out, uint32_t threads)
{
    if (m <= 32u || len_p <= 32u) {
        poly_horner_eval(c, poly, len_p, pts, m, out);
        return BM_OK;
    }
    poly_tree T;
    bm_status st = poly_tree_build(c, pts, m, threads, &T);
    if (st != BM_OK) return st;
    st = poly_eval_with_tree(c, &T, pts, poly, len_p, out, threads);
    poly_tree_free(&T);
    return st;
}

// Local recursive bottom-up Lagrange combine for <= 32 leaves (zero malloc).
// Outputs R (deg < d) into r_out[0..d-1] and M (monic deg d) into m_out[0..d].
static void poly_leaf_interp_rec(const bm_poly_context *c, const uint64_t *pts,
                                 const uint64_t *w, uint32_t d, uint64_t *r_out,
                                 uint64_t *m_out)
{
    const uint64_t p = c->prime;
    const uint64_t mu = c->mu;
    const uint32_t sm1 = c->s_m1;
    const uint32_t shhi = c->sh_hi;
    if (d == 1u) {
        const uint64_t x0 = poly_mod_u64_barrett(pts[0], p, mu, sm1);
        r_out[0] = w[0];
        m_out[0] = poly_neg_mod(x0, p);
        m_out[1] = 1ull;
        return;
    }
    const uint32_t dL = d >> 1;
    const uint32_t dR = d - dL;
    uint64_t rL[16], rR[16], mL[17], mR[17];
    poly_leaf_interp_rec(c, pts, w, dL, rL, mL);
    poly_leaf_interp_rec(c, pts + dL, w + dL, dR, rR, mR);

    // m_out = mL * mR
    memset(m_out, 0, (size_t)(d + 1u) * sizeof(uint64_t));
    for (uint32_t i = 0u; i <= dL; i++) {
        for (uint32_t j = 0u; j <= dR; j++) {
            const uint64_t pr =
                poly_mul_barrett(mL[i], mR[j], p, mu, sm1, shhi);
            m_out[i + j] = poly_add_mod(m_out[i + j], pr, p);
        }
    }
    // r_out = rL * mR + rR * mL
    memset(r_out, 0, (size_t)d * sizeof(uint64_t));
    for (uint32_t i = 0u; i < dL; i++) {
        for (uint32_t j = 0u; j <= dR; j++) {
            const uint64_t pr =
                poly_mul_barrett(rL[i], mR[j], p, mu, sm1, shhi);
            r_out[i + j] = poly_add_mod(r_out[i + j], pr, p);
        }
    }
    for (uint32_t i = 0u; i < dR; i++) {
        for (uint32_t j = 0u; j <= dL; j++) {
            const uint64_t pr =
                poly_mul_barrett(rR[i], mL[j], p, mu, sm1, shhi);
            r_out[i + j] = poly_add_mod(r_out[i + j], pr, p);
        }
    }
}

typedef struct poly_interp_ctx {
    const bm_poly_context *c;
    const poly_tree *T;
    const uint64_t *pts;
    const uint64_t *w;
    const uint64_t *r_in;
    uint64_t *r_out;
    uint32_t lvl;
    uint32_t threads;
    uint32_t inner_threads;
    _Atomic int err_code;
} poly_interp_ctx;

static void poly_interp_leaf_worker(void *vctx, uint32_t tid)
{
    const poly_interp_ctx *x = (const poly_interp_ctx *)vctx;
    const poly_tree *T = x->T;
    const uint32_t s = 1u << T->l0;
    const uint32_t n_leaves = T->K >> T->l0;
    const uint32_t j0 = (uint32_t)(((uint64_t)n_leaves * tid) / x->threads);
    const uint32_t j1 =
        (uint32_t)(((uint64_t)n_leaves * (tid + 1u)) / x->threads);
    uint64_t m_tmp[POLY_LEAF_TREE + 1u];
    for (uint32_t j = j0; j < j1; j++) {
        const uint32_t d = tree_node_deg(T->m, s, j);
        uint64_t *dst = x->r_out + (size_t)j * s;
        if (d == 0u) {
            memset(dst, 0, (size_t)s * sizeof(uint64_t));
            continue;
        }
        poly_leaf_interp_rec(x->c, x->pts + (size_t)j * s, x->w + (size_t)j * s,
                             d, dst, m_tmp);
        if (d < s) memset(dst + d, 0, (size_t)(s - d) * sizeof(uint64_t));
    }
}

static void poly_interp_up_worker(void *vctx, uint32_t tid)
{
    poly_interp_ctx *x = (poly_interp_ctx *)vctx;
    const bm_poly_context *c = x->c;
    const poly_tree *T = x->T;
    const uint32_t l = x->lvl;
    const uint32_t s = 1u << l;
    const uint32_t s2 = s << 1;
    const uint32_t n_par = T->K >> (l + 1u);
    const uint32_t j0 = (uint32_t)(((uint64_t)n_par * tid) / x->threads);
    const uint32_t j1 = (uint32_t)(((uint64_t)n_par * (tid + 1u)) / x->threads);
    const uint64_t *ntt_lvl = T->ntt + (size_t)(l - T->l0) * (2u * T->K);
    const uint64_t p = c->prime;
    const uint64_t pinv = c->p_inv;
    const uint32_t inner_th = x->inner_threads;

    uint64_t *tmp = (uint64_t *)malloc((size_t)s2 * 2u * sizeof(uint64_t));
    if (tmp == NULL) {
        atomic_store_explicit(&x->err_code, (int)BM_ERR_MEMORY,
                              memory_order_relaxed);
        return;
    }
    uint64_t *tL = tmp;
    uint64_t *tR = tmp + s2;

    for (uint32_t j = j0; j < j1; j++) {
        const uint32_t dL = tree_node_deg(T->m, s, 2u * j);
        const uint32_t dR = tree_node_deg(T->m, s, 2u * j + 1u);
        const uint32_t dV = dL + dR;
        uint64_t *dst = x->r_out + (size_t)j * s2;
        if (dV == 0u) {
            memset(dst, 0, (size_t)s2 * sizeof(uint64_t));
            continue;
        }
        const uint64_t *rL = x->r_in + (size_t)(2u * j) * s;
        if (dR == 0u) {
            memcpy(dst, rL, (size_t)dL * sizeof(uint64_t));
            memset(dst + dL, 0, (size_t)(s2 - dL) * sizeof(uint64_t));
            continue;
        }
        const uint64_t *rR = x->r_in + (size_t)(2u * j + 1u) * s;
        const uint64_t *nL = ntt_lvl + (size_t)(2u * j) * s2;
        const uint64_t *nR = ntt_lvl + (size_t)(2u * j + 1u) * s2;

        memcpy(tL, rL, (size_t)dL * sizeof(uint64_t));
        memset(tL + dL, 0, (size_t)(s2 - dL) * sizeof(uint64_t));
        poly_ntt_fwd(c, tL, s2, inner_th, 0);

        memcpy(tR, rR, (size_t)dR * sizeof(uint64_t));
        memset(tR + dR, 0, (size_t)(s2 - dR) * sizeof(uint64_t));
        poly_ntt_fwd(c, tR, s2, inner_th, 0);

        for (uint32_t k = 0u; k < s2; k++) {
            const uint64_t a0 = poly_mul_mont(tL[k], nR[k], p, pinv);
            const uint64_t a1 = poly_mul_mont(tR[k], nL[k], p, pinv);
            tL[k] = poly_add_mod(a0, a1, p);
        }
        poly_ntt_inv(c, tL, s2, inner_th, 1);
        memcpy(dst, tL, (size_t)dV * sizeof(uint64_t));
        if (dV < s2) memset(dst + dV, 0, (size_t)(s2 - dV) * sizeof(uint64_t));
    }
    free(tmp);
}

// Fast O(N log^2 N) Lagrange interpolation (or O(N^2) direct for n <= 32).
static bm_status poly_interp_one(const bm_poly_context *c, const uint64_t *xs,
                                 const uint64_t *ys, uint32_t n, uint64_t *out,
                                 uint32_t threads)
{
    const uint64_t p = c->prime;
    const uint64_t mu = c->mu;
    const uint32_t sm1 = c->s_m1;
    const uint32_t shhi = c->sh_hi;

    if (n == 1u) {
        out[0] = poly_mod_u64_barrett(ys[0], p, mu, sm1);
        return BM_OK;
    }
    if (n <= 32u) {
        uint64_t xred[32], mpoly[33], mder[32], w[32], m_tmp[33];
        for (uint32_t i = 0u; i < n; i++) {
            xred[i] = poly_mod_u64_barrett(xs[i], p, mu, sm1);
            for (uint32_t j = 0u; j < i; j++) {
                if (xred[i] == xred[j]) return BM_ERR_RANGE;
            }
        }
        poly_leaf_prod(c, xred, n, mpoly);
        for (uint32_t k = 1u; k <= n; k++) {
            mder[k - 1u] =
                poly_mul_barrett(mpoly[k], (uint64_t)k % p, p, mu, sm1, shhi);
        }
        for (uint32_t i = 0u; i < n; i++) {
            uint64_t dval = 0ull;
            poly_horner_eval(c, mder, n, &xred[i], 1u, &dval);
            if (dval == 0ull) return BM_ERR_RANGE;
            const uint64_t yi = poly_mod_u64_barrett(ys[i], p, mu, sm1);
            w[i] = poly_mul_barrett(yi, poly_inv_mod(dval, p), p, mu, sm1, shhi);
        }
        poly_leaf_interp_rec(c, xred, w, n, out, m_tmp);
        return BM_OK;
    }

    poly_tree T;
    bm_status st = poly_tree_build(c, xs, n, threads, &T);
    if (st != BM_OK) return st;

    const uint32_t K = T.K;
    uint64_t *mder = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    uint64_t *dvals = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    uint64_t *pref = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    uint64_t *weights = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    uint64_t *r_ping = (uint64_t *)malloc((size_t)K * sizeof(uint64_t));
    uint64_t *r_pong = (uint64_t *)malloc((size_t)K * sizeof(uint64_t));
    if (!mder || !dvals || !pref || !weights || !r_ping || !r_pong) {
        free(mder);
        free(dvals);
        free(pref);
        free(weights);
        free(r_ping);
        free(r_pong);
        poly_tree_free(&T);
        return BM_ERR_MEMORY;
    }

    // Formal derivative M'(x) of monic root M(x) of degree n
    const uint64_t *root_c = T.coeff + (size_t)(T.lg_k - T.l0) * K;
    for (uint32_t k = 1u; k < n; k++) {
        mder[k - 1u] =
            poly_mul_barrett(root_c[k], (uint64_t)k % p, p, mu, sm1, shhi);
    }
    mder[n - 1u] = (uint64_t)n % p; // leading term n * 1 * x^(n-1)

    st = poly_eval_with_tree(c, &T, xs, mder, n, dvals, threads);
    if (st == BM_OK) {
        // Duplicate check + Montgomery batch inversion
        uint64_t acc = 1ull;
        for (uint32_t i = 0u; i < n; i++) {
            if (dvals[i] == 0ull) {
                st = BM_ERR_RANGE;
                break;
            }
            pref[i] = acc;
            acc = poly_mul_barrett(acc, dvals[i], p, mu, sm1, shhi);
        }
        if (st == BM_OK) {
            uint64_t inv_all = poly_inv_mod(acc, p);
            for (int64_t i = (int64_t)n - 1; i >= 0; i--) {
                const uint64_t inv_i =
                    poly_mul_barrett(inv_all, pref[i], p, mu, sm1, shhi);
                inv_all =
                    poly_mul_barrett(inv_all, dvals[i], p, mu, sm1, shhi);
                const uint64_t yi = poly_mod_u64_barrett(ys[i], p, mu, sm1);
                weights[i] = poly_mul_barrett(yi, inv_i, p, mu, sm1, shhi);
            }
            // Bottom-up leaf + tree combine
            const uint32_t t_eff = threads > 1u ? threads : 1u;
            const uint32_t n_leaves = K >> T.l0;
            uint32_t lnt = t_eff < n_leaves ? t_eff : n_leaves;
            poly_interp_ctx ictx = {0};
            ictx.c = c; ictx.T = &T; ictx.pts = xs; ictx.w = weights;
            ictx.r_out = r_ping; ictx.lvl = T.l0; ictx.threads = lnt;
            ictx.inner_threads = 1u;
            if (lnt > 1u) {
                bm_sme_pool_run(poly_interp_leaf_worker, &ictx, lnt);
            } else {
                poly_interp_leaf_worker(&ictx, 0u);
            }
            uint64_t *cur = r_ping;
            uint64_t *nxt = r_pong;
            for (uint32_t l = T.l0; l < T.lg_k && st == BM_OK; l++) {
                const uint32_t n_par = K >> (l + 1u);
                const uint32_t s2 = 1u << (l + 1u);
                poly_interp_ctx uctx = {0};
                uctx.c = c; uctx.T = &T; uctx.pts = xs; uctx.w = weights;
                uctx.r_in = cur; uctx.r_out = nxt; uctx.lvl = l;
                atomic_init(&uctx.err_code, (int)BM_OK);
                if (t_eff > 1u && n_par * 2u <= t_eff && s2 >= 16384u) {
                    uctx.threads = 1u;
                    uctx.inner_threads = t_eff;
                    poly_interp_up_worker(&uctx, 0u);
                } else {
                    uint32_t nt = t_eff < n_par ? t_eff : n_par;
                    uctx.threads = nt;
                    uctx.inner_threads = 1u;
                    if (nt > 1u) {
                        bm_sme_pool_run(poly_interp_up_worker, &uctx, nt);
                    } else {
                        poly_interp_up_worker(&uctx, 0u);
                    }
                }
                st = (bm_status)atomic_load_explicit(&uctx.err_code,
                                                     memory_order_relaxed);
                uint64_t *swp = cur;
                cur = nxt;
                nxt = swp;
            }
            if (st == BM_OK) memcpy(out, cur, (size_t)n * sizeof(uint64_t));
        }
    }

    free(mder);
    free(dvals);
    free(pref);
    free(weights);
    free(r_ping);
    free(r_pong);
    poly_tree_free(&T);
    return st;
}

// ---------------------------------------------------------------------------
// 5. Extended Polynomial GCD & Half-GCD (O(d^2) Euclid + O(d log^2 d) HGCD)
// ---------------------------------------------------------------------------

typedef struct poly_vec {
    uint64_t *d;
    uint32_t len; // trimmed: len == 0 -> zero poly, else d[len - 1] != 0
} poly_vec;

typedef struct poly_mat2 {
    poly_vec m[2][2];
} poly_mat2;

static void pv_trim(poly_vec *v)
{
    while (v->len > 0u && v->d[v->len - 1u] == 0ull) v->len--;
}

static void pv_free(poly_vec *v)
{
    free(v->d);
    v->d = NULL;
    v->len = 0u;
}

static void pm_free(poly_mat2 *M)
{
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) pv_free(&M->m[i][j]);
}

static bm_status pv_alloc_copy(const uint64_t *src, uint32_t len, poly_vec *out)
{
    out->d = NULL;
    out->len = 0u;
    while (len > 0u && src[len - 1u] == 0ull) len--;
    if (len == 0u) return BM_OK;
    out->d = (uint64_t *)malloc((size_t)len * sizeof(uint64_t));
    if (out->d == NULL) return BM_ERR_MEMORY;
    memcpy(out->d, src, (size_t)len * sizeof(uint64_t));
    out->len = len;
    return BM_OK;
}

static bm_status pv_const(uint64_t val, poly_vec *out)
{
    out->d = NULL;
    out->len = 0u;
    if (val == 0ull) return BM_OK;
    out->d = (uint64_t *)malloc(sizeof(uint64_t));
    if (out->d == NULL) return BM_ERR_MEMORY;
    out->d[0] = val;
    out->len = 1u;
    return BM_OK;
}

static bm_status pm_ident(poly_mat2 *M)
{
    memset(M, 0, sizeof *M);
    if (pv_const(1ull, &M->m[0][0]) != BM_OK ||
        pv_const(1ull, &M->m[1][1]) != BM_OK) {
        pm_free(M);
        return BM_ERR_MEMORY;
    }
    return BM_OK;
}

static bm_status pv_add_sub(const bm_poly_context *c, const poly_vec *a,
                            const poly_vec *b, int is_sub, poly_vec *out)
{
    out->d = NULL;
    out->len = 0u;
    const uint32_t n = a->len > b->len ? a->len : b->len;
    if (n == 0u) return BM_OK;
    uint64_t *r = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    if (r == NULL) return BM_ERR_MEMORY;
    const uint64_t p = c->prime;
    for (uint32_t i = 0u; i < n; i++) {
        const uint64_t av = i < a->len ? a->d[i] : 0ull;
        const uint64_t bv = i < b->len ? b->d[i] : 0ull;
        r[i] = is_sub ? poly_sub_mod(av, bv, p) : poly_add_mod(av, bv, p);
    }
    out->d = r;
    out->len = n;
    pv_trim(out);
    if (out->len == 0u) {
        free(out->d);
        out->d = NULL;
    }
    return BM_OK;
}

static bm_status pv_mul(const bm_poly_context *c, const poly_vec *a,
                        const poly_vec *b, uint32_t threads, poly_vec *out)
{
    out->d = NULL;
    out->len = 0u;
    if (a->len == 0u || b->len == 0u) return BM_OK;
    const uint32_t lo = a->len + b->len - 1u;
    uint64_t *r = (uint64_t *)malloc((size_t)lo * sizeof(uint64_t));
    if (r == NULL) return BM_ERR_MEMORY;
    bm_status st = poly_mul_one(c, a->d, a->len, b->d, b->len, r, threads, NULL, 0u);
    if (st != BM_OK) {
        free(r);
        return st;
    }
    out->d = r;
    out->len = lo;
    pv_trim(out);
    if (out->len == 0u) {
        free(out->d);
        out->d = NULL;
    }
    return BM_OK;
}

static bm_status pv_divrem(const bm_poly_context *c, const poly_vec *a,
                           const poly_vec *b, uint32_t threads, poly_vec *q,
                           poly_vec *r)
{
    q->d = NULL;
    q->len = 0u;
    r->d = NULL;
    r->len = 0u;
    if (b->len == 0u) return BM_ERR_RANGE;
    if (a->len == 0u) return BM_OK;
    if (a->len < b->len) return pv_alloc_copy(a->d, a->len, r);
    uint64_t *qd = (uint64_t *)malloc((size_t)a->len * sizeof(uint64_t));
    uint64_t *rd = (uint64_t *)malloc((size_t)b->len * sizeof(uint64_t));
    if (!qd || !rd) {
        free(qd);
        free(rd);
        return BM_ERR_MEMORY;
    }
    bm_status st =
        poly_divrem_one(c, a->d, a->len, b->d, b->len, qd, rd, threads);
    if (st != BM_OK) {
        free(qd);
        free(rd);
        return st;
    }
    q->d = qd;
    q->len = a->len;
    pv_trim(q);
    if (q->len == 0u) {
        free(q->d);
        q->d = NULL;
    }
    r->d = rd;
    r->len = b->len;
    pv_trim(r);
    if (r->len == 0u) {
        free(r->d);
        r->d = NULL;
    }
    return BM_OK;
}

static bm_status pv_shift_right(const poly_vec *a, uint32_t sh, poly_vec *out)
{
    out->d = NULL;
    out->len = 0u;
    if (a->len <= sh) return BM_OK;
    return pv_alloc_copy(a->d + sh, a->len - sh, out);
}

// Compute out = A * B (2x2 polynomial matrices)
static bm_status pm_mul(const bm_poly_context *c, const poly_mat2 *A,
                        const poly_mat2 *B, uint32_t threads, poly_mat2 *out)
{
    memset(out, 0, sizeof *out);
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            poly_vec t0 = {0}, t1 = {0};
            bm_status st = pv_mul(c, &A->m[i][0], &B->m[0][j], threads, &t0);
            if (st == BM_OK) st = pv_mul(c, &A->m[i][1], &B->m[1][j], threads, &t1);
            if (st == BM_OK) st = pv_add_sub(c, &t0, &t1, 0, &out->m[i][j]);
            pv_free(&t0);
            pv_free(&t1);
            if (st != BM_OK) {
                pm_free(out);
                return st;
            }
        }
    }
    return BM_OK;
}

// Compute (r0, r1) = M * (a, b)
static bm_status pm_apply(const bm_poly_context *c, const poly_mat2 *M,
                          const poly_vec *a, const poly_vec *b,
                          uint32_t threads, poly_vec *r0, poly_vec *r1)
{
    r0->d = NULL;
    r0->len = 0u;
    r1->d = NULL;
    r1->len = 0u;
    poly_vec t0 = {0}, t1 = {0}, t2 = {0}, t3 = {0};
    bm_status st = pv_mul(c, &M->m[0][0], a, threads, &t0);
    if (st == BM_OK) st = pv_mul(c, &M->m[0][1], b, threads, &t1);
    if (st == BM_OK) st = pv_add_sub(c, &t0, &t1, 0, r0);
    if (st == BM_OK) st = pv_mul(c, &M->m[1][0], a, threads, &t2);
    if (st == BM_OK) st = pv_mul(c, &M->m[1][1], b, threads, &t3);
    if (st == BM_OK) st = pv_add_sub(c, &t2, &t3, 0, r1);
    pv_free(&t0);
    pv_free(&t1);
    pv_free(&t2);
    pv_free(&t3);
    if (st != BM_OK) {
        pv_free(r0);
        pv_free(r1);
    }
    return st;
}

// Base-case Half-GCD by exact Euclidean reduction while deg(r1) >= m_target.
// Assumes deg(a) > deg(b) >= 0 and deg(a) >= 1.
static bm_status poly_hgcd_base(const bm_poly_context *c, const poly_vec *a,
                                const poly_vec *b, uint32_t m_target,
                                poly_mat2 *M_out)
{
    const uint64_t p = c->prime;
    const uint64_t mu = c->mu;
    const uint32_t sm1 = c->s_m1;
    const uint32_t shhi = c->sh_hi;
    const uint32_t cap = a->len + 1u;

    uint64_t *mem = (uint64_t *)calloc((size_t)cap * 6u, sizeof(uint64_t));
    if (mem == NULL) return BM_ERR_MEMORY;
    uint64_t *r0 = mem;
    uint64_t *r1 = r0 + cap;
    uint64_t *u0 = r1 + cap;
    uint64_t *u1 = u0 + cap;
    uint64_t *v0 = u1 + cap;
    uint64_t *v1 = v0 + cap;

    memcpy(r0, a->d, (size_t)a->len * sizeof(uint64_t));
    memcpy(r1, b->d, (size_t)b->len * sizeof(uint64_t));
    uint32_t l0 = a->len;
    uint32_t l1 = b->len;
    u0[0] = 1ull;
    uint32_t lu0 = 1u, lu1 = 0u;
    v1[0] = 1ull;
    uint32_t lv0 = 0u, lv1 = 1u;

    // Loop while deg(r1) >= m_target (i.e. l1 > m_target)
    while (l1 > m_target) {
        const uint64_t inv_lc1 = poly_inv_mod(r1[l1 - 1u], p);
        while (l0 >= l1 && l0 > 0u) {
            const uint32_t sh = l0 - l1;
            const uint64_t fac =
                poly_mul_barrett(r0[l0 - 1u], inv_lc1, p, mu, sm1, shhi);
            for (uint32_t i = 0u; i < l1; i++) {
                const uint64_t pr =
                    poly_mul_barrett(fac, r1[i], p, mu, sm1, shhi);
                r0[i + sh] = poly_sub_mod(r0[i + sh], pr, p);
            }
            while (l0 > 0u && r0[l0 - 1u] == 0ull) l0--;
            if (lu1 > 0u) {
                const uint32_t nl = lu1 + sh;
                for (uint32_t i = 0u; i < lu1; i++) {
                    const uint64_t pr =
                        poly_mul_barrett(fac, u1[i], p, mu, sm1, shhi);
                    u0[i + sh] = poly_sub_mod(u0[i + sh], pr, p);
                }
                if (nl > lu0) lu0 = nl;
                while (lu0 > 0u && u0[lu0 - 1u] == 0ull) lu0--;
            }
            if (lv1 > 0u) {
                const uint32_t nl = lv1 + sh;
                for (uint32_t i = 0u; i < lv1; i++) {
                    const uint64_t pr =
                        poly_mul_barrett(fac, v1[i], p, mu, sm1, shhi);
                    v0[i + sh] = poly_sub_mod(v0[i + sh], pr, p);
                }
                if (nl > lv0) lv0 = nl;
                while (lv0 > 0u && v0[lv0 - 1u] == 0ull) lv0--;
            }
        }
        // Swap (0, 1)
        uint64_t *tp;
        uint32_t tl;
        tp = r0; r0 = r1; r1 = tp; tl = l0; l0 = l1; l1 = tl;
        tp = u0; u0 = u1; u1 = tp; tl = lu0; lu0 = lu1; lu1 = tl;
        tp = v0; v0 = v1; v1 = tp; tl = lv0; lv0 = lv1; lv1 = tl;
    }

    memset(M_out, 0, sizeof *M_out);
    bm_status st = pv_alloc_copy(u0, lu0, &M_out->m[0][0]);
    if (st == BM_OK) st = pv_alloc_copy(v0, lv0, &M_out->m[0][1]);
    if (st == BM_OK) st = pv_alloc_copy(u1, lu1, &M_out->m[1][0]);
    if (st == BM_OK) st = pv_alloc_copy(v1, lv1, &M_out->m[1][1]);
    free(mem);
    if (st != BM_OK) pm_free(M_out);
    return st;
}

// Recursive Half-GCD (von zur Gathen & Gerhard Alg 11.4 / Thull-Yap):
// Given deg(a) > deg(b) >= 0, returns unimodular M such that (r0, r1) = M*(a,b)
// has deg(r0) >= m > deg(r1) where m = ceil(deg(a) / 2).
static bm_status poly_hgcd_rec(const bm_poly_context *c, const poly_vec *a,
                               const poly_vec *b, uint32_t threads,
                               poly_mat2 *M_out)
{
    memset(M_out, 0, sizeof *M_out);
    if (a->len <= 1u || b->len == 0u) return pm_ident(M_out);
    const uint32_t deg_a = a->len - 1u;
    const uint32_t m = (deg_a + 1u) >> 1; // ceil(deg_a / 2)
    if (b->len <= m) return pm_ident(M_out);
    if (a->len <= POLY_HGCD_LEAF) {
        return poly_hgcd_base(c, a, b, m, M_out);
    }

    // Step 1: R = HGCD(a >> m, b >> m)
    poly_vec a0 = {0}, b0 = {0};
    poly_mat2 R = {{{{0}}}};
    bm_status st = pv_shift_right(a, m, &a0);
    if (st == BM_OK) st = pv_shift_right(b, m, &b0);
    if (st == BM_OK) st = poly_hgcd_rec(c, &a0, &b0, threads, &R);
    pv_free(&a0);
    pv_free(&b0);
    if (st != BM_OK) {
        pm_free(&R);
        return st;
    }

    // Step 2: (c_p, d_p) = R * (a, b)
    poly_vec c_p = {0}, d_p = {0};
    st = pm_apply(c, &R, a, b, threads, &c_p, &d_p);
    if (st != BM_OK) {
        pm_free(&R);
        return st;
    }
    if (d_p.len <= m) {
        pv_free(&c_p);
        pv_free(&d_p);
        *M_out = R;
        return BM_OK;
    }

    // Step 3: one Euclidean step (q, e_p) = divrem(c_p, d_p), R <- Q * R
    poly_vec q = {0}, e_p = {0};
    st = pv_divrem(c, &c_p, &d_p, threads, &q, &e_p);
    pv_free(&c_p);
    if (st != BM_OK) {
        pv_free(&d_p);
        pm_free(&R);
        return st;
    }

    // Q = [0, 1; 1, -q] => Q*R row 0 = R row 1, row 1 = R row 0 - q * R row 1
    poly_mat2 QR = {{{{0}}}};
    QR.m[0][0] = R.m[1][0];
    QR.m[0][1] = R.m[1][1];
    R.m[1][0].d = NULL; R.m[1][0].len = 0u;
    R.m[1][1].d = NULL; R.m[1][1].len = 0u;
    for (int col = 0; col < 2 && st == BM_OK; col++) {
        poly_vec t = {0};
        st = pv_mul(c, &q, &QR.m[0][col], threads, &t);
        if (st == BM_OK) st = pv_add_sub(c, &R.m[0][col], &t, 1, &QR.m[1][col]);
        pv_free(&t);
    }
    pm_free(&R);
    pv_free(&q);
    if (st != BM_OK) {
        pv_free(&d_p);
        pv_free(&e_p);
        pm_free(&QR);
        return st;
    }

    if (e_p.len <= m) {
        pv_free(&d_p);
        pv_free(&e_p);
        *M_out = QR;
        return BM_OK;
    }

    // Step 4: l = 2*m - deg(d_p), S = HGCD(d_p >> l, e_p >> l), return S * QR
    const uint32_t deg_d = d_p.len - 1u;
    const uint32_t l = (2u * m > deg_d) ? (2u * m - deg_d) : 0u;
    poly_vec d0 = {0}, e0 = {0};
    poly_mat2 S = {{{{0}}}};
    st = pv_shift_right(&d_p, l, &d0);
    if (st == BM_OK) st = pv_shift_right(&e_p, l, &e0);
    pv_free(&d_p);
    pv_free(&e_p);
    if (st == BM_OK) st = poly_hgcd_rec(c, &d0, &e0, threads, &S);
    pv_free(&d0);
    pv_free(&e0);
    if (st == BM_OK) st = pm_mul(c, &S, &QR, threads, M_out);
    pm_free(&S);
    pm_free(&QR);
    return st;
}

// Fast division-free Extended Euclid for small/medium degrees (<= 256)
static bm_status poly_gcd_euclid(const bm_poly_context *c, const uint64_t *a_in,
                                 uint32_t la, const uint64_t *b_in, uint32_t lb,
                                 uint64_t *g_out, uint64_t *u_out,
                                 uint64_t *v_out)
{
    const uint64_t p = c->prime;
    const uint64_t mu = c->mu;
    const uint32_t sm1 = c->s_m1;
    const uint32_t shhi = c->sh_hi;
    const uint32_t lg = la > lb ? la : lb;

    memset(g_out, 0, (size_t)lg * sizeof(uint64_t));
    if (u_out != NULL) memset(u_out, 0, (size_t)lb * sizeof(uint64_t));
    if (v_out != NULL) memset(v_out, 0, (size_t)la * sizeof(uint64_t));

    const uint32_t cap = lg + 1u;
    const int want_uv = (u_out != NULL || v_out != NULL);
    const size_t n_arr = want_uv ? 6u : 2u;
    uint64_t *mem = (uint64_t *)calloc((size_t)cap * n_arr, sizeof(uint64_t));
    if (mem == NULL) return BM_ERR_MEMORY;
    uint64_t *r0 = mem;
    uint64_t *r1 = r0 + cap;
    uint64_t *u0 = want_uv ? (r1 + cap) : NULL;
    uint64_t *u1 = want_uv ? (u0 + cap) : NULL;
    uint64_t *v0 = want_uv ? (u1 + cap) : NULL;
    uint64_t *v1 = want_uv ? (v0 + cap) : NULL;

    for (uint32_t i = 0u; i < la; i++) {
        r0[i] = poly_mod_u64_barrett(a_in[i], p, mu, sm1);
    }
    for (uint32_t i = 0u; i < lb; i++) {
        r1[i] = poly_mod_u64_barrett(b_in[i], p, mu, sm1);
    }
    uint32_t l0 = la, l1 = lb;
    while (l0 > 0u && r0[l0 - 1u] == 0ull) l0--;
    while (l1 > 0u && r1[l1 - 1u] == 0ull) l1--;

    if (l0 == 0u && l1 == 0u) {
        free(mem);
        return BM_OK;
    }
    if (want_uv) {
        u0[0] = 1ull;
        v1[0] = 1ull;
    }
    uint32_t lu0 = 1u, lu1 = 0u, lv0 = 0u, lv1 = 1u;

    while (l1 > 0u) {
        if (l0 < l1) {
            uint64_t *tp; uint32_t tl;
            tp = r0; r0 = r1; r1 = tp; tl = l0; l0 = l1; l1 = tl;
            if (want_uv) {
                tp = u0; u0 = u1; u1 = tp; tl = lu0; lu0 = lu1; lu1 = tl;
                tp = v0; v0 = v1; v1 = tp; tl = lv0; lv0 = lv1; lv1 = tl;
            }
            continue;
        }
        // Division-free elimination: r0 <- lc(r1)*r0 - lc(r0)*x^sh*r1
        const uint64_t lc0 = r0[l0 - 1u];
        const uint64_t lc1 = r1[l1 - 1u];
        const uint32_t sh = l0 - l1;
        for (uint32_t i = 0u; i < sh; i++) {
            r0[i] = poly_mul_barrett(r0[i], lc1, p, mu, sm1, shhi);
        }
        for (uint32_t i = 0u; i < l1; i++) {
            const uint64_t t0 =
                poly_mul_barrett(r0[i + sh], lc1, p, mu, sm1, shhi);
            const uint64_t t1 =
                poly_mul_barrett(r1[i], lc0, p, mu, sm1, shhi);
            r0[i + sh] = poly_sub_mod(t0, t1, p);
        }
        while (l0 > 0u && r0[l0 - 1u] == 0ull) l0--;

        if (want_uv) {
            const uint32_t nu = (lu1 > 0u && lu1 + sh > lu0) ? (lu1 + sh) : lu0;
            for (uint32_t i = 0u; i < nu; i++) {
                const uint64_t a0 =
                    i < lu0 ? poly_mul_barrett(u0[i], lc1, p, mu, sm1, shhi)
                            : 0ull;
                const uint64_t a1 =
                    (i >= sh && (i - sh) < lu1)
                        ? poly_mul_barrett(u1[i - sh], lc0, p, mu, sm1, shhi)
                        : 0ull;
                u0[i] = poly_sub_mod(a0, a1, p);
            }
            lu0 = nu;
            while (lu0 > 0u && u0[lu0 - 1u] == 0ull) lu0--;

            const uint32_t nv = (lv1 > 0u && lv1 + sh > lv0) ? (lv1 + sh) : lv0;
            for (uint32_t i = 0u; i < nv; i++) {
                const uint64_t a0 =
                    i < lv0 ? poly_mul_barrett(v0[i], lc1, p, mu, sm1, shhi)
                            : 0ull;
                const uint64_t a1 =
                    (i >= sh && (i - sh) < lv1)
                        ? poly_mul_barrett(v1[i - sh], lc0, p, mu, sm1, shhi)
                        : 0ull;
                v0[i] = poly_sub_mod(a0, a1, p);
            }
            lv0 = nv;
            while (lv0 > 0u && v0[lv0 - 1u] == 0ull) lv0--;
        }
    }

    const uint64_t inv_lc = poly_inv_mod(r0[l0 - 1u], p);
    for (uint32_t i = 0u; i < l0; i++) {
        g_out[i] = poly_mul_barrett(r0[i], inv_lc, p, mu, sm1, shhi);
    }
    if (u_out != NULL) {
        const uint32_t n = lu0 < lb ? lu0 : lb;
        for (uint32_t i = 0u; i < n; i++) {
            u_out[i] = poly_mul_barrett(u0[i], inv_lc, p, mu, sm1, shhi);
        }
    }
    if (v_out != NULL) {
        const uint32_t n = lv0 < la ? lv0 : la;
        for (uint32_t i = 0u; i < n; i++) {
            v_out[i] = poly_mul_barrett(v0[i], inv_lc, p, mu, sm1, shhi);
        }
    }
    free(mem);
    return BM_OK;
}

static bm_status poly_gcd_one(const bm_poly_context *c, const uint64_t *a_in,
                              uint32_t la, const uint64_t *b_in, uint32_t lb,
                              uint64_t *g_out, uint64_t *u_out, uint64_t *v_out,
                              uint32_t threads)
{
    const uint32_t max_l = la > lb ? la : lb;
    if (max_l <= 256u) {
        return poly_gcd_euclid(c, a_in, la, b_in, lb, g_out, u_out, v_out);
    }
    const uint64_t p = c->prime;
    const uint64_t mu = c->mu;
    const uint32_t sm1 = c->s_m1;
    const uint32_t shhi = c->sh_hi;
    const int want_uv = (u_out != NULL || v_out != NULL);

    memset(g_out, 0, (size_t)max_l * sizeof(uint64_t));
    if (u_out != NULL) memset(u_out, 0, (size_t)lb * sizeof(uint64_t));
    if (v_out != NULL) memset(v_out, 0, (size_t)la * sizeof(uint64_t));

    // Reduce inputs mod p into trimmed poly_vecs
    uint64_t *ar = (uint64_t *)malloc((size_t)la * sizeof(uint64_t));
    uint64_t *br = (uint64_t *)malloc((size_t)lb * sizeof(uint64_t));
    if (!ar || !br) {
        free(ar);
        free(br);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < la; i++) ar[i] = poly_mod_u64_barrett(a_in[i], p, mu, sm1);
    for (uint32_t i = 0u; i < lb; i++) br[i] = poly_mod_u64_barrett(b_in[i], p, mu, sm1);
    poly_vec R0 = {ar, la}, R1 = {br, lb};
    pv_trim(&R0);
    pv_trim(&R1);
    if (R0.len == 0u) { free(R0.d); R0.d = NULL; }
    if (R1.len == 0u) { free(R1.d); R1.d = NULL; }

    if (R0.len == 0u && R1.len == 0u) return BM_OK;
    if (R1.len == 0u) {
        const uint64_t inv = poly_inv_mod(R0.d[R0.len - 1u], p);
        for (uint32_t i = 0u; i < R0.len; i++) {
            g_out[i] = poly_mul_barrett(R0.d[i], inv, p, mu, sm1, shhi);
        }
        if (u_out != NULL) u_out[0] = inv;
        pv_free(&R0);
        return BM_OK;
    }
    if (R0.len == 0u) {
        const uint64_t inv = poly_inv_mod(R1.d[R1.len - 1u], p);
        for (uint32_t i = 0u; i < R1.len; i++) {
            g_out[i] = poly_mul_barrett(R1.d[i], inv, p, mu, sm1, shhi);
        }
        if (v_out != NULL) v_out[0] = inv;
        pv_free(&R1);
        return BM_OK;
    }

    int swapped = 0;
    if (R0.len < R1.len) {
        poly_vec t = R0; R0 = R1; R1 = t;
        swapped = 1;
    }

    poly_mat2 Mtot = {{{{0}}}};
    bm_status st = BM_OK;
    if (want_uv) st = pm_ident(&Mtot);

    // Ensure deg(R0) > deg(R1) via 1 initial divrem if deg(R0) == deg(R1)
    if (st == BM_OK && R0.len == R1.len) {
        poly_vec q = {0}, rem = {0};
        st = pv_divrem(c, &R0, &R1, threads, &q, &rem);
        if (st == BM_OK && want_uv) {
            // Mtot <- [0, 1; 1, -q] * Mtot (initially I => [0, 1; 1, -q])
            poly_mat2 Q = {{{{0}}}};
            st = pv_const(1ull, &Q.m[0][1]);
            if (st == BM_OK) st = pv_const(1ull, &Q.m[1][0]);
            if (st == BM_OK && q.len > 0u) {
                Q.m[1][1].d = (uint64_t *)malloc((size_t)q.len * sizeof(uint64_t));
                if (Q.m[1][1].d == NULL) st = BM_ERR_MEMORY;
                else {
                    for (uint32_t i = 0u; i < q.len; i++) {
                        Q.m[1][1].d[i] = poly_neg_mod(q.d[i], p);
                    }
                    Q.m[1][1].len = q.len;
                }
            }
            if (st == BM_OK) {
                pm_free(&Mtot);
                Mtot = Q;
            } else {
                pm_free(&Q);
            }
        }
        pv_free(&q);
        pv_free(&R0);
        R0 = R1;
        R1 = rem;
    }

    while (st == BM_OK && R1.len > 0u) {
        if (R0.len > POLY_HGCD_LEAF) {
            poly_mat2 Mstep = {{{{0}}}};
            st = poly_hgcd_rec(c, &R0, &R1, threads, &Mstep);
            if (st != BM_OK) break;
            poly_vec n0 = {0}, n1 = {0};
            st = pm_apply(c, &Mstep, &R0, &R1, threads, &n0, &n1);
            pv_free(&R0);
            pv_free(&R1);
            R0 = n0;
            R1 = n1;
            if (st == BM_OK && want_uv) {
                poly_mat2 nm = {{{{0}}}};
                st = pm_mul(c, &Mstep, &Mtot, threads, &nm);
                pm_free(&Mtot);
                Mtot = nm;
            }
            pm_free(&Mstep);
            if (st != BM_OK || R1.len == 0u) break;
        } else {
            // Fast in-place Euclidean finish down to R1 == 0
            poly_mat2 Mstep = {{{{0}}}};
            st = poly_hgcd_base(c, &R0, &R1, 0u, &Mstep);
            if (st != BM_OK) break;
            poly_vec n0 = {0}, n1 = {0};
            st = pm_apply(c, &Mstep, &R0, &R1, threads, &n0, &n1);
            pv_free(&R0);
            pv_free(&R1);
            R0 = n0;
            R1 = n1;
            if (st == BM_OK && want_uv) {
                poly_mat2 nm = {{{{0}}}};
                st = pm_mul(c, &Mstep, &Mtot, threads, &nm);
                pm_free(&Mtot);
                Mtot = nm;
            }
            pm_free(&Mstep);
            break;
        }
        // One exact divrem step (guarantees strict degree drop)
        poly_vec q = {0}, rem = {0};
        st = pv_divrem(c, &R0, &R1, threads, &q, &rem);
        if (st == BM_OK && want_uv) {
            poly_mat2 nm = {{{{0}}}};
            nm.m[0][0] = Mtot.m[1][0];
            nm.m[0][1] = Mtot.m[1][1];
            Mtot.m[1][0].d = NULL; Mtot.m[1][0].len = 0u;
            Mtot.m[1][1].d = NULL; Mtot.m[1][1].len = 0u;
            for (int col = 0; col < 2 && st == BM_OK; col++) {
                poly_vec t = {0};
                st = pv_mul(c, &q, &nm.m[0][col], threads, &t);
                if (st == BM_OK) {
                    st = pv_add_sub(c, &Mtot.m[0][col], &t, 1, &nm.m[1][col]);
                }
                pv_free(&t);
            }
            pm_free(&Mtot);
            Mtot = nm;
        }
        pv_free(&q);
        pv_free(&R0);
        R0 = R1;
        R1 = rem;
    }

    if (st == BM_OK && R0.len > 0u) {
        const uint64_t inv_lc = poly_inv_mod(R0.d[R0.len - 1u], p);
        for (uint32_t i = 0u; i < R0.len; i++) {
            g_out[i] = poly_mul_barrett(R0.d[i], inv_lc, p, mu, sm1, shhi);
        }
        if (want_uv) {
            const poly_vec *U = swapped ? &Mtot.m[0][1] : &Mtot.m[0][0];
            const poly_vec *V = swapped ? &Mtot.m[0][0] : &Mtot.m[0][1];
            if (u_out != NULL) {
                const uint32_t n = U->len < lb ? U->len : lb;
                for (uint32_t i = 0u; i < n; i++) {
                    u_out[i] = poly_mul_barrett(U->d[i], inv_lc, p, mu, sm1, shhi);
                }
            }
            if (v_out != NULL) {
                const uint32_t n = V->len < la ? V->len : la;
                for (uint32_t i = 0u; i < n; i++) {
                    v_out[i] = poly_mul_barrett(V->d[i], inv_lc, p, mu, sm1, shhi);
                }
            }
        }
    }

    pv_free(&R0);
    pv_free(&R1);
    pm_free(&Mtot);
    return st;
}

// ---------------------------------------------------------------------------
// 6. Parallel Aberth-Ehrlich Complex Polynomial Root-Finder (deg in [1, 512])
// ---------------------------------------------------------------------------

typedef struct poly_cpx_f64 {
    double re;
    double im;
} poly_cpx_f64;

static inline double poly_cabs_f64(poly_cpx_f64 z)
{
    return hypot(z.re, z.im);
}

static inline poly_cpx_f64 poly_cmul_f64(poly_cpx_f64 a, poly_cpx_f64 b)
{
    poly_cpx_f64 r = {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
    return r;
}

// Overflow-free Smith complex division for finite double operands.
static inline poly_cpx_f64 poly_cdiv_f64(poly_cpx_f64 a, poly_cpx_f64 b)
{
    const double ar = fabs(b.re);
    const double ai = fabs(b.im);
    poly_cpx_f64 r = {0.0, 0.0};
    if (ar == 0.0 && ai == 0.0) return r;
    if (ar >= ai) {
        const double t = b.im / b.re;
        const double den = b.re + b.im * t;
        r.re = (a.re + a.im * t) / den;
        r.im = (a.im - a.re * t) / den;
    } else {
        const double t = b.re / b.im;
        const double den = b.im + b.re * t;
        r.re = (a.re * t + a.im) / den;
        r.im = (a.im * t - a.re) / den;
    }
    return r;
}

static int poly_root_cmp_f32(const void *pa, const void *pb)
{
    const float *a = (const float *)pa;
    const float *b = (const float *)pb;
    if (a[0] < b[0]) return -1;
    if (a[0] > b[0]) return 1;
    if (a[1] < b[1]) return -1;
    if (a[1] > b[1]) return 1;
    return 0;
}

static inline float poly_norm_zero_f32(float x)
{
    return (x == 0.0f) ? 0.0f : x;
}

static bm_status poly_roots_one(const float *coeffs, uint32_t deg,
                                int real_coeffs, uint32_t max_iters,
                                double tol, float *roots_out,
                                uint32_t *iters_out, double *max_berr_out)
{
    poly_cpx_f64 a[BM_POLY_MAX_ROOTS_DEG + 1u];
    double scale = 0.0;
    for (uint32_t k = 0u; k <= deg; k++) {
        const double re = real_coeffs ? (double)coeffs[k]
                                      : (double)coeffs[2u * k];
        const double im = real_coeffs ? 0.0 : (double)coeffs[2u * k + 1u];
        a[k].re = re;
        a[k].im = im;
        const double m = fabs(re) > fabs(im) ? fabs(re) : fabs(im);
        if (m > scale) scale = m;
    }
    if (a[deg].re == 0.0 && a[deg].im == 0.0) return BM_ERR_RANGE;
    if (scale == 0.0) return BM_ERR_RANGE;

    // Exact power-of-two normalization: zero rounding error across [1e-38, 1e38]
    int s_exp = 0;
    (void)frexp(scale, &s_exp);
    for (uint32_t k = 0u; k <= deg; k++) {
        a[k].re = ldexp(a[k].re, -s_exp);
        a[k].im = ldexp(a[k].im, -s_exp);
    }

    // Deflate exact zero roots
    uint32_t z0 = 0u;
    while (z0 < deg && a[z0].re == 0.0 && a[z0].im == 0.0) {
        roots_out[2u * z0] = 0.0f;
        roots_out[2u * z0 + 1u] = 0.0f;
        z0++;
    }
    const uint32_t d = deg - z0;
    if (d == 0u) {
        if (iters_out) *iters_out = 0u;
        if (max_berr_out) *max_berr_out = 0.0;
        return BM_OK;
    }

    poly_cpx_f64 *c = a + z0;
    poly_cpx_f64 z[BM_POLY_MAX_ROOTS_DEG];
    uint8_t conv[BM_POLY_MAX_ROOTS_DEG];
    memset(conv, 0, d);

    // Direct exact formula for linear polynomials
    if (d == 1u) {
        const poly_cpx_f64 neg0 = {-c[0].re, -c[0].im};
        z[0] = poly_cdiv_f64(neg0, c[1]);
        if (!isfinite(z[0].re) || !isfinite(z[0].im)) return BM_ERR_NONFINITE;
        const float rf = poly_norm_zero_f32((float)z[0].re);
        const float imf = poly_norm_zero_f32((float)z[0].im);
        if (!isfinite(rf) || !isfinite(imf)) return BM_ERR_NONFINITE;
        roots_out[2u * z0] = rf;
        roots_out[2u * z0 + 1u] = imf;
        qsort(roots_out, deg, 2u * sizeof(float), poly_root_cmp_f32);
        if (iters_out) *iters_out = 1u;
        if (max_berr_out) *max_berr_out = 0.0;
        return BM_OK;
    }

    // Bini's upper convex hull starting circles over (k, log |c_k|)
    uint32_t hull[BM_POLY_MAX_ROOTS_DEG + 1u];
    double log_c[BM_POLY_MAX_ROOTS_DEG + 1u];
    uint32_t nh = 0u;
    for (uint32_t k = 0u; k <= d; k++) {
        const double mag = poly_cabs_f64(c[k]);
        if (mag == 0.0) continue;
        log_c[k] = log(mag);
        while (nh >= 2u) {
            const uint32_t ia = hull[nh - 2u];
            const uint32_t ib = hull[nh - 1u];
            const double lhs =
                (log_c[k] - log_c[ib]) * (double)(ib - ia);
            const double rhs =
                (log_c[ib] - log_c[ia]) * (double)(k - ib);
            if (lhs >= rhs) {
                nh--;
            } else {
                break;
            }
        }
        hull[nh++] = k;
    }

    uint32_t pos = 0u;
    for (uint32_t s = 0u; s + 1u < nh; s++) {
        const uint32_t k0 = hull[s];
        const uint32_t k1 = hull[s + 1u];
        const uint32_t mult = k1 - k0;
        double rad = exp((log_c[k0] - log_c[k1]) / (double)mult);
        if (!(rad > 1e-35)) rad = 1e-35;
        if (rad > 1e35) rad = 1e35;
        const double phase0 =
            0.1234567 + (2.0 * M_PI * (double)(s + 1u)) / (double)(d + 1u);
        for (uint32_t j = 0u; j < mult; j++) {
            const double ang =
                phase0 + (2.0 * M_PI * (double)j) / (double)mult;
            z[pos].re = rad * cos(ang);
            z[pos].im = rad * sin(ang);
            pos++;
        }
    }

    double cab[BM_POLY_MAX_ROOTS_DEG + 1u];
    for (uint32_t k = 0u; k <= d; k++) cab[k] = poly_cabs_f64(c[k]);

    uint32_t it_used = 0u;
    double worst_berr = 0.0;
    for (uint32_t it = 0u; it < max_iters; it++) {
        it_used = it + 1u;
        uint32_t n_conv = 0u;
        worst_berr = 0.0;
        for (uint32_t k = 0u; k < d; k++) {
            if (conv[k] != 0u) {
                n_conv++;
                continue;
            }
            const poly_cpx_f64 zk = z[k];
            const double az = poly_cabs_f64(zk);
            poly_cpx_f64 pval, dpval;
            double bnd = 0.0;
            poly_cpx_f64 newton;

            if (az <= 1.0) {
                pval = c[d];
                dpval.re = 0.0;
                dpval.im = 0.0;
                bnd = cab[d];
                for (int j = (int)d - 1; j >= 0; j--) {
                    dpval = poly_cmul_f64(dpval, zk);
                    dpval.re += pval.re;
                    dpval.im += pval.im;
                    pval = poly_cmul_f64(pval, zk);
                    pval.re += c[j].re;
                    pval.im += c[j].im;
                    bnd = bnd * az + cab[j];
                }
                const double ap = poly_cabs_f64(pval);
                const double berr = (bnd > 0.0) ? (ap / bnd) : 0.0;
                if (berr > worst_berr) worst_berr = berr;
                const double step_tol = fmax(1e-6, 2.0 * tol) * (az + 1.0);
                if (berr <= 1e-13 ||
                    (berr <= tol && dpval.re == 0.0 && dpval.im == 0.0)) {
                    conv[k] = 1u;
                    n_conv++;
                    continue;
                }
                if (dpval.re == 0.0 && dpval.im == 0.0) {
                    const double eps = 1e-5 * (az + 1.0);
                    z[k].re += eps * cos((double)(k + it + 1u));
                    z[k].im += eps * sin((double)(k + it + 1u));
                    continue;
                }
                newton = poly_cdiv_f64(pval, dpval);
                if (berr <= tol && poly_cabs_f64(newton) <= step_tol) {
                    conv[k] = 1u;
                    n_conv++;
                    continue;
                }
            } else {
                // Reversed Horner in u = 1 / zk (|u| < 1): overflow-free
                const poly_cpx_f64 one = {1.0, 0.0};
                const poly_cpx_f64 u = poly_cdiv_f64(one, zk);
                const double au = poly_cabs_f64(u);
                poly_cpx_f64 qval = c[0];
                poly_cpx_f64 dqval = {0.0, 0.0};
                bnd = cab[0];
                for (uint32_t j = 1u; j <= d; j++) {
                    dqval = poly_cmul_f64(dqval, u);
                    dqval.re += qval.re;
                    dqval.im += qval.im;
                    qval = poly_cmul_f64(qval, u);
                    qval.re += c[j].re;
                    qval.im += c[j].im;
                    bnd = bnd * au + cab[j];
                }
                const double aq = poly_cabs_f64(qval);
                const double berr = (bnd > 0.0) ? (aq / bnd) : 0.0;
                if (berr > worst_berr) worst_berr = berr;
                const double step_tol = fmax(1e-6, 2.0 * tol) * (az + 1.0);
                // P(z)/P'(z) = z * Q(u) / (d * Q(u) - u * Q'(u))
                const poly_cpx_f64 udq = poly_cmul_f64(u, dqval);
                const poly_cpx_f64 den = {(double)d * qval.re - udq.re,
                                          (double)d * qval.im - udq.im};
                if (berr <= 1e-13 ||
                    (berr <= tol && den.re == 0.0 && den.im == 0.0)) {
                    conv[k] = 1u;
                    n_conv++;
                    continue;
                }
                if (den.re == 0.0 && den.im == 0.0) {
                    const double eps = 1e-5 * az;
                    z[k].re += eps * cos((double)(k + it + 1u));
                    z[k].im += eps * sin((double)(k + it + 1u));
                    continue;
                }
                newton = poly_cmul_f64(zk, poly_cdiv_f64(qval, den));
                if (berr <= tol && poly_cabs_f64(newton) <= step_tol) {
                    conv[k] = 1u;
                    n_conv++;
                    continue;
                }
            }

            // Aberth-Ehrlich repulsion sum S = sum_{j != k} 1 / (z_k - z_j)
            poly_cpx_f64 sum = {0.0, 0.0};
            const poly_cpx_f64 one = {1.0, 0.0};
            for (uint32_t j = 0u; j < d; j++) {
                if (j == k) continue;
                const double dx = zk.re - z[j].re;
                const double dy = zk.im - z[j].im;
                const double d2 = dx * dx + dy * dy;
                if (d2 > 1e-250 && d2 < 1e250) {
                    const double inv_d2 = 1.0 / d2;
                    sum.re += dx * inv_d2;
                    sum.im -= dy * inv_d2;
                } else if (dx != 0.0 || dy != 0.0) {
                    const poly_cpx_f64 diff = {dx, dy};
                    const poly_cpx_f64 inv = poly_cdiv_f64(one, diff);
                    sum.re += inv.re;
                    sum.im += inv.im;
                }
            }
            const poly_cpx_f64 ns = poly_cmul_f64(newton, sum);
            const poly_cpx_f64 aden = {1.0 - ns.re, -ns.im};
            poly_cpx_f64 step = newton;
            if (aden.re != 0.0 || aden.im != 0.0) {
                step = poly_cdiv_f64(newton, aden);
            }
            if (isfinite(step.re) && isfinite(step.im)) {
                z[k].re -= step.re;
                z[k].im -= step.im;
            } else {
                const double eps = 1e-5 * (az + 1.0);
                z[k].re += eps * cos((double)(k + it + 1u));
                z[k].im += eps * sin((double)(k + it + 1u));
            }
        }
        if (n_conv == d) break;
    }

    for (uint32_t k = 0u; k < d; k++) {
        if (!isfinite(z[k].re) || !isfinite(z[k].im)) return BM_ERR_NONFINITE;
        const float rf = poly_norm_zero_f32((float)z[k].re);
        const float imf = poly_norm_zero_f32((float)z[k].im);
        if (!isfinite(rf) || !isfinite(imf)) return BM_ERR_NONFINITE;
        roots_out[2u * (z0 + k)] = rf;
        roots_out[2u * (z0 + k) + 1u] = imf;
    }
    qsort(roots_out, deg, 2u * sizeof(float), poly_root_cmp_f32);
    if (iters_out) *iters_out = it_used;
    if (max_berr_out) *max_berr_out = worst_berr;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Hidden Batch-Range Workers (Shared with src/gpu_poly.m HETERO Engine)
// ---------------------------------------------------------------------------

typedef struct poly_batch_ctx {
    const bm_poly_context *c;
    const uint64_t *a;
    const uint64_t *b;
    uint64_t *out0;
    uint64_t *out1;
    uint64_t *out2;
    const float *f_in;
    float *f_out;
    uint32_t len_a;
    uint32_t len_b;
    uint32_t len_o;
    uint32_t b0;
    uint32_t b1;
    uint32_t threads;
    uint32_t flags;
    uint32_t max_iters;
    double tol;
    _Atomic int err_code; // priority: NONFINITE > RANGE > MEMORY
    _Atomic uint32_t max_steps;
    double worker_max_err[BM_POLY_MAX_THREADS];
} poly_batch_ctx;

static void poly_merge_err(_Atomic int *slot, bm_status st)
{
    if (st == BM_OK) return;
    int cur = atomic_load_explicit(slot, memory_order_relaxed);
    for (;;) {
        int next = cur;
        if (st == BM_ERR_NONFINITE) {
            next = (int)BM_ERR_NONFINITE;
        } else if (cur != (int)BM_ERR_NONFINITE) {
            if (st == BM_ERR_RANGE || cur == (int)BM_OK) next = (int)st;
        }
        if (next == cur) return;
        if (atomic_compare_exchange_weak_explicit(
                slot, &cur, next, memory_order_relaxed, memory_order_relaxed)) {
            return;
        }
    }
}

static void poly_mul_batch_worker(void *vctx, uint32_t tid)
{
    poly_batch_ctx *x = (poly_batch_ctx *)vctx;
    const uint32_t count = x->b1 - x->b0;
    const uint32_t i0 = x->b0 + (uint32_t)(((uint64_t)count * tid) / x->threads);
    const uint32_t i1 =
        x->b0 + (uint32_t)(((uint64_t)count * (tid + 1u)) / x->threads);
    const uint32_t n = poly_next_pow2_u32(x->len_o);
    const int is_sq = (x->a == x->b && x->len_a == x->len_b);
    const uint32_t scap = (x->len_a > 32u && x->len_b > 32u && x->len_o > 64u)
                              ? (is_sq ? n : 2u * n)
                              : 0u;
    uint64_t *sc =
        scap > 0u ? (uint64_t *)malloc((size_t)scap * sizeof(uint64_t)) : NULL;
    if (scap > 0u && sc == NULL) {
        poly_merge_err(&x->err_code, BM_ERR_MEMORY);
        return;
    }
    for (uint32_t bi = i0; bi < i1; bi++) {
        bm_status st = poly_mul_one(
            x->c, x->a + (size_t)bi * x->len_a, x->len_a,
            x->b + (size_t)bi * x->len_b, x->len_b,
            x->out0 + (size_t)bi * x->len_o, 1u, sc, scap);
        if (st != BM_OK) {
            poly_merge_err(&x->err_code, st);
            break;
        }
    }
    free(sc);
}

POLY_HIDDEN bm_status bm_poly_cpu_mul_range(
    const bm_poly_context *c, const uint64_t *a, uint32_t len_a,
    const uint64_t *b, uint32_t len_b, uint64_t *out, uint32_t b0, uint32_t b1,
    uint32_t threads)
{
    if (b1 <= b0) return BM_OK;
    const uint32_t len_o = len_a + len_b - 1u;
    const uint32_t count = b1 - b0;
    if (count == 1u) {
        return poly_mul_one(c, a + (size_t)b0 * len_a, len_a,
                            b + (size_t)b0 * len_b, len_b,
                            out + (size_t)b0 * len_o, threads, NULL, 0u);
    }
    uint32_t nt = threads > 1u ? threads : 1u;
    if (nt > count) nt = count;
    poly_batch_ctx ctx = {0};
    ctx.c = c; ctx.a = a; ctx.b = b; ctx.out0 = out;
    ctx.len_a = len_a; ctx.len_b = len_b; ctx.len_o = len_o;
    ctx.b0 = b0; ctx.b1 = b1; ctx.threads = nt;
    atomic_init(&ctx.err_code, (int)BM_OK);
    if (nt > 1u) {
        bm_sme_pool_run(poly_mul_batch_worker, &ctx, nt);
    } else {
        poly_mul_batch_worker(&ctx, 0u);
    }
    return (bm_status)atomic_load(&ctx.err_code);
}

static void poly_inv_batch_worker(void *vctx, uint32_t tid)
{
    poly_batch_ctx *x = (poly_batch_ctx *)vctx;
    const uint32_t count = x->b1 - x->b0;
    const uint32_t i0 = x->b0 + (uint32_t)(((uint64_t)count * tid) / x->threads);
    const uint32_t i1 =
        x->b0 + (uint32_t)(((uint64_t)count * (tid + 1u)) / x->threads);
    for (uint32_t bi = i0; bi < i1; bi++) {
        bm_status st = poly_inv_one(x->c, x->a + (size_t)bi * x->len_a,
                                    x->len_a, x->len_o,
                                    x->out0 + (size_t)bi * x->len_o, 1u);
        if (st != BM_OK) {
            poly_merge_err(&x->err_code, st);
            return;
        }
    }
}

POLY_HIDDEN bm_status bm_poly_cpu_inv_range(const bm_poly_context *c,
                                            const uint64_t *a, uint32_t len_a,
                                            uint32_t n_out, uint64_t *out,
                                            uint32_t b0, uint32_t b1,
                                            uint32_t threads)
{
    if (b1 <= b0) return BM_OK;
    const uint32_t count = b1 - b0;
    if (count == 1u) {
        return poly_inv_one(c, a + (size_t)b0 * len_a, len_a, n_out,
                            out + (size_t)b0 * n_out, threads);
    }
    uint32_t nt = threads > 1u ? threads : 1u;
    if (nt > count) nt = count;
    poly_batch_ctx ctx = {0};
    ctx.c = c; ctx.a = a; ctx.out0 = out;
    ctx.len_a = len_a; ctx.len_o = n_out;
    ctx.b0 = b0; ctx.b1 = b1; ctx.threads = nt;
    atomic_init(&ctx.err_code, (int)BM_OK);
    if (nt > 1u) {
        bm_sme_pool_run(poly_inv_batch_worker, &ctx, nt);
    } else {
        poly_inv_batch_worker(&ctx, 0u);
    }
    return (bm_status)atomic_load(&ctx.err_code);
}

static void poly_divrem_batch_worker(void *vctx, uint32_t tid)
{
    poly_batch_ctx *x = (poly_batch_ctx *)vctx;
    const uint32_t count = x->b1 - x->b0;
    const uint32_t i0 = x->b0 + (uint32_t)(((uint64_t)count * tid) / x->threads);
    const uint32_t i1 =
        x->b0 + (uint32_t)(((uint64_t)count * (tid + 1u)) / x->threads);
    for (uint32_t bi = i0; bi < i1; bi++) {
        bm_status st = poly_divrem_one(
            x->c, x->a + (size_t)bi * x->len_a, x->len_a,
            x->b + (size_t)bi * x->len_b, x->len_b,
            x->out0 + (size_t)bi * x->len_a,
            x->out1 + (size_t)bi * x->len_b, 1u);
        if (st != BM_OK) {
            poly_merge_err(&x->err_code, st);
            return;
        }
    }
}

POLY_HIDDEN bm_status bm_poly_cpu_divrem_range(
    const bm_poly_context *c, const uint64_t *a, uint32_t len_a,
    const uint64_t *b, uint32_t len_b, uint64_t *q_out, uint64_t *r_out,
    uint32_t b0, uint32_t b1, uint32_t threads)
{
    if (b1 <= b0) return BM_OK;
    const uint32_t count = b1 - b0;
    if (count == 1u) {
        return poly_divrem_one(c, a + (size_t)b0 * len_a, len_a,
                               b + (size_t)b0 * len_b, len_b,
                               q_out + (size_t)b0 * len_a,
                               r_out + (size_t)b0 * len_b, threads);
    }
    uint32_t nt = threads > 1u ? threads : 1u;
    if (nt > count) nt = count;
    poly_batch_ctx ctx = {0};
    ctx.c = c; ctx.a = a; ctx.b = b; ctx.out0 = q_out; ctx.out1 = r_out;
    ctx.len_a = len_a; ctx.len_b = len_b;
    ctx.b0 = b0; ctx.b1 = b1; ctx.threads = nt;
    atomic_init(&ctx.err_code, (int)BM_OK);
    if (nt > 1u) {
        bm_sme_pool_run(poly_divrem_batch_worker, &ctx, nt);
    } else {
        poly_divrem_batch_worker(&ctx, 0u);
    }
    return (bm_status)atomic_load(&ctx.err_code);
}

static void poly_eval_batch_worker(void *vctx, uint32_t tid)
{
    poly_batch_ctx *x = (poly_batch_ctx *)vctx;
    const uint32_t count = x->b1 - x->b0;
    const uint32_t i0 = x->b0 + (uint32_t)(((uint64_t)count * tid) / x->threads);
    const uint32_t i1 =
        x->b0 + (uint32_t)(((uint64_t)count * (tid + 1u)) / x->threads);
    for (uint32_t bi = i0; bi < i1; bi++) {
        bm_status st = poly_eval_one(
            x->c, x->a + (size_t)bi * x->len_a, x->len_a,
            x->b + (size_t)bi * x->len_b, x->len_b,
            x->out0 + (size_t)bi * x->len_b, 1u);
        if (st != BM_OK) {
            poly_merge_err(&x->err_code, st);
            return;
        }
    }
}

POLY_HIDDEN bm_status bm_poly_cpu_eval_range(
    const bm_poly_context *c, const uint64_t *poly, uint32_t len_poly,
    const uint64_t *pts, uint32_t n_pts, uint64_t *out, uint32_t b0,
    uint32_t b1, uint32_t threads)
{
    if (b1 <= b0) return BM_OK;
    const uint32_t count = b1 - b0;
    if (count == 1u) {
        return poly_eval_one(c, poly + (size_t)b0 * len_poly, len_poly,
                             pts + (size_t)b0 * n_pts, n_pts,
                             out + (size_t)b0 * n_pts, threads);
    }
    uint32_t nt = threads > 1u ? threads : 1u;
    if (nt > count) nt = count;
    poly_batch_ctx ctx = {0};
    ctx.c = c; ctx.a = poly; ctx.b = pts; ctx.out0 = out;
    ctx.len_a = len_poly; ctx.len_b = n_pts;
    ctx.b0 = b0; ctx.b1 = b1; ctx.threads = nt;
    atomic_init(&ctx.err_code, (int)BM_OK);
    if (nt > 1u) {
        bm_sme_pool_run(poly_eval_batch_worker, &ctx, nt);
    } else {
        poly_eval_batch_worker(&ctx, 0u);
    }
    return (bm_status)atomic_load(&ctx.err_code);
}

static void poly_interp_batch_worker(void *vctx, uint32_t tid)
{
    poly_batch_ctx *x = (poly_batch_ctx *)vctx;
    const uint32_t count = x->b1 - x->b0;
    const uint32_t i0 = x->b0 + (uint32_t)(((uint64_t)count * tid) / x->threads);
    const uint32_t i1 =
        x->b0 + (uint32_t)(((uint64_t)count * (tid + 1u)) / x->threads);
    for (uint32_t bi = i0; bi < i1; bi++) {
        bm_status st = poly_interp_one(
            x->c, x->a + (size_t)bi * x->len_a, x->b + (size_t)bi * x->len_a,
            x->len_a, x->out0 + (size_t)bi * x->len_a, 1u);
        if (st != BM_OK) {
            poly_merge_err(&x->err_code, st);
            return;
        }
    }
}

POLY_HIDDEN bm_status bm_poly_cpu_interp_range(const bm_poly_context *c,
                                               const uint64_t *xs,
                                               const uint64_t *ys, uint32_t n,
                                               uint64_t *out, uint32_t b0,
                                               uint32_t b1, uint32_t threads)
{
    if (b1 <= b0) return BM_OK;
    const uint32_t count = b1 - b0;
    if (count == 1u) {
        return poly_interp_one(c, xs + (size_t)b0 * n, ys + (size_t)b0 * n, n,
                               out + (size_t)b0 * n, threads);
    }
    uint32_t nt = threads > 1u ? threads : 1u;
    if (nt > count) nt = count;
    poly_batch_ctx ctx = {0};
    ctx.c = c; ctx.a = xs; ctx.b = ys; ctx.out0 = out;
    ctx.len_a = n;
    ctx.b0 = b0; ctx.b1 = b1; ctx.threads = nt;
    atomic_init(&ctx.err_code, (int)BM_OK);
    if (nt > 1u) {
        bm_sme_pool_run(poly_interp_batch_worker, &ctx, nt);
    } else {
        poly_interp_batch_worker(&ctx, 0u);
    }
    return (bm_status)atomic_load(&ctx.err_code);
}

static void poly_gcd_batch_worker(void *vctx, uint32_t tid)
{
    poly_batch_ctx *x = (poly_batch_ctx *)vctx;
    const uint32_t count = x->b1 - x->b0;
    const uint32_t i0 = x->b0 + (uint32_t)(((uint64_t)count * tid) / x->threads);
    const uint32_t i1 =
        x->b0 + (uint32_t)(((uint64_t)count * (tid + 1u)) / x->threads);
    for (uint32_t bi = i0; bi < i1; bi++) {
        bm_status st = poly_gcd_one(
            x->c, x->a + (size_t)bi * x->len_a, x->len_a,
            x->b + (size_t)bi * x->len_b, x->len_b,
            x->out0 + (size_t)bi * x->len_o,
            x->out1 != NULL ? (x->out1 + (size_t)bi * x->len_b) : NULL,
            x->out2 != NULL ? (x->out2 + (size_t)bi * x->len_a) : NULL, 1u);
        if (st != BM_OK) {
            poly_merge_err(&x->err_code, st);
            return;
        }
    }
}

POLY_HIDDEN bm_status bm_poly_cpu_gcd_range(
    const bm_poly_context *c, const uint64_t *a, uint32_t len_a,
    const uint64_t *b, uint32_t len_b, uint64_t *g_out, uint64_t *u_out,
    uint64_t *v_out, uint32_t b0, uint32_t b1, uint32_t threads)
{
    if (b1 <= b0) return BM_OK;
    const uint32_t lg = len_a > len_b ? len_a : len_b;
    const uint32_t count = b1 - b0;
    if (count == 1u) {
        return poly_gcd_one(
            c, a + (size_t)b0 * len_a, len_a, b + (size_t)b0 * len_b, len_b,
            g_out + (size_t)b0 * lg,
            u_out != NULL ? (u_out + (size_t)b0 * len_b) : NULL,
            v_out != NULL ? (v_out + (size_t)b0 * len_a) : NULL, threads);
    }
    uint32_t nt = threads > 1u ? threads : 1u;
    if (nt > count) nt = count;
    poly_batch_ctx ctx = {0};
    ctx.c = c; ctx.a = a; ctx.b = b;
    ctx.out0 = g_out; ctx.out1 = u_out; ctx.out2 = v_out;
    ctx.len_a = len_a; ctx.len_b = len_b; ctx.len_o = lg;
    ctx.b0 = b0; ctx.b1 = b1; ctx.threads = nt;
    atomic_init(&ctx.err_code, (int)BM_OK);
    if (nt > 1u) {
        bm_sme_pool_run(poly_gcd_batch_worker, &ctx, nt);
    } else {
        poly_gcd_batch_worker(&ctx, 0u);
    }
    return (bm_status)atomic_load(&ctx.err_code);
}

static void poly_roots_batch_worker(void *vctx, uint32_t tid)
{
    poly_batch_ctx *x = (poly_batch_ctx *)vctx;
    const uint32_t count = x->b1 - x->b0;
    const uint32_t i0 = x->b0 + (uint32_t)(((uint64_t)count * tid) / x->threads);
    const uint32_t i1 =
        x->b0 + (uint32_t)(((uint64_t)count * (tid + 1u)) / x->threads);
    const int real_c = (x->flags & BM_POLY_FLAG_REAL_COEFFS) != 0u ? 1 : 0;
    const uint32_t stride_in =
        real_c ? (x->len_a + 1u) : (2u * (x->len_a + 1u));
    const uint32_t stride_out = 2u * x->len_a;

    uint32_t loc_steps = 0u;
    double loc_err = 0.0;
    for (uint32_t bi = i0; bi < i1; bi++) {
        uint32_t it = 0u;
        double be = 0.0;
        bm_status st = poly_roots_one(x->f_in + (size_t)bi * stride_in,
                                      x->len_a, real_c, x->max_iters, x->tol,
                                      x->f_out + (size_t)bi * stride_out, &it,
                                      &be);
        if (st != BM_OK) {
            poly_merge_err(&x->err_code, st);
            continue;
        }
        if (it > loc_steps) loc_steps = it;
        if (be > loc_err) loc_err = be;
    }
    uint32_t cur = atomic_load_explicit(&x->max_steps, memory_order_relaxed);
    while (loc_steps > cur &&
           !atomic_compare_exchange_weak_explicit(
               &x->max_steps, &cur, loc_steps, memory_order_relaxed,
               memory_order_relaxed)) {
    }
    x->worker_max_err[tid] = loc_err;
}

POLY_HIDDEN bm_status bm_poly_cpu_roots_range(const float *coeffs, uint32_t deg,
                                              float *roots_out, uint32_t b0,
                                              uint32_t b1, uint32_t flags,
                                              uint32_t max_iters, float tol,
                                              uint32_t threads,
                                              uint32_t *steps_out,
                                              double *max_err_out)
{
    if (b1 <= b0) return BM_OK;
    const int real_c = (flags & BM_POLY_FLAG_REAL_COEFFS) != 0u ? 1 : 0;
    const uint32_t stride_in = real_c ? (deg + 1u) : (2u * (deg + 1u));
    // Strict NONFINITE > RANGE priority across the entire active slice
    int any_zero_lead = 0;
    for (uint32_t bi = b0; bi < b1; bi++) {
        const float *p = coeffs + (size_t)bi * stride_in;
        for (uint32_t k = 0u; k < stride_in; k++) {
            if (!isfinite(p[k])) return BM_ERR_NONFINITE;
        }
        if (real_c) {
            if (p[deg] == 0.0f) any_zero_lead = 1;
        } else {
            if (p[2u * deg] == 0.0f && p[2u * deg + 1u] == 0.0f) {
                any_zero_lead = 1;
            }
        }
    }
    if (any_zero_lead) return BM_ERR_RANGE;

    const uint32_t count = b1 - b0;
    uint32_t nt = threads > 1u ? threads : 1u;
    if (nt > count) nt = count;
    const uint32_t iters =
        max_iters > 0u ? max_iters : BM_POLY_DEFAULT_ROOTS_ITERS;
    const double dtol = (tol > 0.0f) ? (double)tol : (double)BM_POLY_DEFAULT_ROOTS_TOL;

    poly_batch_ctx ctx = {0};
    ctx.f_in = coeffs; ctx.f_out = roots_out;
    ctx.len_a = deg; ctx.b0 = b0; ctx.b1 = b1; ctx.threads = nt;
    ctx.flags = flags; ctx.max_iters = iters; ctx.tol = dtol;
    atomic_init(&ctx.err_code, (int)BM_OK);
    atomic_init(&ctx.max_steps, 0u);
    if (nt > 1u) {
        bm_sme_pool_run(poly_roots_batch_worker, &ctx, nt);
    } else {
        poly_roots_batch_worker(&ctx, 0u);
    }
    bm_status st = (bm_status)atomic_load(&ctx.err_code);
    if (st == BM_OK) {
        if (steps_out) *steps_out = atomic_load(&ctx.max_steps);
        if (max_err_out) {
            double me = 0.0;
            for (uint32_t t = 0u; t < nt; t++) {
                if (ctx.worker_max_err[t] > me) me = ctx.worker_max_err[t];
            }
            *max_err_out = me;
        }
    }
    return st;
}

// ---------------------------------------------------------------------------
// Public Direct CPU C11 Entry Points
// ---------------------------------------------------------------------------

bm_status bm_cpu_poly_mul_mod_u64(const bm_poly_context *pctx,
                                  const uint64_t *a, uint32_t len_a,
                                  const uint64_t *b, uint32_t len_b,
                                  uint64_t *out, uint32_t batch,
                                  const bm_poly_params *params,
                                  bm_poly_info *info)
{
    if (pctx == NULL || a == NULL || b == NULL || out == NULL ||
        len_a == 0u || len_b == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_poly_params_check(params, BM_POLY_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (batch > BM_POLY_MAX_BATCH) return BM_ERR_RANGE;
    const uint32_t len_o = bm_poly_mul_out_len(len_a, len_b);
    if (len_o == 0u) return BM_ERR_RANGE;
    const uint32_t ntt_n = poly_next_pow2_u32(len_o);
    if (ntt_n == 0u || ntt_n > pctx->max_ntt_len) return BM_ERR_RANGE;

    uint64_t ba = 0ull, bb = 0ull, bo = 0ull;
    if (poly_mul_u64_ovf((uint64_t)batch * len_a, sizeof(uint64_t), &ba) ||
        poly_mul_u64_ovf((uint64_t)batch * len_b, sizeof(uint64_t), &bb) ||
        poly_mul_u64_ovf((uint64_t)batch * len_o, sizeof(uint64_t), &bo) ||
        ba > BM_POLY_MAX_BYTES || bb > BM_POLY_MAX_BYTES ||
        bo > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (poly_ranges_overlap(out, (size_t)bo, a, (size_t)ba) ||
        poly_ranges_overlap(out, (size_t)bo, b, (size_t)bb)) {
        return BM_ERR_ARG;
    }
    const uint32_t th = bm_poly_resolve_threads(params);
    bm_status st =
        bm_poly_cpu_mul_range(pctx, a, len_a, b, len_b, out, 0u, batch, th);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->steps = ntt_n;
        info->extra = len_o;
        info->bytes_in = (a == b && len_a == len_b) ? ba : (ba + bb);
        info->bytes_out = bo;
    }
    return st;
}

bm_status bm_cpu_poly_inv_mod_u64(const bm_poly_context *pctx,
                                  const uint64_t *a, uint32_t len_a,
                                  uint32_t n_out, uint64_t *out, uint32_t batch,
                                  const bm_poly_params *params,
                                  bm_poly_info *info)
{
    if (pctx == NULL || a == NULL || out == NULL || len_a == 0u ||
        n_out == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_poly_params_check(params, BM_POLY_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (batch > BM_POLY_MAX_BATCH || n_out > BM_POLY_MAX_DIVREM_N ||
        len_a > BM_POLY_MAX_NTT_LEN) {
        return BM_ERR_RANGE;
    }
    const uint32_t n_full = poly_next_pow2_u32(n_out);
    if (n_out > 32u && (n_full == 0u || n_full > pctx->max_ntt_len)) {
        return BM_ERR_RANGE;
    }
    uint64_t ba = 0ull, bo = 0ull;
    if (poly_mul_u64_ovf((uint64_t)batch * len_a, sizeof(uint64_t), &ba) ||
        poly_mul_u64_ovf((uint64_t)batch * n_out, sizeof(uint64_t), &bo) ||
        ba > BM_POLY_MAX_BYTES || bo > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (poly_ranges_overlap(out, (size_t)bo, a, (size_t)ba)) return BM_ERR_ARG;

    const uint32_t th = bm_poly_resolve_threads(params);
    bm_status st =
        bm_poly_cpu_inv_range(pctx, a, len_a, n_out, out, 0u, batch, th);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->steps = poly_log2_u32(n_full > 1u ? n_full : 1u);
        info->extra = n_out;
        info->bytes_in = ba;
        info->bytes_out = bo;
    }
    return st;
}

bm_status bm_cpu_poly_divrem_mod_u64(const bm_poly_context *pctx,
                                     const uint64_t *a, uint32_t len_a,
                                     const uint64_t *b, uint32_t len_b,
                                     uint64_t *q_out, uint64_t *r_out,
                                     uint32_t batch,
                                     const bm_poly_params *params,
                                     bm_poly_info *info)
{
    if (pctx == NULL || a == NULL || b == NULL || q_out == NULL ||
        r_out == NULL || len_a == 0u || len_b == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_poly_params_check(params, BM_POLY_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (batch > BM_POLY_MAX_BATCH || len_a > BM_POLY_MAX_DIVREM_N ||
        len_b > BM_POLY_MAX_DIVREM_N) {
        return BM_ERR_RANGE;
    }
    const uint32_t need_ntt =
        poly_next_pow2_u32((len_a > len_b ? len_a : len_b) * 2u);
    if (len_a > 64u && len_b > 32u &&
        (need_ntt == 0u || need_ntt > pctx->max_ntt_len)) {
        return BM_ERR_RANGE;
    }
    uint64_t ba = 0ull, bb = 0ull;
    if (poly_mul_u64_ovf((uint64_t)batch * len_a, sizeof(uint64_t), &ba) ||
        poly_mul_u64_ovf((uint64_t)batch * len_b, sizeof(uint64_t), &bb) ||
        ba > BM_POLY_MAX_BYTES || bb > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (poly_ranges_overlap(q_out, (size_t)ba, a, (size_t)ba) ||
        poly_ranges_overlap(q_out, (size_t)ba, b, (size_t)bb) ||
        poly_ranges_overlap(r_out, (size_t)bb, a, (size_t)ba) ||
        poly_ranges_overlap(r_out, (size_t)bb, b, (size_t)bb) ||
        poly_ranges_overlap(q_out, (size_t)ba, r_out, (size_t)bb)) {
        return BM_ERR_ARG;
    }
    const uint32_t th = bm_poly_resolve_threads(params);
    bm_status st = bm_poly_cpu_divrem_range(pctx, a, len_a, b, len_b, q_out,
                                            r_out, 0u, batch, th);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->steps = need_ntt;
        info->extra = len_a;
        info->bytes_in = ba + bb;
        info->bytes_out = ba + bb;
    }
    return st;
}

bm_status bm_cpu_poly_eval_mod_u64(const bm_poly_context *pctx,
                                   const uint64_t *poly, uint32_t len_poly,
                                   const uint64_t *points, uint32_t n_points,
                                   uint64_t *out, uint32_t batch,
                                   const bm_poly_params *params,
                                   bm_poly_info *info)
{
    if (pctx == NULL || poly == NULL || points == NULL || out == NULL ||
        len_poly == 0u || n_points == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_poly_params_check(params, BM_POLY_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (batch > BM_POLY_MAX_BATCH || len_poly > BM_POLY_MAX_DIVREM_N ||
        n_points > BM_POLY_MAX_EVAL_N) {
        return BM_ERR_RANGE;
    }
    if (n_points > 32u && len_poly > 32u) {
        const uint32_t need_ntt = poly_next_pow2_u32(
            (len_poly > n_points ? len_poly : n_points) * 2u);
        if (need_ntt == 0u || need_ntt > pctx->max_ntt_len) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t bp = 0ull, bx = 0ull;
    if (poly_mul_u64_ovf((uint64_t)batch * len_poly, sizeof(uint64_t), &bp) ||
        poly_mul_u64_ovf((uint64_t)batch * n_points, sizeof(uint64_t), &bx) ||
        bp > BM_POLY_MAX_BYTES || bx > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (poly_ranges_overlap(out, (size_t)bx, poly, (size_t)bp) ||
        poly_ranges_overlap(out, (size_t)bx, points, (size_t)bx)) {
        return BM_ERR_ARG;
    }
    const uint32_t th = bm_poly_resolve_threads(params);
    bm_status st = bm_poly_cpu_eval_range(pctx, poly, len_poly, points,
                                          n_points, out, 0u, batch, th);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->steps = poly_log2_u32(poly_next_pow2_u32(n_points));
        info->extra = n_points;
        info->bytes_in = bp + bx;
        info->bytes_out = bx;
    }
    return st;
}

bm_status bm_cpu_poly_interp_mod_u64(const bm_poly_context *pctx,
                                     const uint64_t *x, const uint64_t *y,
                                     uint32_t n, uint64_t *out, uint32_t batch,
                                     const bm_poly_params *params,
                                     bm_poly_info *info)
{
    if (pctx == NULL || x == NULL || y == NULL || out == NULL || n == 0u ||
        batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_poly_params_check(params, BM_POLY_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (batch > BM_POLY_MAX_BATCH || n > BM_POLY_MAX_INTERP_N) {
        return BM_ERR_RANGE;
    }
    if (n > 32u) {
        const uint32_t need_ntt = poly_next_pow2_u32(n * 2u);
        if (need_ntt == 0u || need_ntt > pctx->max_ntt_len) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t bx = 0ull;
    if (poly_mul_u64_ovf((uint64_t)batch * n, sizeof(uint64_t), &bx) ||
        bx > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (poly_ranges_overlap(out, (size_t)bx, x, (size_t)bx) ||
        poly_ranges_overlap(out, (size_t)bx, y, (size_t)bx)) {
        return BM_ERR_ARG;
    }
    const uint32_t th = bm_poly_resolve_threads(params);
    bm_status st =
        bm_poly_cpu_interp_range(pctx, x, y, n, out, 0u, batch, th);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->steps = poly_log2_u32(poly_next_pow2_u32(n));
        info->extra = n;
        info->bytes_in = 2ull * bx;
        info->bytes_out = bx;
    }
    return st;
}

bm_status bm_cpu_poly_gcd_mod_u64(const bm_poly_context *pctx,
                                  const uint64_t *a, uint32_t len_a,
                                  const uint64_t *b, uint32_t len_b,
                                  uint64_t *g_out, uint64_t *u_out,
                                  uint64_t *v_out, uint32_t batch,
                                  const bm_poly_params *params,
                                  bm_poly_info *info)
{
    if (pctx == NULL || a == NULL || b == NULL || g_out == NULL ||
        len_a == 0u || len_b == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_poly_params_check(params, BM_POLY_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (batch > BM_POLY_MAX_BATCH || len_a > BM_POLY_MAX_GCD_N ||
        len_b > BM_POLY_MAX_GCD_N) {
        return BM_ERR_RANGE;
    }
    const uint32_t lg = len_a > len_b ? len_a : len_b;
    if (lg > 256u) {
        const uint32_t need_ntt = poly_next_pow2_u32(lg * 2u);
        if (need_ntt == 0u || need_ntt > pctx->max_ntt_len) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t ba = 0ull, bb = 0ull, bg = 0ull;
    if (poly_mul_u64_ovf((uint64_t)batch * len_a, sizeof(uint64_t), &ba) ||
        poly_mul_u64_ovf((uint64_t)batch * len_b, sizeof(uint64_t), &bb) ||
        poly_mul_u64_ovf((uint64_t)batch * lg, sizeof(uint64_t), &bg) ||
        ba > BM_POLY_MAX_BYTES || bb > BM_POLY_MAX_BYTES ||
        bg > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (poly_ranges_overlap(g_out, (size_t)bg, a, (size_t)ba) ||
        poly_ranges_overlap(g_out, (size_t)bg, b, (size_t)bb)) {
        return BM_ERR_ARG;
    }
    if (u_out != NULL &&
        (poly_ranges_overlap(u_out, (size_t)bb, a, (size_t)ba) ||
         poly_ranges_overlap(u_out, (size_t)bb, b, (size_t)bb) ||
         poly_ranges_overlap(u_out, (size_t)bb, g_out, (size_t)bg))) {
        return BM_ERR_ARG;
    }
    if (v_out != NULL &&
        (poly_ranges_overlap(v_out, (size_t)ba, a, (size_t)ba) ||
         poly_ranges_overlap(v_out, (size_t)ba, b, (size_t)bb) ||
         poly_ranges_overlap(v_out, (size_t)ba, g_out, (size_t)bg) ||
         (u_out != NULL &&
          poly_ranges_overlap(v_out, (size_t)ba, u_out, (size_t)bb)))) {
        return BM_ERR_ARG;
    }
    const uint32_t th = bm_poly_resolve_threads(params);
    bm_status st = bm_poly_cpu_gcd_range(pctx, a, len_a, b, len_b, g_out,
                                         u_out, v_out, 0u, batch, th);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->steps = lg;
        info->extra = lg;
        info->bytes_in = ba + bb;
        info->bytes_out = bg + (u_out ? bb : 0ull) + (v_out ? ba : 0ull);
    }
    return st;
}

bm_status bm_cpu_poly_roots_f32(const float *coeffs, uint32_t deg,
                                uint32_t batch, float *roots_out,
                                const bm_poly_params *params,
                                bm_poly_info *info)
{
    if (coeffs == NULL || roots_out == NULL || deg == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_poly_params_check(params, BM_POLY_FLAG_REAL_COEFFS, 1);
    if (pst != BM_OK) return pst;
    if (deg > BM_POLY_MAX_ROOTS_DEG || batch > BM_POLY_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    const uint32_t flags = params != NULL ? params->flags : 0u;
    const uint32_t stride_in = (flags & BM_POLY_FLAG_REAL_COEFFS) != 0u
                                   ? (deg + 1u)
                                   : (2u * (deg + 1u));
    const uint32_t stride_out = 2u * deg;
    uint64_t bi = 0ull, bo = 0ull;
    if (poly_mul_u64_ovf((uint64_t)batch * stride_in, sizeof(float), &bi) ||
        poly_mul_u64_ovf((uint64_t)batch * stride_out, sizeof(float), &bo) ||
        bi > BM_POLY_MAX_BYTES || bo > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (poly_ranges_overlap(roots_out, (size_t)bo, coeffs, (size_t)bi)) {
        return BM_ERR_ARG;
    }
    const uint32_t th = bm_poly_resolve_threads(params);
    const uint32_t max_it = params != NULL ? params->max_iters : 0u;
    const float tol = params != NULL ? params->tol : 0.0f;
    uint32_t steps = 0u;
    double max_err = 0.0;
    bm_status st = bm_poly_cpu_roots_range(coeffs, deg, roots_out, 0u, batch,
                                           flags, max_it, tol, th, &steps,
                                           &max_err);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->steps = steps;
        info->extra = deg;
        info->max_err = max_err;
        info->bytes_in = bi;
        info->bytes_out = bo;
    }
    return st;
}
