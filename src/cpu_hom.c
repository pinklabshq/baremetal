// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/hom.h>

#include "sme_pool.h"

#define HOM_HIDDEN __attribute__((visibility("hidden")))
#define HOM_NOINLINE __attribute__((noinline))

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

// ---------------------------------------------------------------------------
// Internal Precomputed Context Structure (Shared with src/gpu_hom.m)
// ---------------------------------------------------------------------------

typedef struct hom_bconv_plan {
    uint32_t src_count;
    uint32_t dst_count;
    uint64_t src_q[BM_HOM_MAX_Q_LIMBS];
    uint64_t src_mu[BM_HOM_MAX_Q_LIMBS];
    uint32_t src_sm1[BM_HOM_MAX_Q_LIMBS];
    uint32_t src_shhi[BM_HOM_MAX_Q_LIMBS];
    uint64_t src_frac[BM_HOM_MAX_Q_LIMBS];
    uint32_t src_lz[BM_HOM_MAX_Q_LIMBS];
    uint64_t qhat_inv[BM_HOM_MAX_Q_LIMBS];
    uint64_t qhat_inv_sh[BM_HOM_MAX_Q_LIMBS];
    uint64_t dst_p[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t dst_mu[BM_HOM_MAX_TOTAL_LIMBS];
    uint32_t dst_sm1[BM_HOM_MAX_TOTAL_LIMBS];
    uint32_t dst_shhi[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t dst_r64[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t dst_r64_sh[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t q_prod_mod_dst[BM_HOM_MAX_TOTAL_LIMBS];
    // m_mat[j * dst_count + k] = (Q_src / src_q[j]) mod dst_p[k]
    uint64_t m_mat[BM_HOM_MAX_Q_LIMBS * BM_HOM_MAX_TOTAL_LIMBS];
    // Garner inverse table: g_inv[i * src_count + j] = src_q[i]^-1 mod src_q[j] (i < j)
    uint64_t g_inv[BM_HOM_MAX_Q_LIMBS * BM_HOM_MAX_Q_LIMBS];
} hom_bconv_plan;

struct bm_hom_context {
    uint64_t ctx_id;
    uint32_t ring_dim;
    uint32_t lg_n;
    uint32_t q_count;
    uint32_t p_count;
    uint32_t total_limbs;
    uint32_t dnum;
    uint32_t digit_size;
    double default_scale;

    uint64_t primes[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t mu[BM_HOM_MAX_TOTAL_LIMBS];
    uint32_t s_m1[BM_HOM_MAX_TOTAL_LIMBS];
    uint32_t sh_hi[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t r64[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t r64_sh[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t frac63[BM_HOM_MAX_TOTAL_LIMBS];
    uint32_t q_lz[BM_HOM_MAX_TOTAL_LIMBS];

    uint64_t psi[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t psi_inv[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t n_inv[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t n_inv_sh[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t n_inv_psi[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t n_inv_psi_sh[BM_HOM_MAX_TOTAL_LIMBS];

    // Flat aligned twiddle storage: each array has total_limbs * ring_dim words
    uint64_t *tw_fwd;
    uint64_t *tw_fwd_sh;
    uint64_t *tw_inv;
    uint64_t *tw_inv_sh;

    // Rescale inverses: inv_q[top * q_count + j] = q_top^-1 mod q_j (j < top)
    uint64_t rescale_inv[BM_HOM_MAX_Q_LIMBS * BM_HOM_MAX_Q_LIMBS];
    uint64_t rescale_inv_sh[BM_HOM_MAX_Q_LIMBS * BM_HOM_MAX_Q_LIMBS];

    // P mod q_j and P^-1 mod q_j for hybrid key-switching (when p_count > 0)
    uint64_t p_mod_q[BM_HOM_MAX_Q_LIMBS];
    uint64_t p_inv_q[BM_HOM_MAX_Q_LIMBS];
    uint64_t p_inv_q_sh[BM_HOM_MAX_Q_LIMBS];

    // Cached ModDown plan (P -> Q_full)
    hom_bconv_plan moddown_plan;

    // CKKS canonical embedding tables (S = ring_dim / 2)
    uint32_t *rot_q;    // S entries: ((5^j mod 2N) - 1) / 4
    double *twist_re;   // S entries: cos(pi * k / N)
    double *twist_im;   // S entries: sin(pi * k / N)
    double *fft_re;     // S entries: bit-reversed stage twiddles (cos)
    double *fft_im;     // S entries: bit-reversed stage twiddles (sin)
};

// ---------------------------------------------------------------------------
// Core Detection, Overflow, Alignment, and Exact 64-Bit Modular Arithmetic
// ---------------------------------------------------------------------------

static pthread_once_t g_hom_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_hom_pcores = 2u;

static void hom_detect_pcores(void)
{
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        g_hom_pcores = 2u;
        return;
    }
    uint32_t c = (uint32_t)raw;
    if (c > BM_HOM_MAX_THREADS) c = BM_HOM_MAX_THREADS;
    g_hom_pcores = c;
}

static uint32_t hom_pcores(void)
{
    pthread_once(&g_hom_pcores_once, hom_detect_pcores);
    return g_hom_pcores;
}

HOM_HIDDEN uint32_t bm_hom_resolve_threads(const bm_hom_params *params)
{
    const uint32_t pc = hom_pcores();
    const uint32_t t = (params != NULL) ? params->threads : 0u;
    if (t == 0u) return pc;
    return t < pc ? t : pc;
}

static inline int hom_mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int hom_ranges_overlap(const void *a, size_t a_bytes,
                                     const void *b, size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) return 0;
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

static void *hom_alloc_aligned(size_t bytes)
{
    const size_t need = bytes > 128u ? bytes : 128u;
    void *p = NULL;
    if (posix_memalign(&p, 128u, need) != 0) return NULL;
    return p;
}

static inline int hom_is_pow2_n(uint32_t n)
{
    return n >= BM_HOM_MIN_N && n <= BM_HOM_MAX_N && (n & (n - 1u)) == 0u;
}

static inline uint32_t hom_log2_u32(uint32_t x)
{
    uint32_t k = 0u;
    while ((1u << k) < x) k++;
    return k;
}

static inline uint32_t hom_bitrev_u32(uint32_t x, uint32_t bits)
{
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < bits; i++) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

static inline uint64_t hom_mulhi_u64(uint64_t a, uint64_t b)
{
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) >> 64);
}

static inline uint64_t hom_shoup_const(uint64_t w, uint64_t q)
{
    return (uint64_t)((((__uint128_t)w) << 64) / (__uint128_t)q);
}

static inline uint64_t hom_add_mod(uint64_t a, uint64_t b, uint64_t q)
{
    uint64_t s = a + b;
    return s >= q ? (s - q) : s;
}

static inline uint64_t hom_sub_mod(uint64_t a, uint64_t b, uint64_t q)
{
    return a >= b ? (a - b) : (a + q - b);
}

static inline uint64_t hom_mul_shoup_lazy(uint64_t x, uint64_t w, uint64_t ws,
                                          uint64_t q)
{
    const uint64_t t = hom_mulhi_u64(x, ws);
    return x * w - t * q;
}

static inline uint64_t hom_mul_shoup(uint64_t x, uint64_t w, uint64_t ws,
                                     uint64_t q)
{
    uint64_t r = hom_mul_shoup_lazy(x, w, ws, q);
    return r >= q ? (r - q) : r;
}

static inline uint64_t hom_mod_u64_barrett(uint64_t x, uint64_t q, uint64_t mu,
                                           uint32_t s_m1)
{
    const uint64_t quo = hom_mulhi_u64(x, mu) >> s_m1;
    uint64_t r = x - quo * q;
    return r >= q ? (r - q) : r;
}

static inline uint64_t hom_mul_mod_barrett(uint64_t a, uint64_t b, uint64_t q,
                                           uint64_t mu, uint32_t s_m1,
                                           uint32_t sh_hi)
{
    const __uint128_t prod = (__uint128_t)a * (__uint128_t)b;
    const uint64_t pl = (uint64_t)prod;
    const uint64_t ph = (uint64_t)(prod >> 64);
    const uint64_t t = (ph << sh_hi) | (pl >> s_m1);
    const uint64_t quo = hom_mulhi_u64(t, mu);
    uint64_t r = pl - quo * q;
    if (r >= q) r -= q;
    if (r >= q) r -= q;
    return r;
}

static inline uint64_t hom_mul_mod_u128(uint64_t a, uint64_t b, uint64_t q)
{
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)q);
}

static uint64_t hom_pow_mod_u64(uint64_t base, uint64_t exp, uint64_t q)
{
    uint64_t r = 1ull % q;
    uint64_t b = base % q;
    while (exp > 0ull) {
        if ((exp & 1ull) != 0ull) r = hom_mul_mod_u128(r, b, q);
        b = hom_mul_mod_u128(b, b, q);
        exp >>= 1;
    }
    return r;
}

static uint64_t hom_inv_mod_u64(uint64_t a, uint64_t q)
{
    return hom_pow_mod_u64(a % q, q - 2ull, q);
}

// Exact deterministic 64-bit Miller-Rabin primality test (7 Sinclair bases).
static int hom_is_prime_u64(uint64_t n)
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
        uint64_t x = hom_pow_mod_u64(a, d, n);
        if (x == 1ull || x == n - 1ull) continue;
        int comp = 1;
        for (uint32_t r = 1u; r < s; r++) {
            x = hom_mul_mod_u128(x, x, n);
            if (x == n - 1ull) {
                comp = 0;
                break;
            }
        }
        if (comp) return 0;
    }
    return 1;
}

// Finds a primitive 2N-th root of unity psi mod q (psi^N == q - 1 mod q).
static uint64_t hom_find_psi(uint64_t q, uint32_t n)
{
    const uint64_t two_n = (uint64_t)n << 1;
    const uint64_t exp = (q - 1ull) / two_n;
    for (uint64_t g = 2ull; g < q; g++) {
        const uint64_t cand = hom_pow_mod_u64(g, exp, q);
        if (cand == 1ull) continue;
        if (hom_pow_mod_u64(cand, (uint64_t)n, q) == q - 1ull) {
            return cand;
        }
    }
    return 0ull;
}

static void hom_fill_prime_meta(bm_hom_context *ctx, uint32_t idx, uint64_t q)
{
    ctx->primes[idx] = q;
    const uint32_t lz = (uint32_t)__builtin_clzll(q);
    const uint32_t bits = 64u - lz;
    ctx->q_lz[idx] = lz;
    ctx->s_m1[idx] = bits - 1u;
    ctx->sh_hi[idx] = 65u - bits;
    // mu = floor(2^(bits + 63) / q)
    const __uint128_t num = ((__uint128_t)1u) << (bits + 63u);
    ctx->mu[idx] = (uint64_t)(num / (__uint128_t)q);
    const uint64_t r64 =
        (uint64_t)((((__uint128_t)1u) << 64) % (__uint128_t)q);
    ctx->r64[idx] = r64;
    ctx->r64_sh[idx] = hom_shoup_const(r64, q);
    // frac63 = floor(2^127 / (q << lz))
    const uint64_t q_norm = q << lz;
    ctx->frac63[idx] =
        (uint64_t)((((__uint128_t)1u) << 127) / (__uint128_t)q_norm);
}

static void hom_init_bconv_plan(const bm_hom_context *hom, uint32_t src_start,
                                uint32_t src_count, uint32_t dst_start,
                                uint32_t dst_count, hom_bconv_plan *P)
{
    memset(P, 0, sizeof *P);
    P->src_count = src_count;
    P->dst_count = dst_count;
    for (uint32_t j = 0u; j < src_count; j++) {
        const uint32_t si = src_start + j;
        P->src_q[j] = hom->primes[si];
        P->src_mu[j] = hom->mu[si];
        P->src_sm1[j] = hom->s_m1[si];
        P->src_shhi[j] = hom->sh_hi[si];
        P->src_frac[j] = hom->frac63[si];
        P->src_lz[j] = hom->q_lz[si];
    }
    for (uint32_t k = 0u; k < dst_count; k++) {
        const uint32_t di = dst_start + k;
        P->dst_p[k] = hom->primes[di];
        P->dst_mu[k] = hom->mu[di];
        P->dst_sm1[k] = hom->s_m1[di];
        P->dst_shhi[k] = hom->sh_hi[di];
        P->dst_r64[k] = hom->r64[di];
        P->dst_r64_sh[k] = hom->r64_sh[di];
    }
    // qhat_inv[j] = (Q_src / q_j)^-1 mod q_j
    for (uint32_t j = 0u; j < src_count; j++) {
        const uint64_t qj = P->src_q[j];
        uint64_t prod = 1ull;
        for (uint32_t i = 0u; i < src_count; i++) {
            if (i == j) continue;
            prod = hom_mul_mod_u128(prod, P->src_q[i] % qj, qj);
        }
        const uint64_t inv = hom_inv_mod_u64(prod, qj);
        P->qhat_inv[j] = inv;
        P->qhat_inv_sh[j] = hom_shoup_const(inv, qj);
    }
    // m_mat[j * dst_count + k] = (Q_src / q_j) mod p_k, Q_src mod p_k
    for (uint32_t k = 0u; k < dst_count; k++) {
        const uint64_t pk = P->dst_p[k];
        uint64_t q_all = 1ull;
        for (uint32_t i = 0u; i < src_count; i++) {
            q_all = hom_mul_mod_u128(q_all, P->src_q[i] % pk, pk);
        }
        P->q_prod_mod_dst[k] = q_all;
        for (uint32_t j = 0u; j < src_count; j++) {
            uint64_t qh = 1ull;
            for (uint32_t i = 0u; i < src_count; i++) {
                if (i == j) continue;
                qh = hom_mul_mod_u128(qh, P->src_q[i] % pk, pk);
            }
            P->m_mat[j * dst_count + k] = qh;
        }
    }
    // Garner pairwise inverses: src_q[i]^-1 mod src_q[j] for i < j
    for (uint32_t i = 0u; i < src_count; i++) {
        for (uint32_t j = i + 1u; j < src_count; j++) {
            P->g_inv[i * src_count + j] =
                hom_inv_mod_u64(P->src_q[i] % P->src_q[j], P->src_q[j]);
        }
    }
}

// Same as hom_init_bconv_plan but with explicit index lists (used for digit ModUp
// onto non-digit Q limbs union P limbs).
HOM_HIDDEN void bm_hom_init_bconv_indexed(const bm_hom_context *hom,
                                          const uint32_t *src_idx,
                                          uint32_t src_count,
                                          const uint32_t *dst_idx,
                                          uint32_t dst_count,
                                          hom_bconv_plan *P)
{
    memset(P, 0, sizeof *P);
    P->src_count = src_count;
    P->dst_count = dst_count;
    for (uint32_t j = 0u; j < src_count; j++) {
        const uint32_t si = src_idx[j];
        P->src_q[j] = hom->primes[si];
        P->src_mu[j] = hom->mu[si];
        P->src_sm1[j] = hom->s_m1[si];
        P->src_shhi[j] = hom->sh_hi[si];
        P->src_frac[j] = hom->frac63[si];
        P->src_lz[j] = hom->q_lz[si];
    }
    for (uint32_t k = 0u; k < dst_count; k++) {
        const uint32_t di = dst_idx[k];
        P->dst_p[k] = hom->primes[di];
        P->dst_mu[k] = hom->mu[di];
        P->dst_sm1[k] = hom->s_m1[di];
        P->dst_shhi[k] = hom->sh_hi[di];
        P->dst_r64[k] = hom->r64[di];
        P->dst_r64_sh[k] = hom->r64_sh[di];
    }
    for (uint32_t j = 0u; j < src_count; j++) {
        const uint64_t qj = P->src_q[j];
        uint64_t prod = 1ull;
        for (uint32_t i = 0u; i < src_count; i++) {
            if (i == j) continue;
            prod = hom_mul_mod_u128(prod, P->src_q[i] % qj, qj);
        }
        const uint64_t inv = hom_inv_mod_u64(prod, qj);
        P->qhat_inv[j] = inv;
        P->qhat_inv_sh[j] = hom_shoup_const(inv, qj);
    }
    for (uint32_t k = 0u; k < dst_count; k++) {
        const uint64_t pk = P->dst_p[k];
        uint64_t q_all = 1ull;
        for (uint32_t i = 0u; i < src_count; i++) {
            q_all = hom_mul_mod_u128(q_all, P->src_q[i] % pk, pk);
        }
        P->q_prod_mod_dst[k] = q_all;
        for (uint32_t j = 0u; j < src_count; j++) {
            uint64_t qh = 1ull;
            for (uint32_t i = 0u; i < src_count; i++) {
                if (i == j) continue;
                qh = hom_mul_mod_u128(qh, P->src_q[i] % pk, pk);
            }
            P->m_mat[j * dst_count + k] = qh;
        }
    }
    for (uint32_t i = 0u; i < src_count; i++) {
        for (uint32_t j = i + 1u; j < src_count; j++) {
            P->g_inv[i * src_count + j] =
                hom_inv_mod_u64(P->src_q[i] % P->src_q[j], P->src_q[j]);
        }
    }
}

// ---------------------------------------------------------------------------
// Public Prime Generator, Context Creation, and Pure Helpers
// ---------------------------------------------------------------------------

bm_status bm_hom_generate_primes(uint32_t ring_dim, uint32_t count,
                                 uint32_t bit_width, const uint64_t *avoid,
                                 uint32_t avoid_count, uint64_t *primes_out)
{
    if (primes_out == NULL || count == 0u ||
        (avoid_count > 0u && avoid == NULL)) {
        return BM_ERR_ARG;
    }
    if (!hom_is_pow2_n(ring_dim) || bit_width < 20u || bit_width > 60u ||
        count > BM_HOM_MAX_TOTAL_LIMBS) {
        return BM_ERR_RANGE;
    }
    const uint64_t step = (uint64_t)ring_dim << 1;
    const uint64_t lo = ((uint64_t)1ull << (bit_width - 1u)) + 1ull;
    const uint64_t hi = (uint64_t)1ull << bit_width;
    if (lo <= step || lo >= hi) return BM_ERR_RANGE;
    uint64_t cand = lo + ((step - ((lo - 1ull) % step)) % step);
    uint32_t found = 0u;
    while (found < count && cand < hi) {
        int skip = 0;
        for (uint32_t i = 0u; i < avoid_count; i++) {
            if (avoid[i] == cand) {
                skip = 1;
                break;
            }
        }
        if (!skip && hom_is_prime_u64(cand)) {
            primes_out[found++] = cand;
        }
        if (cand > hi - step) break;
        cand += step;
    }
    return found == count ? BM_OK : BM_ERR_RANGE;
}

static void hom_set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

bm_status bm_hom_context_create(const bm_hom_context_desc *desc,
                                bm_hom_context **out, char *message,
                                size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (desc == NULL || out == NULL) {
        hom_set_msg(message, message_size, "null descriptor or output pointer");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (!hom_is_pow2_n(desc->ring_dim)) {
        hom_set_msg(message, message_size, "ring_dim must be power of 2 in [64, 65536]");
        return BM_ERR_RANGE;
    }
    if (desc->q_count == 0u || desc->q_count > BM_HOM_MAX_Q_LIMBS ||
        desc->p_count > BM_HOM_MAX_P_LIMBS) {
        hom_set_msg(message, message_size, "q_count must be in [1,32], p_count in [0,32]");
        return BM_ERR_RANGE;
    }
    if (desc->q_primes == NULL ||
        (desc->p_count > 0u && desc->p_primes == NULL)) {
        hom_set_msg(message, message_size, "null prime array");
        return BM_ERR_ARG;
    }
    if (desc->dnum > desc->q_count) {
        hom_set_msg(message, message_size, "dnum exceeds q_count");
        return BM_ERR_RANGE;
    }
    if (desc->default_scale != 0.0 &&
        (!isfinite(desc->default_scale) || desc->default_scale <= 0.0)) {
        hom_set_msg(message, message_size, "default_scale must be finite and positive");
        return isfinite(desc->default_scale) ? BM_ERR_RANGE : BM_ERR_NONFINITE;
    }

    const uint32_t n = desc->ring_dim;
    const uint32_t L = desc->q_count;
    const uint32_t K = desc->p_count;
    const uint32_t M = L + K;
    const uint64_t two_n = (uint64_t)n << 1;

    uint64_t all_p[BM_HOM_MAX_TOTAL_LIMBS];
    for (uint32_t i = 0u; i < L; i++) all_p[i] = desc->q_primes[i];
    for (uint32_t i = 0u; i < K; i++) all_p[L + i] = desc->p_primes[i];

    for (uint32_t i = 0u; i < M; i++) {
        const uint64_t q = all_p[i];
        if (q <= two_n || q >= BM_HOM_PRIME_MAX || ((q - 1ull) % two_n) != 0ull ||
            !hom_is_prime_u64(q)) {
            hom_set_msg(message, message_size,
                        "every prime must satisfy q < 2^60 and q == 1 mod 2N");
            return BM_ERR_RANGE;
        }
        for (uint32_t j = 0u; j < i; j++) {
            if (all_p[j] == q) {
                hom_set_msg(message, message_size,
                            "Q and P primes must all be pairwise distinct");
                return BM_ERR_RANGE;
            }
        }
    }

    static _Atomic uint64_t g_hom_ctx_seq = 0ull;
    bm_hom_context *ctx = (bm_hom_context *)calloc(1u, sizeof(bm_hom_context));
    if (ctx == NULL) return BM_ERR_MEMORY;
    ctx->ctx_id =
        atomic_fetch_add_explicit(&g_hom_ctx_seq, 1ull, memory_order_relaxed) +
        1ull;
    ctx->ring_dim = n;
    ctx->lg_n = hom_log2_u32(n);
    ctx->q_count = L;
    ctx->p_count = K;
    ctx->total_limbs = M;

    uint32_t req_dnum = desc->dnum;
    if (req_dnum == 0u) {
        if (K > 0u) {
            req_dnum = (L + K - 1u) / K;
        } else {
            req_dnum = 1u;
        }
    }
    ctx->digit_size = (L + req_dnum - 1u) / req_dnum;
    ctx->dnum = (L + ctx->digit_size - 1u) / ctx->digit_size;
    if (desc->default_scale > 0.0) {
        ctx->default_scale = desc->default_scale;
    } else if (L >= 2u) {
        ctx->default_scale = (double)all_p[L - 1u];
    } else {
        ctx->default_scale = (double)(1ull << 45);
    }

    const size_t tw_words = (size_t)M * (size_t)n;
    const uint32_t S = n >> 1;
    ctx->tw_fwd = (uint64_t *)hom_alloc_aligned(tw_words * sizeof(uint64_t));
    ctx->tw_fwd_sh = (uint64_t *)hom_alloc_aligned(tw_words * sizeof(uint64_t));
    ctx->tw_inv = (uint64_t *)hom_alloc_aligned(tw_words * sizeof(uint64_t));
    ctx->tw_inv_sh = (uint64_t *)hom_alloc_aligned(tw_words * sizeof(uint64_t));
    ctx->rot_q = (uint32_t *)hom_alloc_aligned((size_t)S * sizeof(uint32_t));
    ctx->twist_re = (double *)hom_alloc_aligned((size_t)S * sizeof(double));
    ctx->twist_im = (double *)hom_alloc_aligned((size_t)S * sizeof(double));
    ctx->fft_re = (double *)hom_alloc_aligned((size_t)S * sizeof(double));
    ctx->fft_im = (double *)hom_alloc_aligned((size_t)S * sizeof(double));
    if (!ctx->tw_fwd || !ctx->tw_fwd_sh || !ctx->tw_inv || !ctx->tw_inv_sh ||
        !ctx->rot_q || !ctx->twist_re || !ctx->twist_im || !ctx->fft_re ||
        !ctx->fft_im) {
        bm_hom_context_free(ctx);
        return BM_ERR_MEMORY;
    }

    for (uint32_t m = 0u; m < M; m++) {
        const uint64_t q = all_p[m];
        hom_fill_prime_meta(ctx, m, q);
        const uint64_t psi = hom_find_psi(q, n);
        if (psi == 0ull) {
            bm_hom_context_free(ctx);
            hom_set_msg(message, message_size, "failed to find 2N-th root of unity");
            return BM_ERR_RANGE;
        }
        const uint64_t psi_inv = hom_inv_mod_u64(psi, q);
        const uint64_t n_inv = hom_inv_mod_u64((uint64_t)n, q);
        const uint64_t psi_inv_half = hom_pow_mod_u64(psi_inv, (uint64_t)S, q);
        const uint64_t n_inv_psi = hom_mul_mod_u128(n_inv, psi_inv_half, q);

        ctx->psi[m] = psi;
        ctx->psi_inv[m] = psi_inv;
        ctx->n_inv[m] = n_inv;
        ctx->n_inv_sh[m] = hom_shoup_const(n_inv, q);
        ctx->n_inv_psi[m] = n_inv_psi;
        ctx->n_inv_psi_sh[m] = hom_shoup_const(n_inv_psi, q);

        uint64_t *tf = ctx->tw_fwd + (size_t)m * n;
        uint64_t *tfs = ctx->tw_fwd_sh + (size_t)m * n;
        uint64_t *ti = ctx->tw_inv + (size_t)m * n;
        uint64_t *tis = ctx->tw_inv_sh + (size_t)m * n;

        tf[0] = 1ull;
        tfs[0] = hom_shoup_const(1ull, q);
        ti[0] = 1ull;
        tis[0] = hom_shoup_const(1ull, q);
        // Precompute psi^e and psi^{-e} for e in [0, n)
        uint64_t p_pow = 1ull;
        uint64_t pi_pow = 1ull;
        // Map bit-reversed index idx = bitrev(e) -> psi^e
        for (uint32_t e = 0u; e < n; e++) {
            const uint32_t br = hom_bitrev_u32(e, ctx->lg_n);
            tf[br] = p_pow;
            tfs[br] = hom_shoup_const(p_pow, q);
            ti[br] = pi_pow;
            tis[br] = hom_shoup_const(pi_pow, q);
            p_pow = hom_mul_mod_u128(p_pow, psi, q);
            pi_pow = hom_mul_mod_u128(pi_pow, psi_inv, q);
        }
    }

    // Rescale inverses: q_top^-1 mod q_j for j < top
    for (uint32_t top = 1u; top < L; top++) {
        const uint64_t qtop = ctx->primes[top];
        for (uint32_t j = 0u; j < top; j++) {
            const uint64_t qj = ctx->primes[j];
            const uint64_t inv = hom_inv_mod_u64(qtop % qj, qj);
            ctx->rescale_inv[top * L + j] = inv;
            ctx->rescale_inv_sh[top * L + j] = hom_shoup_const(inv, qj);
        }
    }

    // P mod q_j and P^-1 mod q_j + cached ModDown plan (P -> Q)
    if (K > 0u) {
        for (uint32_t j = 0u; j < L; j++) {
            const uint64_t qj = ctx->primes[j];
            uint64_t pm = 1ull;
            for (uint32_t k = 0u; k < K; k++) {
                pm = hom_mul_mod_u128(pm, ctx->primes[L + k] % qj, qj);
            }
            ctx->p_mod_q[j] = pm;
            const uint64_t pinv = hom_inv_mod_u64(pm, qj);
            ctx->p_inv_q[j] = pinv;
            ctx->p_inv_q_sh[j] = hom_shoup_const(pinv, qj);
        }
        hom_init_bconv_plan(ctx, L, K, 0u, L, &ctx->moddown_plan);
    }

    // CKKS canonical embedding tables (S = N/2)
    uint32_t p5 = 1u;
    const uint32_t mask2n = (n << 1) - 1u;
    for (uint32_t j = 0u; j < S; j++) {
        ctx->rot_q[j] = (p5 - 1u) >> 2;
        p5 = (p5 * 5u) & mask2n;
    }
    for (uint32_t k = 0u; k < S; k++) {
        const double ang = M_PI * (double)k / (double)n;
        ctx->twist_re[k] = cos(ang);
        ctx->twist_im[k] = sin(ang);
    }
    // Standard radix-2 FFT twiddles: stage len = 2..S, offset h = len/2
    ctx->fft_re[0] = 1.0;
    ctx->fft_im[0] = 0.0;
    for (uint32_t len = 2u; len <= S; len <<= 1) {
        const uint32_t h = len >> 1;
        for (uint32_t j = 0u; j < h; j++) {
            const double ang = 2.0 * M_PI * (double)j / (double)len;
            ctx->fft_re[h + j] = cos(ang);
            ctx->fft_im[h + j] = sin(ang);
        }
    }

    *out = ctx;
    return BM_OK;
}

void bm_hom_context_free(bm_hom_context *hom)
{
    if (hom == NULL) return;
    free(hom->tw_fwd);
    free(hom->tw_fwd_sh);
    free(hom->tw_inv);
    free(hom->tw_inv_sh);
    free(hom->rot_q);
    free(hom->twist_re);
    free(hom->twist_im);
    free(hom->fft_re);
    free(hom->fft_im);
    free(hom);
}

uint32_t bm_hom_context_ring_dim(const bm_hom_context *hom)
{
    return hom != NULL ? hom->ring_dim : 0u;
}
uint32_t bm_hom_context_q_count(const bm_hom_context *hom)
{
    return hom != NULL ? hom->q_count : 0u;
}
uint32_t bm_hom_context_p_count(const bm_hom_context *hom)
{
    return hom != NULL ? hom->p_count : 0u;
}
uint32_t bm_hom_context_dnum(const bm_hom_context *hom)
{
    return hom != NULL ? hom->dnum : 0u;
}
uint32_t bm_hom_context_digit_size(const bm_hom_context *hom)
{
    return hom != NULL ? hom->digit_size : 0u;
}
uint64_t bm_hom_context_prime(const bm_hom_context *hom, uint32_t index)
{
    if (hom == NULL || index >= hom->total_limbs) return 0ull;
    return hom->primes[index];
}
double bm_hom_context_default_scale(const bm_hom_context *hom)
{
    return hom != NULL ? hom->default_scale : 0.0;
}

bm_status bm_hom_params_check(const bm_hom_params *params,
                              uint32_t allowed_flags)
{
    if (params == NULL) return BM_OK;
    if (params->threads > BM_HOM_MAX_THREADS) return BM_ERR_RANGE;
    if ((params->flags & ~allowed_flags) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

uint32_t bm_hom_galois_elt_for_step(uint32_t ring_dim, int32_t step)
{
    if (!hom_is_pow2_n(ring_dim)) return 0u;
    const uint32_t slots = ring_dim >> 1;
    const uint32_t mask2n = (ring_dim << 1) - 1u;
    int64_t r = (int64_t)step % (int64_t)slots;
    if (r < 0) r += (int64_t)slots;
    uint32_t g = 1u;
    uint32_t b = 5u;
    uint32_t e = (uint32_t)r;
    while (e > 0u) {
        if ((e & 1u) != 0u) g = (uint32_t)(((uint64_t)g * b) & mask2n);
        b = (uint32_t)(((uint64_t)b * b) & mask2n);
        e >>= 1;
    }
    return g;
}

// Hidden accessors for src/gpu_hom.m
HOM_HIDDEN uint64_t bm_hom_ctx_id(const bm_hom_context *h) { return h->ctx_id; }
HOM_HIDDEN uint32_t bm_hom_ctx_lg_n(const bm_hom_context *h) { return h->lg_n; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_primes(const bm_hom_context *h) { return h->primes; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_mu(const bm_hom_context *h) { return h->mu; }
HOM_HIDDEN const uint32_t *bm_hom_ctx_sm1(const bm_hom_context *h) { return h->s_m1; }
HOM_HIDDEN const uint32_t *bm_hom_ctx_shhi(const bm_hom_context *h) { return h->sh_hi; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_r64(const bm_hom_context *h) { return h->r64; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_r64sh(const bm_hom_context *h) { return h->r64_sh; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_frac63(const bm_hom_context *h) { return h->frac63; }
HOM_HIDDEN const uint32_t *bm_hom_ctx_qlz(const bm_hom_context *h) { return h->q_lz; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_ninv(const bm_hom_context *h) { return h->n_inv; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_ninvsh(const bm_hom_context *h) { return h->n_inv_sh; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_ninvpsi(const bm_hom_context *h) { return h->n_inv_psi; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_ninvpsish(const bm_hom_context *h) { return h->n_inv_psi_sh; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_tw_fwd(const bm_hom_context *h) { return h->tw_fwd; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_tw_fwd_sh(const bm_hom_context *h) { return h->tw_fwd_sh; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_tw_inv(const bm_hom_context *h) { return h->tw_inv; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_tw_inv_sh(const bm_hom_context *h) { return h->tw_inv_sh; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_rescale_inv(const bm_hom_context *h) { return h->rescale_inv; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_rescale_inv_sh(const bm_hom_context *h) { return h->rescale_inv_sh; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_p_inv_q(const bm_hom_context *h) { return h->p_inv_q; }
HOM_HIDDEN const uint64_t *bm_hom_ctx_p_inv_q_sh(const bm_hom_context *h) { return h->p_inv_q_sh; }
HOM_HIDDEN const uint32_t *bm_hom_ctx_rot_q(const bm_hom_context *h) { return h->rot_q; }
HOM_HIDDEN const double *bm_hom_ctx_twist_re(const bm_hom_context *h) { return h->twist_re; }
HOM_HIDDEN const double *bm_hom_ctx_twist_im(const bm_hom_context *h) { return h->twist_im; }
HOM_HIDDEN const double *bm_hom_ctx_fft_re(const bm_hom_context *h) { return h->fft_re; }
HOM_HIDDEN const double *bm_hom_ctx_fft_im(const bm_hom_context *h) { return h->fft_im; }

// Exact RNS encoding of a scaled finite double value val = c * S into mod q_j
// without 64-bit integer overflow (works cleanly up to |val| < 2^120).
HOM_HIDDEN void bm_hom_encode_f64_rns(double val, const uint64_t *primes,
                                      uint32_t count, uint64_t *rns_out)
{
    if (val == 0.0 || !isfinite(val)) {
        for (uint32_t j = 0u; j < count; j++) rns_out[j] = 0ull;
        return;
    }
    const int neg = val < 0.0;
    const double av = fabs(val);
    if (av < 4503599627370496.0) { // < 2^52 -> exact llround
        const uint64_t mag = (uint64_t)llround(av);
        for (uint32_t j = 0u; j < count; j++) {
            const uint64_t q = primes[j];
            const uint64_t r = mag % q;
            rns_out[j] = (neg && r != 0ull) ? (q - r) : r;
        }
        return;
    }
    int exp2 = 0;
    const double m = frexp(av, &exp2); // m in [0.5, 1.0), av = m * 2^exp2
    const uint64_t mant = (uint64_t)llround(ldexp(m, 53)); // exact integer
    const uint32_t sh = (uint32_t)(exp2 - 53);
    for (uint32_t j = 0u; j < count; j++) {
        const uint64_t q = primes[j];
        const uint64_t p2 = hom_pow_mod_u64(2ull, (uint64_t)sh, q);
        const uint64_t r = hom_mul_mod_u128(mant % q, p2, q);
        rns_out[j] = (neg && r != 0ull) ? (q - r) : r;
    }
}

// ---------------------------------------------------------------------------
// Paterson-Stockmeyer Chebyshev Depth & Scale Schedule
// ---------------------------------------------------------------------------
// Uniform K = 4 baby-step decomposition for degree D in [0, 31]:
//   D == 0: depth 0 (constant)
//   D == 1: depth 1 (scalar mul + add + rescale)
//   D in [2, 3]:  depth 3 (T2 @ -1, T3 @ -2, leaf combine+rescale @ -3)
//   D in [4, 7]:  depth 4 (leaves @ -3, T4 combine+rescale @ -4)
//   D in [8, 15]: depth 5 (leaves @ -3, T4 @ -4, T8 @ -5)
//   D in [16, 31]: depth 6 (leaves @ -3, T4 @ -4, T8 @ -5, T16 @ -6)

uint32_t bm_hom_eval_poly_depth(uint32_t degree)
{
    if (degree > BM_HOM_MAX_POLY_DEG) return 0u;
    if (degree == 0u) return 0u;
    if (degree == 1u) return 1u;
    if (degree <= 3u) return 3u;
    if (degree <= 7u) return 4u;
    if (degree <= 15u) return 5u;
    return 6u;
}

uint32_t bm_hom_eval_poly_out_level(uint32_t level, uint32_t degree)
{
    if (degree > BM_HOM_MAX_POLY_DEG || level == 0u) return 0u;
    const uint32_t d = bm_hom_eval_poly_depth(degree);
    return (level > d) ? (level - d) : 0u;
}

double bm_hom_eval_poly_out_scale(const bm_hom_context *hom, uint32_t level,
                                  double in_scale, uint32_t degree)
{
    if (hom == NULL || degree > BM_HOM_MAX_POLY_DEG || level == 0u ||
        level > hom->q_count) {
        return 0.0;
    }
    const double s0 = (in_scale > 0.0) ? in_scale : hom->default_scale;
    if (!isfinite(s0) || s0 <= 0.0) return 0.0;
    const uint32_t d = bm_hom_eval_poly_depth(degree);
    if (level <= d) return 0.0;
    if (degree <= 1u) return s0;

    // Exact scale evolution matching Paterson-Stockmeyer execution
    const double s2 = (s0 * s0) / (double)hom->primes[level - 1u];
    const double s4 = (s2 * s2) / (double)hom->primes[level - 2u];
    if (degree <= 3u) return s0;
    // Leaves at level - 3 all carry scale s0; T4 combine at level - 3 -> level - 4
    const double sc4 = (s0 * s4) / (double)hom->primes[level - 4u];
    if (degree <= 7u) return sc4;
    // T8 at level - 3 has scale s8 = s4^2 / q_{level - 3}
    const double s8 = (s4 * s4) / (double)hom->primes[level - 3u];
    const double sc8 = (sc4 * s8) / (double)hom->primes[level - 5u];
    if (degree <= 15u) return sc8;
    // T16 at level - 4 has scale s16 = s8^2 / q_{level - 4}
    const double s16 = (s8 * s8) / (double)hom->primes[level - 4u];
    return (sc8 * s16) / (double)hom->primes[level - 6u];
}

// ---------------------------------------------------------------------------
// Pillar 1: 64-Bit Harvey Lazy-Reduction Negacyclic RNS-NTT & INTT
// ---------------------------------------------------------------------------

// Forward Cooley-Tukey negacyclic NTT in-place on a[0..n-1] for prime index pi.
// Input: a[i] in [0, q). Output: bit-reversed NTT a[i] in [0, q).
static void hom_ntt_fwd_poly(const bm_hom_context *hom, uint32_t pi,
                             uint64_t *a)
{
    const uint32_t n = hom->ring_dim;
    const uint64_t q = hom->primes[pi];
    const uint64_t q2 = q << 1;
    const uint64_t *tw = hom->tw_fwd + (size_t)pi * n;
    const uint64_t *tws = hom->tw_fwd_sh + (size_t)pi * n;

    // Outer stages while half-block t > 1024 (until sub-blocks fit in L1D)
    uint32_t m = 1u;
    uint32_t t = n >> 1;
    for (; t > 1024u; m <<= 1, t >>= 1) {
        for (uint32_t i = 0u; i < m; i++) {
            const uint64_t w = tw[m + i];
            const uint64_t ws = tws[m + i];
            uint64_t *x = a + (size_t)i * (t << 1);
            uint64_t *y = x + t;
            for (uint32_t j = 0u; j < t; j += 4u) {
                uint64_t u0 = x[j + 0u];
                uint64_t u1 = x[j + 1u];
                uint64_t u2 = x[j + 2u];
                uint64_t u3 = x[j + 3u];
                if (u0 >= q2) u0 -= q2;
                if (u1 >= q2) u1 -= q2;
                if (u2 >= q2) u2 -= q2;
                if (u3 >= q2) u3 -= q2;
                const uint64_t v0 = hom_mul_shoup_lazy(y[j + 0u], w, ws, q);
                const uint64_t v1 = hom_mul_shoup_lazy(y[j + 1u], w, ws, q);
                const uint64_t v2 = hom_mul_shoup_lazy(y[j + 2u], w, ws, q);
                const uint64_t v3 = hom_mul_shoup_lazy(y[j + 3u], w, ws, q);
                x[j + 0u] = u0 + v0;
                y[j + 0u] = u0 + q2 - v0;
                x[j + 1u] = u1 + v1;
                y[j + 1u] = u1 + q2 - v1;
                x[j + 2u] = u2 + v2;
                y[j + 2u] = u2 + q2 - v2;
                x[j + 3u] = u3 + v3;
                y[j + 3u] = u3 + q2 - v3;
            }
        }
    }

    // L1-resident inner sub-blocks (each sub-block of size 2*t <= 2048 = 16 KiB)
    const uint32_t sub_n = t << 1;
    for (uint32_t blk = 0u; blk < m; blk++) {
        uint64_t *base = a + (size_t)blk * sub_n;
        uint32_t bm = 1u;
        for (uint32_t bt = t; bt >= 4u; bm <<= 1, bt >>= 1) {
            const uint32_t tw_base = (m + blk) * bm;
            for (uint32_t i = 0u; i < bm; i++) {
                const uint64_t w = tw[tw_base + i];
                const uint64_t ws = tws[tw_base + i];
                uint64_t *x = base + (size_t)i * (bt << 1);
                uint64_t *y = x + bt;
                for (uint32_t j = 0u; j < bt; j += 4u) {
                    uint64_t u0 = x[j + 0u];
                    uint64_t u1 = x[j + 1u];
                    uint64_t u2 = x[j + 2u];
                    uint64_t u3 = x[j + 3u];
                    if (u0 >= q2) u0 -= q2;
                    if (u1 >= q2) u1 -= q2;
                    if (u2 >= q2) u2 -= q2;
                    if (u3 >= q2) u3 -= q2;
                    const uint64_t v0 = hom_mul_shoup_lazy(y[j + 0u], w, ws, q);
                    const uint64_t v1 = hom_mul_shoup_lazy(y[j + 1u], w, ws, q);
                    const uint64_t v2 = hom_mul_shoup_lazy(y[j + 2u], w, ws, q);
                    const uint64_t v3 = hom_mul_shoup_lazy(y[j + 3u], w, ws, q);
                    x[j + 0u] = u0 + v0;
                    y[j + 0u] = u0 + q2 - v0;
                    x[j + 1u] = u1 + v1;
                    y[j + 1u] = u1 + q2 - v1;
                    x[j + 2u] = u2 + v2;
                    y[j + 2u] = u2 + q2 - v2;
                    x[j + 3u] = u3 + v3;
                    y[j + 3u] = u3 + q2 - v3;
                }
            }
        }
        // Final two stages (bt = 2 and bt = 1) + exact reduction to [0, q)
        {
            const uint32_t bm2 = sub_n >> 2;
            const uint32_t tw2 = (m + blk) * bm2;
            for (uint32_t i = 0u; i < bm2; i++) {
                const uint64_t w = tw[tw2 + i];
                const uint64_t ws = tws[tw2 + i];
                uint64_t *x = base + (size_t)i * 4u;
                uint64_t u0 = x[0];
                uint64_t u1 = x[1];
                if (u0 >= q2) u0 -= q2;
                if (u1 >= q2) u1 -= q2;
                const uint64_t v0 = hom_mul_shoup_lazy(x[2], w, ws, q);
                const uint64_t v1 = hom_mul_shoup_lazy(x[3], w, ws, q);
                x[0] = u0 + v0;
                x[2] = u0 + q2 - v0;
                x[1] = u1 + v1;
                x[3] = u1 + q2 - v1;
            }
        }
        {
            const uint32_t bm1 = sub_n >> 1;
            const uint32_t tw1 = (m + blk) * bm1;
            for (uint32_t i = 0u; i < bm1; i++) {
                const uint64_t w = tw[tw1 + i];
                const uint64_t ws = tws[tw1 + i];
                uint64_t *x = base + (size_t)i * 2u;
                uint64_t u = x[0];
                if (u >= q2) u -= q2;
                const uint64_t v = hom_mul_shoup_lazy(x[1], w, ws, q);
                uint64_t r0 = u + v;
                uint64_t r1 = u + q2 - v;
                if (r0 >= q2) r0 -= q2;
                if (r0 >= q) r0 -= q;
                if (r1 >= q2) r1 -= q2;
                if (r1 >= q) r1 -= q;
                x[0] = r0;
                x[1] = r1;
            }
        }
    }
}

// Inverse Gentleman-Sande negacyclic NTT in-place on a[0..n-1] for prime pi.
// Input: bit-reversed NTT a[i] in [0, q). Output: natural-order coeff in [0, q).
static void hom_ntt_inv_poly(const bm_hom_context *hom, uint32_t pi,
                             uint64_t *a)
{
    const uint32_t n = hom->ring_dim;
    const uint64_t q = hom->primes[pi];
    const uint64_t q2 = q << 1;
    const uint64_t *tw = hom->tw_inv + (size_t)pi * n;
    const uint64_t *tws = hom->tw_inv_sh + (size_t)pi * n;

    // L1-resident inner sub-blocks (up to sub_n = min(n, 2048))
    const uint32_t sub_n = (n <= 2048u) ? n : 2048u;
    const uint32_t m_outer = n / sub_n;
    const uint32_t t_sub_max = sub_n >> 1;

    for (uint32_t blk = 0u; blk < m_outer; blk++) {
        uint64_t *base = a + (size_t)blk * sub_n;
        // Stage bt = 1
        {
            const uint32_t bm1 = sub_n >> 1;
            const uint32_t tw1 = (m_outer + blk) * bm1;
            for (uint32_t i = 0u; i < bm1; i++) {
                const uint64_t w = tw[tw1 + i];
                const uint64_t ws = tws[tw1 + i];
                uint64_t *x = base + (size_t)i * 2u;
                const uint64_t u = x[0];
                const uint64_t v = x[1];
                uint64_t s = u + v;
                if (s >= q2) s -= q2;
                x[0] = s;
                x[1] = hom_mul_shoup_lazy(u + q2 - v, w, ws, q);
            }
        }
        // Stage bt = 2
        {
            const uint32_t bm2 = sub_n >> 2;
            const uint32_t tw2 = (m_outer + blk) * bm2;
            for (uint32_t i = 0u; i < bm2; i++) {
                const uint64_t w = tw[tw2 + i];
                const uint64_t ws = tws[tw2 + i];
                uint64_t *x = base + (size_t)i * 4u;
                const uint64_t u0 = x[0], v0 = x[2];
                const uint64_t u1 = x[1], v1 = x[3];
                uint64_t s0 = u0 + v0;
                uint64_t s1 = u1 + v1;
                if (s0 >= q2) s0 -= q2;
                if (s1 >= q2) s1 -= q2;
                x[0] = s0;
                x[1] = s1;
                x[2] = hom_mul_shoup_lazy(u0 + q2 - v0, w, ws, q);
                x[3] = hom_mul_shoup_lazy(u1 + q2 - v1, w, ws, q);
            }
        }
        // Stages bt = 4 .. t_sub_max (skip final m=1 stage here so we fuse N^-1)
        uint32_t bt_lim = (m_outer == 1u) ? (t_sub_max >> 1) : t_sub_max;
        for (uint32_t bt = 4u, bm = sub_n >> 3; bt <= bt_lim;
             bt <<= 1, bm >>= 1) {
            const uint32_t tw_base = (m_outer + blk) * bm;
            for (uint32_t i = 0u; i < bm; i++) {
                const uint64_t w = tw[tw_base + i];
                const uint64_t ws = tws[tw_base + i];
                uint64_t *x = base + (size_t)i * (bt << 1);
                uint64_t *y = x + bt;
                for (uint32_t j = 0u; j < bt; j += 4u) {
                    const uint64_t u0 = x[j + 0u], v0 = y[j + 0u];
                    const uint64_t u1 = x[j + 1u], v1 = y[j + 1u];
                    const uint64_t u2 = x[j + 2u], v2 = y[j + 2u];
                    const uint64_t u3 = x[j + 3u], v3 = y[j + 3u];
                    uint64_t s0 = u0 + v0, s1 = u1 + v1;
                    uint64_t s2 = u2 + v2, s3 = u3 + v3;
                    if (s0 >= q2) s0 -= q2;
                    if (s1 >= q2) s1 -= q2;
                    if (s2 >= q2) s2 -= q2;
                    if (s3 >= q2) s3 -= q2;
                    x[j + 0u] = s0;
                    x[j + 1u] = s1;
                    x[j + 2u] = s2;
                    x[j + 3u] = s3;
                    y[j + 0u] = hom_mul_shoup_lazy(u0 + q2 - v0, w, ws, q);
                    y[j + 1u] = hom_mul_shoup_lazy(u1 + q2 - v1, w, ws, q);
                    y[j + 2u] = hom_mul_shoup_lazy(u2 + q2 - v2, w, ws, q);
                    y[j + 3u] = hom_mul_shoup_lazy(u3 + q2 - v3, w, ws, q);
                }
            }
        }
    }

    // Outer stages from m = m_outer / 2 down to m = 2
    for (uint32_t m = m_outer >> 1, t = sub_n; m >= 2u; m >>= 1, t <<= 1) {
        for (uint32_t i = 0u; i < m; i++) {
            const uint64_t w = tw[m + i];
            const uint64_t ws = tws[m + i];
            uint64_t *x = a + (size_t)i * (t << 1);
            uint64_t *y = x + t;
            for (uint32_t j = 0u; j < t; j += 4u) {
                const uint64_t u0 = x[j + 0u], v0 = y[j + 0u];
                const uint64_t u1 = x[j + 1u], v1 = y[j + 1u];
                const uint64_t u2 = x[j + 2u], v2 = y[j + 2u];
                const uint64_t u3 = x[j + 3u], v3 = y[j + 3u];
                uint64_t s0 = u0 + v0, s1 = u1 + v1;
                uint64_t s2 = u2 + v2, s3 = u3 + v3;
                if (s0 >= q2) s0 -= q2;
                if (s1 >= q2) s1 -= q2;
                if (s2 >= q2) s2 -= q2;
                if (s3 >= q2) s3 -= q2;
                x[j + 0u] = s0;
                x[j + 1u] = s1;
                x[j + 2u] = s2;
                x[j + 3u] = s3;
                y[j + 0u] = hom_mul_shoup_lazy(u0 + q2 - v0, w, ws, q);
                y[j + 1u] = hom_mul_shoup_lazy(u1 + q2 - v1, w, ws, q);
                y[j + 2u] = hom_mul_shoup_lazy(u2 + q2 - v2, w, ws, q);
                y[j + 3u] = hom_mul_shoup_lazy(u3 + q2 - v3, w, ws, q);
            }
        }
    }

    // Final stage m = 1 (t = n / 2) with N^-1 and N^-1 * psi^{-N/2} fused
    const uint32_t half = n >> 1;
    const uint64_t ni = hom->n_inv[pi];
    const uint64_t nis = hom->n_inv_sh[pi];
    const uint64_t nip = hom->n_inv_psi[pi];
    const uint64_t nips = hom->n_inv_psi_sh[pi];
    uint64_t *x = a;
    uint64_t *y = a + half;
    for (uint32_t j = 0u; j < half; j += 4u) {
        const uint64_t u0 = x[j + 0u], v0 = y[j + 0u];
        const uint64_t u1 = x[j + 1u], v1 = y[j + 1u];
        const uint64_t u2 = x[j + 2u], v2 = y[j + 2u];
        const uint64_t u3 = x[j + 3u], v3 = y[j + 3u];
        x[j + 0u] = hom_mul_shoup(u0 + v0, ni, nis, q);
        y[j + 0u] = hom_mul_shoup(u0 + q2 - v0, nip, nips, q);
        x[j + 1u] = hom_mul_shoup(u1 + v1, ni, nis, q);
        y[j + 1u] = hom_mul_shoup(u1 + q2 - v1, nip, nips, q);
        x[j + 2u] = hom_mul_shoup(u2 + v2, ni, nis, q);
        y[j + 2u] = hom_mul_shoup(u2 + q2 - v2, nip, nips, q);
        x[j + 3u] = hom_mul_shoup(u3 + v3, ni, nis, q);
        y[j + 3u] = hom_mul_shoup(u3 + q2 - v3, nip, nips, q);
    }
}

typedef struct hom_ntt_job {
    const bm_hom_context *hom;
    const uint64_t *in;
    uint64_t *out;
    uint32_t limb_start;
    uint32_t limb_count;
    uint32_t idx0;
    uint32_t idx1;
    int inverse;
    uint32_t parts;
} hom_ntt_job;

static void hom_ntt_worker(void *vctx, uint32_t part)
{
    const hom_ntt_job *J = (const hom_ntt_job *)vctx;
    const bm_hom_context *hom = J->hom;
    const uint32_t n = hom->ring_dim;
    const uint32_t total = J->idx1 - J->idx0;
    const uint32_t s = J->idx0 + (uint32_t)(((uint64_t)total * part) / J->parts);
    const uint32_t e =
        J->idx0 + (uint32_t)(((uint64_t)total * (part + 1u)) / J->parts);
    for (uint32_t flat = s; flat < e; flat++) {
        const uint32_t l = flat % J->limb_count;
        const uint32_t pi = J->limb_start + l;
        const uint64_t q = hom->primes[pi];
        const uint64_t mu = hom->mu[pi];
        const uint32_t sm1 = hom->s_m1[pi];
        const uint64_t *src = J->in + (size_t)flat * n;
        uint64_t *dst = J->out + (size_t)flat * n;
        if (dst != src) {
            for (uint32_t i = 0u; i < n; i++) {
                const uint64_t v = src[i];
                dst[i] = v < q ? v : hom_mod_u64_barrett(v, q, mu, sm1);
            }
        } else {
            for (uint32_t i = 0u; i < n; i++) {
                const uint64_t v = dst[i];
                if (v >= q) dst[i] = hom_mod_u64_barrett(v, q, mu, sm1);
            }
        }
        if (J->inverse) {
            hom_ntt_inv_poly(hom, pi, dst);
        } else {
            hom_ntt_fwd_poly(hom, pi, dst);
        }
    }
}

HOM_HIDDEN bm_status bm_hom_cpu_ntt_flat_range(
    const bm_hom_context *hom, const uint64_t *in, uint64_t *out,
    uint32_t limb_start, uint32_t limb_count, uint32_t flat0, uint32_t flat1,
    int inverse, uint32_t threads)
{
    const uint32_t total = flat1 - flat0;
    if (total == 0u) return BM_OK;
    uint32_t parts = threads < total ? threads : total;
    if (parts == 0u) parts = 1u;
    hom_ntt_job job = {hom,   in,    out,     limb_start, limb_count,
                       flat0, flat1, inverse, parts};
    if (parts == 1u) {
        hom_ntt_worker(&job, 0u);
    } else {
        bm_sme_pool_run(hom_ntt_worker, &job, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_hom_ntt_u64(const bm_hom_context *hom, const uint64_t *in,
                             uint64_t *out, uint32_t batch,
                             uint32_t limb_start, uint32_t limb_count,
                             int inverse, const bm_hom_params *params,
                             bm_hom_info *info)
{
    if (hom == NULL || in == NULL || out == NULL || batch == 0u ||
        limb_count == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_hom_params_check(params, BM_HOM_FLAG_NONE);
    if (pst != BM_OK) return pst;
    if (batch > BM_HOM_MAX_BATCH || limb_start >= hom->total_limbs ||
        limb_count > hom->total_limbs - limb_start) {
        return BM_ERR_RANGE;
    }
    uint64_t flat = 0ull, bytes = 0ull;
    if (hom_mul_u64_ovf((uint64_t)batch, limb_count, &flat) ||
        hom_mul_u64_ovf(flat, (uint64_t)hom->ring_dim * 8ull, &bytes) ||
        bytes > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (out != in &&
        hom_ranges_overlap(in, (size_t)bytes, out, (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    const uint32_t nt = bm_hom_resolve_threads(params);
    bm_status st = bm_hom_cpu_ntt_flat_range(
        hom, in, out, limb_start, limb_count, 0u, (uint32_t)flat, inverse, nt);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->out_level = limb_count;
        info->ops = hom->ring_dim;
        info->bytes_in = bytes;
        info->bytes_out = bytes;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 2A: Exact 128-Bit FastBConv (Unreduced / Exact [0,Q) / Centered)
// ---------------------------------------------------------------------------

// Exact Garner mixed-radix fallback for the 1-in-10^17 ambiguous HPS boundary
// case (e.g. A = 0, Q - 1, or (Q +- 1) / 2), guaranteeing 100% bit-exactness
// against arbitrary-precision CRT for every integer A in [0, Q).
static void hom_bconv_garner_exact(const hom_bconv_plan *P, const uint64_t *a,
                                   uint32_t mode, uint64_t *out_k)
{
    const uint32_t L = P->src_count;
    const uint32_t K = P->dst_count;
    uint64_t c[BM_HOM_MAX_Q_LIMBS];
    for (uint32_t i = 0u; i < L; i++) {
        uint64_t x = a[i];
        const uint64_t qi = P->src_q[i];
        for (uint32_t j = 0u; j < i; j++) {
            const uint64_t cj = c[j] % qi;
            const uint64_t diff = hom_sub_mod(x, cj, qi);
            x = hom_mul_mod_u128(diff, P->g_inv[j * L + i], qi);
        }
        c[i] = x;
    }
    // Check centered sign: A > (Q - 1) / 2 iff (c_{L-1}..c_0) >_lex ((q-1)/2)
    int is_neg = 0;
    if (mode == 2u) {
        for (uint32_t i = L; i > 0u; i--) {
            const uint64_t half = (P->src_q[i - 1u] - 1ull) >> 1;
            if (c[i - 1u] > half) {
                is_neg = 1;
                break;
            }
            if (c[i - 1u] < half) break;
        }
    }
    // Evaluate A mod p_k via Horner over mixed-radix digits c[0..L-1]
    for (uint32_t k = 0u; k < K; k++) {
        const uint64_t pk = P->dst_p[k];
        uint64_t acc = c[L - 1u] % pk;
        for (uint32_t i = L - 1u; i > 0u; i--) {
            acc = hom_mul_mod_u128(acc, P->src_q[i - 1u] % pk, pk);
            acc = hom_add_mod(acc, c[i - 1u] % pk, pk);
        }
        if (is_neg) {
            acc = hom_sub_mod(acc, P->q_prod_mod_dst[k], pk);
        }
        out_k[k] = acc;
    }
}

typedef struct hom_bconv_job {
    const hom_bconv_plan *plan;
    const uint64_t *in;
    uint64_t *out;
    uint32_t n;
    uint32_t b0;
    uint32_t b1;
    uint32_t mode; // 0 = fast unreduced, 1 = exact [0,Q), 2 = centered (-Q/2,Q/2]
    uint32_t parts;
} hom_bconv_job;

static void hom_bconv_worker(void *vctx, uint32_t part)
{
    const hom_bconv_job *J = (const hom_bconv_job *)vctx;
    const hom_bconv_plan *P = J->plan;
    const uint32_t L = P->src_count;
    const uint32_t K = P->dst_count;
    const uint32_t n = J->n;
    const uint64_t total_coeffs = (uint64_t)(J->b1 - J->b0) * (uint64_t)n;
    const uint64_t c0 = (total_coeffs * part) / J->parts;
    const uint64_t c1 = (total_coeffs * (part + 1u)) / J->parts;
    const uint64_t guard = ((uint64_t)1ull << 63) - (uint64_t)(2u * L + 2u);
    const uint64_t mask63 = ((uint64_t)1ull << 63) - 1ull;

    uint64_t a_raw[BM_HOM_MAX_Q_LIMBS];
    uint64_t y[BM_HOM_MAX_Q_LIMBS];
    uint64_t exact_out[BM_HOM_MAX_TOTAL_LIMBS];

    for (uint64_t idx = c0; idx < c1; idx++) {
        const uint32_t b = J->b0 + (uint32_t)(idx / n);
        const uint32_t i = (uint32_t)(idx % n);
        const uint64_t *in_b = J->in + (size_t)b * L * n;
        uint64_t *out_b = J->out + (size_t)b * K * n;

        uint64_t sum_lo = (J->mode == 2u) ? ((uint64_t)1ull << 62) : 0ull;
        uint64_t sum_hi = 0ull;
        int all_zero = 1;

        for (uint32_t j = 0u; j < L; j++) {
            const uint64_t qj = P->src_q[j];
            uint64_t av = in_b[(size_t)j * n + i];
            if (av >= qj) {
                av = hom_mod_u64_barrett(av, qj, P->src_mu[j], P->src_sm1[j]);
            }
            a_raw[j] = av;
            if (av != 0ull) all_zero = 0;
            const uint64_t yj =
                hom_mul_shoup(av, P->qhat_inv[j], P->qhat_inv_sh[j], qj);
            y[j] = yj;
            if (J->mode != 0u) {
                const uint64_t tj = hom_mulhi_u64(yj << P->src_lz[j], P->src_frac[j]);
                const uint64_t nlo = sum_lo + tj;
                sum_hi += (uint64_t)(nlo < sum_lo);
                sum_lo = nlo;
            }
        }

        if (J->mode != 0u && !all_zero) {
            const uint64_t frac63 = sum_lo & mask63;
            if (frac63 >= guard) {
                hom_bconv_garner_exact(P, a_raw, J->mode, exact_out);
                for (uint32_t k = 0u; k < K; k++) {
                    out_b[(size_t)k * n + i] = exact_out[k];
                }
                continue;
            }
        }

        const uint64_t v =
            (J->mode == 0u || all_zero)
                ? 0ull
                : ((sum_hi << 1) | (sum_lo >> 63));

        for (uint32_t k = 0u; k < K; k++) {
            const uint64_t pk = P->dst_p[k];
            __uint128_t acc = 0u;
            for (uint32_t j = 0u; j < L; j++) {
                acc += (__uint128_t)y[j] * (__uint128_t)P->m_mat[j * K + k];
            }
            const uint64_t lo_r = hom_mod_u64_barrett(
                (uint64_t)acc, pk, P->dst_mu[k], P->dst_sm1[k]);
            const uint64_t hi_r = hom_mod_u64_barrett(
                (uint64_t)(acc >> 64), pk, P->dst_mu[k], P->dst_sm1[k]);
            const uint64_t hi_s =
                hom_mul_shoup(hi_r, P->dst_r64[k], P->dst_r64_sh[k], pk);
            uint64_t res = hom_add_mod(lo_r, hi_s, pk);
            if (v != 0ull) {
                const uint64_t vq = hom_mul_mod_barrett(
                    v, P->q_prod_mod_dst[k], pk, P->dst_mu[k], P->dst_sm1[k],
                    P->dst_shhi[k]);
                res = hom_sub_mod(res, vq, pk);
            }
            out_b[(size_t)k * n + i] = res;
        }
    }
}

static void hom_run_bconv_plan(const hom_bconv_plan *P, const uint64_t *in,
                               uint64_t *out, uint32_t n, uint32_t b0,
                               uint32_t b1, uint32_t mode, uint32_t threads)
{
    if (b1 <= b0) return;
    uint32_t parts = threads;
    const uint64_t coeffs = (uint64_t)(b1 - b0) * n;
    if (parts > coeffs) parts = (uint32_t)coeffs;
    if (coeffs * P->src_count * P->dst_count < 32768ull) parts = 1u;
    if (parts == 0u) parts = 1u;
    hom_bconv_job job = {P, in, out, n, b0, b1, mode, parts};
    if (parts == 1u) {
        hom_bconv_worker(&job, 0u);
    } else {
        bm_sme_pool_run(hom_bconv_worker, &job, parts);
    }
}

HOM_HIDDEN bm_status bm_hom_cpu_bconv_range(
    const bm_hom_context *hom, const uint64_t *in, uint64_t *out,
    uint32_t src_start, uint32_t src_count, uint32_t dst_start,
    uint32_t dst_count, uint32_t b0, uint32_t b1, uint32_t flags,
    uint32_t threads)
{
    hom_bconv_plan plan;
    hom_init_bconv_plan(hom, src_start, src_count, dst_start, dst_count, &plan);
    const uint32_t mode = ((flags & BM_HOM_FLAG_CENTERED) != 0u)
                              ? 2u
                              : (((flags & BM_HOM_FLAG_EXACT) != 0u) ? 1u : 0u);
    hom_run_bconv_plan(&plan, in, out, hom->ring_dim, b0, b1, mode, threads);
    return BM_OK;
}

bm_status bm_cpu_hom_bconv_u64(const bm_hom_context *hom, const uint64_t *in,
                               uint64_t *out, uint32_t batch,
                               uint32_t src_start, uint32_t src_count,
                               uint32_t dst_start, uint32_t dst_count,
                               const bm_hom_params *params, bm_hom_info *info)
{
    if (hom == NULL || in == NULL || out == NULL || batch == 0u ||
        src_count == 0u || dst_count == 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed = BM_HOM_FLAG_EXACT | BM_HOM_FLAG_CENTERED;
    bm_status pst = bm_hom_params_check(params, allowed);
    if (pst != BM_OK) return pst;
    const uint32_t flags = (params != NULL) ? params->flags : 0u;
    if ((flags & BM_HOM_FLAG_EXACT) != 0u &&
        (flags & BM_HOM_FLAG_CENTERED) != 0u) {
        return BM_ERR_ARG;
    }
    if (batch > BM_HOM_MAX_BATCH || src_count > BM_HOM_MAX_Q_LIMBS ||
        dst_count > BM_HOM_MAX_Q_LIMBS || src_start >= hom->total_limbs ||
        src_count > hom->total_limbs - src_start ||
        dst_start >= hom->total_limbs ||
        dst_count > hom->total_limbs - dst_start) {
        return BM_ERR_RANGE;
    }
    // Source and destination prime sets must be disjoint
    const uint32_t src_end = src_start + src_count;
    const uint32_t dst_end = dst_start + dst_count;
    if (src_start < dst_end && dst_start < src_end) return BM_ERR_RANGE;

    uint64_t in_b = 0ull, out_b = 0ull;
    if (hom_mul_u64_ovf((uint64_t)batch * src_count,
                        (uint64_t)hom->ring_dim * 8ull, &in_b) ||
        hom_mul_u64_ovf((uint64_t)batch * dst_count,
                        (uint64_t)hom->ring_dim * 8ull, &out_b) ||
        in_b > BM_HOM_MAX_BYTES || out_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (hom_ranges_overlap(in, (size_t)in_b, out, (size_t)out_b)) {
        return BM_ERR_ARG;
    }
    const uint32_t nt = bm_hom_resolve_threads(params);
    bm_status st = bm_hom_cpu_bconv_range(hom, in, out, src_start, src_count,
                                          dst_start, dst_count, 0u, batch,
                                          flags, nt);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->out_level = dst_count;
        info->ops = hom->ring_dim;
        info->bytes_in = in_b;
        info->bytes_out = out_b;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 2B: Exact CKKS Rescaling (ModDown by Top Prime q_{level-1})
// ---------------------------------------------------------------------------

typedef struct hom_rescale_job {
    const bm_hom_context *hom;
    const uint64_t *in;
    const uint64_t *top_coeff; // batch * N centered/floor coefficients mod q_top
    uint64_t *out;
    uint32_t level;
    uint32_t b0;
    uint32_t b1;
    int centered;
    uint32_t parts;
} hom_rescale_job;

static void hom_rescale_limb_worker(void *vctx, uint32_t part)
{
    const hom_rescale_job *J = (const hom_rescale_job *)vctx;
    const bm_hom_context *hom = J->hom;
    const uint32_t n = hom->ring_dim;
    const uint32_t L = J->level;
    const uint32_t out_L = L - 1u;
    const uint32_t top = L - 1u;
    const uint64_t qtop = hom->primes[top];
    const uint64_t half_top = J->centered ? ((qtop - 1ull) >> 1) : 0ull;
    const uint32_t total = (J->b1 - J->b0) * out_L;
    const uint32_t s = (uint32_t)(((uint64_t)total * part) / J->parts);
    const uint32_t e = (uint32_t)(((uint64_t)total * (part + 1u)) / J->parts);

    for (uint32_t idx = s; idx < e; idx++) {
        const uint32_t b = J->b0 + idx / out_L;
        const uint32_t j = idx % out_L;
        const uint64_t qj = hom->primes[j];
        const uint64_t muj = hom->mu[j];
        const uint32_t sm1j = hom->s_m1[j];
        const uint64_t half_mod_j =
            J->centered ? (half_top % qj) : 0ull;
        const uint64_t inv = hom->rescale_inv[top * hom->q_count + j];
        const uint64_t inv_sh = hom->rescale_inv_sh[top * hom->q_count + j];
        const uint64_t *c_top = J->top_coeff + (size_t)(b - J->b0) * n;
        const uint64_t *in_j = J->in + ((size_t)b * L + j) * n;
        uint64_t *out_j = J->out + ((size_t)b * out_L + j) * n;

        for (uint32_t i = 0u; i < n; i++) {
            uint64_t v = c_top[i];
            if (v >= qj) v = hom_mod_u64_barrett(v, qj, muj, sm1j);
            out_j[i] = J->centered ? hom_sub_mod(v, half_mod_j, qj) : v;
        }
        hom_ntt_fwd_poly(hom, j, out_j);
        for (uint32_t i = 0u; i < n; i++) {
            uint64_t aj = in_j[i];
            if (aj >= qj) aj = hom_mod_u64_barrett(aj, qj, muj, sm1j);
            const uint64_t diff = hom_sub_mod(aj, out_j[i], qj);
            out_j[i] = hom_mul_shoup(diff, inv, inv_sh, qj);
        }
    }
}

typedef struct hom_top_intt_job {
    const bm_hom_context *hom;
    const uint64_t *in;
    uint64_t *top_coeff;
    uint32_t level;
    uint32_t b0;
    uint32_t b1;
    int centered;
    uint32_t parts;
} hom_top_intt_job;

static void hom_top_intt_worker(void *vctx, uint32_t part)
{
    const hom_top_intt_job *J = (const hom_top_intt_job *)vctx;
    const bm_hom_context *hom = J->hom;
    const uint32_t n = hom->ring_dim;
    const uint32_t L = J->level;
    const uint32_t top = L - 1u;
    const uint64_t qtop = hom->primes[top];
    const uint64_t mutop = hom->mu[top];
    const uint32_t sm1top = hom->s_m1[top];
    const uint64_t half_top = J->centered ? ((qtop - 1ull) >> 1) : 0ull;
    const uint32_t cnt = J->b1 - J->b0;
    const uint32_t s = (uint32_t)(((uint64_t)cnt * part) / J->parts);
    const uint32_t e = (uint32_t)(((uint64_t)cnt * (part + 1u)) / J->parts);

    for (uint32_t bi = s; bi < e; bi++) {
        const uint32_t b = J->b0 + bi;
        const uint64_t *src = J->in + ((size_t)b * L + top) * n;
        uint64_t *dst = J->top_coeff + (size_t)bi * n;
        for (uint32_t i = 0u; i < n; i++) {
            const uint64_t v = src[i];
            dst[i] = v < qtop ? v : hom_mod_u64_barrett(v, qtop, mutop, sm1top);
        }
        hom_ntt_inv_poly(hom, top, dst);
        if (J->centered) {
            for (uint32_t i = 0u; i < n; i++) {
                dst[i] = hom_add_mod(dst[i], half_top, qtop);
            }
        }
    }
}

HOM_HIDDEN bm_status bm_hom_cpu_rescale_range(const bm_hom_context *hom,
                                              const uint64_t *in, uint64_t *out,
                                              uint32_t level, uint32_t b0,
                                              uint32_t b1, int centered,
                                              uint32_t threads)
{
    const uint32_t cnt = b1 - b0;
    if (cnt == 0u) return BM_OK;
    const uint32_t n = hom->ring_dim;
    uint64_t *top_coeff =
        (uint64_t *)hom_alloc_aligned((size_t)cnt * n * sizeof(uint64_t));
    if (top_coeff == NULL) return BM_ERR_MEMORY;

    uint32_t p1 = threads < cnt ? threads : cnt;
    if (p1 == 0u) p1 = 1u;
    hom_top_intt_job j1 = {hom, in, top_coeff, level, b0, b1, centered, p1};
    if (p1 == 1u) hom_top_intt_worker(&j1, 0u);
    else bm_sme_pool_run(hom_top_intt_worker, &j1, p1);

    const uint32_t total = cnt * (level - 1u);
    uint32_t p2 = threads < total ? threads : total;
    if (p2 == 0u) p2 = 1u;
    hom_rescale_job j2 = {hom, in, top_coeff, out, level, b0, b1, centered, p2};
    if (p2 == 1u) hom_rescale_limb_worker(&j2, 0u);
    else bm_sme_pool_run(hom_rescale_limb_worker, &j2, p2);

    free(top_coeff);
    return BM_OK;
}

bm_status bm_cpu_hom_rescale_u64(const bm_hom_context *hom, const uint64_t *in,
                                 uint64_t *out, uint32_t batch, uint32_t level,
                                 const bm_hom_params *params, bm_hom_info *info)
{
    if (hom == NULL || in == NULL || out == NULL || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_hom_params_check(params, BM_HOM_FLAG_CENTERED);
    if (pst != BM_OK) return pst;
    if (batch > BM_HOM_MAX_BATCH || level < 2u || level > hom->q_count) {
        return BM_ERR_RANGE;
    }
    uint64_t in_b = 0ull, out_b = 0ull;
    if (hom_mul_u64_ovf((uint64_t)batch * level,
                        (uint64_t)hom->ring_dim * 8ull, &in_b) ||
        hom_mul_u64_ovf((uint64_t)batch * (level - 1u),
                        (uint64_t)hom->ring_dim * 8ull, &out_b) ||
        in_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (hom_ranges_overlap(in, (size_t)in_b, out, (size_t)out_b)) {
        return BM_ERR_ARG;
    }
    const int centered =
        (params != NULL && (params->flags & BM_HOM_FLAG_CENTERED) != 0u) ? 1 : 0;
    const uint32_t nt = bm_hom_resolve_threads(params);
    bm_status st =
        bm_hom_cpu_rescale_range(hom, in, out, level, 0u, batch, centered, nt);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->out_level = level - 1u;
        info->ops = hom->ring_dim;
        info->bytes_in = in_b;
        info->bytes_out = out_b;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Deterministic RLWE Key Generation, Encryption, and Decryption Helpers
// ---------------------------------------------------------------------------

static inline uint64_t hom_sm64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline int64_t hom_sample_cbd(uint64_t *rng)
{
    // Centered binomial distribution with eta = 20 (sigma = sqrt(10) ~ 3.16)
    const uint64_t r = hom_sm64(rng);
    const int a = __builtin_popcount((uint32_t)(r & 0xFFFFFu));
    const int b = __builtin_popcount((uint32_t)((r >> 20) & 0xFFFFFu));
    return (int64_t)(a - b);
}

static inline uint32_t hom_ntt_galois_src(uint32_t k, uint32_t g, uint32_t lg_n,
                                          uint32_t mask2n)
{
    const uint32_t u = hom_bitrev_u32(k, lg_n);
    const uint32_t v = (uint32_t)((((uint64_t)(2u * u + 1u) * g) & mask2n) >> 1);
    return hom_bitrev_u32(v, lg_n);
}

bm_status bm_hom_keygen_secret(const bm_hom_context *hom, uint64_t seed,
                               uint64_t *secret_ntt)
{
    if (hom == NULL || secret_ntt == NULL) return BM_ERR_ARG;
    const uint32_t n = hom->ring_dim;
    const uint32_t M = hom->total_limbs;
    int8_t *s_coeff = (int8_t *)malloc((size_t)n);
    if (s_coeff == NULL) return BM_ERR_MEMORY;
    uint64_t rng = seed ^ 0x5EC4E70000000001ull;
    for (uint32_t i = 0u; i < n; i++) {
        const uint64_t r = hom_sm64(&rng) % 3ull;
        s_coeff[i] = (r == 0ull) ? 0 : ((r == 1ull) ? 1 : -1);
    }
    for (uint32_t m = 0u; m < M; m++) {
        const uint64_t q = hom->primes[m];
        uint64_t *dst = secret_ntt + (size_t)m * n;
        for (uint32_t i = 0u; i < n; i++) {
            dst[i] = (s_coeff[i] == 0) ? 0ull
                                       : ((s_coeff[i] > 0) ? 1ull : (q - 1ull));
        }
        hom_ntt_fwd_poly(hom, m, dst);
    }
    free(s_coeff);
    return BM_OK;
}

static bm_status hom_keygen_evk_internal(const bm_hom_context *hom,
                                         const uint64_t *secret_ntt,
                                         const uint64_t *s_from_ntt,
                                         uint64_t seed, uint64_t *evk)
{
    if (hom == NULL || secret_ntt == NULL || s_from_ntt == NULL || evk == NULL) {
        return BM_ERR_ARG;
    }
    if (hom->p_count == 0u) return BM_ERR_RANGE;
    const uint32_t n = hom->ring_dim;
    const uint32_t L = hom->q_count;
    const uint32_t M = hom->total_limbs;
    const uint32_t D = hom->dnum;
    const uint32_t alpha = hom->digit_size;

    uint64_t *e_ntt = (uint64_t *)hom_alloc_aligned((size_t)n * sizeof(uint64_t));
    int64_t *e_raw = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    if (e_ntt == NULL || e_raw == NULL) {
        free(e_ntt);
        free(e_raw);
        return BM_ERR_MEMORY;
    }
    uint64_t rng = seed ^ 0xE7A14B0000000003ull;
    for (uint32_t d = 0u; d < D; d++) {
        const uint32_t j0 = d * alpha;
        const uint32_t j1 = (j0 + alpha < L) ? (j0 + alpha) : L;
        for (uint32_t i = 0u; i < n; i++) e_raw[i] = hom_sample_cbd(&rng);
        uint64_t *evk0 = evk + (size_t)(2u * d) * M * n;
        uint64_t *evk1 = evk + (size_t)(2u * d + 1u) * M * n;
        for (uint32_t m = 0u; m < M; m++) {
            const uint64_t q = hom->primes[m];
            const uint64_t mu = hom->mu[m];
            const uint32_t sm1 = hom->s_m1[m];
            const uint32_t shhi = hom->sh_hi[m];
            const uint64_t *sm = secret_ntt + (size_t)m * n;
            const uint64_t *sfm = s_from_ntt + (size_t)m * n;
            uint64_t *b0 = evk0 + (size_t)m * n;
            uint64_t *b1 = evk1 + (size_t)m * n;
            for (uint32_t i = 0u; i < n; i++) {
                const int64_t ev = e_raw[i];
                e_ntt[i] = (ev >= 0) ? (uint64_t)ev : (q - (uint64_t)(-ev));
            }
            hom_ntt_fwd_poly(hom, m, e_ntt);
            const int in_digit = (m >= j0 && m < j1);
            const uint64_t p_mod = in_digit ? hom->p_mod_q[m] : 0ull;
            for (uint32_t i = 0u; i < n; i++) {
                const uint64_t a = hom_sm64(&rng) % q;
                b1[i] = a;
                uint64_t sv = sm[i];
                if (sv >= q) sv = hom_mod_u64_barrett(sv, q, mu, sm1);
                const uint64_t as =
                    hom_mul_mod_barrett(a, sv, q, mu, sm1, shhi);
                uint64_t v = hom_sub_mod(e_ntt[i], as, q);
                if (in_digit) {
                    uint64_t sfv = sfm[i];
                    if (sfv >= q) sfv = hom_mod_u64_barrett(sfv, q, mu, sm1);
                    const uint64_t ps = hom_mul_mod_barrett(p_mod, sfv, q,
                                                            mu, sm1, shhi);
                    v = hom_add_mod(v, ps, q);
                }
                b0[i] = v;
            }
        }
    }
    free(e_ntt);
    free(e_raw);
    return BM_OK;
}

bm_status bm_hom_keygen_relin(const bm_hom_context *hom,
                              const uint64_t *secret_ntt, uint64_t seed,
                              uint64_t *evk_relin)
{
    if (hom == NULL || secret_ntt == NULL || evk_relin == NULL) {
        return BM_ERR_ARG;
    }
    if (hom->p_count == 0u) return BM_ERR_RANGE;
    const uint32_t n = hom->ring_dim;
    const uint32_t M = hom->total_limbs;
    uint64_t *s2 =
        (uint64_t *)hom_alloc_aligned((size_t)M * n * sizeof(uint64_t));
    if (s2 == NULL) return BM_ERR_MEMORY;
    for (uint32_t m = 0u; m < M; m++) {
        const uint64_t q = hom->primes[m];
        const uint64_t mu = hom->mu[m];
        const uint32_t sm1 = hom->s_m1[m];
        const uint32_t shhi = hom->sh_hi[m];
        const uint64_t *sm = secret_ntt + (size_t)m * n;
        uint64_t *dm = s2 + (size_t)m * n;
        for (uint32_t i = 0u; i < n; i++) {
            uint64_t sv = sm[i];
            if (sv >= q) sv = hom_mod_u64_barrett(sv, q, mu, sm1);
            dm[i] = hom_mul_mod_barrett(sv, sv, q, mu, sm1, shhi);
        }
    }
    bm_status st = hom_keygen_evk_internal(hom, secret_ntt, s2, seed, evk_relin);
    free(s2);
    return st;
}

bm_status bm_hom_keygen_rot(const bm_hom_context *hom,
                            const uint64_t *secret_ntt, uint32_t galois_elt,
                            uint64_t seed, uint64_t *evk_rot)
{
    if (hom == NULL || secret_ntt == NULL || evk_rot == NULL) return BM_ERR_ARG;
    const uint32_t n = hom->ring_dim;
    if (hom->p_count == 0u || (galois_elt & 1u) == 0u ||
        galois_elt >= (n << 1)) {
        return BM_ERR_RANGE;
    }
    const uint32_t M = hom->total_limbs;
    const uint32_t mask2n = (n << 1) - 1u;
    uint64_t *s_rot =
        (uint64_t *)hom_alloc_aligned((size_t)M * n * sizeof(uint64_t));
    if (s_rot == NULL) return BM_ERR_MEMORY;
    for (uint32_t m = 0u; m < M; m++) {
        const uint64_t *sm = secret_ntt + (size_t)m * n;
        uint64_t *dm = s_rot + (size_t)m * n;
        for (uint32_t k = 0u; k < n; k++) {
            dm[k] = sm[hom_ntt_galois_src(k, galois_elt, hom->lg_n, mask2n)];
        }
    }
    bm_status st =
        hom_keygen_evk_internal(hom, secret_ntt, s_rot, seed, evk_rot);
    free(s_rot);
    return st;
}

bm_status bm_hom_encrypt_rlwe(const bm_hom_context *hom,
                              const uint64_t *secret_ntt,
                              const uint64_t *pt_ntt, uint32_t level,
                              uint64_t seed, int zero_noise, uint64_t *ct_out)
{
    if (hom == NULL || secret_ntt == NULL || pt_ntt == NULL || ct_out == NULL) {
        return BM_ERR_ARG;
    }
    if (level == 0u || level > hom->q_count) return BM_ERR_RANGE;
    const uint32_t n = hom->ring_dim;
    uint64_t *e_ntt = (uint64_t *)hom_alloc_aligned((size_t)n * sizeof(uint64_t));
    int64_t *e_raw = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    if (e_ntt == NULL || e_raw == NULL) {
        free(e_ntt);
        free(e_raw);
        return BM_ERR_MEMORY;
    }
    uint64_t rng = seed ^ 0xEA1C090000000007ull;
    for (uint32_t i = 0u; i < n; i++) {
        e_raw[i] = zero_noise ? 0 : hom_sample_cbd(&rng);
    }
    uint64_t *c0 = ct_out;
    uint64_t *c1 = ct_out + (size_t)level * n;
    for (uint32_t j = 0u; j < level; j++) {
        const uint64_t q = hom->primes[j];
        const uint64_t mu = hom->mu[j];
        const uint32_t sm1 = hom->s_m1[j];
        const uint32_t shhi = hom->sh_hi[j];
        const uint64_t *sj = secret_ntt + (size_t)j * n;
        const uint64_t *mj = pt_ntt + (size_t)j * n;
        uint64_t *d0 = c0 + (size_t)j * n;
        uint64_t *d1 = c1 + (size_t)j * n;
        if (!zero_noise) {
            for (uint32_t i = 0u; i < n; i++) {
                const int64_t ev = e_raw[i];
                e_ntt[i] = (ev >= 0) ? (uint64_t)ev : (q - (uint64_t)(-ev));
            }
            hom_ntt_fwd_poly(hom, j, e_ntt);
        }
        for (uint32_t i = 0u; i < n; i++) {
            const uint64_t a = hom_sm64(&rng) % q;
            d1[i] = a;
            uint64_t sv = sj[i];
            if (sv >= q) sv = hom_mod_u64_barrett(sv, q, mu, sm1);
            const uint64_t as =
                hom_mul_mod_barrett(a, sv, q, mu, sm1, shhi);
            uint64_t mv = mj[i];
            if (mv >= q) mv = hom_mod_u64_barrett(mv, q, mu, sm1);
            uint64_t v = hom_sub_mod(mv, as, q);
            if (!zero_noise) v = hom_add_mod(v, e_ntt[i], q);
            d0[i] = v;
        }
    }
    free(e_ntt);
    free(e_raw);
    return BM_OK;
}

bm_status bm_hom_decrypt_rlwe(const bm_hom_context *hom,
                              const uint64_t *secret_ntt,
                              const uint64_t *ct_in, uint32_t level,
                              uint64_t *pt_ntt_out)
{
    if (hom == NULL || secret_ntt == NULL || ct_in == NULL ||
        pt_ntt_out == NULL) {
        return BM_ERR_ARG;
    }
    if (level == 0u || level > hom->q_count) return BM_ERR_RANGE;
    const uint32_t n = hom->ring_dim;
    const uint64_t *c0 = ct_in;
    const uint64_t *c1 = ct_in + (size_t)level * n;
    for (uint32_t j = 0u; j < level; j++) {
        const uint64_t q = hom->primes[j];
        const uint64_t mu = hom->mu[j];
        const uint32_t sm1 = hom->s_m1[j];
        const uint32_t shhi = hom->sh_hi[j];
        const uint64_t *sj = secret_ntt + (size_t)j * n;
        const uint64_t *s0 = c0 + (size_t)j * n;
        const uint64_t *s1 = c1 + (size_t)j * n;
        uint64_t *dst = pt_ntt_out + (size_t)j * n;
        for (uint32_t i = 0u; i < n; i++) {
            uint64_t v0 = s0[i];
            uint64_t v1 = s1[i];
            uint64_t sv = sj[i];
            if (v0 >= q) v0 = hom_mod_u64_barrett(v0, q, mu, sm1);
            if (v1 >= q) v1 = hom_mod_u64_barrett(v1, q, mu, sm1);
            if (sv >= q) sv = hom_mod_u64_barrett(sv, q, mu, sm1);
            const uint64_t prod =
                hom_mul_mod_barrett(v1, sv, q, mu, sm1, shhi);
            dst[i] = hom_add_mod(v0, prod, q);
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Hybrid Key-Switching, Fused Mul+Relin, and Galois Rotation
// ---------------------------------------------------------------------------

// Internal workspace for a single-ciphertext hybrid key-switch on CPU.
// Active primes are Q[0..level-1] followed by P[L..L+K-1] (active_m = level + K).
static bm_status hom_cpu_modup_single(const bm_hom_context *hom,
                                      const uint64_t *c_ntt, uint32_t level,
                                      uint32_t d_start, uint32_t d_end,
                                      uint64_t *w_digits_out,
                                      uint32_t threads)
{
    const uint32_t n = hom->ring_dim;
    const uint32_t L_full = hom->q_count;
    const uint32_t K = hom->p_count;
    const uint32_t active_m = level + K;
    const uint32_t alpha = hom->digit_size;

    // 1. INTT only the limbs belonging to digits [d_start, d_end)
    const uint32_t limb0 = d_start * alpha;
    uint32_t limb1 = d_end * alpha;
    if (limb1 > level) limb1 = level;
    const uint32_t n_limbs = limb1 - limb0;
    uint64_t *c_coeff = (uint64_t *)hom_alloc_aligned((size_t)n_limbs * n *
                                                      sizeof(uint64_t));
    if (c_coeff == NULL) return BM_ERR_MEMORY;
    bm_hom_cpu_ntt_flat_range(hom, c_ntt + (size_t)limb0 * n, c_coeff, limb0,
                              n_limbs, 0u, n_limbs, 1, threads);

    // Scratch for BConv output of one digit (max active_m * n words)
    uint64_t *tmp_ext = (uint64_t *)hom_alloc_aligned((size_t)active_m * n *
                                                      sizeof(uint64_t));
    if (tmp_ext == NULL) {
        free(c_coeff);
        return BM_ERR_MEMORY;
    }

    for (uint32_t d = d_start; d < d_end; d++) {
        const uint32_t j0 = d * alpha;
        const uint32_t j1 = (j0 + alpha < level) ? (j0 + alpha) : level;
        const uint32_t src_cnt = j1 - j0;
        uint32_t src_idx[BM_HOM_MAX_Q_LIMBS];
        uint32_t dst_idx[BM_HOM_MAX_TOTAL_LIMBS];
        uint32_t dst_slot[BM_HOM_MAX_TOTAL_LIMBS];
        for (uint32_t i = 0u; i < src_cnt; i++) src_idx[i] = j0 + i;
        uint32_t dst_cnt = 0u;
        for (uint32_t j = 0u; j < level; j++) {
            if (j >= j0 && j < j1) continue;
            dst_idx[dst_cnt] = j;
            dst_slot[dst_cnt] = j;
            dst_cnt++;
        }
        for (uint32_t k = 0u; k < K; k++) {
            dst_idx[dst_cnt] = L_full + k;
            dst_slot[dst_cnt] = level + k;
            dst_cnt++;
        }

        uint64_t *wd = w_digits_out + (size_t)(d - d_start) * active_m * n;
        // Copy in-digit limbs directly from c_ntt (reduced mod q_j)
        for (uint32_t j = j0; j < j1; j++) {
            const uint64_t q = hom->primes[j];
            const uint64_t mu = hom->mu[j];
            const uint32_t sm1 = hom->s_m1[j];
            const uint64_t *src = c_ntt + (size_t)j * n;
            uint64_t *dst = wd + (size_t)j * n;
            for (uint32_t i = 0u; i < n; i++) {
                const uint64_t v = src[i];
                dst[i] = v < q ? v : hom_mod_u64_barrett(v, q, mu, sm1);
            }
        }
        if (dst_cnt > 0u) {
            hom_bconv_plan plan;
            bm_hom_init_bconv_indexed(hom, src_idx, src_cnt, dst_idx, dst_cnt,
                                      &plan);
            hom_run_bconv_plan(&plan, c_coeff + (size_t)(j0 - limb0) * n,
                               tmp_ext, n, 0u, 1u, 2u, threads);
            // Scatter & NTT each extended limb into wd[dst_slot[k]]
            // Parallelize across dst_cnt limbs
            for (uint32_t k = 0u; k < dst_cnt; k++) {
                memcpy(wd + (size_t)dst_slot[k] * n, tmp_ext + (size_t)k * n,
                       (size_t)n * sizeof(uint64_t));
            }
            // NTT each destination prime (split into Q-before, Q-after, P ranges)
            if (j0 > 0u) {
                bm_hom_cpu_ntt_flat_range(hom, wd, wd, 0u, j0, 0u, j0, 0,
                                          threads);
            }
            if (j1 < level) {
                bm_hom_cpu_ntt_flat_range(hom, wd + (size_t)j1 * n,
                                          wd + (size_t)j1 * n, j1, level - j1,
                                          0u, level - j1, 0, threads);
            }
            if (K > 0u) {
                bm_hom_cpu_ntt_flat_range(hom, wd + (size_t)level * n,
                                          wd + (size_t)level * n, L_full, K, 0u,
                                          K, 0, threads);
            }
        }
    }

    free(tmp_ext);
    free(c_coeff);
    return BM_OK;
}

typedef struct hom_ks_acc_job {
    const bm_hom_context *hom;
    const uint64_t *w_digits; // n_digits * active_m * n
    const uint64_t *evk;      // full dnum * 2 * M_full * n
    uint64_t *acc0;           // active_m * n
    uint64_t *acc1;           // active_m * n
    uint32_t level;
    uint32_t d_start;
    uint32_t d_count;
    uint32_t galois_elt; // 1 = no permutation, else permute w_digits on read
    uint32_t parts;
} hom_ks_acc_job;

static void hom_ks_acc_worker(void *vctx, uint32_t part)
{
    const hom_ks_acc_job *J = (const hom_ks_acc_job *)vctx;
    const bm_hom_context *hom = J->hom;
    const uint32_t n = hom->ring_dim;
    const uint32_t L_full = hom->q_count;
    const uint32_t K = hom->p_count;
    const uint32_t M_full = hom->total_limbs;
    const uint32_t active_m = J->level + K;
    const uint32_t mask2n = (n << 1) - 1u;
    const uint32_t s = (uint32_t)(((uint64_t)active_m * part) / J->parts);
    const uint32_t e = (uint32_t)(((uint64_t)active_m * (part + 1u)) / J->parts);

    for (uint32_t slot = s; slot < e; slot++) {
        const uint32_t pi = (slot < J->level) ? slot : (L_full + (slot - J->level));
        const uint64_t q = hom->primes[pi];
        const uint64_t mu = hom->mu[pi];
        const uint32_t sm1 = hom->s_m1[pi];
        const uint32_t shhi = hom->sh_hi[pi];
        uint64_t *out0 = J->acc0 + (size_t)slot * n;
        uint64_t *out1 = J->acc1 + (size_t)slot * n;

        if (J->galois_elt == 1u) {
            for (uint32_t i = 0u; i < n; i++) {
                uint64_t s0 = 0ull, s1 = 0ull;
                for (uint32_t di = 0u; di < J->d_count; di++) {
                    const uint32_t d = J->d_start + di;
                    const uint64_t wv =
                        J->w_digits[((size_t)di * active_m + slot) * n + i];
                    const uint64_t *e0 =
                        J->evk + ((size_t)(2u * d) * M_full + pi) * n;
                    const uint64_t *e1 =
                        J->evk + ((size_t)(2u * d + 1u) * M_full + pi) * n;
                    uint64_t e0v = e0[i];
                    uint64_t e1v = e1[i];
                    if (e0v >= q) e0v = hom_mod_u64_barrett(e0v, q, mu, sm1);
                    if (e1v >= q) e1v = hom_mod_u64_barrett(e1v, q, mu, sm1);
                    const uint64_t p0 =
                        hom_mul_mod_barrett(wv, e0v, q, mu, sm1, shhi);
                    const uint64_t p1 =
                        hom_mul_mod_barrett(wv, e1v, q, mu, sm1, shhi);
                    s0 = hom_add_mod(s0, p0, q);
                    s1 = hom_add_mod(s1, p1, q);
                }
                out0[i] = s0;
                out1[i] = s1;
            }
        } else {
            for (uint32_t i = 0u; i < n; i++) {
                const uint32_t src_i =
                    hom_ntt_galois_src(i, J->galois_elt, hom->lg_n, mask2n);
                uint64_t s0 = 0ull, s1 = 0ull;
                for (uint32_t di = 0u; di < J->d_count; di++) {
                    const uint32_t d = J->d_start + di;
                    const uint64_t wv =
                        J->w_digits[((size_t)di * active_m + slot) * n + src_i];
                    const uint64_t *e0 =
                        J->evk + ((size_t)(2u * d) * M_full + pi) * n;
                    const uint64_t *e1 =
                        J->evk + ((size_t)(2u * d + 1u) * M_full + pi) * n;
                    uint64_t e0v = e0[i];
                    uint64_t e1v = e1[i];
                    if (e0v >= q) e0v = hom_mod_u64_barrett(e0v, q, mu, sm1);
                    if (e1v >= q) e1v = hom_mod_u64_barrett(e1v, q, mu, sm1);
                    const uint64_t p0 =
                        hom_mul_mod_barrett(wv, e0v, q, mu, sm1, shhi);
                    const uint64_t p1 =
                        hom_mul_mod_barrett(wv, e1v, q, mu, sm1, shhi);
                    s0 = hom_add_mod(s0, p0, q);
                    s1 = hom_add_mod(s1, p1, q);
                }
                out0[i] = s0;
                out1[i] = s1;
            }
        }
    }
}

// ModDown one polynomial acc (active_m = level + K limbs in NTT domain) from
// Q_level union P to Q_level in NTT domain, and optionally add `add_in` (level
// limbs) into `out` (level limbs).
static bm_status hom_cpu_moddown_poly(const bm_hom_context *hom,
                                      const uint64_t *acc,
                                      const uint64_t *add_in, uint64_t *out,
                                      uint32_t level, uint32_t threads)
{
    const uint32_t n = hom->ring_dim;
    const uint32_t L_full = hom->q_count;
    const uint32_t K = hom->p_count;
    uint64_t *p_coeff =
        (uint64_t *)hom_alloc_aligned((size_t)K * n * sizeof(uint64_t));
    if (p_coeff == NULL) return BM_ERR_MEMORY;

    // 1. INTT the K P-limbs
    bm_hom_cpu_ntt_flat_range(hom, acc + (size_t)level * n, p_coeff, L_full, K,
                              0u, K, 1, threads);

    // 2. Exact centered FastBConv from P (L_full..L_full+K-1) -> Q (0..level-1)
    hom_bconv_plan plan;
    if (level == L_full) {
        hom_run_bconv_plan(&hom->moddown_plan, p_coeff, out, n, 0u, 1u, 2u,
                           threads);
    } else {
        hom_init_bconv_plan(hom, L_full, K, 0u, level, &plan);
        hom_run_bconv_plan(&plan, p_coeff, out, n, 0u, 1u, 2u, threads);
    }
    free(p_coeff);

    // 3. Forward NTT on out (0..level-1)
    bm_hom_cpu_ntt_flat_range(hom, out, out, 0u, level, 0u, level, 0, threads);

    // 4. out_j = (acc_j - out_j) * P^-1 mod q_j (+ add_in_j if non-NULL)
    for (uint32_t j = 0u; j < level; j++) {
        const uint64_t q = hom->primes[j];
        const uint64_t pinv = hom->p_inv_q[j];
        const uint64_t pinv_sh = hom->p_inv_q_sh[j];
        const uint64_t *aj = acc + (size_t)j * n;
        uint64_t *oj = out + (size_t)j * n;
        if (add_in != NULL) {
            const uint64_t *bj = add_in + (size_t)j * n;
            for (uint32_t i = 0u; i < n; i++) {
                const uint64_t d = hom_sub_mod(aj[i], oj[i], q);
                const uint64_t r = hom_mul_shoup(d, pinv, pinv_sh, q);
                oj[i] = hom_add_mod(r, bj[i], q);
            }
        } else {
            for (uint32_t i = 0u; i < n; i++) {
                const uint64_t d = hom_sub_mod(aj[i], oj[i], q);
                oj[i] = hom_mul_shoup(d, pinv, pinv_sh, q);
            }
        }
    }
    return BM_OK;
}

// Helper exported for HETERO single-ciphertext digit split: runs ModUp + evk
// inner product for digits [d0, d1) on an NTT polynomial c_ntt into acc0/acc1.
HOM_HIDDEN bm_status bm_hom_cpu_ks_digits(const bm_hom_context *hom,
                                          const uint64_t *c_ntt,
                                          const uint64_t *evk, uint32_t level,
                                          uint32_t d0, uint32_t d1,
                                          uint32_t galois_elt, uint64_t *acc0,
                                          uint64_t *acc1, uint32_t threads)
{
    const uint32_t n = hom->ring_dim;
    const uint32_t K = hom->p_count;
    const uint32_t active_m = level + K;
    const uint32_t d_cnt = d1 - d0;
    if (d_cnt == 0u) {
        memset(acc0, 0, (size_t)active_m * n * sizeof(uint64_t));
        memset(acc1, 0, (size_t)active_m * n * sizeof(uint64_t));
        return BM_OK;
    }
    uint64_t *w_digits = (uint64_t *)hom_alloc_aligned(
        (size_t)d_cnt * active_m * n * sizeof(uint64_t));
    if (w_digits == NULL) return BM_ERR_MEMORY;
    bm_status st =
        hom_cpu_modup_single(hom, c_ntt, level, d0, d1, w_digits, threads);
    if (st != BM_OK) {
        free(w_digits);
        return st;
    }
    uint32_t parts = threads < active_m ? threads : active_m;
    if (parts == 0u) parts = 1u;
    hom_ks_acc_job job = {hom,   w_digits, evk,        acc0, acc1,
                          level, d0,       d_cnt,      galois_elt, parts};
    if (parts == 1u) hom_ks_acc_worker(&job, 0u);
    else bm_sme_pool_run(hom_ks_acc_worker, &job, parts);
    free(w_digits);
    return BM_OK;
}

static bm_status hom_cpu_mul_relin_one(const bm_hom_context *hom,
                                       const uint64_t *ct_a,
                                       const uint64_t *ct_b,
                                       const uint64_t *evk_relin,
                                       uint64_t *ct_out, uint32_t level,
                                       uint32_t flags, uint32_t threads)
{
    const uint32_t n = hom->ring_dim;
    const uint32_t K = hom->p_count;
    const uint32_t active_m = level + K;
    const uint32_t alpha = hom->digit_size;
    const uint32_t active_dnum = (level + alpha - 1u) / alpha;
    const size_t poly_w = (size_t)level * n;

    uint64_t *t0 = (uint64_t *)hom_alloc_aligned(poly_w * sizeof(uint64_t));
    uint64_t *t1 = (uint64_t *)hom_alloc_aligned(poly_w * sizeof(uint64_t));
    uint64_t *t2 = (uint64_t *)hom_alloc_aligned(poly_w * sizeof(uint64_t));
    uint64_t *acc0 =
        (uint64_t *)hom_alloc_aligned((size_t)active_m * n * sizeof(uint64_t));
    uint64_t *acc1 =
        (uint64_t *)hom_alloc_aligned((size_t)active_m * n * sizeof(uint64_t));
    if (!t0 || !t1 || !t2 || !acc0 || !acc1) {
        free(t0);
        free(t1);
        free(t2);
        free(acc0);
        free(acc1);
        return BM_ERR_MEMORY;
    }

    const uint64_t *a0 = ct_a;
    const uint64_t *a1 = ct_a + poly_w;
    const uint64_t *b0 = ct_b;
    const uint64_t *b1 = ct_b + poly_w;

    // Tensor product: (a0*b0, a0*b1 + a1*b0, a1*b1) mod q_j
    for (uint32_t j = 0u; j < level; j++) {
        const uint64_t q = hom->primes[j];
        const uint64_t mu = hom->mu[j];
        const uint32_t sm1 = hom->s_m1[j];
        const uint32_t shhi = hom->sh_hi[j];
        const size_t o = (size_t)j * n;
        for (uint32_t i = 0u; i < n; i++) {
            uint64_t va0 = a0[o + i], va1 = a1[o + i];
            uint64_t vb0 = b0[o + i], vb1 = b1[o + i];
            if (va0 >= q) va0 = hom_mod_u64_barrett(va0, q, mu, sm1);
            if (va1 >= q) va1 = hom_mod_u64_barrett(va1, q, mu, sm1);
            if (vb0 >= q) vb0 = hom_mod_u64_barrett(vb0, q, mu, sm1);
            if (vb1 >= q) vb1 = hom_mod_u64_barrett(vb1, q, mu, sm1);
            t0[o + i] = hom_mul_mod_barrett(va0, vb0, q, mu, sm1, shhi);
            const uint64_t p01 =
                hom_mul_mod_barrett(va0, vb1, q, mu, sm1, shhi);
            const uint64_t p10 =
                hom_mul_mod_barrett(va1, vb0, q, mu, sm1, shhi);
            t1[o + i] = hom_add_mod(p01, p10, q);
            t2[o + i] = hom_mul_mod_barrett(va1, vb1, q, mu, sm1, shhi);
        }
    }

    bm_status st = bm_hom_cpu_ks_digits(hom, t2, evk_relin, level, 0u,
                                        active_dnum, 1u, acc0, acc1, threads);
    if (st == BM_OK) {
        if ((flags & BM_HOM_FLAG_RESCALE) != 0u) {
            uint64_t *tmp_ct =
                (uint64_t *)hom_alloc_aligned(2u * poly_w * sizeof(uint64_t));
            if (tmp_ct == NULL) {
                st = BM_ERR_MEMORY;
            } else {
                st = hom_cpu_moddown_poly(hom, acc0, t0, tmp_ct, level,
                                          threads);
                if (st == BM_OK) {
                    st = hom_cpu_moddown_poly(hom, acc1, t1, tmp_ct + poly_w,
                                              level, threads);
                }
                if (st == BM_OK) {
                    const int cent =
                        ((flags & BM_HOM_FLAG_CENTERED) != 0u) ? 1 : 0;
                    st = bm_hom_cpu_rescale_range(hom, tmp_ct, ct_out, level,
                                                  0u, 2u, cent, threads);
                }
                free(tmp_ct);
            }
        } else {
            st = hom_cpu_moddown_poly(hom, acc0, t0, ct_out, level, threads);
            if (st == BM_OK) {
                st = hom_cpu_moddown_poly(hom, acc1, t1, ct_out + poly_w, level,
                                          threads);
            }
        }
    }
    free(t0);
    free(t1);
    free(t2);
    free(acc0);
    free(acc1);
    return st;
}

HOM_HIDDEN bm_status bm_hom_cpu_mul_relin_range(
    const bm_hom_context *hom, const uint64_t *ct_a, const uint64_t *ct_b,
    const uint64_t *evk_relin, uint64_t *ct_out, uint32_t level, uint32_t b0,
    uint32_t b1, uint32_t flags, uint32_t threads)
{
    const uint32_t n = hom->ring_dim;
    const uint32_t out_l =
        ((flags & BM_HOM_FLAG_RESCALE) != 0u) ? (level - 1u) : level;
    const size_t in_stride = (size_t)2u * level * n;
    const size_t out_stride = (size_t)2u * out_l * n;
    for (uint32_t b = b0; b < b1; b++) {
        bm_status st = hom_cpu_mul_relin_one(
            hom, ct_a + (size_t)b * in_stride, ct_b + (size_t)b * in_stride,
            evk_relin, ct_out + (size_t)b * out_stride, level, flags, threads);
        if (st != BM_OK) return st;
    }
    return BM_OK;
}

bm_status bm_cpu_hom_mul_relin_u64(const bm_hom_context *hom,
                                   const uint64_t *ct_a, const uint64_t *ct_b,
                                   const uint64_t *evk_relin, uint64_t *ct_out,
                                   uint32_t batch, uint32_t level,
                                   const bm_hom_params *params,
                                   bm_hom_info *info)
{
    if (hom == NULL || ct_a == NULL || ct_b == NULL || evk_relin == NULL ||
        ct_out == NULL || batch == 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed = BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED;
    bm_status pst = bm_hom_params_check(params, allowed);
    if (pst != BM_OK) return pst;
    const uint32_t flags = (params != NULL) ? params->flags : 0u;
    const int do_res = (flags & BM_HOM_FLAG_RESCALE) != 0u;
    if ((flags & BM_HOM_FLAG_CENTERED) != 0u && !do_res) return BM_ERR_ARG;
    if (hom->p_count == 0u || batch > BM_HOM_MAX_BATCH || level == 0u ||
        level > hom->q_count || (do_res && level < 2u)) {
        return BM_ERR_RANGE;
    }
    const uint32_t out_l = do_res ? (level - 1u) : level;
    uint64_t in_b = 0ull, out_b = 0ull, evk_b = 0ull;
    if (hom_mul_u64_ovf((uint64_t)batch * 2ull * level,
                        (uint64_t)hom->ring_dim * 8ull, &in_b) ||
        hom_mul_u64_ovf((uint64_t)batch * 2ull * out_l,
                        (uint64_t)hom->ring_dim * 8ull, &out_b) ||
        hom_mul_u64_ovf((uint64_t)hom->dnum * 2ull * hom->total_limbs,
                        (uint64_t)hom->ring_dim * 8ull, &evk_b) ||
        in_b > BM_HOM_MAX_BYTES || evk_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (hom_ranges_overlap(ct_out, (size_t)out_b, ct_a, (size_t)in_b) ||
        hom_ranges_overlap(ct_out, (size_t)out_b, ct_b, (size_t)in_b) ||
        hom_ranges_overlap(ct_out, (size_t)out_b, evk_relin, (size_t)evk_b)) {
        return BM_ERR_ARG;
    }
    const uint32_t nt = bm_hom_resolve_threads(params);
    bm_status st = bm_hom_cpu_mul_relin_range(hom, ct_a, ct_b, evk_relin,
                                              ct_out, level, 0u, batch, flags,
                                              nt);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->out_level = out_l;
        info->ops = hom->ring_dim;
        info->bytes_in = in_b * 2ull + evk_b;
        info->bytes_out = out_b;
    }
    return st;
}

static bm_status hom_cpu_rotate_one(const bm_hom_context *hom,
                                    const uint64_t *ct_in,
                                    const uint64_t *evk_rot, uint64_t *ct_out,
                                    uint32_t level, uint32_t galois_elt,
                                    uint32_t threads)
{
    const uint32_t n = hom->ring_dim;
    const size_t poly_w = (size_t)level * n;
    if (galois_elt == 1u) {
        for (uint32_t p = 0u; p < 2u; p++) {
            for (uint32_t j = 0u; j < level; j++) {
                const uint64_t q = hom->primes[j];
                const uint64_t mu = hom->mu[j];
                const uint32_t sm1 = hom->s_m1[j];
                const uint64_t *src = ct_in + (size_t)p * poly_w + (size_t)j * n;
                uint64_t *dst = ct_out + (size_t)p * poly_w + (size_t)j * n;
                for (uint32_t i = 0u; i < n; i++) {
                    const uint64_t v = src[i];
                    dst[i] = v < q ? v : hom_mod_u64_barrett(v, q, mu, sm1);
                }
            }
        }
        return BM_OK;
    }

    const uint32_t K = hom->p_count;
    const uint32_t active_m = level + K;
    const uint32_t alpha = hom->digit_size;
    const uint32_t active_dnum = (level + alpha - 1u) / alpha;
    const uint32_t mask2n = (n << 1) - 1u;

    uint64_t *c0_rot = (uint64_t *)hom_alloc_aligned(poly_w * sizeof(uint64_t));
    uint64_t *c1_rot = (uint64_t *)hom_alloc_aligned(poly_w * sizeof(uint64_t));
    uint64_t *acc0 =
        (uint64_t *)hom_alloc_aligned((size_t)active_m * n * sizeof(uint64_t));
    uint64_t *acc1 =
        (uint64_t *)hom_alloc_aligned((size_t)active_m * n * sizeof(uint64_t));
    if (!c0_rot || !c1_rot || !acc0 || !acc1) {
        free(c0_rot);
        free(c1_rot);
        free(acc0);
        free(acc1);
        return BM_ERR_MEMORY;
    }

    const uint64_t *s0 = ct_in;
    const uint64_t *s1 = ct_in + poly_w;
    for (uint32_t j = 0u; j < level; j++) {
        const uint64_t q = hom->primes[j];
        const uint64_t mu = hom->mu[j];
        const uint32_t sm1 = hom->s_m1[j];
        const size_t o = (size_t)j * n;
        for (uint32_t k = 0u; k < n; k++) {
            const uint32_t sk =
                hom_ntt_galois_src(k, galois_elt, hom->lg_n, mask2n);
            uint64_t v0 = s0[o + sk];
            uint64_t v1 = s1[o + sk];
            if (v0 >= q) v0 = hom_mod_u64_barrett(v0, q, mu, sm1);
            if (v1 >= q) v1 = hom_mod_u64_barrett(v1, q, mu, sm1);
            c0_rot[o + k] = v0;
            c1_rot[o + k] = v1;
        }
    }

    bm_status st = bm_hom_cpu_ks_digits(hom, c1_rot, evk_rot, level, 0u,
                                        active_dnum, 1u, acc0, acc1, threads);
    if (st == BM_OK) {
        st = hom_cpu_moddown_poly(hom, acc0, c0_rot, ct_out, level, threads);
    }
    if (st == BM_OK) {
        st = hom_cpu_moddown_poly(hom, acc1, NULL, ct_out + poly_w, level,
                                  threads);
    }
    free(c0_rot);
    free(c1_rot);
    free(acc0);
    free(acc1);
    return st;
}

HOM_HIDDEN bm_status bm_hom_cpu_rotate_range(
    const bm_hom_context *hom, const uint64_t *ct_in, const uint64_t *evk_rot,
    uint64_t *ct_out, uint32_t level, uint32_t galois_elt, uint32_t b0,
    uint32_t b1, uint32_t threads)
{
    const size_t stride = (size_t)2u * level * hom->ring_dim;
    for (uint32_t b = b0; b < b1; b++) {
        bm_status st = hom_cpu_rotate_one(
            hom, ct_in + (size_t)b * stride, evk_rot,
            ct_out + (size_t)b * stride, level, galois_elt, threads);
        if (st != BM_OK) return st;
    }
    return BM_OK;
}

bm_status bm_cpu_hom_rotate_u64(const bm_hom_context *hom,
                                const uint64_t *ct_in, const uint64_t *evk_rot,
                                uint64_t *ct_out, uint32_t batch,
                                uint32_t level, uint32_t galois_elt,
                                const bm_hom_params *params, bm_hom_info *info)
{
    if (hom == NULL || ct_in == NULL || evk_rot == NULL || ct_out == NULL ||
        batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_hom_params_check(params, BM_HOM_FLAG_NONE);
    if (pst != BM_OK) return pst;
    if (hom->p_count == 0u || batch > BM_HOM_MAX_BATCH || level == 0u ||
        level > hom->q_count || (galois_elt & 1u) == 0u ||
        galois_elt >= (hom->ring_dim << 1)) {
        return BM_ERR_RANGE;
    }
    uint64_t ct_b = 0ull, evk_b = 0ull;
    if (hom_mul_u64_ovf((uint64_t)batch * 2ull * level,
                        (uint64_t)hom->ring_dim * 8ull, &ct_b) ||
        hom_mul_u64_ovf((uint64_t)hom->dnum * 2ull * hom->total_limbs,
                        (uint64_t)hom->ring_dim * 8ull, &evk_b) ||
        ct_b > BM_HOM_MAX_BYTES || evk_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (hom_ranges_overlap(ct_out, (size_t)ct_b, ct_in, (size_t)ct_b) ||
        hom_ranges_overlap(ct_out, (size_t)ct_b, evk_rot, (size_t)evk_b)) {
        return BM_ERR_ARG;
    }
    const uint32_t nt = bm_hom_resolve_threads(params);
    bm_status st = bm_hom_cpu_rotate_range(hom, ct_in, evk_rot, ct_out, level,
                                           galois_elt, 0u, batch, nt);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->out_level = level;
        info->ops = hom->ring_dim;
        info->bytes_in = ct_b + evk_b;
        info->bytes_out = ct_b;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 4A & 4B: Baremetal FP64 CKKS Canonical Embedding Encode & Decode
// ---------------------------------------------------------------------------

// Pure baremetal iterative radix-2 DIT FFT on length S = N/2 (zero vDSP).
// sign == +1 computes sum_k v[k] * exp(+2pi i k q / S) (CKKS decode)
// sign == -1 computes sum_q V[q] * exp(-2pi i k q / S) (CKKS encode, unscaled)
static void hom_fft_f64(const bm_hom_context *hom, double *re, double *im,
                        int sign)
{
    const uint32_t S = hom->ring_dim >> 1;
    const uint32_t lg_s = hom->lg_n - 1u;
    for (uint32_t i = 0u; i < S; i++) {
        const uint32_t j = hom_bitrev_u32(i, lg_s);
        if (i < j) {
            const double tr = re[i];
            re[i] = re[j];
            re[j] = tr;
            const double ti = im[i];
            im[i] = im[j];
            im[j] = ti;
        }
    }
    const double *tw_r = hom->fft_re;
    const double *tw_i = hom->fft_im;
    const double sgn = (sign >= 0) ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= S; len <<= 1) {
        const uint32_t half = len >> 1;
        for (uint32_t i = 0u; i < S; i += len) {
            for (uint32_t j = 0u; j < half; j++) {
                const double wr = tw_r[half + j];
                const double wi = sgn * tw_i[half + j];
                const double xr = re[i + j + half];
                const double xi = im[i + j + half];
                const double vr = fma(wr, xr, -wi * xi);
                const double vi = fma(wr, xi, wi * xr);
                const double ur = re[i + j];
                const double ui = im[i + j];
                re[i + j] = ur + vr;
                im[i + j] = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
            }
        }
    }
}

typedef struct hom_ckks_enc_job {
    const bm_hom_context *hom;
    const double *slots;
    uint64_t *pt_out;
    uint32_t level;
    double scale;
    uint32_t b0;
    uint32_t b1;
    int ntt_out;
    uint32_t parts;
    _Atomic int err_code; // 0 = OK, 1 = NONFINITE, 2 = RANGE, 3 = MEMORY
} hom_ckks_enc_job;

static void hom_ckks_enc_record_err(_Atomic int *slot, int e)
{
    int cur = atomic_load_explicit(slot, memory_order_relaxed);
    while (cur != 1) { // NONFINITE outranks RANGE, MEMORY outranks OK
        if (cur == e) break;
        if (cur == 3 && e == 2) break;
        if (atomic_compare_exchange_weak_explicit(slot, &cur, e,
                                                  memory_order_relaxed,
                                                  memory_order_relaxed)) {
            break;
        }
    }
}

static void hom_ckks_enc_worker(void *vctx, uint32_t part)
{
    hom_ckks_enc_job *J = (hom_ckks_enc_job *)vctx;
    const bm_hom_context *hom = J->hom;
    const uint32_t n = hom->ring_dim;
    const uint32_t S = n >> 1;
    const uint32_t cnt = J->b1 - J->b0;
    const uint32_t s = (uint32_t)(((uint64_t)cnt * part) / J->parts);
    const uint32_t e = (uint32_t)(((uint64_t)cnt * (part + 1u)) / J->parts);
    if (s >= e) return;

    double *re = (double *)hom_alloc_aligned((size_t)S * sizeof(double));
    double *im = (double *)hom_alloc_aligned((size_t)S * sizeof(double));
    int64_t *coeff = (int64_t *)hom_alloc_aligned((size_t)n * sizeof(int64_t));
    if (!re || !im || !coeff) {
        free(re);
        free(im);
        free(coeff);
        hom_ckks_enc_record_err(&J->err_code, 3);
        return;
    }

    const double inv_s = 1.0 / (double)S;
    const double max_coeff = (double)((int64_t)1ll << 61);
    for (uint32_t bi = s; bi < e; bi++) {
        const uint32_t b = J->b0 + bi;
        const double *in_b = J->slots + (size_t)b * n;
        int nonfin = 0;
        for (uint32_t j = 0u; j < S; j++) {
            const double zr = in_b[2u * j];
            const double zi = in_b[2u * j + 1u];
            if (!isfinite(zr) || !isfinite(zi)) {
                nonfin = 1;
                break;
            }
            const uint32_t q = hom->rot_q[j];
            re[q] = zr;
            im[q] = zi;
        }
        if (nonfin) {
            hom_ckks_enc_record_err(&J->err_code, 1);
            continue;
        }
        hom_fft_f64(hom, re, im, -1);
        int range_bad = 0;
        for (uint32_t k = 0u; k < S; k++) {
            const double vr = re[k] * inv_s;
            const double vi = im[k] * inv_s;
            const double cr = hom->twist_re[k];
            const double ci = -hom->twist_im[k];
            const double ur = fma(vr, cr, -vi * ci) * J->scale;
            const double ui = fma(vr, ci, vi * cr) * J->scale;
            if (!isfinite(ur) || !isfinite(ui)) {
                nonfin = 1;
                break;
            }
            if (fabs(ur) > max_coeff || fabs(ui) > max_coeff) {
                range_bad = 1;
            } else {
                coeff[k] = (int64_t)llround(ur);
                coeff[k + S] = (int64_t)llround(ui);
            }
        }
        if (nonfin) {
            hom_ckks_enc_record_err(&J->err_code, 1);
            continue;
        }
        if (range_bad) {
            hom_ckks_enc_record_err(&J->err_code, 2);
            continue;
        }
        uint64_t *out_b = J->pt_out + (size_t)b * J->level * n;
        for (uint32_t j = 0u; j < J->level; j++) {
            const uint64_t q = hom->primes[j];
            const uint64_t mu = hom->mu[j];
            const uint32_t sm1 = hom->s_m1[j];
            uint64_t *dst = out_b + (size_t)j * n;
            for (uint32_t i = 0u; i < n; i++) {
                const int64_t cv = coeff[i];
                if (cv >= 0) {
                    const uint64_t u = (uint64_t)cv;
                    dst[i] = u < q ? u : hom_mod_u64_barrett(u, q, mu, sm1);
                } else {
                    const uint64_t u = (uint64_t)(-cv);
                    const uint64_t r =
                        u < q ? u : hom_mod_u64_barrett(u, q, mu, sm1);
                    dst[i] = (r == 0ull) ? 0ull : (q - r);
                }
            }
            if (J->ntt_out) hom_ntt_fwd_poly(hom, j, dst);
        }
    }
    free(re);
    free(im);
    free(coeff);
}

HOM_HIDDEN bm_status bm_hom_cpu_ckks_encode_range(
    const bm_hom_context *hom, const double *slots_re_im, uint64_t *pt_out,
    uint32_t level, double scale, uint32_t b0, uint32_t b1, int ntt_out,
    uint32_t threads)
{
    const uint32_t cnt = b1 - b0;
    if (cnt == 0u) return BM_OK;
    uint32_t parts = threads < cnt ? threads : cnt;
    if (parts == 0u) parts = 1u;
    hom_ckks_enc_job job = {hom,     slots_re_im, pt_out, level, scale,
                            b0,      b1,          ntt_out, parts, 0};
    if (parts == 1u) hom_ckks_enc_worker(&job, 0u);
    else bm_sme_pool_run(hom_ckks_enc_worker, &job, parts);
    const int ec = atomic_load(&job.err_code);
    if (ec == 1) return BM_ERR_NONFINITE;
    if (ec == 2) return BM_ERR_RANGE;
    if (ec == 3) return BM_ERR_MEMORY;
    return BM_OK;
}

bm_status bm_cpu_hom_ckks_encode_f64(const bm_hom_context *hom,
                                     const double *slots_re_im,
                                     uint64_t *pt_out, uint32_t batch,
                                     uint32_t level, double scale,
                                     const bm_hom_params *params,
                                     bm_hom_info *info)
{
    if (hom == NULL || slots_re_im == NULL || pt_out == NULL || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_hom_params_check(params, BM_HOM_FLAG_NTT_OUT);
    if (pst != BM_OK) return pst;
    if (!isfinite(scale)) return BM_ERR_NONFINITE;
    if (scale <= 0.0 || batch > BM_HOM_MAX_BATCH || level == 0u ||
        level > hom->q_count) {
        return BM_ERR_RANGE;
    }
    uint64_t in_b = 0ull, out_b = 0ull;
    if (hom_mul_u64_ovf((uint64_t)batch, (uint64_t)hom->ring_dim * 8ull, &in_b) ||
        hom_mul_u64_ovf((uint64_t)batch * level, (uint64_t)hom->ring_dim * 8ull,
                        &out_b) ||
        out_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (hom_ranges_overlap(slots_re_im, (size_t)in_b, pt_out, (size_t)out_b)) {
        return BM_ERR_ARG;
    }
    const int ntt_out =
        (params != NULL && (params->flags & BM_HOM_FLAG_NTT_OUT) != 0u) ? 1 : 0;
    const uint32_t nt = bm_hom_resolve_threads(params);
    bm_status st = bm_hom_cpu_ckks_encode_range(
        hom, slots_re_im, pt_out, level, scale, 0u, batch, ntt_out, nt);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->out_level = level;
        info->ops = hom->ring_dim;
        info->out_scale = scale;
        info->bytes_in = in_b;
        info->bytes_out = out_b;
    }
    return st;
}

// Reconstruct exact centered integer in (-Q_level/2, Q_level/2] as IEEE double
// using Garner mixed-radix sign check + exact positive accumulation (no huge
// modulus cancellation even when Q_level ~ 2^1800!).
static double hom_rns_centered_to_f64(const bm_hom_context *hom,
                                      const uint64_t *a_limbs, uint32_t level,
                                      const uint64_t *g_inv)
{
    if (level == 1u) {
        const uint64_t q0 = hom->primes[0];
        const uint64_t v = a_limbs[0];
        const uint64_t half = (q0 - 1ull) >> 1;
        return (v <= half) ? (double)v : -(double)(q0 - v);
    }
    uint64_t c[BM_HOM_MAX_Q_LIMBS];
    for (uint32_t i = 0u; i < level; i++) {
        uint64_t x = a_limbs[i];
        const uint64_t qi = hom->primes[i];
        for (uint32_t j = 0u; j < i; j++) {
            const uint64_t cj = c[j] % qi;
            const uint64_t d = hom_sub_mod(x, cj, qi);
            x = hom_mul_mod_u128(d, g_inv[j * level + i], qi);
        }
        c[i] = x;
    }
    int is_neg = 0;
    for (uint32_t i = level; i > 0u; i--) {
        const uint64_t half = (hom->primes[i - 1u] - 1ull) >> 1;
        if (c[i - 1u] > half) {
            is_neg = 1;
            break;
        }
        if (c[i - 1u] < half) break;
    }
    if (is_neg) {
        uint64_t neg_a[BM_HOM_MAX_Q_LIMBS];
        for (uint32_t i = 0u; i < level; i++) {
            const uint64_t qi = hom->primes[i];
            neg_a[i] = (a_limbs[i] == 0ull) ? 0ull : (qi - a_limbs[i]);
        }
        for (uint32_t i = 0u; i < level; i++) {
            uint64_t x = neg_a[i];
            const uint64_t qi = hom->primes[i];
            for (uint32_t j = 0u; j < i; j++) {
                const uint64_t cj = c[j] % qi;
                const uint64_t d = hom_sub_mod(x, cj, qi);
                x = hom_mul_mod_u128(d, g_inv[j * level + i], qi);
            }
            c[i] = x;
        }
    }
    // Find highest non-zero mixed-radix digit and accumulate in double
    double acc = 0.0;
    for (uint32_t i = level; i > 0u; i--) {
        acc = acc * (double)hom->primes[i - 1u] + (double)c[i - 1u];
    }
    return is_neg ? -acc : acc;
}

typedef struct hom_ckks_dec_job {
    const bm_hom_context *hom;
    const uint64_t *pt_in;
    double *slots_out;
    const uint64_t *g_inv;
    uint32_t level;
    double scale;
    uint32_t b0;
    uint32_t b1;
    int ntt_in;
    uint32_t parts;
    _Atomic int err_code;
} hom_ckks_dec_job;

static void hom_ckks_dec_worker(void *vctx, uint32_t part)
{
    hom_ckks_dec_job *J = (hom_ckks_dec_job *)vctx;
    const bm_hom_context *hom = J->hom;
    const uint32_t n = hom->ring_dim;
    const uint32_t S = n >> 1;
    const uint32_t cnt = J->b1 - J->b0;
    const uint32_t s = (uint32_t)(((uint64_t)cnt * part) / J->parts);
    const uint32_t e = (uint32_t)(((uint64_t)cnt * (part + 1u)) / J->parts);
    if (s >= e) return;

    double *re = (double *)hom_alloc_aligned((size_t)S * sizeof(double));
    double *im = (double *)hom_alloc_aligned((size_t)S * sizeof(double));
    uint64_t *poly =
        (uint64_t *)hom_alloc_aligned((size_t)J->level * n * sizeof(uint64_t));
    if (!re || !im || !poly) {
        free(re);
        free(im);
        free(poly);
        atomic_store(&J->err_code, 3);
        return;
    }

    const double inv_scale = 1.0 / J->scale;
    const int use_div = !isfinite(inv_scale) || inv_scale == 0.0;
    uint64_t a_lo[BM_HOM_MAX_Q_LIMBS], a_hi[BM_HOM_MAX_Q_LIMBS];
    for (uint32_t bi = s; bi < e; bi++) {
        const uint32_t b = J->b0 + bi;
        const uint64_t *in_b = J->pt_in + (size_t)b * J->level * n;
        for (uint32_t j = 0u; j < J->level; j++) {
            const uint64_t q = hom->primes[j];
            const uint64_t mu = hom->mu[j];
            const uint32_t sm1 = hom->s_m1[j];
            const uint64_t *src = in_b + (size_t)j * n;
            uint64_t *dst = poly + (size_t)j * n;
            for (uint32_t i = 0u; i < n; i++) {
                const uint64_t v = src[i];
                dst[i] = v < q ? v : hom_mod_u64_barrett(v, q, mu, sm1);
            }
            if (J->ntt_in) hom_ntt_inv_poly(hom, j, dst);
        }
        for (uint32_t k = 0u; k < S; k++) {
            for (uint32_t j = 0u; j < J->level; j++) {
                a_lo[j] = poly[(size_t)j * n + k];
                a_hi[j] = poly[(size_t)j * n + k + S];
            }
            const double raw_r =
                hom_rns_centered_to_f64(hom, a_lo, J->level, J->g_inv);
            const double raw_i =
                hom_rns_centered_to_f64(hom, a_hi, J->level, J->g_inv);
            const double mr =
                use_div ? (raw_r / J->scale) : (raw_r * inv_scale);
            const double mi =
                use_div ? (raw_i / J->scale) : (raw_i * inv_scale);
            const double cr = hom->twist_re[k];
            const double ci = hom->twist_im[k];
            re[k] = fma(mr, cr, -mi * ci);
            im[k] = fma(mr, ci, mi * cr);
        }
        hom_fft_f64(hom, re, im, +1);
        double *out_b = J->slots_out + (size_t)b * n;
        int nonfin = 0;
        for (uint32_t j = 0u; j < S; j++) {
            const uint32_t q = hom->rot_q[j];
            const double zr = re[q];
            const double zi = im[q];
            if (!isfinite(zr) || !isfinite(zi)) nonfin = 1;
            out_b[2u * j] = zr;
            out_b[2u * j + 1u] = zi;
        }
        if (nonfin) atomic_store(&J->err_code, 1);
    }
    free(re);
    free(im);
    free(poly);
}

HOM_HIDDEN bm_status bm_hom_cpu_ckks_decode_range(
    const bm_hom_context *hom, const uint64_t *pt_in, double *slots_out,
    uint32_t level, double scale, uint32_t b0, uint32_t b1, int ntt_in,
    uint32_t threads)
{
    const uint32_t cnt = b1 - b0;
    if (cnt == 0u) return BM_OK;
    uint64_t g_inv[BM_HOM_MAX_Q_LIMBS * BM_HOM_MAX_Q_LIMBS];
    memset(g_inv, 0, sizeof g_inv);
    for (uint32_t i = 0u; i < level; i++) {
        for (uint32_t j = i + 1u; j < level; j++) {
            g_inv[i * level + j] =
                hom_inv_mod_u64(hom->primes[i] % hom->primes[j], hom->primes[j]);
        }
    }
    uint32_t parts = threads < cnt ? threads : cnt;
    if (parts == 0u) parts = 1u;
    hom_ckks_dec_job job = {hom,   pt_in, slots_out, g_inv, level,
                            scale, b0,    b1,        ntt_in, parts, 0};
    if (parts == 1u) hom_ckks_dec_worker(&job, 0u);
    else bm_sme_pool_run(hom_ckks_dec_worker, &job, parts);
    const int ec = atomic_load(&job.err_code);
    if (ec == 1) return BM_ERR_NONFINITE;
    if (ec == 3) return BM_ERR_MEMORY;
    return BM_OK;
}

bm_status bm_cpu_hom_ckks_decode_f64(const bm_hom_context *hom,
                                     const uint64_t *pt_in,
                                     double *slots_re_im, uint32_t batch,
                                     uint32_t level, double scale,
                                     const bm_hom_params *params,
                                     bm_hom_info *info)
{
    if (hom == NULL || pt_in == NULL || slots_re_im == NULL || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_hom_params_check(params, BM_HOM_FLAG_NTT_IN);
    if (pst != BM_OK) return pst;
    if (!isfinite(scale)) return BM_ERR_NONFINITE;
    if (scale <= 0.0 || batch > BM_HOM_MAX_BATCH || level == 0u ||
        level > hom->q_count) {
        return BM_ERR_RANGE;
    }
    uint64_t in_b = 0ull, out_b = 0ull;
    if (hom_mul_u64_ovf((uint64_t)batch * level,
                        (uint64_t)hom->ring_dim * 8ull, &in_b) ||
        hom_mul_u64_ovf((uint64_t)batch, (uint64_t)hom->ring_dim * 8ull,
                        &out_b) ||
        in_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (hom_ranges_overlap(pt_in, (size_t)in_b, slots_re_im, (size_t)out_b)) {
        return BM_ERR_ARG;
    }
    const int ntt_in =
        (params != NULL && (params->flags & BM_HOM_FLAG_NTT_IN) != 0u) ? 1 : 0;
    const uint32_t nt = bm_hom_resolve_threads(params);
    bm_status st = bm_hom_cpu_ckks_decode_range(hom, pt_in, slots_re_im, level,
                                                scale, 0u, batch, ntt_in, nt);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->out_level = level;
        info->ops = hom->ring_dim;
        info->out_scale = scale;
        info->bytes_in = in_b;
        info->bytes_out = out_b;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 4C: Encrypted Chebyshev Polynomial Evaluation (Paterson-Stockmeyer)
// ---------------------------------------------------------------------------

typedef struct hom_ps_plan {
    uint32_t degree;
    uint32_t n_leaves; // 1 (D<=3), 2 (D<=7), 4 (D<=15), 8 (D<=31)
    double s0, s2, s3, s4, s8, s16;
    double leaf_c[8][4]; // leaf_c[b][0..3] for 1, T1, T2, T3
    double out_scale;
    uint32_t out_level;
} hom_ps_plan;

static void hom_cheb_div_pow2(const double *p, uint32_t len, uint32_t M,
                              double *lo, double *hi)
{
    for (uint32_t i = 0u; i < M; i++) {
        lo[i] = p[i];
        hi[i] = 0.0;
    }
    if (M < len) hi[0] = p[M];
    for (uint32_t k = M + 1u; k < len; k++) {
        hi[k - M] = 2.0 * p[k];
        lo[2u * M - k] -= p[k];
    }
}

HOM_HIDDEN void bm_hom_build_ps_plan(const bm_hom_context *hom, uint32_t level,
                                     double in_scale, const double *coeffs,
                                     uint32_t degree, hom_ps_plan *P)
{
    memset(P, 0, sizeof *P);
    P->degree = degree;
    P->s0 = (in_scale > 0.0) ? in_scale : hom->default_scale;
    P->out_level = bm_hom_eval_poly_out_level(level, degree);
    P->out_scale = bm_hom_eval_poly_out_scale(hom, level, P->s0, degree);
    if (degree <= 1u) {
        P->n_leaves = 1u;
        P->leaf_c[0][0] = coeffs[0];
        if (degree == 1u) P->leaf_c[0][1] = coeffs[1];
        return;
    }
    P->s2 = (P->s0 * P->s0) / (double)hom->primes[level - 1u];
    P->s3 = (P->s2 * P->s0) / (double)hom->primes[level - 2u];
    P->s4 = (P->s2 * P->s2) / (double)hom->primes[level - 2u];
    if (degree >= 8u) {
        P->s8 = (P->s4 * P->s4) / (double)hom->primes[level - 3u];
    }
    if (degree >= 16u) {
        P->s16 = (P->s8 * P->s8) / (double)hom->primes[level - 4u];
    }
    double padded[32];
    memset(padded, 0, sizeof padded);
    for (uint32_t i = 0u; i <= degree; i++) padded[i] = coeffs[i];

    double r16[16], q16[16];
    hom_cheb_div_pow2(padded, 32u, 16u, r16, q16);

    double blk8[4][8];
    hom_cheb_div_pow2(r16, 16u, 8u, blk8[0], blk8[1]);
    hom_cheb_div_pow2(q16, 16u, 8u, blk8[2], blk8[3]);

    for (uint32_t b = 0u; b < 4u; b++) {
        hom_cheb_div_pow2(blk8[b], 8u, 4u, P->leaf_c[2u * b],
                          P->leaf_c[2u * b + 1u]);
    }
    if (degree <= 3u) P->n_leaves = 1u;
    else if (degree <= 7u) P->n_leaves = 2u;
    else if (degree <= 15u) P->n_leaves = 4u;
    else P->n_leaves = 8u;
}

HOM_HIDDEN int bm_hom_ps_plan_valid(const bm_hom_context *hom, uint32_t level,
                                    const hom_ps_plan *P)
{
    if (!isfinite(P->s0) || P->s0 <= 0.0 || !isfinite(P->out_scale) ||
        P->out_scale <= 0.0) {
        return 0;
    }
    const uint32_t D = P->degree;
    if (D == 0u) {
        return isfinite(P->leaf_c[0][0] * P->s0) ? 1 : 0;
    }
    if (D == 1u) {
        const double qtop = (double)hom->primes[level - 1u];
        return (isfinite(P->leaf_c[0][0] * P->s0 * qtop) &&
                isfinite(P->leaf_c[0][1] * qtop))
                   ? 1
                   : 0;
    }
    if (!isfinite(P->s2) || P->s2 <= 0.0 || !isfinite(P->s3) || P->s3 <= 0.0 ||
        !isfinite(P->s0 * P->s0)) {
        return 0;
    }
    if (D >= 4u &&
        (!isfinite(P->s4) || P->s4 <= 0.0 || !isfinite(P->s2 * P->s2))) {
        return 0;
    }
    if (D >= 8u &&
        (!isfinite(P->s8) || P->s8 <= 0.0 || !isfinite(P->s4 * P->s4))) {
        return 0;
    }
    if (D >= 16u &&
        (!isfinite(P->s16) || P->s16 <= 0.0 || !isfinite(P->s8 * P->s8))) {
        return 0;
    }
    const uint32_t l2 = level - 2u;
    const double s_pre = P->s0 * (double)hom->primes[l2 - 1u];
    if (!isfinite(s_pre) || s_pre <= 0.0) return 0;
    for (uint32_t b = 0u; b < P->n_leaves; b++) {
        if (!isfinite(P->leaf_c[b][0] * s_pre) ||
            !isfinite(P->leaf_c[b][1] * s_pre / P->s0) ||
            !isfinite(P->leaf_c[b][2] * s_pre / P->s2) ||
            !isfinite(P->leaf_c[b][3] * s_pre / P->s3)) {
            return 0;
        }
    }
    return 1;
}

// Helper: copy ct from level src_l truncated to level dst_l (dst_l <= src_l)
static void hom_ct_truncate(const uint64_t *src, uint32_t src_l, uint64_t *dst,
                            uint32_t dst_l, uint32_t n)
{
    const size_t copy_b = (size_t)dst_l * n * sizeof(uint64_t);
    memcpy(dst, src, copy_b);
    memcpy(dst + (size_t)dst_l * n, src + (size_t)src_l * n, copy_b);
}

// Helper: computes ct_out = 2 * ct_a^2 - const_rns (at level), rescaled to level - 1
static bm_status hom_cpu_cheb_dbl_sq_sub1(const bm_hom_context *hom,
                                          const uint64_t *ct_a,
                                          const uint64_t *evk_relin,
                                          double scale_sq, uint32_t level,
                                          uint64_t *ct_out, uint32_t threads)
{
    const uint32_t n = hom->ring_dim;
    const size_t ct_w = (size_t)2u * level * n;
    uint64_t *tmp = (uint64_t *)hom_alloc_aligned(ct_w * sizeof(uint64_t));
    if (tmp == NULL) return BM_ERR_MEMORY;
    bm_status st = hom_cpu_mul_relin_one(hom, ct_a, ct_a, evk_relin, tmp, level,
                                         BM_HOM_FLAG_NONE, threads);
    if (st == BM_OK) {
        uint64_t c_rns[BM_HOM_MAX_Q_LIMBS];
        bm_hom_encode_f64_rns(scale_sq, hom->primes, level, c_rns);
        for (uint32_t j = 0u; j < level; j++) {
            const uint64_t q = hom->primes[j];
            const uint64_t cj = c_rns[j];
            uint64_t *p0 = tmp + (size_t)j * n;
            uint64_t *p1 = tmp + (size_t)(level + j) * n;
            for (uint32_t i = 0u; i < n; i++) {
                const uint64_t d0 = hom_add_mod(p0[i], p0[i], q);
                p0[i] = hom_sub_mod(d0, cj, q);
                p1[i] = hom_add_mod(p1[i], p1[i], q);
            }
        }
        st = bm_hom_cpu_rescale_range(hom, tmp, ct_out, level, 0u, 2u, 1,
                                      threads);
    }
    free(tmp);
    return st;
}

// Helper: computes ct_out = Rescale(hi * t_pow + encode(scale_pow) * lo)
static bm_status hom_cpu_ps_combine(const bm_hom_context *hom,
                                    const uint64_t *ct_hi,
                                    const uint64_t *ct_tpow,
                                    uint32_t tpow_level, const uint64_t *ct_lo,
                                    const uint64_t *evk_relin, double scale_pow,
                                    uint32_t level, uint64_t *ct_out,
                                    uint32_t threads)
{
    const uint32_t n = hom->ring_dim;
    const size_t ct_w = (size_t)2u * level * n;
    uint64_t *t_trunc = NULL;
    const uint64_t *t_use = ct_tpow;
    if (tpow_level != level) {
        t_trunc = (uint64_t *)hom_alloc_aligned(ct_w * sizeof(uint64_t));
        if (t_trunc == NULL) return BM_ERR_MEMORY;
        hom_ct_truncate(ct_tpow, tpow_level, t_trunc, level, n);
        t_use = t_trunc;
    }
    uint64_t *tmp = (uint64_t *)hom_alloc_aligned(ct_w * sizeof(uint64_t));
    if (tmp == NULL) {
        free(t_trunc);
        return BM_ERR_MEMORY;
    }
    bm_status st = hom_cpu_mul_relin_one(hom, ct_hi, t_use, evk_relin, tmp,
                                         level, BM_HOM_FLAG_NONE, threads);
    if (st == BM_OK) {
        uint64_t sc_rns[BM_HOM_MAX_Q_LIMBS];
        bm_hom_encode_f64_rns(scale_pow, hom->primes, level, sc_rns);
        for (uint32_t p = 0u; p < 2u; p++) {
            for (uint32_t j = 0u; j < level; j++) {
                const uint64_t q = hom->primes[j];
                const uint64_t mu = hom->mu[j];
                const uint32_t sm1 = hom->s_m1[j];
                const uint32_t shhi = hom->sh_hi[j];
                const uint64_t sj = sc_rns[j];
                uint64_t *dst = tmp + ((size_t)p * level + j) * n;
                const uint64_t *src = ct_lo + ((size_t)p * level + j) * n;
                for (uint32_t i = 0u; i < n; i++) {
                    const uint64_t prod =
                        hom_mul_mod_barrett(src[i], sj, q, mu, sm1, shhi);
                    dst[i] = hom_add_mod(dst[i], prod, q);
                }
            }
        }
        st = bm_hom_cpu_rescale_range(hom, tmp, ct_out, level, 0u, 2u, 1,
                                      threads);
    }
    free(tmp);
    free(t_trunc);
    return st;
}

static bm_status hom_cpu_eval_poly_one(const bm_hom_context *hom,
                                       const uint64_t *ct_in,
                                       const uint64_t *evk_relin,
                                       const hom_ps_plan *P, uint32_t level,
                                       uint64_t *ct_out, uint32_t threads)
{
    const uint32_t n = hom->ring_dim;
    const uint32_t D = P->degree;

    // Degree 0: constant ciphertext (llround(a0 * s0), 0) at level
    if (D == 0u) {
        uint64_t c0_rns[BM_HOM_MAX_Q_LIMBS];
        bm_hom_encode_f64_rns(P->leaf_c[0][0] * P->s0, hom->primes, level,
                              c0_rns);
        for (uint32_t j = 0u; j < level; j++) {
            uint64_t *d0 = ct_out + (size_t)j * n;
            uint64_t *d1 = ct_out + (size_t)(level + j) * n;
            const uint64_t cv = c0_rns[j];
            for (uint32_t i = 0u; i < n; i++) {
                d0[i] = cv;
                d1[i] = 0ull;
            }
        }
        return BM_OK;
    }

    // Degree 1: Rescale(encode(a1 * q_{L-1}) * c + encode(a0 * s0 * q_{L-1}))
    if (D == 1u) {
        const size_t ct_w = (size_t)2u * level * n;
        uint64_t *tmp = (uint64_t *)hom_alloc_aligned(ct_w * sizeof(uint64_t));
        if (tmp == NULL) return BM_ERR_MEMORY;
        const double qtop = (double)hom->primes[level - 1u];
        uint64_t k0[BM_HOM_MAX_Q_LIMBS], k1[BM_HOM_MAX_Q_LIMBS];
        bm_hom_encode_f64_rns(P->leaf_c[0][0] * P->s0 * qtop, hom->primes,
                              level, k0);
        bm_hom_encode_f64_rns(P->leaf_c[0][1] * qtop, hom->primes, level, k1);
        for (uint32_t p = 0u; p < 2u; p++) {
            for (uint32_t j = 0u; j < level; j++) {
                const uint64_t q = hom->primes[j];
                const uint64_t mu = hom->mu[j];
                const uint32_t sm1 = hom->s_m1[j];
                const uint32_t shhi = hom->sh_hi[j];
                const uint64_t c0j = (p == 0u) ? k0[j] : 0ull;
                const uint64_t c1j = k1[j];
                const uint64_t *src = ct_in + ((size_t)p * level + j) * n;
                uint64_t *dst = tmp + ((size_t)p * level + j) * n;
                for (uint32_t i = 0u; i < n; i++) {
                    uint64_t sv = src[i];
                    if (sv >= q) sv = hom_mod_u64_barrett(sv, q, mu, sm1);
                    const uint64_t pr =
                        hom_mul_mod_barrett(sv, c1j, q, mu, sm1, shhi);
                    dst[i] = hom_add_mod(pr, c0j, q);
                }
            }
        }
        bm_status st = bm_hom_cpu_rescale_range(hom, tmp, ct_out, level, 0u, 2u,
                                                1, threads);
        free(tmp);
        return st;
    }

    // Degree 2..31: Paterson-Stockmeyer baby-step powers T1, T2, T3, T4, T8, T16
    const uint32_t l1 = level - 1u;
    const uint32_t l2 = level - 2u;
    const uint32_t l3 = level - 3u;

    uint64_t *t1_l1 = (uint64_t *)hom_alloc_aligned((size_t)2u * l1 * n * 8u);
    uint64_t *t2 = (uint64_t *)hom_alloc_aligned((size_t)2u * l1 * n * 8u);
    uint64_t *t3 = (uint64_t *)hom_alloc_aligned((size_t)2u * l2 * n * 8u);
    uint64_t *t4 =
        (D >= 4u) ? (uint64_t *)hom_alloc_aligned((size_t)2u * l2 * n * 8u) : NULL;
    uint64_t *t8 =
        (D >= 8u) ? (uint64_t *)hom_alloc_aligned((size_t)2u * l3 * n * 8u) : NULL;
    uint64_t *t16 = (D >= 16u) ? (uint64_t *)hom_alloc_aligned(
                                     (size_t)2u * (level - 4u) * n * 8u)
                               : NULL;
    uint64_t *leaf_tmp = (uint64_t *)hom_alloc_aligned((size_t)2u * l2 * n * 8u);
    uint64_t *leaves =
        (uint64_t *)hom_alloc_aligned((size_t)P->n_leaves * 2u * l3 * n * 8u);

    if (!t1_l1 || !t2 || !t3 || !leaf_tmp || !leaves || (D >= 4u && !t4) ||
        (D >= 8u && !t8) || (D >= 16u && !t16)) {
        free(t1_l1);
        free(t2);
        free(t3);
        free(t4);
        free(t8);
        free(t16);
        free(leaf_tmp);
        free(leaves);
        return BM_ERR_MEMORY;
    }

    // 1. T2 = Rescale(2 * T1^2 - s0^2) at level - 1
    bm_status st = hom_cpu_cheb_dbl_sq_sub1(hom, ct_in, evk_relin,
                                            P->s0 * P->s0, level, t2, threads);
    // 2. T3 = Rescale(2 * T2 * T1_l1 - llround(s2) * T1_l1) at level - 2
    if (st == BM_OK) {
        hom_ct_truncate(ct_in, level, t1_l1, l1, n);
        uint64_t *tmp3 =
            (uint64_t *)hom_alloc_aligned((size_t)2u * l1 * n * 8u);
        if (tmp3 == NULL) {
            st = BM_ERR_MEMORY;
        } else {
            st = hom_cpu_mul_relin_one(hom, t2, t1_l1, evk_relin, tmp3, l1,
                                       BM_HOM_FLAG_NONE, threads);
            if (st == BM_OK) {
                uint64_t s2_rns[BM_HOM_MAX_Q_LIMBS];
                bm_hom_encode_f64_rns(P->s2, hom->primes, l1, s2_rns);
                for (uint32_t p = 0u; p < 2u; p++) {
                    for (uint32_t j = 0u; j < l1; j++) {
                        const uint64_t q = hom->primes[j];
                        const uint64_t mu = hom->mu[j];
                        const uint32_t sm1 = hom->s_m1[j];
                        const uint32_t shhi = hom->sh_hi[j];
                        const uint64_t s2j = s2_rns[j];
                        uint64_t *dst = tmp3 + ((size_t)p * l1 + j) * n;
                        const uint64_t *s1p = t1_l1 + ((size_t)p * l1 + j) * n;
                        for (uint32_t i = 0u; i < n; i++) {
                            const uint64_t dbl = hom_add_mod(dst[i], dst[i], q);
                            uint64_t v1 = s1p[i];
                            if (v1 >= q) v1 = hom_mod_u64_barrett(v1, q, mu, sm1);
                            const uint64_t sub =
                                hom_mul_mod_barrett(v1, s2j, q, mu, sm1, shhi);
                            dst[i] = hom_sub_mod(dbl, sub, q);
                        }
                    }
                }
                st = bm_hom_cpu_rescale_range(hom, tmp3, t3, l1, 0u, 2u, 1,
                                              threads);
            }
            free(tmp3);
        }
    }
    // 3. T4 = Rescale(2 * T2^2 - s2^2) at level - 2
    if (st == BM_OK && D >= 4u) {
        st = hom_cpu_cheb_dbl_sq_sub1(hom, t2, evk_relin, P->s2 * P->s2, l1, t4,
                                      threads);
    }
    // 4. T8 = Rescale(2 * T4^2 - s4^2) at level - 3
    if (st == BM_OK && D >= 8u) {
        st = hom_cpu_cheb_dbl_sq_sub1(hom, t4, evk_relin, P->s4 * P->s4, l2, t8,
                                      threads);
    }
    // 5. T16 = Rescale(2 * T8^2 - s8^2) at level - 4
    if (st == BM_OK && D >= 16u) {
        st = hom_cpu_cheb_dbl_sq_sub1(hom, t8, evk_relin, P->s8 * P->s8, l3,
                                      t16, threads);
    }

    // 6. Evaluate each leaf L_b at level - 2 and rescale to level - 3 (scale s0)
    const double s_pre = P->s0 * (double)hom->primes[l2 - 1u];
    const size_t leaf_stride = (size_t)2u * l3 * n;
    for (uint32_t b = 0u; st == BM_OK && b < P->n_leaves; b++) {
        uint64_t k0[BM_HOM_MAX_Q_LIMBS], k1[BM_HOM_MAX_Q_LIMBS];
        uint64_t k2[BM_HOM_MAX_Q_LIMBS], k3[BM_HOM_MAX_Q_LIMBS];
        bm_hom_encode_f64_rns(P->leaf_c[b][0] * s_pre, hom->primes, l2, k0);
        bm_hom_encode_f64_rns(P->leaf_c[b][1] * s_pre / P->s0, hom->primes, l2,
                              k1);
        bm_hom_encode_f64_rns(P->leaf_c[b][2] * s_pre / P->s2, hom->primes, l2,
                              k2);
        bm_hom_encode_f64_rns(P->leaf_c[b][3] * s_pre / P->s3, hom->primes, l2,
                              k3);
        for (uint32_t p = 0u; p < 2u; p++) {
            for (uint32_t j = 0u; j < l2; j++) {
                const uint64_t q = hom->primes[j];
                const uint64_t mu = hom->mu[j];
                const uint32_t sm1 = hom->s_m1[j];
                const uint32_t shhi = hom->sh_hi[j];
                const uint64_t c0j = (p == 0u) ? k0[j] : 0ull;
                const uint64_t c1j = k1[j], c2j = k2[j], c3j = k3[j];
                const uint64_t *p1 = ct_in + ((size_t)p * level + j) * n;
                const uint64_t *p2 = t2 + ((size_t)p * l1 + j) * n;
                const uint64_t *p3 = t3 + ((size_t)p * l2 + j) * n;
                uint64_t *dst = leaf_tmp + ((size_t)p * l2 + j) * n;
                for (uint32_t i = 0u; i < n; i++) {
                    uint64_t v1 = p1[i];
                    if (v1 >= q) v1 = hom_mod_u64_barrett(v1, q, mu, sm1);
                    uint64_t acc = c0j;
                    acc = hom_add_mod(
                        acc, hom_mul_mod_barrett(v1, c1j, q, mu, sm1, shhi), q);
                    acc = hom_add_mod(
                        acc, hom_mul_mod_barrett(p2[i], c2j, q, mu, sm1, shhi),
                        q);
                    acc = hom_add_mod(
                        acc, hom_mul_mod_barrett(p3[i], c3j, q, mu, sm1, shhi),
                        q);
                    dst[i] = acc;
                }
            }
        }
        uint64_t *leaf_dst =
            (D <= 3u) ? ct_out : (leaves + (size_t)b * leaf_stride);
        st = bm_hom_cpu_rescale_range(hom, leaf_tmp, leaf_dst, l2, 0u, 2u, 1,
                                      threads);
    }

    // 7. Giant-step tree combine: T4 -> T8 -> T16
    if (st == BM_OK && D >= 4u) {
        const uint32_t l4 = level - 4u;
        const uint32_t n_p4 = P->n_leaves >> 1; // 1 (D<=7), 2 (D<=15), 4 (D<=31)
        uint64_t *p4 = (D <= 7u) ? ct_out
                                 : (uint64_t *)hom_alloc_aligned(
                                       (size_t)n_p4 * 2u * l4 * n * 8u);
        if (p4 == NULL) {
            st = BM_ERR_MEMORY;
        } else {
            for (uint32_t b = 0u; st == BM_OK && b < n_p4; b++) {
                st = hom_cpu_ps_combine(
                    hom, leaves + (size_t)(2u * b + 1u) * leaf_stride, t4, l2,
                    leaves + (size_t)(2u * b) * leaf_stride, evk_relin, P->s4,
                    l3, p4 + (size_t)b * 2u * l4 * n, threads);
            }
            if (st == BM_OK && D >= 8u) {
                const uint32_t l5 = level - 5u;
                const uint32_t n_p8 = n_p4 >> 1; // 1 (D<=15), 2 (D<=31)
                uint64_t *p8 =
                    (D <= 15u) ? ct_out
                               : (uint64_t *)hom_alloc_aligned(
                                     (size_t)n_p8 * 2u * l5 * n * 8u);
                if (p8 == NULL) {
                    st = BM_ERR_MEMORY;
                } else {
                    for (uint32_t b = 0u; st == BM_OK && b < n_p8; b++) {
                        st = hom_cpu_ps_combine(
                            hom, p4 + (size_t)(2u * b + 1u) * 2u * l4 * n, t8,
                            l3, p4 + (size_t)(2u * b) * 2u * l4 * n, evk_relin,
                            P->s8, l4, p8 + (size_t)b * 2u * l5 * n, threads);
                    }
                    if (st == BM_OK && D >= 16u) {
                        st = hom_cpu_ps_combine(
                            hom, p8 + (size_t)2u * l5 * n, t16, l4, p8,
                            evk_relin, P->s16, l5, ct_out, threads);
                    }
                    if (D > 15u) free(p8);
                }
            }
            if (D > 7u) free(p4);
        }
    }

    free(t1_l1);
    free(t2);
    free(t3);
    free(t4);
    free(t8);
    free(t16);
    free(leaf_tmp);
    free(leaves);
    return st;
}

HOM_HIDDEN bm_status bm_hom_cpu_eval_poly_range(
    const bm_hom_context *hom, const uint64_t *ct_in, const uint64_t *evk_relin,
    const double *cheb_coeffs, uint32_t degree, uint64_t *ct_out,
    uint32_t level, double in_scale, uint32_t b0, uint32_t b1, uint32_t threads)
{
    hom_ps_plan plan;
    bm_hom_build_ps_plan(hom, level, in_scale, cheb_coeffs, degree, &plan);
    const size_t in_stride = (size_t)2u * level * hom->ring_dim;
    const size_t out_stride = (size_t)2u * plan.out_level * hom->ring_dim;
    for (uint32_t b = b0; b < b1; b++) {
        bm_status st = hom_cpu_eval_poly_one(
            hom, ct_in + (size_t)b * in_stride, evk_relin, &plan, level,
            ct_out + (size_t)b * out_stride, threads);
        if (st != BM_OK) return st;
    }
    return BM_OK;
}

bm_status bm_cpu_hom_eval_poly_u64(const bm_hom_context *hom,
                                   const uint64_t *ct_in,
                                   const uint64_t *evk_relin,
                                   const double *cheb_coeffs, uint32_t degree,
                                   uint64_t *ct_out, uint32_t batch,
                                   uint32_t level, double in_scale,
                                   const bm_hom_params *params,
                                   bm_hom_info *info)
{
    if (hom == NULL || ct_in == NULL || evk_relin == NULL ||
        cheb_coeffs == NULL || ct_out == NULL || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_hom_params_check(params, BM_HOM_FLAG_NONE);
    if (pst != BM_OK) return pst;
    if (degree > BM_HOM_MAX_POLY_DEG || batch > BM_HOM_MAX_BATCH ||
        level == 0u || level > hom->q_count) {
        return BM_ERR_RANGE;
    }
    if (in_scale != 0.0 && !isfinite(in_scale)) return BM_ERR_NONFINITE;
    if (in_scale < 0.0) return BM_ERR_RANGE;
    for (uint32_t i = 0u; i <= degree; i++) {
        if (!isfinite(cheb_coeffs[i])) return BM_ERR_NONFINITE;
    }
    const uint32_t out_l = bm_hom_eval_poly_out_level(level, degree);
    if (out_l == 0u || (degree >= 2u && hom->p_count == 0u)) {
        return BM_ERR_RANGE;
    }
    hom_ps_plan plan_chk;
    bm_hom_build_ps_plan(hom, level, in_scale, cheb_coeffs, degree, &plan_chk);
    if (!bm_hom_ps_plan_valid(hom, level, &plan_chk)) {
        return BM_ERR_RANGE;
    }
    uint64_t in_b = 0ull, out_b = 0ull, evk_b = 0ull;
    if (hom_mul_u64_ovf((uint64_t)batch * 2ull * level,
                        (uint64_t)hom->ring_dim * 8ull, &in_b) ||
        hom_mul_u64_ovf((uint64_t)batch * 2ull * out_l,
                        (uint64_t)hom->ring_dim * 8ull, &out_b) ||
        hom_mul_u64_ovf((uint64_t)hom->dnum * 2ull * hom->total_limbs,
                        (uint64_t)hom->ring_dim * 8ull, &evk_b) ||
        in_b > BM_HOM_MAX_BYTES || evk_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (hom_ranges_overlap(ct_out, (size_t)out_b, ct_in, (size_t)in_b) ||
        hom_ranges_overlap(ct_out, (size_t)out_b, evk_relin, (size_t)evk_b)) {
        return BM_ERR_ARG;
    }
    const uint32_t nt = bm_hom_resolve_threads(params);
    bm_status st = bm_hom_cpu_eval_poly_range(hom, ct_in, evk_relin,
                                              cheb_coeffs, degree, ct_out,
                                              level, in_scale, 0u, batch, nt);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->out_level = out_l;
        info->ops = degree;
        info->out_scale =
            bm_hom_eval_poly_out_scale(hom, level, in_scale, degree);
        info->bytes_in = in_b + evk_b;
        info->bytes_out = out_b;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 5: Hoisted Baby-Step Giant-Step (Halevi-Shoup) Encrypted MatVec
// ---------------------------------------------------------------------------

HOM_HIDDEN uint32_t bm_hom_resolve_bsgs_n1(uint32_t diag_count,
                                           uint32_t baby_steps)
{
    if (baby_steps > 0u) return baby_steps;
    uint32_t n1 = 1u;
    while ((uint64_t)n1 * n1 < (uint64_t)diag_count) n1 <<= 1;
    if (n1 > diag_count) n1 = diag_count;
    return n1;
}

// Runs hoisted baby-step rotations r in [r0, r1) (r >= 1) from precomputed
// hoisted_w (active_dnum * active_m * N) and ct_in.c0 into baby_cts[r].
HOM_HIDDEN bm_status bm_hom_cpu_bsgs_baby_range(
    const bm_hom_context *hom, const uint64_t *ct_c0,
    const uint64_t *hoisted_w, const uint64_t *evk_baby, uint64_t *baby_cts,
    uint32_t level, uint32_t r0, uint32_t r1, uint32_t threads)
{
    const uint32_t n = hom->ring_dim;
    const uint32_t K = hom->p_count;
    const uint32_t active_m = level + K;
    const uint32_t alpha = hom->digit_size;
    const uint32_t active_dnum = (level + alpha - 1u) / alpha;
    const uint32_t mask2n = (n << 1) - 1u;
    const size_t poly_w = (size_t)level * n;
    const size_t ct_w = 2u * poly_w;
    const size_t evk_w = (size_t)hom->dnum * 2u * hom->total_limbs * n;

    uint64_t *acc0 =
        (uint64_t *)hom_alloc_aligned((size_t)active_m * n * sizeof(uint64_t));
    uint64_t *acc1 =
        (uint64_t *)hom_alloc_aligned((size_t)active_m * n * sizeof(uint64_t));
    uint64_t *c0_rot = (uint64_t *)hom_alloc_aligned(poly_w * sizeof(uint64_t));
    if (!acc0 || !acc1 || !c0_rot) {
        free(acc0);
        free(acc1);
        free(c0_rot);
        return BM_ERR_MEMORY;
    }

    bm_status st = BM_OK;
    for (uint32_t r = r0; st == BM_OK && r < r1; r++) {
        const uint32_t g = bm_hom_galois_elt_for_step(n, (int32_t)r);
        const uint64_t *evk_r = evk_baby + (size_t)(r - 1u) * evk_w;
        uint32_t parts = threads < active_m ? threads : active_m;
        if (parts == 0u) parts = 1u;
        hom_ks_acc_job job = {hom,   hoisted_w, evk_r, acc0, acc1,
                              level, 0u,        active_dnum, g, parts};
        if (parts == 1u) hom_ks_acc_worker(&job, 0u);
        else bm_sme_pool_run(hom_ks_acc_worker, &job, parts);

        // Permute c0 by g in NTT domain
        for (uint32_t j = 0u; j < level; j++) {
            const uint64_t q = hom->primes[j];
            const uint64_t mu = hom->mu[j];
            const uint32_t sm1 = hom->s_m1[j];
            const uint64_t *src = ct_c0 + (size_t)j * n;
            uint64_t *dst = c0_rot + (size_t)j * n;
            for (uint32_t k = 0u; k < n; k++) {
                uint64_t v = src[hom_ntt_galois_src(k, g, hom->lg_n, mask2n)];
                if (v >= q) v = hom_mod_u64_barrett(v, q, mu, sm1);
                dst[k] = v;
            }
        }
        uint64_t *out_r = baby_cts + (size_t)r * ct_w;
        st = hom_cpu_moddown_poly(hom, acc0, c0_rot, out_r, level, threads);
        if (st == BM_OK) {
            st = hom_cpu_moddown_poly(hom, acc1, NULL, out_r + poly_w, level,
                                      threads);
        }
    }
    free(acc0);
    free(acc1);
    free(c0_rot);
    return st;
}

// Evaluates giant step blocks j in [j0, j1): inner diag accumulate + giant
// rotation by j * n1 into giant_cts[j].
HOM_HIDDEN bm_status bm_hom_cpu_bsgs_giant_range(
    const bm_hom_context *hom, const uint64_t *baby_cts,
    const uint64_t *pt_diags, const uint64_t *evk_giant, uint64_t *giant_cts,
    uint32_t level, uint32_t diag_count, uint32_t n1, uint32_t j0, uint32_t j1,
    uint32_t threads)
{
    const uint32_t n = hom->ring_dim;
    const size_t poly_w = (size_t)level * n;
    const size_t ct_w = 2u * poly_w;
    const size_t evk_w = (size_t)hom->dnum * 2u * hom->total_limbs * n;

    uint64_t *inner = (uint64_t *)hom_alloc_aligned(ct_w * sizeof(uint64_t));
    if (inner == NULL) return BM_ERR_MEMORY;

    bm_status st = BM_OK;
    for (uint32_t gj = j0; st == BM_OK && gj < j1; gj++) {
        const uint32_t k_start = gj * n1;
        uint32_t r_lim = diag_count - k_start;
        if (r_lim > n1) r_lim = n1;
        // Inner linear combination: sum_{r=0}^{r_lim-1} pt_diags[k_start+r] * baby_cts[r]
        for (uint32_t p = 0u; p < 2u; p++) {
            for (uint32_t l = 0u; l < level; l++) {
                const uint64_t q = hom->primes[l];
                const uint64_t mu = hom->mu[l];
                const uint32_t sm1 = hom->s_m1[l];
                const uint32_t shhi = hom->sh_hi[l];
                uint64_t *dst = inner + ((size_t)p * level + l) * n;
                memset(dst, 0, (size_t)n * sizeof(uint64_t));
                for (uint32_t r = 0u; r < r_lim; r++) {
                    const uint64_t *d_ptr =
                        pt_diags + ((size_t)(k_start + r) * level + l) * n;
                    const uint64_t *b_ptr =
                        baby_cts + (size_t)r * ct_w + ((size_t)p * level + l) * n;
                    for (uint32_t i = 0u; i < n; i++) {
                        uint64_t dv = d_ptr[i];
                        if (dv >= q) dv = hom_mod_u64_barrett(dv, q, mu, sm1);
                        const uint64_t pr =
                            hom_mul_mod_barrett(dv, b_ptr[i], q, mu, sm1, shhi);
                        dst[i] = hom_add_mod(dst[i], pr, q);
                    }
                }
            }
        }
        uint64_t *out_j = giant_cts + (size_t)gj * ct_w;
        if (gj == 0u) {
            memcpy(out_j, inner, ct_w * sizeof(uint64_t));
        } else {
            const uint32_t g = bm_hom_galois_elt_for_step(n, (int32_t)(gj * n1));
            const uint64_t *evk_g = evk_giant + (size_t)(gj - 1u) * evk_w;
            st = hom_cpu_rotate_one(hom, inner, evk_g, out_j, level, g,
                                    threads);
        }
    }
    free(inner);
    return st;
}

static bm_status hom_cpu_bsgs_one(const bm_hom_context *hom,
                                  const uint64_t *ct_in,
                                  const uint64_t *pt_diags,
                                  const uint64_t *evk_baby,
                                  const uint64_t *evk_giant, uint64_t *ct_out,
                                  uint32_t level, uint32_t diag_count,
                                  uint32_t n1, uint32_t flags, uint32_t threads)
{
    const uint32_t n = hom->ring_dim;
    const uint32_t K = hom->p_count;
    const uint32_t active_m = level + K;
    const uint32_t alpha = hom->digit_size;
    const uint32_t active_dnum = (level + alpha - 1u) / alpha;
    const uint32_t n2 = (diag_count + n1 - 1u) / n1;
    const size_t poly_w = (size_t)level * n;
    const size_t ct_w = 2u * poly_w;

    uint64_t *baby_cts =
        (uint64_t *)hom_alloc_aligned((size_t)n1 * ct_w * sizeof(uint64_t));
    uint64_t *giant_cts =
        (uint64_t *)hom_alloc_aligned((size_t)n2 * ct_w * sizeof(uint64_t));
    if (!baby_cts || !giant_cts) {
        free(baby_cts);
        free(giant_cts);
        return BM_ERR_MEMORY;
    }

    // Baby step 0 is ct_in itself (reduced mod q_j)
    for (uint32_t p = 0u; p < 2u; p++) {
        for (uint32_t j = 0u; j < level; j++) {
            const uint64_t q = hom->primes[j];
            const uint64_t mu = hom->mu[j];
            const uint32_t sm1 = hom->s_m1[j];
            const uint64_t *src = ct_in + ((size_t)p * level + j) * n;
            uint64_t *dst = baby_cts + ((size_t)p * level + j) * n;
            for (uint32_t i = 0u; i < n; i++) {
                const uint64_t v = src[i];
                dst[i] = v < q ? v : hom_mod_u64_barrett(v, q, mu, sm1);
            }
        }
    }

    bm_status st = BM_OK;
    // Hoisted ModUp ONCE on ct_in.c1 for all baby steps 1..n1-1
    if (n1 > 1u) {
        uint64_t *hoisted_w = (uint64_t *)hom_alloc_aligned(
            (size_t)active_dnum * active_m * n * sizeof(uint64_t));
        if (hoisted_w == NULL) {
            st = BM_ERR_MEMORY;
        } else {
            st = hom_cpu_modup_single(hom, baby_cts + poly_w, level, 0u,
                                      active_dnum, hoisted_w, threads);
            if (st == BM_OK) {
                st = bm_hom_cpu_bsgs_baby_range(hom, baby_cts, hoisted_w,
                                                evk_baby, baby_cts, level, 1u,
                                                n1, threads);
            }
            free(hoisted_w);
        }
    }

    if (st == BM_OK) {
        st = bm_hom_cpu_bsgs_giant_range(hom, baby_cts, pt_diags, evk_giant,
                                         giant_cts, level, diag_count, n1, 0u,
                                         n2, threads);
    }

    // Sum all giant_cts[0..n2-1] mod q_j and optionally rescale
    if (st == BM_OK) {
        const int do_res = (flags & BM_HOM_FLAG_RESCALE) != 0u;
        uint64_t *sum_dst = do_res ? giant_cts : ct_out;
        if (sum_dst != giant_cts) {
            memcpy(sum_dst, giant_cts, ct_w * sizeof(uint64_t));
        }
        for (uint32_t gj = 1u; gj < n2; gj++) {
            const uint64_t *src = giant_cts + (size_t)gj * ct_w;
            for (uint32_t p = 0u; p < 2u; p++) {
                for (uint32_t l = 0u; l < level; l++) {
                    const uint64_t q = hom->primes[l];
                    const size_t o = ((size_t)p * level + l) * n;
                    for (uint32_t i = 0u; i < n; i++) {
                        sum_dst[o + i] =
                            hom_add_mod(sum_dst[o + i], src[o + i], q);
                    }
                }
            }
        }
        if (do_res) {
            const int cent = ((flags & BM_HOM_FLAG_CENTERED) != 0u) ? 1 : 0;
            st = bm_hom_cpu_rescale_range(hom, sum_dst, ct_out, level, 0u, 2u,
                                          cent, threads);
        }
    }

    free(baby_cts);
    free(giant_cts);
    return st;
}

HOM_HIDDEN bm_status bm_hom_cpu_bsgs_range(
    const bm_hom_context *hom, const uint64_t *ct_in, const uint64_t *pt_diags,
    const uint64_t *evk_baby, const uint64_t *evk_giant, uint64_t *ct_out,
    uint32_t level, uint32_t diag_count, uint32_t n1, uint32_t b0, uint32_t b1,
    uint32_t flags, uint32_t threads)
{
    const uint32_t out_l =
        ((flags & BM_HOM_FLAG_RESCALE) != 0u) ? (level - 1u) : level;
    const size_t in_stride = (size_t)2u * level * hom->ring_dim;
    const size_t out_stride = (size_t)2u * out_l * hom->ring_dim;
    for (uint32_t b = b0; b < b1; b++) {
        bm_status st = hom_cpu_bsgs_one(
            hom, ct_in + (size_t)b * in_stride, pt_diags, evk_baby, evk_giant,
            ct_out + (size_t)b * out_stride, level, diag_count, n1, flags,
            threads);
        if (st != BM_OK) return st;
    }
    return BM_OK;
}

bm_status bm_cpu_hom_bsgs_matvec_u64(const bm_hom_context *hom,
                                     const uint64_t *ct_in,
                                     const uint64_t *pt_diags,
                                     const uint64_t *evk_baby,
                                     const uint64_t *evk_giant,
                                     uint64_t *ct_out, uint32_t batch,
                                     uint32_t level, uint32_t diag_count,
                                     uint32_t baby_steps,
                                     const bm_hom_params *params,
                                     bm_hom_info *info)
{
    if (hom == NULL || ct_in == NULL || pt_diags == NULL || ct_out == NULL ||
        batch == 0u || diag_count == 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed = BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED;
    bm_status pst = bm_hom_params_check(params, allowed);
    if (pst != BM_OK) return pst;
    const uint32_t flags = (params != NULL) ? params->flags : 0u;
    const int do_res = (flags & BM_HOM_FLAG_RESCALE) != 0u;
    if ((flags & BM_HOM_FLAG_CENTERED) != 0u && !do_res) return BM_ERR_ARG;
    const uint32_t slots = hom->ring_dim >> 1;
    if (batch > BM_HOM_MAX_BATCH || level == 0u || level > hom->q_count ||
        (do_res && level < 2u) || diag_count > slots ||
        baby_steps > diag_count) {
        return BM_ERR_RANGE;
    }
    const uint32_t n1 = bm_hom_resolve_bsgs_n1(diag_count, baby_steps);
    const uint32_t n2 = (diag_count + n1 - 1u) / n1;
    if ((n1 > 1u && evk_baby == NULL) || (n2 > 1u && evk_giant == NULL)) {
        return BM_ERR_ARG;
    }
    if ((n1 > 1u || n2 > 1u) && hom->p_count == 0u) return BM_ERR_RANGE;

    const uint32_t out_l = do_res ? (level - 1u) : level;
    uint64_t in_b = 0ull, out_b = 0ull, diag_b = 0ull, evk_one = 0ull;
    uint64_t baby_b = 0ull, giant_b = 0ull;
    if (hom_mul_u64_ovf((uint64_t)batch * 2ull * level,
                        (uint64_t)hom->ring_dim * 8ull, &in_b) ||
        hom_mul_u64_ovf((uint64_t)batch * 2ull * out_l,
                        (uint64_t)hom->ring_dim * 8ull, &out_b) ||
        hom_mul_u64_ovf((uint64_t)diag_count * level,
                        (uint64_t)hom->ring_dim * 8ull, &diag_b) ||
        hom_mul_u64_ovf((uint64_t)hom->dnum * 2ull * hom->total_limbs,
                        (uint64_t)hom->ring_dim * 8ull, &evk_one) ||
        hom_mul_u64_ovf((uint64_t)(n1 > 1u ? n1 - 1u : 0u), evk_one, &baby_b) ||
        hom_mul_u64_ovf((uint64_t)(n2 > 1u ? n2 - 1u : 0u), evk_one, &giant_b) ||
        in_b > BM_HOM_MAX_BYTES || diag_b > BM_HOM_MAX_BYTES ||
        baby_b > BM_HOM_MAX_BYTES || giant_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (hom_ranges_overlap(ct_out, (size_t)out_b, ct_in, (size_t)in_b) ||
        hom_ranges_overlap(ct_out, (size_t)out_b, pt_diags, (size_t)diag_b) ||
        (n1 > 1u &&
         hom_ranges_overlap(ct_out, (size_t)out_b, evk_baby, (size_t)baby_b)) ||
        (n2 > 1u &&
         hom_ranges_overlap(ct_out, (size_t)out_b, evk_giant, (size_t)giant_b))) {
        return BM_ERR_ARG;
    }
    const uint32_t nt = bm_hom_resolve_threads(params);
    bm_status st = bm_hom_cpu_bsgs_range(hom, ct_in, pt_diags, evk_baby,
                                         evk_giant, ct_out, level, diag_count,
                                         n1, 0u, batch, flags, nt);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->out_level = out_l;
        info->ops = diag_count;
        info->bytes_in = in_b + diag_b + baby_b + giant_b;
        info->bytes_out = out_b;
    }
    return st;
}
