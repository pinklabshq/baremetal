// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/bigint.h>

#include "sme_pool.h"

#define BG_HIDDEN __attribute__((visibility("hidden")))
#define BG_NOINLINE __attribute__((noinline))

#define BG_NTT_MAX_LOCAL 4096u
#define BG_SCHOOLBOOK_MAX_MIN 48u
#define BG_DIV_SMALL_MAX 48u
#define BG_ISQRT_SMALL_MAX 64u

// Three 31-bit NTT-friendly primes (< 2^31, v_2(p - 1) >= 25):
//   p0 = 2013265921 = 15 * 2^27 + 1 (g = 31)
//   p1 = 1811939329 = 27 * 2^26 + 1 (g = 13)
//   p2 = 2113929217 = 63 * 2^25 + 1 (g = 5)
// Product P = p0 * p1 * p2 = 7.71143558e27 > 2^92.6, giving > 99x headroom
// over 2^22 * (2^32 - 1)^2 on base-2^32 limbs directly.
static const uint32_t kNttP[3] = {2013265921u, 1811939329u, 2113929217u};
static const uint32_t kNttG[3] = {31u, 13u, 5u};
// -p^-1 mod 2^32 for unsigned Montgomery multiply
static const uint32_t kNttPinvNeg[3] = {0x77ffffffu, 0x6bffffffu, 0x7dffffffu};
// +p^-1 mod 2^32 for NEON signed Montgomery butterfly
static const uint32_t kNttPinvPos[3] = {0x88000001u, 0x94000001u, 0x82000001u};
// 2^32 mod p
static const uint32_t kNttR[3] = {268435454u, 671088638u, 67108862u};

// Garner CRT constants for (p0, p1, p2)
static const uint32_t kCrtInvP0ModP1 = 1811939320u;
static const uint32_t kCrtInvP01ModP2 = 147u;
static const uint32_t kCrtP01Lo = 0xe4000001u;
static const uint32_t kCrtP01Hi = 0x32a00000u;

// First 64 primes for trial division and configurable Miller-Rabin witnesses
static const uint32_t kSmallPrimes[64] = {
    2u,   3u,   5u,   7u,   11u,  13u,  17u,  19u,  23u,  29u,  31u,  37u,
    41u,  43u,  47u,  53u,  59u,  61u,  67u,  71u,  73u,  79u,  83u,  89u,
    97u,  101u, 103u, 107u, 109u, 113u, 127u, 131u, 137u, 139u, 149u, 151u,
    157u, 163u, 167u, 173u, 179u, 181u, 191u, 193u, 197u, 199u, 211u, 223u,
    227u, 229u, 233u, 239u, 241u, 251u, 257u, 263u, 269u, 271u, 277u, 281u,
    283u, 293u, 307u, 311u};

// Deterministic 7-base Sinclair witness set for every candidate < 2^64
static const uint32_t kSinclair64[7] = {2u,      325u,     9375u,      28178u,
                                        450775u, 9780504u, 1795265022u};

// Four 32-bit products of all odd primes <= 97
static const uint32_t kWheelProd[4] = {
    3234846615u, // 3*5*7*11*13*17*19*23*29
    95041567u,   // 31*37*41*43*47
    907383479u,  // 53*59*61*67*71
    4132280413u  // 73*79*83*89*97
};

// ---------------------------------------------------------------------------
// Core Detection, Validation, Overflow, and Overlap Helpers
// ---------------------------------------------------------------------------

static pthread_once_t g_bg_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_bg_pcores = 2u;

static void bg_detect_pcores(void)
{
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        g_bg_pcores = 2u;
        return;
    }
    uint32_t c = (uint32_t)raw;
    if (c > BM_BIGINT_MAX_THREADS) c = BM_BIGINT_MAX_THREADS;
    g_bg_pcores = c;
}

static uint32_t bg_pcores(void)
{
    pthread_once(&g_bg_pcores_once, bg_detect_pcores);
    return g_bg_pcores;
}

static uint32_t bg_resolve_t(uint32_t threads)
{
    const uint32_t pc = bg_pcores();
    if (threads == 0u) return pc;
    return threads < pc ? threads : pc;
}

static uint32_t bg_resolve_threads(const bm_bigint_params *params)
{
    return bg_resolve_t(params != NULL ? params->threads : 0u);
}

static inline int bg_mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int bg_ranges_overlap(const void *a, size_t a_bytes,
                                    const void *b, size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) return 0;
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

static void *bg_alloc_aligned(size_t bytes)
{
    const size_t need = bytes > 128u ? bytes : 128u;
    void *p = NULL;
    if (posix_memalign(&p, 128u, need) != 0) return NULL;
    return p;
}

static inline uint32_t bg_next_pow2(uint32_t x)
{
    uint32_t n = 1u;
    while (n < x) n <<= 1;
    return n;
}

static inline uint32_t bg_log2_u32(uint32_t x)
{
    uint32_t k = 0u;
    while ((1u << k) < x) k++;
    return k;
}

static inline uint32_t bg_bitrev_u32(uint32_t x, uint32_t bits)
{
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < bits; i++) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

bm_status bm_bigint_params_check(const bm_bigint_params *params,
                                 uint32_t allowed_flags)
{
    if (params == NULL) return BM_OK;
    if (params->threads > BM_BIGINT_MAX_THREADS) return BM_ERR_RANGE;
    if ((params->flags & ~allowed_flags) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

uint32_t bm_bigint_mul_out_limbs(uint32_t n_a, uint32_t n_b)
{
    if (n_a == 0u || n_b == 0u || n_a > BM_BIGINT_MAX_MUL_LIMBS ||
        n_b > BM_BIGINT_MAX_MUL_LIMBS) {
        return 0u;
    }
    return n_a + n_b;
}

uint32_t bm_bigint_divrem_q_limbs(uint32_t n_a, uint32_t n_b)
{
    if (n_a == 0u || n_b == 0u || n_a > BM_BIGINT_MAX_DIV_LIMBS ||
        n_b > BM_BIGINT_MAX_DIV_LIMBS) {
        return 0u;
    }
    return n_a;
}

uint32_t bm_bigint_divrem_r_limbs(uint32_t n_a, uint32_t n_b)
{
    if (n_a == 0u || n_b == 0u || n_a > BM_BIGINT_MAX_DIV_LIMBS ||
        n_b > BM_BIGINT_MAX_DIV_LIMBS) {
        return 0u;
    }
    return n_b;
}

uint32_t bm_bigint_isqrt_s_limbs(uint32_t n_a)
{
    if (n_a == 0u || n_a > BM_BIGINT_MAX_ISQRT_LIMBS) return 0u;
    return (n_a + 1u) / 2u;
}

uint32_t bm_bigint_isqrt_r_limbs(uint32_t n_a)
{
    if (n_a == 0u || n_a > BM_BIGINT_MAX_ISQRT_LIMBS) return 0u;
    return ((n_a + 1u) / 2u) + 1u;
}

// ---------------------------------------------------------------------------
// 3-Prime Modular Arithmetic & Cached Read-Only NEON Twiddle Tables
// ---------------------------------------------------------------------------

static inline uint32_t bg_red_u32(uint32_t x, uint32_t p)
{
    if (x >= p) x -= p;
    if (x >= p) x -= p;
    return x;
}

static inline uint32_t bg_add_mod(uint32_t a, uint32_t b, uint32_t p)
{
    uint32_t s = a + b;
    return s >= p ? s - p : s;
}

static inline uint32_t bg_sub_mod(uint32_t a, uint32_t b, uint32_t p)
{
    return a >= b ? a - b : a + p - b;
}

static inline uint32_t bg_mul_mod(uint32_t a, uint32_t b, uint32_t p)
{
    return (uint32_t)(((uint64_t)a * (uint64_t)b) % (uint64_t)p);
}

static inline uint32_t bg_mul_mont32(uint32_t a, uint32_t b, uint32_t p,
                                     uint32_t pinv_neg)
{
    const uint64_t t = (uint64_t)a * (uint64_t)b;
    const uint32_t m = (uint32_t)t * pinv_neg;
    const uint32_t u = (uint32_t)((t + (uint64_t)m * (uint64_t)p) >> 32);
    return u >= p ? u - p : u;
}

static uint32_t bg_pow_mod(uint32_t base, uint64_t exp, uint32_t p)
{
    uint64_t r = 1ull;
    uint64_t b = base % p;
    while (exp > 0ull) {
        if ((exp & 1ull) != 0ull) r = (r * b) % p;
        b = (b * b) % p;
        exp >>= 1;
    }
    return (uint32_t)r;
}

// Per-prime precomputed twiddle tables for all lengths up to 4096 (DIF & DIT)
// plus 2^k powers of w_{2^25} for Four-Step inter-stage twiddles.
typedef struct bg_prime_tw {
    // Stage offset for length L = 2^s is (L / 2): indices [half .. 2*half - 1]
    // hold w_L^j for j = 0 .. half - 1 in standard [0, p), signed Montgomery
    // w_mon in [-p/2, p/2], and w_pinv = w_mon * (+p^-1) mod 2^32.
    uint32_t fwd_u[BG_NTT_MAX_LOCAL];
    int32_t fwd_mon[BG_NTT_MAX_LOCAL];
    int32_t fwd_pinv[BG_NTT_MAX_LOCAL];
    uint32_t inv_u[BG_NTT_MAX_LOCAL];
    int32_t inv_mon[BG_NTT_MAX_LOCAL];
    int32_t inv_pinv[BG_NTT_MAX_LOCAL];
    // For Four-Step twiddle pow(w_N, e): pow2_fwd[log2_N][k] = w_N^(2^k)
    uint32_t pow2_fwd[26][25];
    uint32_t pow2_inv[26][25];
} bg_prime_tw;

static pthread_once_t g_bg_tw_once = PTHREAD_ONCE_INIT;
static bg_prime_tw g_bg_tw[3];

static void bg_make_signed_mont(uint32_t w, uint32_t p, uint32_t R,
                                uint32_t pinv_pos, int32_t *mon_out,
                                int32_t *pinv_out)
{
    uint32_t wm = bg_mul_mod(w, R, p);
    int32_t sm = (wm > (p >> 1)) ? (int32_t)((int64_t)wm - (int64_t)p)
                                 : (int32_t)wm;
    uint32_t sp = (uint32_t)sm * pinv_pos;
    *mon_out = sm;
    *pinv_out = (int32_t)sp;
}

static void bg_init_twiddles(void)
{
    for (int pi = 0; pi < 3; pi++) {
        const uint32_t p = kNttP[pi];
        const uint32_t g = kNttG[pi];
        const uint32_t R = kNttR[pi];
        const uint32_t pinv_pos = kNttPinvPos[pi];
        bg_prime_tw *T = &g_bg_tw[pi];
        for (uint32_t len = 2u; len <= BG_NTT_MAX_LOCAL; len <<= 1) {
            const uint32_t half = len >> 1;
            const uint32_t wlen_f = bg_pow_mod(g, (p - 1u) / len, p);
            const uint32_t wlen_i = bg_pow_mod(wlen_f, p - 2u, p);
            uint32_t wf = 1u;
            uint32_t wi = 1u;
            for (uint32_t j = 0u; j < half; j++) {
                T->fwd_u[half + j] = wf;
                bg_make_signed_mont(wf, p, R, pinv_pos,
                                    &T->fwd_mon[half + j],
                                    &T->fwd_pinv[half + j]);
                T->inv_u[half + j] = wi;
                bg_make_signed_mont(wi, p, R, pinv_pos,
                                    &T->inv_mon[half + j],
                                    &T->inv_pinv[half + j]);
                wf = bg_mul_mod(wf, wlen_f, p);
                wi = bg_mul_mod(wi, wlen_i, p);
            }
        }
        for (uint32_t lg = 1u; lg <= 25u; lg++) {
            const uint32_t N = 1u << lg;
            uint32_t wf = bg_pow_mod(g, (p - 1u) / N, p);
            uint32_t wi = bg_pow_mod(wf, p - 2u, p);
            for (uint32_t k = 0u; k < 25u; k++) {
                T->pow2_fwd[lg][k] = wf;
                T->pow2_inv[lg][k] = wi;
                wf = bg_mul_mod(wf, wf, p);
                wi = bg_mul_mod(wi, wi, p);
            }
        }
    }
}

static inline void bg_ensure_twiddles(void)
{
    pthread_once(&g_bg_tw_once, bg_init_twiddles);
}

static inline uint32_t bg_tw_pow(const uint32_t tab[25], uint32_t exp,
                                 uint32_t p, uint32_t pinv_neg, uint32_t R)
{
    // Compute prod_{bit k set} tab[k] mod p using fast Montgomery chain
    // Wait: using standard uint64_t mod or Mont? For 10 bits, Mont with R:
    uint32_t acc = R; // Montgomery 1
    uint32_t e = exp;
    uint32_t k = 0u;
    while (e != 0u) {
        if ((e & 1u) != 0u) {
            // tab[k] is normal, acc is Mont -> mul_mont(acc, tab[k]) is normal!
            // Keep simple exact uint64 mul_mod for 10 steps or Mont:
            acc = bg_mul_mod(acc, tab[k], p);
        }
        e >>= 1;
        k++;
    }
    // Remove initial R factor via single mul_mont(acc, 1):
    return bg_mul_mont32(acc, 1u, p, pinv_neg);
}

// 4-wide NEON signed Montgomery multiply: returns a * w mod p in [0, p)
static inline uint32x4_t bg_neon_mul_mod4(uint32x4_t au, int32x4_t w_mon,
                                          int32x4_t w_pinv, int32x4_t vp,
                                          uint32x4_t vpu)
{
    (void)vpu;
    const int32x4_t a = vreinterpretq_s32_u32(au);
    const int32x4_t t_hi = vqdmulhq_s32(a, w_mon);
    const int32x4_t q = vmulq_s32(a, w_pinv);
    const int32x4_t m_hi = vqdmulhq_s32(q, vp);
    const int32x4_t r = vhsubq_s32(t_hi, m_hi);
    // r in (-p, p) -> map negative to [0, p)
    const int32x4_t mask = vshrq_n_s32(r, 31);
    return vreinterpretq_u32_s32(vaddq_s32(r, vandq_s32(mask, vp)));
}

static inline uint32x4_t bg_neon_add_mod4(uint32x4_t a, uint32x4_t b,
                                          uint32x4_t vp)
{
    const uint32x4_t s = vaddq_u32(a, b);
    return vsubq_u32(s, vandq_u32(vcgeq_u32(s, vp), vp));
}

static inline uint32x4_t bg_neon_sub_mod4(uint32x4_t a, uint32x4_t b,
                                          uint32x4_t vp)
{
    const uint32x4_t d = vsubq_u32(a, b);
    return vaddq_u32(d, vandq_u32(vcltq_u32(a, b), vp));
}

// L1-hot in-place NEON DIF forward NTT of length n <= 4096 (natural -> bitrev)
static void bg_ntt_dif_small(uint32_t *a, uint32_t n, int pi)
{
    const uint32_t p = kNttP[pi];
    const uint32x4_t vpu = vdupq_n_u32(p);
    const int32x4_t vp = vdupq_n_s32((int32_t)p);
    const bg_prime_tw *T = &g_bg_tw[pi];

    for (uint32_t len = n; len >= 8u; len >>= 1) {
        const uint32_t half = len >> 1;
        const int32_t *wm = T->fwd_mon + half;
        const int32_t *wp = T->fwd_pinv + half;
        for (uint32_t i = 0u; i < n; i += len) {
            uint32_t *lo = a + i;
            uint32_t *hi = a + i + half;
            for (uint32_t j = 0u; j < half; j += 4u) {
                const uint32x4_t u = vld1q_u32(lo + j);
                const uint32x4_t v = vld1q_u32(hi + j);
                const uint32x4_t s = bg_neon_add_mod4(u, v, vpu);
                const uint32x4_t d = bg_neon_sub_mod4(u, v, vpu);
                const uint32x4_t dm = bg_neon_mul_mod4(
                    d, vld1q_s32(wm + j), vld1q_s32(wp + j), vp, vpu);
                vst1q_u32(lo + j, s);
                vst1q_u32(hi + j, dm);
            }
        }
    }
    if (n >= 4u) {
        const uint32_t w1 = T->fwd_u[3];
        for (uint32_t i = 0u; i < n; i += 4u) {
            const uint32_t a0 = a[i], a1 = a[i + 1u];
            const uint32_t a2 = a[i + 2u], a3 = a[i + 3u];
            const uint32_t s0 = bg_add_mod(a0, a2, p);
            const uint32_t d0 = bg_sub_mod(a0, a2, p);
            const uint32_t s1 = bg_add_mod(a1, a3, p);
            const uint32_t d1 = bg_mul_mod(bg_sub_mod(a1, a3, p), w1, p);
            a[i] = bg_add_mod(s0, s1, p);
            a[i + 1u] = bg_sub_mod(s0, s1, p);
            a[i + 2u] = bg_add_mod(d0, d1, p);
            a[i + 3u] = bg_sub_mod(d0, d1, p);
        }
    } else if (n == 2u) {
        const uint32_t u = a[0], v = a[1];
        a[0] = bg_add_mod(u, v, p);
        a[1] = bg_sub_mod(u, v, p);
    }
}

// L1-hot in-place NEON DIT inverse NTT of length n <= 4096 (bitrev -> natural)
// Multiplies final output by `scale` (normal-form multiplier, e.g. N^-1 * R).
static void bg_ntt_dit_small(uint32_t *a, uint32_t n, int pi, uint32_t scale)
{
    const uint32_t p = kNttP[pi];
    const uint32_t R = kNttR[pi];
    const uint32_t pinv_pos = kNttPinvPos[pi];
    const uint32x4_t vpu = vdupq_n_u32(p);
    const int32x4_t vp = vdupq_n_s32((int32_t)p);
    const bg_prime_tw *T = &g_bg_tw[pi];

    if (n >= 4u) {
        const uint32_t w1 = T->inv_u[3];
        for (uint32_t i = 0u; i < n; i += 4u) {
            const uint32_t a0 = a[i], a1 = a[i + 1u];
            const uint32_t a2 = a[i + 2u], a3 = a[i + 3u];
            const uint32_t s0 = bg_add_mod(a0, a1, p);
            const uint32_t s1 = bg_sub_mod(a0, a1, p);
            const uint32_t d0 = bg_add_mod(a2, a3, p);
            const uint32_t d1 = bg_mul_mod(bg_sub_mod(a2, a3, p), w1, p);
            a[i] = bg_add_mod(s0, d0, p);
            a[i + 1u] = bg_add_mod(s1, d1, p);
            a[i + 2u] = bg_sub_mod(s0, d0, p);
            a[i + 3u] = bg_sub_mod(s1, d1, p);
        }
    } else if (n == 2u) {
        const uint32_t u = a[0], v = a[1];
        a[0] = bg_add_mod(u, v, p);
        a[1] = bg_sub_mod(u, v, p);
    }

    for (uint32_t len = 8u; len <= n; len <<= 1) {
        const uint32_t half = len >> 1;
        const int32_t *wm = T->inv_mon + half;
        const int32_t *wp = T->inv_pinv + half;
        for (uint32_t i = 0u; i < n; i += len) {
            uint32_t *lo = a + i;
            uint32_t *hi = a + i + half;
            for (uint32_t j = 0u; j < half; j += 4u) {
                const uint32x4_t u = vld1q_u32(lo + j);
                const uint32x4_t vm = bg_neon_mul_mod4(
                    vld1q_u32(hi + j), vld1q_s32(wm + j), vld1q_s32(wp + j), vp,
                    vpu);
                vst1q_u32(lo + j, bg_neon_add_mod4(u, vm, vpu));
                vst1q_u32(hi + j, bg_neon_sub_mod4(u, vm, vpu));
            }
        }
    }

    if (scale != 1u) {
        int32_t sm = 0, sp = 0;
        bg_make_signed_mont(scale, p, R, pinv_pos, &sm, &sp);
        const int32x4_t vsm = vdupq_n_s32(sm);
        const int32x4_t vsp = vdupq_n_s32(sp);
        uint32_t i = 0u;
        for (; i + 4u <= n; i += 4u) {
            vst1q_u32(a + i, bg_neon_mul_mod4(vld1q_u32(a + i), vsm, vsp, vp,
                                              vpu));
        }
        for (; i < n; i++) a[i] = bg_mul_mod(a[i], scale, p);
    }
}

// Choose Four-Step factorization N = R * C with R, C <= 4096 for N > 4096.
BG_HIDDEN void bm_bigint_ntt_factor(uint32_t N, uint32_t *R_out,
                                    uint32_t *C_out)
{
    if (N <= BG_NTT_MAX_LOCAL) {
        *R_out = 1u;
        *C_out = N;
        return;
    }
    const uint32_t lg = bg_log2_u32(N);
    uint32_t lg_r = lg / 2u;
    uint32_t lg_c = lg - lg_r;
    if (lg_c > 12u) {
        lg_c = 12u;
        lg_r = lg - lg_c;
    }
    if (lg_r < 6u) {
        lg_r = 6u;
        lg_c = lg - lg_r;
    }
    *R_out = 1u << lg_r;
    *C_out = 1u << lg_c;
}

typedef struct bg_fourstep_job {
    const uint32_t *a;
    uint32_t n_a;
    const uint32_t *b;
    uint32_t n_b;
    uint32_t *ta;
    uint32_t *tb;
    uint32_t *buf_a;
    uint32_t *buf_b;
    uint32_t *out_p;
    uint32_t R;
    uint32_t C;
    uint32_t lg_n;
    uint32_t lg_r;
    int pi;
    int is_square;
    uint32_t n_parts;
    uint32_t phase;
} bg_fourstep_job;

static void bg_transpose_block(const uint32_t *src, uint32_t *dst,
                               uint32_t rows, uint32_t cols, uint32_t r0,
                               uint32_t r1)
{
    const uint32_t B = 32u;
    for (uint32_t rb = r0; rb < r1; rb += B) {
        const uint32_t re = (rb + B < r1) ? rb + B : r1;
        for (uint32_t cb = 0u; cb < cols; cb += B) {
            const uint32_t ce = (cb + B < cols) ? cb + B : cols;
            for (uint32_t r = rb; r < re; r++) {
                const uint32_t *sr = src + (size_t)r * cols;
                for (uint32_t c = cb; c < ce; c++) {
                    dst[(size_t)c * rows + r] = sr[c];
                }
            }
        }
    }
}

static void bg_fourstep_worker(void *vctx, uint32_t idx)
{
    bg_fourstep_job *J = (bg_fourstep_job *)vctx;
    const uint32_t R = J->R;
    const uint32_t C = J->C;
    const uint32_t p = kNttP[J->pi];
    const uint32_t pinv_neg = kNttPinvNeg[J->pi];
    const uint32_t Rv = kNttR[J->pi];
    const bg_prime_tw *T = &g_bg_tw[J->pi];
    const uint32_t np = J->n_parts;

    if (J->phase == 0u) {
        // Unpack + reduce mod p directly into transposed C x R (col c, row r)
        const uint32_t c0 = (uint32_t)(((uint64_t)idx * C) / np);
        const uint32_t c1 = (uint32_t)(((uint64_t)(idx + 1u) * C) / np);
        const uint32_t *ptab = T->pow2_fwd[J->lg_n];
        for (uint32_t c = c0; c < c1; c++) {
            uint32_t *col_a = J->ta + (size_t)c * R;
            for (uint32_t r = 0u; r < R; r++) {
                const uint32_t k = r * C + c;
                col_a[r] = (k < J->n_a) ? bg_red_u32(J->a[k], p) : 0u;
            }
            bg_ntt_dif_small(col_a, R, J->pi);
            if (c != 0u) {
                for (uint32_t r = 0u; r < R; r++) {
                    const uint32_t rt = bg_bitrev_u32(r, J->lg_r);
                    if (rt != 0u) {
                        const uint32_t tw =
                            bg_tw_pow(ptab, rt * c, p, pinv_neg, Rv);
                        col_a[r] = bg_mul_mod(col_a[r], tw, p);
                    }
                }
            }
            if (!J->is_square) {
                uint32_t *col_b = J->tb + (size_t)c * R;
                for (uint32_t r = 0u; r < R; r++) {
                    const uint32_t k = r * C + c;
                    col_b[r] = (k < J->n_b) ? bg_red_u32(J->b[k], p) : 0u;
                }
                bg_ntt_dif_small(col_b, R, J->pi);
                if (c != 0u) {
                    for (uint32_t r = 0u; r < R; r++) {
                        const uint32_t rt = bg_bitrev_u32(r, J->lg_r);
                        if (rt != 0u) {
                            const uint32_t tw =
                                bg_tw_pow(ptab, rt * c, p, pinv_neg, Rv);
                            col_b[r] = bg_mul_mod(col_b[r], tw, p);
                        }
                    }
                }
            }
        }
    } else if (J->phase == 1u) {
        // Transpose C x R -> R x C
        const uint32_t c0 = (uint32_t)(((uint64_t)idx * C) / np);
        const uint32_t c1 = (uint32_t)(((uint64_t)(idx + 1u) * C) / np);
        bg_transpose_block(J->ta, J->buf_a, C, R, c0, c1);
        if (!J->is_square) bg_transpose_block(J->tb, J->buf_b, C, R, c0, c1);
    } else if (J->phase == 2u) {
        // Fused row NTT(A) + row NTT(B) + pointwise + row INTT + inv twiddle
        const uint32_t r0 = (uint32_t)(((uint64_t)idx * R) / np);
        const uint32_t r1 = (uint32_t)(((uint64_t)(idx + 1u) * R) / np);
        const uint32_t c_inv_r = bg_mul_mod(bg_pow_mod(C, p - 2u, p), Rv, p);
        const uint32_t *ptab_inv = T->pow2_inv[J->lg_n];
        for (uint32_t r = r0; r < r1; r++) {
            uint32_t *ra = J->buf_a + (size_t)r * C;
            bg_ntt_dif_small(ra, C, J->pi);
            if (J->is_square) {
                for (uint32_t c = 0u; c < C; c++) {
                    ra[c] = bg_mul_mont32(ra[c], ra[c], p, pinv_neg);
                }
            } else {
                uint32_t *rb = J->buf_b + (size_t)r * C;
                bg_ntt_dif_small(rb, C, J->pi);
                for (uint32_t c = 0u; c < C; c++) {
                    ra[c] = bg_mul_mont32(ra[c], rb[c], p, pinv_neg);
                }
            }
            bg_ntt_dit_small(ra, C, J->pi, c_inv_r);
            const uint32_t rt = bg_bitrev_u32(r, J->lg_r);
            if (rt != 0u) {
                const uint32_t w_step = bg_tw_pow(ptab_inv, rt, p, pinv_neg, Rv);
                uint32_t w = 1u;
                for (uint32_t c = 0u; c < C; c++) {
                    ra[c] = bg_mul_mod(ra[c], w, p);
                    w = bg_mul_mod(w, w_step, p);
                }
            }
        }
    } else if (J->phase == 3u) {
        // Transpose R x C -> C x R into ta
        const uint32_t r0 = (uint32_t)(((uint64_t)idx * R) / np);
        const uint32_t r1 = (uint32_t)(((uint64_t)(idx + 1u) * R) / np);
        bg_transpose_block(J->buf_a, J->ta, R, C, r0, r1);
    } else if (J->phase == 4u) {
        // Col INTT of length R
        const uint32_t c0 = (uint32_t)(((uint64_t)idx * C) / np);
        const uint32_t c1 = (uint32_t)(((uint64_t)(idx + 1u) * C) / np);
        const uint32_t r_inv = bg_pow_mod(R, p - 2u, p);
        for (uint32_t c = c0; c < c1; c++) {
            bg_ntt_dit_small(J->ta + (size_t)c * R, R, J->pi, r_inv);
        }
    } else {
        // Final transpose C x R -> R x C into out_p
        const uint32_t c0 = (uint32_t)(((uint64_t)idx * C) / np);
        const uint32_t c1 = (uint32_t)(((uint64_t)(idx + 1u) * C) / np);
        bg_transpose_block(J->ta, J->out_p, C, R, c0, c1);
    }
}

// Computes exact cyclic convolution mod kNttP[pi] of length N into out_p[0..N-1].
// Also exported (hidden) for whole-machine hetero 3-prime splitting.
BG_HIDDEN bm_status bm_bigint_cpu_ntt_prime_conv(const uint32_t *a,
                                                 uint32_t n_a,
                                                 const uint32_t *b,
                                                 uint32_t n_b, uint32_t *out_p,
                                                 uint32_t N, int pi,
                                                 int is_square,
                                                 uint32_t threads)
{
    bg_ensure_twiddles();
    const uint32_t p = kNttP[pi];
    const uint32_t pinv_neg = kNttPinvNeg[pi];
    const uint32_t Rv = kNttR[pi];

    if (N <= BG_NTT_MAX_LOCAL) {
        uint32_t local_b[BG_NTT_MAX_LOCAL];
        for (uint32_t i = 0u; i < n_a; i++) out_p[i] = bg_red_u32(a[i], p);
        if (N > n_a) memset(out_p + n_a, 0, (size_t)(N - n_a) * sizeof(uint32_t));
        bg_ntt_dif_small(out_p, N, pi);
        if (is_square) {
            for (uint32_t i = 0u; i < N; i++) {
                out_p[i] = bg_mul_mont32(out_p[i], out_p[i], p, pinv_neg);
            }
        } else {
            for (uint32_t i = 0u; i < n_b; i++) local_b[i] = bg_red_u32(b[i], p);
            if (N > n_b) {
                memset(local_b + n_b, 0, (size_t)(N - n_b) * sizeof(uint32_t));
            }
            bg_ntt_dif_small(local_b, N, pi);
            for (uint32_t i = 0u; i < N; i++) {
                out_p[i] = bg_mul_mont32(out_p[i], local_b[i], p, pinv_neg);
            }
        }
        const uint32_t n_inv_r = bg_mul_mod(bg_pow_mod(N, p - 2u, p), Rv, p);
        bg_ntt_dit_small(out_p, N, pi, n_inv_r);
        return BM_OK;
    }

    uint32_t R = 0u, C = 0u;
    bm_bigint_ntt_factor(N, &R, &C);
    const size_t bytes = (size_t)N * sizeof(uint32_t);
    uint32_t *ta = (uint32_t *)bg_alloc_aligned(bytes);
    uint32_t *buf_a = (uint32_t *)bg_alloc_aligned(bytes);
    uint32_t *tb = is_square ? NULL : (uint32_t *)bg_alloc_aligned(bytes);
    uint32_t *buf_b = is_square ? NULL : (uint32_t *)bg_alloc_aligned(bytes);
    if (ta == NULL || buf_a == NULL ||
        (!is_square && (tb == NULL || buf_b == NULL))) {
        free(ta);
        free(buf_a);
        free(tb);
        free(buf_b);
        return BM_ERR_MEMORY;
    }

    uint32_t np = bg_resolve_t(threads);
    if (np > R) np = R;
    if (np > C) np = C;

    bg_fourstep_job job = {
        .a = a,
        .n_a = n_a,
        .b = b,
        .n_b = n_b,
        .ta = ta,
        .tb = tb,
        .buf_a = buf_a,
        .buf_b = buf_b,
        .out_p = out_p,
        .R = R,
        .C = C,
        .lg_n = bg_log2_u32(N),
        .lg_r = bg_log2_u32(R),
        .pi = pi,
        .is_square = is_square,
        .n_parts = np,
        .phase = 0u,
    };
    for (uint32_t ph = 0u; ph < 6u; ph++) {
        job.phase = ph;
        if (np == 1u) {
            bg_fourstep_worker(&job, 0u);
        } else {
            bm_sme_pool_run(bg_fourstep_worker, &job, np);
        }
    }

    free(ta);
    free(buf_a);
    free(tb);
    free(buf_b);
    return BM_OK;
}

// Garner CRT for one limb k: (r0, r1, r2) -> exact 96-bit (w0, w1, w2)
static inline void bg_garner_u96(uint32_t r0, uint32_t r1, uint32_t r2,
                                 uint32_t *w0, uint32_t *w1, uint32_t *w2)
{
    const uint32_t p0 = kNttP[0], p1 = kNttP[1], p2 = kNttP[2];
    const uint32_t x0 = r0;
    const uint32_t x0_m1 = x0 >= p1 ? x0 - p1 : x0;
    const uint32_t d1 = bg_sub_mod(r1, x0_m1, p1);
    const uint32_t x1 = bg_mul_mod(d1, kCrtInvP0ModP1, p1);
    const uint64_t t01 = (uint64_t)x0 + (uint64_t)x1 * (uint64_t)p0;
    const uint32_t t01_m2 = (uint32_t)(t01 % (uint64_t)p2);
    const uint32_t d2 = bg_sub_mod(r2, t01_m2, p2);
    const uint32_t x2 = bg_mul_mod(d2, kCrtInvP01ModP2, p2);
    const uint64_t lo = (uint64_t)x2 * (uint64_t)kCrtP01Lo + (uint32_t)t01;
    const uint64_t mid =
        (uint64_t)x2 * (uint64_t)kCrtP01Hi + (t01 >> 32) + (lo >> 32);
    *w0 = (uint32_t)lo;
    *w1 = (uint32_t)mid;
    *w2 = (uint32_t)(mid >> 32);
}

typedef struct bg_crt_job {
    const uint32_t *z0;
    const uint32_t *z1;
    const uint32_t *z2;
    uint32_t *out;
    uint32_t n_out;
    uint32_t n_parts;
    uint64_t blk_cout[BM_BIGINT_MAX_THREADS];
    uint64_t blk_cin[BM_BIGINT_MAX_THREADS];
    uint32_t phase;
} bg_crt_job;

static void bg_crt_worker(void *vctx, uint32_t idx)
{
    bg_crt_job *J = (bg_crt_job *)vctx;
    const uint32_t k0 = (uint32_t)(((uint64_t)idx * J->n_out) / J->n_parts);
    const uint32_t k1 =
        (uint32_t)(((uint64_t)(idx + 1u) * J->n_out) / J->n_parts);
    if (J->phase == 0u) {
        uint64_t carry = 0ull;
        for (uint32_t k = k0; k < k1; k++) {
            uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
            bg_garner_u96(J->z0[k], J->z1[k], J->z2[k], &w0, &w1, &w2);
            const uint64_t lo = (uint64_t)w0 + (uint32_t)carry;
            J->out[k] = (uint32_t)lo;
            carry = (lo >> 32) + (carry >> 32) + (uint64_t)w1 +
                    ((uint64_t)w2 << 32);
        }
        J->blk_cout[idx] = carry;
    } else {
        uint64_t cin = J->blk_cin[idx];
        for (uint32_t k = k0; k < k1 && cin != 0ull; k++) {
            const uint64_t lo = (uint64_t)J->out[k] + (uint32_t)cin;
            J->out[k] = (uint32_t)lo;
            cin = (lo >> 32) + (cin >> 32);
        }
    }
}

BG_HIDDEN void bm_bigint_cpu_crt_carry(const uint32_t *z0, const uint32_t *z1,
                                       const uint32_t *z2, uint32_t *out,
                                       uint32_t n_out, uint32_t threads)
{
    const uint32_t rt = bg_resolve_t(threads);
    uint32_t np = (n_out >= 16384u && rt > 1u) ? rt : 1u;
    if (np > BM_BIGINT_MAX_THREADS) np = BM_BIGINT_MAX_THREADS;
    if (np == 1u) {
        uint64_t carry = 0ull;
        for (uint32_t k = 0u; k < n_out; k++) {
            uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
            bg_garner_u96(z0[k], z1[k], z2[k], &w0, &w1, &w2);
            const uint64_t lo = (uint64_t)w0 + (uint32_t)carry;
            out[k] = (uint32_t)lo;
            carry = (lo >> 32) + (carry >> 32) + (uint64_t)w1 +
                    ((uint64_t)w2 << 32);
        }
        return;
    }
    bg_crt_job job;
    memset(&job, 0, sizeof job);
    job.z0 = z0;
    job.z1 = z1;
    job.z2 = z2;
    job.out = out;
    job.n_out = n_out;
    job.n_parts = np;
    job.phase = 0u;
    bm_sme_pool_run(bg_crt_worker, &job, np);

    // Exact prefix carry across the <= 16 chunks
    uint64_t cin = 0ull;
    for (uint32_t b = 0u; b < np; b++) {
        job.blk_cin[b] = cin;
        uint64_t c = cin;
        const uint32_t k0 = (uint32_t)(((uint64_t)b * n_out) / np);
        const uint32_t k1 = (uint32_t)(((uint64_t)(b + 1u) * n_out) / np);
        // Check if adding c propagates all the way through chunk b
        uint64_t prop_c = c;
        for (uint32_t k = k0; k < k1 && prop_c != 0ull; k++) {
            const uint64_t lo = (uint64_t)out[k] + (uint32_t)prop_c;
            prop_c = (lo >> 32) + (prop_c >> 32);
        }
        cin = job.blk_cout[b] + prop_c;
    }
    job.phase = 1u;
    bm_sme_pool_run(bg_crt_worker, &job, np);
}

// Fast schoolbook multiply using 64-bit limbs (__uint128_t MACs)
static void bg_mul_schoolbook(const uint32_t *a, uint32_t n_a,
                              const uint32_t *b, uint32_t n_b, uint32_t *out)
{
    const uint32_t n_out = n_a + n_b;
    memset(out, 0, (size_t)n_out * sizeof(uint32_t));
    // Process pairs of uint32_t limbs as uint64_t when both are >= 2
    const uint32_t qa = n_a >> 1;
    const uint32_t qb = n_b >> 1;
    for (uint32_t i = 0u; i < qa; i++) {
        uint64_t ai = 0ull;
        memcpy(&ai, a + 2u * i, 8u);
        if (ai == 0ull) continue;
        unsigned __int128 carry = 0;
        for (uint32_t j = 0u; j < qb; j++) {
            uint64_t bj = 0ull, cur = 0ull;
            memcpy(&bj, b + 2u * j, 8u);
            memcpy(&cur, out + 2u * (i + j), 8u);
            carry += (unsigned __int128)ai * (unsigned __int128)bj + cur;
            uint64_t lo = (uint64_t)carry;
            memcpy(out + 2u * (i + j), &lo, 8u);
            carry >>= 64;
        }
        if ((n_b & 1u) != 0u) {
            const uint64_t bj = (uint64_t)b[n_b - 1u];
            uint64_t cur = 0ull;
            const uint32_t pos = 2u * (i + qb);
            if (pos + 2u <= n_out) {
                memcpy(&cur, out + pos, 8u);
                carry += (unsigned __int128)ai * bj + cur;
                uint64_t lo = (uint64_t)carry;
                memcpy(out + pos, &lo, 8u);
                carry >>= 64;
                uint32_t k = pos + 2u;
                while (carry != 0 && k < n_out) {
                    carry += out[k];
                    out[k] = (uint32_t)carry;
                    carry >>= 32;
                    k++;
                }
            } else {
                carry += (unsigned __int128)ai * bj + out[pos];
                out[pos] = (uint32_t)carry;
            }
        } else {
            uint32_t k = 2u * (i + qb);
            while (carry != 0 && k < n_out) {
                carry += out[k];
                out[k] = (uint32_t)carry;
                carry >>= 32;
                k++;
            }
        }
    }
    if ((n_a & 1u) != 0u) {
        const uint64_t ai = (uint64_t)a[n_a - 1u];
        if (ai != 0ull) {
            uint64_t carry = 0ull;
            for (uint32_t j = 0u; j < n_b; j++) {
                carry += ai * (uint64_t)b[j] + (uint64_t)out[n_a - 1u + j];
                out[n_a - 1u + j] = (uint32_t)carry;
                carry >>= 32;
            }
            uint32_t k = n_a - 1u + n_b;
            while (carry != 0ull && k < n_out) {
                carry += out[k];
                out[k] = (uint32_t)carry;
                carry >>= 32;
                k++;
            }
        }
    }
}

static bm_status bg_mul_single(const uint32_t *a, uint32_t n_a,
                               const uint32_t *b, uint32_t n_b, uint32_t *out,
                               uint32_t threads, uint32_t *ntt_n_out)
{
    const uint32_t min_n = n_a < n_b ? n_a : n_b;
    const uint32_t n_out = n_a + n_b;
    if (min_n <= BG_SCHOOLBOOK_MAX_MIN || n_out <= 128u) {
        bg_mul_schoolbook(a, n_a, b, n_b, out);
        if (ntt_n_out != NULL) *ntt_n_out = 0u;
        return BM_OK;
    }
    const uint32_t N = bg_next_pow2(n_out);
    if (ntt_n_out != NULL) *ntt_n_out = N;
    const int is_sq = (a == b && n_a == n_b);

    if (N <= BG_NTT_MAX_LOCAL) {
        uint32_t z0[BG_NTT_MAX_LOCAL];
        uint32_t z1[BG_NTT_MAX_LOCAL];
        uint32_t z2[BG_NTT_MAX_LOCAL];
        bm_bigint_cpu_ntt_prime_conv(a, n_a, b, n_b, z0, N, 0, is_sq, 1u);
        bm_bigint_cpu_ntt_prime_conv(a, n_a, b, n_b, z1, N, 1, is_sq, 1u);
        bm_bigint_cpu_ntt_prime_conv(a, n_a, b, n_b, z2, N, 2, is_sq, 1u);
        bm_bigint_cpu_crt_carry(z0, z1, z2, out, n_out, 1u);
        return BM_OK;
    }

    const size_t bytes = (size_t)N * sizeof(uint32_t);
    uint32_t *z0 = (uint32_t *)bg_alloc_aligned(bytes);
    uint32_t *z1 = (uint32_t *)bg_alloc_aligned(bytes);
    uint32_t *z2 = (uint32_t *)bg_alloc_aligned(bytes);
    if (z0 == NULL || z1 == NULL || z2 == NULL) {
        free(z0);
        free(z1);
        free(z2);
        return BM_ERR_MEMORY;
    }
    bm_status st =
        bm_bigint_cpu_ntt_prime_conv(a, n_a, b, n_b, z0, N, 0, is_sq, threads);
    if (st == BM_OK) {
        st = bm_bigint_cpu_ntt_prime_conv(a, n_a, b, n_b, z1, N, 1, is_sq,
                                          threads);
    }
    if (st == BM_OK) {
        st = bm_bigint_cpu_ntt_prime_conv(a, n_a, b, n_b, z2, N, 2, is_sq,
                                          threads);
    }
    if (st == BM_OK) {
        bm_bigint_cpu_crt_carry(z0, z1, z2, out, n_out, threads);
    }
    free(z0);
    free(z1);
    free(z2);
    return st;
}

typedef struct bg_mul_batch_job {
    const uint32_t *a;
    uint32_t n_a;
    const uint32_t *b;
    uint32_t n_b;
    uint32_t *out;
    uint32_t i0;
    uint32_t i1;
    uint32_t n_parts;
    _Atomic int err;
} bg_mul_batch_job;

static BG_NOINLINE void bg_mul_batch_worker(void *vctx, uint32_t idx)
{
    bg_mul_batch_job *J = (bg_mul_batch_job *)vctx;
    const uint32_t span = J->i1 - J->i0;
    const uint32_t s0 = J->i0 + (uint32_t)(((uint64_t)idx * span) / J->n_parts);
    const uint32_t s1 =
        J->i0 + (uint32_t)(((uint64_t)(idx + 1u) * span) / J->n_parts);
    const uint32_t n_out = J->n_a + J->n_b;
    for (uint32_t i = s0; i < s1; i++) {
        if (atomic_load_explicit(&J->err, memory_order_relaxed) != BM_OK) {
            return;
        }
        const uint32_t *ai = J->a + (size_t)i * J->n_a;
        const uint32_t *bi = J->b + (size_t)i * J->n_b;
        uint32_t *oi = J->out + (size_t)i * n_out;
        bm_status st = bg_mul_single(ai, J->n_a, bi, J->n_b, oi, 1u, NULL);
        if (st != BM_OK) {
            atomic_store_explicit(&J->err, (int)st, memory_order_relaxed);
            return;
        }
    }
}

BG_HIDDEN bm_status bm_bigint_cpu_mul_range(const uint32_t *a, uint32_t n_a,
                                            const uint32_t *b, uint32_t n_b,
                                            uint32_t *out, uint32_t i0,
                                            uint32_t i1, uint32_t threads)
{
    if (i1 <= i0) return BM_OK;
    const uint32_t span = i1 - i0;
    const uint32_t n_out = n_a + n_b;
    uint32_t np = bg_resolve_t(threads);
    if (span == 1u) {
        return bg_mul_single(a + (size_t)i0 * n_a, n_a, b + (size_t)i0 * n_b,
                             n_b, out + (size_t)i0 * n_out, np, NULL);
    }
    if (np > span) np = span;
    if (np == 1u || (uint64_t)span * n_out < 256ull) {
        for (uint32_t i = i0; i < i1; i++) {
            bm_status st = bg_mul_single(a + (size_t)i * n_a, n_a,
                                         b + (size_t)i * n_b, n_b,
                                         out + (size_t)i * n_out, 1u, NULL);
            if (st != BM_OK) return st;
        }
        return BM_OK;
    }
    bg_mul_batch_job job = {
        .a = a,
        .n_a = n_a,
        .b = b,
        .n_b = n_b,
        .out = out,
        .i0 = i0,
        .i1 = i1,
        .n_parts = np,
    };
    atomic_init(&job.err, BM_OK);
    bm_sme_pool_run(bg_mul_batch_worker, &job, np);
    return (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
}

bm_status bm_cpu_bigint_mul_u32(const uint32_t *a, uint32_t n_a,
                                const uint32_t *b, uint32_t n_b, uint32_t *out,
                                uint32_t batch, const bm_bigint_params *params,
                                bm_bigint_info *info)
{
    bm_status pst = bm_bigint_params_check(params, BM_BIGINT_FLAG_NONE);
    if (pst != BM_OK) return pst;
    if (a == NULL || b == NULL || out == NULL || n_a == 0u || n_b == 0u ||
        batch == 0u) {
        return BM_ERR_ARG;
    }
    if (n_a > BM_BIGINT_MAX_MUL_LIMBS || n_b > BM_BIGINT_MAX_MUL_LIMBS ||
        batch > BM_BIGINT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    const uint64_t n_out = (uint64_t)n_a + (uint64_t)n_b;
    uint64_t a_bytes = 0ull, b_bytes = 0ull, o_bytes = 0ull;
    if (bg_mul_u64_ovf((uint64_t)batch * 4ull, n_a, &a_bytes) ||
        bg_mul_u64_ovf((uint64_t)batch * 4ull, n_b, &b_bytes) ||
        bg_mul_u64_ovf((uint64_t)batch * 4ull, n_out, &o_bytes) ||
        o_bytes > BM_BIGINT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (bg_ranges_overlap(out, (size_t)o_bytes, a, (size_t)a_bytes) ||
        bg_ranges_overlap(out, (size_t)o_bytes, b, (size_t)b_bytes)) {
        return BM_ERR_ARG;
    }

    const uint32_t nt = bg_resolve_threads(params);
    uint32_t ntt_n = 0u;
    bm_status st = BM_OK;
    if (batch == 1u) {
        st = bg_mul_single(a, n_a, b, n_b, out, nt, &ntt_n);
    } else {
        st = bm_bigint_cpu_mul_range(a, n_a, b, n_b, out, 0u, batch, nt);
        ntt_n = (n_a < n_b ? n_a : n_b) > BG_SCHOOLBOOK_MAX_MIN
                    ? bg_next_pow2((uint32_t)n_out)
                    : 0u;
    }
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->events = ntt_n;
        info->bytes_in = a_bytes + (a == b && n_a == n_b ? 0ull : b_bytes);
        info->bytes_out = o_bytes;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Arbitrary-Precision Limb Helpers + Newton-Raphson Division & ISqrt
// ---------------------------------------------------------------------------

static inline uint32_t bg_eff_len(const uint32_t *a, uint32_t n)
{
    while (n > 0u && a[n - 1u] == 0u) n--;
    return n;
}

static int bg_cmp_u32(const uint32_t *a, uint32_t na, const uint32_t *b,
                      uint32_t nb)
{
    na = bg_eff_len(a, na);
    nb = bg_eff_len(b, nb);
    if (na != nb) return na > nb ? 1 : -1;
    for (uint32_t i = na; i > 0u; i--) {
        if (a[i - 1u] != b[i - 1u]) return a[i - 1u] > b[i - 1u] ? 1 : -1;
    }
    return 0;
}

static uint32_t bg_add_u32(uint32_t *dst, const uint32_t *a, uint32_t na,
                           const uint32_t *b, uint32_t nb, uint32_t nd)
{
    uint64_t c = 0ull;
    for (uint32_t i = 0u; i < nd; i++) {
        const uint64_t ai = i < na ? a[i] : 0ull;
        const uint64_t bi = i < nb ? b[i] : 0ull;
        c += ai + bi;
        dst[i] = (uint32_t)c;
        c >>= 32;
    }
    return (uint32_t)c;
}

static uint32_t bg_sub_u32(uint32_t *dst, const uint32_t *a, uint32_t na,
                           const uint32_t *b, uint32_t nb, uint32_t nd)
{
    uint64_t br = 0ull;
    for (uint32_t i = 0u; i < nd; i++) {
        const uint64_t ai = i < na ? a[i] : 0ull;
        const uint64_t bi = (i < nb ? (uint64_t)b[i] : 0ull) + br;
        dst[i] = (uint32_t)(ai - bi);
        br = (ai < bi) ? 1ull : 0ull;
    }
    return (uint32_t)br;
}

static uint32_t bg_add_small_u32(uint32_t *a, uint32_t n, uint32_t v)
{
    uint64_t c = v;
    for (uint32_t i = 0u; i < n && c != 0ull; i++) {
        c += a[i];
        a[i] = (uint32_t)c;
        c >>= 32;
    }
    return (uint32_t)c;
}

static uint32_t bg_sub_small_u32(uint32_t *a, uint32_t n, uint32_t v)
{
    uint64_t br = v;
    for (uint32_t i = 0u; i < n && br != 0ull; i++) {
        const uint64_t ai = a[i];
        a[i] = (uint32_t)(ai - br);
        br = (ai < br) ? 1ull : 0ull;
    }
    return (uint32_t)br;
}

static void bg_shl_bits(uint32_t *dst, uint32_t nd, const uint32_t *src,
                        uint32_t ns, uint32_t total_bits)
{
    const uint32_t wsh = total_bits >> 5;
    const uint32_t bsh = total_bits & 31u;
    memset(dst, 0, (size_t)nd * sizeof(uint32_t));
    if (bsh == 0u) {
        for (uint32_t i = 0u; i < ns && i + wsh < nd; i++) dst[i + wsh] = src[i];
        return;
    }
    uint32_t carry = 0u;
    for (uint32_t i = 0u; i < ns; i++) {
        const uint32_t v = src[i];
        if (i + wsh < nd) dst[i + wsh] = (v << bsh) | carry;
        carry = v >> (32u - bsh);
    }
    if (ns + wsh < nd) dst[ns + wsh] = carry;
}

static void bg_shr_bits(uint32_t *dst, uint32_t nd, const uint32_t *src,
                        uint32_t ns, uint32_t total_bits)
{
    const uint32_t wsh = total_bits >> 5;
    const uint32_t bsh = total_bits & 31u;
    memset(dst, 0, (size_t)nd * sizeof(uint32_t));
    if (wsh >= ns) return;
    const uint32_t lim = ns - wsh;
    if (bsh == 0u) {
        for (uint32_t i = 0u; i < lim && i < nd; i++) dst[i] = src[i + wsh];
        return;
    }
    for (uint32_t i = 0u; i < lim && i < nd; i++) {
        const uint32_t lo = src[i + wsh] >> bsh;
        const uint32_t hi =
            (i + wsh + 1u < ns) ? (src[i + wsh + 1u] << (32u - bsh)) : 0u;
        dst[i] = lo | hi;
    }
}

// Exact Knuth Algorithm D for arbitrary (ea >= eb >= 1)
static bm_status bg_divrem_knuth(const uint32_t *a, uint32_t n_a,
                                 const uint32_t *b, uint32_t n_b,
                                 uint32_t *q_out, uint32_t *r_out)
{
    const uint32_t eb = bg_eff_len(b, n_b);
    if (eb == 0u) return BM_ERR_RANGE;
    memset(q_out, 0, (size_t)n_a * sizeof(uint32_t));
    memset(r_out, 0, (size_t)n_b * sizeof(uint32_t));
    const uint32_t ea = bg_eff_len(a, n_a);
    if (ea == 0u) return BM_OK;
    if (bg_cmp_u32(a, ea, b, eb) < 0) {
        memcpy(r_out, a, (size_t)ea * sizeof(uint32_t));
        return BM_OK;
    }
    if (eb == 1u) {
        const uint64_t dv = (uint64_t)b[0];
        uint64_t rem = 0ull;
        for (uint32_t i = ea; i > 0u; i--) {
            const uint64_t cur = (rem << 32) | (uint64_t)a[i - 1u];
            q_out[i - 1u] = (uint32_t)(cur / dv);
            rem = cur % dv;
        }
        r_out[0] = (uint32_t)rem;
        return BM_OK;
    }

    const uint32_t sh = (uint32_t)__builtin_clz(b[eb - 1u]);
    uint32_t *un = (uint32_t *)malloc((size_t)(ea + 1u) * sizeof(uint32_t));
    uint32_t *vn = (uint32_t *)malloc((size_t)eb * sizeof(uint32_t));
    if (un == NULL || vn == NULL) {
        free(un);
        free(vn);
        return BM_ERR_MEMORY;
    }
    bg_shl_bits(un, ea + 1u, a, ea, sh);
    bg_shl_bits(vn, eb, b, eb, sh);

    const uint64_t v_hi = (uint64_t)vn[eb - 1u];
    const uint64_t v_lo = (uint64_t)vn[eb - 2u];
    const uint32_t m_diff = ea - eb;

    for (int64_t j = (int64_t)m_diff; j >= 0; j--) {
        const uint32_t ju = (uint32_t)j;
        const uint64_t u2 = (uint64_t)un[ju + eb];
        const uint64_t u1 = (uint64_t)un[ju + eb - 1u];
        const uint64_t u0 = (uint64_t)un[ju + eb - 2u];
        uint64_t qhat = 0ull, rhat = 0ull;
        if (u2 >= v_hi) {
            qhat = 0xFFFFFFFFull;
            rhat = u1 + v_hi;
        } else {
            const uint64_t num = (u2 << 32) | u1;
            qhat = num / v_hi;
            rhat = num % v_hi;
        }
        while (rhat < 0x100000000ull &&
               (unsigned __int128)qhat * v_lo >
                   (((unsigned __int128)rhat << 32) | u0)) {
            qhat--;
            rhat += v_hi;
        }
        // Multiply and subtract qhat * vn from un[j..j+eb]
        int64_t borrow = 0;
        uint64_t carry = 0ull;
        for (uint32_t i = 0u; i < eb; i++) {
            const uint64_t prod = qhat * (uint64_t)vn[i] + carry;
            carry = prod >> 32;
            const int64_t diff =
                (int64_t)un[ju + i] - (int64_t)(uint32_t)prod - borrow;
            un[ju + i] = (uint32_t)diff;
            borrow = (diff < 0) ? 1 : 0;
        }
        const int64_t top_diff = (int64_t)un[ju + eb] - (int64_t)carry - borrow;
        un[ju + eb] = (uint32_t)top_diff;
        if (top_diff < 0) {
            qhat--;
            uint64_t c = 0ull;
            for (uint32_t i = 0u; i < eb; i++) {
                c += (uint64_t)un[ju + i] + (uint64_t)vn[i];
                un[ju + i] = (uint32_t)c;
                c >>= 32;
            }
            un[ju + eb] += (uint32_t)c;
        }
        q_out[ju] = (uint32_t)qhat;
    }
    bg_shr_bits(r_out, eb, un, eb, sh);
    free(un);
    free(vn);
    return BM_OK;
}

// Exact 2-limb initial reciprocal X0 = floor(2^128 / Bh) for normalized 2-limb
// Bh (Bh >= 2^63). Writes 3 uint32_t limbs into x_out[0..2].
static void bg_init_inv2(uint32_t bh0, uint32_t bh1, uint32_t x_out[3])
{
    const uint64_t bh = ((uint64_t)bh1 << 32) | (uint64_t)bh0;
    // Compute floor(2^128 / bh): since bh >= 2^63, quotient is in (2^64, 2^65].
    // Bit 64 is always 1 (2^128 >= bh * 2^64); remainder is 2^128 - bh * 2^64 =
    // (2^64 - bh) * 2^64.
    const uint64_t rem_hi = 0ull - bh; // 2^64 - bh < bh
    if (rem_hi == 0ull) {
        // Impossible since bh < 2^64
        x_out[0] = 0u;
        x_out[1] = 0u;
        x_out[2] = 1u;
        return;
    }
    // Now divide (rem_hi << 64) by bh using 128-bit long division (64 steps or
    // 2x 32-bit Knuth steps)
    unsigned __int128 r = (unsigned __int128)rem_hi << 64;
    uint64_t qlo = (uint64_t)(r / bh);
    // Check if rem_hi == bh (when bh == 2^63 -> q = 2^65)
    if (rem_hi == bh) {
        x_out[0] = 0u;
        x_out[1] = 0u;
        x_out[2] = 2u;
        return;
    }
    x_out[0] = (uint32_t)qlo;
    x_out[1] = (uint32_t)(qlo >> 32);
    x_out[2] = 1u;
}

// Precision-doubling Newton-Raphson reciprocal X <= floor(2^(64*m) / B)
// with guaranteed 0 <= exact_X - X <= 1 for normalized m-limb B (m >= 2,
// B[m-1] >= 2^31). Writes m + 1 limbs into x_out.
static bm_status bg_newton_inv(const uint32_t *B, uint32_t m, uint32_t *x_out,
                               uint32_t threads, uint32_t *steps_out)
{
    uint32_t ks[32];
    uint32_t nk = 0u;
    ks[nk++] = m;
    while (ks[nk - 1u] > 2u) {
        uint32_t prev = (ks[nk - 1u] + 2u) >> 1;
        if (prev < 2u) prev = 2u;
        ks[nk++] = prev;
    }
    // Reverse ks
    for (uint32_t i = 0u; i < nk / 2u; i++) {
        uint32_t t = ks[i];
        ks[i] = ks[nk - 1u - i];
        ks[nk - 1u - i] = t;
    }
    if (steps_out != NULL) *steps_out = nk - 1u;

    uint32_t *X = (uint32_t *)bg_alloc_aligned((size_t)(m + 4u) * 4u);
    uint32_t *X_new = (uint32_t *)bg_alloc_aligned((size_t)(m + 4u) * 4u);
    uint32_t *T = (uint32_t *)bg_alloc_aligned((size_t)(2u * m + 8u) * 4u);
    uint32_t *S = (uint32_t *)bg_alloc_aligned((size_t)(m + 4u) * 4u);
    uint32_t *D = (uint32_t *)bg_alloc_aligned((size_t)(2u * m + 8u) * 4u);
    if (X == NULL || X_new == NULL || T == NULL || S == NULL || D == NULL) {
        free(X);
        free(X_new);
        free(T);
        free(S);
        free(D);
        return BM_ERR_MEMORY;
    }

    uint32_t h = ks[0]; // == 2
    bg_init_inv2(B[m - 2u], B[m - 1u], X);

    bm_status st = BM_OK;
    for (uint32_t si = 1u; si < nk && st == BM_OK; si++) {
        const uint32_t k = ks[si];
        const uint32_t *Bk = B + (m - k);
        // T = Bk * X  (k limbs x (h + 1) limbs -> k + h + 1 limbs)
        st = bg_mul_single(Bk, k, X, h + 1u, T, threads, NULL);
        if (st != BM_OK) break;

        // target = beta^(k + h) -> compare T against beta^(k + h)
        const uint32_t kh = k + h;
        int t_gt_target = 0;
        if (T[kh] > 1u) {
            t_gt_target = 1;
        } else if (T[kh] == 1u) {
            for (uint32_t i = 0u; i < kh; i++) {
                if (T[i] != 0u) {
                    t_gt_target = 1;
                    break;
                }
            }
        }

        const uint32_t sh1 = h - 1u;
        const uint32_t sh2 = h + 1u;
        const uint32_t s_len = k - h + 2u; // R has <= k + 1 limbs -> R >> sh1 has <= k - h + 2 limbs
        memset(S, 0, (size_t)s_len * 4u);

        if (!t_gt_target) {
            // R = beta^(k + h) - T; shift right by sh1 limbs (floor)
            // Compute R in-place into T[0..kh]:
            uint64_t br = 0ull;
            for (uint32_t i = 0u; i < kh; i++) {
                const uint64_t sub = (uint64_t)T[i] + br;
                T[i] = (uint32_t)(0ull - sub);
                br = (sub > 0ull) ? 1ull : 0ull;
            }
            T[kh] = (uint32_t)(1ull - (uint64_t)T[kh] - br);
            for (uint32_t i = 0u; i < s_len && sh1 + i <= kh; i++) {
                S[i] = T[sh1 + i];
            }
            // D = (X * S) >> sh2
            st = bg_mul_single(X, h + 1u, S, s_len, D, threads, NULL);
            if (st != BM_OK) break;
            const uint32_t d_tot = h + 1u + s_len;
            const uint32_t d_hi_len = d_tot > sh2 ? d_tot - sh2 : 0u;
            // X_new = (X << (k - h)) + D_hi
            memset(X_new, 0, (size_t)(k + 1u) * 4u);
            for (uint32_t i = 0u; i <= h; i++) X_new[i + (k - h)] = X[i];
            bg_add_u32(X_new, X_new, k + 1u, D + sh2, d_hi_len, k + 1u);
        } else {
            // R = T - beta^(k + h); ceil(R / beta^sh1)
            T[kh] -= 1u;
            uint32_t any_lo = 0u;
            for (uint32_t i = 0u; i < sh1; i++) any_lo |= T[i];
            for (uint32_t i = 0u; i < s_len && sh1 + i <= kh; i++) {
                S[i] = T[sh1 + i];
            }
            if (any_lo != 0u) bg_add_small_u32(S, s_len, 1u);
            st = bg_mul_single(X, h + 1u, S, s_len, D, threads, NULL);
            if (st != BM_OK) break;
            const uint32_t d_tot = h + 1u + s_len;
            uint32_t any_d = 0u;
            for (uint32_t i = 0u; i < sh2 && i < d_tot; i++) any_d |= D[i];
            const uint32_t d_hi_len = d_tot > sh2 ? d_tot - sh2 : 0u;
            if (any_d != 0u && d_hi_len > 0u) {
                bg_add_small_u32(D + sh2, d_hi_len, 1u);
            }
            memset(X_new, 0, (size_t)(k + 1u) * 4u);
            for (uint32_t i = 0u; i <= h; i++) X_new[i + (k - h)] = X[i];
            bg_sub_u32(X_new, X_new, k + 1u, D + sh2, d_hi_len, k + 1u);
        }
        memcpy(X, X_new, (size_t)(k + 1u) * 4u);
        h = k;
    }

    if (st == BM_OK) memcpy(x_out, X, (size_t)(m + 1u) * 4u);
    free(X);
    free(X_new);
    free(T);
    free(S);
    free(D);
    return st;
}

bm_status bm_cpu_bigint_divrem_u32(const uint32_t *a, uint32_t n_a,
                                   const uint32_t *b, uint32_t n_b,
                                   uint32_t *q_out, uint32_t *r_out,
                                   const bm_bigint_params *params,
                                   bm_bigint_info *info)
{
    bm_status pst = bm_bigint_params_check(params, BM_BIGINT_FLAG_NONE);
    if (pst != BM_OK) return pst;
    if (a == NULL || b == NULL || q_out == NULL || r_out == NULL ||
        n_a == 0u || n_b == 0u) {
        return BM_ERR_ARG;
    }
    if (n_a > BM_BIGINT_MAX_DIV_LIMBS || n_b > BM_BIGINT_MAX_DIV_LIMBS) {
        return BM_ERR_RANGE;
    }
    const size_t a_bytes = (size_t)n_a * 4u;
    const size_t b_bytes = (size_t)n_b * 4u;
    if (bg_ranges_overlap(q_out, a_bytes, a, a_bytes) ||
        bg_ranges_overlap(q_out, a_bytes, b, b_bytes) ||
        bg_ranges_overlap(r_out, b_bytes, a, a_bytes) ||
        bg_ranges_overlap(r_out, b_bytes, b, b_bytes) ||
        bg_ranges_overlap(q_out, a_bytes, r_out, b_bytes)) {
        return BM_ERR_ARG;
    }

    const uint32_t eb = bg_eff_len(b, n_b);
    if (eb == 0u) return BM_ERR_RANGE;
    const uint32_t ea = bg_eff_len(a, n_a);
    const uint32_t nt = bg_resolve_threads(params);
    uint32_t steps = 0u;
    bm_status st = BM_OK;

    if (ea == 0u || bg_cmp_u32(a, ea, b, eb) < 0) {
        memset(q_out, 0, a_bytes);
        memset(r_out, 0, b_bytes);
        if (ea > 0u) memcpy(r_out, a, (size_t)ea * 4u);
    } else if (eb <= BG_DIV_SMALL_MAX || ea <= BG_DIV_SMALL_MAX) {
        st = bg_divrem_knuth(a, n_a, b, n_b, q_out, r_out);
    } else {
        // Newton-Raphson reciprocal division on effective lengths (ea, eb)
        uint32_t m = eb;
        const uint32_t min_m = (ea + 15u) / 16u;
        if (m < min_m) m = min_m;
        if (m < 2u) m = 2u;

        const uint32_t z_b = m - eb;
        const uint32_t s_b = (uint32_t)__builtin_clz(b[eb - 1u]);
        const uint32_t S_bits = 32u * z_b + s_b;
        const uint32_t a_sh_len = ea + z_b + 1u;

        uint32_t *B = (uint32_t *)bg_alloc_aligned((size_t)m * 4u);
        uint32_t *A = (uint32_t *)bg_alloc_aligned((size_t)(ea + m + 2u) * 4u);
        uint32_t *X = (uint32_t *)bg_alloc_aligned((size_t)(m + 2u) * 4u);
        uint32_t *W = (uint32_t *)bg_alloc_aligned((size_t)(2u * m + 2u) * 4u);
        uint32_t *P = (uint32_t *)bg_alloc_aligned((size_t)(2u * m + 4u) * 4u);
        uint32_t *rem = (uint32_t *)bg_alloc_aligned((size_t)(m + 2u) * 4u);
        uint32_t *qc = (uint32_t *)bg_alloc_aligned((size_t)(m + 2u) * 4u);
        if (!B || !A || !X || !W || !P || !rem || !qc) {
            free(B);
            free(A);
            free(X);
            free(W);
            free(P);
            free(rem);
            free(qc);
            return BM_ERR_MEMORY;
        }
        bg_shl_bits(B, m, b, eb, S_bits);
        bg_shl_bits(A, ea + m, a, ea, S_bits);
        st = bg_newton_inv(B, m, X, nt, &steps);

        if (st == BM_OK) {
            memset(q_out, 0, a_bytes);
            memset(rem, 0, (size_t)(m + 2u) * 4u);
            const uint32_t n_chunks = (ea + m - 1u) / m;
            for (int64_t ci = (int64_t)n_chunks - 1; ci >= 0 && st == BM_OK;
                 ci--) {
                const uint32_t c = (uint32_t)ci;
                memset(W, 0, (size_t)(2u * m) * 4u);
                if (c == n_chunks - 1u) {
                    const uint32_t off = c * m;
                    const uint32_t copy_n =
                        (a_sh_len > off) ? (a_sh_len - off) : 0u;
                    if (copy_n > 0u) {
                        const uint32_t cn =
                            copy_n < 2u * m ? copy_n : 2u * m;
                        memcpy(W, A + off, (size_t)cn * 4u);
                    }
                } else {
                    memcpy(W, A + (size_t)c * m, (size_t)m * 4u);
                    memcpy(W + m, rem, (size_t)m * 4u);
                }
                // qc = (W_top * X) >> (m + 1), W_top = W[m-1 .. 2m-1] (m+1 limbs)
                st = bg_mul_single(W + (m - 1u), m + 1u, X, m + 1u, P, nt, NULL);
                if (st != BM_OK) break;
                memcpy(qc, P + (m + 1u), (size_t)m * 4u);
                // P = qc * B (m x m -> 2m limbs)
                st = bg_mul_single(qc, m, B, m, P, nt, NULL);
                if (st != BM_OK) break;
                // rem = W - P (2m limbs, fits in m+1 limbs)
                bg_sub_u32(W, W, 2u * m, P, 2u * m, 2u * m);
                memcpy(rem, W, (size_t)(m + 1u) * 4u);
                while (bg_cmp_u32(rem, m + 1u, B, m) >= 0) {
                    bg_sub_u32(rem, rem, m + 1u, B, m, m + 1u);
                    bg_add_small_u32(qc, m, 1u);
                }
                const uint32_t dst_off = c * m;
                const uint32_t dst_n =
                    (n_a - dst_off < m) ? (n_a - dst_off) : m;
                memcpy(q_out + dst_off, qc, (size_t)dst_n * 4u);
            }
            if (st == BM_OK) {
                memset(r_out, 0, b_bytes);
                bg_shr_bits(r_out, n_b, rem, m, S_bits);
            }
        }
        free(B);
        free(A);
        free(X);
        free(W);
        free(P);
        free(rem);
        free(qc);
    }

    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = 1u;
        info->steps = steps;
        info->bytes_in = (uint64_t)a_bytes + (uint64_t)b_bytes;
        info->bytes_out = (uint64_t)a_bytes + (uint64_t)b_bytes;
    }
    return st;
}

// Exact bit-by-bit / small integer square root for n_a <= 64 limbs
static void bg_isqrt_small(const uint32_t *a, uint32_t n_a, uint32_t *s_out,
                           uint32_t *r_out)
{
    const uint32_t n_s = bm_bigint_isqrt_s_limbs(n_a);
    const uint32_t n_r = n_s + 1u;
    memset(s_out, 0, (size_t)n_s * 4u);
    if (r_out != NULL) memset(r_out, 0, (size_t)n_r * 4u);
    const uint32_t ea = bg_eff_len(a, n_a);
    if (ea == 0u) return;
    const uint32_t ns_e = (ea + 1u) >> 1;

    const uint32_t bits =
        (ea - 1u) * 32u + (32u - (uint32_t)__builtin_clz(a[ea - 1u]));
    const uint32_t s_bits = (bits + 1u) >> 1;

    uint32_t rem[BG_ISQRT_SMALL_MAX + 2u];
    uint32_t cand[BG_ISQRT_SMALL_MAX + 2u];
    memset(rem, 0, sizeof rem);
    // Binary digit-by-digit restoring integer square root (2 bits at a time)
    for (int32_t b = (int32_t)s_bits - 1; b >= 0; b--) {
        // rem = (rem << 2) | next 2 bits of a at bit positions 2*b+1, 2*b
        const uint32_t bp = (uint32_t)b * 2u;
        const uint32_t w = bp >> 5;
        const uint32_t sh = bp & 31u;
        const uint32_t two_bits = (w < ea) ? ((a[w] >> sh) & 3u) : 0u;
        uint32_t c = two_bits;
        for (uint32_t i = 0u; i <= ns_e; i++) {
            const uint32_t v = rem[i];
            rem[i] = (v << 2) | c;
            c = v >> 30;
        }
        // cand = (s_out << 2) | 1
        c = 1u;
        for (uint32_t i = 0u; i < ns_e; i++) {
            const uint32_t v = s_out[i];
            cand[i] = (v << 2) | c;
            c = v >> 30;
        }
        cand[ns_e] = c;
        // s_out <<= 1
        uint32_t sc = 0u;
        for (uint32_t i = 0u; i < ns_e; i++) {
            const uint32_t v = s_out[i];
            s_out[i] = (v << 1) | sc;
            sc = v >> 31;
        }
        if (bg_cmp_u32(rem, ns_e + 1u, cand, ns_e + 1u) >= 0) {
            bg_sub_u32(rem, rem, ns_e + 1u, cand, ns_e + 1u, ns_e + 1u);
            s_out[0] |= 1u;
        }
    }
    if (r_out != NULL) memcpy(r_out, rem, (size_t)(ns_e + 1u) * 4u);
}

// Exact 65-bit initial inverse sqrt Y0 = floor(2^128 / sqrt(A4)) where A4 has
// 4 uint32_t limbs in [2^126, 2^128). Writes 3 uint32_t limbs into y_out.
static void bg_init_invsqrt2(const uint32_t a4[4], uint32_t y_out[3])
{
    // Find largest Y in [2^64, 2^65] with Y^2 * A4 <= 2^256 (exact 65-bit
    // binary search, 65 tiny 4x4 limb multiplies!)
    uint32_t y[3] = {0u, 0u, 0u};
    uint32_t y2[6];
    uint32_t prod[10];
    for (int bit = 64; bit >= 0; bit--) {
        y[bit >> 5] |= 1u << (bit & 31);
        bg_mul_schoolbook(y, 3u, y, 3u, y2);
        bg_mul_schoolbook(y2, 6u, a4, 4u, prod);
        // Check prod <= 2^256 (i.e. prod[9]==0 && (prod[8]==0 || (prod[8]==1 &&
        // prod[0..7]==0)))
        int ok = 1;
        if (prod[9] != 0u || prod[8] > 1u) {
            ok = 0;
        } else if (prod[8] == 1u) {
            for (int i = 0; i < 8; i++) {
                if (prod[i] != 0u) {
                    ok = 0;
                    break;
                }
            }
        }
        if (!ok) y[bit >> 5] &= ~(1u << (bit & 31));
    }
    y_out[0] = y[0];
    y_out[1] = y[1];
    y_out[2] = y[2];
}

bm_status bm_cpu_bigint_isqrt_u32(const uint32_t *a, uint32_t n_a,
                                  uint32_t *s_out, uint32_t *r_out,
                                  const bm_bigint_params *params,
                                  bm_bigint_info *info)
{
    bm_status pst = bm_bigint_params_check(params, BM_BIGINT_FLAG_NONE);
    if (pst != BM_OK) return pst;
    if (a == NULL || s_out == NULL || n_a == 0u) return BM_ERR_ARG;
    if (n_a > BM_BIGINT_MAX_ISQRT_LIMBS) return BM_ERR_RANGE;

    const uint32_t n_s = bm_bigint_isqrt_s_limbs(n_a);
    const uint32_t n_r = bm_bigint_isqrt_r_limbs(n_a);
    const size_t a_bytes = (size_t)n_a * 4u;
    const size_t s_bytes = (size_t)n_s * 4u;
    const size_t r_bytes = (size_t)n_r * 4u;
    if (bg_ranges_overlap(s_out, s_bytes, a, a_bytes) ||
        (r_out != NULL && (bg_ranges_overlap(r_out, r_bytes, a, a_bytes) ||
                           bg_ranges_overlap(r_out, r_bytes, s_out, s_bytes)))) {
        return BM_ERR_ARG;
    }

    const uint32_t ea = bg_eff_len(a, n_a);
    const uint32_t nt = bg_resolve_threads(params);
    uint32_t steps = 0u;
    bm_status st = BM_OK;

    if (ea == 0u) {
        memset(s_out, 0, s_bytes);
        if (r_out != NULL) memset(r_out, 0, r_bytes);
    } else if (ea <= BG_ISQRT_SMALL_MAX) {
        bg_isqrt_small(a, n_a, s_out, r_out);
    } else {
        // Division-free Newton-Raphson inverse square root on normalized 2*m limbs
        const uint32_t m = (ea + 1u) >> 1;
        const uint32_t a_bits =
            (ea - 1u) * 32u + (32u - (uint32_t)__builtin_clz(a[ea - 1u]));
        const uint32_t S_half = (64u * m - a_bits) >> 1;

        uint32_t ks[32];
        uint32_t nk = 0u;
        ks[nk++] = m;
        while (ks[nk - 1u] > 2u) {
            uint32_t prev = (ks[nk - 1u] + 2u) >> 1;
            if (prev < 2u) prev = 2u;
            ks[nk++] = prev;
        }
        for (uint32_t i = 0u; i < nk / 2u; i++) {
            uint32_t t = ks[i];
            ks[i] = ks[nk - 1u - i];
            ks[nk - 1u - i] = t;
        }
        steps = nk - 1u;

        uint32_t *A = (uint32_t *)bg_alloc_aligned((size_t)(2u * m + 4u) * 4u);
        uint32_t *Y = (uint32_t *)bg_alloc_aligned((size_t)(m + 4u) * 4u);
        uint32_t *Y_new = (uint32_t *)bg_alloc_aligned((size_t)(m + 4u) * 4u);
        uint32_t *Y2 = (uint32_t *)bg_alloc_aligned((size_t)(2u * m + 8u) * 4u);
        uint32_t *T = (uint32_t *)bg_alloc_aligned((size_t)(3u * m + 12u) * 4u);
        uint32_t *Sv = (uint32_t *)bg_alloc_aligned((size_t)(m + 6u) * 4u);
        uint32_t *D = (uint32_t *)bg_alloc_aligned((size_t)(2u * m + 12u) * 4u);
        if (!A || !Y || !Y_new || !Y2 || !T || !Sv || !D) {
            free(A);
            free(Y);
            free(Y_new);
            free(Y2);
            free(T);
            free(Sv);
            free(D);
            return BM_ERR_MEMORY;
        }
        bg_shl_bits(A, 2u * m, a, ea, 2u * S_half);
        uint32_t h = ks[0]; // 2
        bg_init_invsqrt2(A + (2u * m - 4u), Y);

        for (uint32_t si = 1u; si < nk && st == BM_OK; si++) {
            const uint32_t k = ks[si];
            const uint32_t drop_a = k > 2u ? (k - 2u) : 0u;
            const uint32_t a_hi_len = 2u * k - drop_a;
            const uint32_t *A_hi = A + (2u * m - 2u * k) + drop_a;
            // Y2 = Y * Y (squaring)
            st = bg_mul_single(Y, h + 1u, Y, h + 1u, Y2, nt, NULL);
            if (st != BM_OK) break;
            const uint32_t y2_len = 2u * h + 2u;
            st = bg_mul_single(A_hi, a_hi_len, Y2, y2_len, T, nt, NULL);
            if (st != BM_OK) break;

            const uint32_t t_len = a_hi_len + y2_len;
            const uint32_t tgt = 2u * k + 2u * h - drop_a;
            int t_gt = 0;
            for (uint32_t i = tgt + 1u; i < t_len; i++) {
                if (T[i] != 0u) t_gt = 1;
            }
            if (!t_gt && T[tgt] > 1u) t_gt = 1;
            if (!t_gt && T[tgt] == 1u) {
                for (uint32_t i = 0u; i < tgt; i++) {
                    if (T[i] != 0u) {
                        t_gt = 1;
                        break;
                    }
                }
            }

            const uint32_t sh1 = k + 2u * h - drop_a - 1u;
            const uint32_t sh2 = h + 1u;
            const uint32_t s_len = (tgt >= sh1 ? tgt - sh1 : 0u) + 2u;
            memset(Sv, 0, (size_t)s_len * 4u);

            if (!t_gt) {
                uint64_t br = 0ull;
                for (uint32_t i = 0u; i < tgt; i++) {
                    const uint64_t sub = (uint64_t)T[i] + br;
                    T[i] = (uint32_t)(0ull - sub);
                    br = (sub > 0ull) ? 1ull : 0ull;
                }
                T[tgt] = (uint32_t)(1ull - (uint64_t)T[tgt] - br);
                for (uint32_t i = 0u; i < s_len && sh1 + i <= tgt; i++) {
                    Sv[i] = T[sh1 + i];
                }
                st = bg_mul_single(Y, h + 1u, Sv, s_len, D, nt, NULL);
                if (st != BM_OK) break;
                const uint32_t d_tot = h + 1u + s_len;
                // Shift right by (32*sh2 + 1) bits
                bg_shr_bits(T, k + 2u, D, d_tot, 32u * sh2 + 1u);
                memset(Y_new, 0, (size_t)(k + 1u) * 4u);
                for (uint32_t i = 0u; i <= h; i++) Y_new[i + (k - h)] = Y[i];
                bg_add_u32(Y_new, Y_new, k + 1u, T, k + 2u, k + 1u);
            } else {
                // T -= beta^tgt
                bg_sub_small_u32(T + tgt, t_len - tgt, 1u);
                uint32_t any_lo = 0u;
                for (uint32_t i = 0u; i < sh1; i++) any_lo |= T[i];
                for (uint32_t i = 0u; i < s_len && sh1 + i < t_len; i++) {
                    Sv[i] = T[sh1 + i];
                }
                if (any_lo != 0u) bg_add_small_u32(Sv, s_len, 1u);
                st = bg_mul_single(Y, h + 1u, Sv, s_len, D, nt, NULL);
                if (st != BM_OK) break;
                const uint32_t d_tot = h + 1u + s_len;
                uint32_t any_d = (sh2 < d_tot) ? (D[sh2] & 1u) : 0u;
                for (uint32_t i = 0u; i < sh2 && i < d_tot; i++) any_d |= D[i];
                bg_shr_bits(T, k + 2u, D, d_tot, 32u * sh2 + 1u);
                if (any_d != 0u) bg_add_small_u32(T, k + 2u, 1u);
                memset(Y_new, 0, (size_t)(k + 1u) * 4u);
                for (uint32_t i = 0u; i <= h; i++) Y_new[i + (k - h)] = Y[i];
                bg_sub_u32(Y_new, Y_new, k + 1u, T, k + 2u, k + 1u);
            }
            memcpy(Y, Y_new, (size_t)(k + 1u) * 4u);
            h = k;
        }

        if (st == BM_OK) {
            // S0 = floor(A_top * Y / beta^(m + 1)), A_top = A[m-1 .. 2m-1]
            st = bg_mul_single(A + (m - 1u), m + 1u, Y, m + 1u, T, nt, NULL);
        }
        if (st == BM_OK) {
            memset(s_out, 0, s_bytes);
            bg_shr_bits(s_out, m, T + (m + 1u), m + 1u, S_half);
            // P = s_out^2 (squaring on effective m limbs)
            st = bg_mul_single(s_out, m, s_out, m, Y2, nt, NULL);
        }
        if (st == BM_OK) {
            const uint32_t p_len = 2u * m;
            // Adjust s_out down while P > a
            while (bg_cmp_u32(Y2, p_len, a, ea) > 0) {
                bg_sub_small_u32(s_out, m, 1u);
                // P -= 2*s_out + 1
                bg_shl_bits(T, m + 1u, s_out, m, 1u);
                T[0] |= 1u;
                bg_sub_u32(Y2, Y2, p_len, T, m + 1u, p_len);
            }
            // Adjust s_out up while a - P >= 2*s_out + 1
            bg_sub_u32(A, a, ea, Y2, p_len, ea);
            for (;;) {
                bg_shl_bits(T, m + 1u, s_out, m, 1u);
                T[0] |= 1u;
                if (bg_cmp_u32(A, ea, T, m + 1u) < 0) break;
                bg_sub_u32(A, A, ea, T, m + 1u, ea);
                bg_add_small_u32(s_out, m, 1u);
            }
            if (r_out != NULL) {
                memset(r_out, 0, r_bytes);
                const uint32_t copy_r = ea < n_r ? ea : n_r;
                memcpy(r_out, A, (size_t)copy_r * 4u);
            }
        }
        free(A);
        free(Y);
        free(Y_new);
        free(Y2);
        free(T);
        free(Sv);
        free(D);
    }

    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = 1u;
        info->steps = steps;
        info->bytes_in = (uint64_t)a_bytes;
        info->bytes_out = (uint64_t)s_bytes + (r_out != NULL ? r_bytes : 0ull);
    }
    return st;
}

// ---------------------------------------------------------------------------
// Batched 512/1024/2048/4096-Bit Montgomery Modular Exponentiation (64b Limbs)
// ---------------------------------------------------------------------------

static inline uint64_t bg_mont_inv64(uint64_t m0)
{
    uint64_t inv = 1ull;
    inv *= 2ull - m0 * inv;
    inv *= 2ull - m0 * inv;
    inv *= 2ull - m0 * inv;
    inv *= 2ull - m0 * inv;
    inv *= 2ull - m0 * inv;
    inv *= 2ull - m0 * inv;
    return 0ull - inv;
}

static inline void bg_load_u64(uint64_t *dst, const uint32_t *src, uint32_t K)
{
    memcpy(dst, src, (size_t)K * 8u);
}

static inline void bg_store_u64(uint32_t *dst, const uint64_t *src, uint32_t K)
{
    memcpy(dst, src, (size_t)K * 8u);
}

static inline int bg_ge_u64(const uint64_t *a, const uint64_t *b, uint32_t K)
{
    for (uint32_t i = K; i > 0u; i--) {
        if (a[i - 1u] != b[i - 1u]) return a[i - 1u] > b[i - 1u];
    }
    return 1;
}

static inline void bg_sub_u64(uint64_t *dst, const uint64_t *a,
                              const uint64_t *b, uint32_t K)
{
    unsigned __int128 br = 0;
    for (uint32_t i = 0u; i < K; i++) {
        const unsigned __int128 ai = a[i];
        const unsigned __int128 bi = (unsigned __int128)b[i] + br;
        dst[i] = (uint64_t)(ai - bi);
        br = (ai < bi) ? 1 : 0;
    }
}

static inline void bg_dbl_mod_u64(uint64_t *a, const uint64_t *m, uint32_t K)
{
    uint64_t c = 0ull;
    for (uint32_t i = 0u; i < K; i++) {
        const uint64_t v = a[i];
        a[i] = (v << 1) | c;
        c = v >> 63;
    }
    if (c != 0ull || bg_ge_u64(a, m, K)) bg_sub_u64(a, a, m, K);
}

// Generic K-limb (K in {8, 16, 32, 64}) CIOS Montgomery multiplication
#define BG_DEF_MONT_SPEC(K, WIN_BITS, LOG2_K)                                  \
    static inline void bg_cios_mul_##K(const uint64_t a[K],                    \
                                       const uint64_t b[K],                    \
                                       const uint64_t m[K], uint64_t m_inv,    \
                                       uint64_t out[K])                        \
    {                                                                          \
        uint64_t t[K + 2];                                                     \
        memset(t, 0, sizeof t);                                                \
        for (uint32_t i = 0u; i < K; i++) {                                    \
            const uint64_t bi = b[i];                                          \
            unsigned __int128 c = 0;                                           \
            for (uint32_t j = 0u; j < K; j++) {                                \
                c += (unsigned __int128)a[j] * bi + t[j];                      \
                t[j] = (uint64_t)c;                                            \
                c >>= 64;                                                      \
            }                                                                  \
            c += t[K];                                                         \
            t[K] = (uint64_t)c;                                                \
            t[K + 1] = (uint64_t)(c >> 64);                                    \
            const uint64_t q = t[0] * m_inv;                                   \
            c = ((unsigned __int128)q * m[0] + t[0]) >> 64;                    \
            for (uint32_t j = 1u; j < K; j++) {                                \
                c += (unsigned __int128)q * m[j] + t[j];                       \
                t[j - 1u] = (uint64_t)c;                                       \
                c >>= 64;                                                      \
            }                                                                  \
            c += t[K];                                                         \
            t[K - 1u] = (uint64_t)c;                                           \
            t[K] = t[K + 1] + (uint64_t)(c >> 64);                             \
            t[K + 1] = 0ull;                                                   \
        }                                                                      \
        if (t[K] != 0ull || bg_ge_u64(t, m, K)) {                              \
            bg_sub_u64(out, t, m, K);                                          \
        } else {                                                               \
            memcpy(out, t, (size_t)K * 8u);                                    \
        }                                                                      \
    }                                                                          \
    static inline void bg_sos_sqr_##K(const uint64_t a[K],                     \
                                      const uint64_t m[K], uint64_t m_inv,     \
                                      uint64_t out[K])                         \
    {                                                                          \
        uint64_t t[2 * K + 1];                                                 \
        memset(t, 0, sizeof t);                                                \
        for (uint32_t i = 0u; i < K; i++) {                                    \
            const uint64_t ai = a[i];                                          \
            unsigned __int128 c = 0;                                           \
            for (uint32_t j = i + 1u; j < K; j++) {                            \
                c += (unsigned __int128)ai * a[j] + t[i + j];                  \
                t[i + j] = (uint64_t)c;                                        \
                c >>= 64;                                                      \
            }                                                                  \
            t[i + K] = (uint64_t)c;                                            \
        }                                                                      \
        uint64_t sh_c = 0ull;                                                  \
        for (uint32_t i = 0u; i < 2u * K; i++) {                               \
            const uint64_t v = t[i];                                           \
            t[i] = (v << 1) | sh_c;                                            \
            sh_c = v >> 63;                                                    \
        }                                                                      \
        t[2u * K] = sh_c;                                                      \
        unsigned __int128 dc = 0;                                              \
        for (uint32_t i = 0u; i < K; i++) {                                    \
            const unsigned __int128 sq = (unsigned __int128)a[i] * a[i];       \
            dc += (unsigned __int128)(uint64_t)sq + t[2u * i];                 \
            t[2u * i] = (uint64_t)dc;                                          \
            dc >>= 64;                                                         \
            dc += (unsigned __int128)(uint64_t)(sq >> 64) + t[2u * i + 1u];    \
            t[2u * i + 1u] = (uint64_t)dc;                                     \
            dc >>= 64;                                                         \
        }                                                                      \
        t[2u * K] += (uint64_t)dc;                                             \
        for (uint32_t i = 0u; i < K; i++) {                                    \
            const uint64_t q = t[i] * m_inv;                                   \
            unsigned __int128 c = ((unsigned __int128)q * m[0] + t[i]) >> 64;  \
            for (uint32_t j = 1u; j < K; j++) {                                \
                c += (unsigned __int128)q * m[j] + t[i + j];                   \
                t[i + j] = (uint64_t)c;                                        \
                c >>= 64;                                                      \
            }                                                                  \
            for (uint32_t j = i + K; c != 0 && j <= 2u * K; j++) {             \
                c += t[j];                                                     \
                t[j] = (uint64_t)c;                                            \
                c >>= 64;                                                      \
            }                                                                  \
        }                                                                      \
        if (t[2u * K] != 0ull || bg_ge_u64(t + K, m, K)) {                     \
            bg_sub_u64(out, t + K, m, K);                                      \
        } else {                                                               \
            memcpy(out, t + K, (size_t)K * 8u);                                \
        }                                                                      \
    }                                                                          \
    static BG_NOINLINE bm_status bg_modexp_one_##K(                            \
        const uint32_t *a_in, const uint32_t *e_in, const uint32_t *m_in,      \
        uint32_t *out_u32)                                                     \
    {                                                                          \
        if ((m_in[0] & 1u) == 0u) return BM_ERR_RANGE;                         \
        uint64_t m[K], a[K], e[K];                                             \
        bg_load_u64(m, m_in, K);                                               \
        bg_load_u64(a, a_in, K);                                               \
        bg_load_u64(e, e_in, K);                                               \
        /* Check m == 1 -> result is 0 */                                      \
        uint64_t m_hi_or = 0ull;                                               \
        for (uint32_t i = 1u; i < K; i++) m_hi_or |= m[i];                     \
        if (m[0] == 1ull && m_hi_or == 0ull) {                                 \
            memset(out_u32, 0, (size_t)K * 8u);                                \
            return BM_OK;                                                      \
        }                                                                      \
        const uint64_t m_inv = bg_mont_inv64(m[0]);                            \
        /* Compute R mod m = 2^(64*K) mod m */                                 \
        uint32_t m_top = K - 1u;                                               \
        while (m_top > 0u && m[m_top] == 0ull) m_top--;                        \
        const uint32_t m_bits =                                                \
            m_top * 64u + (64u - (uint32_t)__builtin_clzll(m[m_top]));         \
        uint64_t r_mod[K];                                                     \
        memset(r_mod, 0, sizeof r_mod);                                        \
        /* Start from 2^m_bits - m in (0, m) */                                \
        {                                                                      \
            unsigned __int128 br = 0;                                          \
            for (uint32_t i = 0u; i <= m_top; i++) {                           \
                const unsigned __int128 bi = (unsigned __int128)m[i] + br;     \
                r_mod[i] = (uint64_t)(0 - bi);                                 \
                br = (bi > 0) ? 1 : 0;                                         \
            }                                                                  \
            const uint32_t top_b = m_bits & 63u;                               \
            if (top_b != 0u) r_mod[m_top] &= ((1ull << top_b) - 1ull);         \
        }                                                                      \
        for (uint32_t i = m_bits; i < 64u * K; i++) {                          \
            bg_dbl_mod_u64(r_mod, m, K);                                       \
        }                                                                      \
        /* Compute R^2 mod m via 64 doublings + log2(K) Mont squarings */      \
        uint64_t r2[K];                                                        \
        memcpy(r2, r_mod, sizeof r2);                                          \
        for (uint32_t i = 0u; i < 64u; i++) bg_dbl_mod_u64(r2, m, K);          \
        for (uint32_t i = 0u; i < LOG2_K; i++) bg_sos_sqr_##K(r2, m, m_inv, r2); \
        /* a_mont = MontMul(a, R^2 mod m) automatically reduces any a < R */   \
        uint64_t a_mont[K];                                                    \
        bg_cios_mul_##K(a, r2, m, m_inv, a_mont);                              \
        /* Precompute odd powers tab[t] = a^(2*t + 1) in Montgomery form */    \
        const uint32_t n_odd = 1u << (WIN_BITS - 1u);                          \
        uint64_t tab[1u << (WIN_BITS - 1u)][K];                                \
        uint64_t a2[K];                                                        \
        memcpy(tab[0], a_mont, sizeof a_mont);                                 \
        bg_sos_sqr_##K(a_mont, m, m_inv, a2);                                  \
        for (uint32_t t = 1u; t < n_odd; t++) {                                \
            bg_cios_mul_##K(tab[t - 1u], a2, m, m_inv, tab[t]);                \
        }                                                                      \
        /* Find highest set bit of exponent e */                               \
        int32_t bit = (int32_t)(64u * K) - 1;                                  \
        while (bit >= 0 && ((e[bit >> 6] >> (bit & 63)) & 1ull) == 0ull) {     \
            bit--;                                                             \
        }                                                                      \
        uint64_t acc[K];                                                       \
        memcpy(acc, r_mod, sizeof acc);                                        \
        int started = 0;                                                       \
        while (bit >= 0) {                                                     \
            if (((e[bit >> 6] >> (bit & 63)) & 1ull) == 0ull) {                \
                if (started) bg_sos_sqr_##K(acc, m, m_inv, acc);               \
                bit--;                                                         \
            } else {                                                           \
                int32_t lo = bit - (int32_t)(WIN_BITS) + 1;                    \
                if (lo < 0) lo = 0;                                            \
                while (((e[lo >> 6] >> (lo & 63)) & 1ull) == 0ull) lo++;       \
                const uint32_t wlen = (uint32_t)(bit - lo + 1);                \
                uint32_t wval = 0u;                                            \
                for (int32_t b = bit; b >= lo; b--) {                          \
                    wval = (wval << 1) |                                       \
                           (uint32_t)((e[b >> 6] >> (b & 63)) & 1ull);         \
                }                                                              \
                if (!started) {                                                \
                    memcpy(acc, tab[wval >> 1], sizeof acc);                   \
                    started = 1;                                               \
                } else {                                                       \
                    for (uint32_t s = 0u; s < wlen; s++) {                     \
                        bg_sos_sqr_##K(acc, m, m_inv, acc);                    \
                    }                                                          \
                    bg_cios_mul_##K(acc, tab[wval >> 1], m, m_inv, acc);       \
                }                                                              \
                bit = lo - 1;                                                  \
            }                                                                  \
        }                                                                      \
        /* Convert out of Montgomery form: MontMul(acc, 1) */                  \
        uint64_t one[K];                                                       \
        memset(one, 0, sizeof one);                                            \
        one[0] = 1ull;                                                         \
        bg_cios_mul_##K(acc, one, m, m_inv, acc);                              \
        bg_store_u64(out_u32, acc, K);                                         \
        return BM_OK;                                                          \
    }

BG_DEF_MONT_SPEC(8, 4u, 3u)
BG_DEF_MONT_SPEC(16, 5u, 4u)
BG_DEF_MONT_SPEC(32, 5u, 5u)
BG_DEF_MONT_SPEC(64, 5u, 6u)

typedef struct bg_modexp_job {
    const uint32_t *a;
    const uint32_t *e;
    const uint32_t *m;
    uint32_t *out;
    uint32_t n_limbs;
    uint32_t i0;
    uint32_t i1;
    _Atomic uint32_t next;
    _Atomic int err;
} bg_modexp_job;

static BG_NOINLINE void bg_modexp_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    bg_modexp_job *J = (bg_modexp_job *)vctx;
    const uint32_t W = J->n_limbs;
    const uint32_t chunk = (W >= 64u) ? 4u : 16u;
    for (;;) {
        if (atomic_load_explicit(&J->err, memory_order_relaxed) != BM_OK) {
            return;
        }
        const uint32_t lo =
            atomic_fetch_add_explicit(&J->next, chunk, memory_order_relaxed);
        if (lo >= J->i1) return;
        const uint32_t hi = (lo + chunk < J->i1) ? lo + chunk : J->i1;
        for (uint32_t i = lo; i < hi; i++) {
            const size_t off = (size_t)i * W;
            bm_status st = BM_ERR_RANGE;
            if (W == 16u) {
                st = bg_modexp_one_8(J->a + off, J->e + off, J->m + off,
                                     J->out + off);
            } else if (W == 32u) {
                st = bg_modexp_one_16(J->a + off, J->e + off, J->m + off,
                                      J->out + off);
            } else if (W == 64u) {
                st = bg_modexp_one_32(J->a + off, J->e + off, J->m + off,
                                      J->out + off);
            } else if (W == 128u) {
                st = bg_modexp_one_64(J->a + off, J->e + off, J->m + off,
                                      J->out + off);
            }
            if (st != BM_OK) {
                atomic_store_explicit(&J->err, (int)st, memory_order_relaxed);
                return;
            }
        }
    }
}

BG_HIDDEN bm_status bm_bigint_cpu_modexp_range(
    const uint32_t *a, const uint32_t *e, const uint32_t *m, uint32_t *out,
    uint32_t n_limbs, uint32_t i0, uint32_t i1, uint32_t threads)
{
    if (i1 <= i0) return BM_OK;
    const uint32_t span = i1 - i0;
    uint32_t np = bg_resolve_t(threads);
    if (np > span) np = span;
    bg_modexp_job job = {
        .a = a,
        .e = e,
        .m = m,
        .out = out,
        .n_limbs = n_limbs,
        .i0 = i0,
        .i1 = i1,
    };
    atomic_init(&job.next, i0);
    atomic_init(&job.err, BM_OK);
    if (np == 1u) {
        bg_modexp_worker(&job, 0u);
    } else {
        bm_sme_pool_run(bg_modexp_worker, &job, np);
    }
    return (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
}

bm_status bm_cpu_bigint_modexp_u32(const uint32_t *a, const uint32_t *e,
                                   const uint32_t *m, uint32_t *out,
                                   uint32_t batch, uint32_t n_limbs,
                                   const bm_bigint_params *params,
                                   bm_bigint_info *info)
{
    bm_status pst = bm_bigint_params_check(params, BM_BIGINT_FLAG_NONE);
    if (pst != BM_OK) return pst;
    if (a == NULL || e == NULL || m == NULL || out == NULL || batch == 0u) {
        return BM_ERR_ARG;
    }
    if (n_limbs != 16u && n_limbs != 32u && n_limbs != 64u && n_limbs != 128u) {
        return BM_ERR_RANGE;
    }
    if (batch > BM_BIGINT_MAX_BATCH) return BM_ERR_RANGE;
    uint64_t bytes = 0ull;
    if (bg_mul_u64_ovf((uint64_t)batch * 4ull, n_limbs, &bytes) ||
        bytes > BM_BIGINT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (bg_ranges_overlap(out, (size_t)bytes, a, (size_t)bytes) ||
        bg_ranges_overlap(out, (size_t)bytes, e, (size_t)bytes) ||
        bg_ranges_overlap(out, (size_t)bytes, m, (size_t)bytes)) {
        return BM_ERR_ARG;
    }

    const uint32_t nt = bg_resolve_threads(params);
    bm_status st =
        bm_bigint_cpu_modexp_range(a, e, m, out, n_limbs, 0u, batch, nt);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->events = (n_limbs == 16u) ? 4u : 5u;
        info->bytes_in = bytes * 3ull;
        info->bytes_out = bytes;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Batched 128..1024-Bit Binary-Matrix (Pornin) GCD & Modular Inverse
// ---------------------------------------------------------------------------

static inline uint32_t bg_bitlen_u64(const uint64_t *a, uint32_t K)
{
    for (uint32_t i = K; i > 0u; i--) {
        if (a[i - 1u] != 0ull) {
            return (i - 1u) * 64u + (64u - (uint32_t)__builtin_clzll(a[i - 1u]));
        }
    }
    return 0u;
}

static inline uint32_t bg_ctz_u64(const uint64_t *a, uint32_t K)
{
    for (uint32_t i = 0u; i < K; i++) {
        if (a[i] != 0ull) {
            return i * 64u + (uint32_t)__builtin_ctzll(a[i]);
        }
    }
    return K * 64u;
}

static inline int bg_is_zero_u64(const uint64_t *a, uint32_t K)
{
    uint64_t x = 0ull;
    for (uint32_t i = 0u; i < K; i++) x |= a[i];
    return x == 0ull;
}

static inline int bg_is_one_u64(const uint64_t *a, uint32_t K)
{
    if (a[0] != 1ull) return 0;
    uint64_t x = 0ull;
    for (uint32_t i = 1u; i < K; i++) x |= a[i];
    return x == 0ull;
}

static inline int bg_cmp_u64(const uint64_t *a, const uint64_t *b, uint32_t K)
{
    for (uint32_t i = K; i > 0u; i--) {
        if (a[i - 1u] != b[i - 1u]) return a[i - 1u] > b[i - 1u] ? 1 : -1;
    }
    return 0;
}

static void bg_shr_u64(uint64_t *a, uint32_t K, uint32_t bits)
{
    const uint32_t w = bits >> 6;
    const uint32_t b = bits & 63u;
    if (w >= K) {
        memset(a, 0, (size_t)K * 8u);
        return;
    }
    if (b == 0u) {
        for (uint32_t i = 0u; i < K - w; i++) a[i] = a[i + w];
        for (uint32_t i = K - w; i < K; i++) a[i] = 0ull;
        return;
    }
    for (uint32_t i = 0u; i < K - w; i++) {
        const uint64_t lo = a[i + w] >> b;
        const uint64_t hi = (i + w + 1u < K) ? (a[i + w + 1u] << (64u - b)) : 0ull;
        a[i] = lo | hi;
    }
    for (uint32_t i = K - w; i < K; i++) a[i] = 0ull;
}

static void bg_shl_u64(uint64_t *a, uint32_t K, uint32_t bits)
{
    const uint32_t w = bits >> 6;
    const uint32_t b = bits & 63u;
    if (w >= K) {
        memset(a, 0, (size_t)K * 8u);
        return;
    }
    if (b == 0u) {
        for (int32_t i = (int32_t)K - 1; i >= (int32_t)w; i--) a[i] = a[i - w];
        for (uint32_t i = 0u; i < w; i++) a[i] = 0ull;
        return;
    }
    for (int32_t i = (int32_t)K - 1; i >= (int32_t)w; i--) {
        const uint64_t hi = a[i - w] << b;
        const uint64_t lo = (i > (int32_t)w) ? (a[i - w - 1] >> (64u - b)) : 0ull;
        a[i] = hi | lo;
    }
    for (uint32_t i = 0u; i < w; i++) a[i] = 0ull;
}

static inline uint64_t bg_top_bits_u64(const uint64_t *a, uint32_t K,
                                       uint32_t sh)
{
    const uint32_t w = sh >> 6;
    const uint32_t b = sh & 63u;
    if (w >= K) return 0ull;
    if (b == 0u) return a[w];
    const uint64_t lo = a[w] >> b;
    const uint64_t hi = (w + 1u < K) ? (a[w + 1u] << (64u - b)) : 0ull;
    return lo | hi;
}

// Compute dst = (f * u + g * v) >> 30 with |f| + |g| <= 2^30.
// Returns 1 if the exact signed result was negative (and negates dst to |res|).
static int bg_lincomb_shr30(uint64_t *dst, const uint64_t *u, const uint64_t *v,
                            uint32_t K, int32_t f, int32_t g)
{
    __int128 acc = 0;
    uint64_t tmp[17];
    for (uint32_t i = 0u; i < K; i++) {
        acc += (__int128)f * (__int128)(unsigned __int128)u[i] +
               (__int128)g * (__int128)(unsigned __int128)v[i];
        tmp[i] = (uint64_t)acc;
        acc >>= 64;
    }
    const int64_t top = (int64_t)acc;
    if (top < 0) {
        // Negate (tmp[0..K-1], top)
        unsigned __int128 c = 1;
        for (uint32_t i = 0u; i < K; i++) {
            c += (uint64_t)(~tmp[i]);
            tmp[i] = (uint64_t)c;
            c >>= 64;
        }
        const uint64_t top_pos = (~(uint64_t)top) + (uint64_t)c;
        for (uint32_t i = 0u; i + 1u < K; i++) {
            dst[i] = (tmp[i] >> 30) | (tmp[i + 1u] << 34);
        }
        dst[K - 1u] = (tmp[K - 1u] >> 30) | (top_pos << 34);
        return 1;
    }
    const uint64_t top_u = (uint64_t)top;
    for (uint32_t i = 0u; i + 1u < K; i++) {
        dst[i] = (tmp[i] >> 30) | (tmp[i + 1u] << 34);
    }
    dst[K - 1u] = (tmp[K - 1u] >> 30) | (top_u << 34);
    return 0;
}

// Compute dst = ((f * x + g * y) * 2^-30) mod M for odd M, 0 <= x, y < M.
static void bg_lincomb_mod_shr30(uint64_t *dst, const uint64_t *x,
                                 const uint64_t *y, const uint64_t *M,
                                 uint32_t m_inv30, uint32_t K, int32_t f,
                                 int32_t g)
{
    // First compute low 30 bits of z = f * x[0] + g * y[0]
    const uint32_t z0 =
        (uint32_t)((int64_t)f * (int64_t)(x[0] & 0x3FFFFFFFull) +
                   (int64_t)g * (int64_t)(y[0] & 0x3FFFFFFFull));
    const uint32_t k = ((0u - z0) * m_inv30) & 0x3FFFFFFFu;
    __int128 acc = 0;
    uint64_t tmp[17];
    for (uint32_t i = 0u; i < K; i++) {
        acc += (__int128)f * (__int128)(unsigned __int128)x[i] +
               (__int128)g * (__int128)(unsigned __int128)y[i] +
               (__int128)(uint64_t)k * (__int128)(unsigned __int128)M[i];
        tmp[i] = (uint64_t)acc;
        acc >>= 64;
    }
    const int64_t top = (int64_t)acc;
    // Shift signed (tmp, top) right by 30 bits
    for (uint32_t i = 0u; i + 1u < K; i++) {
        dst[i] = (tmp[i] >> 30) | (tmp[i + 1u] << 34);
    }
    dst[K - 1u] = (tmp[K - 1u] >> 30) | ((uint64_t)top << 34);
    if (top < 0) {
        // Add M to bring from (-M, 0) into [0, M)
        unsigned __int128 c = 0;
        for (uint32_t i = 0u; i < K; i++) {
            c += (unsigned __int128)dst[i] + M[i];
            dst[i] = (uint64_t)c;
            c >>= 64;
        }
    } else if (((uint64_t)top >> 30) > 0ull || bg_ge_u64(dst, M, K)) {
        bg_sub_u64(dst, dst, M, K);
    }
}

static inline void bg_half_mod_u64(uint64_t *x, const uint64_t *M, uint32_t K)
{
    uint64_t c = 0ull;
    if ((x[0] & 1ull) != 0ull) {
        unsigned __int128 s = 0;
        for (uint32_t i = 0u; i < K; i++) {
            s += (unsigned __int128)x[i] + M[i];
            x[i] = (uint64_t)s;
            s >>= 64;
        }
        c = (uint64_t)s;
    }
    for (uint32_t i = 0u; i + 1u < K; i++) {
        x[i] = (x[i] >> 1) | (x[i + 1u] << 63);
    }
    x[K - 1u] = (x[K - 1u] >> 1) | (c << 63);
}

static void bg_sub_mod_u64(uint64_t *x, const uint64_t *y, const uint64_t *M,
                           uint32_t K)
{
    unsigned __int128 br = 0;
    for (uint32_t i = 0u; i < K; i++) {
        const unsigned __int128 xi = x[i];
        const unsigned __int128 yi = (unsigned __int128)y[i] + br;
        x[i] = (uint64_t)(xi - yi);
        br = (xi < yi) ? 1 : 0;
    }
    if (br != 0) {
        unsigned __int128 c = 0;
        for (uint32_t i = 0u; i < K; i++) {
            c += (unsigned __int128)x[i] + M[i];
            x[i] = (uint64_t)c;
            c >>= 64;
        }
    }
}

static void bg_mul_mod_pow2_u64(uint64_t *dst, const uint64_t *a,
                                const uint64_t *b, uint32_t K, uint32_t e_bits)
{
    uint64_t t[16];
    memset(t, 0, (size_t)K * 8u);
    const uint32_t ew = (e_bits + 63u) >> 6;
    const uint32_t lim = ew < K ? ew : K;
    for (uint32_t i = 0u; i < lim; i++) {
        const uint64_t ai = a[i];
        if (ai == 0ull) continue;
        unsigned __int128 c = 0;
        for (uint32_t j = 0u; i + j < lim; j++) {
            c += (unsigned __int128)ai * b[j] + t[i + j];
            t[i + j] = (uint64_t)c;
            c >>= 64;
        }
    }
    const uint32_t rem_b = e_bits & 63u;
    if (rem_b != 0u && lim > 0u) t[lim - 1u] &= (1ull << rem_b) - 1ull;
    memcpy(dst, t, (size_t)K * 8u);
}

// Compute a^-1 mod 2^e_bits for odd a via Newton's method mod 2^e_bits
static void bg_inv_mod_pow2_u64(uint64_t *dst, const uint64_t *a, uint32_t K,
                                uint32_t e_bits)
{
    uint64_t x[16], ax[16], two_m[16];
    memset(x, 0, (size_t)K * 8u);
    // Start with exact 64-bit inverse!
    uint64_t inv64 = 1ull;
    const uint64_t a0 = a[0];
    inv64 *= 2ull - a0 * inv64;
    inv64 *= 2ull - a0 * inv64;
    inv64 *= 2ull - a0 * inv64;
    inv64 *= 2ull - a0 * inv64;
    inv64 *= 2ull - a0 * inv64;
    inv64 *= 2ull - a0 * inv64;
    x[0] = inv64;
    uint32_t bits = 64u;
    while (bits < e_bits) {
        bits <<= 1;
        const uint32_t cur = bits < e_bits ? bits : e_bits;
        bg_mul_mod_pow2_u64(ax, a, x, K, cur);
        // two_m = 2 - ax mod 2^cur
        memset(two_m, 0, (size_t)K * 8u);
        two_m[0] = 2ull;
        bg_sub_u64(two_m, two_m, ax, K);
        bg_mul_mod_pow2_u64(x, x, two_m, K, cur);
    }
    const uint32_t ew = (e_bits + 63u) >> 6;
    for (uint32_t i = ew; i < K; i++) x[i] = 0ull;
    const uint32_t rem_b = e_bits & 63u;
    if (rem_b != 0u && ew > 0u) x[ew - 1u] &= (1ull << rem_b) - 1ull;
    memcpy(dst, x, (size_t)K * 8u);
}

// Compute g = gcd(a, M) and x = a^-1 mod M (when g == 1) for odd M >= 3.
static void bg_pornin_extgcd_odd(const uint64_t *a_in, const uint64_t *M,
                                 uint32_t K, uint64_t *g_out, uint64_t *x_out)
{
    uint32_t m_inv30 = 1u;
    const uint32_t m0 = (uint32_t)M[0];
    m_inv30 *= 2u - m0 * m_inv30;
    m_inv30 *= 2u - m0 * m_inv30;
    m_inv30 *= 2u - m0 * m_inv30;
    m_inv30 *= 2u - m0 * m_inv30;
    m_inv30 *= 2u - m0 * m_inv30;

    uint64_t u[16], v[16], x[16], y[16], nu[16], nv[16], nx[16], ny[16];
    memcpy(u, M, (size_t)K * 8u);
    memcpy(v, a_in, (size_t)K * 8u);
    memset(x, 0, (size_t)K * 8u);
    memset(y, 0, (size_t)K * 8u);
    y[0] = 1ull;

    while (!bg_is_zero_u64(v, K)) {
        if (bg_is_zero_u64(u, K)) {
            memcpy(u, v, (size_t)K * 8u);
            memcpy(x, y, (size_t)K * 8u);
            break;
        }
        while ((u[0] & 1ull) == 0ull) {
            bg_shr_u64(u, K, 1u);
            bg_half_mod_u64(x, M, K);
        }
        const uint32_t bu = bg_bitlen_u64(u, K);
        const uint32_t bv = bg_bitlen_u64(v, K);
        const uint32_t bl = bu > bv ? bu : bv;
        if (bl <= 62u) {
            uint64_t us = u[0], vs = v[0];
            while (vs != 0ull) {
                if ((vs & 1ull) == 0ull) {
                    vs >>= 1;
                    bg_half_mod_u64(y, M, K);
                } else {
                    if (vs < us) {
                        uint64_t tmp = us;
                        us = vs;
                        vs = tmp;
                        memcpy(nx, x, (size_t)K * 8u);
                        memcpy(x, y, (size_t)K * 8u);
                        memcpy(y, nx, (size_t)K * 8u);
                    }
                    vs = (vs - us) >> 1;
                    bg_sub_mod_u64(y, x, M, K);
                    bg_half_mod_u64(y, M, K);
                }
            }
            memset(u, 0, (size_t)K * 8u);
            u[0] = us;
            break;
        }
        const uint32_t sh = bl - 34u;
        uint64_t xa = (bg_top_bits_u64(u, K, sh) << 30) | (u[0] & 0x3FFFFFFFull);
        uint64_t xb = (bg_top_bits_u64(v, K, sh) << 30) | (v[0] & 0x3FFFFFFFull);
        int32_t f0 = 1, g0 = 0, f1 = 0, g1 = 1;
        for (int step = 0; step < 30; step++) {
            if ((xb & 1ull) == 0ull) {
                xb >>= 1;
                f0 *= 2;
                g0 *= 2;
            } else {
                if (xb < xa) {
                    uint64_t t = xa;
                    xa = xb;
                    xb = t;
                    int32_t tf = f0;
                    f0 = f1;
                    f1 = tf;
                    int32_t tg = g0;
                    g0 = g1;
                    g1 = tg;
                }
                xb = (xb - xa) >> 1;
                f1 -= f0;
                g1 -= g0;
                f0 *= 2;
                g0 *= 2;
            }
        }
        if (bg_lincomb_shr30(nu, u, v, K, f0, g0)) {
            f0 = -f0;
            g0 = -g0;
        }
        if (bg_lincomb_shr30(nv, u, v, K, f1, g1)) {
            f1 = -f1;
            g1 = -g1;
        }
        bg_lincomb_mod_shr30(nx, x, y, M, m_inv30, K, f0, g0);
        bg_lincomb_mod_shr30(ny, x, y, M, m_inv30, K, f1, g1);
        memcpy(u, nu, (size_t)K * 8u);
        memcpy(v, nv, (size_t)K * 8u);
        memcpy(x, nx, (size_t)K * 8u);
        memcpy(y, ny, (size_t)K * 8u);
    }
    while (!bg_is_zero_u64(u, K) && (u[0] & 1ull) == 0ull) {
        bg_shr_u64(u, K, 1u);
        bg_half_mod_u64(x, M, K);
    }
    if (g_out != NULL) memcpy(g_out, u, (size_t)K * 8u);
    if (x_out != NULL) {
        if (bg_is_one_u64(u, K)) {
            memcpy(x_out, x, (size_t)K * 8u);
        } else {
            memset(x_out, 0, (size_t)K * 8u);
        }
    }
}

// Fast plain Pornin binary-matrix GCD (no cofactor tracking when inv_out==NULL)
static void bg_pornin_gcd_only(const uint64_t *a_in, const uint64_t *b_in,
                               uint32_t K, uint64_t *g_out)
{
    if (bg_is_zero_u64(a_in, K)) {
        memcpy(g_out, b_in, (size_t)K * 8u);
        return;
    }
    if (bg_is_zero_u64(b_in, K)) {
        memcpy(g_out, a_in, (size_t)K * 8u);
        return;
    }
    uint64_t u[16], v[16], nu[16], nv[16];
    memcpy(u, a_in, (size_t)K * 8u);
    memcpy(v, b_in, (size_t)K * 8u);
    const uint32_t tza = bg_ctz_u64(u, K);
    const uint32_t tzb = bg_ctz_u64(v, K);
    const uint32_t k_com = tza < tzb ? tza : tzb;
    if (tza > 0u) bg_shr_u64(u, K, tza);
    if (tzb > 0u) bg_shr_u64(v, K, tzb);

    while (!bg_is_zero_u64(v, K)) {
        if (bg_is_zero_u64(u, K)) {
            memcpy(u, v, (size_t)K * 8u);
            break;
        }
        if ((u[0] & 1ull) == 0ull) bg_shr_u64(u, K, bg_ctz_u64(u, K));
        if ((v[0] & 1ull) == 0ull) bg_shr_u64(v, K, bg_ctz_u64(v, K));
        const int cmp = bg_cmp_u64(u, v, K);
        if (cmp == 0) break;
        if (cmp < 0) {
            memcpy(nu, u, (size_t)K * 8u);
            memcpy(u, v, (size_t)K * 8u);
            memcpy(v, nu, (size_t)K * 8u);
        }
        const uint32_t bl = bg_bitlen_u64(u, K);
        if (bl <= 64u) {
            uint64_t us = u[0], vs = v[0];
            while (vs != 0ull) {
                us -= vs;
                if (us == 0ull) {
                    us = vs;
                    break;
                }
                us >>= (uint32_t)__builtin_ctzll(us);
                if (us < vs) {
                    uint64_t t = us;
                    us = vs;
                    vs = t;
                }
            }
            memset(u, 0, (size_t)K * 8u);
            u[0] = us;
            break;
        }
        const uint32_t sh = bl - 34u;
        uint64_t xa = (bg_top_bits_u64(u, K, sh) << 30) | (u[0] & 0x3FFFFFFFull);
        uint64_t xb = (bg_top_bits_u64(v, K, sh) << 30) | (v[0] & 0x3FFFFFFFull);
        int32_t f0 = 1, g0 = 0, f1 = 0, g1 = 1;
        for (int step = 0; step < 30; step++) {
            if ((xb & 1ull) == 0ull) {
                xb >>= 1;
                f0 *= 2;
                g0 *= 2;
            } else {
                if (xb < xa) {
                    uint64_t t = xa;
                    xa = xb;
                    xb = t;
                    int32_t tf = f0;
                    f0 = f1;
                    f1 = tf;
                    int32_t tg = g0;
                    g0 = g1;
                    g1 = tg;
                }
                xb = (xb - xa) >> 1;
                f1 -= f0;
                g1 -= g0;
                f0 *= 2;
                g0 *= 2;
            }
        }
        bg_lincomb_shr30(nu, u, v, K, f0, g0);
        bg_lincomb_shr30(nv, u, v, K, f1, g1);
        memcpy(u, nu, (size_t)K * 8u);
        memcpy(v, nv, (size_t)K * 8u);
    }
    if (k_com > 0u) bg_shl_u64(u, K, k_com);
    memcpy(g_out, u, (size_t)K * 8u);
}

static BG_NOINLINE uint32_t bg_gcd_one(const uint32_t *a_u32,
                                       const uint32_t *b_u32, uint32_t *g_u32,
                                       uint32_t *inv_u32, uint32_t n_limbs)
{
    const uint32_t K = (n_limbs + 1u) >> 1;
    uint64_t a[16], b[16], g[16], inv[16];
    memset(a, 0, (size_t)K * 8u);
    memset(b, 0, (size_t)K * 8u);
    memcpy(a, a_u32, (size_t)n_limbs * 4u);
    memcpy(b, b_u32, (size_t)n_limbs * 4u);

    if (inv_u32 == NULL) {
        bg_pornin_gcd_only(a, b, K, g);
        memcpy(g_u32, g, (size_t)n_limbs * 4u);
        return bg_is_one_u64(g, K) ? 1u : 0u;
    }

    memset(inv, 0, (size_t)K * 8u);
    if (bg_is_zero_u64(b, K)) {
        memcpy(g_u32, a_u32, (size_t)n_limbs * 4u);
        memset(inv_u32, 0, (size_t)n_limbs * 4u);
        return bg_is_one_u64(a, K) ? 1u : 0u;
    }
    if (bg_is_one_u64(b, K)) {
        memset(g_u32, 0, (size_t)n_limbs * 4u);
        g_u32[0] = 1u;
        memset(inv_u32, 0, (size_t)n_limbs * 4u);
        return 1u;
    }
    if ((b[0] & 1ull) != 0ull) {
        // Odd modulus b >= 3: single-pass Pornin GCD + modular inverse!
        bg_pornin_extgcd_odd(a, b, K, g, inv);
        memcpy(g_u32, g, (size_t)n_limbs * 4u);
        memcpy(inv_u32, inv, (size_t)n_limbs * 4u);
        return bg_is_one_u64(g, K) ? 1u : 0u;
    }
    // Even modulus b >= 2: compute g first; if g == 1 then a is odd!
    bg_pornin_gcd_only(a, b, K, g);
    memcpy(g_u32, g, (size_t)n_limbs * 4u);
    if (!bg_is_one_u64(g, K)) {
        memset(inv_u32, 0, (size_t)n_limbs * 4u);
        return 0u;
    }
    // b = 2^e * b_odd, a is odd, gcd(a, b_odd) == 1
    const uint32_t e = bg_ctz_u64(b, K);
    uint64_t b_odd[16];
    memcpy(b_odd, b, (size_t)K * 8u);
    bg_shr_u64(b_odd, K, e);
    uint64_t x2[16];
    bg_inv_mod_pow2_u64(x2, a, K, e);
    if (bg_is_one_u64(b_odd, K)) {
        memcpy(inv_u32, x2, (size_t)n_limbs * 4u);
        return 1u;
    }
    uint64_t x1[16], inv_bo[16], diff[16], t[16];
    bg_pornin_extgcd_odd(a, b_odd, K, NULL, x1);
    bg_inv_mod_pow2_u64(inv_bo, b_odd, K, e);
    bg_sub_u64(diff, x2, x1, K);
    bg_mul_mod_pow2_u64(t, diff, inv_bo, K, e);
    // inv = x1 + t * b_odd (< b < 2^(32*n_limbs))
    memset(inv, 0, (size_t)K * 8u);
    for (uint32_t i = 0u; i < K; i++) {
        const uint64_t ti = t[i];
        if (ti == 0ull) continue;
        unsigned __int128 c = 0;
        for (uint32_t j = 0u; i + j < K; j++) {
            c += (unsigned __int128)ti * b_odd[j] + inv[i + j];
            inv[i + j] = (uint64_t)c;
            c >>= 64;
        }
    }
    unsigned __int128 c = 0;
    for (uint32_t i = 0u; i < K; i++) {
        c += (unsigned __int128)inv[i] + x1[i];
        inv[i] = (uint64_t)c;
        c >>= 64;
    }
    memcpy(inv_u32, inv, (size_t)n_limbs * 4u);
    return 1u;
}

typedef struct bg_gcd_job {
    const uint32_t *a;
    const uint32_t *b;
    uint32_t *g_out;
    uint32_t *inv_out;
    uint32_t n_limbs;
    uint32_t i0;
    uint32_t i1;
    _Atomic uint32_t next;
    _Atomic uint32_t coprime;
} bg_gcd_job;

static void bg_gcd_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    bg_gcd_job *J = (bg_gcd_job *)vctx;
    const uint32_t W = J->n_limbs;
    const uint32_t chunk = 64u;
    uint32_t local_cp = 0u;
    for (;;) {
        const uint32_t lo =
            atomic_fetch_add_explicit(&J->next, chunk, memory_order_relaxed);
        if (lo >= J->i1) break;
        const uint32_t hi = (lo + chunk < J->i1) ? lo + chunk : J->i1;
        for (uint32_t i = lo; i < hi; i++) {
            const size_t off = (size_t)i * W;
            local_cp += bg_gcd_one(J->a + off, J->b + off, J->g_out + off,
                                   J->inv_out ? J->inv_out + off : NULL, W);
        }
    }
    atomic_fetch_add_explicit(&J->coprime, local_cp, memory_order_relaxed);
}

BG_HIDDEN bm_status bm_bigint_cpu_gcd_range(
    const uint32_t *a, const uint32_t *b, uint32_t *g_out, uint32_t *inv_out,
    uint32_t n_limbs, uint32_t i0, uint32_t i1, uint32_t threads,
    uint32_t *coprime_out)
{
    if (i1 <= i0) {
        if (coprime_out != NULL) *coprime_out = 0u;
        return BM_OK;
    }
    const uint32_t span = i1 - i0;
    uint32_t np = bg_resolve_t(threads);
    if (np > span) np = span;
    bg_gcd_job job = {
        .a = a,
        .b = b,
        .g_out = g_out,
        .inv_out = inv_out,
        .n_limbs = n_limbs,
        .i0 = i0,
        .i1 = i1,
    };
    atomic_init(&job.next, i0);
    atomic_init(&job.coprime, 0u);
    if (np == 1u || span < 16u) {
        bg_gcd_worker(&job, 0u);
    } else {
        bm_sme_pool_run(bg_gcd_worker, &job, np);
    }
    if (coprime_out != NULL) {
        *coprime_out =
            atomic_load_explicit(&job.coprime, memory_order_relaxed);
    }
    return BM_OK;
}

bm_status bm_cpu_bigint_gcd_u32(const uint32_t *a, const uint32_t *b,
                                uint32_t *g_out, uint32_t *inv_out,
                                uint32_t batch, uint32_t n_limbs,
                                const bm_bigint_params *params,
                                bm_bigint_info *info)
{
    bm_status pst = bm_bigint_params_check(params, BM_BIGINT_FLAG_NONE);
    if (pst != BM_OK) return pst;
    if (a == NULL || b == NULL || g_out == NULL || batch == 0u) {
        return BM_ERR_ARG;
    }
    if (n_limbs < BM_BIGINT_GCD_MIN_LIMBS ||
        n_limbs > BM_BIGINT_GCD_MAX_LIMBS || batch > BM_BIGINT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes = 0ull;
    if (bg_mul_u64_ovf((uint64_t)batch * 4ull, n_limbs, &bytes) ||
        bytes > BM_BIGINT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (bg_ranges_overlap(g_out, (size_t)bytes, a, (size_t)bytes) ||
        bg_ranges_overlap(g_out, (size_t)bytes, b, (size_t)bytes) ||
        (inv_out != NULL &&
         (bg_ranges_overlap(inv_out, (size_t)bytes, a, (size_t)bytes) ||
          bg_ranges_overlap(inv_out, (size_t)bytes, b, (size_t)bytes) ||
          bg_ranges_overlap(inv_out, (size_t)bytes, g_out, (size_t)bytes)))) {
        return BM_ERR_ARG;
    }

    const uint32_t nt = bg_resolve_threads(params);
    uint32_t cp = 0u;
    bm_status st = bm_bigint_cpu_gcd_range(a, b, g_out, inv_out, n_limbs, 0u,
                                           batch, nt, &cp);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->events = cp;
        info->bytes_in = bytes * 2ull;
        info->bytes_out = bytes * (inv_out != NULL ? 2ull : 1ull);
    }
    return st;
}

// ---------------------------------------------------------------------------
// Batched 64..1024-Bit Primality Screening (Trial Wheel + Miller-Rabin + BPSW)
// ---------------------------------------------------------------------------

// Fast 64-bit Montgomery multiply for n < 2^64
static inline uint64_t bg_mul_mod64(uint64_t a, uint64_t b, uint64_t n)
{
    return (uint64_t)(((unsigned __int128)a * b) % n);
}

static uint64_t bg_pow_mod64(uint64_t base, uint64_t exp, uint64_t n)
{
    uint64_t r = 1ull;
    uint64_t b = base % n;
    while (exp > 0ull) {
        if ((exp & 1ull) != 0ull) r = bg_mul_mod64(r, b, n);
        b = bg_mul_mod64(b, b, n);
        exp >>= 1;
    }
    return r;
}

static int bg_mr64_witness(uint64_t n, uint64_t d, uint32_t s, uint64_t a)
{
    a %= n;
    if (a == 0ull) return 1;
    uint64_t x = bg_pow_mod64(a, d, n);
    if (x == 1ull || x == n - 1ull) return 1;
    for (uint32_t r = 1u; r < s; r++) {
        x = bg_mul_mod64(x, x, n);
        if (x == n - 1ull) return 1;
    }
    return 0;
}

// Compute (n mod m) for a 32-bit divisor m
static inline uint32_t bg_mod_small_u32(const uint32_t *a, uint32_t n_limbs,
                                        uint32_t m)
{
    uint64_t rem = 0ull;
    for (uint32_t i = n_limbs; i > 0u; i--) {
        rem = ((rem << 32) | (uint64_t)a[i - 1u]) % (uint64_t)m;
    }
    return (uint32_t)rem;
}

// Exact Jacobi symbol (D / n) for small signed int D and odd multi-word n > 1
static int bg_jacobi_small_D(int32_t D, const uint32_t *n, uint32_t n_limbs)
{
    int res = 1;
    uint32_t a = 0u;
    if (D < 0) {
        if ((n[0] & 3u) == 3u) res = -res;
        a = (uint32_t)(-D);
    } else {
        a = (uint32_t)D;
    }
    if (a == 0u) return 0;
    // Strip factors of 2 from a using n mod 8
    while ((a & 1u) == 0u) {
        a >>= 1;
        const uint32_t r8 = n[0] & 7u;
        if (r8 == 3u || r8 == 5u) res = -res;
    }
    if (a == 1u) return res;
    // Quadratic reciprocity flip: (a / n) <-> (n mod a / a)
    if ((a & 3u) == 3u && (n[0] & 3u) == 3u) res = -res;
    uint32_t b = a;
    a = bg_mod_small_u32(n, n_limbs, b);
    while (a != 0u) {
        while ((a & 1u) == 0u) {
            a >>= 1;
            const uint32_t r8 = b & 7u;
            if (r8 == 3u || r8 == 5u) res = -res;
        }
        uint32_t t = a;
        a = b;
        b = t;
        if ((a & 3u) == 3u && (b & 3u) == 3u) res = -res;
        a %= b;
    }
    return (b == 1u) ? res : 0;
}

// Multi-word CIOS Montgomery multiply for K <= 16 uint64_t limbs (<= 1024b)
static void bg_cios_mul_var(const uint64_t *a, const uint64_t *b,
                            const uint64_t *m, uint64_t m_inv, uint32_t K,
                            uint64_t *out)
{
    uint64_t t[18];
    memset(t, 0, (size_t)(K + 2u) * 8u);
    for (uint32_t i = 0u; i < K; i++) {
        const uint64_t bi = b[i];
        unsigned __int128 c = 0;
        for (uint32_t j = 0u; j < K; j++) {
            c += (unsigned __int128)a[j] * bi + t[j];
            t[j] = (uint64_t)c;
            c >>= 64;
        }
        c += t[K];
        t[K] = (uint64_t)c;
        t[K + 1u] = (uint64_t)(c >> 64);
        const uint64_t q = t[0] * m_inv;
        c = ((unsigned __int128)q * m[0] + t[0]) >> 64;
        for (uint32_t j = 1u; j < K; j++) {
            c += (unsigned __int128)q * m[j] + t[j];
            t[j - 1u] = (uint64_t)c;
            c >>= 64;
        }
        c += t[K];
        t[K - 1u] = (uint64_t)c;
        t[K] = t[K + 1u] + (uint64_t)(c >> 64);
        t[K + 1u] = 0ull;
    }
    if (t[K] != 0ull || bg_ge_u64(t, m, K)) {
        bg_sub_u64(out, t, m, K);
    } else {
        memcpy(out, t, (size_t)K * 8u);
    }
}

static void bg_add_mod_u64(uint64_t *dst, const uint64_t *a, const uint64_t *b,
                           const uint64_t *m, uint32_t K)
{
    unsigned __int128 c = 0;
    for (uint32_t i = 0u; i < K; i++) {
        c += (unsigned __int128)a[i] + b[i];
        dst[i] = (uint64_t)c;
        c >>= 64;
    }
    if (c != 0 || bg_ge_u64(dst, m, K)) bg_sub_u64(dst, dst, m, K);
}

static void bg_mul_small_signed_mod_u64(uint64_t *dst, const uint64_t *a,
                                        int32_t s, const uint64_t *m,
                                        uint32_t K)
{
    const uint64_t mag = (uint64_t)(s < 0 ? -s : s);
    uint64_t cur[16], acc[16];
    memcpy(cur, a, (size_t)K * 8u);
    memset(acc, 0, (size_t)K * 8u);
    uint64_t e = mag;
    while (e > 0ull) {
        if ((e & 1ull) != 0ull) bg_add_mod_u64(acc, acc, cur, m, K);
        e >>= 1;
        if (e > 0ull) bg_dbl_mod_u64(cur, m, K);
    }
    if (s < 0 && !bg_is_zero_u64(acc, K)) {
        bg_sub_u64(dst, m, acc, K);
    } else {
        memcpy(dst, acc, (size_t)K * 8u);
    }
}

static int bg_strong_lucas_multi(const uint32_t *n_u32, uint32_t n_limbs,
                                 const uint64_t *m, uint64_t m_inv,
                                 const uint64_t *r_mod, const uint64_t *r2,
                                 uint32_t K)
{
    // Selfridge Method A: first D in 5, -7, 9, -11, ... with (D/n) == -1
    int32_t D_sel = 0;
    int32_t D_abs = 5;
    int32_t sign = 1;
    for (int step = 0; step < 256; step++) {
        const int32_t Ds = D_abs * sign;
        const int j = bg_jacobi_small_D(Ds, n_u32, n_limbs);
        if (j == -1) {
            D_sel = Ds;
            break;
        }
        if (j == 0) {
            // Check |D| < n (always true here since n > 97 when |D| <= 97)
            uint32_t eff = bg_eff_len(n_u32, n_limbs);
            if (eff > 1u || (uint32_t)D_abs < n_u32[0]) return 0;
        }
        if (step == 8) {
            // Check if n is a perfect square!
            uint32_t sq[17], rem[18];
            bg_isqrt_small(n_u32, n_limbs, sq, rem);
            if (bg_eff_len(rem, bm_bigint_isqrt_r_limbs(n_limbs)) == 0u) {
                return 0;
            }
        }
        D_abs += 2;
        sign = -sign;
    }
    if (D_sel == 0) return 0;

    const int32_t Q_s = (1 - D_sel) / 4;
    // Compute d = (n + 1) >> s
    uint64_t d[17];
    memset(d, 0, (size_t)(K + 1u) * 8u);
    unsigned __int128 c = 1;
    for (uint32_t i = 0u; i < K; i++) {
        c += m[i];
        d[i] = (uint64_t)c;
        c >>= 64;
    }
    d[K] = (uint64_t)c;
    const uint32_t s = bg_ctz_u64(d, K + 1u);
    bg_shr_u64(d, K + 1u, s);
    const uint32_t d_bits = bg_bitlen_u64(d, K + 1u);

    // Prepare Q_mont = (Q_s mod m) * R mod m
    uint64_t Q_std[16], Q_mont[16];
    memset(Q_std, 0, (size_t)K * 8u);
    if (Q_s >= 0) {
        Q_std[0] = (uint64_t)Q_s;
    } else {
        uint64_t mag[16];
        memset(mag, 0, (size_t)K * 8u);
        mag[0] = (uint64_t)(-Q_s);
        bg_sub_u64(Q_std, m, mag, K);
    }
    bg_cios_mul_var(Q_std, r2, m, m_inv, K, Q_mont);

    // Lucas binary chain in Montgomery form (U_1 = R, V_1 = R, Qk = Q_mont)
    uint64_t U[16], V[16], Qk[16], t1[16], t2[16];
    memcpy(U, r_mod, (size_t)K * 8u);
    memcpy(V, r_mod, (size_t)K * 8u);
    memcpy(Qk, Q_mont, (size_t)K * 8u);

    for (int32_t bi = (int32_t)d_bits - 2; bi >= 0; bi--) {
        // Double: U = U*V, V = V^2 - 2*Qk, Qk = Qk^2
        bg_cios_mul_var(U, V, m, m_inv, K, U);
        bg_cios_mul_var(V, V, m, m_inv, K, V);
        memcpy(t1, Qk, (size_t)K * 8u);
        bg_dbl_mod_u64(t1, m, K);
        bg_sub_mod_u64(V, t1, m, K);
        bg_cios_mul_var(Qk, Qk, m, m_inv, K, Qk);
        if (((d[bi >> 6] >> (bi & 63)) & 1ull) != 0ull) {
            // Un = (U + V) / 2, Vn = (D * U + V) / 2, Qk *= Q_mont
            bg_add_mod_u64(t1, U, V, m, K);
            bg_half_mod_u64(t1, m, K);
            bg_mul_small_signed_mod_u64(t2, U, D_sel, m, K);
            bg_add_mod_u64(t2, t2, V, m, K);
            bg_half_mod_u64(t2, m, K);
            memcpy(U, t1, (size_t)K * 8u);
            memcpy(V, t2, (size_t)K * 8u);
            bg_cios_mul_var(Qk, Q_mont, m, m_inv, K, Qk);
        }
    }
    if (bg_is_zero_u64(U, K) || bg_is_zero_u64(V, K)) return 1;
    for (uint32_t r = 1u; r < s; r++) {
        bg_cios_mul_var(V, V, m, m_inv, K, V);
        memcpy(t1, Qk, (size_t)K * 8u);
        bg_dbl_mod_u64(t1, m, K);
        bg_sub_mod_u64(V, t1, m, K);
        if (bg_is_zero_u64(V, K)) return 1;
        bg_cios_mul_var(Qk, Qk, m, m_inv, K, Qk);
    }
    return 0;
}

static BG_NOINLINE uint8_t bg_is_prime_one(const uint32_t *n_u32,
                                           uint32_t n_limbs, uint32_t witnesses,
                                           uint32_t flags)
{
    const uint32_t eff = bg_eff_len(n_u32, n_limbs);
    if (eff == 0u) return 0u;
    if (eff == 1u) {
        const uint32_t v = n_u32[0];
        if (v < 2u) return 0u;
        if (v == 2u) return 1u;
        if ((v & 1u) == 0u) return 0u;
        for (uint32_t i = 1u; i < 25u; i++) {
            if (v == kSmallPrimes[i]) return 1u;
            if (v % kSmallPrimes[i] == 0u) return 0u;
        }
        if (v < 10201u) return 1u; // 101^2
    } else if ((n_u32[0] & 1u) == 0u) {
        return 0u;
    } else {
        // 4-product trial-division wheel for all odd primes 3..97
        const uint32_t r0 = bg_mod_small_u32(n_u32, eff, kWheelProd[0]);
        for (uint32_t i = 1u; i < 10u; i++) {
            if (r0 % kSmallPrimes[i] == 0u) return 0u;
        }
        const uint32_t r1 = bg_mod_small_u32(n_u32, eff, kWheelProd[1]);
        for (uint32_t i = 10u; i < 15u; i++) {
            if (r1 % kSmallPrimes[i] == 0u) return 0u;
        }
        const uint32_t r2 = bg_mod_small_u32(n_u32, eff, kWheelProd[2]);
        for (uint32_t i = 15u; i < 20u; i++) {
            if (r2 % kSmallPrimes[i] == 0u) return 0u;
        }
        const uint32_t r3 = bg_mod_small_u32(n_u32, eff, kWheelProd[3]);
        for (uint32_t i = 20u; i < 25u; i++) {
            if (r3 % kSmallPrimes[i] == 0u) return 0u;
        }
    }

    // Fast exact 64-bit path when candidate fits in uint64_t
    if (eff <= 2u) {
        const uint64_t n64 = (uint64_t)n_u32[0] |
                             (eff == 2u ? ((uint64_t)n_u32[1] << 32) : 0ull);
        uint64_t d = n64 - 1ull;
        const uint32_t s = (uint32_t)__builtin_ctzll(d);
        d >>= s;
        if (witnesses == 0u) {
            for (uint32_t i = 0u; i < 7u; i++) {
                if (!bg_mr64_witness(n64, d, s, (uint64_t)kSinclair64[i])) {
                    return 0u;
                }
            }
        } else {
            for (uint32_t i = 0u; i < witnesses; i++) {
                if (!bg_mr64_witness(n64, d, s, (uint64_t)kSmallPrimes[i])) {
                    return 0u;
                }
            }
        }
        if ((flags & BM_BIGINT_FLAG_BPSW) != 0u) {
            // Prepare 1-limb Montgomery for Strong Lucas
            const uint64_t m[1] = {n64};
            const uint64_t m_inv = bg_mont_inv64(n64);
            const uint64_t r_mod[1] = {(uint64_t)((((unsigned __int128)1) << 64) %
                                                  n64)};
            const uint64_t r2[1] = {bg_mul_mod64(r_mod[0], r_mod[0], n64)};
            if (!bg_strong_lucas_multi(n_u32, eff, m, m_inv, r_mod, r2, 1u)) {
                return 0u;
            }
        }
        return 1u;
    }

    // Multi-word (> 64-bit, up to 1024-bit) CIOS Montgomery Miller-Rabin
    const uint32_t K = (eff + 1u) >> 1;
    uint64_t m[16], d[16], r_mod[16], r2[16], m_minus_1_mont[16];
    memset(m, 0, (size_t)K * 8u);
    memcpy(m, n_u32, (size_t)eff * 4u);
    const uint64_t m_inv = bg_mont_inv64(m[0]);

    // R mod m = 2^(64*K) mod m
    const uint32_t m_bits = bg_bitlen_u64(m, K);
    const uint32_t m_top = (m_bits - 1u) >> 6;
    memset(r_mod, 0, (size_t)K * 8u);
    {
        unsigned __int128 br = 0;
        for (uint32_t i = 0u; i <= m_top; i++) {
            const unsigned __int128 bi = (unsigned __int128)m[i] + br;
            r_mod[i] = (uint64_t)(0 - bi);
            br = (bi > 0) ? 1 : 0;
        }
        const uint32_t tb = m_bits & 63u;
        if (tb != 0u) r_mod[m_top] &= ((1ull << tb) - 1ull);
    }
    for (uint32_t i = m_bits; i < 64u * K; i++) bg_dbl_mod_u64(r_mod, m, K);

    // R^2 mod m: double r_mod 64*K? Better: double 64 times then square until 64*K
    // Since K may not be pow2 (e.g. K = 3), double (64*K) times? No: compute
    // 2^(64*K + 64) mod m, then binary-exp by K in Mont domain!
    // Even simpler: compute r2 = MontPow(2^64 * R, K) in <= 5 Mont muls!
    uint64_t step64[16];
    memcpy(step64, r_mod, (size_t)K * 8u);
    for (uint32_t i = 0u; i < 64u; i++) bg_dbl_mod_u64(step64, m, K);
    memcpy(r2, r_mod, (size_t)K * 8u);
    {
        uint32_t ke = K;
        uint64_t base_k[16];
        memcpy(base_k, step64, (size_t)K * 8u);
        while (ke > 0u) {
            if ((ke & 1u) != 0u) bg_cios_mul_var(r2, base_k, m, m_inv, K, r2);
            ke >>= 1;
            if (ke > 0u) bg_cios_mul_var(base_k, base_k, m, m_inv, K, base_k);
        }
    }
    bg_sub_u64(m_minus_1_mont, m, r_mod, K);

    // n - 1 = d * 2^s
    memcpy(d, m, (size_t)K * 8u);
    d[0] -= 1ull; // m is odd so no borrow
    const uint32_t s = bg_ctz_u64(d, K);
    bg_shr_u64(d, K, s);
    const uint32_t d_bits = bg_bitlen_u64(d, K);

    const uint32_t n_wit = (witnesses == 0u) ? 12u : witnesses;
    uint64_t base_m[16], acc[16], tmp[16];
    for (uint32_t wi = 0u; wi < n_wit; wi++) {
        const uint32_t w = kSmallPrimes[wi];
        // base_m = w * R mod m (via MontMul(w, R^2))
        memset(tmp, 0, (size_t)K * 8u);
        tmp[0] = (uint64_t)w;
        bg_cios_mul_var(tmp, r2, m, m_inv, K, base_m);
        if (bg_is_zero_u64(base_m, K)) continue;

        // acc = base_m ^ d in Montgomery form (binary, small base fast path)
        memcpy(acc, base_m, (size_t)K * 8u);
        for (int32_t bi = (int32_t)d_bits - 2; bi >= 0; bi--) {
            bg_cios_mul_var(acc, acc, m, m_inv, K, acc);
            if (((d[bi >> 6] >> (bi & 63)) & 1ull) != 0ull) {
                if (w == 2u) {
                    bg_dbl_mod_u64(acc, m, K);
                } else {
                    bg_cios_mul_var(acc, base_m, m, m_inv, K, acc);
                }
            }
        }
        if (memcmp(acc, r_mod, (size_t)K * 8u) == 0 ||
            memcmp(acc, m_minus_1_mont, (size_t)K * 8u) == 0) {
            continue;
        }
        int passed = 0;
        for (uint32_t r = 1u; r < s; r++) {
            bg_cios_mul_var(acc, acc, m, m_inv, K, acc);
            if (memcmp(acc, m_minus_1_mont, (size_t)K * 8u) == 0) {
                passed = 1;
                break;
            }
        }
        if (!passed) return 0u;
    }

    if ((flags & BM_BIGINT_FLAG_BPSW) != 0u) {
        if (!bg_strong_lucas_multi(n_u32, eff, m, m_inv, r_mod, r2, K)) {
            return 0u;
        }
    }
    return 1u;
}

typedef struct bg_prime_job {
    const uint32_t *a;
    uint8_t *out;
    uint32_t n_limbs;
    uint32_t witnesses;
    uint32_t flags;
    uint32_t i0;
    uint32_t i1;
    _Atomic uint32_t next;
    _Atomic uint32_t primes;
} bg_prime_job;

static void bg_prime_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    bg_prime_job *J = (bg_prime_job *)vctx;
    const uint32_t W = J->n_limbs;
    const uint32_t chunk = (W >= 16u) ? 32u : 128u;
    uint32_t local_p = 0u;
    for (;;) {
        const uint32_t lo =
            atomic_fetch_add_explicit(&J->next, chunk, memory_order_relaxed);
        if (lo >= J->i1) break;
        const uint32_t hi = (lo + chunk < J->i1) ? lo + chunk : J->i1;
        for (uint32_t i = lo; i < hi; i++) {
            const uint8_t p =
                bg_is_prime_one(J->a + (size_t)i * W, W, J->witnesses, J->flags);
            J->out[i] = p;
            local_p += (uint32_t)p;
        }
    }
    atomic_fetch_add_explicit(&J->primes, local_p, memory_order_relaxed);
}

BG_HIDDEN bm_status bm_bigint_cpu_is_prime_range(
    const uint32_t *a, uint8_t *out, uint32_t n_limbs, uint32_t witnesses,
    uint32_t flags, uint32_t i0, uint32_t i1, uint32_t threads,
    uint32_t *primes_out)
{
    if (i1 <= i0) {
        if (primes_out != NULL) *primes_out = 0u;
        return BM_OK;
    }
    const uint32_t span = i1 - i0;
    uint32_t np = bg_resolve_t(threads);
    if (np > span) np = span;
    bg_prime_job job = {
        .a = a,
        .out = out,
        .n_limbs = n_limbs,
        .witnesses = witnesses,
        .flags = flags,
        .i0 = i0,
        .i1 = i1,
    };
    atomic_init(&job.next, i0);
    atomic_init(&job.primes, 0u);
    if (np == 1u || span < 16u) {
        bg_prime_worker(&job, 0u);
    } else {
        bm_sme_pool_run(bg_prime_worker, &job, np);
    }
    if (primes_out != NULL) {
        *primes_out = atomic_load_explicit(&job.primes, memory_order_relaxed);
    }
    return BM_OK;
}

bm_status bm_cpu_bigint_is_prime_u32(const uint32_t *a, uint8_t *out,
                                     uint32_t batch, uint32_t n_limbs,
                                     uint32_t witnesses,
                                     const bm_bigint_params *params,
                                     bm_bigint_info *info)
{
    bm_status pst = bm_bigint_params_check(params, BM_BIGINT_FLAG_BPSW);
    if (pst != BM_OK) return pst;
    if (a == NULL || out == NULL || batch == 0u) return BM_ERR_ARG;
    if (n_limbs < BM_BIGINT_PRIME_MIN_LIMBS ||
        n_limbs > BM_BIGINT_PRIME_MAX_LIMBS ||
        witnesses > BM_BIGINT_PRIME_MAX_WITNESSES ||
        batch > BM_BIGINT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    uint64_t a_bytes = 0ull;
    if (bg_mul_u64_ovf((uint64_t)batch * 4ull, n_limbs, &a_bytes) ||
        a_bytes > BM_BIGINT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (bg_ranges_overlap(out, (size_t)batch, a, (size_t)a_bytes)) {
        return BM_ERR_ARG;
    }

    const uint32_t nt = bg_resolve_threads(params);
    const uint32_t flags = params != NULL ? params->flags : 0u;
    uint32_t pcnt = 0u;
    bm_status st = bm_bigint_cpu_is_prime_range(a, out, n_limbs, witnesses,
                                                flags, 0u, batch, nt, &pcnt);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->events = pcnt;
        info->bytes_in = a_bytes;
        info->bytes_out = (uint64_t)batch;
    }
    return st;
}
