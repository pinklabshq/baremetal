// SPDX-License-Identifier: Apache-2.0
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/zk.h>

#include "sme_pool.h"

#define ZK_SCRATCH_CAP_BYTES ((size_t)32u << 20)
#define ZK_SCRATCH_SLOTS 2
#define ZK_FR_MUL_PAR_MIN 2048ull
#define ZK_FR_INV_PAR_MIN 512ull
#define ZK_P2_BATCH_PAR_MIN 64ull
#define ZK_P2_MERKLE_PAR_MIN 64ull
#define ZK_MSM_BATCH_CAP 256u
#define ZK_MSM_DEFER_CAP 64u

// ---------------------------------------------------------------------------
// BN254 Fq & Fr Prime Constants (p, r < 2^254; R = 2^256)
// ---------------------------------------------------------------------------

// Base field Fq:
// p = 0x30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd47
static const bm_zk_fe256 kFqMod = {{
    0x3c208c16d87cfd47ull, 0x97816a916871ca8dull,
    0xb85045b68181585dull, 0x30644e72e131a029ull
}};
static const uint64_t kFqInv64 = 0x87d20782e4866389ull;
static const bm_zk_fe256 kFqR = {{
    0xd35d438dc58f0d9dull, 0x0a78eb28f5c70b3dull,
    0x666ea36f7879462cull, 0x0e0a77c19a07df2full
}};
static const bm_zk_fe256 kFqR2 = {{
    0xf32cfc5b538afa89ull, 0xb5e71911d44501fbull,
    0x47ab1eff0a417ff6ull, 0x06d89f71cab8351full
}};
static const bm_zk_fe256 kFqPMinus2 = {{
    0x3c208c16d87cfd45ull, 0x97816a916871ca8dull,
    0xb85045b68181585dull, 0x30644e72e131a029ull
}};

// Scalar field Fr:
// r = 0x30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001
static const bm_zk_fe256 kFrMod = {{
    0x43e1f593f0000001ull, 0x2833e84879b97091ull,
    0xb85045b68181585dull, 0x30644e72e131a029ull
}};
static const uint64_t kFrInv64 = 0xc2e1f593efffffffull;
static const bm_zk_fe256 kFrR = {{
    0xac96341c4ffffffbull, 0x36fc76959f60cd29ull,
    0x666ea36f7879462eull, 0x0e0a77c19a07df2full
}};
static const bm_zk_fe256 kFrR2 = {{
    0x1bb8e645ae216da7ull, 0x53fe3ab1e35c59e3ull,
    0x8c49833d53bb8085ull, 0x0216d0b17f4e44a5ull
}};
static const bm_zk_fe256 kFrRMinus2 = {{
    0x43e1f593efffffffull, 0x2833e84879b97091ull,
    0xb85045b68181585dull, 0x30644e72e131a029ull
}};
// Primitive 2^28-th root of unity omega_28 = 5^((r - 1) / 2^28) mod r, in Mont.
static const bm_zk_fe256 kFrOmega28Mont = {{
    0x636e735580d13d9cull, 0xa22bf3742445ffd6ull,
    0x56452ac01eb203d8ull, 0x1860ef942963f9e7ull
}};
static const bm_zk_fe256 kFrOmega28InvMont = {{
    0x89bcc016584bb683ull, 0xe8d9887f0164a50cull,
    0x755e95cb795eda3dull, 0x0f572b871323b130ull
}};

static const bm_zk_fe256 kFeZero = {{0ull, 0ull, 0ull, 0ull}};
static const bm_zk_fe256 kFeOne = {{1ull, 0ull, 0ull, 0ull}};

// ---------------------------------------------------------------------------
// Core Detection, Overflow Checks, & Bounded Thread-Safe Scratch (<= 32 MiB)
// ---------------------------------------------------------------------------

static pthread_once_t g_zk_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_zk_pcores = 2u;

static void zk_detect_pcores(void)
{
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        g_zk_pcores = 2u;
        return;
    }
    uint32_t c = (uint32_t)raw;
    if (c > BM_ZK_MAX_THREADS) {
        c = BM_ZK_MAX_THREADS;
    }
    g_zk_pcores = c;
}

static uint32_t zk_pcores(void)
{
    pthread_once(&g_zk_pcores_once, zk_detect_pcores);
    return g_zk_pcores;
}

static uint32_t zk_resolve_threads(uint32_t requested)
{
    const uint32_t pc = zk_pcores();
    if (requested == 0u) {
        return pc;
    }
    return requested < pc ? requested : pc;
}

static inline int zk_mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int zk_is_pow2_u64(uint64_t x)
{
    return x != 0ull && (x & (x - 1ull)) == 0ull;
}

static inline uint32_t zk_log2_u32(uint32_t x)
{
    uint32_t k = 0u;
    while ((1u << k) < x) {
        k++;
    }
    return k;
}

static inline uint32_t zk_bitrev_u32(uint32_t x, uint32_t bits)
{
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < bits; i++) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

static inline int zk_ranges_overlap(const void *a, size_t a_bytes,
                                    const void *b, size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

static inline int zk_bad_partial_overlap(const void *a, size_t a_bytes,
                                         const void *b, size_t b_bytes)
{
    if (a == b) {
        return 0;
    }
    return zk_ranges_overlap(a, a_bytes, b, b_bytes);
}

typedef struct zk_scratch_slot {
    void *ptr;
    size_t bytes;
} zk_scratch_slot;

static pthread_mutex_t g_zk_scratch_mu = PTHREAD_MUTEX_INITIALIZER;
static zk_scratch_slot g_zk_scratch[ZK_SCRATCH_SLOTS];

static void *zk_alloc_aligned(size_t bytes)
{
    const size_t need = bytes > 128u ? bytes : 128u;
    void *p = NULL;
    if (posix_memalign(&p, 128u, need) != 0) {
        return NULL;
    }
    return p;
}

static void *zk_scratch_acquire(size_t bytes, size_t *cap_out)
{
    const size_t need = bytes > 128u ? bytes : 128u;
    if (need <= ZK_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_zk_scratch_mu);
        for (int i = 0; i < ZK_SCRATCH_SLOTS; i++) {
            if (g_zk_scratch[i].ptr != NULL && g_zk_scratch[i].bytes >= need) {
                void *p = g_zk_scratch[i].ptr;
                *cap_out = g_zk_scratch[i].bytes;
                g_zk_scratch[i].ptr = NULL;
                g_zk_scratch[i].bytes = 0u;
                pthread_mutex_unlock(&g_zk_scratch_mu);
                return p;
            }
        }
        pthread_mutex_unlock(&g_zk_scratch_mu);
    }
    void *p = zk_alloc_aligned(need);
    *cap_out = (p != NULL) ? need : 0u;
    return p;
}

static void zk_scratch_release(void *ptr, size_t cap)
{
    if (ptr == NULL) {
        return;
    }
    if (cap <= ZK_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_zk_scratch_mu);
        size_t total = 0u;
        int empty_idx = -1;
        for (int i = 0; i < ZK_SCRATCH_SLOTS; i++) {
            if (g_zk_scratch[i].ptr != NULL) {
                total += g_zk_scratch[i].bytes;
            } else if (empty_idx < 0) {
                empty_idx = i;
            }
        }
        if (empty_idx >= 0 && total + cap <= ZK_SCRATCH_CAP_BYTES) {
            g_zk_scratch[empty_idx].ptr = ptr;
            g_zk_scratch[empty_idx].bytes = cap;
            pthread_mutex_unlock(&g_zk_scratch_mu);
            return;
        }
        pthread_mutex_unlock(&g_zk_scratch_mu);
    }
    free(ptr);
}

// Forward declarations for NTT twiddle table cleanup in destructor.
typedef struct zk_ntt_tw_slot {
    uint32_t n;
    bm_zk_fe256 *fwd_lo;
    bm_zk_fe256 *fwd_hi;
    bm_zk_fe256 *inv_lo;
    bm_zk_fe256 *inv_hi;
    bm_zk_fe256 n_inv_mont;
} zk_ntt_tw_slot;

#define ZK_NTT_CACHE_MAX_LOG 20u
static pthread_mutex_t g_zk_ntt_tw_mu = PTHREAD_MUTEX_INITIALIZER;
static zk_ntt_tw_slot g_zk_ntt_tw[ZK_NTT_CACHE_MAX_LOG + 1u];

__attribute__((destructor)) static void zk_cpu_cleanup(void)
{
    pthread_mutex_lock(&g_zk_scratch_mu);
    for (int i = 0; i < ZK_SCRATCH_SLOTS; i++) {
        free(g_zk_scratch[i].ptr);
        g_zk_scratch[i].ptr = NULL;
        g_zk_scratch[i].bytes = 0u;
    }
    pthread_mutex_unlock(&g_zk_scratch_mu);

    pthread_mutex_lock(&g_zk_ntt_tw_mu);
    for (uint32_t k = 0u; k <= ZK_NTT_CACHE_MAX_LOG; k++) {
        free(g_zk_ntt_tw[k].fwd_lo);
        free(g_zk_ntt_tw[k].fwd_hi);
        free(g_zk_ntt_tw[k].inv_lo);
        free(g_zk_ntt_tw[k].inv_hi);
        memset(&g_zk_ntt_tw[k], 0, sizeof g_zk_ntt_tw[k]);
    }
    pthread_mutex_unlock(&g_zk_ntt_tw_mu);
}

// ---------------------------------------------------------------------------
// Exact 256-Bit Prime-Field Primitives (ARM64 mul/umulh + adds/adcs CIOS)
// ---------------------------------------------------------------------------

static inline int fe_is_zero(const bm_zk_fe256 *a)
{
    return (a->limb[0] | a->limb[1] | a->limb[2] | a->limb[3]) == 0ull;
}

static inline int fe_eq(const bm_zk_fe256 *a, const bm_zk_fe256 *b)
{
    return ((a->limb[0] ^ b->limb[0]) | (a->limb[1] ^ b->limb[1]) |
            (a->limb[2] ^ b->limb[2]) | (a->limb[3] ^ b->limb[3])) == 0ull;
}

static inline int fe_lt(const bm_zk_fe256 *a, const bm_zk_fe256 *b)
{
    for (int i = 3; i >= 0; i--) {
        if (a->limb[i] != b->limb[i]) {
            return a->limb[i] < b->limb[i];
        }
    }
    return 0;
}

static inline bm_zk_fe256 fe_add_mod(bm_zk_fe256 a, bm_zk_fe256 b,
                                     const bm_zk_fe256 *mod)
{
    bm_zk_fe256 r;
#if defined(__aarch64__)
    uint64_t s0, s1, s2, s3, d0, d1, d2, d3;
    __asm__(
        "adds %[s0], %[a0], %[b0]\n\t"
        "adcs %[s1], %[a1], %[b1]\n\t"
        "adcs %[s2], %[a2], %[b2]\n\t"
        "adc  %[s3], %[a3], %[b3]\n\t"
        "subs %[d0], %[s0], %[m0]\n\t"
        "sbcs %[d1], %[s1], %[m1]\n\t"
        "sbcs %[d2], %[s2], %[m2]\n\t"
        "sbcs %[d3], %[s3], %[m3]\n\t"
        "csel %[s0], %[d0], %[s0], hs\n\t"
        "csel %[s1], %[d1], %[s1], hs\n\t"
        "csel %[s2], %[d2], %[s2], hs\n\t"
        "csel %[s3], %[d3], %[s3], hs\n\t"
        : [s0] "=&r"(s0), [s1] "=&r"(s1), [s2] "=&r"(s2), [s3] "=&r"(s3),
          [d0] "=&r"(d0), [d1] "=&r"(d1), [d2] "=&r"(d2), [d3] "=&r"(d3)
        : [a0] "r"(a.limb[0]), [a1] "r"(a.limb[1]), [a2] "r"(a.limb[2]),
          [a3] "r"(a.limb[3]), [b0] "r"(b.limb[0]), [b1] "r"(b.limb[1]),
          [b2] "r"(b.limb[2]), [b3] "r"(b.limb[3]), [m0] "r"(mod->limb[0]),
          [m1] "r"(mod->limb[1]), [m2] "r"(mod->limb[2]), [m3] "r"(mod->limb[3])
        : "cc");
    r.limb[0] = s0; r.limb[1] = s1; r.limb[2] = s2; r.limb[3] = s3;
#else
    __uint128_t c = 0;
    for (int i = 0; i < 4; i++) {
        c += (__uint128_t)a.limb[i] + (__uint128_t)b.limb[i];
        r.limb[i] = (uint64_t)c;
        c >>= 64;
    }
    if (!fe_lt(&r, mod)) {
        uint64_t borrow = 0ull;
        for (int i = 0; i < 4; i++) {
            __uint128_t diff =
                (__uint128_t)r.limb[i] - (__uint128_t)mod->limb[i] - borrow;
            r.limb[i] = (uint64_t)diff;
            borrow = (diff >> 127) ? 1ull : 0ull;
        }
    }
#endif
    return r;
}

static inline bm_zk_fe256 fe_sub_mod(bm_zk_fe256 a, bm_zk_fe256 b,
                                     const bm_zk_fe256 *mod)
{
    bm_zk_fe256 r;
#if defined(__aarch64__)
    uint64_t d0, d1, d2, d3, s0, s1, s2, s3, borrow;
    __asm__(
        "subs %[d0], %[a0], %[b0]\n\t"
        "sbcs %[d1], %[a1], %[b1]\n\t"
        "sbcs %[d2], %[a2], %[b2]\n\t"
        "sbcs %[d3], %[a3], %[b3]\n\t"
        "cset %[bw], cc\n\t"
        "adds %[s0], %[d0], %[m0]\n\t"
        "adcs %[s1], %[d1], %[m1]\n\t"
        "adcs %[s2], %[d2], %[m2]\n\t"
        "adc  %[s3], %[d3], %[m3]\n\t"
        "tst  %[bw], %[bw]\n\t"
        "csel %[d0], %[s0], %[d0], ne\n\t"
        "csel %[d1], %[s1], %[d1], ne\n\t"
        "csel %[d2], %[s2], %[d2], ne\n\t"
        "csel %[d3], %[s3], %[d3], ne\n\t"
        : [d0] "=&r"(d0), [d1] "=&r"(d1), [d2] "=&r"(d2), [d3] "=&r"(d3),
          [s0] "=&r"(s0), [s1] "=&r"(s1), [s2] "=&r"(s2), [s3] "=&r"(s3),
          [bw] "=&r"(borrow)
        : [a0] "r"(a.limb[0]), [a1] "r"(a.limb[1]), [a2] "r"(a.limb[2]),
          [a3] "r"(a.limb[3]), [b0] "r"(b.limb[0]), [b1] "r"(b.limb[1]),
          [b2] "r"(b.limb[2]), [b3] "r"(b.limb[3]), [m0] "r"(mod->limb[0]),
          [m1] "r"(mod->limb[1]), [m2] "r"(mod->limb[2]), [m3] "r"(mod->limb[3])
        : "cc");
    r.limb[0] = d0; r.limb[1] = d1; r.limb[2] = d2; r.limb[3] = d3;
#else
    uint64_t borrow = 0ull;
    for (int i = 0; i < 4; i++) {
        __uint128_t diff =
            (__uint128_t)a.limb[i] - (__uint128_t)b.limb[i] - borrow;
        r.limb[i] = (uint64_t)diff;
        borrow = (diff >> 127) ? 1ull : 0ull;
    }
    if (borrow) {
        __uint128_t c = 0;
        for (int i = 0; i < 4; i++) {
            c += (__uint128_t)r.limb[i] + (__uint128_t)mod->limb[i];
            r.limb[i] = (uint64_t)c;
            c >>= 64;
        }
    }
#endif
    return r;
}

static inline bm_zk_fe256 fe_neg_mod(bm_zk_fe256 a, const bm_zk_fe256 *mod)
{
    if (fe_is_zero(&a)) {
        return kFeZero;
    }
    return fe_sub_mod(*mod, a, mod);
}

static inline bm_zk_fe256 fe_dbl_mod(bm_zk_fe256 a, const bm_zk_fe256 *mod)
{
    return fe_add_mod(a, a, mod);
}

// Spare-bit 4x64-bit CIOS Montgomery multiplication for modulus M < 2^254.
// Because M < 2^254, every intermediate shifted accumulator stays < 2*M < 2^255
// with zero overflow into a 5th limb.
static inline bm_zk_fe256 fe_mont_mul(bm_zk_fe256 a, bm_zk_fe256 b,
                                      const bm_zk_fe256 *mod, uint64_t inv64)
{
    const uint64_t b0 = b.limb[0], b1 = b.limb[1], b2 = b.limb[2],
                   b3 = b.limb[3];
    const uint64_t m0 = mod->limb[0], m1 = mod->limb[1], m2 = mod->limb[2],
                   m3 = mod->limb[3];
    uint64_t t0 = 0ull, t1 = 0ull, t2 = 0ull, t3 = 0ull;

#if defined(__aarch64__)
    for (int i = 0; i < 4; i++) {
        const uint64_t ai = a.limb[i];
        uint64_t t4, l0, l1, l2, l3, h0, h1, h2, h3;
        if (i == 0) {
            __asm__(
                "mul   %[t0], %[ai], %[b0]\n\t"
                "umulh %[h0], %[ai], %[b0]\n\t"
                "mul   %[l1], %[ai], %[b1]\n\t"
                "umulh %[h1], %[ai], %[b1]\n\t"
                "mul   %[l2], %[ai], %[b2]\n\t"
                "umulh %[h2], %[ai], %[b2]\n\t"
                "mul   %[l3], %[ai], %[b3]\n\t"
                "umulh %[h3], %[ai], %[b3]\n\t"
                "adds  %[t1], %[l1], %[h0]\n\t"
                "adcs  %[t2], %[l2], %[h1]\n\t"
                "adcs  %[t3], %[l3], %[h2]\n\t"
                "adc   %[t4], %[h3], xzr\n\t"
                : [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2),
                  [t3] "=&r"(t3), [t4] "=&r"(t4), [l1] "=&r"(l1),
                  [l2] "=&r"(l2), [l3] "=&r"(l3), [h0] "=&r"(h0),
                  [h1] "=&r"(h1), [h2] "=&r"(h2), [h3] "=&r"(h3)
                : [ai] "r"(ai), [b0] "r"(b0), [b1] "r"(b1), [b2] "r"(b2),
                  [b3] "r"(b3)
                : "cc");
        } else {
            __asm__(
                "mul   %[l0], %[ai], %[b0]\n\t"
                "umulh %[h0], %[ai], %[b0]\n\t"
                "mul   %[l1], %[ai], %[b1]\n\t"
                "umulh %[h1], %[ai], %[b1]\n\t"
                "mul   %[l2], %[ai], %[b2]\n\t"
                "umulh %[h2], %[ai], %[b2]\n\t"
                "mul   %[l3], %[ai], %[b3]\n\t"
                "umulh %[h3], %[ai], %[b3]\n\t"
                "adds  %[t0], %[t0], %[l0]\n\t"
                "adcs  %[t1], %[t1], %[l1]\n\t"
                "adcs  %[t2], %[t2], %[l2]\n\t"
                "adcs  %[t3], %[t3], %[l3]\n\t"
                "adc   %[t4], xzr, %[h3]\n\t"
                "adds  %[t1], %[t1], %[h0]\n\t"
                "adcs  %[t2], %[t2], %[h1]\n\t"
                "adcs  %[t3], %[t3], %[h2]\n\t"
                "adc   %[t4], %[t4], xzr\n\t"
                : [t0] "+r"(t0), [t1] "+r"(t1), [t2] "+r"(t2), [t3] "+r"(t3),
                  [t4] "=&r"(t4), [l0] "=&r"(l0), [l1] "=&r"(l1),
                  [l2] "=&r"(l2), [l3] "=&r"(l3), [h0] "=&r"(h0),
                  [h1] "=&r"(h1), [h2] "=&r"(h2), [h3] "=&r"(h3)
                : [ai] "r"(ai), [b0] "r"(b0), [b1] "r"(b1), [b2] "r"(b2),
                  [b3] "r"(b3)
                : "cc");
        }
        const uint64_t q = t0 * inv64;
        __asm__(
            "mul   %[l0], %[q], %[m0]\n\t"
            "umulh %[h0], %[q], %[m0]\n\t"
            "mul   %[l1], %[q], %[m1]\n\t"
            "umulh %[h1], %[q], %[m1]\n\t"
            "mul   %[l2], %[q], %[m2]\n\t"
            "umulh %[h2], %[q], %[m2]\n\t"
            "mul   %[l3], %[q], %[m3]\n\t"
            "umulh %[h3], %[q], %[m3]\n\t"
            "adds  xzr, %[t0], %[l0]\n\t"
            "adcs  %[t0], %[t1], %[l1]\n\t"
            "adcs  %[t1], %[t2], %[l2]\n\t"
            "adcs  %[t2], %[t3], %[l3]\n\t"
            "adc   %[t3], %[t4], %[h3]\n\t"
            "adds  %[t0], %[t0], %[h0]\n\t"
            "adcs  %[t1], %[t1], %[h1]\n\t"
            "adcs  %[t2], %[t2], %[h2]\n\t"
            "adc   %[t3], %[t3], xzr\n\t"
            : [t0] "+r"(t0), [t1] "+r"(t1), [t2] "+r"(t2), [t3] "+r"(t3),
              [l0] "=&r"(l0), [l1] "=&r"(l1), [l2] "=&r"(l2), [l3] "=&r"(l3),
              [h0] "=&r"(h0), [h1] "=&r"(h1), [h2] "=&r"(h2), [h3] "=&r"(h3)
            : [q] "r"(q), [t4] "r"(t4), [m0] "r"(m0), [m1] "r"(m1),
              [m2] "r"(m2), [m3] "r"(m3)
            : "cc");
    }
    uint64_t d0, d1, d2, d3;
    __asm__(
        "subs %[d0], %[t0], %[m0]\n\t"
        "sbcs %[d1], %[t1], %[m1]\n\t"
        "sbcs %[d2], %[t2], %[m2]\n\t"
        "sbcs %[d3], %[t3], %[m3]\n\t"
        "csel %[t0], %[d0], %[t0], hs\n\t"
        "csel %[t1], %[d1], %[t1], hs\n\t"
        "csel %[t2], %[d2], %[t2], hs\n\t"
        "csel %[t3], %[d3], %[t3], hs\n\t"
        : [t0] "+r"(t0), [t1] "+r"(t1), [t2] "+r"(t2), [t3] "+r"(t3),
          [d0] "=&r"(d0), [d1] "=&r"(d1), [d2] "=&r"(d2), [d3] "=&r"(d3)
        : [m0] "r"(m0), [m1] "r"(m1), [m2] "r"(m2), [m3] "r"(m3)
        : "cc");
    bm_zk_fe256 r = {{t0, t1, t2, t3}};
    return r;
#else
    for (int i = 0; i < 4; i++) {
        const __uint128_t ai = a.limb[i];
        __uint128_t c = ai * b0 + t0;
        t0 = (uint64_t)c; c >>= 64;
        c += ai * b1 + t1;
        t1 = (uint64_t)c; c >>= 64;
        c += ai * b2 + t2;
        t2 = (uint64_t)c; c >>= 64;
        c += ai * b3 + t3;
        t3 = (uint64_t)c;
        const uint64_t t4 = (uint64_t)(c >> 64);

        const __uint128_t q = (uint64_t)(t0 * inv64);
        c = q * m0 + t0; c >>= 64;
        c += q * m1 + t1; t0 = (uint64_t)c; c >>= 64;
        c += q * m2 + t2; t1 = (uint64_t)c; c >>= 64;
        c += q * m3 + t3; t2 = (uint64_t)c;
        t3 = t4 + (uint64_t)(c >> 64);
    }
    bm_zk_fe256 r = {{t0, t1, t2, t3}};
    if (!fe_lt(&r, mod)) {
        r = fe_sub_mod(r, *mod, mod);
    }
    return r;
#endif
}

// Fast SOS 4x64-bit Montgomery squaring (10 mul/umulh pairs instead of 16).
static inline bm_zk_fe256 fe_mont_sqr(bm_zk_fe256 a, const bm_zk_fe256 *mod,
                                      uint64_t inv64)
{
    const uint64_t a0 = a.limb[0], a1 = a.limb[1], a2 = a.limb[2],
                   a3 = a.limb[3];
    const uint64_t m0 = mod->limb[0], m1 = mod->limb[1], m2 = mod->limb[2],
                   m3 = mod->limb[3];
    __uint128_t c;
    uint64_t r0, r1, r2, r3, r4, r5, r6, r7;

    // Off-diagonal products: a0*(a1,a2,a3), a1*(a2,a3), a2*a3.
    c = (__uint128_t)a0 * a1; r1 = (uint64_t)c; c >>= 64;
    c += (__uint128_t)a0 * a2; r2 = (uint64_t)c; c >>= 64;
    c += (__uint128_t)a0 * a3; r3 = (uint64_t)c; r4 = (uint64_t)(c >> 64);

    c = (__uint128_t)a1 * a2 + r3; r3 = (uint64_t)c; c >>= 64;
    c += (__uint128_t)a1 * a3 + r4; r4 = (uint64_t)c; r5 = (uint64_t)(c >> 64);

    c = (__uint128_t)a2 * a3 + r5; r5 = (uint64_t)c; r6 = (uint64_t)(c >> 64);

    // Double off-diagonal products.
    r7 = r6 >> 63;
    r6 = (r6 << 1) | (r5 >> 63);
    r5 = (r5 << 1) | (r4 >> 63);
    r4 = (r4 << 1) | (r3 >> 63);
    r3 = (r3 << 1) | (r2 >> 63);
    r2 = (r2 << 1) | (r1 >> 63);
    r1 = r1 << 1;

    // Add diagonal squares a0^2, a1^2, a2^2, a3^2.
    c = (__uint128_t)a0 * a0; r0 = (uint64_t)c; c >>= 64;
    c += r1; r1 = (uint64_t)c; c >>= 64;
    c += (__uint128_t)a1 * a1 + r2; r2 = (uint64_t)c; c >>= 64;
    c += r3; r3 = (uint64_t)c; c >>= 64;
    c += (__uint128_t)a2 * a2 + r4; r4 = (uint64_t)c; c >>= 64;
    c += r5; r5 = (uint64_t)c; c >>= 64;
    c += (__uint128_t)a3 * a3 + r6; r6 = (uint64_t)c;
    r7 += (uint64_t)(c >> 64);

    // 4-step Montgomery reduction (no overflow since a^2 < M^2 < 2^508).
    uint64_t t0 = r0, t1 = r1, t2 = r2, t3 = r3;
    uint64_t cy = 0ull;
    const uint64_t hi_w[4] = {r4, r5, r6, r7};
    for (int i = 0; i < 4; i++) {
        const __uint128_t q = (uint64_t)(t0 * inv64);
        __uint128_t cc = q * m0 + t0; cc >>= 64;
        cc += q * m1 + t1; t0 = (uint64_t)cc; cc >>= 64;
        cc += q * m2 + t2; t1 = (uint64_t)cc; cc >>= 64;
        cc += q * m3 + t3; t2 = (uint64_t)cc; cc >>= 64;
        cc += (__uint128_t)hi_w[i] + cy;
        t3 = (uint64_t)cc;
        cy = (uint64_t)(cc >> 64);
    }
    bm_zk_fe256 res = {{t0, t1, t2, t3}};
    if (!fe_lt(&res, mod)) {
        res = fe_sub_mod(res, *mod, mod);
    }
    return res;
}

static inline bm_zk_fe256 fr_add(bm_zk_fe256 a, bm_zk_fe256 b)
{
    return fe_add_mod(a, b, &kFrMod);
}
static inline bm_zk_fe256 fr_sub(bm_zk_fe256 a, bm_zk_fe256 b)
{
    return fe_sub_mod(a, b, &kFrMod);
}
static inline bm_zk_fe256 fr_neg(bm_zk_fe256 a)
{
    return fe_neg_mod(a, &kFrMod);
}
static inline bm_zk_fe256 fr_mul(bm_zk_fe256 a, bm_zk_fe256 b)
{
    return fe_mont_mul(a, b, &kFrMod, kFrInv64);
}
static inline bm_zk_fe256 fr_sqr(bm_zk_fe256 a)
{
    return fe_mont_sqr(a, &kFrMod, kFrInv64);
}
static inline bm_zk_fe256 fr_to_mont(bm_zk_fe256 a)
{
    return fr_mul(a, kFrR2);
}
static inline bm_zk_fe256 fr_from_mont(bm_zk_fe256 a)
{
    return fr_mul(a, kFeOne);
}

static inline bm_zk_fe256 fq_add(bm_zk_fe256 a, bm_zk_fe256 b)
{
    return fe_add_mod(a, b, &kFqMod);
}
static inline bm_zk_fe256 fq_sub(bm_zk_fe256 a, bm_zk_fe256 b)
{
    return fe_sub_mod(a, b, &kFqMod);
}
static inline bm_zk_fe256 fq_neg(bm_zk_fe256 a)
{
    return fe_neg_mod(a, &kFqMod);
}
static inline bm_zk_fe256 fq_dbl(bm_zk_fe256 a)
{
    return fe_dbl_mod(a, &kFqMod);
}
static inline bm_zk_fe256 fq_mul(bm_zk_fe256 a, bm_zk_fe256 b)
{
    return fe_mont_mul(a, b, &kFqMod, kFqInv64);
}
static inline bm_zk_fe256 fq_sqr(bm_zk_fe256 a)
{
    return fe_mont_sqr(a, &kFqMod, kFqInv64);
}
static inline bm_zk_fe256 fq_to_mont(bm_zk_fe256 a)
{
    return fq_mul(a, kFqR2);
}
static inline bm_zk_fe256 fq_from_mont(bm_zk_fe256 a)
{
    return fq_mul(a, kFeOne);
}

// 4-bit fixed-window Montgomery exponentiation (constant-pattern, ~315 muls).
static bm_zk_fe256 fe_pow_mont(bm_zk_fe256 base_mont, const bm_zk_fe256 *exp,
                               const bm_zk_fe256 *mod, uint64_t inv64,
                               bm_zk_fe256 mont_one)
{
    bm_zk_fe256 tbl[16];
    tbl[0] = mont_one;
    tbl[1] = base_mont;
    for (int i = 2; i < 16; i++) {
        tbl[i] = fe_mont_mul(tbl[i - 1], base_mont, mod, inv64);
    }
    bm_zk_fe256 acc = mont_one;
    int started = 0;
    for (int wi = 3; wi >= 0; wi--) {
        const uint64_t word = exp->limb[wi];
        for (int shift = 60; shift >= 0; shift -= 4) {
            const uint32_t nib = (uint32_t)((word >> shift) & 15u);
            if (started) {
                acc = fe_mont_sqr(acc, mod, inv64);
                acc = fe_mont_sqr(acc, mod, inv64);
                acc = fe_mont_sqr(acc, mod, inv64);
                acc = fe_mont_sqr(acc, mod, inv64);
                if (nib != 0u) {
                    acc = fe_mont_mul(acc, tbl[nib], mod, inv64);
                }
            } else if (nib != 0u) {
                acc = tbl[nib];
                started = 1;
            }
        }
    }
    return acc;
}

static inline bm_zk_fe256 fr_inv_mont_scalar(bm_zk_fe256 a_mont)
{
    if (fe_is_zero(&a_mont)) {
        return kFeZero;
    }
    return fe_pow_mont(a_mont, &kFrRMinus2, &kFrMod, kFrInv64, kFrR);
}

static inline bm_zk_fe256 fq_inv_mont_scalar(bm_zk_fe256 a_mont)
{
    if (fe_is_zero(&a_mont)) {
        return kFeZero;
    }
    return fe_pow_mont(a_mont, &kFqPMinus2, &kFqMod, kFqInv64, kFqR);
}

// ---------------------------------------------------------------------------
// Public Scalar Field, Curve, and Validation Helpers
// ---------------------------------------------------------------------------

bm_status bm_zk_params_check(const bm_zk_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (params->threads > BM_ZK_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

uint64_t bm_zk_merkle_node_count(uint64_t n_leaves)
{
    if (!zk_is_pow2_u64(n_leaves)) {
        return 0ull;
    }
    if (n_leaves > (UINT64_MAX >> 1)) {
        return 0ull;
    }
    return (n_leaves << 1) - 1ull;
}

void bm_zk_fr_modulus(bm_zk_fe256 *out)
{
    if (out != NULL) *out = kFrMod;
}
void bm_zk_fr_mont_one(bm_zk_fe256 *out)
{
    if (out != NULL) *out = kFrR;
}
int bm_zk_fr_is_canonical(const bm_zk_fe256 *a)
{
    return a != NULL && fe_lt(a, &kFrMod);
}
void bm_zk_fr_to_mont(const bm_zk_fe256 *a, bm_zk_fe256 *out)
{
    if (a != NULL && out != NULL) *out = fr_to_mont(*a);
}
void bm_zk_fr_from_mont(const bm_zk_fe256 *a, bm_zk_fe256 *out)
{
    if (a != NULL && out != NULL) *out = fr_from_mont(*a);
}
void bm_zk_fr_add(const bm_zk_fe256 *a, const bm_zk_fe256 *b, bm_zk_fe256 *out)
{
    if (a != NULL && b != NULL && out != NULL) *out = fr_add(*a, *b);
}
void bm_zk_fr_sub(const bm_zk_fe256 *a, const bm_zk_fe256 *b, bm_zk_fe256 *out)
{
    if (a != NULL && b != NULL && out != NULL) *out = fr_sub(*a, *b);
}
void bm_zk_fr_neg(const bm_zk_fe256 *a, bm_zk_fe256 *out)
{
    if (a != NULL && out != NULL) *out = fr_neg(*a);
}
void bm_zk_fr_mul_mont(const bm_zk_fe256 *a, const bm_zk_fe256 *b,
                       bm_zk_fe256 *out)
{
    if (a != NULL && b != NULL && out != NULL) *out = fr_mul(*a, *b);
}
void bm_zk_fr_pow_mont(const bm_zk_fe256 *base_mont, const bm_zk_fe256 *exp,
                       bm_zk_fe256 *out_mont)
{
    if (base_mont != NULL && exp != NULL && out_mont != NULL) {
        *out_mont = fe_pow_mont(*base_mont, exp, &kFrMod, kFrInv64, kFrR);
    }
}
void bm_zk_fr_inv_mont(const bm_zk_fe256 *a_mont, bm_zk_fe256 *out_mont)
{
    if (a_mont != NULL && out_mont != NULL) {
        *out_mont = fr_inv_mont_scalar(*a_mont);
    }
}

void bm_zk_fq_modulus(bm_zk_fe256 *out)
{
    if (out != NULL) *out = kFqMod;
}
void bm_zk_fq_mont_one(bm_zk_fe256 *out)
{
    if (out != NULL) *out = kFqR;
}
int bm_zk_fq_is_canonical(const bm_zk_fe256 *a)
{
    return a != NULL && fe_lt(a, &kFqMod);
}
void bm_zk_fq_to_mont(const bm_zk_fe256 *a, bm_zk_fe256 *out)
{
    if (a != NULL && out != NULL) *out = fq_to_mont(*a);
}
void bm_zk_fq_from_mont(const bm_zk_fe256 *a, bm_zk_fe256 *out)
{
    if (a != NULL && out != NULL) *out = fq_from_mont(*a);
}
void bm_zk_fq_add(const bm_zk_fe256 *a, const bm_zk_fe256 *b, bm_zk_fe256 *out)
{
    if (a != NULL && b != NULL && out != NULL) *out = fq_add(*a, *b);
}
void bm_zk_fq_sub(const bm_zk_fe256 *a, const bm_zk_fe256 *b, bm_zk_fe256 *out)
{
    if (a != NULL && b != NULL && out != NULL) *out = fq_sub(*a, *b);
}
void bm_zk_fq_neg(const bm_zk_fe256 *a, bm_zk_fe256 *out)
{
    if (a != NULL && out != NULL) *out = fq_neg(*a);
}
void bm_zk_fq_mul_mont(const bm_zk_fe256 *a, const bm_zk_fe256 *b,
                       bm_zk_fe256 *out)
{
    if (a != NULL && b != NULL && out != NULL) *out = fq_mul(*a, *b);
}
void bm_zk_fq_inv_mont(const bm_zk_fe256 *a_mont, bm_zk_fe256 *out_mont)
{
    if (a_mont != NULL && out_mont != NULL) {
        *out_mont = fq_inv_mont_scalar(*a_mont);
    }
}

// ---------------------------------------------------------------------------
// 1. Batched Fr Montgomery Multiplication & O(N) Montgomery Batch Inversion
// ---------------------------------------------------------------------------

typedef struct fr_mul_ctx {
    const bm_zk_fe256 *a;
    const bm_zk_fe256 *b;
    bm_zk_fe256 *out;
    uint64_t start;
    uint64_t count;
    uint32_t parts;
} fr_mul_ctx;

static void fr_mul_worker(void *vctx, uint32_t idx)
{
    const fr_mul_ctx *c = (const fr_mul_ctx *)vctx;
    const uint64_t lo = c->start + (c->count * (uint64_t)idx) / c->parts;
    const uint64_t hi = c->start + (c->count * (uint64_t)(idx + 1u)) / c->parts;
    for (uint64_t i = lo; i < hi; i++) {
        c->out[i] = fr_mul(c->a[i], c->b[i]);
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_zk_fr_mul_slice(const bm_zk_fe256 *a, const bm_zk_fe256 *b,
                       bm_zk_fe256 *out, uint64_t start, uint64_t end,
                       uint32_t threads)
{
    if (end <= start) {
        return;
    }
    const uint64_t count = end - start;
    const uint32_t nt = zk_resolve_threads(threads);
    if (nt <= 1u || count < ZK_FR_MUL_PAR_MIN) {
        for (uint64_t i = start; i < end; i++) {
            out[i] = fr_mul(a[i], b[i]);
        }
        return;
    }
    fr_mul_ctx ctx = {a, b, out, start, count, nt};
    bm_sme_pool_run(fr_mul_worker, &ctx, nt);
}

bm_status bm_cpu_zk_fr_mul(const bm_zk_fe256 *a, const bm_zk_fe256 *b,
                           bm_zk_fe256 *out, uint64_t n,
                           const bm_zk_params *params)
{
    bm_status st = bm_zk_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n == 0ull) {
        return BM_OK;
    }
    if (a == NULL || b == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t bytes = 0ull;
    if (zk_mul_u64_ovf(n, sizeof(bm_zk_fe256), &bytes)) {
        return BM_ERR_RANGE;
    }
    if (zk_bad_partial_overlap(a, (size_t)bytes, out, (size_t)bytes) ||
        zk_bad_partial_overlap(b, (size_t)bytes, out, (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    bm_cpu_zk_fr_mul_slice(a, b, out, 0ull, n,
                           params != NULL ? params->threads : 0u);
    return BM_OK;
}

// L1D-resident (32 KiB prefix tile) O(N) Montgomery's-trick batch inversion.
// Handles zero inputs cleanly (inv(0) = 0) and supports exact in-place.
#define ZK_INV_TILE 1024u

static void fr_inv_range_serial(const bm_zk_fe256 *in, bm_zk_fe256 *out,
                                uint64_t lo, uint64_t hi)
{
    bm_zk_fe256 pref[ZK_INV_TILE];
    for (uint64_t base = lo; base < hi; base += ZK_INV_TILE) {
        const uint32_t len = (uint32_t)((hi - base) < (uint64_t)ZK_INV_TILE
                                            ? (hi - base)
                                            : (uint64_t)ZK_INV_TILE);
        bm_zk_fe256 acc = kFrR;
        for (uint32_t j = 0u; j < len; j++) {
            pref[j] = acc;
            const bm_zk_fe256 v = in[base + j];
            if (!fe_is_zero(&v)) {
                acc = fr_mul(acc, v);
            }
        }
        bm_zk_fe256 inv = fr_inv_mont_scalar(acc);
        for (uint32_t j = len; j > 0u; j--) {
            const uint32_t idx = j - 1u;
            const bm_zk_fe256 v = in[base + idx];
            if (fe_is_zero(&v)) {
                out[base + idx] = kFeZero;
            } else {
                out[base + idx] = fr_mul(inv, pref[idx]);
                inv = fr_mul(inv, v);
            }
        }
    }
}

typedef struct fr_inv_ctx {
    const bm_zk_fe256 *in;
    bm_zk_fe256 *out;
    uint64_t start;
    uint64_t count;
    uint32_t parts;
} fr_inv_ctx;

static void fr_inv_worker(void *vctx, uint32_t idx)
{
    const fr_inv_ctx *c = (const fr_inv_ctx *)vctx;
    const uint64_t lo = c->start + (c->count * (uint64_t)idx) / c->parts;
    const uint64_t hi = c->start + (c->count * (uint64_t)(idx + 1u)) / c->parts;
    fr_inv_range_serial(c->in, c->out, lo, hi);
}

__attribute__((visibility("hidden"))) void
bm_cpu_zk_fr_inv_slice(const bm_zk_fe256 *in, bm_zk_fe256 *out, uint64_t start,
                       uint64_t end, uint32_t threads)
{
    if (end <= start) {
        return;
    }
    const uint64_t count = end - start;
    const uint32_t nt = zk_resolve_threads(threads);
    if (nt <= 1u || count < ZK_FR_INV_PAR_MIN) {
        fr_inv_range_serial(in, out, start, end);
        return;
    }
    fr_inv_ctx ctx = {in, out, start, count, nt};
    bm_sme_pool_run(fr_inv_worker, &ctx, nt);
}

bm_status bm_cpu_zk_fr_inv_batch(const bm_zk_fe256 *in, bm_zk_fe256 *out,
                                 uint64_t n, const bm_zk_params *params)
{
    bm_status st = bm_zk_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n == 0ull) {
        return BM_OK;
    }
    if (in == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t bytes = 0ull;
    if (zk_mul_u64_ovf(n, sizeof(bm_zk_fe256), &bytes)) {
        return BM_ERR_RANGE;
    }
    if (zk_bad_partial_overlap(in, (size_t)bytes, out, (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    bm_cpu_zk_fr_inv_slice(in, out, 0ull, n,
                           params != NULL ? params->threads : 0u);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. Exact BN254 Fr Cyclic NTT / INTT (Batched <= 4096 & Four-Step <= 2^20)
// ---------------------------------------------------------------------------

// Returns cached twiddle tables for power-of-two n in [1, 2^20].
// For n <= 1024: fwd_lo[0..n-1] = omega_n^j * R, fwd_hi = NULL.
// For n > 1024:  fwd_lo[0..1023] = omega_n^j * R,
//                fwd_hi[0..1023] = omega_n^(1024*j) * R.
static bm_status ntt_ensure_tables(uint32_t n, const zk_ntt_tw_slot **slot_out)
{
    const uint32_t logn = zk_log2_u32(n);
    pthread_mutex_lock(&g_zk_ntt_tw_mu);
    zk_ntt_tw_slot *s = &g_zk_ntt_tw[logn];
    if (s->n == n) {
        *slot_out = s;
        pthread_mutex_unlock(&g_zk_ntt_tw_mu);
        return BM_OK;
    }
    const uint32_t lo_cnt = (n <= 1024u) ? n : 1024u;
    const uint32_t hi_cnt = (n <= 1024u) ? 0u : 1024u;
    bm_zk_fe256 *fl =
        (bm_zk_fe256 *)zk_alloc_aligned((size_t)lo_cnt * sizeof(bm_zk_fe256));
    bm_zk_fe256 *il =
        (bm_zk_fe256 *)zk_alloc_aligned((size_t)lo_cnt * sizeof(bm_zk_fe256));
    bm_zk_fe256 *fh =
        (hi_cnt > 0u) ? (bm_zk_fe256 *)zk_alloc_aligned((size_t)hi_cnt *
                                                        sizeof(bm_zk_fe256))
                      : NULL;
    bm_zk_fe256 *ih =
        (hi_cnt > 0u) ? (bm_zk_fe256 *)zk_alloc_aligned((size_t)hi_cnt *
                                                        sizeof(bm_zk_fe256))
                      : NULL;
    if (fl == NULL || il == NULL ||
        (hi_cnt > 0u && (fh == NULL || ih == NULL))) {
        free(fl); free(il); free(fh); free(ih);
        pthread_mutex_unlock(&g_zk_ntt_tw_mu);
        return BM_ERR_MEMORY;
    }

    // omega_n = omega_28^(2^(28 - logn)).
    bm_zk_fe256 wf = kFrOmega28Mont;
    bm_zk_fe256 wi = kFrOmega28InvMont;
    for (uint32_t sq = 0u; sq < 28u - logn; sq++) {
        wf = fr_sqr(wf);
        wi = fr_sqr(wi);
    }
    bm_zk_fe256 cf = kFrR;
    bm_zk_fe256 ci = kFrR;
    for (uint32_t j = 0u; j < lo_cnt; j++) {
        fl[j] = cf;
        il[j] = ci;
        cf = fr_mul(cf, wf);
        ci = fr_mul(ci, wi);
    }
    if (hi_cnt > 0u) {
        // cf == wf^1024, ci == wi^1024.
        const bm_zk_fe256 wf1024 = cf;
        const bm_zk_fe256 wi1024 = ci;
        bm_zk_fe256 hf = kFrR;
        bm_zk_fe256 hi = kFrR;
        for (uint32_t j = 0u; j < hi_cnt; j++) {
            fh[j] = hf;
            ih[j] = hi;
            hf = fr_mul(hf, wf1024);
            hi = fr_mul(hi, wi1024);
        }
    }
    bm_zk_fe256 n_fe = {{(uint64_t)n, 0ull, 0ull, 0ull}};
    s->n_inv_mont = fr_inv_mont_scalar(fr_to_mont(n_fe));
    s->fwd_lo = fl;
    s->fwd_hi = fh;
    s->inv_lo = il;
    s->inv_hi = ih;
    s->n = n;
    *slot_out = s;
    pthread_mutex_unlock(&g_zk_ntt_tw_mu);
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_zk_ntt_get_tables(uint32_t n, bm_zk_ntt_dir dir,
                         const bm_zk_fe256 **lo_out, const bm_zk_fe256 **hi_out,
                         bm_zk_fe256 *n_inv_mont_out)
{
    if (n == 0u || !zk_is_pow2_u64(n) || n > BM_ZK_NTT_MAX_N) {
        return BM_ERR_RANGE;
    }
    const zk_ntt_tw_slot *s = NULL;
    bm_status st = ntt_ensure_tables(n, &s);
    if (st != BM_OK) {
        return st;
    }
    if (lo_out != NULL) {
        *lo_out = (dir == BM_ZK_NTT_INVERSE) ? s->inv_lo : s->fwd_lo;
    }
    if (hi_out != NULL) {
        *hi_out = (dir == BM_ZK_NTT_INVERSE) ? s->inv_hi : s->fwd_hi;
    }
    if (n_inv_mont_out != NULL) {
        *n_inv_mont_out = s->n_inv_mont;
    }
    return BM_OK;
}

// Natural-order in-place cyclic NTT/INTT for n <= 1024 using Cooley-Tukey
// forward (bitrev -> DIT) and Gentleman-Sande inverse (DIF -> bitrev + 1/n).
static void ntt_small_inplace(bm_zk_fe256 *a, uint32_t n, bm_zk_ntt_dir dir,
                              const zk_ntt_tw_slot *tw, int apply_scale)
{
    if (n <= 1u) {
        return;
    }
    const uint32_t logn = zk_log2_u32(n);
    if (dir == BM_ZK_NTT_FORWARD) {
        const bm_zk_fe256 *w = tw->fwd_lo;
        for (uint32_t i = 0u; i < n; i++) {
            const uint32_t j = zk_bitrev_u32(i, logn);
            if (i < j) {
                const bm_zk_fe256 t = a[i];
                a[i] = a[j];
                a[j] = t;
            }
        }
        // Stage 0 (m = 2, half = 1): twiddle is always 1.
        for (uint32_t base = 0u; base < n; base += 2u) {
            const bm_zk_fe256 u = a[base];
            const bm_zk_fe256 v = a[base + 1u];
            a[base] = fr_add(u, v);
            a[base + 1u] = fr_sub(u, v);
        }
        for (uint32_t m = 4u; m <= n; m <<= 1) {
            const uint32_t half = m >> 1;
            const uint32_t step = n / m;
            for (uint32_t base = 0u; base < n; base += m) {
                // j = 0: twiddle == 1.
                {
                    const bm_zk_fe256 u = a[base];
                    const bm_zk_fe256 v = a[base + half];
                    a[base] = fr_add(u, v);
                    a[base + half] = fr_sub(u, v);
                }
                for (uint32_t j = 1u; j < half; j++) {
                    const bm_zk_fe256 u = a[base + j];
                    const bm_zk_fe256 v =
                        fr_mul(a[base + j + half], w[j * step]);
                    a[base + j] = fr_add(u, v);
                    a[base + j + half] = fr_sub(u, v);
                }
            }
        }
    } else {
        // Gentleman-Sande DIF inverse (natural -> bitrev) then bitrev + 1/n.
        const bm_zk_fe256 *w = tw->inv_lo;
        for (uint32_t m = n; m >= 4u; m >>= 1) {
            const uint32_t half = m >> 1;
            const uint32_t step = n / m;
            for (uint32_t base = 0u; base < n; base += m) {
                {
                    const bm_zk_fe256 u = a[base];
                    const bm_zk_fe256 v = a[base + half];
                    a[base] = fr_add(u, v);
                    a[base + half] = fr_sub(u, v);
                }
                for (uint32_t j = 1u; j < half; j++) {
                    const bm_zk_fe256 u = a[base + j];
                    const bm_zk_fe256 v = a[base + j + half];
                    a[base + j] = fr_add(u, v);
                    a[base + j + half] = fr_mul(fr_sub(u, v), w[j * step]);
                }
            }
        }
        // Final stage m = 2: twiddle is always 1.
        for (uint32_t base = 0u; base < n; base += 2u) {
            const bm_zk_fe256 u = a[base];
            const bm_zk_fe256 v = a[base + 1u];
            a[base] = fr_add(u, v);
            a[base + 1u] = fr_sub(u, v);
        }
        for (uint32_t i = 0u; i < n; i++) {
            const uint32_t j = zk_bitrev_u32(i, logn);
            if (i < j) {
                const bm_zk_fe256 t = a[i];
                a[i] = a[j];
                a[j] = t;
            }
        }
        if (apply_scale) {
            const bm_zk_fe256 ninv = tw->n_inv_mont;
            for (uint32_t i = 0u; i < n; i++) {
                a[i] = fr_mul(a[i], ninv);
            }
        }
    }
}

static void ntt_fourstep_dims(uint32_t n, uint32_t *n1_out, uint32_t *n2_out)
{
    const uint32_t logn = zk_log2_u32(n);
    const uint32_t log1 = (logn + 1u) >> 1;
    const uint32_t log2 = logn - log1;
    *n1_out = 1u << log1;
    *n2_out = 1u << log2;
}

typedef struct ntt_fs_pass1_ctx {
    const bm_zk_fe256 *in;
    bm_zk_fe256 *tmp; // layout [n2][n1]
    uint32_t n1;
    uint32_t n2;
    bm_zk_ntt_dir dir;
    const zk_ntt_tw_slot *tw_n1;
    const zk_ntt_tw_slot *tw_n;
    uint32_t j2_start;
    uint32_t j2_count;
    uint32_t parts;
} ntt_fs_pass1_ctx;

static void ntt_fs_pass1_worker(void *vctx, uint32_t idx)
{
    const ntt_fs_pass1_ctx *c = (const ntt_fs_pass1_ctx *)vctx;
    const uint32_t lo =
        c->j2_start + (uint32_t)(((uint64_t)c->j2_count * idx) / c->parts);
    const uint32_t hi = c->j2_start +
                        (uint32_t)(((uint64_t)c->j2_count * (idx + 1u)) /
                                   c->parts);
    const uint32_t n1 = c->n1;
    const uint32_t n2 = c->n2;
    const bm_zk_fe256 *tlo =
        (c->dir == BM_ZK_NTT_INVERSE) ? c->tw_n->inv_lo : c->tw_n->fwd_lo;
    const bm_zk_fe256 *thi =
        (c->dir == BM_ZK_NTT_INVERSE) ? c->tw_n->inv_hi : c->tw_n->fwd_hi;

    // Gather 4 columns at a time for cache-line efficiency.
    bm_zk_fe256 cols[4][1024];
    uint32_t j2 = lo;
    while (j2 < hi) {
        const uint32_t take = (hi - j2 >= 4u) ? 4u : (hi - j2);
        for (uint32_t j1 = 0u; j1 < n1; j1++) {
            const bm_zk_fe256 *row = c->in + (size_t)j1 * n2 + j2;
            for (uint32_t u = 0u; u < take; u++) {
                cols[u][j1] = row[u];
            }
        }
        for (uint32_t u = 0u; u < take; u++) {
            const uint32_t cj2 = j2 + u;
            ntt_small_inplace(cols[u], n1, c->dir, c->tw_n1, 0);
            bm_zk_fe256 *dst = c->tmp + (size_t)cj2 * n1;
            dst[0] = cols[u][0];
            if (cj2 == 0u) {
                memcpy(dst + 1u, cols[u] + 1u,
                       (size_t)(n1 - 1u) * sizeof(bm_zk_fe256));
            } else {
                for (uint32_t k1 = 1u; k1 < n1; k1++) {
                    const uint32_t e = cj2 * k1;
                    const bm_zk_fe256 w =
                        fr_mul(thi[e >> 10], tlo[e & 1023u]);
                    dst[k1] = fr_mul(cols[u][k1], w);
                }
            }
        }
        j2 += take;
    }
}

typedef struct ntt_fs_pass2_ctx {
    const bm_zk_fe256 *tmp; // layout [n2][n1]
    bm_zk_fe256 *out;       // layout [n2][n1] indexed by k2*n1 + k1
    uint32_t n1;
    uint32_t n2;
    bm_zk_ntt_dir dir;
    const zk_ntt_tw_slot *tw_n2;
    bm_zk_fe256 scale_mont;
    int apply_scale;
    uint32_t k1_start;
    uint32_t k1_count;
    uint32_t parts;
} ntt_fs_pass2_ctx;

static void ntt_fs_pass2_worker(void *vctx, uint32_t idx)
{
    const ntt_fs_pass2_ctx *c = (const ntt_fs_pass2_ctx *)vctx;
    const uint32_t lo =
        c->k1_start + (uint32_t)(((uint64_t)c->k1_count * idx) / c->parts);
    const uint32_t hi = c->k1_start +
                        (uint32_t)(((uint64_t)c->k1_count * (idx + 1u)) /
                                   c->parts);
    const uint32_t n1 = c->n1;
    const uint32_t n2 = c->n2;
    bm_zk_fe256 cols[4][1024];
    uint32_t k1 = lo;
    while (k1 < hi) {
        const uint32_t take = (hi - k1 >= 4u) ? 4u : (hi - k1);
        for (uint32_t j2 = 0u; j2 < n2; j2++) {
            const bm_zk_fe256 *row = c->tmp + (size_t)j2 * n1 + k1;
            for (uint32_t u = 0u; u < take; u++) {
                cols[u][j2] = row[u];
            }
        }
        for (uint32_t u = 0u; u < take; u++) {
            ntt_small_inplace(cols[u], n2, c->dir, c->tw_n2, 0);
            if (c->apply_scale) {
                const bm_zk_fe256 sc = c->scale_mont;
                for (uint32_t k2 = 0u; k2 < n2; k2++) {
                    cols[u][k2] = fr_mul(cols[u][k2], sc);
                }
            }
        }
        for (uint32_t k2 = 0u; k2 < n2; k2++) {
            bm_zk_fe256 *dst = c->out + (size_t)k2 * n1 + k1;
            for (uint32_t u = 0u; u < take; u++) {
                dst[u] = cols[u][k2];
            }
        }
        k1 += take;
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_zk_fr_ntt_fourstep_pass1_slice(const bm_zk_fe256 *in, bm_zk_fe256 *tmp,
                                      uint32_t n, bm_zk_ntt_dir dir,
                                      uint32_t j2_start, uint32_t j2_end,
                                      uint32_t threads)
{
    if (j2_end <= j2_start) {
        return BM_OK;
    }
    uint32_t n1 = 0u, n2 = 0u;
    ntt_fourstep_dims(n, &n1, &n2);
    const zk_ntt_tw_slot *tw_n1 = NULL, *tw_n = NULL;
    bm_status st = ntt_ensure_tables(n1, &tw_n1);
    if (st != BM_OK) return st;
    st = ntt_ensure_tables(n, &tw_n);
    if (st != BM_OK) return st;
    const uint32_t cnt = j2_end - j2_start;
    const uint32_t nt = zk_resolve_threads(threads);
    const uint32_t parts = (nt < cnt) ? nt : cnt;
    ntt_fs_pass1_ctx ctx = {in,   tmp,      n1,  n2,    dir,
                            tw_n1, tw_n, j2_start, cnt, parts};
    if (parts <= 1u) {
        ntt_fs_pass1_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(ntt_fs_pass1_worker, &ctx, parts);
    }
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_zk_fr_ntt_fourstep_pass2_slice(const bm_zk_fe256 *tmp, bm_zk_fe256 *out,
                                      uint32_t n, bm_zk_ntt_dir dir,
                                      uint32_t k1_start, uint32_t k1_end,
                                      uint32_t threads)
{
    if (k1_end <= k1_start) {
        return BM_OK;
    }
    uint32_t n1 = 0u, n2 = 0u;
    ntt_fourstep_dims(n, &n1, &n2);
    const zk_ntt_tw_slot *tw_n2 = NULL, *tw_n = NULL;
    bm_status st = ntt_ensure_tables(n2, &tw_n2);
    if (st != BM_OK) return st;
    st = ntt_ensure_tables(n, &tw_n);
    if (st != BM_OK) return st;
    const uint32_t cnt = k1_end - k1_start;
    const uint32_t nt = zk_resolve_threads(threads);
    const uint32_t parts = (nt < cnt) ? nt : cnt;
    ntt_fs_pass2_ctx ctx = {tmp,
                            out,
                            n1,
                            n2,
                            dir,
                            tw_n2,
                            tw_n->n_inv_mont,
                            (dir == BM_ZK_NTT_INVERSE) ? 1 : 0,
                            k1_start,
                            cnt,
                            parts};
    if (parts <= 1u) {
        ntt_fs_pass2_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(ntt_fs_pass2_worker, &ctx, parts);
    }
    return BM_OK;
}

// Single-poly Four-Step Bailey NTT in L1/L2 for n in [2048, 1048576].
static void ntt_fourstep_single_serial(const bm_zk_fe256 *in, bm_zk_fe256 *out,
                                       bm_zk_fe256 *tmp, uint32_t n,
                                       bm_zk_ntt_dir dir,
                                       const zk_ntt_tw_slot *tw_n1,
                                       const zk_ntt_tw_slot *tw_n2,
                                       const zk_ntt_tw_slot *tw_n)
{
    uint32_t n1 = 0u, n2 = 0u;
    ntt_fourstep_dims(n, &n1, &n2);
    ntt_fs_pass1_ctx p1 = {in, tmp, n1, n2, dir, tw_n1, tw_n, 0u, n2, 1u};
    ntt_fs_pass1_worker(&p1, 0u);
    ntt_fs_pass2_ctx p2 = {tmp,
                           out,
                           n1,
                           n2,
                           dir,
                           tw_n2,
                           tw_n->n_inv_mont,
                           (dir == BM_ZK_NTT_INVERSE) ? 1 : 0,
                           0u,
                           n1,
                           1u};
    ntt_fs_pass2_worker(&p2, 0u);
}

typedef struct ntt_batch_ctx {
    const bm_zk_fe256 *in;
    bm_zk_fe256 *out;
    uint64_t start_poly;
    uint64_t count_poly;
    uint32_t n;
    bm_zk_ntt_dir dir;
    const zk_ntt_tw_slot *tw_n1;
    const zk_ntt_tw_slot *tw_n2;
    const zk_ntt_tw_slot *tw_n;
    bm_zk_fe256 *per_thread_tmp;
    uint32_t parts;
} ntt_batch_ctx;

static void ntt_batch_worker(void *vctx, uint32_t idx)
{
    const ntt_batch_ctx *c = (const ntt_batch_ctx *)vctx;
    const uint64_t lo =
        c->start_poly + (c->count_poly * (uint64_t)idx) / c->parts;
    const uint64_t hi =
        c->start_poly + (c->count_poly * (uint64_t)(idx + 1u)) / c->parts;
    const uint32_t n = c->n;
    if (n <= 1024u) {
        for (uint64_t b = lo; b < hi; b++) {
            const bm_zk_fe256 *src = c->in + b * (uint64_t)n;
            bm_zk_fe256 *dst = c->out + b * (uint64_t)n;
            if (src != dst) {
                memcpy(dst, src, (size_t)n * sizeof(bm_zk_fe256));
            }
            ntt_small_inplace(dst, n, c->dir, c->tw_n, 1);
        }
    } else {
        bm_zk_fe256 *tmp = c->per_thread_tmp + (size_t)idx * (size_t)n;
        for (uint64_t b = lo; b < hi; b++) {
            ntt_fourstep_single_serial(c->in + b * (uint64_t)n,
                                       c->out + b * (uint64_t)n, tmp, n, c->dir,
                                       c->tw_n1, c->tw_n2, c->tw_n);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_zk_fr_ntt_slice(const bm_zk_fe256 *in, bm_zk_fe256 *out,
                       uint64_t start_poly, uint64_t end_poly, uint32_t n,
                       bm_zk_ntt_dir dir, uint32_t threads)
{
    if (end_poly <= start_poly) {
        return BM_OK;
    }
    if (n == 1u) {
        if (in != out) {
            memcpy(out + start_poly, in + start_poly,
                   (size_t)(end_poly - start_poly) * sizeof(bm_zk_fe256));
        }
        return BM_OK;
    }
    const zk_ntt_tw_slot *tw_n = NULL;
    bm_status st = ntt_ensure_tables(n, &tw_n);
    if (st != BM_OK) {
        return st;
    }
    const uint64_t count = end_poly - start_poly;
    const uint32_t nt = zk_resolve_threads(threads);

    if (n <= 1024u) {
        const uint32_t parts = (nt < count) ? nt : (uint32_t)count;
        ntt_batch_ctx ctx = {in,   out,  start_poly, count, n,     dir,
                             NULL, NULL, tw_n,       NULL,  parts};
        if (parts <= 1u || (count * (uint64_t)n) < 2048ull) {
            ctx.parts = 1u;
            ntt_batch_worker(&ctx, 0u);
        } else {
            bm_sme_pool_run(ntt_batch_worker, &ctx, parts);
        }
        return BM_OK;
    }

    uint32_t n1 = 0u, n2 = 0u;
    ntt_fourstep_dims(n, &n1, &n2);
    const zk_ntt_tw_slot *tw_n1 = NULL, *tw_n2 = NULL;
    st = ntt_ensure_tables(n1, &tw_n1);
    if (st != BM_OK) return st;
    st = ntt_ensure_tables(n2, &tw_n2);
    if (st != BM_OK) return st;

    // Single-polynomial (or small batch) large NTT: parallelize inside
    // Four-Step Bailey across all P-cores.
    if (count < (uint64_t)nt || n >= 16384u) {
        size_t cap = 0u;
        bm_zk_fe256 *tmp =
            (bm_zk_fe256 *)zk_scratch_acquire((size_t)n * sizeof(bm_zk_fe256),
                                              &cap);
        if (tmp == NULL) {
            return BM_ERR_MEMORY;
        }
        for (uint64_t b = start_poly; b < end_poly; b++) {
            st = bm_cpu_zk_fr_ntt_fourstep_pass1_slice(
                in + b * (uint64_t)n, tmp, n, dir, 0u, n2, nt);
            if (st != BM_OK) break;
            st = bm_cpu_zk_fr_ntt_fourstep_pass2_slice(
                tmp, out + b * (uint64_t)n, n, dir, 0u, n1, nt);
            if (st != BM_OK) break;
        }
        zk_scratch_release(tmp, cap);
        return st;
    }

    // Batched n in {2048, 4096, 8192}: 1 independent temp poly per P-core.
    const uint32_t parts = (nt < count) ? nt : (uint32_t)count;
    size_t cap = 0u;
    bm_zk_fe256 *ptmp = (bm_zk_fe256 *)zk_scratch_acquire(
        (size_t)parts * (size_t)n * sizeof(bm_zk_fe256), &cap);
    if (ptmp == NULL) {
        return BM_ERR_MEMORY;
    }
    ntt_batch_ctx ctx = {in,    out,   start_poly, count, n,    dir,
                         tw_n1, tw_n2, tw_n,       ptmp,  parts};
    if (parts <= 1u) {
        ntt_batch_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(ntt_batch_worker, &ctx, parts);
    }
    zk_scratch_release(ptmp, cap);
    return BM_OK;
}

bm_status bm_cpu_zk_fr_ntt(const bm_zk_fe256 *in, bm_zk_fe256 *out,
                           uint64_t batch, uint32_t n, bm_zk_ntt_dir dir,
                           const bm_zk_params *params)
{
    bm_status st = bm_zk_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (dir != BM_ZK_NTT_FORWARD && dir != BM_ZK_NTT_INVERSE) {
        return BM_ERR_ARG;
    }
    if (n == 0u || !zk_is_pow2_u64(n) || n > BM_ZK_NTT_MAX_N) {
        return BM_ERR_RANGE;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    if (in == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t elems = 0ull, bytes = 0ull;
    if (zk_mul_u64_ovf(batch, (uint64_t)n, &elems) ||
        zk_mul_u64_ovf(elems, sizeof(bm_zk_fe256), &bytes)) {
        return BM_ERR_RANGE;
    }
    if (zk_bad_partial_overlap(in, (size_t)bytes, out, (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_zk_fr_ntt_slice(in, out, 0ull, batch, n, dir,
                                  params != NULL ? params->threads : 0u);
}

// ---------------------------------------------------------------------------
// 3. Exact BN254 G1 Elliptic Curve & 10-Core Batch-Affine Pippenger MSM
// ---------------------------------------------------------------------------

typedef struct g1_xyzz {
    bm_zk_fe256 x;
    bm_zk_fe256 y;
    bm_zk_fe256 zz;
    bm_zk_fe256 zzz;
} g1_xyzz;

static inline g1_xyzz xyzz_inf(void)
{
    g1_xyzz o = {kFeZero, kFeZero, kFeZero, kFeZero};
    return o;
}

static inline int xyzz_is_inf(const g1_xyzz *p)
{
    return fe_is_zero(&p->zz);
}

static inline int g1_aff_is_inf(const bm_zk_g1_affine *p)
{
    return fe_is_zero(&p->x) && fe_is_zero(&p->y);
}

// Complete XYZZ doubling for a = 0 (y^2 = x^3 + 3), Montgomery Fq coordinates.
static inline g1_xyzz xyzz_dbl(g1_xyzz p)
{
    if (fe_is_zero(&p.zz) || fe_is_zero(&p.y)) {
        return xyzz_inf();
    }
    const bm_zk_fe256 u = fq_dbl(p.y);
    const bm_zk_fe256 v = fq_sqr(u);
    const bm_zk_fe256 w = fq_mul(u, v);
    const bm_zk_fe256 s = fq_mul(p.x, v);
    const bm_zk_fe256 xx = fq_sqr(p.x);
    const bm_zk_fe256 m = fq_add(fq_dbl(xx), xx);
    const bm_zk_fe256 x3 = fq_sub(fq_sqr(m), fq_dbl(s));
    const bm_zk_fe256 y3 = fq_sub(fq_mul(m, fq_sub(s, x3)), fq_mul(w, p.y));
    g1_xyzz r = {x3, y3, fq_mul(v, p.zz), fq_mul(w, p.zzz)};
    return r;
}

// Complete XYZZ affine doubling (ZZ = 1, ZZZ = 1) for a = 0, Montgomery Fq.
static inline g1_xyzz xyzz_mdbl(bm_zk_g1_affine p)
{
    if (g1_aff_is_inf(&p) || fe_is_zero(&p.y)) {
        return xyzz_inf();
    }
    const bm_zk_fe256 u = fq_dbl(p.y);
    const bm_zk_fe256 v = fq_sqr(u);
    const bm_zk_fe256 w = fq_mul(u, v);
    const bm_zk_fe256 s = fq_mul(p.x, v);
    const bm_zk_fe256 xx = fq_sqr(p.x);
    const bm_zk_fe256 m = fq_add(fq_dbl(xx), xx);
    const bm_zk_fe256 x3 = fq_sub(fq_sqr(m), fq_dbl(s));
    const bm_zk_fe256 y3 = fq_sub(fq_mul(m, fq_sub(s, x3)), fq_mul(w, p.y));
    g1_xyzz r = {x3, y3, v, w};
    return r;
}

// Complete mixed XYZZ + Affine addition (handles O, P == Q, P == -Q).
static inline g1_xyzz xyzz_madd(g1_xyzz p1, bm_zk_g1_affine p2)
{
    if (g1_aff_is_inf(&p2)) {
        return p1;
    }
    if (fe_is_zero(&p1.zz)) {
        g1_xyzz r = {p2.x, p2.y, kFqR, kFqR};
        return r;
    }
    const bm_zk_fe256 u2 = fq_mul(p2.x, p1.zz);
    const bm_zk_fe256 s2 = fq_mul(p2.y, p1.zzz);
    const bm_zk_fe256 dp = fq_sub(u2, p1.x);
    const bm_zk_fe256 dr = fq_sub(s2, p1.y);
    if (fe_is_zero(&dp)) {
        if (fe_is_zero(&dr)) {
            return xyzz_mdbl(p2);
        }
        return xyzz_inf();
    }
    const bm_zk_fe256 pp = fq_sqr(dp);
    const bm_zk_fe256 ppp = fq_mul(dp, pp);
    const bm_zk_fe256 q = fq_mul(p1.x, pp);
    const bm_zk_fe256 x3 = fq_sub(fq_sub(fq_sqr(dr), ppp), fq_dbl(q));
    const bm_zk_fe256 y3 =
        fq_sub(fq_mul(dr, fq_sub(q, x3)), fq_mul(p1.y, ppp));
    g1_xyzz r = {x3, y3, fq_mul(p1.zz, pp), fq_mul(p1.zzz, ppp)};
    return r;
}

// Complete XYZZ + XYZZ addition (handles O, P == Q, P == -Q).
static inline g1_xyzz xyzz_add(g1_xyzz p1, g1_xyzz p2)
{
    if (fe_is_zero(&p1.zz)) {
        return p2;
    }
    if (fe_is_zero(&p2.zz)) {
        return p1;
    }
    const bm_zk_fe256 u1 = fq_mul(p1.x, p2.zz);
    const bm_zk_fe256 u2 = fq_mul(p2.x, p1.zz);
    const bm_zk_fe256 s1 = fq_mul(p1.y, p2.zzz);
    const bm_zk_fe256 s2 = fq_mul(p2.y, p1.zzz);
    const bm_zk_fe256 dp = fq_sub(u2, u1);
    const bm_zk_fe256 dr = fq_sub(s2, s1);
    if (fe_is_zero(&dp)) {
        if (fe_is_zero(&dr)) {
            return xyzz_dbl(p1);
        }
        return xyzz_inf();
    }
    const bm_zk_fe256 pp = fq_sqr(dp);
    const bm_zk_fe256 ppp = fq_mul(dp, pp);
    const bm_zk_fe256 q = fq_mul(u1, pp);
    const bm_zk_fe256 x3 = fq_sub(fq_sub(fq_sqr(dr), ppp), fq_dbl(q));
    const bm_zk_fe256 y3 = fq_sub(fq_mul(dr, fq_sub(q, x3)), fq_mul(s1, ppp));
    g1_xyzz r = {x3, y3, fq_mul(fq_mul(p1.zz, p2.zz), pp),
                 fq_mul(fq_mul(p1.zzz, p2.zzz), ppp)};
    return r;
}

static bm_zk_g1_affine xyzz_to_std_affine(g1_xyzz p)
{
    if (fe_is_zero(&p.zz)) {
        bm_zk_g1_affine o = {kFeZero, kFeZero};
        return o;
    }
    // Single Fq inversion: t = (ZZ * ZZZ)^(-1) = Z^(-5).
    const bm_zk_fe256 t = fq_inv_mont_scalar(fq_mul(p.zz, p.zzz));
    const bm_zk_fe256 inv_zz = fq_mul(t, p.zzz);
    const bm_zk_fe256 inv_zzz = fq_mul(t, p.zz);
    bm_zk_g1_affine out = {fq_from_mont(fq_mul(p.x, inv_zz)),
                           fq_from_mont(fq_mul(p.y, inv_zzz))};
    return out;
}

void bm_zk_g1_generator(bm_zk_g1_affine *out)
{
    if (out != NULL) {
        out->x = kFeOne;
        out->y = (bm_zk_fe256){{2ull, 0ull, 0ull, 0ull}};
    }
}

int bm_zk_g1_is_infinity(const bm_zk_g1_affine *pt)
{
    return pt != NULL && g1_aff_is_inf(pt);
}

int bm_zk_g1_is_on_curve(const bm_zk_g1_affine *pt)
{
    if (pt == NULL) {
        return 0;
    }
    if (g1_aff_is_inf(pt)) {
        return 1;
    }
    if (!fe_lt(&pt->x, &kFqMod) || !fe_lt(&pt->y, &kFqMod)) {
        return 0;
    }
    const bm_zk_fe256 xm = fq_to_mont(pt->x);
    const bm_zk_fe256 ym = fq_to_mont(pt->y);
    const bm_zk_fe256 lhs = fq_sqr(ym);
    const bm_zk_fe256 three = fq_add(fq_dbl(kFqR), kFqR);
    const bm_zk_fe256 rhs = fq_add(fq_mul(fq_sqr(xm), xm), three);
    return fe_eq(&lhs, &rhs);
}

void bm_zk_g1_add(const bm_zk_g1_affine *p, const bm_zk_g1_affine *q,
                  bm_zk_g1_affine *out)
{
    if (p == NULL || q == NULL || out == NULL) {
        return;
    }
    if (g1_aff_is_inf(p)) {
        *out = *q;
        return;
    }
    if (g1_aff_is_inf(q)) {
        *out = *p;
        return;
    }
    g1_xyzz acc = {fq_to_mont(p->x), fq_to_mont(p->y), kFqR, kFqR};
    bm_zk_g1_affine qm = {fq_to_mont(q->x), fq_to_mont(q->y)};
    *out = xyzz_to_std_affine(xyzz_madd(acc, qm));
}

void bm_zk_g1_scalar_mul(const bm_zk_fe256 *scalar, const bm_zk_g1_affine *pt,
                         bm_zk_g1_affine *out)
{
    if (scalar == NULL || pt == NULL || out == NULL) {
        return;
    }
    if (g1_aff_is_inf(pt) || fe_is_zero(scalar)) {
        out->x = kFeZero;
        out->y = kFeZero;
        return;
    }
    const bm_zk_g1_affine pm = {fq_to_mont(pt->x), fq_to_mont(pt->y)};
    g1_xyzz acc = xyzz_inf();
    for (int wi = 3; wi >= 0; wi--) {
        const uint64_t w = scalar->limb[wi];
        for (int bi = 63; bi >= 0; bi--) {
            if (!xyzz_is_inf(&acc)) {
                acc = xyzz_dbl(acc);
            }
            if (((w >> bi) & 1ull) != 0ull) {
                acc = xyzz_madd(acc, pm);
            }
        }
    }
    *out = xyzz_to_std_affine(acc);
}

// Extracts c-bit unsigned window at bit offset bit_off from a 256-bit scalar.
static inline uint32_t scalar_bits(const bm_zk_fe256 *s, uint32_t bit_off,
                                   uint32_t c)
{
    if (bit_off >= 256u) {
        return 0u;
    }
    const uint32_t wi = bit_off >> 6;
    const uint32_t bi = bit_off & 63u;
    uint64_t v = s->limb[wi] >> bi;
    if (bi + c > 64u && wi + 1u < 4u) {
        v |= s->limb[wi + 1u] << (64u - bi);
    }
    return (uint32_t)(v & ((1ull << c) - 1ull));
}

// O(1)-average exact signed-window digit in [-(2^(c-1) - 1), 2^(c-1)] for
// window w of a canonical scalar s < r < 2^254.
static inline int32_t scalar_signed_digit(const bm_zk_fe256 *s, uint32_t w,
                                          uint32_t c)
{
    const uint32_t half = 1u << (c - 1u);
    uint32_t carry = 0u;
    for (int k = (int)w - 1; k >= 0; k--) {
        const uint32_t prev = scalar_bits(s, (uint32_t)k * c, c);
        if (prev > half) {
            carry = 1u;
            break;
        }
        if (prev < half) {
            carry = 0u;
            break;
        }
    }
    int32_t val = (int32_t)(scalar_bits(s, w * c, c) + carry);
    if (val > (int32_t)half) {
        val -= (int32_t)(1u << c);
    }
    return val;
}

typedef struct msm_pend_item {
    uint32_t b;
    bm_zk_g1_affine pt;
} msm_pend_item;

static void msm_flush_affine_batch(bm_zk_g1_affine *buckets, uint64_t *in_batch,
                                   const msm_pend_item *batch, uint32_t cnt)
{
    if (cnt == 0u) {
        return;
    }
    bm_zk_fe256 num[ZK_MSM_BATCH_CAP];
    bm_zk_fe256 den[ZK_MSM_BATCH_CAP];
    bm_zk_fe256 pref[ZK_MSM_BATCH_CAP];
    uint8_t kind[ZK_MSM_BATCH_CAP];

    bm_zk_fe256 acc = kFqR;
    for (uint32_t j = 0u; j < cnt; j++) {
        pref[j] = acc;
        const uint32_t b = batch[j].b;
        const bm_zk_g1_affine bp = buckets[b];
        const bm_zk_g1_affine ap = batch[j].pt;
        if (g1_aff_is_inf(&bp)) {
            buckets[b] = ap;
            den[j] = kFeZero;
            kind[j] = 0u;
            continue;
        }
        const bm_zk_fe256 dx = fq_sub(ap.x, bp.x);
        const bm_zk_fe256 dy = fq_sub(ap.y, bp.y);
        if (!fe_is_zero(&dx)) {
            num[j] = dy;
            den[j] = dx;
            kind[j] = 1u;
            acc = fq_mul(acc, dx);
        } else if (fe_is_zero(&dy)) {
            const bm_zk_fe256 xx = fq_sqr(bp.x);
            num[j] = fq_add(fq_dbl(xx), xx);
            den[j] = fq_dbl(bp.y);
            kind[j] = 2u;
            acc = fq_mul(acc, den[j]);
        } else {
            buckets[b].x = kFeZero;
            buckets[b].y = kFeZero;
            den[j] = kFeZero;
            kind[j] = 0u;
        }
    }
    bm_zk_fe256 inv = fq_inv_mont_scalar(acc);
    for (uint32_t j = cnt; j > 0u; j--) {
        const uint32_t i = j - 1u;
        const uint32_t b = batch[i].b;
        in_batch[b >> 6] &= ~(1ull << (b & 63u));
        if (kind[i] == 0u) {
            continue;
        }
        const bm_zk_fe256 inv_d = fq_mul(inv, pref[i]);
        inv = fq_mul(inv, den[i]);
        const bm_zk_fe256 lam = fq_mul(num[i], inv_d);
        const bm_zk_g1_affine bp = buckets[b];
        const bm_zk_fe256 x3 =
            fq_sub(fq_sub(fq_sqr(lam), bp.x), batch[i].pt.x);
        const bm_zk_fe256 y3 = fq_sub(fq_mul(lam, fq_sub(bp.x, x3)), bp.y);
        buckets[b].x = x3;
        buckets[b].y = y3;
    }
}

typedef struct msm_prep_ctx {
    const bm_zk_g1_affine *points;
    bm_zk_g1_affine *pts_m;
    uint64_t start;
    uint64_t count;
    uint32_t parts;
} msm_prep_ctx;

static void msm_prep_worker(void *vctx, uint32_t idx)
{
    const msm_prep_ctx *c = (const msm_prep_ctx *)vctx;
    const uint64_t lo = c->start + (c->count * (uint64_t)idx) / c->parts;
    const uint64_t hi = c->start + (c->count * (uint64_t)(idx + 1u)) / c->parts;
    for (uint64_t i = lo; i < hi; i++) {
        const bm_zk_g1_affine p = c->points[i];
        if (g1_aff_is_inf(&p)) {
            c->pts_m[i - c->start].x = kFeZero;
            c->pts_m[i - c->start].y = kFeZero;
        } else {
            c->pts_m[i - c->start].x = fq_to_mont(p.x);
            c->pts_m[i - c->start].y = fq_to_mont(p.y);
        }
    }
}

typedef struct msm_win_ctx {
    const bm_zk_fe256 *scalars;
    const bm_zk_g1_affine *pts_m;
    uint64_t start;
    uint64_t count;
    uint32_t c_bits;
    uint32_t n_wins;
    uint32_t n_buckets;
    bm_zk_g1_affine *buckets_pool; // parts * n_buckets
    uint64_t *bitset_pool;         // parts * ((n_buckets + 63) / 64)
    size_t bitset_words;
    g1_xyzz *win_sums; // n_wins
    _Atomic uint32_t next_win;
} msm_win_ctx;

static void msm_win_worker(void *vctx, uint32_t idx)
{
    msm_win_ctx *ctx = (msm_win_ctx *)vctx;
    bm_zk_g1_affine *buckets =
        ctx->buckets_pool + (size_t)idx * (size_t)ctx->n_buckets;
    uint64_t *in_batch = ctx->bitset_pool + (size_t)idx * ctx->bitset_words;
    msm_pend_item batch[ZK_MSM_BATCH_CAP];
    msm_pend_item defer[ZK_MSM_DEFER_CAP];
    const uint32_t c_bits = ctx->c_bits;
    const uint32_t n_buckets = ctx->n_buckets;

    for (;;) {
        const uint32_t w = atomic_fetch_add_explicit(&ctx->next_win, 1u,
                                                     memory_order_relaxed);
        if (w >= ctx->n_wins) {
            break;
        }
        // When a window has <= 256 possible buckets (e.g. a narrow top window
        // where 254 - w*c <= 8, or small c <= 9), accumulate directly into
        // L1-resident XYZZ buckets to avoid small-batch inversion collisions.
        if (n_buckets <= 256u || (uint64_t)w * (uint64_t)c_bits >= 246ull) {
            uint32_t active_bkt = n_buckets;
            if (n_buckets > 256u) {
                const uint32_t bit_lo = w * c_bits;
                active_bkt =
                    (bit_lo >= 254u) ? 1u : (1u << (254u - bit_lo));
                if (active_bkt > n_buckets) {
                    active_bkt = n_buckets;
                }
            }
            g1_xyzz small_bkts[256];
            memset(small_bkts, 0, (size_t)active_bkt * sizeof(g1_xyzz));
            for (uint64_t i = 0ull; i < ctx->count; i++) {
                const bm_zk_g1_affine pm = ctx->pts_m[i];
                if (g1_aff_is_inf(&pm)) {
                    continue;
                }
                const int32_t d = scalar_signed_digit(
                    &ctx->scalars[ctx->start + i], w, c_bits);
                if (d == 0) {
                    continue;
                }
                const uint32_t b = (uint32_t)(d > 0 ? d : -d) - 1u;
                bm_zk_g1_affine pt = pm;
                if (d < 0) {
                    pt.y = fq_neg(pt.y);
                }
                small_bkts[b] = xyzz_madd(small_bkts[b], pt);
            }
            g1_xyzz running = xyzz_inf();
            g1_xyzz wsum = xyzz_inf();
            for (uint32_t b = active_bkt; b > 0u; b--) {
                if (!xyzz_is_inf(&small_bkts[b - 1u])) {
                    running = xyzz_add(running, small_bkts[b - 1u]);
                }
                if (!xyzz_is_inf(&running)) {
                    wsum = xyzz_add(wsum, running);
                }
            }
            ctx->win_sums[w] = wsum;
            continue;
        }
        memset(buckets, 0, (size_t)n_buckets * sizeof(bm_zk_g1_affine));
        memset(in_batch, 0, ctx->bitset_words * sizeof(uint64_t));
        uint32_t bcnt = 0u;
        uint32_t dcnt = 0u;

        for (uint64_t i = 0ull; i < ctx->count; i++) {
            const bm_zk_g1_affine pm = ctx->pts_m[i];
            if (g1_aff_is_inf(&pm)) {
                continue;
            }
            const int32_t d =
                scalar_signed_digit(&ctx->scalars[ctx->start + i], w, c_bits);
            if (d == 0) {
                continue;
            }
            const uint32_t b = (uint32_t)(d > 0 ? d : -d) - 1u;
            bm_zk_g1_affine pt = pm;
            if (d < 0) {
                pt.y = fq_neg(pt.y);
            }
            const uint64_t mask = 1ull << (b & 63u);
            if ((in_batch[b >> 6] & mask) == 0ull) {
                if (g1_aff_is_inf(&buckets[b])) {
                    buckets[b] = pt;
                    continue;
                }
                in_batch[b >> 6] |= mask;
                batch[bcnt].b = b;
                batch[bcnt].pt = pt;
                bcnt++;
                if (bcnt == ZK_MSM_BATCH_CAP) {
                    msm_flush_affine_batch(buckets, in_batch, batch, bcnt);
                    bcnt = 0u;
                    // Drain deferred collisions into the fresh batch.
                    uint32_t rem = 0u;
                    for (uint32_t k = 0u; k < dcnt; k++) {
                        const uint32_t db = defer[k].b;
                        const uint64_t dm = 1ull << (db & 63u);
                        if ((in_batch[db >> 6] & dm) == 0ull) {
                            if (g1_aff_is_inf(&buckets[db])) {
                                buckets[db] = defer[k].pt;
                            } else {
                                in_batch[db >> 6] |= dm;
                                batch[bcnt++] = defer[k];
                            }
                        } else {
                            defer[rem++] = defer[k];
                        }
                    }
                    dcnt = rem;
                }
            } else {
                defer[dcnt].b = b;
                defer[dcnt].pt = pt;
                dcnt++;
                if (dcnt == ZK_MSM_DEFER_CAP) {
                    msm_flush_affine_batch(buckets, in_batch, batch, bcnt);
                    bcnt = 0u;
                    while (dcnt > 0u) {
                        uint32_t rem = 0u;
                        for (uint32_t k = 0u; k < dcnt; k++) {
                            const uint32_t db = defer[k].b;
                            const uint64_t dm = 1ull << (db & 63u);
                            if ((in_batch[db >> 6] & dm) == 0ull &&
                                bcnt < ZK_MSM_BATCH_CAP) {
                                if (g1_aff_is_inf(&buckets[db])) {
                                    buckets[db] = defer[k].pt;
                                } else {
                                    in_batch[db >> 6] |= dm;
                                    batch[bcnt++] = defer[k];
                                }
                            } else {
                                defer[rem++] = defer[k];
                            }
                        }
                        dcnt = rem;
                        if (dcnt > 0u) {
                            msm_flush_affine_batch(buckets, in_batch, batch,
                                                   bcnt);
                            bcnt = 0u;
                        }
                    }
                }
            }
        }
        // Final drain of batch + deferred queue.
        if (bcnt > 0u) {
            msm_flush_affine_batch(buckets, in_batch, batch, bcnt);
            bcnt = 0u;
        }
        while (dcnt > 0u) {
            uint32_t rem = 0u;
            for (uint32_t k = 0u; k < dcnt; k++) {
                const uint32_t db = defer[k].b;
                const uint64_t dm = 1ull << (db & 63u);
                if ((in_batch[db >> 6] & dm) == 0ull &&
                    bcnt < ZK_MSM_BATCH_CAP) {
                    if (g1_aff_is_inf(&buckets[db])) {
                        buckets[db] = defer[k].pt;
                    } else {
                        in_batch[db >> 6] |= dm;
                        batch[bcnt++] = defer[k];
                    }
                } else {
                    defer[rem++] = defer[k];
                }
            }
            dcnt = rem;
            if (bcnt > 0u) {
                msm_flush_affine_batch(buckets, in_batch, batch, bcnt);
                bcnt = 0u;
            }
        }

        // O(2^(c-1)) running-sum reduction from top bucket down to bucket 0.
        g1_xyzz running = xyzz_inf();
        g1_xyzz wsum = xyzz_inf();
        for (uint32_t b = n_buckets; b > 0u; b--) {
            const bm_zk_g1_affine bp = buckets[b - 1u];
            if (!g1_aff_is_inf(&bp)) {
                running = xyzz_madd(running, bp);
            }
            if (!xyzz_is_inf(&running)) {
                wsum = xyzz_add(wsum, running);
            }
        }
        ctx->win_sums[w] = wsum;
    }
}

static uint32_t choose_cpu_msm_c(uint64_t n)
{
    if (n <= 256ull) return 7u;
    if (n <= 1024ull) return 9u;
    if (n <= 4096ull) return 11u;
    if (n <= 16384ull) return 13u;
    if (n <= 65536ull) return 14u;
    if (n <= 262144ull) return 15u;
    return 16u;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_zk_bn254_msm_slice(const bm_zk_fe256 *scalars,
                          const bm_zk_g1_affine *points, uint64_t start,
                          uint64_t end, bm_zk_g1_affine *out, uint32_t threads)
{
    if (end <= start) {
        out->x = kFeZero;
        out->y = kFeZero;
        return BM_OK;
    }
    const uint64_t count = end - start;
    if (count <= 32ull) {
        g1_xyzz acc = xyzz_inf();
        for (uint64_t i = start; i < end; i++) {
            bm_zk_g1_affine term;
            bm_zk_g1_scalar_mul(&scalars[i], &points[i], &term);
            if (!g1_aff_is_inf(&term)) {
                bm_zk_g1_affine tm = {fq_to_mont(term.x), fq_to_mont(term.y)};
                acc = xyzz_madd(acc, tm);
            }
        }
        *out = xyzz_to_std_affine(acc);
        return BM_OK;
    }

    const uint32_t c_bits = choose_cpu_msm_c(count);
    const uint32_t n_wins = (254u + c_bits) / c_bits;
    const uint32_t n_buckets = 1u << (c_bits - 1u);
    const uint32_t nt = zk_resolve_threads(threads);
    const uint32_t parts = (nt < n_wins) ? nt : n_wins;

    const size_t pts_bytes = (size_t)count * sizeof(bm_zk_g1_affine);
    const size_t bkt_bytes =
        (size_t)parts * (size_t)n_buckets * sizeof(bm_zk_g1_affine);
    const size_t bs_words = ((size_t)n_buckets + 63u) >> 6;
    const size_t bs_bytes = (size_t)parts * bs_words * sizeof(uint64_t);
    const size_t ws_bytes = (size_t)n_wins * sizeof(g1_xyzz);

    const size_t off_bkt = (pts_bytes + 127u) & ~(size_t)127u;
    const size_t off_bs = (off_bkt + bkt_bytes + 127u) & ~(size_t)127u;
    const size_t off_ws = (off_bs + bs_bytes + 127u) & ~(size_t)127u;
    const size_t total_bytes = off_ws + ws_bytes;

    size_t cap = 0u;
    uint8_t *mem = (uint8_t *)zk_scratch_acquire(total_bytes, &cap);
    if (mem == NULL) {
        return BM_ERR_MEMORY;
    }
    bm_zk_g1_affine *pts_m = (bm_zk_g1_affine *)mem;
    bm_zk_g1_affine *bkt_pool = (bm_zk_g1_affine *)(mem + off_bkt);
    uint64_t *bs_pool = (uint64_t *)(mem + off_bs);
    g1_xyzz *win_sums = (g1_xyzz *)(mem + off_ws);

    msm_prep_ctx prep = {points, pts_m, start, count, parts};
    if (parts <= 1u || count < 512ull) {
        prep.parts = 1u;
        msm_prep_worker(&prep, 0u);
    } else {
        bm_sme_pool_run(msm_prep_worker, &prep, parts);
    }

    msm_win_ctx wctx;
    wctx.scalars = scalars;
    wctx.pts_m = pts_m;
    wctx.start = start;
    wctx.count = count;
    wctx.c_bits = c_bits;
    wctx.n_wins = n_wins;
    wctx.n_buckets = n_buckets;
    wctx.buckets_pool = bkt_pool;
    wctx.bitset_pool = bs_pool;
    wctx.bitset_words = bs_words;
    wctx.win_sums = win_sums;
    atomic_init(&wctx.next_win, 0u);

    if (parts <= 1u) {
        msm_win_worker(&wctx, 0u);
    } else {
        bm_sme_pool_run(msm_win_worker, &wctx, parts);
    }

    // Horner fold windows from MSB down to window 0.
    g1_xyzz total = win_sums[n_wins - 1u];
    for (int w = (int)n_wins - 2; w >= 0; w--) {
        for (uint32_t k = 0u; k < c_bits; k++) {
            total = xyzz_dbl(total);
        }
        total = xyzz_add(total, win_sums[w]);
    }
    *out = xyzz_to_std_affine(total);
    zk_scratch_release(mem, cap);
    return BM_OK;
}

bm_status bm_cpu_zk_bn254_msm(const bm_zk_fe256 *scalars,
                              const bm_zk_g1_affine *points, uint64_t n,
                              bm_zk_g1_affine *out, const bm_zk_params *params)
{
    bm_status st = bm_zk_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    if (n == 0ull) {
        out->x = kFeZero;
        out->y = kFeZero;
        return BM_OK;
    }
    if (scalars == NULL || points == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t sb = 0ull, pb = 0ull;
    if (zk_mul_u64_ovf(n, sizeof(bm_zk_fe256), &sb) ||
        zk_mul_u64_ovf(n, sizeof(bm_zk_g1_affine), &pb)) {
        return BM_ERR_RANGE;
    }
    if (zk_ranges_overlap(scalars, (size_t)sb, out, sizeof(bm_zk_g1_affine)) ||
        zk_ranges_overlap(points, (size_t)pb, out, sizeof(bm_zk_g1_affine))) {
        return BM_ERR_ARG;
    }
    return bm_cpu_zk_bn254_msm_slice(scalars, points, 0ull, n, out,
                                     params != NULL ? params->threads : 0u);
}

// ---------------------------------------------------------------------------
// 4. Exact BN254 Fr Poseidon2 (t = 3, d = 5, 8 ext + 56 int) & Merkle Tree
// ---------------------------------------------------------------------------

static pthread_once_t g_p2_once = PTHREAD_ONCE_INIT;
static bm_zk_fe256 g_p2_ext_mont[BM_ZK_POSEIDON2_EXT_STEPS]
                                [BM_ZK_POSEIDON2_WIDTH];
static bm_zk_fe256 g_p2_int_mont[BM_ZK_POSEIDON2_INT_STEPS];

static uint8_t grain_step(uint8_t state[80])
{
    const uint8_t b = (uint8_t)(state[62] ^ state[51] ^ state[38] ^ state[23] ^
                                state[13] ^ state[0]);
    memmove(state, state + 1, 79u);
    state[79] = b;
    return b;
}

static uint8_t grain_next_bit(uint8_t state[80])
{
    for (;;) {
        const uint8_t b1 = grain_step(state);
        const uint8_t b2 = grain_step(state);
        if (b1 == 1u) {
            return b2;
        }
    }
}

static bm_zk_fe256 grain_next_fr(uint8_t state[80])
{
    for (;;) {
        bm_zk_fe256 v = kFeZero;
        for (int bit = 253; bit >= 0; bit--) {
            const uint8_t b = grain_next_bit(state);
            if (b != 0u) {
                v.limb[bit >> 6] |= (1ull << (bit & 63));
            }
        }
        if (fe_lt(&v, &kFrMod)) {
            return v;
        }
    }
}

static void p2_init_constants(void)
{
    uint8_t st[80];
    memset(st, 0, sizeof st);
    // Standard 80-bit Grain LFSR initialization:
    // field = 1 (prime), sbox = 0 (x^5), bits = 254, t = 3, ext = 8, int = 56.
    st[0] = 0u; st[1] = 1u;
    const uint32_t field_bits = 254u;
    const uint32_t width = BM_ZK_POSEIDON2_WIDTH;
    const uint32_t n_ext = BM_ZK_POSEIDON2_EXT_STEPS;
    const uint32_t n_int = BM_ZK_POSEIDON2_INT_STEPS;
    for (int i = 0; i < 12; i++) st[6 + i] = (uint8_t)((field_bits >> (11 - i)) & 1u);
    for (int i = 0; i < 12; i++) st[18 + i] = (uint8_t)((width >> (11 - i)) & 1u);
    for (int i = 0; i < 10; i++) st[30 + i] = (uint8_t)((n_ext >> (9 - i)) & 1u);
    for (int i = 0; i < 10; i++) st[40 + i] = (uint8_t)((n_int >> (9 - i)) & 1u);
    for (int i = 50; i < 80; i++) st[i] = 1u;
    for (int i = 0; i < 160; i++) {
        (void)grain_step(st);
    }
    for (uint32_t s = 0u; s < BM_ZK_POSEIDON2_EXT_STEPS; s++) {
        for (uint32_t j = 0u; j < BM_ZK_POSEIDON2_WIDTH; j++) {
            g_p2_ext_mont[s][j] = fr_to_mont(grain_next_fr(st));
        }
    }
    for (uint32_t s = 0u; s < BM_ZK_POSEIDON2_INT_STEPS; s++) {
        g_p2_int_mont[s] = fr_to_mont(grain_next_fr(st));
    }
}

static inline void p2_ensure_init(void)
{
    pthread_once(&g_p2_once, p2_init_constants);
}

__attribute__((visibility("hidden"))) void
bm_cpu_zk_poseidon2_get_constants(
    bm_zk_fe256 ext_mont[BM_ZK_POSEIDON2_EXT_STEPS][BM_ZK_POSEIDON2_WIDTH],
    bm_zk_fe256 int_mont[BM_ZK_POSEIDON2_INT_STEPS])
{
    p2_ensure_init();
    if (ext_mont != NULL) {
        memcpy(ext_mont, g_p2_ext_mont, sizeof g_p2_ext_mont);
    }
    if (int_mont != NULL) {
        memcpy(int_mont, g_p2_int_mont, sizeof g_p2_int_mont);
    }
}

static inline bm_zk_fe256 fr_sbox5(bm_zk_fe256 x)
{
    const bm_zk_fe256 x2 = fr_sqr(x);
    const bm_zk_fe256 x4 = fr_sqr(x2);
    return fr_mul(x4, x);
}

// In-place Poseidon2 t=3 permutation on Montgomery-form Fr state.
static inline void p2_perm_mont(bm_zk_fe256 *s0p, bm_zk_fe256 *s1p,
                                bm_zk_fe256 *s2p)
{
    bm_zk_fe256 s0 = *s0p, s1 = *s1p, s2 = *s2p;

    // Initial external linear layer M_E = J_3 + I.
    {
        const bm_zk_fe256 sum = fr_add(fr_add(s0, s1), s2);
        s0 = fr_add(s0, sum);
        s1 = fr_add(s1, sum);
        s2 = fr_add(s2, sum);
    }
    // First 4 external steps.
    for (uint32_t k = 0u; k < 4u; k++) {
        s0 = fr_sbox5(fr_add(s0, g_p2_ext_mont[k][0]));
        s1 = fr_sbox5(fr_add(s1, g_p2_ext_mont[k][1]));
        s2 = fr_sbox5(fr_add(s2, g_p2_ext_mont[k][2]));
        const bm_zk_fe256 sum = fr_add(fr_add(s0, s1), s2);
        s0 = fr_add(s0, sum);
        s1 = fr_add(s1, sum);
        s2 = fr_add(s2, sum);
    }
    // 56 internal steps (partial S-box on element 0, M_I = J_3 + diag(1,1,2)).
    for (uint32_t k = 0u; k < BM_ZK_POSEIDON2_INT_STEPS; k++) {
        s0 = fr_sbox5(fr_add(s0, g_p2_int_mont[k]));
        const bm_zk_fe256 sum = fr_add(fr_add(s0, s1), s2);
        s0 = fr_add(s0, sum);
        s1 = fr_add(s1, sum);
        s2 = fr_add(fr_add(s2, s2), sum);
    }
    // Final 4 external steps.
    for (uint32_t k = 4u; k < 8u; k++) {
        s0 = fr_sbox5(fr_add(s0, g_p2_ext_mont[k][0]));
        s1 = fr_sbox5(fr_add(s1, g_p2_ext_mont[k][1]));
        s2 = fr_sbox5(fr_add(s2, g_p2_ext_mont[k][2]));
        const bm_zk_fe256 sum = fr_add(fr_add(s0, s1), s2);
        s0 = fr_add(s0, sum);
        s1 = fr_add(s1, sum);
        s2 = fr_add(s2, sum);
    }
    *s0p = s0; *s1p = s1; *s2p = s2;
}

static inline bm_zk_fe256 p2_hash2_mont(bm_zk_fe256 lm, bm_zk_fe256 rm)
{
    bm_zk_fe256 s0 = lm, s1 = rm, s2 = kFeZero;
    p2_perm_mont(&s0, &s1, &s2);
    return s0;
}

void bm_zk_poseidon2_perm(bm_zk_fe256 state[BM_ZK_POSEIDON2_WIDTH])
{
    if (state == NULL) {
        return;
    }
    p2_ensure_init();
    bm_zk_fe256 s0 = fr_to_mont(state[0]);
    bm_zk_fe256 s1 = fr_to_mont(state[1]);
    bm_zk_fe256 s2 = fr_to_mont(state[2]);
    p2_perm_mont(&s0, &s1, &s2);
    state[0] = fr_from_mont(s0);
    state[1] = fr_from_mont(s1);
    state[2] = fr_from_mont(s2);
}

void bm_zk_poseidon2_hash2(const bm_zk_fe256 *left, const bm_zk_fe256 *right,
                           bm_zk_fe256 *out)
{
    if (left == NULL || right == NULL || out == NULL) {
        return;
    }
    p2_ensure_init();
    *out = fr_from_mont(p2_hash2_mont(fr_to_mont(*left), fr_to_mont(*right)));
}

typedef struct p2_batch_ctx {
    const bm_zk_fe256 *left;
    const bm_zk_fe256 *right;
    bm_zk_fe256 *out;
    uint64_t start;
    uint64_t count;
    uint32_t parts;
} p2_batch_ctx;

static void p2_batch_worker(void *vctx, uint32_t idx)
{
    const p2_batch_ctx *c = (const p2_batch_ctx *)vctx;
    const uint64_t lo = c->start + (c->count * (uint64_t)idx) / c->parts;
    const uint64_t hi = c->start + (c->count * (uint64_t)(idx + 1u)) / c->parts;
    for (uint64_t i = lo; i < hi; i++) {
        c->out[i] = fr_from_mont(
            p2_hash2_mont(fr_to_mont(c->left[i]), fr_to_mont(c->right[i])));
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_zk_poseidon2_batch_slice(const bm_zk_fe256 *left,
                                const bm_zk_fe256 *right, bm_zk_fe256 *out,
                                uint64_t start, uint64_t end, uint32_t threads)
{
    if (end <= start) {
        return;
    }
    p2_ensure_init();
    const uint64_t count = end - start;
    const uint32_t nt = zk_resolve_threads(threads);
    if (nt <= 1u || count < ZK_P2_BATCH_PAR_MIN) {
        for (uint64_t i = start; i < end; i++) {
            out[i] = fr_from_mont(
                p2_hash2_mont(fr_to_mont(left[i]), fr_to_mont(right[i])));
        }
        return;
    }
    p2_batch_ctx ctx = {left, right, out, start, count, nt};
    bm_sme_pool_run(p2_batch_worker, &ctx, nt);
}

bm_status bm_cpu_zk_poseidon2_batch(const bm_zk_fe256 *left,
                                    const bm_zk_fe256 *right, bm_zk_fe256 *out,
                                    uint64_t batch, const bm_zk_params *params)
{
    bm_status st = bm_zk_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    if (left == NULL || right == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t bytes = 0ull;
    if (zk_mul_u64_ovf(batch, sizeof(bm_zk_fe256), &bytes)) {
        return BM_ERR_RANGE;
    }
    if (zk_bad_partial_overlap(left, (size_t)bytes, out, (size_t)bytes) ||
        zk_bad_partial_overlap(right, (size_t)bytes, out, (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    bm_cpu_zk_poseidon2_batch_slice(left, right, out, 0ull, batch,
                                    params != NULL ? params->threads : 0u);
    return BM_OK;
}

// Subtree-parallel binary Poseidon2 Merkle tree (0-based heap layout).
typedef struct p2_merkle_sub_ctx {
    const bm_zk_fe256 *leaves;
    uint64_t total_leaves;
    uint64_t sub_sz;
    uint64_t start_sub;
    uint64_t count_sub;
    bm_zk_fe256 *sub_roots; // standard Fr when nodes_out == NULL
    bm_zk_fe256 *nodes_out; // standard Fr heap when != NULL
    uint32_t parts;
} p2_merkle_sub_ctx;

static void p2_merkle_sub_worker(void *vctx, uint32_t idx)
{
    const p2_merkle_sub_ctx *c = (const p2_merkle_sub_ctx *)vctx;
    const uint64_t lo =
        c->start_sub + (c->count_sub * (uint64_t)idx) / c->parts;
    const uint64_t hi =
        c->start_sub + (c->count_sub * (uint64_t)(idx + 1u)) / c->parts;
    const uint64_t sub_sz = c->sub_sz; // <= 256
    const uint64_t n_sub = c->total_leaves / sub_sz;
    bm_zk_fe256 buf[256];

    for (uint64_t s = lo; s < hi; s++) {
        const uint64_t leaf_base = s * sub_sz;
        for (uint64_t j = 0ull; j < sub_sz; j++) {
            const bm_zk_fe256 lf = c->leaves[leaf_base + j];
            if (c->nodes_out != NULL) {
                c->nodes_out[(c->total_leaves - 1ull) + leaf_base + j] = lf;
            }
            buf[j] = fr_to_mont(lf);
        }
        uint64_t width = sub_sz;
        uint64_t lvl_total = c->total_leaves;
        while (width > 1ull) {
            width >>= 1;
            lvl_total >>= 1;
            const uint64_t lvl_off = (lvl_total - 1ull) + s * width;
            for (uint64_t j = 0ull; j < width; j++) {
                buf[j] = p2_hash2_mont(buf[2ull * j], buf[2ull * j + 1ull]);
                if (c->nodes_out != NULL) {
                    c->nodes_out[lvl_off + j] = fr_from_mont(buf[j]);
                }
            }
        }
        if (c->sub_roots != NULL) {
            c->sub_roots[s] = fr_from_mont(buf[0]);
        }
        (void)n_sub;
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_zk_poseidon2_merkle_subtrees_slice(
    const bm_zk_fe256 *leaves, uint64_t total_leaves, uint64_t sub_sz,
    uint64_t start_sub, uint64_t end_sub, bm_zk_fe256 *sub_roots,
    bm_zk_fe256 *nodes_out, uint32_t threads)
{
    if (end_sub <= start_sub) {
        return;
    }
    p2_ensure_init();
    const uint64_t cnt = end_sub - start_sub;
    const uint32_t nt = zk_resolve_threads(threads);
    const uint32_t parts = (nt < cnt) ? nt : (uint32_t)cnt;
    p2_merkle_sub_ctx ctx = {leaves,    total_leaves, sub_sz, start_sub,
                             cnt,       sub_roots,    nodes_out, parts};
    if (parts <= 1u || (cnt * sub_sz) < ZK_P2_MERKLE_PAR_MIN) {
        ctx.parts = 1u;
        p2_merkle_sub_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(p2_merkle_sub_worker, &ctx, parts);
    }
}

typedef struct p2_merkle_lvl_ctx {
    const bm_zk_fe256 *src;
    bm_zk_fe256 *dst;
    uint64_t parents;
    uint32_t parts;
} p2_merkle_lvl_ctx;

static void p2_merkle_lvl_worker(void *vctx, uint32_t idx)
{
    const p2_merkle_lvl_ctx *c = (const p2_merkle_lvl_ctx *)vctx;
    const uint64_t lo = (c->parents * (uint64_t)idx) / c->parts;
    const uint64_t hi = (c->parents * (uint64_t)(idx + 1u)) / c->parts;
    for (uint64_t i = lo; i < hi; i++) {
        c->dst[i] = fr_from_mont(
            p2_hash2_mont(fr_to_mont(c->src[2ull * i]),
                          fr_to_mont(c->src[2ull * i + 1ull])));
    }
}

typedef struct p2_merkle_flat_ctx {
    bm_zk_fe256 *nodes;
    uint64_t chunk_sz;
    uint32_t n_chunks;
    bm_zk_fe256 *chunk_roots;
} p2_merkle_flat_ctx;

static void p2_merkle_flat_worker(void *vctx, uint32_t idx)
{
    const p2_merkle_flat_ctx *c = (const p2_merkle_flat_ctx *)vctx;
    bm_zk_fe256 *base = c->nodes + (uint64_t)idx * c->chunk_sz;
    const uint64_t half0 = c->chunk_sz >> 1;
    for (uint64_t i = 0ull; i < half0; i++) {
        base[i] = p2_hash2_mont(fr_to_mont(base[2ull * i]),
                                fr_to_mont(base[2ull * i + 1ull]));
    }
    uint64_t cur = half0;
    while (cur > 1ull) {
        const uint64_t h = cur >> 1;
        for (uint64_t i = 0ull; i < h; i++) {
            base[i] = p2_hash2_mont(base[2ull * i], base[2ull * i + 1ull]);
        }
        cur = h;
    }
    c->chunk_roots[idx] = fr_from_mont(base[0]);
}

__attribute__((visibility("hidden"))) void
bm_cpu_zk_poseidon2_merkle_reduce_top(bm_zk_fe256 *nodes, uint64_t level_n,
                                      bm_zk_fe256 *root_out, int is_heap_nodes,
                                      uint32_t threads)
{
    p2_ensure_init();
    const uint32_t nt = zk_resolve_threads(threads);
    if (!is_heap_nodes && nt > 1u && level_n >= 128ull) {
        const uint32_t n_chunks = (level_n >= 512ull) ? 64u : 16u;
        bm_zk_fe256 chunk_roots[64];
        p2_merkle_flat_ctx fctx = {nodes, level_n / (uint64_t)n_chunks,
                                   n_chunks, chunk_roots};
        bm_sme_pool_run(p2_merkle_flat_worker, &fctx, n_chunks);
        uint64_t cur = (uint64_t)n_chunks;
        while (cur > 1ull) {
            const uint64_t parents = cur >> 1;
            for (uint64_t i = 0ull; i < parents; i++) {
                chunk_roots[i] = fr_from_mont(
                    p2_hash2_mont(fr_to_mont(chunk_roots[2ull * i]),
                                  fr_to_mont(chunk_roots[2ull * i + 1ull])));
            }
            cur = parents;
        }
        *root_out = chunk_roots[0];
        return;
    }
    uint64_t cur = level_n;
    while (cur > 1ull) {
        const uint64_t parents = cur >> 1;
        const bm_zk_fe256 *src = is_heap_nodes ? (nodes + (cur - 1ull)) : nodes;
        bm_zk_fe256 *dst = is_heap_nodes ? (nodes + (parents - 1ull)) : nodes;
        if (nt > 1u && parents >= 32ull && is_heap_nodes) {
            const uint32_t parts = (nt < parents) ? nt : (uint32_t)parents;
            p2_merkle_lvl_ctx lctx = {src, dst, parents, parts};
            bm_sme_pool_run(p2_merkle_lvl_worker, &lctx, parts);
        } else {
            for (uint64_t i = 0ull; i < parents; i++) {
                dst[i] = fr_from_mont(
                    p2_hash2_mont(fr_to_mont(src[2ull * i]),
                                  fr_to_mont(src[2ull * i + 1ull])));
            }
        }
        cur = parents;
    }
    *root_out = nodes[0];
}

bm_status bm_cpu_zk_poseidon2_merkle(const bm_zk_fe256 *leaves,
                                     uint64_t n_leaves, bm_zk_fe256 *root_out,
                                     bm_zk_fe256 *nodes_out,
                                     const bm_zk_params *params)
{
    bm_status st = bm_zk_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    const uint64_t n_nodes = bm_zk_merkle_node_count(n_leaves);
    if (n_nodes == 0ull) {
        return BM_ERR_RANGE;
    }
    if (leaves == NULL || root_out == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t in_bytes = 0ull, node_bytes = 0ull;
    if (zk_mul_u64_ovf(n_leaves, sizeof(bm_zk_fe256), &in_bytes) ||
        zk_mul_u64_ovf(n_nodes, sizeof(bm_zk_fe256), &node_bytes)) {
        return BM_ERR_RANGE;
    }
    if (zk_ranges_overlap(leaves, (size_t)in_bytes, root_out,
                          sizeof(bm_zk_fe256)) ||
        (nodes_out != NULL &&
         (zk_ranges_overlap(leaves, (size_t)in_bytes, nodes_out,
                            (size_t)node_bytes) ||
          zk_ranges_overlap(nodes_out, (size_t)node_bytes, root_out,
                            sizeof(bm_zk_fe256))))) {
        return BM_ERR_ARG;
    }
    p2_ensure_init();
    if (n_leaves == 1ull) {
        *root_out = leaves[0];
        if (nodes_out != NULL) {
            nodes_out[0] = leaves[0];
        }
        return BM_OK;
    }
    const uint32_t nt =
        zk_resolve_threads(params != NULL ? params->threads : 0u);
    uint64_t sub_sz = (n_leaves >= 128ull) ? 128ull : n_leaves;
    while (sub_sz > 2ull && (n_leaves / sub_sz) < (uint64_t)nt * 4ull) {
        sub_sz >>= 1;
    }
    const uint64_t n_sub = n_leaves / sub_sz;
    if (nodes_out != NULL) {
        bm_cpu_zk_poseidon2_merkle_subtrees_slice(
            leaves, n_leaves, sub_sz, 0ull, n_sub, NULL, nodes_out, nt);
        bm_cpu_zk_poseidon2_merkle_reduce_top(nodes_out, n_sub, root_out, 1,
                                              nt);
        return BM_OK;
    }
    size_t cap = 0u;
    bm_zk_fe256 *sub_roots = (bm_zk_fe256 *)zk_scratch_acquire(
        (size_t)n_sub * sizeof(bm_zk_fe256), &cap);
    if (sub_roots == NULL) {
        return BM_ERR_MEMORY;
    }
    bm_cpu_zk_poseidon2_merkle_subtrees_slice(
        leaves, n_leaves, sub_sz, 0ull, n_sub, sub_roots, NULL, nt);
    bm_cpu_zk_poseidon2_merkle_reduce_top(sub_roots, n_sub, root_out, 0, nt);
    zk_scratch_release(sub_roots, cap);
    return BM_OK;
}
