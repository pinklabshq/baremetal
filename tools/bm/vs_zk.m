// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/status.h>
#include <baremetal/timing.h>
#include <baremetal/zk.h>

#define ZKVS_CPU_THREADS 10u
#define ZKVS_TRIAL_SAMPLES 5
#define ZKVS_TRIAL_WARM_NS 12000000ull
#define ZKVS_MAX_CANDS 4

typedef enum zkvs_kind {
    ZKVS_HETERO_FR_MUL = 0,
    ZKVS_HETERO_FR_INV = 1,
    ZKVS_HETERO_NTT = 2,
    ZKVS_GPU_MSM = 3,
    ZKVS_HETERO_MSM = 4,
    ZKVS_HETERO_MERKLE = 5,
} zkvs_kind;

typedef enum zkvs_cand_id {
    ZK_GCD_FR_MUL_10C = 0,
    ZK_CPU_FR_MUL_1T = 1,
    ZK_GCD_FR_INV_10C = 2,
    ZK_CPU_FR_INV_1T = 3,
    ZK_GCD_NTT_10C = 4,
    ZK_CPU_NTT_1T = 5,
    ZK_GCD_PIPP_10C = 6,
    ZK_CPU_PIPP_1T = 7,
    ZK_GCD_MERKLE_10C = 8,
    ZK_CPU_MERKLE_1T = 9,
} zkvs_cand_id;

static id<MTLDevice> g_zkvs_dev;
static id<MTLCommandQueue> g_zkvs_q;

static bm_status zkvs_open_metal(char *message, size_t message_size)
{
    if (g_zkvs_dev != nil) {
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
    g_zkvs_dev = dev;
    g_zkvs_q = q;
    return BM_OK;
}

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a;
    const double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static inline int zkvs_mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

// ---------------------------------------------------------------------------
// Portable C 256-Bit BN254 Fr & Fq Reference Arithmetic (Zero Malloc!)
// ---------------------------------------------------------------------------

static const bm_zk_fe256 kRefFrP = {
    {0x43e1f593f0000001ull, 0x2833e84879b97091ull, 0xb85045b68181585dull,
     0x30644e72e131a029ull}};
static const uint64_t kRefFrInv = 0xc2e1f593efffffffull;
static const bm_zk_fe256 kRefFrR = {
    {0xac96341c4ffffffbull, 0x36fc76959f60cd29ull, 0x666ea36f7879462eull,
     0x0e0a77c19a07df2full}};
static const bm_zk_fe256 kRefFrR2 = {
    {0x1bb8e645ae216da7ull, 0x53fe3ab1e35c59e3ull, 0x8c49833d53bb8085ull,
     0x0216d0b17f4e44a5ull}};
static const bm_zk_fe256 kRefFrPMinus2 = {
    {0x43e1f593efffffffull, 0x2833e84879b97091ull, 0xb85045b68181585dull,
     0x30644e72e131a029ull}};

static const bm_zk_fe256 kRefFqP = {
    {0x3c208c16d87cfd47ull, 0x97816a916871ca8dull, 0xb85045b68181585dull,
     0x30644e72e131a029ull}};
static const uint64_t kRefFqInv = 0x87d20782e4866389ull;
static const bm_zk_fe256 kRefFqR = {
    {0xd35d438dc58f0d9dull, 0x0a78eb28f5c70b3dull, 0x666ea36f7879462cull,
     0x0e0a77c19a07df2full}};
static const bm_zk_fe256 kRefFqR2 = {
    {0xf32cfc5b538afa89ull, 0xb5e71911d44501fbull, 0x47ab1eff0a417ff6ull,
     0x06d89f71cab8351full}};
static const bm_zk_fe256 kRefFqPMinus2 = {
    {0x3c208c16d87cfd45ull, 0x97816a916871ca8dull, 0xb85045b68181585dull,
     0x30644e72e131a029ull}};

static inline int ref_is_zero(const bm_zk_fe256 a)
{
    return (a.limb[0] | a.limb[1] | a.limb[2] | a.limb[3]) == 0ull;
}

static inline int ref_ge(const bm_zk_fe256 a, const bm_zk_fe256 m)
{
    for (int i = 3; i >= 0; i--) {
        if (a.limb[i] != m.limb[i]) {
            return a.limb[i] > m.limb[i];
        }
    }
    return 1;
}

static inline bm_zk_fe256 ref_sub_raw(const bm_zk_fe256 a, const bm_zk_fe256 b,
                                      uint64_t *borrow_out)
{
    bm_zk_fe256 r;
    unsigned __int128 br = 0;
    for (int i = 0; i < 4; i++) {
        unsigned __int128 ai = a.limb[i];
        unsigned __int128 bi = (unsigned __int128)b.limb[i] + br;
        r.limb[i] = (uint64_t)(ai - bi);
        br = (ai < bi) ? 1 : 0;
    }
    if (borrow_out != NULL) {
        *borrow_out = (uint64_t)br;
    }
    return r;
}

static inline bm_zk_fe256 ref_add_mod(const bm_zk_fe256 a, const bm_zk_fe256 b,
                                      const bm_zk_fe256 m)
{
    bm_zk_fe256 s;
    unsigned __int128 c = 0;
    for (int i = 0; i < 4; i++) {
        c += (unsigned __int128)a.limb[i] + b.limb[i];
        s.limb[i] = (uint64_t)c;
        c >>= 64;
    }
    if (ref_ge(s, m)) {
        s = ref_sub_raw(s, m, NULL);
    }
    return s;
}

static inline bm_zk_fe256 ref_sub_mod(const bm_zk_fe256 a, const bm_zk_fe256 b,
                                      const bm_zk_fe256 m)
{
    uint64_t br = 0ull;
    bm_zk_fe256 d = ref_sub_raw(a, b, &br);
    if (br != 0ull) {
        unsigned __int128 c = 0;
        for (int i = 0; i < 4; i++) {
            c += (unsigned __int128)d.limb[i] + m.limb[i];
            d.limb[i] = (uint64_t)c;
            c >>= 64;
        }
    }
    return d;
}

static inline bm_zk_fe256 ref_neg_mod(const bm_zk_fe256 a, const bm_zk_fe256 m)
{
    if (ref_is_zero(a)) {
        return a;
    }
    return ref_sub_raw(m, a, NULL);
}

static inline bm_zk_fe256 ref_cios_mul(const bm_zk_fe256 a, const bm_zk_fe256 b,
                                       const bm_zk_fe256 m, uint64_t inv)
{
    uint64_t t[5] = {0ull, 0ull, 0ull, 0ull, 0ull};
    for (int i = 0; i < 4; i++) {
        const uint64_t bi = b.limb[i];
        unsigned __int128 c = 0;
        for (int j = 0; j < 4; j++) {
            c += (unsigned __int128)a.limb[j] * bi + t[j];
            t[j] = (uint64_t)c;
            c >>= 64;
        }
        t[4] = (uint64_t)c;
        const uint64_t q = t[0] * inv;
        c = ((unsigned __int128)q * m.limb[0] + t[0]) >> 64;
        for (int j = 1; j < 4; j++) {
            c += (unsigned __int128)q * m.limb[j] + t[j];
            t[j - 1] = (uint64_t)c;
            c >>= 64;
        }
        c += t[4];
        t[3] = (uint64_t)c;
        t[4] = 0ull;
    }
    bm_zk_fe256 r = {{t[0], t[1], t[2], t[3]}};
    if (ref_ge(r, m)) {
        r = ref_sub_raw(r, m, NULL);
    }
    return r;
}

static inline bm_zk_fe256 ref_fr_add(const bm_zk_fe256 a, const bm_zk_fe256 b)
{
    return ref_add_mod(a, b, kRefFrP);
}

static inline bm_zk_fe256 ref_fr_sub(const bm_zk_fe256 a, const bm_zk_fe256 b)
{
    return ref_sub_mod(a, b, kRefFrP);
}

static inline bm_zk_fe256 ref_fr_mul(const bm_zk_fe256 a, const bm_zk_fe256 b)
{
    return ref_cios_mul(a, b, kRefFrP, kRefFrInv);
}

static inline bm_zk_fe256 ref_fq_add(const bm_zk_fe256 a, const bm_zk_fe256 b)
{
    return ref_add_mod(a, b, kRefFqP);
}

static inline bm_zk_fe256 ref_fq_sub(const bm_zk_fe256 a, const bm_zk_fe256 b)
{
    return ref_sub_mod(a, b, kRefFqP);
}

static inline bm_zk_fe256 ref_fq_neg(const bm_zk_fe256 a)
{
    return ref_neg_mod(a, kRefFqP);
}

static inline bm_zk_fe256 ref_fq_mul(const bm_zk_fe256 a, const bm_zk_fe256 b)
{
    return ref_cios_mul(a, b, kRefFqP, kRefFqInv);
}

static bm_zk_fe256 ref_fr_pow(bm_zk_fe256 base, const bm_zk_fe256 exp)
{
    bm_zk_fe256 acc = kRefFrR;
    for (int wi = 3; wi >= 0; wi--) {
        const uint64_t w = exp.limb[wi];
        for (int bi = 63; bi >= 0; bi--) {
            acc = ref_fr_mul(acc, acc);
            if (((w >> bi) & 1ull) != 0ull) {
                acc = ref_fr_mul(acc, base);
            }
        }
    }
    return acc;
}

static bm_zk_fe256 ref_fr_inv(const bm_zk_fe256 a)
{
    if (ref_is_zero(a)) {
        return a;
    }
    return ref_fr_pow(a, kRefFrPMinus2);
}

static bm_zk_fe256 ref_fq_inv(const bm_zk_fe256 a)
{
    if (ref_is_zero(a)) {
        return a;
    }
    bm_zk_fe256 acc = kRefFqR;
    for (int wi = 3; wi >= 0; wi--) {
        const uint64_t w = kRefFqPMinus2.limb[wi];
        for (int bi = 63; bi >= 0; bi--) {
            acc = ref_fq_mul(acc, acc);
            if (((w >> bi) & 1ull) != 0ull) {
                acc = ref_fq_mul(acc, a);
            }
        }
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Portable Reference XYZZ BN254 G1 Signed-Window Pippenger (Zero Malloc!)
// ---------------------------------------------------------------------------

typedef struct ref_xyzz {
    bm_zk_fe256 x, y, zz, zzz;
} ref_xyzz;

static inline ref_xyzz ref_xyzz_inf(void)
{
    ref_xyzz r;
    memset(&r, 0, sizeof r);
    return r;
}

static inline int ref_xyzz_is_inf(const ref_xyzz p)
{
    return ref_is_zero(p.zz);
}

static ref_xyzz ref_xyzz_dbl(const ref_xyzz p)
{
    if (ref_xyzz_is_inf(p)) {
        return p;
    }
    const bm_zk_fe256 u = ref_fq_add(p.y, p.y);
    const bm_zk_fe256 v = ref_fq_mul(u, u);
    const bm_zk_fe256 w = ref_fq_mul(u, v);
    const bm_zk_fe256 s = ref_fq_mul(p.x, v);
    const bm_zk_fe256 xx = ref_fq_mul(p.x, p.x);
    const bm_zk_fe256 m = ref_fq_add(ref_fq_add(xx, xx), xx);
    const bm_zk_fe256 x3 = ref_fq_sub(ref_fq_mul(m, m), ref_fq_add(s, s));
    const bm_zk_fe256 y3 =
        ref_fq_sub(ref_fq_mul(m, ref_fq_sub(s, x3)), ref_fq_mul(w, p.y));
    const bm_zk_fe256 zz3 = ref_fq_mul(v, p.zz);
    const bm_zk_fe256 zzz3 = ref_fq_mul(w, p.zzz);
    return (ref_xyzz){x3, y3, zz3, zzz3};
}

static ref_xyzz ref_xyzz_madd(const ref_xyzz p, const bm_zk_fe256 ax,
                              const bm_zk_fe256 ay)
{
    if (ref_is_zero(ax) && ref_is_zero(ay)) {
        return p;
    }
    if (ref_xyzz_is_inf(p)) {
        return (ref_xyzz){ax, ay, kRefFqR, kRefFqR};
    }
    const bm_zk_fe256 u2 = ref_fq_mul(ax, p.zz);
    const bm_zk_fe256 s2 = ref_fq_mul(ay, p.zzz);
    const bm_zk_fe256 pp = ref_fq_sub(u2, p.x);
    const bm_zk_fe256 rr = ref_fq_sub(s2, p.y);
    if (ref_is_zero(pp)) {
        if (ref_is_zero(rr)) {
            return ref_xyzz_dbl(p);
        }
        return ref_xyzz_inf();
    }
    const bm_zk_fe256 p2 = ref_fq_mul(pp, pp);
    const bm_zk_fe256 p3 = ref_fq_mul(pp, p2);
    const bm_zk_fe256 q = ref_fq_mul(p.x, p2);
    const bm_zk_fe256 x3 =
        ref_fq_sub(ref_fq_sub(ref_fq_mul(rr, rr), p3), ref_fq_add(q, q));
    const bm_zk_fe256 y3 =
        ref_fq_sub(ref_fq_mul(rr, ref_fq_sub(q, x3)), ref_fq_mul(p.y, p3));
    const bm_zk_fe256 zz3 = ref_fq_mul(p.zz, p2);
    const bm_zk_fe256 zzz3 = ref_fq_mul(p.zzz, p3);
    return (ref_xyzz){x3, y3, zz3, zzz3};
}

static ref_xyzz ref_xyzz_add(const ref_xyzz p, const ref_xyzz q)
{
    if (ref_xyzz_is_inf(p)) {
        return q;
    }
    if (ref_xyzz_is_inf(q)) {
        return p;
    }
    const bm_zk_fe256 u1 = ref_fq_mul(p.x, q.zz);
    const bm_zk_fe256 u2 = ref_fq_mul(q.x, p.zz);
    const bm_zk_fe256 s1 = ref_fq_mul(p.y, q.zzz);
    const bm_zk_fe256 s2 = ref_fq_mul(q.y, p.zzz);
    const bm_zk_fe256 pp = ref_fq_sub(u2, u1);
    const bm_zk_fe256 rr = ref_fq_sub(s2, s1);
    if (ref_is_zero(pp)) {
        if (ref_is_zero(rr)) {
            return ref_xyzz_dbl(p);
        }
        return ref_xyzz_inf();
    }
    const bm_zk_fe256 p2 = ref_fq_mul(pp, pp);
    const bm_zk_fe256 p3 = ref_fq_mul(pp, p2);
    const bm_zk_fe256 qq = ref_fq_mul(u1, p2);
    const bm_zk_fe256 x3 =
        ref_fq_sub(ref_fq_sub(ref_fq_mul(rr, rr), p3), ref_fq_add(qq, qq));
    const bm_zk_fe256 y3 =
        ref_fq_sub(ref_fq_mul(rr, ref_fq_sub(qq, x3)), ref_fq_mul(s1, p3));
    const bm_zk_fe256 zz3 = ref_fq_mul(ref_fq_mul(p.zz, q.zz), p2);
    const bm_zk_fe256 zzz3 = ref_fq_mul(ref_fq_mul(p.zzz, q.zzz), p3);
    return (ref_xyzz){x3, y3, zz3, zzz3};
}

static bm_zk_g1_affine ref_xyzz_to_affine(const ref_xyzz p)
{
    bm_zk_g1_affine out;
    memset(&out, 0, sizeof out);
    if (ref_xyzz_is_inf(p)) {
        return out;
    }
    const bm_zk_fe256 inv_zz = ref_fq_inv(p.zz);
    const bm_zk_fe256 inv_zzz = ref_fq_inv(p.zzz);
    const bm_zk_fe256 xm = ref_fq_mul(p.x, inv_zz);
    const bm_zk_fe256 ym = ref_fq_mul(p.y, inv_zzz);
    const bm_zk_fe256 one = {{1ull, 0ull, 0ull, 0ull}};
    out.x = ref_fq_mul(xm, one);
    out.y = ref_fq_mul(ym, one);
    return out;
}

static inline uint32_t ref_msm_pick_c(uint64_t n)
{
    if (n <= 4096ull) {
        return 10u;
    }
    if (n <= 16384ull) {
        return 12u;
    }
    if (n <= 65536ull) {
        return 13u;
    }
    if (n <= 262144ull) {
        return 14u;
    }
    return 15u;
}

static inline uint32_t ref_extract_bits(const bm_zk_fe256 *s, uint32_t bit,
                                        uint32_t width)
{
    if (bit >= 256u) {
        return 0u;
    }
    const uint32_t wi = bit >> 6;
    const uint32_t bo = bit & 63u;
    uint64_t v = s->limb[wi] >> bo;
    if (bo + width > 64u && wi + 1u < 4u) {
        v |= s->limb[wi + 1u] << (64u - bo);
    }
    return (uint32_t)(v & ((1ull << width) - 1ull));
}

// ---------------------------------------------------------------------------
// Portable Reference Poseidon2 (t=3, d=5, 8 ext + 56 int, 80-bit Grain LFSR)
// ---------------------------------------------------------------------------

typedef struct ref_grain {
    uint8_t s[80];
} ref_grain;

static uint8_t ref_grain_next(ref_grain *g)
{
    const uint8_t b = (uint8_t)(g->s[62] ^ g->s[51] ^ g->s[38] ^ g->s[23] ^
                                g->s[13] ^ g->s[0]);
    memmove(&g->s[0], &g->s[1], 79u);
    g->s[79] = b;
    return b;
}

static uint8_t ref_grain_bit(ref_grain *g)
{
    for (;;) {
        const uint8_t b0 = ref_grain_next(g);
        const uint8_t b1 = ref_grain_next(g);
        if (b0 == 1u) {
            return b1;
        }
    }
}

static void ref_grain_init(ref_grain *g)
{
    uint32_t pos = 0u;
    const uint32_t vals[6] = {1u, 0u, 254u, 3u, 8u, 56u};
    const uint32_t lens[6] = {2u, 4u, 12u, 12u, 10u, 10u};
    for (int f = 0; f < 6; f++) {
        for (int b = (int)lens[f] - 1; b >= 0; b--) {
            g->s[pos++] = (uint8_t)((vals[f] >> b) & 1u);
        }
    }
    while (pos < 80u) {
        g->s[pos++] = 1u;
    }
    for (int i = 0; i < 160; i++) {
        (void)ref_grain_next(g);
    }
}

static bm_zk_fe256 ref_grain_fe_mont(ref_grain *g)
{
    for (;;) {
        bm_zk_fe256 v = {{0ull, 0ull, 0ull, 0ull}};
        for (int bit = 253; bit >= 0; bit--) {
            if (ref_grain_bit(g) != 0u) {
                v.limb[bit >> 6] |= (1ull << (bit & 63));
            }
        }
        if (!ref_ge(v, kRefFrP)) {
            return ref_fr_mul(v, kRefFrR2);
        }
    }
}

static inline bm_zk_fe256 ref_fr_sbox5(const bm_zk_fe256 x)
{
    const bm_zk_fe256 x2 = ref_fr_mul(x, x);
    const bm_zk_fe256 x4 = ref_fr_mul(x2, x2);
    return ref_fr_mul(x4, x);
}

static inline bm_zk_fe256 ref_p2_hash2_mont(const bm_zk_fe256 l_m,
                                            const bm_zk_fe256 r_m,
                                            const bm_zk_fe256 ext_c[8][3],
                                            const bm_zk_fe256 int_c[56])
{
    bm_zk_fe256 s0 = l_m, s1 = r_m, s2 = {{0ull, 0ull, 0ull, 0ull}};
    {
        const bm_zk_fe256 sum = ref_fr_add(ref_fr_add(s0, s1), s2);
        s0 = ref_fr_add(s0, sum);
        s1 = ref_fr_add(s1, sum);
        s2 = ref_fr_add(s2, sum);
    }
    for (int k = 0; k < 4; k++) {
        s0 = ref_fr_sbox5(ref_fr_add(s0, ext_c[k][0]));
        s1 = ref_fr_sbox5(ref_fr_add(s1, ext_c[k][1]));
        s2 = ref_fr_sbox5(ref_fr_add(s2, ext_c[k][2]));
        const bm_zk_fe256 sum = ref_fr_add(ref_fr_add(s0, s1), s2);
        s0 = ref_fr_add(s0, sum);
        s1 = ref_fr_add(s1, sum);
        s2 = ref_fr_add(s2, sum);
    }
    for (int k = 0; k < 56; k++) {
        s0 = ref_fr_sbox5(ref_fr_add(s0, int_c[k]));
        const bm_zk_fe256 sum = ref_fr_add(ref_fr_add(s0, s1), s2);
        s0 = ref_fr_add(s0, sum);
        s1 = ref_fr_add(s1, sum);
        s2 = ref_fr_add(ref_fr_add(s2, s2), sum);
    }
    for (int k = 4; k < 8; k++) {
        s0 = ref_fr_sbox5(ref_fr_add(s0, ext_c[k][0]));
        s1 = ref_fr_sbox5(ref_fr_add(s1, ext_c[k][1]));
        s2 = ref_fr_sbox5(ref_fr_add(s2, ext_c[k][2]));
        const bm_zk_fe256 sum = ref_fr_add(ref_fr_add(s0, s1), s2);
        s0 = ref_fr_add(s0, sum);
        s1 = ref_fr_add(s1, sum);
        s2 = ref_fr_add(s2, sum);
    }
    return s0;
}

// ---------------------------------------------------------------------------
// State & Release
// ---------------------------------------------------------------------------

typedef struct zkvs_state {
    zkvs_kind kind;
    zkvs_cand_id base_cand;
    uint64_t n;
    int corrupt;

    bm_gpu_zk *eng;

    // Ours Metal buffers (shared unified memory, separate from base).
    id<MTLBuffer> ours_a;
    id<MTLBuffer> ours_b;
    id<MTLBuffer> ours_out;
    bm_zk_g1_affine ours_pt_out;
    bm_zk_fe256 ours_root_out;

    // Base host buffers (all pre-allocated outside timing!).
    bm_zk_fe256 *base_a;
    bm_zk_fe256 *base_b;
    bm_zk_fe256 *base_out;
    bm_zk_fe256 *base_scratch;
    bm_zk_fe256 *base_merkle_b;
    bm_zk_fe256 base_root_out;

    // NTT baseline precomputed tables.
    uint32_t ntt_log_n;
    uint32_t *ntt_bitrev;
    bm_zk_fe256 *ntt_tw;

    // MSM baseline inputs & pre-allocated scratch.
    bm_zk_g1_affine *base_pts;
    bm_zk_g1_affine *base_pts_mont;
    int16_t *base_digits;
    ref_xyzz *base_buckets;
    ref_xyzz *base_win_sums;
    uint32_t msm_c;
    uint32_t msm_n_win;
    uint32_t msm_n_bkt;
    bm_zk_g1_affine base_pt_out;

    // Poseidon2 baseline precomputed constants (in Montgomery domain).
    bm_zk_fe256 p2_ext[8][3];
    bm_zk_fe256 p2_int[56];
} zkvs_state;

static void zkvs_release(void *state)
{
    zkvs_state *s = (zkvs_state *)state;
    if (s == NULL) {
        return;
    }
    bm_gpu_zk_free(s->eng);
    s->ours_a = nil;
    s->ours_b = nil;
    s->ours_out = nil;
    free(s->base_a);
    free(s->base_b);
    free(s->base_out);
    free(s->base_scratch);
    free(s->base_merkle_b);
    free(s->ntt_bitrev);
    free(s->ntt_tw);
    free(s->base_pts);
    free(s->base_pts_mont);
    free(s->base_digits);
    free(s->base_buckets);
    free(s->base_win_sums);
    free(s);
}

// ---------------------------------------------------------------------------
// Baseline Implementations (Zero Malloc in Timed Loops!)
// ---------------------------------------------------------------------------

static void base_fr_mul_range(const bm_zk_fe256 *a, const bm_zk_fe256 *b,
                              bm_zk_fe256 *out, uint64_t lo, uint64_t hi)
{
    for (uint64_t i = lo; i < hi; i++) {
        out[i] = ref_fr_mul(a[i], b[i]);
    }
}

static void base_fr_inv_range(const bm_zk_fe256 *x, bm_zk_fe256 *out,
                              bm_zk_fe256 *pref, uint64_t lo, uint64_t hi)
{
    if (lo >= hi) {
        return;
    }
    bm_zk_fe256 acc = kRefFrR;
    for (uint64_t i = lo; i < hi; i++) {
        pref[i] = acc;
        if (!ref_is_zero(x[i])) {
            acc = ref_fr_mul(acc, x[i]);
        }
    }
    bm_zk_fe256 inv_acc = ref_fr_inv(acc);
    for (uint64_t i = hi; i-- > lo;) {
        if (ref_is_zero(x[i])) {
            out[i] = (bm_zk_fe256){{0ull, 0ull, 0ull, 0ull}};
        } else {
            out[i] = ref_fr_mul(pref[i], inv_acc);
            inv_acc = ref_fr_mul(inv_acc, x[i]);
        }
    }
}

static void base_ntt_stage_range(bm_zk_fe256 *a, const bm_zk_fe256 *tw,
                                 uint64_t n, uint64_t len, uint64_t b_lo,
                                 uint64_t b_hi)
{
    const uint64_t half = len >> 1;
    const uint64_t step = n / len;
    for (uint64_t b = b_lo; b < b_hi; b++) {
        const uint64_t grp = b / half;
        const uint64_t j = b - grp * half;
        const uint64_t idx = grp * len + j;
        const bm_zk_fe256 u = a[idx];
        const bm_zk_fe256 v = ref_fr_mul(a[idx + half], tw[j * step]);
        a[idx] = ref_fr_add(u, v);
        a[idx + half] = ref_fr_sub(u, v);
    }
}

static void base_ntt_run(zkvs_state *s, int parallel)
{
    const uint64_t n = s->n;
    const bm_zk_fe256 *in = s->base_a;
    bm_zk_fe256 *out = s->base_out;
    const uint32_t *br = s->ntt_bitrev;
    const bm_zk_fe256 *tw = s->ntt_tw;

    if (!parallel || n < 4096ull) {
        for (uint64_t i = 0ull; i < n; i++) {
            out[i] = in[br[i]];
        }
        for (uint64_t len = 2ull; len <= n; len <<= 1) {
            base_ntt_stage_range(out, tw, n, len, 0ull, n >> 1);
        }
        return;
    }

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(ZKVS_CPU_THREADS, q, ^(size_t tid) {
        const uint64_t lo = (n * (uint64_t)tid) / ZKVS_CPU_THREADS;
        const uint64_t hi = (n * ((uint64_t)tid + 1ull)) / ZKVS_CPU_THREADS;
        for (uint64_t i = lo; i < hi; i++) {
            out[i] = in[br[i]];
        }
    });

    // Run local sub-block stages in L1/L2 cache with zero intermediate barriers.
    const uint64_t n_sub = (n >= 16384ull) ? 16ull : 4ull;
    const uint64_t sub_n = n / n_sub;
    dispatch_apply((size_t)n_sub, q, ^(size_t sb) {
        bm_zk_fe256 *blk = out + (uint64_t)sb * sub_n;
        for (uint64_t len = 2ull; len <= sub_n; len <<= 1) {
            const uint64_t half = len >> 1;
            const uint64_t step = n / len;
            for (uint64_t base = 0ull; base < sub_n; base += len) {
                for (uint64_t j = 0ull; j < half; j++) {
                    const bm_zk_fe256 u = blk[base + j];
                    const bm_zk_fe256 v =
                        ref_fr_mul(blk[base + j + half], tw[j * step]);
                    blk[base + j] = ref_fr_add(u, v);
                    blk[base + j + half] = ref_fr_sub(u, v);
                }
            }
        }
    });

    const uint64_t half_n = n >> 1;
    for (uint64_t len = sub_n << 1; len <= n; len <<= 1) {
        dispatch_apply(ZKVS_CPU_THREADS, q, ^(size_t tid) {
            const uint64_t lo = (half_n * (uint64_t)tid) / ZKVS_CPU_THREADS;
            const uint64_t hi =
                (half_n * ((uint64_t)tid + 1ull)) / ZKVS_CPU_THREADS;
            base_ntt_stage_range(out, tw, n, len, lo, hi);
        });
    }
}

static void base_msm_run(zkvs_state *s, int parallel)
{
    const uint64_t n = s->n;
    const uint32_t c = s->msm_c;
    const uint32_t n_win = s->msm_n_win;
    const uint32_t n_bkt = s->msm_n_bkt;
    const int32_t half = (int32_t)(1u << (c - 1u));
    const int32_t full = (int32_t)(1u << c);
    const bm_zk_fe256 *sc = s->base_a;
    const bm_zk_g1_affine *pts = s->base_pts;
    bm_zk_g1_affine *pts_m = s->base_pts_mont;
    int16_t *digits = s->base_digits;
    ref_xyzz *bkts = s->base_buckets;
    ref_xyzz *wsums = s->base_win_sums;

    if (!parallel) {
        for (uint64_t i = 0ull; i < n; i++) {
            pts_m[i].x = ref_fq_mul(pts[i].x, kRefFqR2);
            pts_m[i].y = ref_fq_mul(pts[i].y, kRefFqR2);
            int32_t carry = 0;
            for (uint32_t w = 0u; w < n_win; w++) {
                int32_t raw =
                    (int32_t)ref_extract_bits(&sc[i], w * c, c) + carry;
                if (raw >= half) {
                    digits[(uint64_t)w * n + i] = (int16_t)(raw - full);
                    carry = 1;
                } else {
                    digits[(uint64_t)w * n + i] = (int16_t)raw;
                    carry = 0;
                }
            }
        }
        for (uint32_t w = 0u; w < n_win; w++) {
            ref_xyzz *wb = bkts + (uint64_t)w * n_bkt;
            memset(wb, 0, (size_t)n_bkt * sizeof(ref_xyzz));
            const int16_t *wd = digits + (uint64_t)w * n;
            for (uint64_t i = 0ull; i < n; i++) {
                const int32_t d = wd[i];
                if (d == 0) {
                    continue;
                }
                const uint32_t b = (uint32_t)(d > 0 ? d : -d) - 1u;
                const bm_zk_fe256 py =
                    (d > 0) ? pts_m[i].y : ref_fq_neg(pts_m[i].y);
                wb[b] = ref_xyzz_madd(wb[b], pts_m[i].x, py);
            }
            ref_xyzz run = ref_xyzz_inf();
            ref_xyzz sum = ref_xyzz_inf();
            for (uint32_t b = n_bkt; b-- > 0u;) {
                run = ref_xyzz_add(run, wb[b]);
                sum = ref_xyzz_add(sum, run);
            }
            wsums[w] = sum;
        }
    } else {
        dispatch_queue_t q =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(ZKVS_CPU_THREADS, q, ^(size_t tid) {
            const uint64_t lo = (n * (uint64_t)tid) / ZKVS_CPU_THREADS;
            const uint64_t hi = (n * ((uint64_t)tid + 1ull)) / ZKVS_CPU_THREADS;
            for (uint64_t i = lo; i < hi; i++) {
                pts_m[i].x = ref_fq_mul(pts[i].x, kRefFqR2);
                pts_m[i].y = ref_fq_mul(pts[i].y, kRefFqR2);
                int32_t carry = 0;
                for (uint32_t w = 0u; w < n_win; w++) {
                    int32_t raw =
                        (int32_t)ref_extract_bits(&sc[i], w * c, c) + carry;
                    if (raw >= half) {
                        digits[(uint64_t)w * n + i] = (int16_t)(raw - full);
                        carry = 1;
                    } else {
                        digits[(uint64_t)w * n + i] = (int16_t)raw;
                        carry = 0;
                    }
                }
            }
        });
        dispatch_apply((size_t)n_win, q, ^(size_t wi) {
            const uint32_t w = (uint32_t)wi;
            ref_xyzz *wb = bkts + (uint64_t)w * n_bkt;
            memset(wb, 0, (size_t)n_bkt * sizeof(ref_xyzz));
            const int16_t *wd = digits + (uint64_t)w * n;
            for (uint64_t i = 0ull; i < n; i++) {
                const int32_t d = wd[i];
                if (d == 0) {
                    continue;
                }
                const uint32_t b = (uint32_t)(d > 0 ? d : -d) - 1u;
                const bm_zk_fe256 py =
                    (d > 0) ? pts_m[i].y : ref_fq_neg(pts_m[i].y);
                wb[b] = ref_xyzz_madd(wb[b], pts_m[i].x, py);
            }
            ref_xyzz run = ref_xyzz_inf();
            ref_xyzz sum = ref_xyzz_inf();
            for (uint32_t b = n_bkt; b-- > 0u;) {
                run = ref_xyzz_add(run, wb[b]);
                sum = ref_xyzz_add(sum, run);
            }
            wsums[w] = sum;
        });
    }

    // Horner window fold: total = sum_{w} 2^(w*c) * wsums[w].
    ref_xyzz total = wsums[n_win - 1u];
    for (uint32_t w = n_win - 1u; w-- > 0u;) {
        for (uint32_t b = 0u; b < c; b++) {
            total = ref_xyzz_dbl(total);
        }
        total = ref_xyzz_add(total, wsums[w]);
    }
    s->base_pt_out = ref_xyzz_to_affine(total);
}

static bm_zk_fe256 base_merkle_subtree_mont(const bm_zk_fe256 *leaves,
                                            bm_zk_fe256 *tmp_a,
                                            bm_zk_fe256 *tmp_b, uint64_t cnt,
                                            const bm_zk_fe256 ext_c[8][3],
                                            const bm_zk_fe256 int_c[56])
{
    if (cnt == 1ull) {
        return ref_fr_mul(leaves[0], kRefFrR2);
    }
    const uint64_t half = cnt >> 1;
    for (uint64_t i = 0ull; i < half; i++) {
        const bm_zk_fe256 lm = ref_fr_mul(leaves[2ull * i], kRefFrR2);
        const bm_zk_fe256 rm = ref_fr_mul(leaves[2ull * i + 1ull], kRefFrR2);
        tmp_a[i] = ref_p2_hash2_mont(lm, rm, ext_c, int_c);
    }
    bm_zk_fe256 *cur = tmp_a;
    bm_zk_fe256 *nxt = tmp_b;
    uint64_t len = half;
    while (len > 1ull) {
        const uint64_t h = len >> 1;
        for (uint64_t i = 0ull; i < h; i++) {
            nxt[i] = ref_p2_hash2_mont(cur[2ull * i], cur[2ull * i + 1ull],
                                       ext_c, int_c);
        }
        bm_zk_fe256 *sw = cur;
        cur = nxt;
        nxt = sw;
        len = h;
    }
    return cur[0];
}

static void base_merkle_run(zkvs_state *s, int parallel)
{
    const uint64_t n = s->n;
    const bm_zk_fe256 one = {{1ull, 0ull, 0ull, 0ull}};
    if (n == 1ull) {
        s->base_root_out = s->base_a[0];
        return;
    }
    if (!parallel || n < 1024ull) {
        const bm_zk_fe256 rm =
            base_merkle_subtree_mont(s->base_a, s->base_scratch,
                                     s->base_merkle_b, n, s->p2_ext, s->p2_int);
        s->base_root_out = ref_fr_mul(rm, one);
        return;
    }
    const uint64_t n_sub = 64ull;
    const uint64_t sub_n = n / n_sub;
    bm_zk_fe256 sub_roots[64];
    bm_zk_fe256 *sr_ptr = sub_roots;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)n_sub, q, ^(size_t sb) {
        const uint64_t off = (uint64_t)sb * sub_n;
        sr_ptr[sb] = base_merkle_subtree_mont(
            s->base_a + off, s->base_scratch + (off >> 1),
            s->base_merkle_b + (off >> 2), sub_n, s->p2_ext, s->p2_int);
    });
    uint64_t len = n_sub;
    while (len > 1ull) {
        const uint64_t h = len >> 1;
        for (uint64_t i = 0ull; i < h; i++) {
            sub_roots[i] = ref_p2_hash2_mont(
                sub_roots[2ull * i], sub_roots[2ull * i + 1ull], s->p2_ext,
                s->p2_int);
        }
        len = h;
    }
    s->base_root_out = ref_fr_mul(sub_roots[0], one);
}

static bm_status zkvs_run_base_cand(zkvs_state *s, zkvs_cand_id cid)
{
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    switch (cid) {
    case ZK_GCD_FR_MUL_10C:
        dispatch_apply(ZKVS_CPU_THREADS, q, ^(size_t tid) {
            const uint64_t lo = (s->n * (uint64_t)tid) / ZKVS_CPU_THREADS;
            const uint64_t hi =
                (s->n * ((uint64_t)tid + 1ull)) / ZKVS_CPU_THREADS;
            base_fr_mul_range(s->base_a, s->base_b, s->base_out, lo, hi);
        });
        return BM_OK;
    case ZK_CPU_FR_MUL_1T:
        base_fr_mul_range(s->base_a, s->base_b, s->base_out, 0ull, s->n);
        return BM_OK;
    case ZK_GCD_FR_INV_10C:
        dispatch_apply(ZKVS_CPU_THREADS, q, ^(size_t tid) {
            const uint64_t lo = (s->n * (uint64_t)tid) / ZKVS_CPU_THREADS;
            const uint64_t hi =
                (s->n * ((uint64_t)tid + 1ull)) / ZKVS_CPU_THREADS;
            base_fr_inv_range(s->base_a, s->base_out, s->base_scratch, lo, hi);
        });
        return BM_OK;
    case ZK_CPU_FR_INV_1T:
        base_fr_inv_range(s->base_a, s->base_out, s->base_scratch, 0ull, s->n);
        return BM_OK;
    case ZK_GCD_NTT_10C:
        base_ntt_run(s, 1);
        return BM_OK;
    case ZK_CPU_NTT_1T:
        base_ntt_run(s, 0);
        return BM_OK;
    case ZK_GCD_PIPP_10C:
        base_msm_run(s, 1);
        return BM_OK;
    case ZK_CPU_PIPP_1T:
        base_msm_run(s, 0);
        return BM_OK;
    case ZK_GCD_MERKLE_10C:
        base_merkle_run(s, 1);
        return BM_OK;
    case ZK_CPU_MERKLE_1T:
        base_merkle_run(s, 0);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status zkvs_run_ours_once(zkvs_state *s)
{
    switch (s->kind) {
    case ZKVS_HETERO_FR_MUL:
        return bm_gpu_zk_fr_mul(s->eng, (__bridge void *)s->ours_a,
                                (__bridge void *)s->ours_b,
                                (__bridge void *)s->ours_out, s->n, NULL, NULL);
    case ZKVS_HETERO_FR_INV:
        return bm_gpu_zk_fr_inv_batch(s->eng, (__bridge void *)s->ours_a,
                                      (__bridge void *)s->ours_out, s->n, NULL,
                                      NULL);
    case ZKVS_HETERO_NTT:
        return bm_gpu_zk_fr_ntt(s->eng, (__bridge void *)s->ours_a,
                                (__bridge void *)s->ours_out, 1ull,
                                (uint32_t)s->n, BM_ZK_NTT_FORWARD, NULL, NULL);
    case ZKVS_GPU_MSM:
    case ZKVS_HETERO_MSM:
        return bm_gpu_zk_bn254_msm(s->eng, (__bridge void *)s->ours_a,
                                   (__bridge void *)s->ours_b, s->n,
                                   &s->ours_pt_out, NULL, NULL);
    case ZKVS_HETERO_MERKLE:
        return bm_gpu_zk_poseidon2_merkle(s->eng, (__bridge void *)s->ours_a,
                                          s->n, &s->ours_root_out, NULL, NULL,
                                          NULL);
    }
    return BM_ERR_ARG;
}

static bm_status zkvs_sample(void *state, int side, uint32_t calls,
                             uint64_t *ns)
{
    zkvs_state *s = (zkvs_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status st = (side == VS_OURS) ? zkvs_run_ours_once(s)
                                         : zkvs_run_base_cand(s, s->base_cand);
        if (st != BM_OK) {
            return st;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 100%-Exact Bit-for-Bit Verification on BOTH Sides (+ --corrupt Support)
// ---------------------------------------------------------------------------

static int zkvs_verify_side(zkvs_state *s, int side, char *detail, size_t dsz)
{
    if (s->kind == ZKVS_HETERO_FR_MUL) {
        const size_t bytes = (size_t)(s->n * 32ull);
        bm_zk_fe256 *out = (side == VS_OURS)
                               ? (bm_zk_fe256 *)s->ours_out.contents
                               : s->base_out;
        if (s->corrupt == side) {
            out[0].limb[0] ^= 1ull;
        }
        bm_zk_fe256 *ref = (bm_zk_fe256 *)malloc(bytes);
        if (ref == NULL) {
            snprintf(detail, dsz, "oom");
            return 0;
        }
        int ok =
            (bm_cpu_zk_fr_mul(s->base_a, s->base_b, ref, s->n, NULL) == BM_OK &&
             memcmp(out, ref, bytes) == 0);
        if (ok && s->corrupt == -1) {
            const bm_zk_fe256 *other =
                (side == VS_OURS) ? s->base_out
                                  : (const bm_zk_fe256 *)s->ours_out.contents;
            if (memcmp(out, other, bytes) != 0) {
                ok = 0;
            }
        }
        free(ref);
        snprintf(detail, dsz, "exact=%s", ok ? "100%_fr_mul" : "MISMATCH");
        return ok;
    }

    if (s->kind == ZKVS_HETERO_FR_INV) {
        const size_t bytes = (size_t)(s->n * 32ull);
        bm_zk_fe256 *out = (side == VS_OURS)
                               ? (bm_zk_fe256 *)s->ours_out.contents
                               : s->base_out;
        if (s->corrupt == side) {
            out[0].limb[0] ^= 1ull;
        }
        int ok = 1;
        // Algebraic check on 100% of elements: inv(0) == 0, else x * inv(x) == R.
        for (uint64_t i = 0ull; i < s->n; i++) {
            if (ref_is_zero(s->base_a[i])) {
                if (!ref_is_zero(out[i])) {
                    ok = 0;
                    break;
                }
            } else {
                const bm_zk_fe256 prod = ref_fr_mul(s->base_a[i], out[i]);
                if (memcmp(&prod, &kRefFrR, sizeof prod) != 0) {
                    ok = 0;
                    break;
                }
            }
        }
        if (ok && s->corrupt == -1) {
            const bm_zk_fe256 *other =
                (side == VS_OURS) ? s->base_out
                                  : (const bm_zk_fe256 *)s->ours_out.contents;
            if (memcmp(out, other, bytes) != 0) {
                ok = 0;
            }
        }
        snprintf(detail, dsz, "exact=%s", ok ? "100%_fr_inv" : "MISMATCH");
        return ok;
    }

    if (s->kind == ZKVS_HETERO_NTT) {
        const size_t bytes = (size_t)(s->n * 32ull);
        bm_zk_fe256 *out = (side == VS_OURS)
                               ? (bm_zk_fe256 *)s->ours_out.contents
                               : s->base_out;
        if (s->corrupt == side) {
            out[0].limb[0] ^= 1ull;
        }
        bm_zk_fe256 *ref = (bm_zk_fe256 *)malloc(bytes);
        if (ref == NULL) {
            snprintf(detail, dsz, "oom");
            return 0;
        }
        int ok =
            (bm_cpu_zk_fr_ntt(s->base_a, ref, 1ull, (uint32_t)s->n,
                              BM_ZK_NTT_FORWARD, NULL) == BM_OK &&
             memcmp(out, ref, bytes) == 0);
        if (ok && s->corrupt == -1) {
            const bm_zk_fe256 *other =
                (side == VS_OURS) ? s->base_out
                                  : (const bm_zk_fe256 *)s->ours_out.contents;
            if (memcmp(out, other, bytes) != 0) {
                ok = 0;
            }
        }
        free(ref);
        snprintf(detail, dsz, "exact=%s", ok ? "100%_ntt" : "MISMATCH");
        return ok;
    }

    if (s->kind == ZKVS_GPU_MSM || s->kind == ZKVS_HETERO_MSM) {
        bm_zk_g1_affine *pt =
            (side == VS_OURS) ? &s->ours_pt_out : &s->base_pt_out;
        if (s->corrupt == side) {
            pt->x.limb[0] ^= 1ull;
        }
        bm_zk_g1_affine ref_pt;
        int ok = (bm_cpu_zk_bn254_msm(s->base_a, s->base_pts, s->n, &ref_pt,
                                      NULL) == BM_OK &&
                  bm_zk_g1_is_on_curve(pt) &&
                  memcmp(pt, &ref_pt, sizeof ref_pt) == 0);
        if (ok && s->corrupt == -1) {
            const bm_zk_g1_affine *other =
                (side == VS_OURS) ? &s->base_pt_out : &s->ours_pt_out;
            if (memcmp(pt, other, sizeof *pt) != 0) {
                ok = 0;
            }
        }
        snprintf(detail, dsz, "exact=%s", ok ? "64B_g1_pt" : "MISMATCH");
        return ok;
    }

    if (s->kind == ZKVS_HETERO_MERKLE) {
        bm_zk_fe256 *root =
            (side == VS_OURS) ? &s->ours_root_out : &s->base_root_out;
        if (s->corrupt == side) {
            root->limb[0] ^= 1ull;
        }
        bm_zk_fe256 ref_root;
        int ok = (bm_cpu_zk_poseidon2_merkle(s->base_a, s->n, &ref_root, NULL,
                                             NULL) == BM_OK &&
                  memcmp(root, &ref_root, sizeof ref_root) == 0);
        if (ok && s->corrupt == -1) {
            const bm_zk_fe256 *other =
                (side == VS_OURS) ? &s->base_root_out : &s->ours_root_out;
            if (memcmp(root, other, sizeof *root) != 0) {
                ok = 0;
            }
        }
        snprintf(detail, dsz, "exact=%s", ok ? "32B_root" : "MISMATCH");
        return ok;
    }

    return 0;
}

typedef struct zkvs_cand_spec {
    zkvs_cand_id id;
    const char *name;
} zkvs_cand_spec;

static double zkvs_trial_cand(zkvs_state *s, zkvs_cand_id cid)
{
    const uint64_t t_end = bm_cpu_now_ns() + ZKVS_TRIAL_WARM_NS;
    int warm = 0;
    while (warm < 1 || bm_cpu_now_ns() < t_end) {
        if (zkvs_run_base_cand(s, cid) != BM_OK) {
            return INFINITY;
        }
        warm++;
        if (warm >= 4) {
            break;
        }
    }
    double samples[ZKVS_TRIAL_SAMPLES];
    int n_samp = ZKVS_TRIAL_SAMPLES;
    for (int i = 0; i < n_samp; i++) {
        const uint64_t t0 = bm_cpu_now_ns();
        if (zkvs_run_base_cand(s, cid) != BM_OK) {
            return INFINITY;
        }
        samples[i] = (double)(bm_cpu_now_ns() - t0);
        // Keep prepare snappy if a 1T candidate takes > 60 ms per call.
        if (i == 0 && samples[0] > 60e6) {
            n_samp = 3;
        }
    }
    qsort(samples, (size_t)n_samp, sizeof samples[0], cmp_double);
    return samples[n_samp / 2];
}

// Fast 10-core valid BN254 G1 affine point generator (for N up to 1,048,576).
static int zkvs_fill_valid_g1_points(bm_zk_g1_affine *out, uint64_t n,
                                     uint64_t seed)
{
    if (n == 0ull) {
        return 1;
    }
    const uint64_t n_chains = (n >= 1024ull) ? 64ull : 1ull;
    bm_zk_g1_affine g_std;
    bm_zk_g1_generator(&g_std);
    const bm_zk_fe256 gx = ref_fq_mul(g_std.x, kRefFqR2);
    const bm_zk_fe256 gy = ref_fq_mul(g_std.y, kRefFqR2);

    ref_xyzz *tmp = (ref_xyzz *)malloc((size_t)n * sizeof(ref_xyzz));
    bm_zk_fe256 *pref = (bm_zk_fe256 *)malloc((size_t)n * 2u * sizeof(bm_zk_fe256));
    if (tmp == NULL || pref == NULL) {
        free(tmp);
        free(pref);
        return 0;
    }

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)n_chains, q, ^(size_t cid) {
        const uint64_t lo = (n * (uint64_t)cid) / n_chains;
        const uint64_t hi = (n * ((uint64_t)cid + 1ull)) / n_chains;
        if (lo >= hi) {
            return;
        }
        uint64_t st = seed + (uint64_t)cid * 0x9E3779B97F4A7C15ull + 17ull;
        bm_zk_fe256 sc = {{(splitmix64(&st) & 0xFFFFFFFFull) + 3ull, 0ull, 0ull,
                           0ull}};
        bm_zk_g1_affine start;
        bm_zk_g1_scalar_mul(&sc, &g_std, &start);
        ref_xyzz cur = {ref_fq_mul(start.x, kRefFqR2),
                        ref_fq_mul(start.y, kRefFqR2), kRefFqR, kRefFqR};
        for (uint64_t i = lo; i < hi; i++) {
            tmp[i] = cur;
            cur = ref_xyzz_madd(cur, gx, gy);
        }
    });

    // Convert all N XYZZ points to affine via parallel Montgomery batch inv.
    const bm_zk_fe256 one = {{1ull, 0ull, 0ull, 0ull}};
    dispatch_apply((size_t)n_chains, q, ^(size_t cid) {
        const uint64_t lo = (n * (uint64_t)cid) / n_chains;
        const uint64_t hi = (n * ((uint64_t)cid + 1ull)) / n_chains;
        if (lo >= hi) {
            return;
        }
        bm_zk_fe256 *pzz = pref + lo * 2ull;
        bm_zk_fe256 acc = kRefFqR;
        const uint64_t cnt = hi - lo;
        for (uint64_t k = 0ull; k < cnt; k++) {
            const ref_xyzz p = tmp[lo + k];
            pzz[2ull * k] = acc;
            if (!ref_is_zero(p.zz)) {
                acc = ref_fq_mul(acc, p.zz);
            }
            pzz[2ull * k + 1ull] = acc;
            if (!ref_is_zero(p.zzz)) {
                acc = ref_fq_mul(acc, p.zzz);
            }
        }
        bm_zk_fe256 inv_acc = ref_fq_inv(acc);
        for (uint64_t k = cnt; k-- > 0ull;) {
            const ref_xyzz p = tmp[lo + k];
            if (ref_is_zero(p.zz)) {
                memset(&out[lo + k], 0, sizeof(bm_zk_g1_affine));
            } else {
                const bm_zk_fe256 inv_zzz =
                    ref_fq_mul(pzz[2ull * k + 1ull], inv_acc);
                inv_acc = ref_fq_mul(inv_acc, p.zzz);
                const bm_zk_fe256 inv_zz = ref_fq_mul(pzz[2ull * k], inv_acc);
                inv_acc = ref_fq_mul(inv_acc, p.zz);
                out[lo + k].x = ref_fq_mul(ref_fq_mul(p.x, inv_zz), one);
                out[lo + k].y = ref_fq_mul(ref_fq_mul(p.y, inv_zzz), one);
            }
        }
    });

    free(tmp);
    free(pref);
    return 1;
}

static bm_zk_fe256 zkvs_rand_fr(uint64_t *st)
{
    for (;;) {
        bm_zk_fe256 v;
        v.limb[0] = splitmix64(st);
        v.limb[1] = splitmix64(st);
        v.limb[2] = splitmix64(st);
        v.limb[3] = splitmix64(st) & 0x3FFFFFFFFFFFFFFFull;
        if (!ref_ge(v, kRefFrP)) {
            return v;
        }
    }
}

static uint32_t zkvs_bitrev(uint32_t x, uint32_t bits)
{
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < bits; i++) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

bm_status vs_zk_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size)
{
    @autoreleasepool {
        bm_status st = zkvs_open_metal(message, message_size);
        if (st != BM_OK) {
            return st;
        }

        zkvs_kind kind;
        uint64_t n = 0ull;
        uint64_t tmp_bytes = 0ull;
        if (strcmp(request->name, "zk.hetero.fr_mul") == 0) {
            kind = ZKVS_HETERO_FR_MUL;
            if (request->dim_count != 1 || request->dims[0] == 0ull ||
                request->dims[0] > (1ull << 24) ||
                zkvs_mul_u64_ovf(request->dims[0], 32ull, &tmp_bytes)) {
                snprintf(message, message_size,
                         "need valid N in 1..16777216 elements");
                return BM_ERR_ARG;
            }
            n = request->dims[0];
        } else if (strcmp(request->name, "zk.hetero.fr_inv") == 0) {
            kind = ZKVS_HETERO_FR_INV;
            if (request->dim_count != 1 || request->dims[0] == 0ull ||
                request->dims[0] > (1ull << 24) ||
                zkvs_mul_u64_ovf(request->dims[0], 32ull, &tmp_bytes)) {
                snprintf(message, message_size,
                         "need valid N in 1..16777216 elements");
                return BM_ERR_ARG;
            }
            n = request->dims[0];
        } else if (strcmp(request->name, "zk.hetero.ntt.bn254") == 0) {
            kind = ZKVS_HETERO_NTT;
            if (request->dim_count != 1 || request->dims[0] < 256ull ||
                request->dims[0] > (1ull << 20) ||
                (request->dims[0] & (request->dims[0] - 1ull)) != 0ull ||
                zkvs_mul_u64_ovf(request->dims[0], 32ull, &tmp_bytes)) {
                snprintf(message, message_size,
                         "need power-of-2 N in 256..1048576");
                return BM_ERR_ARG;
            }
            n = request->dims[0];
        } else if (strcmp(request->name, "gpu.zk.msm.bn254") == 0) {
            kind = ZKVS_GPU_MSM;
            if (request->dim_count != 1 || request->dims[0] == 0ull ||
                request->dims[0] > (1ull << 22) ||
                zkvs_mul_u64_ovf(request->dims[0], 64ull, &tmp_bytes)) {
                snprintf(message, message_size,
                         "need valid N in 1..4194304 points");
                return BM_ERR_ARG;
            }
            n = request->dims[0];
        } else if (strcmp(request->name, "zk.hetero.msm.bn254") == 0) {
            kind = ZKVS_HETERO_MSM;
            if (request->dim_count != 1 || request->dims[0] == 0ull ||
                request->dims[0] > (1ull << 22) ||
                zkvs_mul_u64_ovf(request->dims[0], 64ull, &tmp_bytes)) {
                snprintf(message, message_size,
                         "need valid N in 1..4194304 points");
                return BM_ERR_ARG;
            }
            n = request->dims[0];
        } else if (strcmp(request->name, "zk.hetero.poseidon2.merkle") == 0) {
            kind = ZKVS_HETERO_MERKLE;
            if (request->dim_count != 1 ||
                bm_zk_merkle_node_count(request->dims[0]) == 0ull ||
                request->dims[0] > (1ull << 22) ||
                zkvs_mul_u64_ovf(request->dims[0], 32ull, &tmp_bytes)) {
                snprintf(message, message_size,
                         "need power-of-2 N_leaves in 1..4194304");
                return BM_ERR_ARG;
            }
            n = request->dims[0];
        } else {
            snprintf(message, message_size, "unknown zk vs case: %s",
                     request->name);
            return BM_ERR_ARG;
        }

        zkvs_state *s = (zkvs_state *)calloc(1u, sizeof(zkvs_state));
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        s->n = n;
        s->corrupt = request->corrupt;

        const bm_zk_mode mode =
            (kind == ZKVS_GPU_MSM) ? BM_ZK_GPU : BM_ZK_HETERO;
        st = bm_gpu_zk_create((__bridge void *)g_zkvs_dev,
                              (__bridge void *)g_zkvs_q, mode, &s->eng, message,
                              message_size);
        if (st != BM_OK) {
            zkvs_release(s);
            return st;
        }

        // Pre-allocate ALL inputs, outputs, and baseline scratch strictly
        // outside timing with full OOM null-checks!
        if (kind == ZKVS_HETERO_FR_MUL) {
            const size_t bytes = (size_t)(n * 32ull);
            s->ours_a =
                [g_zkvs_dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
            s->ours_b =
                [g_zkvs_dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
            s->ours_out =
                [g_zkvs_dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
            s->base_a = (bm_zk_fe256 *)malloc(bytes);
            s->base_b = (bm_zk_fe256 *)malloc(bytes);
            s->base_out = (bm_zk_fe256 *)malloc(bytes);
            if (s->ours_a == nil || s->ours_b == nil || s->ours_out == nil ||
                s->base_a == NULL || s->base_b == NULL || s->base_out == NULL) {
                zkvs_release(s);
                snprintf(message, message_size, "fr_mul buffer alloc failed");
                return BM_ERR_MEMORY;
            }
            dispatch_queue_t q =
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(ZKVS_CPU_THREADS, q, ^(size_t tid) {
                const uint64_t lo = (n * (uint64_t)tid) / ZKVS_CPU_THREADS;
                const uint64_t hi =
                    (n * ((uint64_t)tid + 1ull)) / ZKVS_CPU_THREADS;
                uint64_t rng = 0x2F011401ull + n + (uint64_t)tid * 9973ull;
                for (uint64_t i = lo; i < hi; i++) {
                    s->base_a[i] = ref_fr_mul(zkvs_rand_fr(&rng), kRefFrR2);
                    s->base_b[i] = ref_fr_mul(zkvs_rand_fr(&rng), kRefFrR2);
                }
            });
            memcpy(s->ours_a.contents, s->base_a, bytes);
            memcpy(s->ours_b.contents, s->base_b, bytes);
            pair->bytes = 3.0 * (double)bytes;
            pair->flops = 0.0;
        } else if (kind == ZKVS_HETERO_FR_INV) {
            const size_t bytes = (size_t)(n * 32ull);
            s->ours_a =
                [g_zkvs_dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
            s->ours_out =
                [g_zkvs_dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
            s->base_a = (bm_zk_fe256 *)malloc(bytes);
            s->base_out = (bm_zk_fe256 *)malloc(bytes);
            s->base_scratch = (bm_zk_fe256 *)malloc(bytes);
            if (s->ours_a == nil || s->ours_out == nil || s->base_a == NULL ||
                s->base_out == NULL || s->base_scratch == NULL) {
                zkvs_release(s);
                snprintf(message, message_size, "fr_inv buffer alloc failed");
                return BM_ERR_MEMORY;
            }
            dispatch_queue_t q =
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(ZKVS_CPU_THREADS, q, ^(size_t tid) {
                const uint64_t lo = (n * (uint64_t)tid) / ZKVS_CPU_THREADS;
                const uint64_t hi =
                    (n * ((uint64_t)tid + 1ull)) / ZKVS_CPU_THREADS;
                uint64_t rng = 0x2F011402ull + n + (uint64_t)tid * 9973ull;
                for (uint64_t i = lo; i < hi; i++) {
                    s->base_a[i] = ref_fr_mul(zkvs_rand_fr(&rng), kRefFrR2);
                }
            });
            // Exercise zero-element preservation (inv(0) = 0) live!
            if (n >= 4ull) {
                s->base_a[n / 2ull] = (bm_zk_fe256){{0ull, 0ull, 0ull, 0ull}};
            }
            memcpy(s->ours_a.contents, s->base_a, bytes);
            pair->bytes = 2.0 * (double)bytes;
            pair->flops = 0.0;
        } else if (kind == ZKVS_HETERO_NTT) {
            const size_t bytes = (size_t)(n * 32ull);
            uint32_t log_n = 0u;
            while ((1ull << log_n) < n) {
                log_n++;
            }
            s->ntt_log_n = log_n;
            s->ours_a =
                [g_zkvs_dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
            s->ours_out =
                [g_zkvs_dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
            s->base_a = (bm_zk_fe256 *)malloc(bytes);
            s->base_out = (bm_zk_fe256 *)malloc(bytes);
            s->ntt_bitrev = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
            s->ntt_tw =
                (bm_zk_fe256 *)malloc((size_t)(n >> 1) * sizeof(bm_zk_fe256));
            if (s->ours_a == nil || s->ours_out == nil || s->base_a == NULL ||
                s->base_out == NULL || s->ntt_bitrev == NULL ||
                s->ntt_tw == NULL) {
                zkvs_release(s);
                snprintf(message, message_size, "ntt buffer alloc failed");
                return BM_ERR_MEMORY;
            }
            dispatch_queue_t q =
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(ZKVS_CPU_THREADS, q, ^(size_t tid) {
                const uint64_t lo = (n * (uint64_t)tid) / ZKVS_CPU_THREADS;
                const uint64_t hi =
                    (n * ((uint64_t)tid + 1ull)) / ZKVS_CPU_THREADS;
                uint64_t rng = 0x2F011403ull + n + (uint64_t)tid * 9973ull;
                for (uint64_t i = lo; i < hi; i++) {
                    s->base_a[i] = zkvs_rand_fr(&rng);
                    s->ntt_bitrev[i] = zkvs_bitrev((uint32_t)i, log_n);
                }
            });
            memcpy(s->ours_a.contents, s->base_a, bytes);
            // Derive primitive N-th root omega_n = 5^((r - 1) / N) mod r (Mont).
            bm_zk_fe256 g5 = {{5ull, 0ull, 0ull, 0ull}};
            bm_zk_fe256 g5_m = ref_fr_mul(g5, kRefFrR2);
            bm_zk_fe256 exp_n = kRefFrP;
            exp_n.limb[0] -= 1ull; // r - 1 is divisible by 2^28
            for (uint32_t sh = 0u; sh < log_n; sh++) {
                exp_n.limb[0] = (exp_n.limb[0] >> 1) | (exp_n.limb[1] << 63);
                exp_n.limb[1] = (exp_n.limb[1] >> 1) | (exp_n.limb[2] << 63);
                exp_n.limb[2] = (exp_n.limb[2] >> 1) | (exp_n.limb[3] << 63);
                exp_n.limb[3] = (exp_n.limb[3] >> 1);
            }
            const bm_zk_fe256 omega = ref_fr_pow(g5_m, exp_n);
            bm_zk_fe256 cur = kRefFrR;
            for (uint64_t i = 0ull; i < (n >> 1); i++) {
                s->ntt_tw[i] = cur;
                cur = ref_fr_mul(cur, omega);
            }
            pair->bytes = 2.0 * (double)bytes;
            pair->flops = 0.0;
        } else if (kind == ZKVS_GPU_MSM || kind == ZKVS_HETERO_MSM) {
            const size_t sc_bytes = (size_t)(n * 32ull);
            const size_t pt_bytes = (size_t)(n * 64ull);
            const uint32_t c = ref_msm_pick_c(n);
            const uint32_t n_win = (255u + c - 1u) / c;
            const uint32_t n_bkt = 1u << (c - 1u);
            s->msm_c = c;
            s->msm_n_win = n_win;
            s->msm_n_bkt = n_bkt;
            s->ours_a =
                [g_zkvs_dev newBufferWithLength:sc_bytes
                                        options:MTLResourceStorageModeShared];
            s->ours_b =
                [g_zkvs_dev newBufferWithLength:pt_bytes
                                        options:MTLResourceStorageModeShared];
            s->base_a = (bm_zk_fe256 *)malloc(sc_bytes);
            s->base_pts = (bm_zk_g1_affine *)malloc(pt_bytes);
            s->base_pts_mont = (bm_zk_g1_affine *)malloc(pt_bytes);
            s->base_digits =
                (int16_t *)malloc((size_t)((uint64_t)n_win * n) * sizeof(int16_t));
            s->base_buckets = (ref_xyzz *)malloc(
                (size_t)((uint64_t)n_win * n_bkt) * sizeof(ref_xyzz));
            s->base_win_sums =
                (ref_xyzz *)malloc((size_t)n_win * sizeof(ref_xyzz));
            if (s->ours_a == nil || s->ours_b == nil || s->base_a == NULL ||
                s->base_pts == NULL || s->base_pts_mont == NULL ||
                s->base_digits == NULL || s->base_buckets == NULL ||
                s->base_win_sums == NULL) {
                zkvs_release(s);
                snprintf(message, message_size, "msm buffer alloc failed");
                return BM_ERR_MEMORY;
            }
            dispatch_queue_t q =
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(ZKVS_CPU_THREADS, q, ^(size_t tid) {
                const uint64_t lo = (n * (uint64_t)tid) / ZKVS_CPU_THREADS;
                const uint64_t hi =
                    (n * ((uint64_t)tid + 1ull)) / ZKVS_CPU_THREADS;
                uint64_t rng = 0x2F011404ull + n + (uint64_t)tid * 9973ull;
                for (uint64_t i = lo; i < hi; i++) {
                    s->base_a[i] = zkvs_rand_fr(&rng);
                }
            });
            if (!zkvs_fill_valid_g1_points(s->base_pts, n, 0x2F011405ull + n)) {
                zkvs_release(s);
                snprintf(message, message_size, "g1 point generation oom");
                return BM_ERR_MEMORY;
            }
            memcpy(s->ours_a.contents, s->base_a, sc_bytes);
            memcpy(s->ours_b.contents, s->base_pts, pt_bytes);
            pair->bytes = (double)sc_bytes + (double)pt_bytes + 64.0;
            pair->flops = 0.0;
        } else {
            // ZKVS_HETERO_MERKLE
            const size_t bytes = (size_t)(n * 32ull);
            const size_t half_b =
                (size_t)((n > 1ull ? (n >> 1) : 1ull) * 32ull);
            const size_t qtr_b =
                (size_t)((n > 3ull ? (n >> 2) : 1ull) * 32ull);
            s->ours_a =
                [g_zkvs_dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
            s->base_a = (bm_zk_fe256 *)malloc(bytes);
            s->base_scratch = (bm_zk_fe256 *)malloc(half_b);
            s->base_merkle_b = (bm_zk_fe256 *)malloc(qtr_b);
            if (s->ours_a == nil || s->base_a == NULL ||
                s->base_scratch == NULL || s->base_merkle_b == NULL) {
                zkvs_release(s);
                snprintf(message, message_size, "merkle buffer alloc failed");
                return BM_ERR_MEMORY;
            }
            dispatch_queue_t q =
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(ZKVS_CPU_THREADS, q, ^(size_t tid) {
                const uint64_t lo = (n * (uint64_t)tid) / ZKVS_CPU_THREADS;
                const uint64_t hi =
                    (n * ((uint64_t)tid + 1ull)) / ZKVS_CPU_THREADS;
                uint64_t rng = 0x2F011406ull + n + (uint64_t)tid * 9973ull;
                for (uint64_t i = lo; i < hi; i++) {
                    s->base_a[i] = zkvs_rand_fr(&rng);
                }
            });
            memcpy(s->ours_a.contents, s->base_a, bytes);
            ref_grain gr;
            ref_grain_init(&gr);
            for (int k = 0; k < 8; k++) {
                for (int j = 0; j < 3; j++) {
                    s->p2_ext[k][j] = ref_grain_fe_mont(&gr);
                }
            }
            for (int k = 0; k < 56; k++) {
                s->p2_int[k] = ref_grain_fe_mont(&gr);
            }
            pair->bytes = (double)bytes + 32.0;
            pair->flops = 0.0;
        }

        // Trial all baseline candidates and pick the fastest (by shown_4g).
        zkvs_cand_spec cands[ZKVS_MAX_CANDS];
        int ncands = 0;
        if (kind == ZKVS_HETERO_FR_MUL) {
            cands[ncands++] = (zkvs_cand_spec){ZK_GCD_FR_MUL_10C, "gcd.fr_mul.10c"};
            cands[ncands++] = (zkvs_cand_spec){ZK_CPU_FR_MUL_1T, "cpu.fr_mul.1t"};
        } else if (kind == ZKVS_HETERO_FR_INV) {
            cands[ncands++] = (zkvs_cand_spec){ZK_GCD_FR_INV_10C, "gcd.fr_inv.10c"};
            cands[ncands++] = (zkvs_cand_spec){ZK_CPU_FR_INV_1T, "cpu.fr_inv.1t"};
        } else if (kind == ZKVS_HETERO_NTT) {
            cands[ncands++] = (zkvs_cand_spec){ZK_GCD_NTT_10C, "gcd.ntt.10c"};
            cands[ncands++] = (zkvs_cand_spec){ZK_CPU_NTT_1T, "cpu.ntt.1t"};
        } else if (kind == ZKVS_GPU_MSM || kind == ZKVS_HETERO_MSM) {
            cands[ncands++] = (zkvs_cand_spec){ZK_GCD_PIPP_10C, "gcd.pipp.10c"};
            cands[ncands++] = (zkvs_cand_spec){ZK_CPU_PIPP_1T, "cpu.pipp.1t"};
        } else {
            cands[ncands++] =
                (zkvs_cand_spec){ZK_GCD_MERKLE_10C, "gcd.p2merkle.10c"};
            cands[ncands++] =
                (zkvs_cand_spec){ZK_CPU_MERKLE_1T, "cpu.p2merkle.1t"};
        }

        double best_shown = INFINITY;
        int best_idx = 0;
        size_t tpos = 0u;
        pair->trials[0] = '\0';
        for (int i = 0; i < ncands; i++) {
            const double med = zkvs_trial_cand(s, cands[i].id);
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
            st = zkvs_run_ours_once(s);
            if (st != BM_OK) {
                zkvs_release(s);
                snprintf(message, message_size, "ours run failed: %s",
                         bm_status_str(st));
                return st;
            }
        }
        st = zkvs_run_base_cand(s, s->base_cand);
        if (st != BM_OK) {
            zkvs_release(s);
            snprintf(message, message_size, "base run failed: %s",
                     bm_status_str(st));
            return st;
        }

        pair->check_pass[VS_OURS] = zkvs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
        pair->check_pass[VS_BASE] = zkvs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        pair->state = s;
        pair->sample = zkvs_sample;
        pair->release = zkvs_release;
        pair->calls = 1u;
        return BM_OK;
    }
}
