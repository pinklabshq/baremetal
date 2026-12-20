// SPDX-License-Identifier: Apache-2.0
//
// bm vs head-to-head cases for the RNS-CKKS/BFV/BGV homomorphic encryption
// engine:
//   1. hom.hetero.rns_ntt.u64   (HETERO Metal + 10-core CPU batched 64-bit
//                                Harvey negacyclic RNS-NTT fwd+inv vs
//                                zero-malloc 10-core GCD Harvey NTT)
//   2. gpu.hom.bconv.u64        (single-CB Metal exact 128-bit centered HPS
//                                FastBConv vs zero-malloc 10-core GCD FastBConv)
//   3. hom.hetero.mul_relin.u64 (HETERO Metal + 10-core CPU fused RLWE
//                                mul_relin + rescale vs zero-malloc 10-core GCD)
//   4. hom.hetero.rotate.u64    (HETERO Metal + 10-core CPU Galois automorphism
//                                + key-switch vs zero-malloc 10-core GCD)
//   5. gpu.hom.eval_poly.u64    (single-CB Metal Paterson-Stockmeyer encrypted
//                                Chebyshev EvalPoly vs zero-malloc 10-core GCD)
//   6. hom.hetero.bsgs_matvec.u64 (HETERO Metal + 10-core CPU hoisted Halevi-
//                                  Shoup BSGS matvec vs zero-malloc 10-core GCD
//                                  with Accelerate vDSP_fft_zopD CKKS encode)
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/hom.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define HVS_THREADS 10u
#define HVS_MAX_RAM_BYTES (6ull << 30)
#define HVS_SEED 0x484F4D454E430001ull

typedef enum hvs_kind {
    HK_NTT = 0,
    HK_BCONV,
    HK_MUL_RELIN,
    HK_ROTATE,
    HK_EVAL_POLY,
    HK_BSGS
} hvs_kind;

static id<MTLDevice> g_hvs_dev;
static id<MTLCommandQueue> g_hvs_q;

static bm_status hvs_open_metal(char *msg, size_t msz)
{
    if (g_hvs_dev != nil) return BM_OK;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(msg, msz, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (q == nil) {
        snprintf(msg, msz, "Metal refused command queue");
        return BM_ERR_METAL;
    }
    g_hvs_dev = dev;
    g_hvs_q = q;
    return BM_OK;
}

static inline uint64_t hvs_sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static void *hvs_alloc64(size_t bytes)
{
    void *p = NULL;
    size_t n = bytes > 64u ? ((bytes + 63u) & ~(size_t)63u) : 64u;
    if (posix_memalign(&p, 64u, n) != 0) return NULL;
    memset(p, 0, n);
    return p;
}

static id<MTLBuffer> hvs_make_mtl(size_t bytes)
{
    size_t n = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> b = [g_hvs_dev newBufferWithLength:n
                                             options:MTLResourceStorageModeShared];
    if (b != nil) memset(b.contents, 0, n);
    return b;
}

// ---------------------------------------------------------------------------
// Standalone 64/128-bit Modular Arithmetic (Independent 10-Core GCD Baseline)
// ---------------------------------------------------------------------------

typedef unsigned __int128 hvs_u128;

static inline uint32_t hvs_log2(uint32_t n)
{
    uint32_t k = 0u;
    while ((1u << k) < n) k++;
    return k;
}

static inline uint32_t hvs_bitrev(uint32_t x, uint32_t bits)
{
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < bits; i++) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

static inline uint64_t hvs_add_mod(uint64_t a, uint64_t b, uint64_t q)
{
    uint64_t s = a + b;
    return (s >= q) ? (s - q) : s;
}

static inline uint64_t hvs_sub_mod(uint64_t a, uint64_t b, uint64_t q)
{
    return (a >= b) ? (a - b) : (a + q - b);
}

static inline uint64_t hvs_shoup_precomp(uint64_t w, uint64_t q)
{
    return (uint64_t)(((hvs_u128)w << 64) / q);
}

static inline uint64_t hvs_mul_shoup_lazy(uint64_t a, uint64_t w, uint64_t ws,
                                          uint64_t q)
{
    uint64_t t = (uint64_t)(((hvs_u128)a * ws) >> 64);
    return a * w - t * q;
}

static inline uint64_t hvs_mul_shoup(uint64_t a, uint64_t w, uint64_t ws,
                                     uint64_t q)
{
    uint64_t r = hvs_mul_shoup_lazy(a, w, ws, q);
    return (r >= q) ? (r - q) : r;
}

static inline uint64_t hvs_mul_mod_exact(uint64_t a, uint64_t b, uint64_t q)
{
    return (uint64_t)(((hvs_u128)a * b) % q);
}

static uint64_t hvs_pow_mod(uint64_t a, uint64_t e, uint64_t q)
{
    uint64_t r = 1ull;
    a %= q;
    while (e > 0ull) {
        if (e & 1ull) r = hvs_mul_mod_exact(r, a, q);
        a = hvs_mul_mod_exact(a, a, q);
        e >>= 1;
    }
    return r;
}

static uint64_t hvs_inv_mod(uint64_t a, uint64_t q)
{
    return hvs_pow_mod(a, q - 2ull, q);
}

static inline uint64_t hvs_barrett_u128(hvs_u128 x, uint64_t q, uint64_t mu,
                                        uint32_t sm1, uint32_t shhi)
{
    uint64_t lo = (uint64_t)x;
    uint64_t hi = (uint64_t)(x >> 64);
    uint64_t xh = (hi << shhi) | (lo >> sm1);
    uint64_t qh = (uint64_t)(((hvs_u128)xh * mu) >> 64);
    uint64_t r = lo - qh * q;
    if (r >= q) r -= q;
    if (r >= q) r -= q;
    return r;
}

static inline uint64_t hvs_mul_barrett(uint64_t a, uint64_t b, uint64_t q,
                                       uint64_t mu, uint32_t sm1, uint32_t shhi)
{
    return hvs_barrett_u128((hvs_u128)a * b, q, mu, sm1, shhi);
}

static inline uint64_t hvs_mod_u64_barrett(uint64_t a, uint64_t q, uint64_t mu,
                                           uint32_t sm1)
{
    uint64_t qh = (uint64_t)(((hvs_u128)a * mu) >> 64) >> sm1;
    uint64_t r = a - qh * q;
    return (r >= q) ? (r - q) : r;
}

static uint64_t hvs_find_psi(uint64_t q, uint32_t n)
{
    const uint64_t two_n = (uint64_t)n << 1;
    const uint64_t exp = (q - 1ull) / two_n;
    for (uint64_t g = 2ull; g < q; g++) {
        uint64_t cand = hvs_pow_mod(g, exp, q);
        if (cand != 1ull && hvs_pow_mod(cand, (uint64_t)n, q) == q - 1ull) {
            return cand;
        }
    }
    return 0ull;
}

typedef struct hvs_bconv_plan {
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
    uint64_t m_mat[BM_HOM_MAX_Q_LIMBS * BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t g_inv[BM_HOM_MAX_Q_LIMBS * BM_HOM_MAX_Q_LIMBS];
} hvs_bconv_plan;

typedef struct hvs_ctx {
    uint32_t N, lg_n, L, K, M, dnum, alpha;
    uint64_t primes[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t mu[BM_HOM_MAX_TOTAL_LIMBS];
    uint32_t sm1[BM_HOM_MAX_TOTAL_LIMBS];
    uint32_t shhi[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t r64[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t r64_sh[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t frac63[BM_HOM_MAX_TOTAL_LIMBS];
    uint32_t qlz[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t n_inv[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t n_inv_sh[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t n_inv_psi[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t n_inv_psi_sh[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t *tw_fwd, *tw_fwd_sh, *tw_inv, *tw_inv_sh;
    uint64_t rescale_inv[BM_HOM_MAX_Q_LIMBS * BM_HOM_MAX_Q_LIMBS];
    uint64_t rescale_inv_sh[BM_HOM_MAX_Q_LIMBS * BM_HOM_MAX_Q_LIMBS];
    uint64_t p_inv_q[BM_HOM_MAX_Q_LIMBS];
    uint64_t p_inv_q_sh[BM_HOM_MAX_Q_LIMBS];
    // Prebuilt ModUp/ModDown plans indexed by [level][digit] (zero setup in loop!)
    hvs_bconv_plan *modup_plans;   // (L + 1) * dnum
    hvs_bconv_plan *moddown_plans; // (L + 1)
    hvs_bconv_plan direct_bconv;
} hvs_ctx;

static void hvs_init_bconv_indexed(const hvs_ctx *C, const uint32_t *src_idx,
                                   uint32_t sc, const uint32_t *dst_idx,
                                   uint32_t dc, hvs_bconv_plan *P)
{
    memset(P, 0, sizeof *P);
    P->src_count = sc;
    P->dst_count = dc;
    for (uint32_t i = 0u; i < sc; i++) {
        uint32_t si = src_idx[i];
        uint64_t qi = C->primes[si];
        P->src_q[i] = qi;
        P->src_mu[i] = C->mu[si];
        P->src_sm1[i] = C->sm1[si];
        P->src_shhi[i] = C->shhi[si];
        P->src_frac[i] = C->frac63[si];
        P->src_lz[i] = C->qlz[si];
        uint64_t qhat = 1ull;
        for (uint32_t j = 0u; j < sc; j++) {
            if (j == i) continue;
            qhat = hvs_mul_mod_exact(qhat, C->primes[src_idx[j]] % qi, qi);
        }
        uint64_t inv = hvs_inv_mod(qhat, qi);
        P->qhat_inv[i] = inv;
        P->qhat_inv_sh[i] = hvs_shoup_precomp(inv, qi);
        for (uint32_t j = 0u; j < i; j++) {
            P->g_inv[j * sc + i] =
                hvs_inv_mod(C->primes[src_idx[j]] % qi, qi);
        }
    }
    for (uint32_t k = 0u; k < dc; k++) {
        uint32_t dk = dst_idx[k];
        uint64_t pk = C->primes[dk];
        P->dst_p[k] = pk;
        P->dst_mu[k] = C->mu[dk];
        P->dst_sm1[k] = C->sm1[dk];
        P->dst_shhi[k] = C->shhi[dk];
        P->dst_r64[k] = C->r64[dk];
        P->dst_r64_sh[k] = C->r64_sh[dk];
        uint64_t qprod = 1ull;
        for (uint32_t i = 0u; i < sc; i++) {
            qprod = hvs_mul_mod_exact(qprod, P->src_q[i] % pk, pk);
        }
        P->q_prod_mod_dst[k] = qprod;
        for (uint32_t i = 0u; i < sc; i++) {
            uint64_t qhat = 1ull;
            for (uint32_t j = 0u; j < sc; j++) {
                if (j == i) continue;
                qhat = hvs_mul_mod_exact(qhat, P->src_q[j] % pk, pk);
            }
            P->m_mat[i * dc + k] = qhat;
        }
    }
}

static void hvs_ctx_free(hvs_ctx *C)
{
    free(C->tw_fwd);
    free(C->tw_fwd_sh);
    free(C->tw_inv);
    free(C->tw_inv_sh);
    free(C->modup_plans);
    free(C->moddown_plans);
    memset(C, 0, sizeof *C);
}

static int hvs_ctx_init(hvs_ctx *C, const bm_hom_context *hom, int need_ks,
                        int need_direct_bconv)
{
    memset(C, 0, sizeof *C);
    C->N = bm_hom_context_ring_dim(hom);
    C->lg_n = hvs_log2(C->N);
    C->L = bm_hom_context_q_count(hom);
    C->K = bm_hom_context_p_count(hom);
    C->M = C->L + C->K;
    C->dnum = bm_hom_context_dnum(hom);
    C->alpha = bm_hom_context_digit_size(hom);

    const size_t tw_n = (size_t)C->M * C->N;
    C->tw_fwd = (uint64_t *)hvs_alloc64(tw_n * 8u);
    C->tw_fwd_sh = (uint64_t *)hvs_alloc64(tw_n * 8u);
    C->tw_inv = (uint64_t *)hvs_alloc64(tw_n * 8u);
    C->tw_inv_sh = (uint64_t *)hvs_alloc64(tw_n * 8u);
    if (!C->tw_fwd || !C->tw_fwd_sh || !C->tw_inv || !C->tw_inv_sh) {
        hvs_ctx_free(C);
        return 0;
    }

    for (uint32_t m = 0u; m < C->M; m++) {
        uint64_t q = bm_hom_context_prime(hom, m);
        C->primes[m] = q;
        uint32_t lz = (uint32_t)__builtin_clzll(q);
        uint32_t bits = 64u - lz;
        C->qlz[m] = lz;
        C->sm1[m] = bits - 1u;
        C->shhi[m] = 65u - bits;
        C->mu[m] = (uint64_t)((((hvs_u128)1 << (bits + 63u)) / q));
        uint64_t r64 = (uint64_t)(((hvs_u128)1 << 64) % q);
        C->r64[m] = r64;
        C->r64_sh[m] = hvs_shoup_precomp(r64, q);
        C->frac63[m] = (uint64_t)((((hvs_u128)1 << 127) / (q << lz)));

        uint64_t psi = hvs_find_psi(q, C->N);
        uint64_t psi_inv = hvs_inv_mod(psi, q);
        uint64_t ninv = hvs_inv_mod(C->N, q);
        C->n_inv[m] = ninv;
        C->n_inv_sh[m] = hvs_shoup_precomp(ninv, q);
        uint64_t nip = hvs_mul_mod_exact(ninv, hvs_pow_mod(psi_inv, C->N >> 1, q), q);
        C->n_inv_psi[m] = nip;
        C->n_inv_psi_sh[m] = hvs_shoup_precomp(nip, q);

        uint64_t *tf = C->tw_fwd + (size_t)m * C->N;
        uint64_t *tfs = C->tw_fwd_sh + (size_t)m * C->N;
        uint64_t *ti = C->tw_inv + (size_t)m * C->N;
        uint64_t *tis = C->tw_inv_sh + (size_t)m * C->N;
        uint64_t p_fwd = 1ull, p_inv = 1ull;
        for (uint32_t k = 0u; k < C->N; k++) {
            uint32_t r = hvs_bitrev(k, C->lg_n);
            tf[r] = p_fwd;
            tfs[r] = hvs_shoup_precomp(p_fwd, q);
            ti[r] = p_inv;
            tis[r] = hvs_shoup_precomp(p_inv, q);
            p_fwd = hvs_mul_mod_exact(p_fwd, psi, q);
            p_inv = hvs_mul_mod_exact(p_inv, psi_inv, q);
        }
    }
    for (uint32_t top = 1u; top < C->L; top++) {
        uint64_t qt = C->primes[top];
        for (uint32_t j = 0u; j < top; j++) {
            uint64_t qj = C->primes[j];
            uint64_t inv = hvs_inv_mod(qt % qj, qj);
            C->rescale_inv[top * C->L + j] = inv;
            C->rescale_inv_sh[top * C->L + j] = hvs_shoup_precomp(inv, qj);
        }
    }
    for (uint32_t j = 0u; j < C->L; j++) {
        uint64_t qj = C->primes[j];
        uint64_t pprod = 1ull;
        for (uint32_t k = 0u; k < C->K; k++) {
            pprod = hvs_mul_mod_exact(pprod, C->primes[C->L + k] % qj, qj);
        }
        uint64_t pinv = (C->K > 0u) ? hvs_inv_mod(pprod, qj) : 1ull;
        C->p_inv_q[j] = pinv;
        C->p_inv_q_sh[j] = hvs_shoup_precomp(pinv, qj);
    }

    if (need_direct_bconv) {
        uint32_t si[32], di[32];
        for (uint32_t i = 0u; i < C->L; i++) si[i] = i;
        for (uint32_t k = 0u; k < C->K; k++) di[k] = C->L + k;
        hvs_init_bconv_indexed(C, si, C->L, di, C->K, &C->direct_bconv);
    }
    if (need_ks && C->K > 0u) {
        C->modup_plans = (hvs_bconv_plan *)calloc((size_t)(C->L + 1u) * C->dnum,
                                                  sizeof(hvs_bconv_plan));
        C->moddown_plans = (hvs_bconv_plan *)calloc((size_t)(C->L + 1u),
                                                    sizeof(hvs_bconv_plan));
        if (!C->modup_plans || !C->moddown_plans) {
            hvs_ctx_free(C);
            return 0;
        }
        uint32_t p_idx[32];
        for (uint32_t k = 0u; k < C->K; k++) p_idx[k] = C->L + k;
        for (uint32_t lv = 1u; lv <= C->L; lv++) {
            uint32_t q_idx[32];
            for (uint32_t j = 0u; j < lv; j++) q_idx[j] = j;
            hvs_init_bconv_indexed(C, p_idx, C->K, q_idx, lv,
                                   &C->moddown_plans[lv]);
            uint32_t ad = (lv + C->alpha - 1u) / C->alpha;
            for (uint32_t d = 0u; d < ad; d++) {
                uint32_t d0 = d * C->alpha;
                uint32_t d1 = d0 + C->alpha;
                if (d1 > lv) d1 = lv;
                uint32_t si[32], di[64];
                uint32_t sc = d1 - d0, dc = 0u;
                for (uint32_t i = 0u; i < sc; i++) si[i] = d0 + i;
                for (uint32_t j = 0u; j < lv; j++) {
                    if (j < d0 || j >= d1) di[dc++] = j;
                }
                for (uint32_t k = 0u; k < C->K; k++) di[dc++] = C->L + k;
                hvs_init_bconv_indexed(C, si, sc, di, dc,
                                       &C->modup_plans[(size_t)lv * C->dnum + d]);
            }
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Standalone 10-Core GCD Harvey NTT, 128-bit HPS/Garner FastBConv, & Rescale
// ---------------------------------------------------------------------------

static void hvs_ntt_fwd_poly(const hvs_ctx *C, uint32_t pi, uint64_t *a)
{
    const uint32_t n = C->N;
    const uint64_t q = C->primes[pi];
    const uint64_t q2 = q << 1;
    const uint64_t *tw = C->tw_fwd + (size_t)pi * n;
    const uint64_t *tws = C->tw_fwd_sh + (size_t)pi * n;
    for (uint32_t i = 0u; i < n; i++) {
        if (a[i] >= q) a[i] = hvs_mod_u64_barrett(a[i], q, C->mu[pi], C->sm1[pi]);
    }
    for (uint32_t m = 1u, t = n >> 1; m < n; m <<= 1, t >>= 1) {
        const uint32_t step = t << 1;
        for (uint32_t i = 0u; i < m; i++) {
            const uint64_t w = tw[m + i];
            const uint64_t ws = tws[m + i];
            uint64_t *x = a + (size_t)i * step;
            uint64_t *y = x + t;
            for (uint32_t j = 0u; j < t; j++) {
                uint64_t u = x[j];
                if (u >= q2) u -= q2;
                uint64_t v = hvs_mul_shoup_lazy(y[j], w, ws, q);
                x[j] = u + v;
                y[j] = u + q2 - v;
            }
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint64_t v = a[i];
        if (v >= q2) v -= q2;
        if (v >= q) v -= q;
        a[i] = v;
    }
}

static void hvs_ntt_inv_poly(const hvs_ctx *C, uint32_t pi, uint64_t *a)
{
    const uint32_t n = C->N;
    const uint64_t q = C->primes[pi];
    const uint64_t q2 = q << 1;
    const uint64_t *tw = C->tw_inv + (size_t)pi * n;
    const uint64_t *tws = C->tw_inv_sh + (size_t)pi * n;
    for (uint32_t i = 0u; i < n; i++) {
        if (a[i] >= q) a[i] = hvs_mod_u64_barrett(a[i], q, C->mu[pi], C->sm1[pi]);
    }
    for (uint32_t m = n >> 1, t = 1u; m > 1u; m >>= 1, t <<= 1) {
        const uint32_t step = t << 1;
        for (uint32_t i = 0u; i < m; i++) {
            const uint64_t w = tw[m + i];
            const uint64_t ws = tws[m + i];
            uint64_t *x = a + (size_t)i * step;
            uint64_t *y = x + t;
            for (uint32_t j = 0u; j < t; j++) {
                uint64_t u = x[j], v = y[j];
                uint64_t s = u + v;
                if (s >= q2) s -= q2;
                x[j] = s;
                y[j] = hvs_mul_shoup_lazy(u + q2 - v, w, ws, q);
            }
        }
    }
    const uint32_t h = n >> 1;
    const uint64_t ni = C->n_inv[pi], nis = C->n_inv_sh[pi];
    const uint64_t nip = C->n_inv_psi[pi], nips = C->n_inv_psi_sh[pi];
    for (uint32_t j = 0u; j < h; j++) {
        uint64_t u = a[j], v = a[j + h];
        a[j] = hvs_mul_shoup(u + v, ni, nis, q);
        a[j + h] = hvs_mul_shoup(u + q2 - v, nip, nips, q);
    }
}

static void hvs_gcd_ntt(const hvs_ctx *C, const uint64_t *in, uint64_t *out,
                        uint32_t batch, uint32_t limb_start,
                        uint32_t limb_count, int inverse)
{
    const uint32_t total = batch * limb_count;
    const uint32_t nt = total < HVS_THREADS ? total : HVS_THREADS;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(nt, dq, ^(size_t t) {
        const uint32_t f0 = (uint32_t)((t * total) / nt);
        const uint32_t f1 = (uint32_t)(((t + 1u) * total) / nt);
        for (uint32_t f = f0; f < f1; f++) {
            const uint32_t pi = limb_start + (f % limb_count);
            uint64_t *dst = out + (size_t)f * C->N;
            if (dst != in + (size_t)f * C->N) {
                memcpy(dst, in + (size_t)f * C->N, (size_t)C->N * 8u);
            }
            if (inverse) hvs_ntt_inv_poly(C, pi, dst);
            else hvs_ntt_fwd_poly(C, pi, dst);
        }
    });
}

static void hvs_bconv_garner_centered(const hvs_bconv_plan *P, const uint64_t *a,
                                      uint64_t *dst_vals)
{
    const uint32_t L = P->src_count;
    const uint32_t K = P->dst_count;
    uint64_t c[32];
    for (uint32_t i = 0u; i < L; i++) {
        uint64_t qi = P->src_q[i];
        uint64_t x = a[i];
        for (uint32_t j = 0u; j < i; j++) {
            uint64_t cj = c[j];
            if (cj >= qi) cj = hvs_mod_u64_barrett(cj, qi, P->src_mu[i], P->src_sm1[i]);
            uint64_t d = hvs_sub_mod(x, cj, qi);
            x = hvs_mul_barrett(d, P->g_inv[j * L + i], qi, P->src_mu[i],
                                P->src_sm1[i], P->src_shhi[i]);
        }
        c[i] = x;
    }
    int is_neg = 0;
    for (uint32_t i = L; i > 0u; i--) {
        uint64_t hq = (P->src_q[i - 1u] - 1ull) >> 1;
        if (c[i - 1u] > hq) {
            is_neg = 1;
            break;
        }
        if (c[i - 1u] < hq) break;
    }
    for (uint32_t k = 0u; k < K; k++) {
        uint64_t pk = P->dst_p[k], muk = P->dst_mu[k];
        uint32_t sm1k = P->dst_sm1[k], shhik = P->dst_shhi[k];
        uint64_t acc = c[L - 1u];
        if (acc >= pk) acc = hvs_mod_u64_barrett(acc, pk, muk, sm1k);
        for (uint32_t i = L - 1u; i > 0u; i--) {
            uint64_t qp = P->src_q[i - 1u];
            if (qp >= pk) qp = hvs_mod_u64_barrett(qp, pk, muk, sm1k);
            acc = hvs_mul_barrett(acc, qp, pk, muk, sm1k, shhik);
            uint64_t cv = c[i - 1u];
            if (cv >= pk) cv = hvs_mod_u64_barrett(cv, pk, muk, sm1k);
            acc = hvs_add_mod(acc, cv, pk);
        }
        if (is_neg) acc = hvs_sub_mod(acc, P->q_prod_mod_dst[k], pk);
        dst_vals[k] = acc;
    }
}

static void hvs_bconv_coeff_centered(const hvs_bconv_plan *P, const uint64_t *a,
                                     uint64_t *dst_vals)
{
    const uint32_t L = P->src_count;
    const uint32_t K = P->dst_count;
    uint64_t xi[32];
    hvs_u128 fsum = (hvs_u128)1u << 62; // +0.5 for exact centered reduction
    int all_zero = 1;
    for (uint32_t i = 0u; i < L; i++) {
        uint64_t ai = a[i];
        if (ai != 0ull) all_zero = 0;
        uint64_t x = hvs_mul_shoup(ai, P->qhat_inv[i], P->qhat_inv_sh[i],
                                   P->src_q[i]);
        xi[i] = x;
        fsum += (((hvs_u128)x << P->src_lz[i]) * P->src_frac[i]) >> 64;
    }
    const uint64_t mask63 = ((uint64_t)1ull << 63) - 1ull;
    const uint64_t guard = ((uint64_t)1ull << 63) - (uint64_t)(2u * L + 2u);
    if (!all_zero && ((uint64_t)fsum & mask63) >= guard) {
        hvs_bconv_garner_centered(P, a, dst_vals);
        return;
    }
    const uint64_t v_eff = all_zero ? 0ull : (uint64_t)(fsum >> 63);
    for (uint32_t k = 0u; k < K; k++) {
        uint64_t pk = P->dst_p[k];
        hvs_u128 acc = 0;
        for (uint32_t i = 0u; i < L; i++) {
            acc += (hvs_u128)xi[i] * P->m_mat[i * K + k];
        }
        uint64_t hi = (uint64_t)(acc >> 64);
        uint64_t lo = (uint64_t)acc;
        uint64_t s = hvs_mod_u64_barrett(lo, pk, P->dst_mu[k], P->dst_sm1[k]);
        if (hi != 0ull) {
            uint64_t hr = hvs_mod_u64_barrett(hi, pk, P->dst_mu[k], P->dst_sm1[k]);
            s = hvs_add_mod(s, hvs_mul_shoup(hr, P->dst_r64[k], P->dst_r64_sh[k], pk), pk);
        }
        uint64_t corr = hvs_mul_barrett(v_eff, P->q_prod_mod_dst[k], pk,
                                        P->dst_mu[k], P->dst_sm1[k], P->dst_shhi[k]);
        dst_vals[k] = hvs_sub_mod(s, corr, pk);
    }
}

static void hvs_gcd_bconv_centered(const hvs_ctx *C, const hvs_bconv_plan *P,
                                   const uint64_t *in, uint32_t in_stride_l,
                                   uint32_t in_l0, uint64_t *out,
                                   uint32_t out_stride_l, uint32_t batch)
{
    const uint32_t N = C->N;
    const uint32_t L = P->src_count;
    const uint32_t K = P->dst_count;
    const uint32_t total = batch * N;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(HVS_THREADS, dq, ^(size_t t) {
        const uint32_t i0 = (uint32_t)((t * total) / HVS_THREADS);
        const uint32_t i1 = (uint32_t)(((t + 1u) * total) / HVS_THREADS);
        uint64_t av[32], dv[64];
        for (uint32_t idx = i0; idx < i1; idx++) {
            const uint32_t b = idx / N;
            const uint32_t c = idx % N;
            const uint64_t *src = in + (size_t)b * in_stride_l * N;
            for (uint32_t i = 0u; i < L; i++) {
                uint64_t v = src[(size_t)(in_l0 + i) * N + c];
                if (v >= P->src_q[i]) {
                    v = hvs_mod_u64_barrett(v, P->src_q[i], P->src_mu[i],
                                            P->src_sm1[i]);
                }
                av[i] = v;
            }
            hvs_bconv_coeff_centered(P, av, dv);
            uint64_t *dst = out + (size_t)b * out_stride_l * N;
            for (uint32_t k = 0u; k < K; k++) dst[(size_t)k * N + c] = dv[k];
        }
    });
}

static void hvs_gcd_rescale_centered(const hvs_ctx *C, const uint64_t *in,
                                     uint64_t *out, uint64_t *top_buf,
                                     uint32_t batch, uint32_t level)
{
    const uint32_t N = C->N;
    const uint32_t top = level - 1u;
    const uint64_t qtop = C->primes[top];
    const uint64_t htop = (qtop - 1ull) >> 1;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    // 1. INTT top limb of each batch item (+ centered shift htop)
    uint32_t nt1 = batch < HVS_THREADS ? batch : HVS_THREADS;
    dispatch_apply(nt1, dq, ^(size_t t) {
        uint32_t b0 = (uint32_t)((t * batch) / nt1);
        uint32_t b1 = (uint32_t)(((t + 1u) * batch) / nt1);
        for (uint32_t b = b0; b < b1; b++) {
            uint64_t *tp = top_buf + (size_t)b * N;
            memcpy(tp, in + ((size_t)b * level + top) * N, (size_t)N * 8u);
            hvs_ntt_inv_poly(C, top, tp);
            for (uint32_t i = 0u; i < N; i++) tp[i] = hvs_add_mod(tp[i], htop, qtop);
        }
    });
    // 2. For each limb j < top: reduce top_buf mod qj, NTT, (in[j] - top_ntt) * qtop^-1
    const uint32_t total = batch * top;
    uint32_t nt2 = total < HVS_THREADS ? total : HVS_THREADS;
    dispatch_apply(nt2, dq, ^(size_t t) {
        uint32_t f0 = (uint32_t)((t * total) / nt2);
        uint32_t f1 = (uint32_t)(((t + 1u) * total) / nt2);
        for (uint32_t f = f0; f < f1; f++) {
            uint32_t b = f / top;
            uint32_t j = f % top;
            uint64_t qj = C->primes[j];
            uint64_t muj = C->mu[j];
            uint32_t smj = C->sm1[j];
            uint64_t hmod = hvs_mod_u64_barrett(htop, qj, muj, smj);
            const uint64_t *tp = top_buf + (size_t)b * N;
            const uint64_t *src = in + ((size_t)b * level + j) * N;
            uint64_t *dst = out + ((size_t)b * top + j) * N;
            for (uint32_t i = 0u; i < N; i++) {
                uint64_t v = hvs_mod_u64_barrett(tp[i], qj, muj, smj);
                dst[i] = hvs_sub_mod(v, hmod, qj);
            }
            hvs_ntt_fwd_poly(C, j, dst);
            uint64_t inv = C->rescale_inv[top * C->L + j];
            uint64_t invs = C->rescale_inv_sh[top * C->L + j];
            for (uint32_t i = 0u; i < N; i++) {
                uint64_t s = src[i];
                if (s >= qj) s = hvs_mod_u64_barrett(s, qj, muj, smj);
                dst[i] = hvs_mul_shoup(hvs_sub_mod(s, dst[i], qj), inv, invs, qj);
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Zero-Malloc 10-Core GCD Key-Switching, MulRelin, Rotate, EvalPoly, & BSGS
// ---------------------------------------------------------------------------

typedef struct hvs_ws {
    uint64_t *t0, *t1, *t2;
    uint64_t *c_coeff, *tmp_ext, *w_digits;
    uint64_t *acc0, *acc1, *p_coeff, *top_buf, *tmp_ct;
    // EvalPoly scratch
    uint64_t *ep_t1, *ep_t2, *ep_t3, *ep_t4, *ep_t8, *ep_t16;
    uint64_t *ep_leaves, *ep_p4, *ep_p8;
    // BSGS scratch
    uint64_t *bsgs_baby, *bsgs_inner, *bsgs_giant;
    // Accelerate vDSP CKKS encode workspace
    FFTSetupD vdsp_setup;
    uint32_t vdsp_lg_s;
    double *vdsp_re, *vdsp_im, *vdsp_ore, *vdsp_oim;
    double *twist_re, *twist_im;
    uint32_t *rot_q;
} hvs_ws;

static void hvs_ws_free(hvs_ws *W)
{
    free(W->t0);
    free(W->t1);
    free(W->t2);
    free(W->c_coeff);
    free(W->tmp_ext);
    free(W->w_digits);
    free(W->acc0);
    free(W->acc1);
    free(W->p_coeff);
    free(W->top_buf);
    free(W->tmp_ct);
    free(W->ep_t1);
    free(W->ep_t2);
    free(W->ep_t3);
    free(W->ep_t4);
    free(W->ep_t8);
    free(W->ep_t16);
    free(W->ep_leaves);
    free(W->ep_p4);
    free(W->ep_p8);
    free(W->bsgs_baby);
    free(W->bsgs_inner);
    free(W->bsgs_giant);
    if (W->vdsp_setup != NULL) vDSP_destroy_fftsetupD(W->vdsp_setup);
    free(W->vdsp_re);
    free(W->vdsp_im);
    free(W->vdsp_ore);
    free(W->vdsp_oim);
    free(W->twist_re);
    free(W->twist_im);
    free(W->rot_q);
    memset(W, 0, sizeof *W);
}

static int hvs_ws_init(hvs_ws *W, const hvs_ctx *C, hvs_kind kind,
                       uint32_t batch, uint32_t diag_count, uint32_t n1)
{
    memset(W, 0, sizeof *W);
    const size_t N = C->N;
    const size_t L = C->L;
    const size_t K = C->K;
    const size_t M = C->M;
    const size_t poly_b = L * N * 8u;
    const size_t ct_b = 2u * poly_b;
    const size_t act_b = M * N * 8u;

    if (kind == HK_NTT || kind == HK_BCONV) return 1;

    W->t0 = (uint64_t *)hvs_alloc64(poly_b);
    W->t1 = (uint64_t *)hvs_alloc64(poly_b);
    W->t2 = (uint64_t *)hvs_alloc64(poly_b);
    W->c_coeff = (uint64_t *)hvs_alloc64(poly_b);
    W->tmp_ext = (uint64_t *)hvs_alloc64(act_b);
    W->w_digits = (uint64_t *)hvs_alloc64((size_t)C->dnum * act_b);
    W->acc0 = (uint64_t *)hvs_alloc64(act_b);
    W->acc1 = (uint64_t *)hvs_alloc64(act_b);
    W->p_coeff = (uint64_t *)hvs_alloc64((K > 0u ? K : 1u) * N * 8u);
    W->top_buf = (uint64_t *)hvs_alloc64((size_t)(batch * 2u + 2u) * N * 8u);
    W->tmp_ct = (uint64_t *)hvs_alloc64(ct_b);
    if (!W->t0 || !W->t1 || !W->t2 || !W->c_coeff || !W->tmp_ext ||
        !W->w_digits || !W->acc0 || !W->acc1 || !W->p_coeff || !W->top_buf ||
        !W->tmp_ct) {
        hvs_ws_free(W);
        return 0;
    }

    if (kind == HK_EVAL_POLY) {
        W->ep_t1 = (uint64_t *)hvs_alloc64(ct_b);
        W->ep_t2 = (uint64_t *)hvs_alloc64(ct_b);
        W->ep_t3 = (uint64_t *)hvs_alloc64(ct_b);
        W->ep_t4 = (uint64_t *)hvs_alloc64(ct_b);
        W->ep_t8 = (uint64_t *)hvs_alloc64(ct_b);
        W->ep_t16 = (uint64_t *)hvs_alloc64(ct_b);
        W->ep_leaves = (uint64_t *)hvs_alloc64(8u * ct_b);
        W->ep_p4 = (uint64_t *)hvs_alloc64(4u * ct_b);
        W->ep_p8 = (uint64_t *)hvs_alloc64(2u * ct_b);
        if (!W->ep_t1 || !W->ep_t2 || !W->ep_t3 || !W->ep_t4 || !W->ep_t8 ||
            !W->ep_t16 || !W->ep_leaves || !W->ep_p4 || !W->ep_p8) {
            hvs_ws_free(W);
            return 0;
        }
    }
    if (kind == HK_BSGS) {
        const uint32_t n2 = (diag_count + n1 - 1u) / n1;
        const uint32_t S = C->N >> 1;
        W->bsgs_baby = (uint64_t *)hvs_alloc64((size_t)n1 * ct_b);
        W->bsgs_inner = (uint64_t *)hvs_alloc64((size_t)n2 * ct_b);
        W->bsgs_giant = (uint64_t *)hvs_alloc64((size_t)n2 * ct_b);
        W->vdsp_lg_s = C->lg_n - 1u;
        W->vdsp_setup = vDSP_create_fftsetupD(W->vdsp_lg_s, kFFTRadix2);
        W->vdsp_re = (double *)hvs_alloc64((size_t)S * 8u);
        W->vdsp_im = (double *)hvs_alloc64((size_t)S * 8u);
        W->vdsp_ore = (double *)hvs_alloc64((size_t)S * 8u);
        W->vdsp_oim = (double *)hvs_alloc64((size_t)S * 8u);
        W->twist_re = (double *)hvs_alloc64((size_t)S * 8u);
        W->twist_im = (double *)hvs_alloc64((size_t)S * 8u);
        W->rot_q = (uint32_t *)hvs_alloc64((size_t)S * 4u);
        if (!W->bsgs_baby || !W->bsgs_inner || !W->bsgs_giant ||
            !W->vdsp_setup || !W->vdsp_re || !W->vdsp_im || !W->vdsp_ore ||
            !W->vdsp_oim || !W->twist_re || !W->twist_im || !W->rot_q) {
            hvs_ws_free(W);
            return 0;
        }
        const double pi = 3.141592653589793238462643383279502884;
        const uint32_t two_n = C->N << 1;
        uint32_t p = 1u;
        for (uint32_t j = 0u; j < S; j++) {
            W->rot_q[j] = (p - 1u) >> 2;
            p = (p * 5u) & (two_n - 1u);
            double ang = (2.0 * pi * (double)j) / (double)two_n;
            W->twist_re[j] = cos(ang);
            W->twist_im[j] = sin(ang);
        }
    }
    return 1;
}

// Apple Accelerate vDSP_fft_zopD CKKS Canonical Embedding Encode (for BSGS
// plaintext diagonal preparation)
static void hvs_vdsp_ckks_encode(const hvs_ctx *C, hvs_ws *W,
                                 const double *slots_re_im, uint64_t *pt_ntt,
                                 uint32_t level, double scale)
{
    const uint32_t N = C->N;
    const uint32_t S = N >> 1;
    for (uint32_t j = 0u; j < S; j++) {
        uint32_t r = W->rot_q[j];
        W->vdsp_re[r] = slots_re_im[2u * j];
        W->vdsp_im[r] = slots_re_im[2u * j + 1u];
    }
    DSPDoubleSplitComplex in_c = {W->vdsp_re, W->vdsp_im};
    DSPDoubleSplitComplex out_c = {W->vdsp_ore, W->vdsp_oim};
    vDSP_fft_zopD(W->vdsp_setup, &in_c, 1, &out_c, 1, W->vdsp_lg_s,
                  kFFTDirection_Inverse);
    const double inv_s = 1.0 / (double)S;
    for (uint32_t k = 0u; k < S; k++) {
        double rr = W->vdsp_ore[k] * inv_s;
        double ii = W->vdsp_oim[k] * inv_s;
        double cr = W->twist_re[k];
        double ci = W->twist_im[k];
        // Multiply by zeta^{-k} = (cr, -ci)
        double m0 = (rr * cr + ii * ci) * scale;
        double m1 = (ii * cr - rr * ci) * scale;
        int64_t i0 = llround(m0);
        int64_t i1 = llround(m1);
        for (uint32_t j = 0u; j < level; j++) {
            uint64_t q = C->primes[j];
            uint64_t v0 = (i0 >= 0) ? ((uint64_t)i0 % q)
                                    : (q - ((uint64_t)(-i0) % q)) % q;
            uint64_t v1 = (i1 >= 0) ? ((uint64_t)i1 % q)
                                    : (q - ((uint64_t)(-i1) % q)) % q;
            pt_ntt[(size_t)j * N + k] = v0;
            pt_ntt[(size_t)j * N + k + S] = v1;
        }
    }
    hvs_gcd_ntt(C, pt_ntt, pt_ntt, 1u, 0u, level, 0);
}

static inline uint32_t hvs_ntt_galois_src(uint32_t k, uint32_t g, uint32_t lg_n,
                                          uint32_t mask2n)
{
    uint32_t u = hvs_bitrev(k, lg_n);
    uint32_t v = (uint32_t)((((uint64_t)(2u * u + 1u) * g) & mask2n) >> 1);
    return hvs_bitrev(v, lg_n);
}

// Zero-malloc ModUp of one NTT polynomial `c_ntt` (level limbs) -> W->w_digits
static void hvs_gcd_modup(const hvs_ctx *C, hvs_ws *W, const uint64_t *c_ntt,
                          uint32_t level)
{
    const uint32_t N = C->N;
    const uint32_t K = C->K;
    const uint32_t active_m = level + K;
    const uint32_t ad = (level + C->alpha - 1u) / C->alpha;

    // 1. INTT all level limbs of c_ntt -> W->c_coeff
    hvs_gcd_ntt(C, c_ntt, W->c_coeff, 1u, 0u, level, 1);

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    for (uint32_t d = 0u; d < ad; d++) {
        const uint32_t d0 = d * C->alpha;
        uint32_t d1 = d0 + C->alpha;
        if (d1 > level) d1 = level;
        const hvs_bconv_plan *P = &C->modup_plans[(size_t)level * C->dnum + d];
        uint64_t *w_d = W->w_digits + (size_t)d * active_m * N;

        // Copy in-digit limbs directly in NTT domain (zero-copy!)
        for (uint32_t j = d0; j < d1; j++) {
            uint64_t qj = C->primes[j];
            const uint64_t *src = c_ntt + (size_t)j * N;
            uint64_t *dst = w_d + (size_t)j * N;
            for (uint32_t i = 0u; i < N; i++) {
                dst[i] = (src[i] >= qj)
                             ? hvs_mod_u64_barrett(src[i], qj, C->mu[j],
                                                   C->sm1[j])
                             : src[i];
            }
        }
        // Centered FastBConv from [d0..d1) -> W->tmp_ext (P->dst_count limbs)
        hvs_gcd_bconv_centered(C, P, W->c_coeff, level, d0, W->tmp_ext,
                               P->dst_count, 1u);
        // Scatter + NTT extended limbs into w_d
        const uint32_t dc = P->dst_count;
        uint32_t nt = dc < HVS_THREADS ? dc : HVS_THREADS;
        dispatch_apply(nt, dq, ^(size_t t) {
            uint32_t s = (uint32_t)((t * dc) / nt);
            uint32_t e = (uint32_t)(((t + 1u) * dc) / nt);
            for (uint32_t k = s; k < e; k++) {
                uint32_t slot, pi;
                if (k < d0) {
                    slot = k;
                    pi = k;
                } else if (k < level - (d1 - d0)) {
                    slot = k + (d1 - d0);
                    pi = slot;
                } else {
                    uint32_t pk_i = k - (level - (d1 - d0));
                    slot = level + pk_i;
                    pi = C->L + pk_i;
                }
                uint64_t *dst = w_d + (size_t)slot * N;
                memcpy(dst, W->tmp_ext + (size_t)k * N, (size_t)N * 8u);
                hvs_ntt_fwd_poly(C, pi, dst);
            }
        });
    }
}

static void hvs_gcd_ks_acc(const hvs_ctx *C, hvs_ws *W, const uint64_t *evk,
                           uint32_t level, uint32_t galois_elt)
{
    const uint32_t N = C->N;
    const uint32_t active_m = level + C->K;
    const uint32_t ad = (level + C->alpha - 1u) / C->alpha;
    const uint32_t mask2n = (N << 1) - 1u;
    uint32_t nt = active_m < HVS_THREADS ? active_m : HVS_THREADS;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(nt, dq, ^(size_t t) {
        uint32_t s = (uint32_t)((t * active_m) / nt);
        uint32_t e = (uint32_t)(((t + 1u) * active_m) / nt);
        for (uint32_t slot = s; slot < e; slot++) {
            uint32_t pi = (slot < level) ? slot : (C->L + (slot - level));
            uint64_t q = C->primes[pi];
            uint64_t mu = C->mu[pi];
            uint32_t sm1 = C->sm1[pi], shhi = C->shhi[pi];
            uint64_t *o0 = W->acc0 + (size_t)slot * N;
            uint64_t *o1 = W->acc1 + (size_t)slot * N;
            if (galois_elt == 1u) {
                for (uint32_t i = 0u; i < N; i++) {
                    uint64_t s0 = 0ull, s1 = 0ull;
                    for (uint32_t d = 0u; d < ad; d++) {
                        uint64_t wv =
                            W->w_digits[((size_t)d * active_m + slot) * N + i];
                        const uint64_t *e0 =
                            evk + ((size_t)(2u * d) * C->M + pi) * N;
                        const uint64_t *e1 =
                            evk + ((size_t)(2u * d + 1u) * C->M + pi) * N;
                        s0 = hvs_add_mod(
                            s0, hvs_mul_barrett(wv, e0[i], q, mu, sm1, shhi),
                            q);
                        s1 = hvs_add_mod(
                            s1, hvs_mul_barrett(wv, e1[i], q, mu, sm1, shhi),
                            q);
                    }
                    o0[i] = s0;
                    o1[i] = s1;
                }
            } else {
                for (uint32_t i = 0u; i < N; i++) {
                    uint32_t si = hvs_ntt_galois_src(i, galois_elt, C->lg_n, mask2n);
                    uint64_t s0 = 0ull, s1 = 0ull;
                    for (uint32_t d = 0u; d < ad; d++) {
                        uint64_t wv =
                            W->w_digits[((size_t)d * active_m + slot) * N + si];
                        const uint64_t *e0 =
                            evk + ((size_t)(2u * d) * C->M + pi) * N;
                        const uint64_t *e1 =
                            evk + ((size_t)(2u * d + 1u) * C->M + pi) * N;
                        s0 = hvs_add_mod(
                            s0, hvs_mul_barrett(wv, e0[i], q, mu, sm1, shhi),
                            q);
                        s1 = hvs_add_mod(
                            s1, hvs_mul_barrett(wv, e1[i], q, mu, sm1, shhi),
                            q);
                    }
                    o0[i] = s0;
                    o1[i] = s1;
                }
            }
        }
    });
}

static void hvs_gcd_moddown(const hvs_ctx *C, hvs_ws *W, const uint64_t *acc,
                            const uint64_t *add_in, uint64_t *out,
                            uint32_t level)
{
    const uint32_t N = C->N;
    const uint32_t K = C->K;
    hvs_gcd_ntt(C, acc + (size_t)level * N, W->p_coeff, 1u, C->L, K, 1);
    hvs_gcd_bconv_centered(C, &C->moddown_plans[level], W->p_coeff, K, 0u,
                           W->tmp_ext, level, 1u);
    uint32_t nt = level < HVS_THREADS ? level : HVS_THREADS;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(nt, dq, ^(size_t t) {
        uint32_t s = (uint32_t)((t * level) / nt);
        uint32_t e = (uint32_t)(((t + 1u) * level) / nt);
        for (uint32_t j = s; j < e; j++) {
            uint64_t qj = C->primes[j];
            uint64_t pinv = C->p_inv_q[j], pinvs = C->p_inv_q_sh[j];
            uint64_t *hat = W->tmp_ext + (size_t)j * N;
            hvs_ntt_fwd_poly(C, j, hat);
            const uint64_t *aj = acc + (size_t)j * N;
            const uint64_t *addj =
                (add_in != NULL) ? (add_in + (size_t)j * N) : NULL;
            uint64_t *dst = out + (size_t)j * N;
            for (uint32_t i = 0u; i < N; i++) {
                uint64_t v =
                    hvs_mul_shoup(hvs_sub_mod(aj[i], hat[i], qj), pinv, pinvs, qj);
                if (addj != NULL) v = hvs_add_mod(v, addj[i], qj);
                dst[i] = v;
            }
        }
    });
}

static void hvs_gcd_mul_relin_one(const hvs_ctx *C, hvs_ws *W,
                                  const uint64_t *ct_a, const uint64_t *ct_b,
                                  const uint64_t *evk_rel, uint64_t *ct_out,
                                  uint32_t level, int do_rescale)
{
    const uint32_t N = C->N;
    uint32_t nt = level < HVS_THREADS ? level : HVS_THREADS;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(nt, dq, ^(size_t t) {
        uint32_t s = (uint32_t)((t * level) / nt);
        uint32_t e = (uint32_t)(((t + 1u) * level) / nt);
        for (uint32_t j = s; j < e; j++) {
            uint64_t q = C->primes[j], mu = C->mu[j];
            uint32_t sm1 = C->sm1[j], shhi = C->shhi[j];
            const uint64_t *a0 = ct_a + (size_t)j * N;
            const uint64_t *a1 = ct_a + (size_t)(level + j) * N;
            const uint64_t *b0 = ct_b + (size_t)j * N;
            const uint64_t *b1 = ct_b + (size_t)(level + j) * N;
            uint64_t *o0 = W->t0 + (size_t)j * N;
            uint64_t *o1 = W->t1 + (size_t)j * N;
            uint64_t *o2 = W->t2 + (size_t)j * N;
            for (uint32_t i = 0u; i < N; i++) {
                uint64_t x0 = a0[i] >= q ? hvs_mod_u64_barrett(a0[i], q, mu, sm1) : a0[i];
                uint64_t x1 = a1[i] >= q ? hvs_mod_u64_barrett(a1[i], q, mu, sm1) : a1[i];
                uint64_t y0 = b0[i] >= q ? hvs_mod_u64_barrett(b0[i], q, mu, sm1) : b0[i];
                uint64_t y1 = b1[i] >= q ? hvs_mod_u64_barrett(b1[i], q, mu, sm1) : b1[i];
                o0[i] = hvs_mul_barrett(x0, y0, q, mu, sm1, shhi);
                o1[i] = hvs_add_mod(hvs_mul_barrett(x0, y1, q, mu, sm1, shhi),
                                    hvs_mul_barrett(x1, y0, q, mu, sm1, shhi),
                                    q);
                o2[i] = hvs_mul_barrett(x1, y1, q, mu, sm1, shhi);
            }
        }
    });
    hvs_gcd_modup(C, W, W->t2, level);
    hvs_gcd_ks_acc(C, W, evk_rel, level, 1u);
    uint64_t *dst = do_rescale ? W->tmp_ct : ct_out;
    hvs_gcd_moddown(C, W, W->acc0, W->t0, dst, level);
    hvs_gcd_moddown(C, W, W->acc1, W->t1, dst + (size_t)level * N, level);
    if (do_rescale) {
        hvs_gcd_rescale_centered(C, W->tmp_ct, ct_out, W->top_buf, 2u, level);
    }
}

static void hvs_gcd_rotate_one(const hvs_ctx *C, hvs_ws *W,
                               const uint64_t *ct_in, const uint64_t *evk_rot,
                               uint64_t *ct_out, uint32_t level, uint32_t g)
{
    const uint32_t N = C->N;
    const uint32_t mask2n = (N << 1) - 1u;
    uint32_t nt = level < HVS_THREADS ? level : HVS_THREADS;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(nt, dq, ^(size_t t) {
        uint32_t s = (uint32_t)((t * level) / nt);
        uint32_t e = (uint32_t)(((t + 1u) * level) / nt);
        for (uint32_t j = s; j < e; j++) {
            uint64_t q = C->primes[j], mu = C->mu[j];
            uint32_t sm1 = C->sm1[j];
            const uint64_t *s0 = ct_in + (size_t)j * N;
            const uint64_t *s1 = ct_in + (size_t)(level + j) * N;
            uint64_t *d0 = W->t0 + (size_t)j * N;
            uint64_t *d1 = W->t1 + (size_t)j * N;
            for (uint32_t i = 0u; i < N; i++) {
                uint32_t si = hvs_ntt_galois_src(i, g, C->lg_n, mask2n);
                d0[i] = s0[si] >= q ? hvs_mod_u64_barrett(s0[si], q, mu, sm1) : s0[si];
                d1[i] = s1[si] >= q ? hvs_mod_u64_barrett(s1[si], q, mu, sm1) : s1[si];
            }
        }
    });
    hvs_gcd_modup(C, W, W->t1, level);
    hvs_gcd_ks_acc(C, W, evk_rot, level, 1u);
    hvs_gcd_moddown(C, W, W->acc0, W->t0, ct_out, level);
    hvs_gcd_moddown(C, W, W->acc1, NULL, ct_out + (size_t)level * N, level);
}

static void hvs_encode_f64_rns(double val, const uint64_t *primes,
                               uint32_t count, uint64_t *rns_out)
{
    int neg = 0;
    double av = val;
    if (av < 0.0) {
        neg = 1;
        av = -av;
    }
    int exp = 0;
    double mant = frexp(av, &exp);
    if (av == 0.0 || exp <= 0) {
        uint64_t m = (uint64_t)llround(av);
        for (uint32_t j = 0u; j < count; j++) {
            uint64_t r = m % primes[j];
            rns_out[j] = (neg && r != 0ull) ? (primes[j] - r) : r;
        }
        return;
    }
    if (exp <= 62) {
        uint64_t m = (uint64_t)llround(av);
        for (uint32_t j = 0u; j < count; j++) {
            uint64_t r = m % primes[j];
            rns_out[j] = (neg && r != 0ull) ? (primes[j] - r) : r;
        }
        return;
    }
    uint64_t sig = (uint64_t)llround(ldexp(mant, 53));
    uint32_t sh = (uint32_t)(exp - 53);
    for (uint32_t j = 0u; j < count; j++) {
        uint64_t q = primes[j];
        uint64_t r = hvs_mul_mod_exact(sig % q, hvs_pow_mod(2ull, sh, q), q);
        rns_out[j] = (neg && r != 0ull) ? (q - r) : r;
    }
}

static void hvs_cheb_div(const double *c, uint32_t deg, uint32_t m, double *q,
                         double *r)
{
    double tmp[32];
    for (uint32_t i = 0u; i <= deg; i++) tmp[i] = c[i];
    for (uint32_t i = 0u; i < 32u; i++) {
        q[i] = 0.0;
        r[i] = 0.0;
    }
    for (int k = (int)deg; k >= (int)m; k--) {
        double ck = tmp[k];
        uint32_t d = (uint32_t)k - m;
        if (d == 0u) {
            q[0] += ck;
        } else {
            q[d] += 2.0 * ck;
            uint32_t s = (m >= d) ? (m - d) : (d - m);
            tmp[s] -= ck;
        }
        tmp[k] = 0.0;
    }
    for (uint32_t i = 0u; i < m && i <= deg; i++) r[i] = tmp[i];
}

static void hvs_ps_combine(const hvs_ctx *C, hvs_ws *W, const uint64_t *hi,
                           const uint64_t *tpow, uint32_t tpow_l,
                           const uint64_t *lo, const uint64_t *evk,
                           double s_pow, uint32_t lv, uint64_t *out)
{
    const uint32_t N = C->N;
    const uint64_t *tu = tpow;
    if (tpow_l != lv) {
        for (uint32_t p = 0u; p < 2u; p++) {
            memcpy(W->ep_t1 + (size_t)p * lv * N,
                   tpow + (size_t)p * tpow_l * N, (size_t)lv * N * 8u);
        }
        tu = W->ep_t1;
    }
    hvs_gcd_mul_relin_one(C, W, hi, tu, evk, W->tmp_ct, lv, 0);
    uint64_t k1[32];
    hvs_encode_f64_rns(s_pow, C->primes, lv, k1);
    for (uint32_t p = 0u; p < 2u; p++) {
        for (uint32_t j = 0u; j < lv; j++) {
            uint64_t q = C->primes[j], mu = C->mu[j];
            uint32_t sm1 = C->sm1[j], shhi = C->shhi[j];
            uint64_t *dst = W->tmp_ct + ((size_t)p * lv + j) * N;
            const uint64_t *lj = lo + ((size_t)p * lv + j) * N;
            for (uint32_t i = 0u; i < N; i++) {
                dst[i] = hvs_add_mod(
                    dst[i], hvs_mul_barrett(lj[i], k1[j], q, mu, sm1, shhi), q);
            }
        }
    }
    hvs_gcd_rescale_centered(C, W->tmp_ct, out, W->top_buf, 2u, lv);
}

static void hvs_gcd_eval_poly(const hvs_ctx *C, hvs_ws *W,
                              const uint64_t *ct_in, const uint64_t *evk_rel,
                              const double *coeffs, uint32_t deg,
                              uint64_t *ct_out, uint32_t level, double in_scale)
{
    const uint32_t N = C->N;
    const uint32_t l1 = level - 1u, l2 = level - 2u, l3 = level - 3u;
    const double s0 = in_scale;
    const double s2 = (s0 * s0) / (double)C->primes[level - 1u];
    const double s3 = (s2 * s0) / (double)C->primes[l1 - 1u];
    const double s4 = (s2 * s2) / (double)C->primes[l1 - 1u];
    const double s8 = (s4 * s4) / (double)C->primes[l2 - 1u];
    const double s16 = (s8 * s8) / (double)C->primes[l3 - 1u];

    double leaf_c[8][4];
    memset(leaf_c, 0, sizeof leaf_c);
    uint32_t n_leaves =
        (deg <= 3u) ? 1u : ((deg <= 7u) ? 2u : ((deg <= 15u) ? 4u : 8u));
    double b8[2][32], b4[4][32];
    memset(b8, 0, sizeof b8);
    memset(b4, 0, sizeof b4);
    if (deg >= 16u) {
        hvs_cheb_div(coeffs, deg, 16u, b8[1], b8[0]);
        hvs_cheb_div(b8[0], 15u, 8u, b4[1], b4[0]);
        hvs_cheb_div(b8[1], 15u, 8u, b4[3], b4[2]);
        for (uint32_t g = 0u; g < 4u; g++) {
            double hi[32], lo[32];
            hvs_cheb_div(b4[g], 7u, 4u, hi, lo);
            for (uint32_t k = 0u; k < 4u; k++) {
                leaf_c[2u * g][k] = lo[k];
                leaf_c[2u * g + 1u][k] = hi[k];
            }
        }
    } else if (deg >= 8u) {
        hvs_cheb_div(coeffs, deg, 8u, b4[1], b4[0]);
        for (uint32_t g = 0u; g < 2u; g++) {
            double hi[32], lo[32];
            hvs_cheb_div(b4[g], 7u, 4u, hi, lo);
            for (uint32_t k = 0u; k < 4u; k++) {
                leaf_c[2u * g][k] = lo[k];
                leaf_c[2u * g + 1u][k] = hi[k];
            }
        }
    } else if (deg >= 4u) {
        double hi[32], lo[32];
        hvs_cheb_div(coeffs, deg, 4u, hi, lo);
        for (uint32_t k = 0u; k < 4u; k++) {
            leaf_c[0][k] = lo[k];
            leaf_c[1][k] = hi[k];
        }
    } else {
        for (uint32_t k = 0u; k <= deg; k++) leaf_c[0][k] = coeffs[k];
    }

    // Helper lambda-style macro for 2*x^2 - scale_sq + rescale
    #define HVS_CHEB_SQ(SRC, LV, SQ_SCALE, DST)                                \
        do {                                                                   \
            hvs_gcd_mul_relin_one(C, W, (SRC), (SRC), evk_rel, W->tmp_ct,      \
                                  (LV), 0);                                    \
            uint64_t ks[32];                                                   \
            hvs_encode_f64_rns((SQ_SCALE), C->primes, (LV), ks);               \
            for (uint32_t p_ = 0u; p_ < 2u; p_++) {                            \
                for (uint32_t j_ = 0u; j_ < (LV); j_++) {                      \
                    uint64_t q_ = C->primes[j_];                               \
                    uint64_t *d_ = W->tmp_ct + ((size_t)p_ * (LV) + j_) * N;   \
                    for (uint32_t i_ = 0u; i_ < N; i_++) {                     \
                        uint64_t v_ = hvs_add_mod(d_[i_], d_[i_], q_);         \
                        if (p_ == 0u) v_ = hvs_sub_mod(v_, ks[j_], q_);        \
                        d_[i_] = v_;                                           \
                    }                                                          \
                }                                                              \
            }                                                                  \
            hvs_gcd_rescale_centered(C, W->tmp_ct, (DST), W->top_buf, 2u,      \
                                     (LV));                                    \
        } while (0)

    HVS_CHEB_SQ(ct_in, level, s0 * s0, W->ep_t2);
    for (uint32_t p = 0u; p < 2u; p++) {
        memcpy(W->ep_t1 + (size_t)p * l1 * N, ct_in + (size_t)p * level * N,
               (size_t)l1 * N * 8u);
    }
    hvs_gcd_mul_relin_one(C, W, W->ep_t2, W->ep_t1, evk_rel, W->tmp_ct, l1, 0);
    {
        uint64_t ks2[32];
        hvs_encode_f64_rns(s2, C->primes, l1, ks2);
        for (uint32_t p = 0u; p < 2u; p++) {
            for (uint32_t j = 0u; j < l1; j++) {
                uint64_t q = C->primes[j], mu = C->mu[j];
                uint32_t sm1 = C->sm1[j], shhi = C->shhi[j];
                uint64_t *d = W->tmp_ct + ((size_t)p * l1 + j) * N;
                const uint64_t *x1 = W->ep_t1 + ((size_t)p * l1 + j) * N;
                for (uint32_t i = 0u; i < N; i++) {
                    uint64_t v = hvs_add_mod(d[i], d[i], q);
                    d[i] = hvs_sub_mod(
                        v, hvs_mul_barrett(x1[i], ks2[j], q, mu, sm1, shhi), q);
                }
            }
        }
        hvs_gcd_rescale_centered(C, W->tmp_ct, W->ep_t3, W->top_buf, 2u, l1);
    }
    if (deg >= 4u) HVS_CHEB_SQ(W->ep_t2, l1, s2 * s2, W->ep_t4);
    if (deg >= 8u) HVS_CHEB_SQ(W->ep_t4, l2, s4 * s4, W->ep_t8);
    if (deg >= 16u) HVS_CHEB_SQ(W->ep_t8, l3, s8 * s8, W->ep_t16);
    #undef HVS_CHEB_SQ

    const double s_pre = s0 * (double)C->primes[l2 - 1u];
    const size_t leaf_str = (size_t)2u * l3 * N;
    for (uint32_t b = 0u; b < n_leaves; b++) {
        uint64_t k0[32], k1[32], k2[32], k3[32];
        hvs_encode_f64_rns(leaf_c[b][0] * s_pre, C->primes, l2, k0);
        hvs_encode_f64_rns(leaf_c[b][1] * s_pre / s0, C->primes, l2, k1);
        hvs_encode_f64_rns(leaf_c[b][2] * s_pre / s2, C->primes, l2, k2);
        hvs_encode_f64_rns(leaf_c[b][3] * s_pre / s3, C->primes, l2, k3);
        for (uint32_t p = 0u; p < 2u; p++) {
            for (uint32_t j = 0u; j < l2; j++) {
                uint64_t q = C->primes[j], mu = C->mu[j];
                uint32_t sm1 = C->sm1[j], shhi = C->shhi[j];
                uint64_t *d = W->tmp_ct + ((size_t)p * l2 + j) * N;
                const uint64_t *x1 = ct_in + ((size_t)p * level + j) * N;
                const uint64_t *x2 = W->ep_t2 + ((size_t)p * l1 + j) * N;
                const uint64_t *x3 = W->ep_t3 + ((size_t)p * l2 + j) * N;
                for (uint32_t i = 0u; i < N; i++) {
                    uint64_t acc = (p == 0u) ? k0[j] : 0ull;
                    acc = hvs_add_mod(
                        acc, hvs_mul_barrett(x1[i], k1[j], q, mu, sm1, shhi),
                        q);
                    acc = hvs_add_mod(
                        acc, hvs_mul_barrett(x2[i], k2[j], q, mu, sm1, shhi),
                        q);
                    acc = hvs_add_mod(
                        acc, hvs_mul_barrett(x3[i], k3[j], q, mu, sm1, shhi),
                        q);
                    d[i] = acc;
                }
            }
        }
        uint64_t *dst =
            (deg <= 3u) ? ct_out : (W->ep_leaves + (size_t)b * leaf_str);
        hvs_gcd_rescale_centered(C, W->tmp_ct, dst, W->top_buf, 2u, l2);
    }
    if (deg >= 4u) {
        const uint32_t l4 = level - 4u;
        const uint32_t n_p4 = n_leaves >> 1;
        const size_t p4_str = (size_t)2u * l4 * N;
        for (uint32_t b = 0u; b < n_p4; b++) {
            uint64_t *dst =
                (deg <= 7u) ? ct_out : (W->ep_p4 + (size_t)b * p4_str);
            hvs_ps_combine(C, W, W->ep_leaves + (size_t)(2u * b + 1u) * leaf_str,
                           W->ep_t4, l2, W->ep_leaves + (size_t)(2u * b) * leaf_str,
                           evk_rel, s4, l3, dst);
        }
        if (deg >= 8u) {
            const uint32_t l5 = level - 5u;
            const uint32_t n_p8 = n_p4 >> 1;
            const size_t p8_str = (size_t)2u * l5 * N;
            for (uint32_t b = 0u; b < n_p8; b++) {
                uint64_t *dst =
                    (deg <= 15u) ? ct_out : (W->ep_p8 + (size_t)b * p8_str);
                hvs_ps_combine(C, W, W->ep_p4 + (size_t)(2u * b + 1u) * p4_str,
                               W->ep_t8, l3, W->ep_p4 + (size_t)(2u * b) * p4_str,
                               evk_rel, s8, l4, dst);
            }
            if (deg >= 16u) {
                hvs_ps_combine(C, W, W->ep_p8 + p8_str, W->ep_t16, l4, W->ep_p8,
                               evk_rel, s16, l5, ct_out);
            }
        }
    }
}

static void hvs_gcd_bsgs(const hvs_ctx *C, hvs_ws *W, const uint64_t *ct_in,
                         const uint64_t *pt_diags, const uint64_t *evk_baby,
                         const uint64_t *evk_giant, uint64_t *ct_out,
                         uint32_t level, uint32_t diag_count, uint32_t n1)
{
    const uint32_t N = C->N;
    const uint32_t n2 = (diag_count + n1 - 1u) / n1;
    const uint32_t mask2n = (N << 1) - 1u;
    const size_t ct_el = (size_t)2u * level * N;
    const size_t evk_el = (size_t)C->dnum * 2u * C->M * N;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    // 1. Copy ct_in -> bsgs_baby[0] & hoisted ModUp ONCE!
    for (uint32_t p = 0u; p < 2u; p++) {
        for (uint32_t j = 0u; j < level; j++) {
            uint64_t q = C->primes[j], mu = C->mu[j];
            uint32_t sm1 = C->sm1[j];
            const uint64_t *s = ct_in + ((size_t)p * level + j) * N;
            uint64_t *d = W->bsgs_baby + ((size_t)p * level + j) * N;
            for (uint32_t i = 0u; i < N; i++) {
                d[i] = s[i] >= q ? hvs_mod_u64_barrett(s[i], q, mu, sm1) : s[i];
            }
        }
    }
    if (n1 > 1u) {
        hvs_gcd_modup(C, W, W->bsgs_baby + (size_t)level * N, level);
        for (uint32_t r = 1u; r < n1; r++) {
            uint32_t g = bm_hom_galois_elt_for_step(N, (int32_t)r);
            uint32_t nt = level < HVS_THREADS ? level : HVS_THREADS;
            dispatch_apply(nt, dq, ^(size_t t) {
                uint32_t s = (uint32_t)((t * level) / nt);
                uint32_t e = (uint32_t)(((t + 1u) * level) / nt);
                for (uint32_t j = s; j < e; j++) {
                    const uint64_t *s0 = W->bsgs_baby + (size_t)j * N;
                    uint64_t *d0 = W->t0 + (size_t)j * N;
                    for (uint32_t i = 0u; i < N; i++) {
                        d0[i] = s0[hvs_ntt_galois_src(i, g, C->lg_n, mask2n)];
                    }
                }
            });
            hvs_gcd_ks_acc(C, W, evk_baby + (size_t)(r - 1u) * evk_el, level, g);
            uint64_t *dst = W->bsgs_baby + (size_t)r * ct_el;
            hvs_gcd_moddown(C, W, W->acc0, W->t0, dst, level);
            hvs_gcd_moddown(C, W, W->acc1, NULL, dst + (size_t)level * N, level);
        }
    }
    // 2. Inner diagonal products -> bsgs_inner[0..n2-1]
    const uint32_t total_pl = n2 * 2u * level;
    uint32_t nt_in = total_pl < HVS_THREADS ? total_pl : HVS_THREADS;
    dispatch_apply(nt_in, dq, ^(size_t t) {
        uint32_t f0 = (uint32_t)((t * total_pl) / nt_in);
        uint32_t f1 = (uint32_t)(((t + 1u) * total_pl) / nt_in);
        for (uint32_t f = f0; f < f1; f++) {
            uint32_t g_idx = f / (2u * level);
            uint32_t rem = f % (2u * level);
            uint32_t p = rem / level;
            uint32_t j = rem % level;
            uint64_t q = C->primes[j], mu = C->mu[j];
            uint32_t sm1 = C->sm1[j], shhi = C->shhi[j];
            uint64_t *dst = W->bsgs_inner + (size_t)g_idx * ct_el +
                            ((size_t)p * level + j) * N;
            memset(dst, 0, (size_t)N * 8u);
            for (uint32_t bi = 0u; bi < n1; bi++) {
                uint32_t d = g_idx * n1 + bi;
                if (d >= diag_count) break;
                const uint64_t *bj = W->bsgs_baby + (size_t)bi * ct_el +
                                     ((size_t)p * level + j) * N;
                const uint64_t *dj = pt_diags + ((size_t)d * level + j) * N;
                for (uint32_t i = 0u; i < N; i++) {
                    uint64_t dv = dj[i] >= q ? hvs_mod_u64_barrett(dj[i], q, mu, sm1) : dj[i];
                    dst[i] = hvs_add_mod(
                        dst[i], hvs_mul_barrett(bj[i], dv, q, mu, sm1, shhi),
                        q);
                }
            }
        }
    });
    // 3. Giant step rotations -> bsgs_giant[0..n2-1]
    memcpy(W->bsgs_giant, W->bsgs_inner, ct_el * 8u);
    for (uint32_t j = 1u; j < n2; j++) {
        uint32_t g = bm_hom_galois_elt_for_step(N, (int32_t)(j * n1));
        hvs_gcd_rotate_one(C, W, W->bsgs_inner + (size_t)j * ct_el,
                           evk_giant + (size_t)(j - 1u) * evk_el,
                           W->bsgs_giant + (size_t)j * ct_el, level, g);
    }
    // 4. Sum giant steps -> W->tmp_ct + centered Rescale -> ct_out
    uint32_t nt_s = (2u * level) < HVS_THREADS ? (2u * level) : HVS_THREADS;
    dispatch_apply(nt_s, dq, ^(size_t t) {
        uint32_t s = (uint32_t)((t * 2u * level) / nt_s);
        uint32_t e = (uint32_t)(((t + 1u) * 2u * level) / nt_s);
        for (uint32_t pl = s; pl < e; pl++) {
            uint32_t j = pl % level;
            uint64_t q = C->primes[j];
            uint64_t *dst = W->tmp_ct + (size_t)pl * N;
            memcpy(dst, W->bsgs_giant + (size_t)pl * N, (size_t)N * 8u);
            for (uint32_t g_idx = 1u; g_idx < n2; g_idx++) {
                const uint64_t *src =
                    W->bsgs_giant + (size_t)g_idx * ct_el + (size_t)pl * N;
                for (uint32_t i = 0u; i < N; i++) dst[i] = hvs_add_mod(dst[i], src[i], q);
            }
        }
    });
    hvs_gcd_rescale_centered(C, W->tmp_ct, ct_out, W->top_buf, 2u, level);
}

// ---------------------------------------------------------------------------
// bm vs Harness Glue (vs_hom_prepare / sample / release)
// ---------------------------------------------------------------------------

typedef struct hvs_state {
    hvs_kind kind;
    uint32_t N, L, K, batch, degree, diag_count, n1, galois_elt;
    double in_scale;
    double cheb_coeffs[32];
    bm_hom_context *hom;
    bm_gpu_hom *eng;
    int has_ctx;
    int has_ws;
    hvs_ctx bctx;
    hvs_ws ws;
    id<MTLBuffer> in_a[2];
    id<MTLBuffer> in_b[2];
    id<MTLBuffer> evk_0[2];
    id<MTLBuffer> evk_1[2];
    id<MTLBuffer> out_0[2];
    id<MTLBuffer> out_1[2];
} hvs_state;

static void vs_hom_release(void *state)
{
    if (state == NULL) return;
    @autoreleasepool {
        hvs_state *st = (hvs_state *)state;
        if (st->has_ws) hvs_ws_free(&st->ws);
        if (st->has_ctx) hvs_ctx_free(&st->bctx);
        bm_gpu_hom_free(st->eng);
        bm_hom_context_free(st->hom);
        for (int s = 0; s < 2; s++) {
            st->in_a[s] = nil;
            st->in_b[s] = nil;
            st->evk_0[s] = nil;
            st->evk_1[s] = nil;
            st->out_0[s] = nil;
            st->out_1[s] = nil;
        }
        free(st);
    }
}

static inline bm_hom_buf hvs_buf(id<MTLBuffer> b)
{
    bm_hom_buf r = {(__bridge void *)b, 0u};
    return r;
}

// Always passes info = NULL inside timed loops!
static bm_status hvs_run_ours_once(hvs_state *st)
{
    switch (st->kind) {
    case HK_NTT: {
        bm_status rc = bm_gpu_hom_ntt_u64(
            st->eng, st->hom, hvs_buf(st->in_a[VS_OURS]),
            hvs_buf(st->out_0[VS_OURS]), st->batch, 0u, st->L, 0, NULL, NULL);
        if (rc != BM_OK) return rc;
        return bm_gpu_hom_ntt_u64(st->eng, st->hom, hvs_buf(st->in_b[VS_OURS]),
                                  hvs_buf(st->out_1[VS_OURS]), st->batch, 0u,
                                  st->L, 1, NULL, NULL);
    }
    case HK_BCONV: {
        bm_hom_params p = {0u, BM_HOM_FLAG_CENTERED};
        return bm_gpu_hom_bconv_u64(st->eng, st->hom,
                                    hvs_buf(st->in_a[VS_OURS]),
                                    hvs_buf(st->out_0[VS_OURS]), st->batch, 0u,
                                    st->L, st->L, st->K, &p, NULL);
    }
    case HK_MUL_RELIN: {
        bm_hom_params p = {0u, BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED};
        return bm_gpu_hom_mul_relin_u64(
            st->eng, st->hom, hvs_buf(st->in_a[VS_OURS]),
            hvs_buf(st->in_b[VS_OURS]), hvs_buf(st->evk_0[VS_OURS]),
            hvs_buf(st->out_0[VS_OURS]), st->batch, st->L, &p, NULL);
    }
    case HK_ROTATE:
        return bm_gpu_hom_rotate_u64(
            st->eng, st->hom, hvs_buf(st->in_a[VS_OURS]),
            hvs_buf(st->evk_0[VS_OURS]), hvs_buf(st->out_0[VS_OURS]), st->batch,
            st->L, st->galois_elt, NULL, NULL);
    case HK_EVAL_POLY:
        return bm_gpu_hom_eval_poly_u64(
            st->eng, st->hom, hvs_buf(st->in_a[VS_OURS]),
            hvs_buf(st->evk_0[VS_OURS]), st->cheb_coeffs, st->degree,
            hvs_buf(st->out_0[VS_OURS]), 1u, st->L, st->in_scale, NULL, NULL);
    case HK_BSGS: {
        bm_hom_params p = {0u, BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED};
        const uint32_t n2 = (st->diag_count + st->n1 - 1u) / st->n1;
        return bm_gpu_hom_bsgs_matvec_u64(
            st->eng, st->hom, hvs_buf(st->in_a[VS_OURS]),
            hvs_buf(st->in_b[VS_OURS]),
            st->n1 > 1u ? hvs_buf(st->evk_0[VS_OURS]) : (bm_hom_buf){NULL, 0u},
            n2 > 1u ? hvs_buf(st->evk_1[VS_OURS]) : (bm_hom_buf){NULL, 0u},
            hvs_buf(st->out_0[VS_OURS]), 1u, st->L, st->diag_count, st->n1, &p,
            NULL);
    }
    }
    return BM_ERR_ARG;
}

static bm_status hvs_run_base_once(hvs_state *st)
{
    const hvs_ctx *C = &st->bctx;
    hvs_ws *W = &st->ws;
    switch (st->kind) {
    case HK_NTT:
        hvs_gcd_ntt(C, (const uint64_t *)st->in_a[VS_BASE].contents,
                    (uint64_t *)st->out_0[VS_BASE].contents, st->batch, 0u,
                    st->L, 0);
        hvs_gcd_ntt(C, (const uint64_t *)st->in_b[VS_BASE].contents,
                    (uint64_t *)st->out_1[VS_BASE].contents, st->batch, 0u,
                    st->L, 1);
        return BM_OK;
    case HK_BCONV:
        hvs_gcd_bconv_centered(C, &C->direct_bconv,
                               (const uint64_t *)st->in_a[VS_BASE].contents,
                               st->L, 0u,
                               (uint64_t *)st->out_0[VS_BASE].contents, st->K,
                               st->batch);
        return BM_OK;
    case HK_MUL_RELIN: {
        const size_t in_str = (size_t)2u * st->L * st->N;
        const size_t out_str = (size_t)2u * (st->L - 1u) * st->N;
        const uint64_t *pa = (const uint64_t *)st->in_a[VS_BASE].contents;
        const uint64_t *pb = (const uint64_t *)st->in_b[VS_BASE].contents;
        const uint64_t *evk = (const uint64_t *)st->evk_0[VS_BASE].contents;
        uint64_t *po = (uint64_t *)st->out_0[VS_BASE].contents;
        for (uint32_t b = 0u; b < st->batch; b++) {
            hvs_gcd_mul_relin_one(C, W, pa + b * in_str, pb + b * in_str, evk,
                                  po + b * out_str, st->L, 1);
        }
        return BM_OK;
    }
    case HK_ROTATE: {
        const size_t ct_str = (size_t)2u * st->L * st->N;
        const uint64_t *pi = (const uint64_t *)st->in_a[VS_BASE].contents;
        const uint64_t *evk = (const uint64_t *)st->evk_0[VS_BASE].contents;
        uint64_t *po = (uint64_t *)st->out_0[VS_BASE].contents;
        for (uint32_t b = 0u; b < st->batch; b++) {
            hvs_gcd_rotate_one(C, W, pi + b * ct_str, evk, po + b * ct_str,
                               st->L, st->galois_elt);
        }
        return BM_OK;
    }
    case HK_EVAL_POLY:
        hvs_gcd_eval_poly(C, W, (const uint64_t *)st->in_a[VS_BASE].contents,
                          (const uint64_t *)st->evk_0[VS_BASE].contents,
                          st->cheb_coeffs, st->degree,
                          (uint64_t *)st->out_0[VS_BASE].contents, st->L,
                          st->in_scale);
        return BM_OK;
    case HK_BSGS:
        hvs_gcd_bsgs(C, W, (const uint64_t *)st->in_a[VS_BASE].contents,
                     (const uint64_t *)st->in_b[VS_BASE].contents,
                     (const uint64_t *)st->evk_0[VS_BASE].contents,
                     (const uint64_t *)st->evk_1[VS_BASE].contents,
                     (uint64_t *)st->out_0[VS_BASE].contents, st->L,
                     st->diag_count, st->n1);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status vs_hom_sample(void *state, int side, uint32_t calls,
                               uint64_t *ns)
{
    @autoreleasepool {
        hvs_state *st = (hvs_state *)state;
        const uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t i = 0u; i < calls; i++) {
            bm_status rc = (side == VS_OURS) ? hvs_run_ours_once(st)
                                             : hvs_run_base_once(st);
            if (rc != BM_OK) return rc;
        }
        *ns = bm_cpu_now_ns() - t0;
        return BM_OK;
    }
}

static int hvs_verify_side(const hvs_state *st, int side, const void *ref0,
                           const void *ref1, size_t b0, size_t b1, char *out,
                           size_t osz)
{
    int ok = (memcmp(st->out_0[side].contents, ref0, b0) == 0);
    if (ok && b1 > 0u) ok = (memcmp(st->out_1[side].contents, ref1, b1) == 0);
    if (ok) {
        snprintf(out, osz, "exact memcmp=0 (%zu B)", b0 + b1);
    } else {
        snprintf(out, osz, "mismatch vs exact reference");
    }
    return ok;
}

static int hvs_is_pow2_n(uint32_t n)
{
    return n >= BM_HOM_MIN_N && n <= BM_HOM_MAX_N && (n & (n - 1u)) == 0u;
}

bm_status vs_hom_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        bm_status rc = hvs_open_metal(message, message_size);
        if (rc != BM_OK) return rc;

        hvs_kind kind;
        int want_dims = 2;
        bm_hom_mode eng_mode = BM_HOM_HETERO;
        const char *base_call = "";
        if (strcmp(request->name, "hom.hetero.rns_ntt.u64") == 0) {
            kind = HK_NTT;
            want_dims = 2;
            eng_mode = BM_HOM_HETERO;
            base_call = "gcd_harvey_ntt_10c";
        } else if (strcmp(request->name, "gpu.hom.bconv.u64") == 0) {
            kind = HK_BCONV;
            want_dims = 3;
            eng_mode = BM_HOM_GPU;
            base_call = "gcd_hps_bconv_10c";
        } else if (strcmp(request->name, "hom.hetero.mul_relin.u64") == 0) {
            kind = HK_MUL_RELIN;
            want_dims = 2;
            eng_mode = BM_HOM_HETERO;
            base_call = "gcd_mul_relin_10c";
        } else if (strcmp(request->name, "hom.hetero.rotate.u64") == 0) {
            kind = HK_ROTATE;
            want_dims = 2;
            eng_mode = BM_HOM_HETERO;
            base_call = "gcd_galois_rot_10c";
        } else if (strcmp(request->name, "gpu.hom.eval_poly.u64") == 0) {
            kind = HK_EVAL_POLY;
            want_dims = 3;
            eng_mode = BM_HOM_GPU;
            base_call = "gcd_ps_eval_poly_10c";
        } else if (strcmp(request->name, "hom.hetero.bsgs_matvec.u64") == 0) {
            kind = HK_BSGS;
            want_dims = 3;
            eng_mode = BM_HOM_HETERO;
            base_call = "gcd_hoisted_bsgs_10c";
        } else {
            snprintf(message, message_size, "unknown hom case '%s'",
                     request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s wants %d dimensions",
                     request->name, want_dims);
            return BM_ERR_ARG;
        }
        // Strict CLI bounds guard before narrowing casts
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
                snprintf(message, message_size,
                         "%s dimension %d out of uint32 range", request->name,
                         i);
                return BM_ERR_ARG;
            }
        }

        const uint32_t N = (uint32_t)request->dims[0];
        const uint32_t L = (uint32_t)request->dims[1];
        const uint32_t d2 = (want_dims == 3) ? (uint32_t)request->dims[2] : 0u;
        if (!hvs_is_pow2_n(N)) {
            snprintf(message, message_size,
                     "ring_dim N=%u must be power of two in [64, 65536]", N);
            return BM_ERR_ARG;
        }
        if (L == 0u || L > BM_HOM_MAX_Q_LIMBS) {
            snprintf(message, message_size, "limb count L=%u must be in [1,32]",
                     L);
            return BM_ERR_ARG;
        }

        uint32_t K = 0u, dnum = 0u, batch = 1u, deg = 0u, diag_cnt = 0u, n1 = 1u;
        uint32_t bit_width = 55u;
        if (kind == HK_NTT) {
            batch = 8u;
            bit_width = 55u;
        } else if (kind == HK_BCONV) {
            K = d2;
            if (K == 0u || K > BM_HOM_MAX_P_LIMBS) {
                snprintf(message, message_size,
                         "target limb count K=%u must be in [1,32]", K);
                return BM_ERR_ARG;
            }
            batch = 8u;
            bit_width = 55u;
        } else if (kind == HK_MUL_RELIN || kind == HK_ROTATE) {
            if (kind == HK_MUL_RELIN && L < 2u) {
                snprintf(message, message_size,
                         "mul_relin+rescale requires L >= 2");
                return BM_ERR_ARG;
            }
            dnum = (L >= 4u) ? 4u : L;
            K = (L + dnum - 1u) / dnum;
            batch = 8u;
            bit_width = 51u;
        } else if (kind == HK_EVAL_POLY) {
            deg = d2;
            if (deg < 2u || deg > BM_HOM_MAX_POLY_DEG) {
                snprintf(message, message_size,
                         "eval_poly degree=%u must be in [2,31]", deg);
                return BM_ERR_ARG;
            }
            if (bm_hom_eval_poly_out_level(L, deg) == 0u) {
                snprintf(message, message_size,
                         "eval_poly L=%u insufficient for degree=%u", L, deg);
                return BM_ERR_ARG;
            }
            dnum = (L >= 4u) ? 4u : L;
            K = (L + dnum - 1u) / dnum;
            batch = 1u;
            bit_width = 51u;
        } else {
            // HK_BSGS
            diag_cnt = d2;
            if (L < 2u || diag_cnt == 0u || diag_cnt > (N >> 1)) {
                snprintf(message, message_size,
                         "bsgs requires L >= 2 and diag_count in [1, N/2]");
                return BM_ERR_ARG;
            }
            dnum = (L >= 4u) ? 4u : L;
            K = (L + dnum - 1u) / dnum;
            n1 = (uint32_t)ceil(sqrt((double)diag_cnt));
            if (n1 < 1u) n1 = 1u;
            if (n1 > diag_cnt) n1 = diag_cnt;
            batch = 1u;
            bit_width = 51u;
        }

        // Exact <= 6 GiB RAM cap before allocating!
        const uint64_t M = (uint64_t)L + K;
        const uint64_t poly_b = (uint64_t)L * N * 8ull;
        const uint64_t ct_b = 2ull * poly_b;
        const uint64_t evk_b = (uint64_t)dnum * 2ull * M * N * 8ull;
        uint64_t est_ram = 0ull;
        if (kind == HK_NTT) {
            est_ram = (uint64_t)batch * poly_b * 10ull;
        } else if (kind == HK_BCONV) {
            est_ram = (uint64_t)batch * (poly_b + (uint64_t)K * N * 8ull) * 4ull;
        } else if (kind == HK_MUL_RELIN || kind == HK_ROTATE) {
            est_ram = (uint64_t)batch * ct_b * 8ull + evk_b * 4ull;
        } else if (kind == HK_EVAL_POLY) {
            est_ram = ct_b * 40ull + evk_b * 4ull;
        } else {
            uint64_t n2 = ((uint64_t)diag_cnt + n1 - 1ull) / n1;
            est_ram = ct_b * (6ull + 4ull * (n1 + n2)) +
                      (uint64_t)diag_cnt * poly_b * 3ull +
                      (uint64_t)(n1 + n2) * evk_b * 2ull;
        }
        if (est_ram > HVS_MAX_RAM_BYTES) {
            snprintf(message, message_size,
                     "%s requires ~%.2f GiB (cap 6.00 GiB)", request->name,
                     (double)est_ram / (double)(1ull << 30));
            return BM_ERR_RANGE;
        }

        hvs_state *st = (hvs_state *)calloc(1u, sizeof(hvs_state));
        if (st == NULL) return BM_ERR_MEMORY;
        st->kind = kind;
        st->N = N;
        st->L = L;
        st->K = K;
        st->batch = batch;
        st->degree = deg;
        st->diag_count = diag_cnt;
        st->n1 = n1;
        st->galois_elt = bm_hom_galois_elt_for_step(N, 5);
        st->in_scale = (double)(1ull << 50);
        for (uint32_t k = 0u; k < 32u; k++) {
            st->cheb_coeffs[k] =
                ((k & 2u) ? -0.35 : 0.35) / (double)(1u + k * k);
        }

        uint64_t primes[BM_HOM_MAX_TOTAL_LIMBS];
        rc = bm_hom_generate_primes(N, L + K, bit_width, NULL, 0u, primes);
        if (rc != BM_OK) {
            vs_hom_release(st);
            snprintf(message, message_size, "prime generation failed (%d)",
                     (int)rc);
            return rc;
        }
        bm_hom_context_desc desc;
        memset(&desc, 0, sizeof desc);
        desc.ring_dim = N;
        desc.q_count = L;
        desc.p_count = K;
        desc.dnum = dnum;
        desc.q_primes = primes;
        desc.p_primes = (K > 0u) ? (primes + L) : NULL;
        desc.default_scale = st->in_scale;
        rc = bm_hom_context_create(&desc, &st->hom, message, message_size);
        if (rc != BM_OK) {
            vs_hom_release(st);
            return rc;
        }
        rc = bm_gpu_hom_create((__bridge void *)g_hvs_dev,
                               (__bridge void *)g_hvs_q, eng_mode, &st->eng,
                               message, message_size);
        if (rc != BM_OK) {
            vs_hom_release(st);
            return rc;
        }
        if (!hvs_ctx_init(&st->bctx, st->hom,
                          (kind >= HK_MUL_RELIN) ? 1 : 0,
                          (kind == HK_BCONV) ? 1 : 0)) {
            vs_hom_release(st);
            return BM_ERR_MEMORY;
        }
        st->has_ctx = 1;
        if (!hvs_ws_init(&st->ws, &st->bctx, kind, batch, diag_cnt, n1)) {
            vs_hom_release(st);
            return BM_ERR_MEMORY;
        }
        st->has_ws = 1;

        uint64_t rng = HVS_SEED ^ ((uint64_t)N << 16) ^ ((uint64_t)L << 8) ^ d2;
        size_t bytes0 = 0u, bytes1 = 0u;
        void *ref0 = NULL, *ref1 = NULL;

        if (kind == HK_NTT) {
            bytes0 = (size_t)batch * poly_b;
            bytes1 = bytes0;
            for (int s = 0; s < 2; s++) {
                st->in_a[s] = hvs_make_mtl(bytes0);
                st->in_b[s] = hvs_make_mtl(bytes1);
                st->out_0[s] = hvs_make_mtl(bytes0);
                st->out_1[s] = hvs_make_mtl(bytes1);
                if (!st->in_a[s] || !st->in_b[s] || !st->out_0[s] ||
                    !st->out_1[s]) {
                    vs_hom_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            uint64_t *pa = (uint64_t *)st->in_a[VS_OURS].contents;
            uint64_t *pb = (uint64_t *)st->in_b[VS_OURS].contents;
            for (uint32_t b = 0u; b < batch; b++) {
                for (uint32_t j = 0u; j < L; j++) {
                    uint64_t qj = primes[j];
                    for (uint32_t i = 0u; i < N; i++) {
                        pa[((size_t)b * L + j) * N + i] = hvs_sm64(&rng) % qj;
                        pb[((size_t)b * L + j) * N + i] = hvs_sm64(&rng) % qj;
                    }
                }
            }
            memcpy(st->in_a[VS_BASE].contents, pa, bytes0);
            memcpy(st->in_b[VS_BASE].contents, pb, bytes1);
            ref0 = malloc(bytes0);
            ref1 = malloc(bytes1);
            if (!ref0 || !ref1) {
                free(ref0);
                free(ref1);
                vs_hom_release(st);
                return BM_ERR_MEMORY;
            }
            rc = bm_cpu_hom_ntt_u64(st->hom, pa, (uint64_t *)ref0, batch, 0u, L,
                                    0, NULL, NULL);
            if (rc == BM_OK) {
                rc = bm_cpu_hom_ntt_u64(st->hom, pb, (uint64_t *)ref1, batch,
                                        0u, L, 1, NULL, NULL);
            }
            if (rc != BM_OK) {
                free(ref0);
                free(ref1);
                vs_hom_release(st);
                return rc;
            }
            pair->bytes = (double)(4u * bytes0);
            pair->flops =
                2.0 * (double)batch * (double)L * 5.0 * (double)N * log2((double)N);
        } else if (kind == HK_BCONV) {
            const size_t in_b = (size_t)batch * poly_b;
            bytes0 = (size_t)batch * K * N * 8u;
            for (int s = 0; s < 2; s++) {
                st->in_a[s] = hvs_make_mtl(in_b);
                st->out_0[s] = hvs_make_mtl(bytes0);
                if (!st->in_a[s] || !st->out_0[s]) {
                    vs_hom_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            uint64_t *pa = (uint64_t *)st->in_a[VS_OURS].contents;
            for (uint32_t b = 0u; b < batch; b++) {
                for (uint32_t j = 0u; j < L; j++) {
                    uint64_t qj = primes[j];
                    for (uint32_t i = 0u; i < N; i++) {
                        pa[((size_t)b * L + j) * N + i] = hvs_sm64(&rng) % qj;
                    }
                }
            }
            memcpy(st->in_a[VS_BASE].contents, pa, in_b);
            ref0 = malloc(bytes0);
            if (!ref0) {
                vs_hom_release(st);
                return BM_ERR_MEMORY;
            }
            bm_hom_params bp = {0u, BM_HOM_FLAG_CENTERED};
            rc = bm_cpu_hom_bconv_u64(st->hom, pa, (uint64_t *)ref0, batch, 0u,
                                      L, L, K, &bp, NULL);
            if (rc != BM_OK) {
                free(ref0);
                vs_hom_release(st);
                return rc;
            }
            pair->bytes = (double)(in_b + bytes0);
            pair->flops = 2.0 * (double)batch * (double)N * (double)L * (double)K;
        } else if (kind == HK_MUL_RELIN || kind == HK_ROTATE) {
            const size_t in_ct_b = (size_t)batch * ct_b;
            const uint32_t out_l = (kind == HK_MUL_RELIN) ? (L - 1u) : L;
            bytes0 = (size_t)batch * 2u * out_l * N * 8u;
            for (int s = 0; s < 2; s++) {
                st->in_a[s] = hvs_make_mtl(in_ct_b);
                if (kind == HK_MUL_RELIN) st->in_b[s] = hvs_make_mtl(in_ct_b);
                st->evk_0[s] = hvs_make_mtl((size_t)evk_b);
                st->out_0[s] = hvs_make_mtl(bytes0);
                if (!st->in_a[s] || (kind == HK_MUL_RELIN && !st->in_b[s]) ||
                    !st->evk_0[s] || !st->out_0[s]) {
                    vs_hom_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            uint64_t *sk = (uint64_t *)malloc((size_t)M * N * 8u);
            uint64_t *pt = (uint64_t *)calloc((size_t)L * N, 8u);
            if (!sk || !pt) {
                free(sk);
                free(pt);
                vs_hom_release(st);
                return BM_ERR_MEMORY;
            }
            rc = bm_hom_keygen_secret(st->hom, 1001ull, sk);
            if (rc == BM_OK) {
                rc = (kind == HK_MUL_RELIN)
                         ? bm_hom_keygen_relin(st->hom, sk, 2002ull,
                                               (uint64_t *)st->evk_0[VS_OURS].contents)
                         : bm_hom_keygen_rot(st->hom, sk, st->galois_elt,
                                             2002ull,
                                             (uint64_t *)st->evk_0[VS_OURS].contents);
            }
            for (uint32_t b = 0u; rc == BM_OK && b < batch; b++) {
                rc = bm_hom_encrypt_rlwe(
                    st->hom, sk, pt, L, 3000ull + b, 0,
                    (uint64_t *)st->in_a[VS_OURS].contents + (size_t)b * 2u * L * N);
                if (rc == BM_OK && kind == HK_MUL_RELIN) {
                    rc = bm_hom_encrypt_rlwe(
                        st->hom, sk, pt, L, 4000ull + b, 0,
                        (uint64_t *)st->in_b[VS_OURS].contents +
                            (size_t)b * 2u * L * N);
                }
            }
            free(sk);
            free(pt);
            if (rc != BM_OK) {
                vs_hom_release(st);
                return rc;
            }
            memcpy(st->in_a[VS_BASE].contents, st->in_a[VS_OURS].contents, in_ct_b);
            if (kind == HK_MUL_RELIN) {
                memcpy(st->in_b[VS_BASE].contents, st->in_b[VS_OURS].contents,
                       in_ct_b);
            }
            memcpy(st->evk_0[VS_BASE].contents, st->evk_0[VS_OURS].contents,
                   (size_t)evk_b);
            ref0 = malloc(bytes0);
            if (!ref0) {
                vs_hom_release(st);
                return BM_ERR_MEMORY;
            }
            if (kind == HK_MUL_RELIN) {
                bm_hom_params mp = {0u,
                                    BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED};
                rc = bm_cpu_hom_mul_relin_u64(
                    st->hom, (const uint64_t *)st->in_a[VS_OURS].contents,
                    (const uint64_t *)st->in_b[VS_OURS].contents,
                    (const uint64_t *)st->evk_0[VS_OURS].contents,
                    (uint64_t *)ref0, batch, L, &mp, NULL);
            } else {
                rc = bm_cpu_hom_rotate_u64(
                    st->hom, (const uint64_t *)st->in_a[VS_OURS].contents,
                    (const uint64_t *)st->evk_0[VS_OURS].contents,
                    (uint64_t *)ref0, batch, L, st->galois_elt, NULL, NULL);
            }
            if (rc != BM_OK) {
                free(ref0);
                vs_hom_release(st);
                return rc;
            }
            pair->bytes = (double)((kind == HK_MUL_RELIN ? 2u : 1u) * in_ct_b +
                                   evk_b + bytes0);
            pair->flops = (double)batch * (double)dnum * (double)M * 10.0 *
                          (double)N * log2((double)N);
        } else if (kind == HK_EVAL_POLY) {
            const uint32_t out_l = bm_hom_eval_poly_out_level(L, deg);
            bytes0 = (size_t)2u * out_l * N * 8u;
            for (int s = 0; s < 2; s++) {
                st->in_a[s] = hvs_make_mtl((size_t)ct_b);
                st->evk_0[s] = hvs_make_mtl((size_t)evk_b);
                st->out_0[s] = hvs_make_mtl(bytes0);
                if (!st->in_a[s] || !st->evk_0[s] || !st->out_0[s]) {
                    vs_hom_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            uint64_t *sk = (uint64_t *)malloc((size_t)M * N * 8u);
            uint64_t *pt = (uint64_t *)malloc((size_t)poly_b);
            double *slots = (double *)calloc((size_t)N, sizeof(double));
            if (!sk || !pt || !slots) {
                free(sk);
                free(pt);
                free(slots);
                vs_hom_release(st);
                return BM_ERR_MEMORY;
            }
            const uint32_t S = N >> 1;
            for (uint32_t j = 0u; j < S; j++) {
                slots[2u * j] = -0.8 + 1.6 * ((double)j / (double)(S - 1u));
            }
            bm_hom_params pe = {0u, BM_HOM_FLAG_NTT_OUT};
            rc = bm_hom_keygen_secret(st->hom, 5001ull, sk);
            if (rc == BM_OK) {
                rc = bm_hom_keygen_relin(st->hom, sk, 5002ull,
                                         (uint64_t *)st->evk_0[VS_OURS].contents);
            }
            if (rc == BM_OK) {
                rc = bm_cpu_hom_ckks_encode_f64(st->hom, slots, pt, 1u, L,
                                                st->in_scale, &pe, NULL);
            }
            if (rc == BM_OK) {
                rc = bm_hom_encrypt_rlwe(st->hom, sk, pt, L, 5003ull, 0,
                                         (uint64_t *)st->in_a[VS_OURS].contents);
            }
            free(sk);
            free(pt);
            free(slots);
            if (rc != BM_OK) {
                vs_hom_release(st);
                return rc;
            }
            memcpy(st->in_a[VS_BASE].contents, st->in_a[VS_OURS].contents,
                   (size_t)ct_b);
            memcpy(st->evk_0[VS_BASE].contents, st->evk_0[VS_OURS].contents,
                   (size_t)evk_b);
            ref0 = malloc(bytes0);
            if (!ref0) {
                vs_hom_release(st);
                return BM_ERR_MEMORY;
            }
            rc = bm_cpu_hom_eval_poly_u64(
                st->hom, (const uint64_t *)st->in_a[VS_OURS].contents,
                (const uint64_t *)st->evk_0[VS_OURS].contents, st->cheb_coeffs,
                deg, (uint64_t *)ref0, 1u, L, st->in_scale, NULL, NULL);
            if (rc != BM_OK) {
                free(ref0);
                vs_hom_release(st);
                return rc;
            }
            const double mults = (deg <= 7u) ? 4.0 : ((deg <= 15u) ? 7.0 : 12.0);
            pair->bytes = (double)(ct_b + evk_b * mults + bytes0);
            pair->flops = mults * (double)dnum * (double)M * 10.0 * (double)N *
                          log2((double)N);
        } else {
            // HK_BSGS: encode pre-rotated plaintext diagonals via Apple Accelerate
            // vDSP_fft_zopD CKKS canonical embedding!
            const uint32_t n2 = (diag_cnt + n1 - 1u) / n1;
            const size_t diag_b = (size_t)diag_cnt * poly_b;
            const size_t baby_b = (n1 > 1u) ? (size_t)(n1 - 1u) * evk_b : 64u;
            const size_t giant_b = (n2 > 1u) ? (size_t)(n2 - 1u) * evk_b : 64u;
            bytes0 = (size_t)2u * (L - 1u) * N * 8u;
            for (int s = 0; s < 2; s++) {
                st->in_a[s] = hvs_make_mtl((size_t)ct_b);
                st->in_b[s] = hvs_make_mtl(diag_b);
                st->evk_0[s] = hvs_make_mtl(baby_b);
                st->evk_1[s] = hvs_make_mtl(giant_b);
                st->out_0[s] = hvs_make_mtl(bytes0);
                if (!st->in_a[s] || !st->in_b[s] || !st->evk_0[s] ||
                    !st->evk_1[s] || !st->out_0[s]) {
                    vs_hom_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            uint64_t *sk = (uint64_t *)malloc((size_t)M * N * 8u);
            uint64_t *pt = (uint64_t *)malloc((size_t)poly_b);
            double *slots = (double *)calloc((size_t)N, sizeof(double));
            if (!sk || !pt || !slots) {
                free(sk);
                free(pt);
                free(slots);
                vs_hom_release(st);
                return BM_ERR_MEMORY;
            }
            const uint32_t S = N >> 1;
            for (uint32_t j = 0u; j < S; j++) {
                slots[2u * j] =
                    ((double)(int64_t)(hvs_sm64(&rng) % 2001ull) - 1000.0) /
                    2000.0;
            }
            rc = bm_hom_keygen_secret(st->hom, 6001ull, sk);
            if (rc == BM_OK) {
                hvs_vdsp_ckks_encode(&st->bctx, &st->ws, slots, pt, L,
                                     st->in_scale);
                rc = bm_hom_encrypt_rlwe(st->hom, sk, pt, L, 6002ull, 0,
                                         (uint64_t *)st->in_a[VS_OURS].contents);
            }
            // Encode all diag_cnt plaintext diagonals with Accelerate vDSP_fft_zopD
            uint64_t *pd_buf = (uint64_t *)st->in_b[VS_OURS].contents;
            for (uint32_t r = 0u; rc == BM_OK && r < diag_cnt; r++) {
                for (uint32_t j = 0u; j < S; j++) {
                    slots[2u * j] =
                        ((double)(int64_t)(hvs_sm64(&rng) % 1001ull) - 500.0) /
                        (500.0 * sqrt((double)diag_cnt));
                    slots[2u * j + 1u] = 0.0;
                }
                hvs_vdsp_ckks_encode(&st->bctx, &st->ws, slots,
                                     pd_buf + (size_t)r * L * N, L,
                                     st->in_scale);
            }
            const size_t evk_el = (size_t)evk_b / 8u;
            for (uint32_t i = 1u; rc == BM_OK && i < n1; i++) {
                rc = bm_hom_keygen_rot(
                    st->hom, sk, bm_hom_galois_elt_for_step(N, (int32_t)i),
                    7000ull + i,
                    (uint64_t *)st->evk_0[VS_OURS].contents +
                        (size_t)(i - 1u) * evk_el);
            }
            for (uint32_t j = 1u; rc == BM_OK && j < n2; j++) {
                rc = bm_hom_keygen_rot(
                    st->hom, sk, bm_hom_galois_elt_for_step(N, (int32_t)(j * n1)),
                    8000ull + j,
                    (uint64_t *)st->evk_1[VS_OURS].contents +
                        (size_t)(j - 1u) * evk_el);
            }
            free(sk);
            free(pt);
            free(slots);
            if (rc != BM_OK) {
                vs_hom_release(st);
                return rc;
            }
            memcpy(st->in_a[VS_BASE].contents, st->in_a[VS_OURS].contents,
                   (size_t)ct_b);
            memcpy(st->in_b[VS_BASE].contents, st->in_b[VS_OURS].contents,
                   diag_b);
            if (n1 > 1u) {
                memcpy(st->evk_0[VS_BASE].contents, st->evk_0[VS_OURS].contents,
                       baby_b);
            }
            if (n2 > 1u) {
                memcpy(st->evk_1[VS_BASE].contents, st->evk_1[VS_OURS].contents,
                       giant_b);
            }
            ref0 = malloc(bytes0);
            if (!ref0) {
                vs_hom_release(st);
                return BM_ERR_MEMORY;
            }
            bm_hom_params bp = {0u, BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED};
            rc = bm_cpu_hom_bsgs_matvec_u64(
                st->hom, (const uint64_t *)st->in_a[VS_OURS].contents,
                (const uint64_t *)st->in_b[VS_OURS].contents,
                n1 > 1u ? (const uint64_t *)st->evk_0[VS_OURS].contents : NULL,
                n2 > 1u ? (const uint64_t *)st->evk_1[VS_OURS].contents : NULL,
                (uint64_t *)ref0, 1u, L, diag_cnt, n1, &bp, NULL);
            if (rc != BM_OK) {
                free(ref0);
                vs_hom_release(st);
                return rc;
            }
            pair->bytes = (double)(ct_b + diag_b + baby_b + giant_b + bytes0);
            pair->flops = (double)(n1 + n2) * (double)dnum * (double)M * 10.0 *
                          (double)N * log2((double)N);
        }

        // Run ours once on clean outputs, apply --corrupt ours if requested, verify
        memset(st->out_0[VS_OURS].contents, 0x5A, bytes0);
        if (bytes1 > 0u) memset(st->out_1[VS_OURS].contents, 0x5A, bytes1);
        rc = hvs_run_ours_once(st);
        if (rc != BM_OK) {
            free(ref0);
            free(ref1);
            vs_hom_release(st);
            snprintf(message, message_size, "ours failed with status %d",
                     (int)rc);
            return rc;
        }
        if (request->corrupt == VS_OURS) {
            ((uint8_t *)st->out_0[VS_OURS].contents)[0] ^= 0xFFu;
        }
        pair->check_pass[VS_OURS] =
            hvs_verify_side(st, VS_OURS, ref0, ref1, bytes0, bytes1,
                            pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Run baseline once on clean outputs, apply --corrupt base if requested, verify
        memset(st->out_0[VS_BASE].contents, 0x5A, bytes0);
        if (bytes1 > 0u) memset(st->out_1[VS_BASE].contents, 0x5A, bytes1);
        const uint64_t bt0 = bm_cpu_now_ns();
        rc = hvs_run_base_once(st);
        const uint64_t bt1 = bm_cpu_now_ns();
        if (rc != BM_OK) {
            free(ref0);
            free(ref1);
            vs_hom_release(st);
            return rc;
        }
        if (request->corrupt == VS_BASE) {
            ((uint8_t *)st->out_0[VS_BASE].contents)[0] ^= 0xFFu;
        }
        pair->check_pass[VS_BASE] =
            hvs_verify_side(st, VS_BASE, ref0, ref1, bytes0, bytes1,
                            pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        free(ref0);
        free(ref1);

        snprintf(pair->base_call, sizeof pair->base_call, "%s", base_call);
        snprintf(pair->trials, sizeof pair->trials, "%s=%.0fns", base_call,
                 (double)(bt1 - bt0));

        // Choose calls per hot sample (~1 ms per sample, min 1)
        const uint64_t t0 = bm_cpu_now_ns();
        (void)hvs_run_ours_once(st);
        const uint64_t dt = bm_cpu_now_ns() - t0;
        uint32_t calls = 1u;
        if (dt > 0ull && dt < 250000ull) {
            calls = (uint32_t)(1000000ull / dt);
            if (calls < 1u) calls = 1u;
            if (calls > 16u) calls = 16u;
        }
        pair->state = st;
        pair->sample = vs_hom_sample;
        pair->release = vs_hom_release;
        pair->calls = calls;
        return BM_OK;
    }
}
