// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/poly.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define POLY_VS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define POLY_VS_PARTS 10u
#define POLY_VS_TRIAL_SAMPLES 3
#define POLY_VS_TRIAL_WARM_NS 8000000ull
#define POLY_VS_SETTLE_CALLS 10
#define POLY_VS_PRIME 998244353ull

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

typedef enum poly_vs_case {
    PV_MUL = 0,
    PV_DIVREM = 1,
    PV_EVAL = 2,
    PV_INTERP = 3,
    PV_GCD = 4,
    PV_ROOTS = 5,
} poly_vs_case;

typedef enum poly_vs_cand {
    PVC_GCD = 0,
    PVC_LAPACK_SGEEV = 1,
    PVC_LAPACK_CGEEV = 2,
} poly_vs_cand;

static id<MTLDevice> g_pvs_dev;
static id<MTLCommandQueue> g_pvs_queue;

static bm_status open_poly_metal(char *message, size_t message_size)
{
    if (g_pvs_dev != nil) return BM_OK;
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
    g_pvs_dev = dev;
    g_pvs_queue = q;
    return BM_OK;
}

static id<MTLBuffer> new_poly_shared(uint64_t bytes)
{
    return [g_pvs_dev newBufferWithLength:(NSUInteger)(bytes > 0u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline uint32_t next_pow2_u32(uint32_t n)
{
    if (n <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < n) p <<= 1;
    return p;
}

static inline uint32_t log2_u32(uint32_t n)
{
    uint32_t k = 0u;
    while ((1u << k) < n) k++;
    return k;
}

static inline uint32_t bitrev_u32(uint32_t x, uint32_t bits)
{
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < bits; i++) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_double(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

// ---------------------------------------------------------------------------
// Independent Zero-Malloc 10-Core Apple GCD Baselines
// ---------------------------------------------------------------------------

static inline uint64_t b_add(uint64_t a, uint64_t b, uint64_t p)
{
    uint64_t s = a + b;
    return s >= p ? (s - p) : s;
}

static inline uint64_t b_sub(uint64_t a, uint64_t b, uint64_t p)
{
    return a >= b ? (a - b) : (a + p - b);
}

static inline uint64_t b_neg(uint64_t a, uint64_t p)
{
    return a == 0ull ? 0ull : (p - a);
}

static inline uint64_t b_mul(uint64_t a, uint64_t b, uint64_t p)
{
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)p);
}

static uint64_t b_pow(uint64_t a, uint64_t e, uint64_t p)
{
    uint64_t r = 1ull;
    a %= p;
    while (e > 0ull) {
        if ((e & 1ull) != 0ull) r = b_mul(r, a, p);
        a = b_mul(a, a, p);
        e >>= 1;
    }
    return r;
}

static uint64_t b_inv(uint64_t a, uint64_t p) { return b_pow(a, p - 2ull, p); }

static inline uint64_t b_shoup_c(uint64_t w, uint64_t p)
{
    return (uint64_t)((((__uint128_t)w) << 64) / (__uint128_t)p);
}

static inline uint64_t b_mul_sh(uint64_t x, uint64_t w, uint64_t ws, uint64_t p)
{
    uint64_t t = (uint64_t)(((__uint128_t)x * (__uint128_t)ws) >> 64);
    uint64_t r = x * w - t * p;
    return r >= p ? (r - p) : r;
}

typedef struct base_ntt_plan {
    uint64_t p;
    uint32_t max_n;
    uint32_t max_lg;
    uint64_t *tw_f;
    uint64_t *tw_fs;
    uint64_t *tw_i;
    uint64_t *tw_is;
    uint64_t n_inv[23];
    uint64_t n_inv_sh[23];
} base_ntt_plan;

static int base_ntt_plan_init(base_ntt_plan *pl, uint64_t p, uint32_t max_n)
{
    memset(pl, 0, sizeof *pl);
    pl->p = p;
    pl->max_n = max_n;
    pl->max_lg = log2_u32(max_n);
    pl->tw_f = (uint64_t *)calloc(max_n, sizeof(uint64_t));
    pl->tw_fs = (uint64_t *)calloc(max_n, sizeof(uint64_t));
    pl->tw_i = (uint64_t *)calloc(max_n, sizeof(uint64_t));
    pl->tw_is = (uint64_t *)calloc(max_n, sizeof(uint64_t));
    if (!pl->tw_f || !pl->tw_fs || !pl->tw_i || !pl->tw_is) return 0;
    const uint64_t g = 3ull; // primitive root of 998244353
    const uint64_t wmax = b_pow(g, (p - 1ull) / (uint64_t)max_n, p);
    const uint64_t iwmax = b_inv(wmax, p);
    pl->tw_f[0] = 1ull; pl->tw_fs[0] = b_shoup_c(1ull, p);
    pl->tw_i[0] = 1ull; pl->tw_is[0] = b_shoup_c(1ull, p);
    for (uint32_t s = 0u; s < pl->max_lg; s++) {
        const uint32_t m = 1u << s;
        const uint32_t sh = pl->max_lg - 1u - s;
        for (uint32_t blk = 0u; blk < m; blk++) {
            const uint32_t e = bitrev_u32(blk, s) << sh;
            const uint64_t wf = b_pow(wmax, e, p);
            const uint64_t wi = b_pow(iwmax, e, p);
            pl->tw_f[m + blk] = wf;
            pl->tw_fs[m + blk] = b_shoup_c(wf, p);
            pl->tw_i[m + blk] = wi;
            pl->tw_is[m + blk] = b_shoup_c(wi, p);
        }
    }
    for (uint32_t k = 0u; k <= 22u; k++) {
        pl->n_inv[k] = b_inv(1ull << k, p);
        pl->n_inv_sh[k] = b_shoup_c(pl->n_inv[k], p);
    }
    return 1;
}

static void base_ntt_plan_free(base_ntt_plan *pl)
{
    free(pl->tw_f);
    free(pl->tw_fs);
    free(pl->tw_i);
    free(pl->tw_is);
    memset(pl, 0, sizeof *pl);
}

static void base_ntt_fwd(const base_ntt_plan *pl, uint64_t *a, uint32_t n,
                         int par)
{
    const uint64_t p = pl->p;
    const uint32_t lg = log2_u32(n);
    const uint64_t *tw = pl->tw_f;
    const uint64_t *tws = pl->tw_fs;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (uint32_t s = 0u; s < lg; s++) {
        const uint32_t m = 1u << s;
        const uint32_t t = n >> (s + 1u);
        if (par && n >= 32768u) {
            const uint32_t total = n >> 1;
            const uint32_t t_lg = lg - 1u - s;
            const uint32_t t_mask = t - 1u;
            dispatch_apply(POLY_VS_PARTS, dq, ^(size_t tid) {
                const uint32_t b0 = (uint32_t)(((uint64_t)total * tid) / POLY_VS_PARTS);
                const uint32_t b1 = (uint32_t)(((uint64_t)total * (tid + 1u)) / POLY_VS_PARTS);
                for (uint32_t bf = b0; bf < b1;) {
                    const uint32_t blk = bf >> t_lg;
                    const uint32_t j0 = bf & t_mask;
                    const uint32_t rem = t - j0;
                    const uint32_t step = (b1 - bf) < rem ? (b1 - bf) : rem;
                    const uint64_t w = tw[m + blk];
                    const uint64_t ws = tws[m + blk];
                    uint64_t *p0 = a + ((size_t)blk << (t_lg + 1u)) + j0;
                    uint64_t *p1 = p0 + t;
                    for (uint32_t j = 0u; j < step; j++) {
                        uint64_t u = p0[j];
                        uint64_t v = b_mul_sh(p1[j], w, ws, p);
                        p0[j] = b_add(u, v, p);
                        p1[j] = b_sub(u, v, p);
                    }
                    bf += step;
                }
            });
        } else {
            for (uint32_t blk = 0u; blk < m; blk++) {
                const uint64_t w = tw[m + blk];
                const uint64_t ws = tws[m + blk];
                uint64_t *p0 = a + ((size_t)blk << (lg - s));
                uint64_t *p1 = p0 + t;
                for (uint32_t j = 0u; j < t; j++) {
                    uint64_t u = p0[j];
                    uint64_t v = b_mul_sh(p1[j], w, ws, p);
                    p0[j] = b_add(u, v, p);
                    p1[j] = b_sub(u, v, p);
                }
            }
        }
    }
}

static void base_ntt_inv(const base_ntt_plan *pl, uint64_t *a, uint32_t n,
                         int par)
{
    const uint64_t p = pl->p;
    const uint32_t lg = log2_u32(n);
    const uint64_t *tw = pl->tw_i;
    const uint64_t *tws = pl->tw_is;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (int s = (int)lg - 1; s >= 0; s--) {
        const uint32_t su = (uint32_t)s;
        const uint32_t m = 1u << su;
        const uint32_t t = n >> (su + 1u);
        if (par && n >= 32768u) {
            const uint32_t total = n >> 1;
            const uint32_t t_lg = lg - 1u - su;
            const uint32_t t_mask = t - 1u;
            dispatch_apply(POLY_VS_PARTS, dq, ^(size_t tid) {
                const uint32_t b0 = (uint32_t)(((uint64_t)total * tid) / POLY_VS_PARTS);
                const uint32_t b1 = (uint32_t)(((uint64_t)total * (tid + 1u)) / POLY_VS_PARTS);
                for (uint32_t bf = b0; bf < b1;) {
                    const uint32_t blk = bf >> t_lg;
                    const uint32_t j0 = bf & t_mask;
                    const uint32_t rem = t - j0;
                    const uint32_t step = (b1 - bf) < rem ? (b1 - bf) : rem;
                    const uint64_t w = tw[m + blk];
                    const uint64_t ws = tws[m + blk];
                    uint64_t *p0 = a + ((size_t)blk << (t_lg + 1u)) + j0;
                    uint64_t *p1 = p0 + t;
                    for (uint32_t j = 0u; j < step; j++) {
                        uint64_t u = p0[j];
                        uint64_t v = p1[j];
                        p0[j] = b_add(u, v, p);
                        p1[j] = b_mul_sh(b_sub(u, v, p), w, ws, p);
                    }
                    bf += step;
                }
            });
        } else {
            for (uint32_t blk = 0u; blk < m; blk++) {
                const uint64_t w = tw[m + blk];
                const uint64_t ws = tws[m + blk];
                uint64_t *p0 = a + ((size_t)blk << (lg - su));
                uint64_t *p1 = p0 + t;
                for (uint32_t j = 0u; j < t; j++) {
                    uint64_t u = p0[j];
                    uint64_t v = p1[j];
                    p0[j] = b_add(u, v, p);
                    p1[j] = b_mul_sh(b_sub(u, v, p), w, ws, p);
                }
            }
        }
    }
    const uint64_t sc = pl->n_inv[lg], scs = pl->n_inv_sh[lg];
    if (par && n >= 32768u) {
        dispatch_apply(POLY_VS_PARTS, dq, ^(size_t tid) {
            const uint32_t i0 = (uint32_t)(((uint64_t)n * tid) / POLY_VS_PARTS);
            const uint32_t i1 = (uint32_t)(((uint64_t)n * (tid + 1u)) / POLY_VS_PARTS);
            for (uint32_t i = i0; i < i1; i++) a[i] = b_mul_sh(a[i], sc, scs, p);
        });
    } else {
        for (uint32_t i = 0u; i < n; i++) a[i] = b_mul_sh(a[i], sc, scs, p);
    }
}

static void base_mul_with_ws(const base_ntt_plan *pl, const uint64_t *a,
                             uint32_t la, const uint64_t *b, uint32_t lb,
                             uint64_t *out, uint64_t *fa, uint64_t *fb, int par)
{
    const uint32_t lo = la + lb - 1u;
    const uint32_t n = next_pow2_u32(lo);
    const uint64_t p = pl->p;
    memcpy(fa, a, (size_t)la * 8u);
    memset(fa + la, 0, (size_t)(n - la) * 8u);
    memcpy(fb, b, (size_t)lb * 8u);
    memset(fb + lb, 0, (size_t)(n - lb) * 8u);
    base_ntt_fwd(pl, fa, n, par);
    base_ntt_fwd(pl, fb, n, par);
    if (par && n >= 32768u) {
        dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(POLY_VS_PARTS, dq, ^(size_t tid) {
            const uint32_t i0 = (uint32_t)(((uint64_t)n * tid) / POLY_VS_PARTS);
            const uint32_t i1 = (uint32_t)(((uint64_t)n * (tid + 1u)) / POLY_VS_PARTS);
            for (uint32_t i = i0; i < i1; i++) fa[i] = b_mul(fa[i], fb[i], p);
        });
    } else {
        for (uint32_t i = 0u; i < n; i++) fa[i] = b_mul(fa[i], fb[i], p);
    }
    base_ntt_inv(pl, fa, n, par);
    memcpy(out, fa, (size_t)lo * 8u);
}

static void base_inv_with_ws(const base_ntt_plan *pl, const uint64_t *a,
                             uint32_t la, uint32_t n_out, uint64_t *out,
                             uint64_t *ta, uint64_t *tb, uint64_t *te, int par)
{
    const uint64_t p = pl->p;
    out[0] = b_inv(a[0], p);
    uint32_t m = 1u;
    while (m < n_out) {
        const uint32_t n2 = m << 1;
        const uint32_t L = n2 < n_out ? n2 : n_out;
        const uint32_t alen = L < la ? L : la;
        memcpy(ta, a, (size_t)alen * 8u);
        memset(ta + alen, 0, (size_t)(n2 - alen) * 8u);
        memcpy(tb, out, (size_t)m * 8u);
        memset(tb + m, 0, (size_t)m * 8u);
        base_ntt_fwd(pl, ta, n2, par);
        base_ntt_fwd(pl, tb, n2, par);
        for (uint32_t i = 0u; i < n2; i++) te[i] = b_mul(ta[i], tb[i], p);
        base_ntt_inv(pl, te, n2, par);
        memcpy(te, te + m, (size_t)m * 8u);
        memset(te + m, 0, (size_t)m * 8u);
        base_ntt_fwd(pl, te, n2, par);
        for (uint32_t i = 0u; i < n2; i++) {
            te[i] = b_neg(b_mul(tb[i], te[i], p), p);
        }
        base_ntt_inv(pl, te, n2, par);
        memcpy(out + m, te, (size_t)(L - m) * 8u);
        m = n2;
    }
}

static void base_divrem_gcd(const base_ntt_plan *pl, const uint64_t *a,
                            uint32_t la, const uint64_t *b, uint32_t lb,
                            uint64_t *q, uint64_t *r, uint64_t *ws)
{
    const uint64_t p = pl->p;
    const uint32_t ql = la - lb + 1u;
    const uint32_t db = lb - 1u;
    const uint32_t n_big = next_pow2_u32(2u * la);
    uint64_t *rev_a = ws;
    uint64_t *rev_b = rev_a + la;
    uint64_t *inv_b = rev_b + la;
    uint64_t *prod = inv_b + la;
    uint64_t *ta = prod + 2u * la;
    uint64_t *tb = ta + n_big;
    uint64_t *te = tb + n_big;
    for (uint32_t i = 0u; i < ql; i++) rev_a[i] = a[la - 1u - i];
    const uint32_t rbl = ql < lb ? ql : lb;
    for (uint32_t i = 0u; i < rbl; i++) rev_b[i] = b[lb - 1u - i];
    base_inv_with_ws(pl, rev_b, rbl, ql, inv_b, ta, tb, te, 1);
    base_mul_with_ws(pl, rev_a, ql, inv_b, ql, prod, ta, tb, 1);
    memset(q, 0, (size_t)la * 8u);
    for (uint32_t i = 0u; i < ql; i++) q[i] = prod[ql - 1u - i];
    const uint32_t qt = ql < db ? ql : db;
    base_mul_with_ws(pl, q, qt, b, db, prod, ta, tb, 1);
    memset(r, 0, (size_t)lb * 8u);
    for (uint32_t i = 0u; i < db; i++) r[i] = b_sub(a[i], prod[i], p);
}

// Zero-malloc subproduct tree + BLS eval + Lagrange interp baseline
typedef struct base_tree_ws {
    uint32_t m, K, lg_k;
    uint64_t *coeff; // (lg_k - 4) * K
    uint64_t *ntt;   // (lg_k - 5) * 2 * K
    uint64_t *u0;    // K
    uint64_t *u1;    // K
    uint64_t *tmp;   // 16 * K (0..11K+1 eval scratch, 12K..16K interp scratch)
    uint64_t *w_tmp; // POLY_VS_PARTS * 4 * K (per-thread level scratch)
} base_tree_ws;

static int base_tree_ws_init(base_tree_ws *w, uint32_t m, uint32_t n_threads)
{
    memset(w, 0, sizeof *w);
    const uint32_t K = next_pow2_u32(m < 64u ? 64u : m);
    const uint32_t lg_k = log2_u32(K);
    const uint32_t nlvl = lg_k - 5u + 1u;
    w->m = m; w->K = K; w->lg_k = lg_k;
    w->coeff = (uint64_t *)malloc((size_t)nlvl * K * 8u);
    w->ntt = (uint64_t *)malloc((size_t)(nlvl - 1u) * 2u * K * 8u);
    w->u0 = (uint64_t *)malloc((size_t)K * 8u);
    w->u1 = (uint64_t *)malloc((size_t)K * 8u);
    w->tmp = (uint64_t *)malloc((size_t)16u * K * 8u);
    w->w_tmp = (uint64_t *)malloc((size_t)n_threads * 4u * K * 8u);
    return w->coeff && w->ntt && w->u0 && w->u1 && w->tmp && w->w_tmp;
}

static void base_tree_ws_free(base_tree_ws *w)
{
    free(w->coeff); free(w->ntt); free(w->u0);
    free(w->u1); free(w->tmp); free(w->w_tmp);
    memset(w, 0, sizeof *w);
}

static void base_leaf_prod(uint64_t p, const uint64_t *pts, uint32_t d,
                           uint64_t *out)
{
    out[0] = 1ull;
    for (uint32_t i = 0u; i < d; i++) {
        uint64_t xi = pts[i];
        out[i + 1u] = 1ull;
        for (uint32_t j = i; j > 0u; j--) {
            out[j] = b_sub(out[j - 1u], b_mul(out[j], xi, p), p);
        }
        out[0] = b_neg(b_mul(out[0], xi, p), p);
    }
}

static void base_leaf_eval_rec(uint64_t p, const uint64_t *pts,
                               const uint64_t *u, uint32_t d, uint64_t *out)
{
    if (d == 1u) { out[0] = u[0]; return; }
    const uint32_t dL = d >> 1, dR = d - dL;
    uint64_t mL[17], mR[17], uL[16], uR[16];
    base_leaf_prod(p, pts, dL, mL);
    base_leaf_prod(p, pts + dL, dR, mR);
    for (uint32_t k = 0u; k < dL; k++) {
        uint64_t acc = 0ull;
        for (uint32_t r = 0u; r <= dR; r++) {
            acc = b_add(acc, b_mul(u[k + r], mR[dR - r], p), p);
        }
        uL[k] = acc;
    }
    for (uint32_t k = 0u; k < dR; k++) {
        uint64_t acc = 0ull;
        for (uint32_t r = 0u; r <= dL; r++) {
            acc = b_add(acc, b_mul(u[k + r], mL[dL - r], p), p);
        }
        uR[k] = acc;
    }
    base_leaf_eval_rec(p, pts, uL, dL, out);
    base_leaf_eval_rec(p, pts + dL, uR, dR, out + dL);
}

static void base_leaf_interp_rec(uint64_t p, const uint64_t *pts,
                                 const uint64_t *w, uint32_t d, uint64_t *ro,
                                 uint64_t *mo)
{
    if (d == 1u) { ro[0] = w[0]; mo[0] = b_neg(pts[0], p); mo[1] = 1ull; return; }
    const uint32_t dL = d >> 1, dR = d - dL;
    uint64_t rL[16], rR[16], mL[17], mR[17];
    base_leaf_interp_rec(p, pts, w, dL, rL, mL);
    base_leaf_interp_rec(p, pts + dL, w + dL, dR, rR, mR);
    memset(mo, 0, (size_t)(d + 1u) * 8u);
    for (uint32_t i = 0u; i <= dL; i++)
        for (uint32_t j = 0u; j <= dR; j++)
            mo[i + j] = b_add(mo[i + j], b_mul(mL[i], mR[j], p), p);
    memset(ro, 0, (size_t)d * 8u);
    for (uint32_t i = 0u; i < dL; i++)
        for (uint32_t j = 0u; j <= dR; j++)
            ro[i + j] = b_add(ro[i + j], b_mul(rL[i], mR[j], p), p);
    for (uint32_t i = 0u; i < dR; i++)
        for (uint32_t j = 0u; j <= dL; j++)
            ro[i + j] = b_add(ro[i + j], b_mul(rR[i], mL[j], p), p);
}

static void base_tree_build_gcd(const base_ntt_plan *pl, const uint64_t *pts,
                                base_tree_ws *T, int par)
{
    const uint64_t p = pl->p;
    const uint32_t K = T->K, m = T->m, l0 = 5u;
    const uint32_t n_leaves = K >> l0;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    if (par) {
        dispatch_apply(POLY_VS_PARTS, dq, ^(size_t tid) {
            const uint32_t j0 = (uint32_t)(((uint64_t)n_leaves * tid) / POLY_VS_PARTS);
            const uint32_t j1 = (uint32_t)(((uint64_t)n_leaves * (tid + 1u)) / POLY_VS_PARTS);
            uint64_t tmp[33];
            for (uint32_t j = j0; j < j1; j++) {
                const uint32_t st = j * 32u;
                const uint32_t d = st >= m ? 0u : ((m - st) < 32u ? (m - st) : 32u);
                base_leaf_prod(p, pts + st, d, tmp);
                memcpy(T->coeff + (size_t)j * 32u, tmp, 32u * 8u);
            }
        });
    } else {
        uint64_t tmp[33];
        for (uint32_t j = 0u; j < n_leaves; j++) {
            const uint32_t st = j * 32u;
            const uint32_t d = st >= m ? 0u : ((m - st) < 32u ? (m - st) : 32u);
            base_leaf_prod(p, pts + st, d, tmp);
            memcpy(T->coeff + (size_t)j * 32u, tmp, 32u * 8u);
        }
    }
    for (uint32_t l = l0; l < T->lg_k; l++) {
        const uint32_t s = 1u << l, s2 = s << 1;
        const uint32_t n_par = K >> (l + 1u);
        const uint64_t *src = T->coeff + (size_t)(l - l0) * K;
        uint64_t *dst = T->coeff + (size_t)(l + 1u - l0) * K;
        uint64_t *ntt = T->ntt + (size_t)(l - l0) * (2u * K);
        if (par && n_par >= 4u) {
            const uint32_t nt = n_par < POLY_VS_PARTS ? n_par : POLY_VS_PARTS;
            dispatch_apply(nt, dq, ^(size_t tid) {
                const uint32_t j0 = (uint32_t)(((uint64_t)n_par * tid) / nt);
                const uint32_t j1 = (uint32_t)(((uint64_t)n_par * (tid + 1u)) / nt);
                uint64_t *prod = T->w_tmp + (size_t)tid * 4u * K;
                for (uint32_t j = j0; j < j1; j++) {
                    uint64_t *nL = ntt + (size_t)(2u * j) * s2;
                    uint64_t *nR = ntt + (size_t)(2u * j + 1u) * s2;
                    memcpy(nL, src + (size_t)(2u * j) * s, (size_t)s * 8u);
                    nL[s] = 1ull; memset(nL + s + 1u, 0, (size_t)(s - 1u) * 8u);
                    memcpy(nR, src + (size_t)(2u * j + 1u) * s, (size_t)s * 8u);
                    nR[s] = 1ull; memset(nR + s + 1u, 0, (size_t)(s - 1u) * 8u);
                    base_ntt_fwd(pl, nL, s2, 0);
                    base_ntt_fwd(pl, nR, s2, 0);
                    for (uint32_t k = 0u; k < s2; k++) prod[k] = b_mul(nL[k], nR[k], p);
                    base_ntt_inv(pl, prod, s2, 0);
                    prod[0] = b_sub(prod[0], 1ull, p);
                    memcpy(dst + (size_t)j * s2, prod, (size_t)s2 * 8u);
                }
            });
        } else {
            uint64_t *prod = T->w_tmp;
            for (uint32_t j = 0u; j < n_par; j++) {
                uint64_t *nL = ntt + (size_t)(2u * j) * s2;
                uint64_t *nR = ntt + (size_t)(2u * j + 1u) * s2;
                memcpy(nL, src + (size_t)(2u * j) * s, (size_t)s * 8u);
                nL[s] = 1ull; memset(nL + s + 1u, 0, (size_t)(s - 1u) * 8u);
                memcpy(nR, src + (size_t)(2u * j + 1u) * s, (size_t)s * 8u);
                nR[s] = 1ull; memset(nR + s + 1u, 0, (size_t)(s - 1u) * 8u);
                base_ntt_fwd(pl, nL, s2, par);
                base_ntt_fwd(pl, nR, s2, par);
                for (uint32_t k = 0u; k < s2; k++) prod[k] = b_mul(nL[k], nR[k], p);
                base_ntt_inv(pl, prod, s2, par);
                prod[0] = b_sub(prod[0], 1ull, p);
                memcpy(dst + (size_t)j * s2, prod, (size_t)s2 * 8u);
            }
        }
    }
}

static void base_tree_eval_gcd(const base_ntt_plan *pl, const base_tree_ws *T,
                               const uint64_t *pts, const uint64_t *poly,
                               uint64_t *out, int par)
{
    const uint64_t p = pl->p;
    const uint32_t K = T->K, m = T->m, l0 = 5u;
    const uint64_t *root = T->coeff + (size_t)(T->lg_k - l0) * K;
    uint64_t *rev_m = T->tmp;
    uint64_t *inv_m = rev_m + K + 1u;
    uint64_t *inv_r = inv_m + K;
    uint64_t *prod = inv_r + K;
    uint64_t *ta = prod + 2u * K;
    uint64_t *tb = ta + 2u * K;
    uint64_t *te = tb + 2u * K;
    rev_m[0] = 1ull;
    for (uint32_t i = 1u; i <= m; i++) rev_m[i] = root[m - i];
    base_inv_with_ws(pl, rev_m, m + 1u, m, inv_m, ta, tb, te, par);
    for (uint32_t i = 0u; i < m; i++) inv_r[i] = inv_m[m - 1u - i];
    base_mul_with_ws(pl, poly, m, inv_r, m, prod, ta, tb, par);
    memcpy(T->u0, prod + (m - 1u), (size_t)m * 8u);

    uint64_t *cur = T->u0, *nxt = T->u1;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (int l = (int)T->lg_k - 1; l >= (int)l0; l--) {
        const uint32_t s = 1u << (uint32_t)l, s2 = s << 1;
        const uint32_t n_par = K >> ((uint32_t)l + 1u);
        const uint64_t *ntt = T->ntt + (size_t)((uint32_t)l - l0) * (2u * K);
        if (par && n_par >= 4u) {
            const uint32_t nt = n_par < POLY_VS_PARTS ? n_par : POLY_VS_PARTS;
            dispatch_apply(nt, dq, ^(size_t tid) {
                const uint32_t j0 = (uint32_t)(((uint64_t)n_par * tid) / nt);
                const uint32_t j1 = (uint32_t)(((uint64_t)n_par * (tid + 1u)) / nt);
                uint64_t *uhat = T->w_tmp + (size_t)tid * 4u * K;
                uint64_t *w = uhat + 2u * K;
                for (uint32_t j = j0; j < j1; j++) {
                    memcpy(uhat, cur + (size_t)j * s2, (size_t)s2 * 8u);
                    base_ntt_fwd(pl, uhat, s2, 0);
                    const uint64_t *nL = ntt + (size_t)(2u * j) * s2;
                    const uint64_t *nR = ntt + (size_t)(2u * j + 1u) * s2;
                    for (uint32_t k = 0u; k < s2; k++) w[k] = b_mul(uhat[k], nR[k], p);
                    base_ntt_inv(pl, w, s2, 0);
                    memcpy(nxt + (size_t)(2u * j) * s, w + s, (size_t)s * 8u);
                    for (uint32_t k = 0u; k < s2; k++) w[k] = b_mul(uhat[k], nL[k], p);
                    base_ntt_inv(pl, w, s2, 0);
                    memcpy(nxt + (size_t)(2u * j + 1u) * s, w + s, (size_t)s * 8u);
                }
            });
        } else {
            uint64_t *uhat = T->w_tmp;
            uint64_t *w = uhat + 2u * K;
            for (uint32_t j = 0u; j < n_par; j++) {
                memcpy(uhat, cur + (size_t)j * s2, (size_t)s2 * 8u);
                base_ntt_fwd(pl, uhat, s2, par);
                const uint64_t *nL = ntt + (size_t)(2u * j) * s2;
                const uint64_t *nR = ntt + (size_t)(2u * j + 1u) * s2;
                for (uint32_t k = 0u; k < s2; k++) w[k] = b_mul(uhat[k], nR[k], p);
                base_ntt_inv(pl, w, s2, par);
                memcpy(nxt + (size_t)(2u * j) * s, w + s, (size_t)s * 8u);
                for (uint32_t k = 0u; k < s2; k++) w[k] = b_mul(uhat[k], nL[k], p);
                base_ntt_inv(pl, w, s2, par);
                memcpy(nxt + (size_t)(2u * j + 1u) * s, w + s, (size_t)s * 8u);
            }
        }
        uint64_t *swp = cur; cur = nxt; nxt = swp;
    }
    const uint32_t n_leaves = K >> l0;
    if (par) {
        dispatch_apply(POLY_VS_PARTS, dq, ^(size_t tid) {
            const uint32_t j0 = (uint32_t)(((uint64_t)n_leaves * tid) / POLY_VS_PARTS);
            const uint32_t j1 = (uint32_t)(((uint64_t)n_leaves * (tid + 1u)) / POLY_VS_PARTS);
            for (uint32_t j = j0; j < j1; j++) {
                base_leaf_eval_rec(p, pts + (size_t)j * 32u,
                                   cur + (size_t)j * 32u, 32u,
                                   out + (size_t)j * 32u);
            }
        });
    } else {
        for (uint32_t j = 0u; j < n_leaves; j++) {
            base_leaf_eval_rec(p, pts + (size_t)j * 32u, cur + (size_t)j * 32u,
                               32u, out + (size_t)j * 32u);
        }
    }
}

static void base_interp_gcd(const base_ntt_plan *pl, base_tree_ws *T,
                            const uint64_t *xs, const uint64_t *ys,
                            uint64_t *out)
{
    const uint64_t p = pl->p;
    const uint32_t K = T->K, n = T->m, l0 = 5u;
    base_tree_build_gcd(pl, xs, T, 1);
    const uint64_t *root = T->coeff + (size_t)(T->lg_k - l0) * K;
    uint64_t *mder = T->tmp + 12u * K;
    uint64_t *dvals = mder + K;
    uint64_t *pref = dvals + K;
    uint64_t *weights = pref + K;
    for (uint32_t k = 1u; k < n; k++) mder[k - 1u] = b_mul(root[k], k, p);
    mder[n - 1u] = n % p;
    base_tree_eval_gcd(pl, T, xs, mder, dvals, 1);
    uint64_t acc = 1ull;
    for (uint32_t i = 0u; i < n; i++) {
        pref[i] = acc;
        acc = b_mul(acc, dvals[i], p);
    }
    uint64_t inv_all = b_inv(acc, p);
    for (int64_t i = (int64_t)n - 1; i >= 0; i--) {
        uint64_t inv_i = b_mul(inv_all, pref[i], p);
        inv_all = b_mul(inv_all, dvals[i], p);
        weights[i] = b_mul(ys[i], inv_i, p);
    }
    const uint32_t n_leaves = K >> l0;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(POLY_VS_PARTS, dq, ^(size_t tid) {
        const uint32_t j0 = (uint32_t)(((uint64_t)n_leaves * tid) / POLY_VS_PARTS);
        const uint32_t j1 = (uint32_t)(((uint64_t)n_leaves * (tid + 1u)) / POLY_VS_PARTS);
        uint64_t mt[33];
        for (uint32_t j = j0; j < j1; j++) {
            base_leaf_interp_rec(p, xs + (size_t)j * 32u,
                                 weights + (size_t)j * 32u, 32u,
                                 T->u0 + (size_t)j * 32u, mt);
        }
    });
    uint64_t *cur = T->u0, *nxt = T->u1;
    for (uint32_t l = l0; l < T->lg_k; l++) {
        const uint32_t s = 1u << l, s2 = s << 1;
        const uint32_t n_par = K >> (l + 1u);
        const uint64_t *ntt = T->ntt + (size_t)(l - l0) * (2u * K);
        if (n_par >= 4u) {
            const uint32_t nt = n_par < POLY_VS_PARTS ? n_par : POLY_VS_PARTS;
            dispatch_apply(nt, dq, ^(size_t tid) {
                const uint32_t j0 = (uint32_t)(((uint64_t)n_par * tid) / nt);
                const uint32_t j1 = (uint32_t)(((uint64_t)n_par * (tid + 1u)) / nt);
                uint64_t *tL = T->w_tmp + (size_t)tid * 4u * K;
                uint64_t *tR = tL + 2u * K;
                for (uint32_t j = j0; j < j1; j++) {
                    memcpy(tL, cur + (size_t)(2u * j) * s, (size_t)s * 8u);
                    memset(tL + s, 0, (size_t)s * 8u);
                    memcpy(tR, cur + (size_t)(2u * j + 1u) * s, (size_t)s * 8u);
                    memset(tR + s, 0, (size_t)s * 8u);
                    base_ntt_fwd(pl, tL, s2, 0);
                    base_ntt_fwd(pl, tR, s2, 0);
                    const uint64_t *nL = ntt + (size_t)(2u * j) * s2;
                    const uint64_t *nR = ntt + (size_t)(2u * j + 1u) * s2;
                    for (uint32_t k = 0u; k < s2; k++) {
                        tL[k] = b_add(b_mul(tL[k], nR[k], p), b_mul(tR[k], nL[k], p), p);
                    }
                    base_ntt_inv(pl, tL, s2, 0);
                    memcpy(nxt + (size_t)j * s2, tL, (size_t)s2 * 8u);
                }
            });
        } else {
            uint64_t *tL = T->w_tmp, *tR = tL + 2u * K;
            for (uint32_t j = 0u; j < n_par; j++) {
                memcpy(tL, cur + (size_t)(2u * j) * s, (size_t)s * 8u);
                memset(tL + s, 0, (size_t)s * 8u);
                memcpy(tR, cur + (size_t)(2u * j + 1u) * s, (size_t)s * 8u);
                memset(tR + s, 0, (size_t)s * 8u);
                base_ntt_fwd(pl, tL, s2, 1);
                base_ntt_fwd(pl, tR, s2, 1);
                const uint64_t *nL = ntt + (size_t)(2u * j) * s2;
                const uint64_t *nR = ntt + (size_t)(2u * j + 1u) * s2;
                for (uint32_t k = 0u; k < s2; k++) {
                    tL[k] = b_add(b_mul(tL[k], nR[k], p), b_mul(tR[k], nL[k], p), p);
                }
                base_ntt_inv(pl, tL, s2, 1);
                memcpy(nxt + (size_t)j * s2, tL, (size_t)s2 * 8u);
            }
        }
        uint64_t *swp = cur; cur = nxt; nxt = swp;
    }
    memcpy(out, cur, (size_t)n * 8u);
}

// Zero-malloc extended Euclidean GCD for one pair using preallocated 6*cap ws
static void base_gcd_one_ws(uint64_t p, const uint64_t *a_in, const uint64_t *b_in,
                            uint32_t len, uint64_t *g_out, uint64_t *u_out,
                            uint64_t *v_out, uint64_t *ws)
{
    const uint32_t cap = len + 1u;
    uint64_t *r0 = ws, *r1 = ws + cap;
    uint64_t *u0 = r1 + cap, *u1 = u0 + cap;
    uint64_t *v0 = u1 + cap, *v1 = v0 + cap;
    memcpy(r0, a_in, (size_t)len * 8u);
    memcpy(r1, b_in, (size_t)len * 8u);
    memset(u0, 0, (size_t)cap * 8u);
    memset(u1, 0, (size_t)cap * 8u);
    memset(v0, 0, (size_t)cap * 8u);
    memset(v1, 0, (size_t)cap * 8u);
    u0[0] = 1ull;
    v1[0] = 1ull;
    uint32_t l0 = len, l1 = len;
    while (l0 > 0u && r0[l0 - 1u] == 0ull) l0--;
    while (l1 > 0u && r1[l1 - 1u] == 0ull) l1--;
    uint32_t lu0 = 1u, lu1 = 0u, lv0 = 0u, lv1 = 1u;
    while (l1 > 0u) {
        if (l0 < l1) {
            uint64_t *tp; uint32_t tl;
            tp = r0; r0 = r1; r1 = tp; tl = l0; l0 = l1; l1 = tl;
            tp = u0; u0 = u1; u1 = tp; tl = lu0; lu0 = lu1; lu1 = tl;
            tp = v0; v0 = v1; v1 = tp; tl = lv0; lv0 = lv1; lv1 = tl;
            continue;
        }
        const uint64_t lc0 = r0[l0 - 1u], lc1 = r1[l1 - 1u];
        const uint32_t sh = l0 - l1;
        for (uint32_t i = 0u; i < sh; i++) r0[i] = b_mul(r0[i], lc1, p);
        for (uint32_t i = 0u; i < l1; i++) {
            r0[i + sh] = b_sub(b_mul(r0[i + sh], lc1, p), b_mul(r1[i], lc0, p), p);
        }
        while (l0 > 0u && r0[l0 - 1u] == 0ull) l0--;
        const uint32_t nu = (lu1 > 0u && lu1 + sh > lu0) ? (lu1 + sh) : lu0;
        for (uint32_t i = 0u; i < nu; i++) {
            uint64_t a0 = i < lu0 ? b_mul(u0[i], lc1, p) : 0ull;
            uint64_t a1 = (i >= sh && (i - sh) < lu1) ? b_mul(u1[i - sh], lc0, p) : 0ull;
            u0[i] = b_sub(a0, a1, p);
        }
        lu0 = nu;
        while (lu0 > 0u && u0[lu0 - 1u] == 0ull) lu0--;
        const uint32_t nv = (lv1 > 0u && lv1 + sh > lv0) ? (lv1 + sh) : lv0;
        for (uint32_t i = 0u; i < nv; i++) {
            uint64_t a0 = i < lv0 ? b_mul(v0[i], lc1, p) : 0ull;
            uint64_t a1 = (i >= sh && (i - sh) < lv1) ? b_mul(v1[i - sh], lc0, p) : 0ull;
            v0[i] = b_sub(a0, a1, p);
        }
        lv0 = nv;
        while (lv0 > 0u && v0[lv0 - 1u] == 0ull) lv0--;
    }
    memset(g_out, 0, (size_t)len * 8u);
    memset(u_out, 0, (size_t)len * 8u);
    memset(v_out, 0, (size_t)len * 8u);
    if (l0 > 0u) {
        const uint64_t iv = b_inv(r0[l0 - 1u], p);
        for (uint32_t i = 0u; i < l0; i++) g_out[i] = b_mul(r0[i], iv, p);
        for (uint32_t i = 0u; i < lu0 && i < len; i++) u_out[i] = b_mul(u0[i], iv, p);
        for (uint32_t i = 0u; i < lv0 && i < len; i++) v_out[i] = b_mul(v0[i], iv, p);
    }
}

static int cmp_root_f32(const void *pa, const void *pb)
{
    const float *a = (const float *)pa, *b = (const float *)pb;
    if (a[0] < b[0]) return -1;
    if (a[0] > b[0]) return 1;
    if (a[1] < b[1]) return -1;
    if (a[1] > b[1]) return 1;
    return 0;
}

// Zero-malloc 10-core GCD double-precision Aberth-Ehrlich baseline
static void base_aberth_one(const float *coeffs, uint32_t deg, float *out)
{
    double a[BM_POLY_MAX_ROOTS_DEG + 1u];
    double scale = 0.0;
    for (uint32_t k = 0u; k <= deg; k++) {
        a[k] = (double)coeffs[k];
        if (fabs(a[k]) > scale) scale = fabs(a[k]);
    }
    int se = 0;
    (void)frexp(scale, &se);
    for (uint32_t k = 0u; k <= deg; k++) a[k] = ldexp(a[k], -se);
    double zr[BM_POLY_MAX_ROOTS_DEG], zi[BM_POLY_MAX_ROOTS_DEG];
    uint8_t conv[BM_POLY_MAX_ROOTS_DEG];
    memset(conv, 0, deg);
    double rad = pow(fmax(fabs(a[0]), 1e-30) / fabs(a[deg]), 1.0 / (double)deg);
    for (uint32_t k = 0u; k < deg; k++) {
        double ang = 0.1234567 + (2.0 * M_PI * (double)k) / (double)deg;
        zr[k] = rad * cos(ang);
        zi[k] = rad * sin(ang);
    }
    for (uint32_t it = 0u; it < 256u; it++) {
        uint32_t nc = 0u;
        for (uint32_t k = 0u; k < deg; k++) {
            if (conv[k]) { nc++; continue; }
            double x = zr[k], y = zi[k], az = hypot(x, y);
            double pr = a[deg], pi = 0.0, dpr = 0.0, dpi = 0.0, bnd = fabs(a[deg]);
            double nr, ni;
            if (az <= 1.0) {
                for (int j = (int)deg - 1; j >= 0; j--) {
                    double tdpr = dpr * x - dpi * y + pr;
                    dpi = dpr * y + dpi * x + pi;
                    dpr = tdpr;
                    double tpr = pr * x - pi * y + a[j];
                    pi = pr * y + pi * x;
                    pr = tpr;
                    bnd = bnd * az + fabs(a[j]);
                }
                if (hypot(pr, pi) <= 1e-6 * bnd) { conv[k] = 1u; nc++; continue; }
                double den = dpr * dpr + dpi * dpi;
                nr = (pr * dpr + pi * dpi) / den;
                ni = (pi * dpr - pr * dpi) / den;
            } else {
                double d2 = x * x + y * y, ur = x / d2, ui = -y / d2, au = hypot(ur, ui);
                double qr = a[0], qi = 0.0, dqr = 0.0, dqi = 0.0;
                bnd = fabs(a[0]);
                for (uint32_t j = 1u; j <= deg; j++) {
                    double tdqr = dqr * ur - dqi * ui + qr;
                    dqi = dqr * ui + dqi * ur + qi;
                    dqr = tdqr;
                    double tqr = qr * ur - qi * ui + a[j];
                    qi = qr * ui + qi * ur;
                    qr = tqr;
                    bnd = bnd * au + fabs(a[j]);
                }
                if (hypot(qr, qi) <= 1e-6 * bnd) { conv[k] = 1u; nc++; continue; }
                double dr = (double)deg * qr - (ur * dqr - ui * dqi);
                double di = (double)deg * qi - (ur * dqi + ui * dqr);
                double den = dr * dr + di * di;
                double t0r = (qr * dr + qi * di) / den;
                double t0i = (qi * dr - qr * di) / den;
                nr = x * t0r - y * t0i;
                ni = x * t0i + y * t0r;
            }
            double sr = 0.0, si = 0.0;
            for (uint32_t j = 0u; j < deg; j++) {
                if (j == k) continue;
                double dx = x - zr[j], dy = y - zi[j];
                double d2 = dx * dx + dy * dy;
                if (d2 == 0.0) continue;
                sr += dx / d2;
                si -= dy / d2;
            }
            double ar = 1.0 - (nr * sr - ni * si);
            double ai = -(nr * si + ni * sr);
            double aden = ar * ar + ai * ai;
            zr[k] -= (nr * ar + ni * ai) / aden;
            zi[k] -= (ni * ar - nr * ai) / aden;
        }
        if (nc == deg) break;
    }
    for (uint32_t k = 0u; k < deg; k++) {
        float rf = (float)zr[k], imf = (float)zi[k];
        out[2u * k] = (rf == 0.0f) ? 0.0f : rf;
        out[2u * k + 1u] = (imf == 0.0f) ? 0.0f : imf;
    }
    qsort(out, deg, 2u * sizeof(float), cmp_root_f32);
}

// ---------------------------------------------------------------------------
// Benchmark State & Helpers
// ---------------------------------------------------------------------------

typedef struct poly_vs_state {
    poly_vs_case which;
    poly_vs_cand base_cand;
    int corrupt;
    uint32_t deg;
    uint32_t len_a;
    uint32_t len_b;
    uint32_t len_o;
    uint32_t batch;

    bm_poly_context *pctx;
    bm_gpu_poly *eng;

    id<MTLBuffer> in0[2];
    id<MTLBuffer> in1[2];
    id<MTLBuffer> out0[2];
    id<MTLBuffer> out1[2];
    id<MTLBuffer> out2[2];

    // Ground-truth / verification buffers
    uint64_t *ref0;
    uint64_t *ref1;
    uint64_t *ref2;
    float *ref_roots;

    // Pre-allocated zero-malloc baseline workspaces
    base_ntt_plan bplan;
    uint64_t *bws;
    base_tree_ws *btrees;
    uint32_t n_btrees;

    // Accelerate $NEWLAPACK sgeev_ / cgeev_ per-thread workspaces
    float *lap_sA;
    float *lap_sWR;
    float *lap_sWI;
    float *lap_swork;
    __LAPACK_int lap_slwork;
    __LAPACK_float_complex *lap_cA;
    __LAPACK_float_complex *lap_cW;
    __LAPACK_float_complex *lap_cwork;
    float *lap_crwork;
    __LAPACK_int lap_clwork;
} poly_vs_state;

static void poly_vs_release(void *v)
{
    poly_vs_state *st = (poly_vs_state *)v;
    if (st == NULL) return;
    @autoreleasepool {
        for (int s = 0; s < 2; s++) {
            st->in0[s] = nil;
            st->in1[s] = nil;
            st->out0[s] = nil;
            st->out1[s] = nil;
            st->out2[s] = nil;
        }
        if (st->eng != NULL) bm_gpu_poly_free(st->eng);
        if (st->pctx != NULL) bm_poly_context_free(st->pctx);
        base_ntt_plan_free(&st->bplan);
        free(st->bws);
        if (st->btrees != NULL) {
            for (uint32_t i = 0u; i < st->n_btrees; i++) {
                base_tree_ws_free(&st->btrees[i]);
            }
            free(st->btrees);
        }
        free(st->ref0);
        free(st->ref1);
        free(st->ref2);
        free(st->ref_roots);
        free(st->lap_sA);
        free(st->lap_sWR);
        free(st->lap_sWI);
        free(st->lap_swork);
        free(st->lap_cA);
        free(st->lap_cW);
        free(st->lap_cwork);
        free(st->lap_crwork);
        free(st);
    }
}

static bm_status poly_vs_fail(poly_vs_state *st, bm_status code, char *msg,
                              size_t msz, const char *name, const char *why)
{
    snprintf(msg, msz, "%s: %s", name, why);
    poly_vs_release(st);
    return code;
}

static bm_poly_buf pbuf(id<MTLBuffer> b)
{
    bm_poly_buf r = {(__bridge void *)b, 0u};
    return r;
}

static const char *cand_name(poly_vs_cand c, poly_vs_case w)
{
    if (c == PVC_LAPACK_SGEEV) return "lapack.10T.sgeev";
    if (c == PVC_LAPACK_CGEEV) return "lapack.10T.cgeev";
    switch (w) {
    case PV_MUL: return "gcd.10T.ntt";
    case PV_DIVREM: return "gcd.10T.divrem";
    case PV_EVAL: return "gcd.10T.eval";
    case PV_INTERP: return "gcd.10T.interp";
    case PV_GCD: return "gcd.10T.euclid";
    case PV_ROOTS: return "gcd.10T.aberth";
    }
    return "gcd.10T";
}

static bm_status run_ours(poly_vs_state *st)
{
    switch (st->which) {
    case PV_MUL:
        return bm_gpu_poly_mul_mod_u64(st->eng, st->pctx, pbuf(st->in0[VS_OURS]),
                                       st->len_a, pbuf(st->in1[VS_OURS]),
                                       st->len_b, pbuf(st->out0[VS_OURS]),
                                       st->batch, NULL, NULL);
    case PV_DIVREM:
        return bm_gpu_poly_divrem_mod_u64(
            st->eng, st->pctx, pbuf(st->in0[VS_OURS]), st->len_a,
            pbuf(st->in1[VS_OURS]), st->len_b, pbuf(st->out0[VS_OURS]),
            pbuf(st->out1[VS_OURS]), st->batch, NULL, NULL);
    case PV_EVAL:
        return bm_gpu_poly_eval_mod_u64(st->eng, st->pctx, pbuf(st->in0[VS_OURS]),
                                        st->len_a, pbuf(st->in1[VS_OURS]),
                                        st->len_b, pbuf(st->out0[VS_OURS]),
                                        st->batch, NULL, NULL);
    case PV_INTERP:
        return bm_gpu_poly_interp_mod_u64(
            st->eng, st->pctx, pbuf(st->in0[VS_OURS]), pbuf(st->in1[VS_OURS]),
            st->len_a, pbuf(st->out0[VS_OURS]), st->batch, NULL, NULL);
    case PV_GCD:
        return bm_gpu_poly_gcd_mod_u64(
            st->eng, st->pctx, pbuf(st->in0[VS_OURS]), st->len_a,
            pbuf(st->in1[VS_OURS]), st->len_b, pbuf(st->out0[VS_OURS]),
            pbuf(st->out1[VS_OURS]), pbuf(st->out2[VS_OURS]), st->batch, NULL,
            NULL);
    case PV_ROOTS: {
        bm_poly_params prm = {0u, BM_POLY_FLAG_REAL_COEFFS, 256u, 1e-6f};
        return bm_gpu_poly_roots_f32(st->eng, pbuf(st->in0[VS_OURS]), st->deg,
                                     st->batch, pbuf(st->out0[VS_OURS]), &prm,
                                     NULL);
    }
    }
    return BM_ERR_ARG;
}

static bm_status run_base(poly_vs_state *st, poly_vs_cand cand)
{
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    switch (st->which) {
    case PV_MUL: {
        const uint64_t *a = (const uint64_t *)st->in0[VS_BASE].contents;
        const uint64_t *b = (const uint64_t *)st->in1[VS_BASE].contents;
        uint64_t *o = (uint64_t *)st->out0[VS_BASE].contents;
        const uint32_t n = next_pow2_u32(st->len_o);
        if (st->batch == 1u) {
            base_mul_with_ws(&st->bplan, a, st->len_a, b, st->len_b, o, st->bws,
                             st->bws + n, 1);
        } else {
            const uint32_t nt = st->batch < POLY_VS_PARTS ? st->batch : POLY_VS_PARTS;
            dispatch_apply(nt, dq, ^(size_t tid) {
                const uint32_t i0 = (uint32_t)(((uint64_t)st->batch * tid) / nt);
                const uint32_t i1 = (uint32_t)(((uint64_t)st->batch * (tid + 1u)) / nt);
                uint64_t *fa = st->bws + (size_t)tid * 2u * n;
                uint64_t *fb = fa + n;
                for (uint32_t bi = i0; bi < i1; bi++) {
                    base_mul_with_ws(&st->bplan, a + (size_t)bi * st->len_a,
                                     st->len_a, b + (size_t)bi * st->len_b,
                                     st->len_b, o + (size_t)bi * st->len_o, fa,
                                     fb, 0);
                }
            });
        }
        return BM_OK;
    }
    case PV_DIVREM: {
        const uint64_t *a = (const uint64_t *)st->in0[VS_BASE].contents;
        const uint64_t *b = (const uint64_t *)st->in1[VS_BASE].contents;
        uint64_t *q = (uint64_t *)st->out0[VS_BASE].contents;
        uint64_t *r = (uint64_t *)st->out1[VS_BASE].contents;
        base_divrem_gcd(&st->bplan, a, st->len_a, b, st->len_b, q, r, st->bws);
        return BM_OK;
    }
    case PV_EVAL: {
        const uint64_t *poly = (const uint64_t *)st->in0[VS_BASE].contents;
        const uint64_t *pts = (const uint64_t *)st->in1[VS_BASE].contents;
        uint64_t *o = (uint64_t *)st->out0[VS_BASE].contents;
        if (st->batch == 1u) {
            base_tree_build_gcd(&st->bplan, pts, &st->btrees[0], 1);
            base_tree_eval_gcd(&st->bplan, &st->btrees[0], pts, poly, o, 1);
        } else {
            const uint32_t nt = st->batch < st->n_btrees ? st->batch : st->n_btrees;
            dispatch_apply(nt, dq, ^(size_t tid) {
                const uint32_t i0 = (uint32_t)(((uint64_t)st->batch * tid) / nt);
                const uint32_t i1 = (uint32_t)(((uint64_t)st->batch * (tid + 1u)) / nt);
                for (uint32_t bi = i0; bi < i1; bi++) {
                    base_tree_build_gcd(&st->bplan, pts + (size_t)bi * st->len_b,
                                        &st->btrees[tid], 0);
                    base_tree_eval_gcd(&st->bplan, &st->btrees[tid],
                                       pts + (size_t)bi * st->len_b,
                                       poly + (size_t)bi * st->len_a,
                                       o + (size_t)bi * st->len_b, 0);
                }
            });
        }
        return BM_OK;
    }
    case PV_INTERP: {
        const uint64_t *xs = (const uint64_t *)st->in0[VS_BASE].contents;
        const uint64_t *ys = (const uint64_t *)st->in1[VS_BASE].contents;
        uint64_t *o = (uint64_t *)st->out0[VS_BASE].contents;
        base_interp_gcd(&st->bplan, &st->btrees[0], xs, ys, o);
        return BM_OK;
    }
    case PV_GCD: {
        const uint64_t *a = (const uint64_t *)st->in0[VS_BASE].contents;
        const uint64_t *b = (const uint64_t *)st->in1[VS_BASE].contents;
        uint64_t *g = (uint64_t *)st->out0[VS_BASE].contents;
        uint64_t *u = (uint64_t *)st->out1[VS_BASE].contents;
        uint64_t *v = (uint64_t *)st->out2[VS_BASE].contents;
        const uint32_t cap = st->len_a + 1u;
        const uint32_t nt = st->batch < POLY_VS_PARTS ? st->batch : POLY_VS_PARTS;
        dispatch_apply(nt, dq, ^(size_t tid) {
            const uint32_t i0 = (uint32_t)(((uint64_t)st->batch * tid) / nt);
            const uint32_t i1 = (uint32_t)(((uint64_t)st->batch * (tid + 1u)) / nt);
            uint64_t *ws = st->bws + (size_t)tid * 6u * cap;
            for (uint32_t bi = i0; bi < i1; bi++) {
                base_gcd_one_ws(POLY_VS_PRIME, a + (size_t)bi * st->len_a,
                                b + (size_t)bi * st->len_b, st->len_a,
                                g + (size_t)bi * st->len_a,
                                u + (size_t)bi * st->len_b,
                                v + (size_t)bi * st->len_a, ws);
            }
        });
        return BM_OK;
    }
    case PV_ROOTS: {
        const float *c = (const float *)st->in0[VS_BASE].contents;
        float *o = (float *)st->out0[VS_BASE].contents;
        const uint32_t d = st->deg;
        const uint32_t nt = st->batch < POLY_VS_PARTS ? st->batch : POLY_VS_PARTS;
        if (cand == PVC_GCD) {
            dispatch_apply(nt, dq, ^(size_t tid) {
                const uint32_t i0 = (uint32_t)(((uint64_t)st->batch * tid) / nt);
                const uint32_t i1 = (uint32_t)(((uint64_t)st->batch * (tid + 1u)) / nt);
                for (uint32_t bi = i0; bi < i1; bi++) {
                    base_aberth_one(c + (size_t)bi * (d + 1u), d,
                                    o + (size_t)bi * 2u * d);
                }
            });
            return BM_OK;
        }
        if (cand == PVC_LAPACK_SGEEV) {
            __block _Atomic int any_err = 0;
            dispatch_apply(nt, dq, ^(size_t tid) {
                const uint32_t i0 = (uint32_t)(((uint64_t)st->batch * tid) / nt);
                const uint32_t i1 = (uint32_t)(((uint64_t)st->batch * (tid + 1u)) / nt);
                float *A = st->lap_sA + (size_t)tid * d * d;
                float *WR = st->lap_sWR + (size_t)tid * d;
                float *WI = st->lap_sWI + (size_t)tid * d;
                float *wk = st->lap_swork + (size_t)tid * (size_t)st->lap_slwork;
                char jn = 'N';
                __LAPACK_int N = (__LAPACK_int)d, lda = N, ld = 1, lwk = st->lap_slwork;
                for (uint32_t bi = i0; bi < i1; bi++) {
                    const float *p = c + (size_t)bi * (d + 1u);
                    float inv_ld = 1.0f / p[d];
                    memset(A, 0, (size_t)d * d * sizeof(float));
                    for (uint32_t j = 0u; j + 1u < d; j++) A[(size_t)j * d + j + 1u] = 1.0f;
                    for (uint32_t i = 0u; i < d; i++) A[(size_t)(d - 1u) * d + i] = -p[i] * inv_ld;
                    __LAPACK_int info = 0;
                    sgeev_(&jn, &jn, &N, A, &lda, WR, WI, NULL, &ld, NULL, &ld, wk, &lwk, &info);
                    if (info != 0) atomic_store(&any_err, 1);
                    float *dst = o + (size_t)bi * 2u * d;
                    for (uint32_t k = 0u; k < d; k++) {
                        dst[2u * k] = (WR[k] == 0.0f) ? 0.0f : WR[k];
                        dst[2u * k + 1u] = (WI[k] == 0.0f) ? 0.0f : WI[k];
                    }
                    qsort(dst, d, 2u * sizeof(float), cmp_root_f32);
                }
            });
            return atomic_load(&any_err) ? BM_ERR_GPU : BM_OK;
        }
        // PVC_LAPACK_CGEEV
        __block _Atomic int any_err = 0;
        dispatch_apply(nt, dq, ^(size_t tid) {
            const uint32_t i0 = (uint32_t)(((uint64_t)st->batch * tid) / nt);
            const uint32_t i1 = (uint32_t)(((uint64_t)st->batch * (tid + 1u)) / nt);
            __LAPACK_float_complex *A = st->lap_cA + (size_t)tid * d * d;
            __LAPACK_float_complex *W = st->lap_cW + (size_t)tid * d;
            __LAPACK_float_complex *wk = st->lap_cwork + (size_t)tid * (size_t)st->lap_clwork;
            float *rw = st->lap_crwork + (size_t)tid * 2u * d;
            char jn = 'N';
            __LAPACK_int N = (__LAPACK_int)d, lda = N, ld = 1, lwk = st->lap_clwork;
            for (uint32_t bi = i0; bi < i1; bi++) {
                const float *p = c + (size_t)bi * (d + 1u);
                float inv_ld = 1.0f / p[d];
                memset(A, 0, (size_t)d * d * sizeof(__LAPACK_float_complex));
                for (uint32_t j = 0u; j + 1u < d; j++) {
                    A[(size_t)j * d + j + 1u] = (__LAPACK_float_complex){1.0f, 0.0f};
                }
                for (uint32_t i = 0u; i < d; i++) {
                    A[(size_t)(d - 1u) * d + i] = (__LAPACK_float_complex){-p[i] * inv_ld, 0.0f};
                }
                __LAPACK_int info = 0;
                cgeev_(&jn, &jn, &N, A, &lda, W, NULL, &ld, NULL, &ld, wk, &lwk, rw, &info);
                if (info != 0) atomic_store(&any_err, 1);
                float *dst = o + (size_t)bi * 2u * d;
                for (uint32_t k = 0u; k < d; k++) {
                    float re = crealf(W[k]), im = cimagf(W[k]);
                    dst[2u * k] = (re == 0.0f) ? 0.0f : re;
                    dst[2u * k + 1u] = (im == 0.0f) ? 0.0f : im;
                }
                qsort(dst, d, 2u * sizeof(float), cmp_root_f32);
            }
        });
        return atomic_load(&any_err) ? BM_ERR_GPU : BM_OK;
    }
    }
    return BM_ERR_ARG;
}

static void zero_out(poly_vs_state *st, int side)
{
    if (st->out0[side] != nil) memset(st->out0[side].contents, 0, st->out0[side].length);
    if (st->out1[side] != nil) memset(st->out1[side].contents, 0, st->out1[side].length);
    if (st->out2[side] != nil) memset(st->out2[side].contents, 0, st->out2[side].length);
}

static void corrupt_out(poly_vs_state *st, int side)
{
    if (st->which == PV_ROOTS) {
        ((float *)st->out0[side].contents)[0] = NAN;
    } else {
        ((uint64_t *)st->out0[side].contents)[0] ^= 1ull;
    }
}

static double roots_max_berr(const float *coeffs, const float *roots, uint32_t d)
{
    double scale = 0.0;
    for (uint32_t k = 0u; k <= d; k++) {
        if (fabs((double)coeffs[k]) > scale) scale = fabs((double)coeffs[k]);
    }
    int se = 0;
    (void)frexp(scale, &se);
    double worst = 0.0;
    for (uint32_t k = 0u; k < d; k++) {
        double x = (double)roots[2u * k], y = (double)roots[2u * k + 1u];
        if (!isfinite(x) || !isfinite(y)) return INFINITY;
        double az = hypot(x, y);
        double pr, pi = 0.0, bnd;
        if (az <= 1.0) {
            pr = ldexp((double)coeffs[d], -se);
            bnd = fabs(pr);
            for (int j = (int)d - 1; j >= 0; j--) {
                double aj = ldexp((double)coeffs[j], -se);
                double tpr = pr * x - pi * y + aj;
                pi = pr * y + pi * x;
                pr = tpr;
                bnd = bnd * az + fabs(aj);
            }
        } else {
            double d2 = x * x + y * y, ur = x / d2, ui = -y / d2, au = hypot(ur, ui);
            pr = ldexp((double)coeffs[0], -se);
            bnd = fabs(pr);
            for (uint32_t j = 1u; j <= d; j++) {
                double aj = ldexp((double)coeffs[j], -se);
                double tpr = pr * ur - pi * ui + aj;
                pi = pr * ui + pi * ur;
                pr = tpr;
                bnd = bnd * au + fabs(aj);
            }
        }
        double be = bnd > 0.0 ? hypot(pr, pi) / bnd : 0.0;
        if (be > worst) worst = be;
    }
    return worst;
}

static int verify_side(poly_vs_state *st, int side, char *txt, size_t tsz)
{
    if (st->which == PV_ROOTS) {
        const float *c = (const float *)st->in0[side].contents;
        const float *r = (const float *)st->out0[side].contents;
        const uint32_t d = st->deg;
        double worst_be = 0.0, worst_vieta = 0.0;
        uint32_t bad = 0u;
        for (uint32_t bi = 0u; bi < st->batch; bi++) {
            const float *pc = c + (size_t)bi * (d + 1u);
            const float *pr = r + (size_t)bi * 2u * d;
            double be = roots_max_berr(pc, pr, d);
            if (!isfinite(be) || be > 1e-4) bad++;
            if (isfinite(be) && be > worst_be) worst_be = be;
            double sr = 0.0, si = 0.0;
            for (uint32_t k = 0u; k < d; k++) {
                sr += (double)pr[2u * k];
                si += (double)pr[2u * k + 1u];
            }
            double es = -(double)pc[d - 1u] / (double)pc[d];
            double ve = hypot(sr - es, si);
            if (!isfinite(ve) || ve > 5e-3) bad++;
            if (isfinite(ve) && ve > worst_vieta) worst_vieta = ve;
        }
        snprintf(txt, tsz, "max_berr=%.2e vieta=%.2e bad=%u", worst_be,
                 worst_vieta, bad);
        return bad == 0u;
    }
    const size_t n0 = (size_t)st->batch * st->len_o * sizeof(uint64_t);
    int m0 = memcmp(st->out0[side].contents, st->ref0, n0);
    int m1 = 0, m2 = 0;
    if (st->which == PV_DIVREM) {
        m1 = memcmp(st->out1[side].contents, st->ref1,
                    (size_t)st->batch * st->len_b * sizeof(uint64_t));
    } else if (st->which == PV_GCD) {
        m1 = memcmp(st->out1[side].contents, st->ref1,
                    (size_t)st->batch * st->len_b * sizeof(uint64_t));
        m2 = memcmp(st->out2[side].contents, st->ref2,
                    (size_t)st->batch * st->len_a * sizeof(uint64_t));
    }
    uint64_t mism = (m0 != 0 || m1 != 0 || m2 != 0) ? 1ull : 0ull;
    if (mism != 0ull) {
        const uint64_t *got = (const uint64_t *)st->out0[side].contents;
        mism = 0ull;
        for (size_t i = 0u; i < (size_t)st->batch * st->len_o; i++) {
            if (got[i] != st->ref0[i]) mism++;
        }
        if (mism == 0ull) mism = 1ull;
    }
    snprintf(txt, tsz, "exact_mism=%llu", (unsigned long long)mism);
    return mism == 0ull;
}

static bm_status trial_base(poly_vs_state *st, poly_vs_cand cand, double *med)
{
    const uint64_t w0 = bm_cpu_now_ns();
    do {
        bm_status s = run_base(st, cand);
        if (s != BM_OK) return s;
    } while (bm_cpu_now_ns() - w0 < POLY_VS_TRIAL_WARM_NS);
    double s[POLY_VS_TRIAL_SAMPLES];
    for (int i = 0; i < POLY_VS_TRIAL_SAMPLES; i++) {
        const uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_base(st, cand);
        const uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) return rc;
        s[i] = (double)(t1 - t0);
    }
    *med = median_double(s, POLY_VS_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status poly_vs_sample(void *v, int side, uint32_t calls, uint64_t *ns)
{
    poly_vs_state *st = (poly_vs_state *)v;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = (side == VS_OURS) ? run_ours(st)
                                        : run_base(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

bm_status vs_poly_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    const char *nm = request->name;
    poly_vs_case which;
    int need_dims = 0;
    if (strcmp(nm, "poly.hetero.mul_mod.u64") == 0) {
        which = PV_MUL; need_dims = 2;
    } else if (strcmp(nm, "gpu.poly.divrem_mod.u64") == 0) {
        which = PV_DIVREM; need_dims = 1;
    } else if (strcmp(nm, "poly.hetero.eval_mod.u64") == 0) {
        which = PV_EVAL; need_dims = 2;
    } else if (strcmp(nm, "gpu.poly.interp_mod.u64") == 0) {
        which = PV_INTERP; need_dims = 1;
    } else if (strcmp(nm, "poly.hetero.gcd_mod.u64") == 0) {
        which = PV_GCD; need_dims = 2;
    } else if (strcmp(nm, "poly.hetero.roots.f32") == 0) {
        which = PV_ROOTS; need_dims = 2;
    } else {
        snprintf(message, message_size, "unknown poly case '%s'", nm);
        return BM_ERR_ARG;
    }

    if (request->dim_count != need_dims) {
        snprintf(message, message_size, "%s wants %d dimension(s)", nm,
                 need_dims);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < need_dims; i++) {
        if (request->dims[i] == 0ull ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1ull) {
            snprintf(message, message_size, "%s: dimension out of bounds", nm);
            return BM_ERR_RANGE;
        }
    }

    bm_status status = open_poly_metal(message, message_size);
    if (status != BM_OK) return status;

    @autoreleasepool {
        poly_vs_state *st = (poly_vs_state *)calloc(1u, sizeof(poly_vs_state));
        if (st == NULL) {
            snprintf(message, message_size, "%s: out of memory", nm);
            return BM_ERR_MEMORY;
        }
        st->which = which;
        st->corrupt = request->corrupt;

        uint32_t max_ntt = 4096u;
        uint64_t est_bytes = 0ull;
        double bytes = 0.0, flops = 0.0;

        if (which == PV_MUL) {
            st->len_a = (uint32_t)request->dims[0];
            st->len_b = st->len_a;
            st->batch = (uint32_t)request->dims[1];
            if (st->len_a > BM_POLY_MAX_DEG || st->batch > BM_POLY_MAX_BATCH) {
                return poly_vs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                    "mul dimensions out of range");
            }
            st->len_o = st->len_a + st->len_b - 1u;
            max_ntt = next_pow2_u32(st->len_o);
            if (max_ntt < 64u) max_ntt = 64u;
            est_bytes = (uint64_t)st->batch * max_ntt * 8ull * 10ull;
            bytes = (double)st->batch * (double)(st->len_a + st->len_b + st->len_o) * 8.0;
            flops = (double)st->batch * (double)max_ntt * (double)log2_u32(max_ntt) * 15.0;
        } else if (which == PV_DIVREM) {
            st->len_a = (uint32_t)request->dims[0];
            st->len_b = (st->len_a / 2u) + 1u;
            st->len_o = st->len_a;
            st->batch = 1u;
            if (st->len_a < 4u || st->len_a > BM_POLY_MAX_DIVREM_N) {
                return poly_vs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                    "divrem size out of range");
            }
            max_ntt = next_pow2_u32(st->len_a * 2u);
            if (max_ntt < 64u) max_ntt = 64u;
            est_bytes = (uint64_t)max_ntt * 8ull * 16ull;
            bytes = (double)(st->len_a + st->len_b) * 16.0;
            flops = (double)max_ntt * (double)log2_u32(max_ntt) * 45.0;
        } else if (which == PV_EVAL) {
            st->len_a = (uint32_t)request->dims[0];
            st->len_b = st->len_a;
            st->len_o = st->len_a;
            st->batch = (uint32_t)request->dims[1];
            if (st->len_a < 64u || (st->len_a & (st->len_a - 1u)) != 0u ||
                st->len_a > BM_POLY_MAX_EVAL_N || st->batch > BM_POLY_MAX_BATCH) {
                return poly_vs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                    "eval requires power-of-two N in [64, 262144]");
            }
            max_ntt = next_pow2_u32(st->len_a * 2u);
            est_bytes = (uint64_t)st->batch * st->len_a * 8ull * 64ull;
            bytes = (double)st->batch * (double)st->len_a * 24.0;
            double lg = (double)log2_u32(st->len_a);
            flops = (double)st->batch * (double)st->len_a * lg * lg * 8.0;
        } else if (which == PV_INTERP) {
            st->len_a = (uint32_t)request->dims[0];
            st->len_b = st->len_a;
            st->len_o = st->len_a;
            st->batch = 1u;
            if (st->len_a < 64u || (st->len_a & (st->len_a - 1u)) != 0u ||
                st->len_a > BM_POLY_MAX_INTERP_N) {
                return poly_vs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                    "interp requires power-of-two N in [64, 262144]");
            }
            max_ntt = next_pow2_u32(st->len_a * 2u);
            est_bytes = (uint64_t)st->len_a * 8ull * 128ull;
            bytes = (double)st->len_a * 24.0;
            double lg = (double)log2_u32(st->len_a);
            flops = (double)st->len_a * lg * lg * 14.0;
        } else if (which == PV_GCD) {
            st->len_a = (uint32_t)request->dims[0];
            st->len_b = st->len_a;
            st->len_o = st->len_a;
            st->batch = (uint32_t)request->dims[1];
            if (st->len_a > BM_POLY_MAX_GCD_N || st->batch > BM_POLY_MAX_BATCH) {
                return poly_vs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                    "gcd dimensions out of range");
            }
            max_ntt = next_pow2_u32(st->len_a * 2u);
            if (max_ntt < 64u) max_ntt = 64u;
            est_bytes = (uint64_t)st->batch * st->len_a * 8ull * 16ull;
            bytes = (double)st->batch * (double)st->len_a * 40.0;
            flops = (double)st->batch * (double)st->len_a * (double)st->len_a * 4.0;
        } else {
            st->deg = (uint32_t)request->dims[0];
            st->batch = (uint32_t)request->dims[1];
            st->len_a = st->deg + 1u;
            st->len_o = 2u * st->deg;
            if (st->deg == 0u || st->deg > BM_POLY_MAX_ROOTS_DEG ||
                st->batch > BM_POLY_MAX_BATCH) {
                return poly_vs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                    "roots degree/batch out of range");
            }
            est_bytes = (uint64_t)st->batch * st->deg * 16ull;
            bytes = (double)st->batch * (double)(st->deg + 1u + 2u * st->deg) * 4.0;
            flops = (double)st->batch * (double)st->deg * (double)st->deg * 120.0;
        }

        if (est_bytes > POLY_VS_MAX_MEM_BYTES) {
            return poly_vs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                "working set exceeds 6 GiB limit");
        }

        if (which != PV_ROOTS) {
            status = bm_poly_context_create(POLY_VS_PRIME, max_ntt, &st->pctx,
                                            message, message_size);
            if (status != BM_OK) {
                poly_vs_release(st);
                return status;
            }
            if (!base_ntt_plan_init(&st->bplan, POLY_VS_PRIME, max_ntt)) {
                return poly_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                    "oom base NTT plan");
            }
        }

        const bm_poly_mode mode =
            (which == PV_DIVREM || which == PV_INTERP) ? BM_POLY_GPU
                                                       : BM_POLY_HETERO;
        status = bm_gpu_poly_create((__bridge void *)g_pvs_dev,
                                    (__bridge void *)g_pvs_queue, mode, &st->eng,
                                    message, message_size);
        if (status != BM_OK) {
            poly_vs_release(st);
            return status;
        }

        // Allocate per-side input & output Metal shared buffers
        uint64_t rng = 0x1605EEDull ^ ((uint64_t)which << 32) ^ st->len_a ^ st->batch;
        if (which == PV_ROOTS) {
            const uint64_t bi = (uint64_t)st->batch * (st->deg + 1u) * sizeof(float);
            const uint64_t bo = (uint64_t)st->batch * 2u * st->deg * sizeof(float);
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_poly_shared(bi);
                st->out0[s] = new_poly_shared(bo);
                if (st->in0[s] == nil || st->out0[s] == nil) {
                    return poly_vs_fail(st, BM_ERR_MEMORY, message, message_size,
                                        nm, "oom roots buffers");
                }
            }
            // Well-conditioned real polynomials: monic perturbed roots-of-unity
            // spectrum so both Aberth-Ehrlich and LAPACK sgeev/cgeev converge cleanly
            float *c0 = (float *)st->in0[VS_OURS].contents;
            for (uint32_t b = 0u; b < st->batch; b++) {
                float *p = c0 + (size_t)b * (st->deg + 1u);
                for (uint32_t k = 0u; k < st->deg; k++) {
                    double u = ((double)(splitmix64(&rng) >> 11) / (double)(1ull << 53)) * 2.0 - 1.0;
                    p[k] = (float)(0.25 * u / sqrt((double)st->deg));
                }
                p[0] = (p[0] >= 0.0f ? 0.5f : -0.5f) + p[0];
                p[st->deg] = 1.0f;
            }
            memcpy(st->in0[VS_BASE].contents, st->in0[VS_OURS].contents, (size_t)bi);

            // Pre-allocate zero-malloc $NEWLAPACK sgeev_ and cgeev_ per-thread workspaces
            const uint32_t d = st->deg;
            const uint32_t nt = st->batch < POLY_VS_PARTS ? st->batch : POLY_VS_PARTS;
            char jn = 'N';
            __LAPACK_int N = (__LAPACK_int)d, lda = N, ld = 1, lwk = -1, info = 0;
            float swq = 0.0f;
            sgeev_(&jn, &jn, &N, NULL, &lda, NULL, NULL, NULL, &ld, NULL, &ld,
                   &swq, &lwk, &info);
            st->lap_slwork = (__LAPACK_int)swq + 1;
            if (st->lap_slwork < 4 * N) st->lap_slwork = 4 * N;
            __LAPACK_float_complex cwq = {0.0f, 0.0f};
            lwk = -1;
            cgeev_(&jn, &jn, &N, NULL, &lda, NULL, NULL, &ld, NULL, &ld, &cwq,
                   &lwk, NULL, &info);
            st->lap_clwork = (__LAPACK_int)crealf(cwq) + 1;
            if (st->lap_clwork < 3 * N) st->lap_clwork = 3 * N;

            st->lap_sA = (float *)malloc((size_t)nt * d * d * sizeof(float));
            st->lap_sWR = (float *)malloc((size_t)nt * d * sizeof(float));
            st->lap_sWI = (float *)malloc((size_t)nt * d * sizeof(float));
            st->lap_swork = (float *)malloc((size_t)nt * (size_t)st->lap_slwork * sizeof(float));
            st->lap_cA = (__LAPACK_float_complex *)malloc((size_t)nt * d * d * sizeof(__LAPACK_float_complex));
            st->lap_cW = (__LAPACK_float_complex *)malloc((size_t)nt * d * sizeof(__LAPACK_float_complex));
            st->lap_cwork = (__LAPACK_float_complex *)malloc((size_t)nt * (size_t)st->lap_clwork * sizeof(__LAPACK_float_complex));
            st->lap_crwork = (float *)malloc((size_t)nt * 2u * d * sizeof(float));
            if (!st->lap_sA || !st->lap_sWR || !st->lap_sWI || !st->lap_swork ||
                !st->lap_cA || !st->lap_cW || !st->lap_cwork || !st->lap_crwork) {
                return poly_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                    "oom lapack workspaces");
            }
        } else {
            const uint64_t b0 = (uint64_t)st->batch * st->len_a * sizeof(uint64_t);
            const uint64_t b1 = (uint64_t)st->batch * st->len_b * sizeof(uint64_t);
            const uint64_t bo0 = (uint64_t)st->batch * st->len_o * sizeof(uint64_t);
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_poly_shared(b0);
                st->in1[s] = new_poly_shared(b1);
                st->out0[s] = new_poly_shared(bo0);
                if (which == PV_DIVREM || which == PV_GCD) {
                    st->out1[s] = new_poly_shared(b1);
                }
                if (which == PV_GCD) {
                    st->out2[s] = new_poly_shared(b0);
                }
                if (st->in0[s] == nil || st->in1[s] == nil ||
                    st->out0[s] == nil ||
                    ((which == PV_DIVREM || which == PV_GCD) && st->out1[s] == nil) ||
                    (which == PV_GCD && st->out2[s] == nil)) {
                    return poly_vs_fail(st, BM_ERR_MEMORY, message, message_size,
                                        nm, "oom metal buffers");
                }
            }
            uint64_t *p0 = (uint64_t *)st->in0[VS_OURS].contents;
            uint64_t *p1 = (uint64_t *)st->in1[VS_OURS].contents;
            if (which == PV_INTERP) {
                // Ground-truth random polynomial -> exact ys = truth(xs)
                st->ref0 = (uint64_t *)malloc((size_t)bo0);
                if (!st->ref0) {
                    return poly_vs_fail(st, BM_ERR_MEMORY, message, message_size,
                                        nm, "oom ref0");
                }
                for (uint32_t i = 0u; i < st->len_a; i++) {
                    st->ref0[i] = splitmix64(&rng) % POLY_VS_PRIME;
                    p0[i] = (31ull + (uint64_t)i * 100003ull) % POLY_VS_PRIME;
                }
                if (bm_cpu_poly_eval_mod_u64(st->pctx, st->ref0, st->len_a, p0,
                                             st->len_a, p1, 1u, NULL, NULL) != BM_OK) {
                    return poly_vs_fail(st, BM_ERR_GPU, message, message_size, nm,
                                        "interp ground eval failed");
                }
            } else {
                for (size_t i = 0u; i < (size_t)st->batch * st->len_a; i++) {
                    p0[i] = splitmix64(&rng) % POLY_VS_PRIME;
                }
                for (size_t i = 0u; i < (size_t)st->batch * st->len_b; i++) {
                    p1[i] = splitmix64(&rng) % POLY_VS_PRIME;
                }
                if (which == PV_DIVREM) {
                    p1[st->len_b - 1u] = (p1[st->len_b - 1u] == 0ull) ? 7ull : p1[st->len_b - 1u];
                }
            }
            memcpy(st->in0[VS_BASE].contents, st->in0[VS_OURS].contents, (size_t)b0);
            memcpy(st->in1[VS_BASE].contents, st->in1[VS_OURS].contents, (size_t)b1);

            // Pre-allocate baseline workspaces & compute exact CPU references
            if (which == PV_MUL) {
                const uint32_t n = next_pow2_u32(st->len_o);
                const uint32_t nt = st->batch < POLY_VS_PARTS ? st->batch : POLY_VS_PARTS;
                st->bws = (uint64_t *)malloc((size_t)nt * 2u * n * sizeof(uint64_t));
                st->ref0 = (uint64_t *)malloc((size_t)bo0);
                if (!st->bws || !st->ref0) {
                    return poly_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom mul ws");
                }
                if (bm_cpu_poly_mul_mod_u64(st->pctx, p0, st->len_a, p1, st->len_b,
                                            st->ref0, st->batch, NULL, NULL) != BM_OK) {
                    return poly_vs_fail(st, BM_ERR_GPU, message, message_size, nm, "mul ref failed");
                }
            } else if (which == PV_DIVREM) {
                const uint32_t n_big = next_pow2_u32(2u * st->len_a);
                const size_t ws_w = (size_t)5u * st->len_a + 3u * n_big;
                st->bws = (uint64_t *)malloc(ws_w * sizeof(uint64_t));
                st->ref0 = (uint64_t *)malloc((size_t)bo0);
                st->ref1 = (uint64_t *)malloc((size_t)b1);
                if (!st->bws || !st->ref0 || !st->ref1) {
                    return poly_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom divrem ws");
                }
                if (bm_cpu_poly_divrem_mod_u64(st->pctx, p0, st->len_a, p1, st->len_b,
                                               st->ref0, st->ref1, 1u, NULL, NULL) != BM_OK) {
                    return poly_vs_fail(st, BM_ERR_GPU, message, message_size, nm, "divrem ref failed");
                }
            } else if (which == PV_EVAL || which == PV_INTERP) {
                const uint32_t nt = st->batch < POLY_VS_PARTS ? st->batch : POLY_VS_PARTS;
                st->n_btrees = nt;
                st->btrees = (base_tree_ws *)calloc(nt, sizeof(base_tree_ws));
                if (!st->btrees) {
                    return poly_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom tree ws");
                }
                for (uint32_t t = 0u; t < nt; t++) {
                    if (!base_tree_ws_init(&st->btrees[t], st->len_a,
                                           st->batch == 1u ? POLY_VS_PARTS : 1u)) {
                        return poly_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom tree ws");
                    }
                }
                if (which == PV_EVAL) {
                    st->ref0 = (uint64_t *)malloc((size_t)bo0);
                    if (!st->ref0) {
                        return poly_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom eval ref");
                    }
                    if (bm_cpu_poly_eval_mod_u64(st->pctx, p0, st->len_a, p1, st->len_b,
                                                 st->ref0, st->batch, NULL, NULL) != BM_OK) {
                        return poly_vs_fail(st, BM_ERR_GPU, message, message_size, nm, "eval ref failed");
                    }
                }
            } else if (which == PV_GCD) {
                const uint32_t cap = st->len_a + 1u;
                const uint32_t nt = st->batch < POLY_VS_PARTS ? st->batch : POLY_VS_PARTS;
                st->bws = (uint64_t *)malloc((size_t)nt * 6u * cap * sizeof(uint64_t));
                st->ref0 = (uint64_t *)malloc((size_t)bo0);
                st->ref1 = (uint64_t *)malloc((size_t)b1);
                st->ref2 = (uint64_t *)malloc((size_t)b0);
                if (!st->bws || !st->ref0 || !st->ref1 || !st->ref2) {
                    return poly_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom gcd ws");
                }
                if (bm_cpu_poly_gcd_mod_u64(st->pctx, p0, st->len_a, p1, st->len_b,
                                            st->ref0, st->ref1, st->ref2, st->batch,
                                            NULL, NULL) != BM_OK) {
                    return poly_vs_fail(st, BM_ERR_GPU, message, message_size, nm, "gcd ref failed");
                }
            }
        }

        // Run ours once on fresh outputs and check
        zero_out(st, VS_OURS);
        status = run_ours(st);
        if (status != BM_OK) {
            char why[64];
            snprintf(why, sizeof why, "ours failed (%s)", bm_status_str(status));
            return poly_vs_fail(st, status, message, message_size, nm, why);
        }
        if (st->corrupt == VS_OURS) corrupt_out(st, VS_OURS);
        pair->check_pass[VS_OURS] = verify_side(
            st, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Race all applicable baseline candidates and pick fastest passing
        const poly_vs_cand cands[3] = {PVC_GCD, PVC_LAPACK_SGEEV, PVC_LAPACK_CGEEV};
        const int ncand = (which == PV_ROOTS) ? 3 : 1;
        int best = -1;
        double best_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < ncand; ci++) {
            zero_out(st, VS_BASE);
            bm_status rs = run_base(st, cands[ci]);
            char ctxt[sizeof pair->check[0]] = "";
            const int ok = (rs == BM_OK) && verify_side(st, VS_BASE, ctxt, sizeof ctxt);
            double ns = INFINITY;
            if (ok && trial_base(st, cands[ci], &ns) != BM_OK) ns = INFINITY;
            const double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
            if (used < sizeof pair->trials) {
                int nw = snprintf(pair->trials + used, sizeof pair->trials - used,
                                  "%s%s=%.4g", ci == 0 ? "" : " ",
                                  cand_name(cands[ci], which), ns);
                if (nw > 0) {
                    size_t rem = sizeof pair->trials - used;
                    used += (size_t)nw < rem ? (size_t)nw : rem;
                }
            }
            if (sh < best_shown) {
                best_shown = sh;
                best = ci;
            }
        }
        if (best < 0) {
            char why[sizeof pair->trials + 32];
            snprintf(why, sizeof why, "no baseline passed (%s)", pair->trials);
            return poly_vs_fail(st, BM_ERR_GPU, message, message_size, nm, why);
        }
        st->base_cand = cands[best];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cand_name(st->base_cand, which));

        zero_out(st, VS_BASE);
        status = run_base(st, st->base_cand);
        if (status != BM_OK) {
            return poly_vs_fail(st, status, message, message_size, nm,
                                "winning base failed");
        }
        if (st->corrupt == VS_BASE) corrupt_out(st, VS_BASE);
        pair->check_pass[VS_BASE] = verify_side(
            st, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO split calibration outside timed blocks
        if (pair->check_pass[VS_OURS]) {
            for (int w = 0; w < POLY_VS_SETTLE_CALLS; w++) (void)run_ours(st);
        }

        pair->state = st;
        pair->sample = poly_vs_sample;
        pair->release = poly_vs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        return BM_OK;
    }
}
