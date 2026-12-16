// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <arm_sme.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/ot.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define OT_TILE32 16u
#define OT_MR32 32u
#define OT_NR32 32u
#define OT_MC32 64u
#define OT_KT32 128u
#define OT_KC_MAX 1024u
#define OT_SCRATCH_CAP_BYTES ((size_t)32u << 20)
#define OT_SCRATCH_SLOTS 2
#define OT_LN2 0.693147180559945309417232121458176568
#define OT_LOG2E 1.442695040888963407359924681001892137
#define OT_LN2_F 0.6931471805599453f
#define OT_LOG2E_F 1.4426950408889634f
#define OT_TWO_PI 6.283185307179586476925286766559
#define OT_PHILOX_M0 0xD2511F53u
#define OT_PHILOX_M1 0xCD9E8D57u
#define OT_PHILOX_W0 0x9E3779B9u
#define OT_PHILOX_W1 0xBB67AE85u
#define OT_AUCTION_UNASSIGNED 0xFFFFFFFFu

// ---------------------------------------------------------------------------
// Core Detection, Overflow/Overlap Helpers, & Bounded Scratch Pool (<= 32 MiB)
// ---------------------------------------------------------------------------

static pthread_once_t g_ot_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_ot_pcores = 2u;

static void ot_detect_pcores(void)
{
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        g_ot_pcores = 2u;
        return;
    }
    uint32_t c = (uint32_t)raw;
    if (c > BM_OT_MAX_THREADS) {
        c = BM_OT_MAX_THREADS;
    }
    g_ot_pcores = c;
}

static uint32_t ot_pcores(void)
{
    pthread_once(&g_ot_pcores_once, ot_detect_pcores);
    return g_ot_pcores;
}

// Launching pcores/2 + 1 threads spans both P-core SME2 clusters on M4 Pro.
static uint32_t ot_sme_span_threads(uint32_t requested)
{
    const uint32_t pc = ot_pcores();
    if (requested == 1u) {
        return 1u;
    }
    if (requested > 0u) {
        return requested < pc ? requested : pc;
    }
    const uint32_t span = (pc >= 2u) ? (pc / 2u + 1u) : 1u;
    return span <= pc ? span : pc;
}

static uint32_t ot_neon_threads(uint32_t requested)
{
    const uint32_t pc = ot_pcores();
    if (requested == 0u) {
        return pc;
    }
    return requested < pc ? requested : pc;
}

static inline size_t ot_align_up(size_t x, size_t a)
{
    return (x + a - 1u) & ~(a - 1u);
}

static int ot_mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static int ot_add_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (b > SIZE_MAX - a) {
        return 1;
    }
    *out = a + b;
    return 0;
}

static int ot_ranges_overlap(const void *a, size_t a_bytes, const void *b,
                             size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b1 = b0 + b_bytes;
    return a0 < b1 && b0 < a1;
}

typedef struct ot_scratch_slot {
    void *ptr;
    size_t bytes;
} ot_scratch_slot;

static pthread_mutex_t g_ot_scratch_mu = PTHREAD_MUTEX_INITIALIZER;
static ot_scratch_slot g_ot_scratch[OT_SCRATCH_SLOTS];

static void *ot_scratch_acquire(size_t need, size_t *out_bytes)
{
    const size_t cap = ot_align_up(need > 0u ? need : 128u, 128u);
    if (cap <= OT_SCRATCH_CAP_BYTES &&
        pthread_mutex_trylock(&g_ot_scratch_mu) == 0) {
        int best = -1;
        for (int i = 0; i < OT_SCRATCH_SLOTS; i++) {
            if (g_ot_scratch[i].ptr != NULL && g_ot_scratch[i].bytes >= cap) {
                if (best < 0 ||
                    g_ot_scratch[i].bytes < g_ot_scratch[best].bytes) {
                    best = i;
                }
            }
        }
        if (best >= 0) {
            void *p = g_ot_scratch[best].ptr;
            *out_bytes = g_ot_scratch[best].bytes;
            g_ot_scratch[best].ptr = NULL;
            g_ot_scratch[best].bytes = 0u;
            pthread_mutex_unlock(&g_ot_scratch_mu);
            return p;
        }
        pthread_mutex_unlock(&g_ot_scratch_mu);
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 128u, cap) != 0) {
        *out_bytes = 0u;
        return NULL;
    }
    *out_bytes = cap;
    return raw;
}

static void ot_scratch_release(void *ptr, size_t bytes)
{
    if (ptr == NULL) {
        return;
    }
    if (bytes <= OT_SCRATCH_CAP_BYTES &&
        pthread_mutex_trylock(&g_ot_scratch_mu) == 0) {
        int slot = -1;
        for (int i = 0; i < OT_SCRATCH_SLOTS; i++) {
            if (g_ot_scratch[i].ptr == NULL) {
                slot = i;
                break;
            }
        }
        if (slot < 0) {
            int smallest = 0;
            for (int i = 1; i < OT_SCRATCH_SLOTS; i++) {
                if (g_ot_scratch[i].bytes < g_ot_scratch[smallest].bytes) {
                    smallest = i;
                }
            }
            if (bytes > g_ot_scratch[smallest].bytes) {
                free(g_ot_scratch[smallest].ptr);
                g_ot_scratch[smallest].ptr = ptr;
                g_ot_scratch[smallest].bytes = bytes;
                pthread_mutex_unlock(&g_ot_scratch_mu);
                return;
            }
        } else {
            g_ot_scratch[slot].ptr = ptr;
            g_ot_scratch[slot].bytes = bytes;
            pthread_mutex_unlock(&g_ot_scratch_mu);
            return;
        }
        pthread_mutex_unlock(&g_ot_scratch_mu);
    }
    free(ptr);
}

__attribute__((destructor)) static void ot_scratch_cleanup_atexit(void)
{
    pthread_mutex_lock(&g_ot_scratch_mu);
    for (int i = 0; i < OT_SCRATCH_SLOTS; i++) {
        free(g_ot_scratch[i].ptr);
        g_ot_scratch[i].ptr = NULL;
        g_ot_scratch[i].bytes = 0u;
    }
    pthread_mutex_unlock(&g_ot_scratch_mu);
}

// ---------------------------------------------------------------------------
// Parameter Validation & Resolved Defaults
// ---------------------------------------------------------------------------

static int ot_valid_metric(bm_ot_metric m)
{
    return m == BM_OT_METRIC_L2_SQ || m == BM_OT_METRIC_L2 ||
           m == BM_OT_METRIC_COSINE;
}

bm_status bm_ot_sinkhorn_params_check(const bm_ot_sinkhorn_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (!ot_valid_metric(params->metric)) {
        return BM_ERR_ARG;
    }
    if (params->eps != 0.0f &&
        (!isfinite(params->eps) || params->eps <= 0.0f)) {
        return BM_ERR_ARG;
    }
    if (params->eps_init != 0.0f &&
        (!isfinite(params->eps_init) || params->eps_init <= 0.0f)) {
        return BM_ERR_ARG;
    }
    if (params->eps_decay != 0.0f &&
        (!isfinite(params->eps_decay) || params->eps_decay <= 0.0f ||
         params->eps_decay >= 1.0f)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->rho) || params->rho < 0.0f) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->tol) || params->tol < 0.0) {
        return BM_ERR_ARG;
    }
    if (params->threads > BM_OT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    const uint32_t valid_flags = BM_OT_SINKHORN_FIXED_ITERS |
                                 BM_OT_SINKHORN_COMPUTE_DIVERGENCE |
                                 BM_OT_SINKHORN_COMPUTE_COST;
    if ((params->flags & ~valid_flags) != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_ot_bary_params_check(const bm_ot_bary_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (!ot_valid_metric(params->metric)) {
        return BM_ERR_ARG;
    }
    if (params->eps != 0.0f &&
        (!isfinite(params->eps) || params->eps <= 0.0f)) {
        return BM_ERR_ARG;
    }
    if (params->threads > BM_OT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (params->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_ot_sw_params_check(const bm_ot_sw_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->p != 0u && params->p != 1u && params->p != 2u) {
        return BM_ERR_ARG;
    }
    if (params->threads > BM_OT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((params->flags & ~BM_OT_SW_ORTHOGONAL) != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_ot_auction_params_check(const bm_ot_auction_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (!isfinite(params->eps_init) || params->eps_init < 0.0f) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->eps_final) || params->eps_final < 0.0f) {
        return BM_ERR_ARG;
    }
    if (params->eps_init > 0.0f && params->eps_final > 0.0f &&
        params->eps_final > params->eps_init) {
        return BM_ERR_ARG;
    }
    if (params->eps_factor != 0.0f &&
        (!isfinite(params->eps_factor) || params->eps_factor <= 1.0f)) {
        return BM_ERR_ARG;
    }
    if (params->threads > BM_OT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (params->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

typedef struct ot_sk_cfg {
    bm_ot_metric metric;
    float eps;
    float eps_init;
    float eps_decay;
    float rho;
    uint32_t max_iters;
    uint32_t check_every;
    double tol;
    uint32_t threads;
    uint32_t flags;
} ot_sk_cfg;

static ot_sk_cfg ot_resolve_sk_cfg(const bm_ot_sinkhorn_params *p)
{
    ot_sk_cfg c;
    c.metric = (p != NULL) ? p->metric : BM_OT_METRIC_L2_SQ;
    c.eps = (p != NULL && p->eps > 0.0f) ? p->eps : 0.1f;
    c.eps_init = (p != NULL && p->eps_init > c.eps) ? p->eps_init : c.eps;
    c.max_iters = (p != NULL && p->max_iters > 0u) ? p->max_iters : 100u;
    c.check_every = (p != NULL && p->check_every > 0u) ? p->check_every : 5u;
    c.rho = (p != NULL) ? p->rho : 0.0f;
    c.tol = (p != NULL && p->tol > 0.0) ? p->tol : 1e-4;
    c.threads = (p != NULL) ? p->threads : 0u;
    c.flags = (p != NULL) ? p->flags : 0u;
    if (c.eps_init > c.eps) {
        if (p != NULL && p->eps_decay > 0.0f) {
            c.eps_decay = p->eps_decay;
        } else {
            double half = (double)(c.max_iters > 1u ? (c.max_iters / 2u) : 1u);
            c.eps_decay =
                (float)pow((double)c.eps / (double)c.eps_init, 1.0 / half);
            if (!(c.eps_decay > 0.0f && c.eps_decay < 1.0f)) {
                c.eps_decay = 0.85f;
            }
        }
    } else {
        c.eps_decay = 1.0f;
    }
    return c;
}

static inline float ot_eps_at_iter(const ot_sk_cfg *c, uint32_t iter)
{
    if (c->eps_init <= c->eps) {
        return c->eps;
    }
    double v = (double)c->eps_init * pow((double)c->eps_decay, (double)iter);
    if (v < (double)c->eps) {
        v = (double)c->eps;
    }
    return (float)v;
}

static inline float ot_tau_for_eps(float rho, float eps)
{
    return (rho > 0.0f) ? (float)((double)rho / ((double)rho + (double)eps))
                        : 1.0f;
}

// ---------------------------------------------------------------------------
// Normal-Mode ARM64 NEON Math, Norms, & Panel Packers (Zero SVE!)
// ---------------------------------------------------------------------------

// Exact degree-6 minimax 2^x on [-126, 127], <= 1 ULP, clean +0.0f underflow.
static inline float32x4_t ot_neon_exp2f4(float32x4_t x)
{
    const float32x4_t lo = vdupq_n_f32(-126.0f);
    const float32x4_t hi = vdupq_n_f32(127.0f);
    const uint32x4_t active = vcgtq_f32(x, lo);
    x = vmaxq_f32(vminq_f32(x, hi), lo);

    const float32x4_t n = vrndnq_f32(x);
    const float32x4_t f = vsubq_f32(x, n);

    const float32x4_t c0 = vdupq_n_f32(1.0f);
    const float32x4_t c1 = vdupq_n_f32(0.6931471805599453f);
    const float32x4_t c2 = vdupq_n_f32(0.2402265069591007f);
    const float32x4_t c3 = vdupq_n_f32(0.05550410866482158f);
    const float32x4_t c4 = vdupq_n_f32(0.009618129107628477f);
    const float32x4_t c5 = vdupq_n_f32(0.0013333558146428443f);
    const float32x4_t c6 = vdupq_n_f32(0.00015403530393381608f);

    const float32x4_t f2 = vmulq_f32(f, f);
    const float32x4_t p01 = vfmaq_f32(c0, f, c1);
    const float32x4_t p23 = vfmaq_f32(c2, f, c3);
    const float32x4_t p45 = vfmaq_f32(c4, f, c5);
    float32x4_t poly = vfmaq_f32(p45, f2, c6);
    poly = vfmaq_f32(p23, f2, poly);
    poly = vfmaq_f32(p01, f2, poly);

    const int32x4_t ni = vcvtq_s32_f32(n);
    const float32x4_t s = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23));
    const float32x4_t res = vmulq_f32(poly, s);
    return vreinterpretq_f32_u32(
        vandq_u32(vreinterpretq_u32_f32(res), active));
}

static inline float ot_neon_norm2_f32(const float *v, uint32_t d)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    uint32_t j = 0u;
    for (; j + 16u <= d; j += 16u) {
        float32x4_t v0 = vld1q_f32(v + j);
        float32x4_t v1 = vld1q_f32(v + j + 4u);
        float32x4_t v2 = vld1q_f32(v + j + 8u);
        float32x4_t v3 = vld1q_f32(v + j + 12u);
        a0 = vfmaq_f32(a0, v0, v0);
        a1 = vfmaq_f32(a1, v1, v1);
        a2 = vfmaq_f32(a2, v2, v2);
        a3 = vfmaq_f32(a3, v3, v3);
    }
    for (; j + 4u <= d; j += 4u) {
        float32x4_t v0 = vld1q_f32(v + j);
        a0 = vfmaq_f32(a0, v0, v0);
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; j < d; j++) {
        s = fmaf(v[j], v[j], s);
    }
    return s;
}

static inline float ot_neon_dot_f32(const float *a, const float *b, uint32_t d)
{
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    uint32_t j = 0u;
    for (; j + 16u <= d; j += 16u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + j), vld1q_f32(b + j));
        s1 = vfmaq_f32(s1, vld1q_f32(a + j + 4u), vld1q_f32(b + j + 4u));
        s2 = vfmaq_f32(s2, vld1q_f32(a + j + 8u), vld1q_f32(b + j + 8u));
        s3 = vfmaq_f32(s3, vld1q_f32(a + j + 12u), vld1q_f32(b + j + 12u));
    }
    for (; j + 4u <= d; j += 4u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + j), vld1q_f32(b + j));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; j < d; j++) {
        s = fmaf(a[j], b[j], s);
    }
    return s;
}

static inline void ot_trn4x4_f32(float32x4_t r0, float32x4_t r1, float32x4_t r2,
                                 float32x4_t r3, float *out, size_t width,
                                 size_t g)
{
    const float32x4_t t0 = vtrn1q_f32(r0, r1);
    const float32x4_t t1 = vtrn2q_f32(r0, r1);
    const float32x4_t t2 = vtrn1q_f32(r2, r3);
    const float32x4_t t3 = vtrn2q_f32(r2, r3);
    const float32x4_t c0 = vreinterpretq_f32_f64(
        vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    const float32x4_t c1 = vreinterpretq_f32_f64(
        vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    const float32x4_t c2 = vreinterpretq_f32_f64(
        vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    const float32x4_t c3 = vreinterpretq_f32_f64(
        vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    vst1q_f32(out + 0u * width + g, c0);
    vst1q_f32(out + 1u * width + g, c1);
    vst1q_f32(out + 2u * width + g, c2);
    vst1q_f32(out + 3u * width + g, c3);
}

// Packs row-major [rows, kc] (stride ld) into transposed [kc, 32] panel for
// SME2 FMOPA.S, zero-padding trailing rows past rows.
static void ot_pack_trans_blk_f32(const float *src, size_t ld, size_t rows,
                                  size_t kc, float *dst)
{
    const size_t w = OT_MR32;
    size_t q = 0u;
    if (rows == w) {
        for (; q + 4u <= kc; q += 4u) {
            float *d0 = dst + q * w;
            for (size_t g = 0u; g < w; g += 4u) {
                const float *s0 = src + (g + 0u) * ld + q;
                const float *s1 = src + (g + 1u) * ld + q;
                const float *s2 = src + (g + 2u) * ld + q;
                const float *s3 = src + (g + 3u) * ld + q;
                ot_trn4x4_f32(vld1q_f32(s0), vld1q_f32(s1), vld1q_f32(s2),
                              vld1q_f32(s3), d0, w, g);
            }
        }
        for (; q < kc; q++) {
            float *d0 = dst + q * w;
            for (size_t r = 0u; r < w; r++) {
                d0[r] = src[r * ld + q];
            }
        }
        return;
    }
    for (; q + 4u <= kc; q += 4u) {
        float *d0 = dst + q * w;
        size_t g = 0u;
        for (; g + 4u <= rows; g += 4u) {
            const float *s0 = src + (g + 0u) * ld + q;
            const float *s1 = src + (g + 1u) * ld + q;
            const float *s2 = src + (g + 2u) * ld + q;
            const float *s3 = src + (g + 3u) * ld + q;
            ot_trn4x4_f32(vld1q_f32(s0), vld1q_f32(s1), vld1q_f32(s2),
                          vld1q_f32(s3), d0, w, g);
        }
        for (size_t c = 0u; c < 4u; c++) {
            float *dr = d0 + c * w;
            for (size_t r = g; r < rows; r++) {
                dr[r] = src[r * ld + q + c];
            }
            for (size_t r = rows; r < w; r++) {
                dr[r] = 0.0f;
            }
        }
    }
    for (; q < kc; q++) {
        float *d0 = dst + q * w;
        for (size_t r = 0u; r < rows; r++) {
            d0[r] = src[r * ld + q];
        }
        for (size_t r = rows; r < w; r++) {
            d0[r] = 0.0f;
        }
    }
}

// Packs non-transposed row-major B[kc, cols] (stride ldb) into [kc, 32] strips.
static void ot_pack_notrans_blk_f32(const float *src, size_t ldb, size_t kc,
                                    size_t cols, float *dst)
{
    const size_t w = OT_NR32;
    if (cols == w) {
        for (size_t q = 0u; q < kc; q++) {
            const float *sr = src + q * ldb;
            float *dr = dst + q * w;
            vst1q_f32(dr + 0u, vld1q_f32(sr + 0u));
            vst1q_f32(dr + 4u, vld1q_f32(sr + 4u));
            vst1q_f32(dr + 8u, vld1q_f32(sr + 8u));
            vst1q_f32(dr + 12u, vld1q_f32(sr + 12u));
            vst1q_f32(dr + 16u, vld1q_f32(sr + 16u));
            vst1q_f32(dr + 20u, vld1q_f32(sr + 20u));
            vst1q_f32(dr + 24u, vld1q_f32(sr + 24u));
            vst1q_f32(dr + 28u, vld1q_f32(sr + 28u));
        }
        return;
    }
    for (size_t q = 0u; q < kc; q++) {
        const float *sr = src + q * ldb;
        float *dr = dst + q * w;
        size_t j = 0u;
        for (; j + 4u <= cols; j += 4u) {
            vst1q_f32(dr + j, vld1q_f32(sr + j));
        }
        for (; j < cols; j++) {
            dr[j] = sr[j];
        }
        for (; j < w; j++) {
            dr[j] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming-Mode Dual-SME2 FMOPA.S Kernels (Zero SVE Outside Streaming Mode!)
// ---------------------------------------------------------------------------

static inline __attribute__((always_inline)) void
ot_sme_sq_f32_blk(const float *ap, const float *bp, float *c, size_t ldc,
                  uint32_t rows, size_t cols, size_t kc, int load_acc)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    const svbool_t on0 = svwhilelt_b32_u64(0u, cols);
    const svbool_t on1 = svwhilelt_b32_u64(OT_TILE32, cols);

    if (load_acc) {
        if (rows < OT_MR32) {
            svzero_za();
        }
        const uint32_t top = rows < OT_TILE32 ? rows : OT_TILE32;
        for (uint32_t r = 0u; r < top; r++) {
            const float *row = c + (size_t)r * ldc;
            svld1_hor_za32(0, r, on0, row);
            svld1_hor_za32(1, r, on1, row + OT_TILE32);
        }
        for (uint32_t r = OT_TILE32; r < rows; r++) {
            const float *row = c + (size_t)r * ldc;
            svld1_hor_za32(2, r - OT_TILE32, on0, row);
            svld1_hor_za32(3, r - OT_TILE32, on1, row + OT_TILE32);
        }
    } else {
        svzero_za();
    }

    size_t q = 0u;
    if (kc >= 2u) {
        svfloat32x4_t zn0 = svld1_f32_x4(full, ap);
        svfloat32x4_t zm0 = svld1_f32_x4(full, bp);
        for (; q + 4u <= kc; q += 4u) {
            const svfloat32x4_t zn1 =
                svld1_f32_x4(full, ap + (q + 2u) * OT_MR32);
            const svfloat32x4_t zm1 =
                svld1_f32_x4(full, bp + (q + 2u) * OT_NR32);
            svmopa_za32_f32_m(0, all, all, svget4(zn0, 0), svget4(zm0, 0));
            svmopa_za32_f32_m(1, all, all, svget4(zn0, 0), svget4(zm0, 1));
            svmopa_za32_f32_m(2, all, all, svget4(zn0, 1), svget4(zm0, 0));
            svmopa_za32_f32_m(3, all, all, svget4(zn0, 1), svget4(zm0, 1));
            svmopa_za32_f32_m(0, all, all, svget4(zn0, 2), svget4(zm0, 2));
            svmopa_za32_f32_m(1, all, all, svget4(zn0, 2), svget4(zm0, 3));
            svmopa_za32_f32_m(2, all, all, svget4(zn0, 3), svget4(zm0, 2));
            svmopa_za32_f32_m(3, all, all, svget4(zn0, 3), svget4(zm0, 3));
            if (q + 6u <= kc) {
                zn0 = svld1_f32_x4(full, ap + (q + 4u) * OT_MR32);
                zm0 = svld1_f32_x4(full, bp + (q + 4u) * OT_NR32);
            }
            svmopa_za32_f32_m(0, all, all, svget4(zn1, 0), svget4(zm1, 0));
            svmopa_za32_f32_m(1, all, all, svget4(zn1, 0), svget4(zm1, 1));
            svmopa_za32_f32_m(2, all, all, svget4(zn1, 1), svget4(zm1, 0));
            svmopa_za32_f32_m(3, all, all, svget4(zn1, 1), svget4(zm1, 1));
            svmopa_za32_f32_m(0, all, all, svget4(zn1, 2), svget4(zm1, 2));
            svmopa_za32_f32_m(1, all, all, svget4(zn1, 2), svget4(zm1, 3));
            svmopa_za32_f32_m(2, all, all, svget4(zn1, 3), svget4(zm1, 2));
            svmopa_za32_f32_m(3, all, all, svget4(zn1, 3), svget4(zm1, 3));
        }
        if (q + 2u <= kc) {
            zn0 = svld1_f32_x4(full, ap + q * OT_MR32);
            zm0 = svld1_f32_x4(full, bp + q * OT_NR32);
            svmopa_za32_f32_m(0, all, all, svget4(zn0, 0), svget4(zm0, 0));
            svmopa_za32_f32_m(1, all, all, svget4(zn0, 0), svget4(zm0, 1));
            svmopa_za32_f32_m(2, all, all, svget4(zn0, 1), svget4(zm0, 0));
            svmopa_za32_f32_m(3, all, all, svget4(zn0, 1), svget4(zm0, 1));
            svmopa_za32_f32_m(0, all, all, svget4(zn0, 2), svget4(zm0, 2));
            svmopa_za32_f32_m(1, all, all, svget4(zn0, 2), svget4(zm0, 3));
            svmopa_za32_f32_m(2, all, all, svget4(zn0, 3), svget4(zm0, 2));
            svmopa_za32_f32_m(3, all, all, svget4(zn0, 3), svget4(zm0, 3));
            q += 2u;
        }
    }
    for (; q < kc; q++) {
        const svfloat32x2_t a0 = svld1_f32_x2(full, ap + q * OT_MR32);
        const svfloat32x2_t b0 = svld1_f32_x2(full, bp + q * OT_NR32);
        svmopa_za32_f32_m(0, all, all, svget2(a0, 0), svget2(b0, 0));
        svmopa_za32_f32_m(1, all, all, svget2(a0, 0), svget2(b0, 1));
        svmopa_za32_f32_m(2, all, all, svget2(a0, 1), svget2(b0, 0));
        svmopa_za32_f32_m(3, all, all, svget2(a0, 1), svget2(b0, 1));
    }

    const uint32_t top = rows < OT_TILE32 ? rows : OT_TILE32;
    for (uint32_t r = 0u; r < top; r++) {
        float *row = c + (size_t)r * ldc;
        svst1_hor_za32(0, r, on0, row);
        svst1_hor_za32(1, r, on1, row + OT_TILE32);
    }
    for (uint32_t r = OT_TILE32; r < rows; r++) {
        float *row = c + (size_t)r * ldc;
        svst1_hor_za32(2, r - OT_TILE32, on0, row);
        svst1_hor_za32(3, r - OT_TILE32, on1, row + OT_TILE32);
    }
}

__arm_locally_streaming __arm_new("za") static void
ot_sme_panel_f32(const float *ap, const float *bp, float *c, size_t ldc,
                 uint32_t rows, size_t cols, size_t kc, int load_acc)
{
    for (size_t j = 0u; j < cols; j += OT_NR32) {
        const float *bj = bp + j * kc;
        for (uint32_t m = 0u; m < rows; m += OT_MR32) {
            const uint32_t mr = rows - m < OT_MR32 ? (rows - m) : OT_MR32;
            ot_sme_sq_f32_blk(ap + (size_t)m * kc, bj, c + (size_t)m * ldc + j,
                              ldc, mr, cols - j, kc, load_acc);
        }
    }
}

// ---------------------------------------------------------------------------
// Weight Validation & Point-Cloud Norm / Pack Prep
// ---------------------------------------------------------------------------

static bm_status ot_validate_weights(const float *w, uint32_t n, int simplex,
                                     float *log2_w_out, double *sum_out)
{
    double sum = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        const float v = w[i];
        if (!isfinite(v)) {
            return BM_ERR_NONFINITE;
        }
        if (v <= 0.0f) {
            return BM_ERR_ARG;
        }
        sum += (double)v;
        if (log2_w_out != NULL) {
            log2_w_out[i] = log2f(v);
        }
    }
    if (!isfinite(sum) || sum <= 0.0) {
        return BM_ERR_ARG;
    }
    if (simplex && fabs(sum - 1.0) > 1e-2) {
        return BM_ERR_ARG;
    }
    if (sum_out != NULL) {
        *sum_out = sum;
    }
    return BM_OK;
}

typedef struct ot_norm_pack_job {
    const float *mat;
    float *norms;
    float *pack;
    uint32_t rows;
    uint32_t d;
    bm_ot_metric metric;
    uint32_t do_pack;
    uint32_t rows_pad;
    uint32_t kc_step;
    uint32_t parts;
} ot_norm_pack_job;

static void ot_norm_pack_worker(void *vctx, uint32_t tid)
{
    const ot_norm_pack_job *j = (const ot_norm_pack_job *)vctx;
    const uint32_t nblks = (j->rows + OT_MR32 - 1u) / OT_MR32;
    const uint32_t b0 = (uint32_t)(((uint64_t)tid * nblks) / j->parts);
    const uint32_t b1 = (uint32_t)(((uint64_t)(tid + 1u) * nblks) / j->parts);
    for (uint32_t b = b0; b < b1; b++) {
        const uint32_t r0 = b * OT_MR32;
        const uint32_t mr =
            j->rows - r0 < OT_MR32 ? (j->rows - r0) : OT_MR32;
        if (j->norms != NULL) {
            for (uint32_t r = 0u; r < mr; r++) {
                const float n2 =
                    ot_neon_norm2_f32(j->mat + (size_t)(r0 + r) * j->d, j->d);
                if (j->metric == BM_OT_METRIC_COSINE) {
                    j->norms[r0 + r] =
                        (n2 > 0.0f) ? (1.0f / sqrtf(n2)) : 0.0f;
                } else {
                    j->norms[r0 + r] = n2;
                }
            }
        }
        if (j->do_pack != 0u && j->pack != NULL) {
            if (j->d <= j->kc_step) {
                ot_pack_trans_blk_f32(j->mat + (size_t)r0 * j->d, j->d, mr,
                                      j->d, j->pack + (size_t)r0 * j->d);
            } else {
                for (uint32_t p0 = 0u; p0 < j->d; p0 += j->kc_step) {
                    const uint32_t kc = j->d - p0 < j->kc_step
                                            ? (j->d - p0)
                                            : j->kc_step;
                    ot_pack_trans_blk_f32(
                        j->mat + (size_t)r0 * j->d + p0, j->d, mr, kc,
                        j->pack + (size_t)p0 * j->rows_pad + (size_t)r0 * kc);
                }
            }
        }
    }
}

static void ot_prepare_norms_and_pack(const float *mat, uint32_t rows,
                                      uint32_t d, bm_ot_metric metric,
                                      float *norms, float *pack,
                                      uint32_t do_pack, uint32_t threads)
{
    const uint32_t kc_step = d < OT_KC_MAX ? d : OT_KC_MAX;
    const uint32_t rows_pad = (uint32_t)ot_align_up(rows, OT_MR32);
    const uint32_t nblks = rows_pad / OT_MR32;
    uint32_t nt = ot_neon_threads(threads);
    if (nt > nblks) {
        nt = nblks;
    }
    if ((uint64_t)rows * d < 16384ull) {
        nt = 1u;
    }
    if (nt < 1u) {
        nt = 1u;
    }
    ot_norm_pack_job job = {.mat = mat,
                            .norms = norms,
                            .pack = pack,
                            .rows = rows,
                            .d = d,
                            .metric = metric,
                            .do_pack = do_pack,
                            .rows_pad = rows_pad,
                            .kc_step = kc_step,
                            .parts = nt};
    if (nt == 1u) {
        ot_norm_pack_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ot_norm_pack_worker, &job, nt);
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_ot_prepare_norms_pack_f32(const float *mat, uint32_t rows, uint32_t d,
                                 bm_ot_metric metric, float *norms, float *pack,
                                 uint32_t do_pack, uint32_t threads)
{
    ot_prepare_norms_and_pack(mat, rows, d, metric, norms, pack, do_pack,
                              threads);
}

// ---------------------------------------------------------------------------
// 1. Flash-Sinkhorn CPU Engine (Dual-SME2 FMOPA + Normal-Mode NEON Online LSE)
// ---------------------------------------------------------------------------

// Updates running online log2-sum-exp (m_io, l_io) for one row across cols
// values in dot_row[0..cols-1] using metric, row_n, col_n[c0..], col_vec[c0..].
static inline void ot_neon_lse_scan_row(const float *dot_row,
                                        const float *col_n,
                                        const float *col_vec, uint32_t c0,
                                        uint32_t cols, float row_n,
                                        float inv_eps_l2, bm_ot_metric metric,
                                        float *m_io, float *l_io)
{
    float zbuf[OT_KT32];
    const float32x4_t v_rn = vdupq_n_f32(row_n);
    const float32x4_t v_ie = vdupq_n_f32(inv_eps_l2);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_m2 = vdupq_n_f32(-2.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_m1 = vdupq_n_f32(-1.0f);

    float32x4_t vmax = vdupq_n_f32(-INFINITY);
    uint32_t u = 0u;
    if (metric == BM_OT_METRIC_L2_SQ) {
        for (; u + 4u <= cols; u += 4u) {
            float32x4_t dp = vld1q_f32(dot_row + u);
            float32x4_t cn = vld1q_f32(col_n + c0 + u);
            float32x4_t cv = vld1q_f32(col_vec + c0 + u);
            float32x4_t c = vmaxq_f32(v_zero, vfmaq_f32(vaddq_f32(v_rn, cn),
                                                        v_m2, dp));
            float32x4_t z = vfmsq_f32(cv, c, v_ie);
            vst1q_f32(zbuf + u, z);
            vmax = vmaxq_f32(vmax, z);
        }
    } else if (metric == BM_OT_METRIC_L2) {
        for (; u + 4u <= cols; u += 4u) {
            float32x4_t dp = vld1q_f32(dot_row + u);
            float32x4_t cn = vld1q_f32(col_n + c0 + u);
            float32x4_t cv = vld1q_f32(col_vec + c0 + u);
            float32x4_t c2 = vmaxq_f32(v_zero, vfmaq_f32(vaddq_f32(v_rn, cn),
                                                         v_m2, dp));
            float32x4_t c = vsqrtq_f32(c2);
            float32x4_t z = vfmsq_f32(cv, c, v_ie);
            vst1q_f32(zbuf + u, z);
            vmax = vmaxq_f32(vmax, z);
        }
    } else {
        for (; u + 4u <= cols; u += 4u) {
            float32x4_t dp = vld1q_f32(dot_row + u);
            float32x4_t cn = vld1q_f32(col_n + c0 + u);
            float32x4_t cv = vld1q_f32(col_vec + c0 + u);
            float32x4_t cs =
                vminq_f32(v_one, vmaxq_f32(v_m1, vmulq_f32(vmulq_f32(dp, v_rn),
                                                           cn)));
            float32x4_t c = vsubq_f32(v_one, cs);
            float32x4_t z = vfmsq_f32(cv, c, v_ie);
            vst1q_f32(zbuf + u, z);
            vmax = vmaxq_f32(vmax, z);
        }
    }
    float tm = vmaxvq_f32(vmax);
    for (; u < cols; u++) {
        const float dp = dot_row[u];
        const float cn = col_n[c0 + u];
        float c;
        if (metric == BM_OT_METRIC_L2_SQ) {
            c = fmaf(-2.0f, dp, row_n + cn);
            if (c < 0.0f) c = 0.0f;
        } else if (metric == BM_OT_METRIC_L2) {
            float c2 = fmaf(-2.0f, dp, row_n + cn);
            c = c2 > 0.0f ? sqrtf(c2) : 0.0f;
        } else {
            float cs = dp * row_n * cn;
            if (cs > 1.0f) cs = 1.0f;
            if (cs < -1.0f) cs = -1.0f;
            c = 1.0f - cs;
        }
        float z = fmaf(-c, inv_eps_l2, col_vec[c0 + u]);
        zbuf[u] = z;
        if (z > tm) tm = z;
    }

    const float m_old = *m_io;
    const float nm = (tm > m_old) ? tm : m_old;
    float l = *l_io;
    if (l > 0.0f && nm > m_old) {
        l *= exp2f(m_old - nm);
    }

    const float32x4_t v_nm = vdupq_n_f32(nm);
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    u = 0u;
    for (; u + 8u <= cols; u += 8u) {
        float32x4_t e0 = ot_neon_exp2f4(vsubq_f32(vld1q_f32(zbuf + u), v_nm));
        float32x4_t e1 =
            ot_neon_exp2f4(vsubq_f32(vld1q_f32(zbuf + u + 4u), v_nm));
        s0 = vaddq_f32(s0, e0);
        s1 = vaddq_f32(s1, e1);
    }
    for (; u + 4u <= cols; u += 4u) {
        s0 = vaddq_f32(s0, ot_neon_exp2f4(vsubq_f32(vld1q_f32(zbuf + u), v_nm)));
    }
    float tsum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; u < cols; u++) {
        float d = zbuf[u] - nm;
        if (d > -126.0f) {
            tsum += exp2f(d);
        }
    }
    *m_io = nm;
    *l_io = l + tsum;
}

typedef struct ot_flash_lse_job {
    const float *p_row;
    const float *p_col;
    const float *row_pack;
    const float *col_pack;
    const float *row_norm;
    const float *col_norm;
    const float *col_vec;
    const float *row_w;
    const float *old_u;
    float *out_u;
    uint32_t r_start;
    uint32_t r_count;
    uint32_t r_total_pad;
    uint32_t c_count;
    uint32_t c_total_pad;
    uint32_t d;
    bm_ot_metric metric;
    float eps;
    float rho;
    float tau;
    float inv_eps_l2;
    float scale_out;
    int use_sme;
    int compute_err;
    float *thr_work;
    size_t thr_work_floats;
    double *thr_err;
    _Atomic uint32_t next_blk;
} ot_flash_lse_job;

static void ot_flash_lse_worker(void *vctx, uint32_t tid)
{
    ot_flash_lse_job *j = (ot_flash_lse_job *)vctx;
    const uint32_t d = j->d;
    const uint32_t c_cnt = j->c_count;
    const uint32_t nblks = (j->r_count + OT_MC32 - 1u) / OT_MC32;
    const uint32_t kc_step = d < OT_KC_MAX ? d : OT_KC_MAX;
    const size_t s_ld = OT_KT32 + 8u;
    float *wbuf =
        j->use_sme ? (j->thr_work + (size_t)tid * j->thr_work_floats) : NULL;
    float *xp = wbuf;
    float *s_tile = j->use_sme ? (xp + (size_t)OT_MC32 * kc_step) : NULL;
    double loc_err = 0.0;

    for (;;) {
        const uint32_t blk = atomic_fetch_add_explicit(&j->next_blk, 1u,
                                                       memory_order_relaxed);
        if (blk >= nblks) {
            break;
        }
        const uint32_t r_off = blk * OT_MC32;
        const uint32_t rows =
            j->r_count - r_off < OT_MC32 ? (j->r_count - r_off) : OT_MC32;
        const uint32_t g_r0 = j->r_start + r_off;
        float mv[OT_MC32];
        float lv[OT_MC32];
        for (uint32_t r = 0u; r < rows; r++) {
            mv[r] = -INFINITY;
            lv[r] = 0.0f;
        }

        if (!j->use_sme) {
            float dots[OT_KT32];
            for (uint32_t r = 0u; r < rows; r++) {
                const float *xr = j->p_row + (size_t)(g_r0 + r) * d;
                const float rn = j->row_norm[g_r0 + r];
                for (uint32_t c0 = 0u; c0 < c_cnt; c0 += OT_KT32) {
                    const uint32_t cc =
                        c_cnt - c0 < OT_KT32 ? (c_cnt - c0) : OT_KT32;
                    for (uint32_t u = 0u; u < cc; u++) {
                        dots[u] = ot_neon_dot_f32(
                            xr, j->p_col + (size_t)(c0 + u) * d, d);
                    }
                    ot_neon_lse_scan_row(dots, j->col_norm, j->col_vec, c0, cc,
                                         rn, j->inv_eps_l2, j->metric, &mv[r],
                                         &lv[r]);
                }
            }
        } else if (d <= kc_step) {
            const float *ap_use = NULL;
            if (j->row_pack != NULL && (g_r0 % OT_MR32) == 0u) {
                ap_use = j->row_pack + (size_t)g_r0 * d;
            } else {
                const float *xb = j->p_row + (size_t)g_r0 * d;
                for (uint32_t m = 0u; m < rows; m += OT_MR32) {
                    const uint32_t mr =
                        rows - m < OT_MR32 ? (rows - m) : OT_MR32;
                    ot_pack_trans_blk_f32(xb + (size_t)m * d, d, mr, d,
                                          xp + (size_t)m * d);
                }
                ap_use = xp;
            }
            for (uint32_t c0 = 0u; c0 < c_cnt; c0 += OT_KT32) {
                const uint32_t cc =
                    c_cnt - c0 < OT_KT32 ? (c_cnt - c0) : OT_KT32;
                const float *bp = j->col_pack + (size_t)c0 * d;
                ot_sme_panel_f32(ap_use, bp, s_tile, s_ld, rows, cc, d, 0);
                for (uint32_t r = 0u; r < rows; r++) {
                    ot_neon_lse_scan_row(s_tile + (size_t)r * s_ld, j->col_norm,
                                         j->col_vec, c0, cc,
                                         j->row_norm[g_r0 + r], j->inv_eps_l2,
                                         j->metric, &mv[r], &lv[r]);
                }
            }
        } else {
            const float *xb = j->p_row + (size_t)g_r0 * d;
            for (uint32_t c0 = 0u; c0 < c_cnt; c0 += OT_KT32) {
                const uint32_t cc =
                    c_cnt - c0 < OT_KT32 ? (c_cnt - c0) : OT_KT32;
                for (uint32_t p0 = 0u; p0 < d; p0 += kc_step) {
                    const uint32_t kc = d - p0 < kc_step ? (d - p0) : kc_step;
                    const float *ap_use = NULL;
                    if (j->row_pack != NULL && (g_r0 % OT_MR32) == 0u) {
                        ap_use = j->row_pack + (size_t)p0 * j->r_total_pad +
                                 (size_t)g_r0 * kc;
                    } else {
                        for (uint32_t m = 0u; m < rows; m += OT_MR32) {
                            const uint32_t mr =
                                rows - m < OT_MR32 ? (rows - m) : OT_MR32;
                            ot_pack_trans_blk_f32(xb + (size_t)m * d + p0, d,
                                                  mr, kc, xp + (size_t)m * kc);
                        }
                        ap_use = xp;
                    }
                    const float *bp = j->col_pack +
                                      (size_t)p0 * j->c_total_pad +
                                      (size_t)c0 * kc;
                    ot_sme_panel_f32(ap_use, bp, s_tile, s_ld, rows, cc, kc,
                                     p0 != 0u);
                }
                for (uint32_t r = 0u; r < rows; r++) {
                    ot_neon_lse_scan_row(s_tile + (size_t)r * s_ld, j->col_norm,
                                         j->col_vec, c0, cc,
                                         j->row_norm[g_r0 + r], j->inv_eps_l2,
                                         j->metric, &mv[r], &lv[r]);
                }
            }
        }

        for (uint32_t r = 0u; r < rows; r++) {
            const uint32_t gi = g_r0 + r;
            const double lse2 = (double)mv[r] + log2((double)lv[r]);
            const float new_u = (float)((double)j->scale_out * lse2);
            if (j->compute_err != 0 && j->row_w != NULL && j->old_u != NULL) {
                const double old_ui = (double)j->old_u[gi];
                const double lse_nat = lse2 * OT_LN2;
                const double row_sum =
                    (double)j->row_w[gi] * exp(old_ui / (double)j->eps + lse_nat);
                const double target =
                    (j->rho > 0.0f)
                        ? ((double)j->row_w[gi] * exp(-old_ui / (double)j->rho))
                        : (double)j->row_w[gi];
                loc_err += fabs(row_sum - target);
            }
            j->out_u[gi] = new_u;
        }
    }

    if (j->thr_err != NULL) {
        j->thr_err[tid] = loc_err;
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_ot_flash_lse_slice_f32(
    const float *p_row, const float *p_col, const float *row_pack,
    const float *col_pack, const float *row_norm, const float *col_norm,
    const float *col_vec, const float *row_w, const float *old_u, float *out_u,
    uint32_t r_start, uint32_t r_count, uint32_t r_total, uint32_t c_count,
    uint32_t d, bm_ot_metric metric, float eps, float rho, int compute_err,
    double *err_l1_out, uint32_t threads)
{
    if (r_count == 0u || c_count == 0u || d == 0u) {
        if (err_l1_out != NULL) *err_l1_out = 0.0;
        return BM_OK;
    }
    const int can_sme =
        bm_sme_present() && col_pack != NULL &&
        (uint64_t)r_count * (uint64_t)c_count * (uint64_t)d >= 32768ull;
    const uint32_t nblks = (r_count + OT_MC32 - 1u) / OT_MC32;
    uint32_t nt = ot_neon_threads(threads);
    if (nt > nblks) {
        nt = nblks;
    }
    if ((uint64_t)r_count * c_count * d < 65536ull) {
        nt = 1u;
    }
    if (nt < 1u) {
        nt = 1u;
    }

    const uint32_t kc_step = d < OT_KC_MAX ? d : OT_KC_MAX;
    const size_t s_ld = OT_KT32 + 8u;
    const size_t thr_work_floats =
        can_sme ? ((size_t)OT_MC32 * kc_step + (size_t)OT_MC32 * s_ld + 32u)
                : 0u;
    size_t work_bytes = 0u;
    float *thr_work = NULL;
    if (can_sme) {
        size_t need = (size_t)nt * thr_work_floats * sizeof(float);
        thr_work = (float *)ot_scratch_acquire(need, &work_bytes);
        if (thr_work == NULL) {
            return BM_ERR_MEMORY;
        }
    }

    double thr_err[BM_OT_MAX_THREADS];
    for (uint32_t i = 0u; i < nt; i++) {
        thr_err[i] = 0.0;
    }
    const float tau = ot_tau_for_eps(rho, eps);
    ot_flash_lse_job job = {
        .p_row = p_row,
        .p_col = p_col,
        .row_pack = row_pack,
        .col_pack = col_pack,
        .row_norm = row_norm,
        .col_norm = col_norm,
        .col_vec = col_vec,
        .row_w = row_w,
        .old_u = old_u,
        .out_u = out_u,
        .r_start = r_start,
        .r_count = r_count,
        .r_total_pad = (uint32_t)ot_align_up(r_total, OT_MR32),
        .c_count = c_count,
        .c_total_pad = (uint32_t)ot_align_up(c_count, OT_NR32),
        .d = d,
        .metric = metric,
        .eps = eps,
        .rho = rho,
        .tau = tau,
        .inv_eps_l2 = (float)(OT_LOG2E / (double)eps),
        .scale_out = (float)(-(double)tau * (double)eps * OT_LN2),
        .use_sme = can_sme,
        .compute_err = compute_err,
        .thr_work = thr_work,
        .thr_work_floats = thr_work_floats,
        .thr_err = compute_err ? thr_err : NULL,
        .next_blk = 0u};

    if (nt == 1u) {
        ot_flash_lse_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ot_flash_lse_worker, &job, nt);
    }

    if (err_l1_out != NULL) {
        double tot = 0.0;
        for (uint32_t i = 0u; i < nt; i++) {
            tot += thr_err[i];
        }
        *err_l1_out = tot;
    }
    if (thr_work != NULL) {
        ot_scratch_release(thr_work, work_bytes);
    }
    return BM_OK;
}

// One-pass tiled <P, C> + exact row marginal L1 evaluation.
typedef struct ot_flash_cost_job {
    const float *x;
    const float *y;
    const float *x_pack;
    const float *y_pack;
    const float *x_norm;
    const float *y_norm;
    const float *log2_a;
    const float *log2_b;
    const float *a;
    const float *f;
    const float *g;
    uint32_t r_start;
    uint32_t r_count;
    uint32_t n_pad;
    uint32_t m;
    uint32_t m_pad;
    uint32_t d;
    bm_ot_metric metric;
    float eps;
    float rho;
    float inv_eps_l2;
    int use_sme;
    float *thr_work;
    size_t thr_work_floats;
    double *thr_cost;
    double *thr_err;
    double *thr_mass;
    _Atomic uint32_t next_blk;
} ot_flash_cost_job;

static void ot_flash_cost_worker(void *vctx, uint32_t tid)
{
    ot_flash_cost_job *j = (ot_flash_cost_job *)vctx;
    const uint32_t d = j->d;
    const uint32_t m = j->m;
    const uint32_t nblks = (j->r_count + OT_MC32 - 1u) / OT_MC32;
    const uint32_t kc_step = d < OT_KC_MAX ? d : OT_KC_MAX;
    const size_t s_ld = OT_KT32 + 8u;
    float *wbuf =
        j->use_sme ? (j->thr_work + (size_t)tid * j->thr_work_floats) : NULL;
    float *xp = wbuf;
    float *s_tile = j->use_sme ? (xp + (size_t)OT_MC32 * kc_step) : NULL;
    double loc_cost = 0.0;
    double loc_err = 0.0;
    double loc_mass = 0.0;

    for (;;) {
        const uint32_t blk = atomic_fetch_add_explicit(&j->next_blk, 1u,
                                                       memory_order_relaxed);
        if (blk >= nblks) {
            break;
        }
        const uint32_t r_off = blk * OT_MC32;
        const uint32_t rows =
            j->r_count - r_off < OT_MC32 ? (j->r_count - r_off) : OT_MC32;
        const uint32_t g_r0 = j->r_start + r_off;
        double row_sum[OT_MC32];
        double row_pc[OT_MC32];
        for (uint32_t r = 0u; r < rows; r++) {
            row_sum[r] = 0.0;
            row_pc[r] = 0.0;
        }

        if (!j->use_sme) {
            for (uint32_t r = 0u; r < rows; r++) {
                const uint32_t gi = g_r0 + r;
                const float *xr = j->x + (size_t)gi * d;
                const float rn = j->x_norm[gi];
                const double base_i =
                    (double)j->f[gi] * (double)j->inv_eps_l2 +
                    (double)j->log2_a[gi];
                double rsum = 0.0, rpc = 0.0;
                for (uint32_t c = 0u; c < m; c++) {
                    const float dp =
                        ot_neon_dot_f32(xr, j->y + (size_t)c * d, d);
                    const float cn = j->y_norm[c];
                    float cost;
                    if (j->metric == BM_OT_METRIC_L2_SQ) {
                        cost = fmaf(-2.0f, dp, rn + cn);
                        if (cost < 0.0f) cost = 0.0f;
                    } else if (j->metric == BM_OT_METRIC_L2) {
                        float c2 = fmaf(-2.0f, dp, rn + cn);
                        cost = c2 > 0.0f ? sqrtf(c2) : 0.0f;
                    } else {
                        float cs = dp * rn * cn;
                        if (cs > 1.0f) cs = 1.0f;
                        if (cs < -1.0f) cs = -1.0f;
                        cost = 1.0f - cs;
                    }
                    double ex = base_i +
                                ((double)j->g[c] - (double)cost) *
                                    (double)j->inv_eps_l2 +
                                (double)j->log2_b[c];
                    if (ex > -1000.0) {
                        double pij = exp2(ex);
                        rsum += pij;
                        rpc += pij * (double)cost;
                    }
                }
                row_sum[r] = rsum;
                row_pc[r] = rpc;
            }
        } else {
            const float *xb = j->x + (size_t)g_r0 * d;
            const float *ap_full = NULL;
            if (d <= kc_step) {
                if (j->x_pack != NULL && (g_r0 % OT_MR32) == 0u) {
                    ap_full = j->x_pack + (size_t)g_r0 * d;
                } else {
                    for (uint32_t mm = 0u; mm < rows; mm += OT_MR32) {
                        const uint32_t mr =
                            rows - mm < OT_MR32 ? (rows - mm) : OT_MR32;
                        ot_pack_trans_blk_f32(xb + (size_t)mm * d, d, mr, d,
                                              xp + (size_t)mm * d);
                    }
                    ap_full = xp;
                }
            }
            for (uint32_t c0 = 0u; c0 < m; c0 += OT_KT32) {
                const uint32_t cc = m - c0 < OT_KT32 ? (m - c0) : OT_KT32;
                if (d <= kc_step) {
                    ot_sme_panel_f32(ap_full, j->y_pack + (size_t)c0 * d,
                                     s_tile, s_ld, rows, cc, d, 0);
                } else {
                    for (uint32_t p0 = 0u; p0 < d; p0 += kc_step) {
                        const uint32_t kc =
                            d - p0 < kc_step ? (d - p0) : kc_step;
                        const float *ap = NULL;
                        if (j->x_pack != NULL && (g_r0 % OT_MR32) == 0u) {
                            ap = j->x_pack + (size_t)p0 * j->n_pad +
                                 (size_t)g_r0 * kc;
                        } else {
                            for (uint32_t mm = 0u; mm < rows; mm += OT_MR32) {
                                const uint32_t mr =
                                    rows - mm < OT_MR32 ? (rows - mm) : OT_MR32;
                                ot_pack_trans_blk_f32(
                                    xb + (size_t)mm * d + p0, d, mr, kc,
                                    xp + (size_t)mm * kc);
                            }
                            ap = xp;
                        }
                        ot_sme_panel_f32(
                            ap, j->y_pack + (size_t)p0 * j->m_pad +
                                    (size_t)c0 * kc,
                            s_tile, s_ld, rows, cc, kc, p0 != 0u);
                    }
                }
                const float32x4_t v_ie = vdupq_n_f32(j->inv_eps_l2);
                const float32x4_t v_zero = vdupq_n_f32(0.0f);
                const float32x4_t v_m2 = vdupq_n_f32(-2.0f);
                const float32x4_t v_one = vdupq_n_f32(1.0f);
                const float32x4_t v_m1 = vdupq_n_f32(-1.0f);
                for (uint32_t r = 0u; r < rows; r++) {
                    const uint32_t gi = g_r0 + r;
                    const float rn = j->x_norm[gi];
                    const float base_i =
                        j->f[gi] * j->inv_eps_l2 + j->log2_a[gi];
                    const float32x4_t v_rn = vdupq_n_f32(rn);
                    const float32x4_t v_bi = vdupq_n_f32(base_i);
                    const float *dr = s_tile + (size_t)r * s_ld;
                    float32x4_t acc_p = vdupq_n_f32(0.0f);
                    float32x4_t acc_pc = vdupq_n_f32(0.0f);
                    uint32_t u = 0u;
                    for (; u + 4u <= cc; u += 4u) {
                        float32x4_t dp = vld1q_f32(dr + u);
                        float32x4_t cn = vld1q_f32(j->y_norm + c0 + u);
                        float32x4_t gq = vld1q_f32(j->g + c0 + u);
                        float32x4_t lb = vld1q_f32(j->log2_b + c0 + u);
                        float32x4_t c;
                        if (j->metric == BM_OT_METRIC_L2_SQ) {
                            c = vmaxq_f32(v_zero, vfmaq_f32(vaddq_f32(v_rn, cn),
                                                            v_m2, dp));
                        } else if (j->metric == BM_OT_METRIC_L2) {
                            c = vsqrtq_f32(
                                vmaxq_f32(v_zero, vfmaq_f32(vaddq_f32(v_rn, cn),
                                                            v_m2, dp)));
                        } else {
                            float32x4_t cs = vminq_f32(
                                v_one,
                                vmaxq_f32(v_m1,
                                          vmulq_f32(vmulq_f32(dp, v_rn), cn)));
                            c = vsubq_f32(v_one, cs);
                        }
                        float32x4_t ex = vaddq_f32(
                            vaddq_f32(v_bi, lb),
                            vmulq_f32(vsubq_f32(gq, c), v_ie));
                        float32x4_t pij = ot_neon_exp2f4(ex);
                        acc_p = vaddq_f32(acc_p, pij);
                        acc_pc = vfmaq_f32(acc_pc, pij, c);
                    }
                    double rsum = (double)vaddvq_f32(acc_p);
                    double rpc = (double)vaddvq_f32(acc_pc);
                    for (; u < cc; u++) {
                        const float dp = dr[u];
                        const float cn = j->y_norm[c0 + u];
                        float c;
                        if (j->metric == BM_OT_METRIC_L2_SQ) {
                            c = fmaf(-2.0f, dp, rn + cn);
                            if (c < 0.0f) c = 0.0f;
                        } else if (j->metric == BM_OT_METRIC_L2) {
                            float c2 = fmaf(-2.0f, dp, rn + cn);
                            c = c2 > 0.0f ? sqrtf(c2) : 0.0f;
                        } else {
                            float cs = dp * rn * cn;
                            if (cs > 1.0f) cs = 1.0f;
                            if (cs < -1.0f) cs = -1.0f;
                            c = 1.0f - cs;
                        }
                        double ex = (double)base_i +
                                    ((double)j->g[c0 + u] - (double)c) *
                                        (double)j->inv_eps_l2 +
                                    (double)j->log2_b[c0 + u];
                        if (ex > -1000.0) {
                            double pij = exp2(ex);
                            rsum += pij;
                            rpc += pij * (double)c;
                        }
                    }
                    row_sum[r] += rsum;
                    row_pc[r] += rpc;
                }
            }
        }

        for (uint32_t r = 0u; r < rows; r++) {
            const uint32_t gi = g_r0 + r;
            const double target =
                (j->rho > 0.0f)
                    ? ((double)j->a[gi] * exp(-(double)j->f[gi] / (double)j->rho))
                    : (double)j->a[gi];
            loc_cost += row_pc[r];
            loc_mass += row_sum[r];
            loc_err += fabs(row_sum[r] - target);
        }
    }

    j->thr_cost[tid] = loc_cost;
    j->thr_err[tid] = loc_err;
    j->thr_mass[tid] = loc_mass;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_ot_flash_cost_slice_f32(
    const float *x, const float *y, const float *x_pack, const float *y_pack,
    const float *x_norm, const float *y_norm, const float *log2_a,
    const float *log2_b, const float *a, const float *f, const float *g,
    uint32_t r_start, uint32_t r_count, uint32_t n_total, uint32_t m,
    uint32_t d, bm_ot_metric metric, float eps, float rho,
    double *transport_cost_out, double *marginal_l1_out, double *mass_out,
    uint32_t threads)
{
    if (r_count == 0u || m == 0u || d == 0u) {
        if (transport_cost_out) *transport_cost_out = 0.0;
        if (marginal_l1_out) *marginal_l1_out = 0.0;
        if (mass_out) *mass_out = 0.0;
        return BM_OK;
    }
    const int can_sme =
        bm_sme_present() && y_pack != NULL &&
        (uint64_t)r_count * (uint64_t)m * (uint64_t)d >= 32768ull;
    const uint32_t nblks = (r_count + OT_MC32 - 1u) / OT_MC32;
    uint32_t nt = ot_neon_threads(threads);
    if (nt > nblks) nt = nblks;
    if ((uint64_t)r_count * m * d < 65536ull) nt = 1u;
    if (nt < 1u) nt = 1u;

    const uint32_t kc_step = d < OT_KC_MAX ? d : OT_KC_MAX;
    const size_t s_ld = OT_KT32 + 8u;
    const size_t thr_work_floats =
        can_sme ? ((size_t)OT_MC32 * kc_step + (size_t)OT_MC32 * s_ld + 32u)
                : 0u;
    size_t work_bytes = 0u;
    float *thr_work = NULL;
    if (can_sme) {
        thr_work = (float *)ot_scratch_acquire(
            (size_t)nt * thr_work_floats * sizeof(float), &work_bytes);
        if (thr_work == NULL) {
            return BM_ERR_MEMORY;
        }
    }
    double tc[BM_OT_MAX_THREADS], te[BM_OT_MAX_THREADS], tm[BM_OT_MAX_THREADS];
    for (uint32_t i = 0u; i < nt; i++) {
        tc[i] = 0.0;
        te[i] = 0.0;
        tm[i] = 0.0;
    }
    ot_flash_cost_job job = {
        .x = x,
        .y = y,
        .x_pack = x_pack,
        .y_pack = y_pack,
        .x_norm = x_norm,
        .y_norm = y_norm,
        .log2_a = log2_a,
        .log2_b = log2_b,
        .a = a,
        .f = f,
        .g = g,
        .r_start = r_start,
        .r_count = r_count,
        .n_pad = (uint32_t)ot_align_up(n_total, OT_MR32),
        .m = m,
        .m_pad = (uint32_t)ot_align_up(m, OT_NR32),
        .d = d,
        .metric = metric,
        .eps = eps,
        .rho = rho,
        .inv_eps_l2 = (float)(OT_LOG2E / (double)eps),
        .use_sme = can_sme,
        .thr_work = thr_work,
        .thr_work_floats = thr_work_floats,
        .thr_cost = tc,
        .thr_err = te,
        .thr_mass = tm,
        .next_blk = 0u};

    if (nt == 1u) {
        ot_flash_cost_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ot_flash_cost_worker, &job, nt);
    }

    double sum_c = 0.0, sum_e = 0.0, sum_m = 0.0;
    for (uint32_t i = 0u; i < nt; i++) {
        sum_c += tc[i];
        sum_e += te[i];
        sum_m += tm[i];
    }
    if (transport_cost_out) *transport_cost_out = sum_c;
    if (marginal_l1_out) *marginal_l1_out = sum_e;
    if (mass_out) *mass_out = sum_m;
    if (thr_work != NULL) {
        ot_scratch_release(thr_work, work_bytes);
    }
    return BM_OK;
}

static double ot_dual_entropic_obj(uint32_t n, uint32_t m, const float *a,
                                   const float *b, const float *f,
                                   const float *g, float eps, float rho,
                                   double sum_a, double sum_b, double plan_mass)
{
    if (rho <= 0.0f) {
        double da = 0.0, db = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            da += (double)a[i] * (double)f[i];
        }
        for (uint32_t j = 0u; j < m; j++) {
            db += (double)b[j] * (double)g[j];
        }
        return da + db;
    }
    double ta = 0.0, tb = 0.0;
    const double drho = (double)rho;
    for (uint32_t i = 0u; i < n; i++) {
        ta += (double)a[i] * (exp(-(double)f[i] / drho) - 1.0);
    }
    for (uint32_t j = 0u; j < m; j++) {
        tb += (double)b[j] * (exp(-(double)g[j] / drho) - 1.0);
    }
    double mass = (plan_mass > 0.0) ? plan_mass : (sum_a + ta);
    return -drho * ta - drho * tb - (double)eps * (mass - sum_a * sum_b);
}

// Symmetric self-OT solver OT_eps(a, a) for Sinkhorn divergence (Feydy et al.
// 2019 symmetric damped fixed point f <- 0.5 * (f + T(f))).
static bm_status ot_cpu_self_ot_f32(uint32_t n, uint32_t d, const float *x,
                                    const float *x_pack, const float *x_norm,
                                    const float *a, const float *log2_a,
                                    double sum_a, const ot_sk_cfg *cfg,
                                    double *ot_self_out)
{
    size_t tmp_bytes = 0u;
    const size_t need = (size_t)n * 3u * sizeof(float);
    float *buf = (float *)ot_scratch_acquire(need, &tmp_bytes);
    if (buf == NULL) {
        return BM_ERR_MEMORY;
    }
    float *f = buf;
    float *f_new = buf + n;
    float *cvec = buf + (size_t)2u * n;
    memset(f, 0, (size_t)n * sizeof(float));

    const uint32_t max_it = cfg->max_iters;
    const float eps = cfg->eps;
    const float inv_eps_l2 = (float)(OT_LOG2E / (double)eps);
    const float rho = cfg->rho;
    const int fixed = (cfg->flags & BM_OT_SINKHORN_FIXED_ITERS) != 0u;

    for (uint32_t it = 0u; it < max_it; it++) {
        for (uint32_t i = 0u; i < n; i++) {
            cvec[i] = fmaf(f[i], inv_eps_l2, log2_a[i]);
        }
        bm_status st = bm_cpu_ot_flash_lse_slice_f32(
            x, x, x_pack, x_pack, x_norm, x_norm, cvec, a, f, f_new, 0u, n, n,
            n, d, cfg->metric, eps, rho, 0, NULL, cfg->threads);
        if (st != BM_OK) {
            ot_scratch_release(buf, tmp_bytes);
            return st;
        }
        double max_diff = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            float nxt = 0.5f * (f[i] + f_new[i]);
            double df = fabs((double)nxt - (double)f[i]);
            if (df > max_diff) max_diff = df;
            f[i] = nxt;
        }
        if (!fixed && max_diff <= cfg->tol * 0.1) {
            break;
        }
    }

    *ot_self_out = ot_dual_entropic_obj(n, n, a, a, f, f, eps, rho, sum_a,
                                        sum_a, -1.0);
    ot_scratch_release(buf, tmp_bytes);
    return BM_OK;
}

bm_status bm_cpu_ot_sinkhorn_f32(uint32_t n, uint32_t m, uint32_t d,
                                 const float *x, const float *y, const float *a,
                                 const float *b, float *f_out, float *g_out,
                                 const bm_ot_sinkhorn_params *params,
                                 bm_ot_sinkhorn_info *info)
{
    bm_status st = bm_ot_sinkhorn_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n == 0u || m == 0u || d == 0u || x == NULL || y == NULL || a == NULL ||
        b == NULL || f_out == NULL || g_out == NULL) {
        return BM_ERR_ARG;
    }
    size_t x_el = 0u, y_el = 0u, x_bytes = 0u, y_bytes = 0u;
    if (ot_mul_sz_ovf(n, d, &x_el) || ot_mul_sz_ovf(m, d, &y_el) ||
        ot_mul_sz_ovf(x_el, sizeof(float), &x_bytes) ||
        ot_mul_sz_ovf(y_el, sizeof(float), &y_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t n_bytes = (size_t)n * sizeof(float);
    const size_t m_bytes = (size_t)m * sizeof(float);
    if (ot_ranges_overlap(f_out, n_bytes, g_out, m_bytes) ||
        ot_ranges_overlap(f_out, n_bytes, x, x_bytes) ||
        ot_ranges_overlap(f_out, n_bytes, y, y_bytes) ||
        ot_ranges_overlap(f_out, n_bytes, a, n_bytes) ||
        ot_ranges_overlap(f_out, n_bytes, b, m_bytes) ||
        ot_ranges_overlap(g_out, m_bytes, x, x_bytes) ||
        ot_ranges_overlap(g_out, m_bytes, y, y_bytes) ||
        ot_ranges_overlap(g_out, m_bytes, a, n_bytes) ||
        ot_ranges_overlap(g_out, m_bytes, b, m_bytes)) {
        return BM_ERR_ARG;
    }

    const ot_sk_cfg cfg = ot_resolve_sk_cfg(params);
    const int balanced = (cfg.rho == 0.0f);
    const int use_sme =
        bm_sme_present() &&
        (uint64_t)n * (uint64_t)m * (uint64_t)d >= 32768ull;

    const size_t n_pad = ot_align_up(n, OT_MR32);
    const size_t m_pad = ot_align_up(m, OT_NR32);
    size_t x_pack_el = 0u, y_pack_el = 0u;
    if (use_sme) {
        if (ot_mul_sz_ovf(n_pad, d, &x_pack_el) ||
            ot_mul_sz_ovf(m_pad, d, &y_pack_el)) {
            return BM_ERR_RANGE;
        }
    }
    const size_t max_nm = n > m ? (size_t)n : (size_t)m;
    size_t meta_el = (size_t)n * 2u + (size_t)m * 2u + max_nm + 32u;
    size_t total_el = 0u, total_bytes = 0u;
    if (ot_add_sz_ovf(meta_el, x_pack_el, &total_el) ||
        ot_add_sz_ovf(total_el, y_pack_el, &total_el) ||
        ot_mul_sz_ovf(total_el, sizeof(float), &total_bytes)) {
        return BM_ERR_RANGE;
    }

    size_t sc_bytes = 0u;
    float *sc = (float *)ot_scratch_acquire(total_bytes, &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }

    float *x_norm = sc;
    float *y_norm = x_norm + n;
    float *log2_a = y_norm + m;
    float *log2_b = log2_a + n;
    float *cvec = log2_b + m;
    float *x_pack = use_sme ? (float *)ot_align_up((uintptr_t)(cvec + max_nm), 64u)
                            : NULL;
    float *y_pack = use_sme ? (x_pack + x_pack_el) : NULL;

    double sum_a = 0.0, sum_b = 0.0;
    st = ot_validate_weights(a, n, balanced, log2_a, &sum_a);
    if (st == BM_OK) {
        st = ot_validate_weights(b, m, balanced, log2_b, &sum_b);
    }
    if (st != BM_OK) {
        ot_scratch_release(sc, sc_bytes);
        return st;
    }

    ot_prepare_norms_and_pack(x, n, d, cfg.metric, x_norm, x_pack,
                              use_sme ? 1u : 0u, cfg.threads);
    ot_prepare_norms_and_pack(y, m, d, cfg.metric, y_norm, y_pack,
                              use_sme ? 1u : 0u, cfg.threads);

    memset(f_out, 0, n_bytes);
    memset(g_out, 0, m_bytes);

    const int fixed = (cfg.flags & BM_OT_SINKHORN_FIXED_ITERS) != 0u;
    uint32_t iters_done = 0u;
    int converged = 0;
    double last_err = 0.0;

    for (uint32_t it = 0u; it < cfg.max_iters; it++) {
        const float eps_t = ot_eps_at_iter(&cfg, it);
        const float inv_eps_l2 = (float)(OT_LOG2E / (double)eps_t);
        const int do_chk =
            (!fixed) && (eps_t <= cfg.eps * 1.0001f) &&
            (((it + 1u) % cfg.check_every) == 0u || (it + 1u) == cfg.max_iters);

        for (uint32_t j = 0u; j < m; j++) {
            cvec[j] = fmaf(g_out[j], inv_eps_l2, log2_b[j]);
        }
        double err_f = 0.0;
        st = bm_cpu_ot_flash_lse_slice_f32(
            x, y, x_pack, y_pack, x_norm, y_norm, cvec, a, f_out, f_out, 0u, n,
            n, m, d, cfg.metric, eps_t, cfg.rho, do_chk, &err_f, cfg.threads);
        if (st != BM_OK) {
            ot_scratch_release(sc, sc_bytes);
            return st;
        }

        for (uint32_t i = 0u; i < n; i++) {
            cvec[i] = fmaf(f_out[i], inv_eps_l2, log2_a[i]);
        }
        st = bm_cpu_ot_flash_lse_slice_f32(
            y, x, y_pack, x_pack, y_norm, x_norm, cvec, b, g_out, g_out, 0u, m,
            m, n, d, cfg.metric, eps_t, cfg.rho, 0, NULL, cfg.threads);
        if (st != BM_OK) {
            ot_scratch_release(sc, sc_bytes);
            return st;
        }

        iters_done = it + 1u;
        if (do_chk) {
            last_err = err_f;
            if (err_f <= cfg.tol) {
                converged = 1;
                break;
            }
        }
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->iters = iters_done;
        info->converged = converged;
        double tc = 0.0, ml1 = 0.0, pmass = 0.0;
        st = bm_cpu_ot_flash_cost_slice_f32(
            x, y, x_pack, y_pack, x_norm, y_norm, log2_a, log2_b, a, f_out,
            g_out, 0u, n, n, m, d, cfg.metric, cfg.eps, cfg.rho, &tc, &ml1,
            &pmass, cfg.threads);
        if (st != BM_OK) {
            ot_scratch_release(sc, sc_bytes);
            return st;
        }
        info->transport_cost = tc;
        info->marginal_l1 = ml1;
        info->entropic_cost =
            ot_dual_entropic_obj(n, m, a, b, f_out, g_out, cfg.eps, cfg.rho,
                                 sum_a, sum_b, pmass);
        if (!fixed && ml1 <= cfg.tol) {
            info->converged = 1;
        } else if (fixed) {
            info->converged = (ml1 <= cfg.tol) ? 1 : 0;
        }
        if ((cfg.flags & BM_OT_SINKHORN_COMPUTE_DIVERGENCE) != 0u) {
            double ot_aa = 0.0, ot_bb = 0.0;
            st = ot_cpu_self_ot_f32(n, d, x, x_pack, x_norm, a, log2_a, sum_a,
                                    &cfg, &ot_aa);
            if (st == BM_OK) {
                if (x == y && a == b && n == m) {
                    ot_bb = ot_aa;
                } else {
                    st = ot_cpu_self_ot_f32(m, d, y, y_pack, y_norm, b, log2_b,
                                            sum_b, &cfg, &ot_bb);
                }
            }
            if (st != BM_OK) {
                ot_scratch_release(sc, sc_bytes);
                return st;
            }
            info->sinkhorn_div =
                info->entropic_cost - 0.5 * ot_aa - 0.5 * ot_bb;
        }
        (void)last_err;
    }

    ot_scratch_release(sc, sc_bytes);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. Dense-Cost Matrix Log-Domain Sinkhorn CPU Engine (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct ot_dense_row_job {
    const float *c;
    const float *col_vec;
    const float *a;
    const float *old_f;
    float *out_f;
    uint32_t r_start;
    uint32_t r_count;
    uint32_t m;
    float eps;
    float rho;
    float inv_eps_l2;
    float scale_out;
    int compute_err;
    double *thr_err;
    uint32_t parts;
} ot_dense_row_job;

static void ot_dense_row_worker(void *vctx, uint32_t tid)
{
    const ot_dense_row_job *j = (const ot_dense_row_job *)vctx;
    const uint32_t i0 =
        j->r_start + (uint32_t)(((uint64_t)tid * j->r_count) / j->parts);
    const uint32_t i1 =
        j->r_start + (uint32_t)(((uint64_t)(tid + 1u) * j->r_count) / j->parts);
    const uint32_t m = j->m;
    const float32x4_t v_ie = vdupq_n_f32(j->inv_eps_l2);
    double loc_err = 0.0;

    for (uint32_t i = i0; i < i1; i++) {
        const float *cr = j->c + (size_t)i * m;
        float mv = -INFINITY;
        float lv = 0.0f;
        for (uint32_t b = 0u; b < m; b += 256u) {
            const uint32_t cc = m - b < 256u ? (m - b) : 256u;
            float zbuf[256];
            float32x4_t vmax = vdupq_n_f32(-INFINITY);
            uint32_t u = 0u;
            for (; u + 4u <= cc; u += 4u) {
                float32x4_t cv = vld1q_f32(j->col_vec + b + u);
                float32x4_t cc4 = vld1q_f32(cr + b + u);
                float32x4_t z = vfmsq_f32(cv, cc4, v_ie);
                vst1q_f32(zbuf + u, z);
                vmax = vmaxq_f32(vmax, z);
            }
            float tm = vmaxvq_f32(vmax);
            for (; u < cc; u++) {
                float z = fmaf(-cr[b + u], j->inv_eps_l2, j->col_vec[b + u]);
                zbuf[u] = z;
                if (z > tm) tm = z;
            }
            const float nm = tm > mv ? tm : mv;
            if (lv > 0.0f && nm > mv) {
                lv *= exp2f(mv - nm);
            }
            const float32x4_t v_nm = vdupq_n_f32(nm);
            float32x4_t s0 = vdupq_n_f32(0.0f);
            float32x4_t s1 = vdupq_n_f32(0.0f);
            u = 0u;
            for (; u + 8u <= cc; u += 8u) {
                s0 = vaddq_f32(
                    s0, ot_neon_exp2f4(vsubq_f32(vld1q_f32(zbuf + u), v_nm)));
                s1 = vaddq_f32(
                    s1,
                    ot_neon_exp2f4(vsubq_f32(vld1q_f32(zbuf + u + 4u), v_nm)));
            }
            for (; u + 4u <= cc; u += 4u) {
                s0 = vaddq_f32(
                    s0, ot_neon_exp2f4(vsubq_f32(vld1q_f32(zbuf + u), v_nm)));
            }
            float tsum = vaddvq_f32(vaddq_f32(s0, s1));
            for (; u < cc; u++) {
                float d = zbuf[u] - nm;
                if (d > -126.0f) tsum += exp2f(d);
            }
            mv = nm;
            lv += tsum;
        }
        const double lse2 = (double)mv + log2((double)lv);
        if (j->compute_err != 0 && j->a != NULL && j->old_f != NULL) {
            const double old_fi = (double)j->old_f[i];
            const double rsum =
                (double)j->a[i] * exp(old_fi / (double)j->eps + lse2 * OT_LN2);
            const double target =
                (j->rho > 0.0f)
                    ? ((double)j->a[i] * exp(-old_fi / (double)j->rho))
                    : (double)j->a[i];
            loc_err += fabs(rsum - target);
        }
        j->out_f[i] = (float)((double)j->scale_out * lse2);
    }
    if (j->thr_err != NULL) {
        j->thr_err[tid] = loc_err;
    }
}

__attribute__((visibility("hidden"))) void bm_cpu_ot_dense_lse_row_slice_f32(
    const float *c, const float *col_vec, const float *a, const float *old_f,
    float *out_f, uint32_t r_start, uint32_t r_count, uint32_t m, float eps,
    float rho, int compute_err, double *err_l1_out, uint32_t threads)
{
    if (r_count == 0u || m == 0u) {
        if (err_l1_out) *err_l1_out = 0.0;
        return;
    }
    uint32_t nt = ot_neon_threads(threads);
    if (nt > r_count) nt = r_count;
    if ((uint64_t)r_count * m < 32768ull) nt = 1u;
    double thr_err[BM_OT_MAX_THREADS];
    for (uint32_t i = 0u; i < nt; i++) thr_err[i] = 0.0;
    const float tau = ot_tau_for_eps(rho, eps);
    ot_dense_row_job job = {
        .c = c,
        .col_vec = col_vec,
        .a = a,
        .old_f = old_f,
        .out_f = out_f,
        .r_start = r_start,
        .r_count = r_count,
        .m = m,
        .eps = eps,
        .rho = rho,
        .inv_eps_l2 = (float)(OT_LOG2E / (double)eps),
        .scale_out = (float)(-(double)tau * (double)eps * OT_LN2),
        .compute_err = compute_err,
        .thr_err = compute_err ? thr_err : NULL,
        .parts = nt};
    if (nt == 1u) {
        ot_dense_row_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ot_dense_row_worker, &job, nt);
    }
    if (err_l1_out != NULL) {
        double tot = 0.0;
        for (uint32_t i = 0u; i < nt; i++) tot += thr_err[i];
        *err_l1_out = tot;
    }
}

// Cache-friendly tiled column LSE: sweeps rows sequentially in 64-col slabs so
// every load of C[i, j0..j0+63] is 100% contiguous L1D/L2 streaming!
typedef struct ot_dense_col_job {
    const float *c;
    const float *row_vec;
    float *out_g;
    uint32_t n;
    uint32_t m;
    uint32_t c_start;
    uint32_t c_count;
    float inv_eps_l2;
    float scale_out;
    uint32_t parts;
} ot_dense_col_job;

static void ot_dense_col_worker(void *vctx, uint32_t tid)
{
    const ot_dense_col_job *j = (const ot_dense_col_job *)vctx;
    const uint32_t c_lo =
        j->c_start + (uint32_t)(((uint64_t)tid * j->c_count) / j->parts);
    const uint32_t c_hi =
        j->c_start + (uint32_t)(((uint64_t)(tid + 1u) * j->c_count) / j->parts);
    const uint32_t n = j->n;
    const uint32_t m = j->m;
    const float32x4_t v_ie = vdupq_n_f32(j->inv_eps_l2);

    for (uint32_t c0 = c_lo; c0 < c_hi; c0 += 64u) {
        const uint32_t cc = c_hi - c0 < 64u ? (c_hi - c0) : 64u;
        float mc[64];
        float lc[64];
        for (uint32_t u = 0u; u < cc; u++) {
            mc[u] = -INFINITY;
            lc[u] = 0.0f;
        }
        // Pass 1: column maxes over all rows (fast vector vmaxq_f32, zero exp!)
        for (uint32_t i = 0u; i < n; i++) {
            const float rv = j->row_vec[i];
            const float32x4_t v_rv = vdupq_n_f32(rv);
            const float *cr = j->c + (size_t)i * m + c0;
            uint32_t u = 0u;
            for (; u + 4u <= cc; u += 4u) {
                float32x4_t z = vfmsq_f32(v_rv, vld1q_f32(cr + u), v_ie);
                float32x4_t cur = vld1q_f32(mc + u);
                vst1q_f32(mc + u, vmaxq_f32(cur, z));
            }
            for (; u < cc; u++) {
                float z = fmaf(-cr[u], j->inv_eps_l2, rv);
                if (z > mc[u]) mc[u] = z;
            }
        }
        // Pass 2: exact sum of exp2(z - mc[u]) (zero rescaling!)
        for (uint32_t i = 0u; i < n; i++) {
            const float rv = j->row_vec[i];
            const float32x4_t v_rv = vdupq_n_f32(rv);
            const float *cr = j->c + (size_t)i * m + c0;
            uint32_t u = 0u;
            for (; u + 4u <= cc; u += 4u) {
                float32x4_t z = vfmsq_f32(v_rv, vld1q_f32(cr + u), v_ie);
                float32x4_t e = ot_neon_exp2f4(vsubq_f32(z, vld1q_f32(mc + u)));
                vst1q_f32(lc + u, vaddq_f32(vld1q_f32(lc + u), e));
            }
            for (; u < cc; u++) {
                float d = fmaf(-cr[u], j->inv_eps_l2, rv) - mc[u];
                if (d > -126.0f) lc[u] += exp2f(d);
            }
        }
        for (uint32_t u = 0u; u < cc; u++) {
            const double lse2 = (double)mc[u] + log2((double)lc[u]);
            j->out_g[c0 + u] = (float)((double)j->scale_out * lse2);
        }
    }
}

__attribute__((visibility("hidden"))) void bm_cpu_ot_dense_lse_col_slice_f32(
    const float *c, const float *row_vec, float *out_g, uint32_t n, uint32_t m,
    uint32_t c_start, uint32_t c_count, float eps, float rho, uint32_t threads)
{
    if (n == 0u || c_count == 0u) {
        return;
    }
    uint32_t nt = ot_neon_threads(threads);
    const uint32_t slabs = (c_count + 63u) / 64u;
    if (nt > slabs) nt = slabs;
    if ((uint64_t)n * c_count < 32768ull) nt = 1u;
    if (nt < 1u) nt = 1u;
    const float tau = ot_tau_for_eps(rho, eps);
    ot_dense_col_job job = {
        .c = c,
        .row_vec = row_vec,
        .out_g = out_g,
        .n = n,
        .m = m,
        .c_start = c_start,
        .c_count = c_count,
        .inv_eps_l2 = (float)(OT_LOG2E / (double)eps),
        .scale_out = (float)(-(double)tau * (double)eps * OT_LN2),
        .parts = nt};
    if (nt == 1u) {
        ot_dense_col_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ot_dense_col_worker, &job, nt);
    }
}

typedef struct ot_dense_plan_job {
    const float *c;
    const float *a;
    const float *log2_a;
    const float *log2_b;
    const float *f;
    const float *g;
    float *p_out;
    uint32_t n;
    uint32_t m;
    float inv_eps_l2;
    float rho;
    double *thr_cost;
    double *thr_err;
    double *thr_mass;
    uint32_t parts;
} ot_dense_plan_job;

static void ot_dense_plan_worker(void *vctx, uint32_t tid)
{
    const ot_dense_plan_job *j = (const ot_dense_plan_job *)vctx;
    const uint32_t i0 = (uint32_t)(((uint64_t)tid * j->n) / j->parts);
    const uint32_t i1 = (uint32_t)(((uint64_t)(tid + 1u) * j->n) / j->parts);
    const uint32_t m = j->m;
    const float32x4_t v_ie = vdupq_n_f32(j->inv_eps_l2);
    double loc_cost = 0.0, loc_err = 0.0, loc_mass = 0.0;

    for (uint32_t i = i0; i < i1; i++) {
        const float *cr = j->c + (size_t)i * m;
        float *pr = (j->p_out != NULL) ? (j->p_out + (size_t)i * m) : NULL;
        const float bi = j->f[i] * j->inv_eps_l2 + j->log2_a[i];
        const float32x4_t v_bi = vdupq_n_f32(bi);
        float32x4_t ap = vdupq_n_f32(0.0f);
        float32x4_t apc = vdupq_n_f32(0.0f);
        uint32_t u = 0u;
        for (; u + 4u <= m; u += 4u) {
            float32x4_t cv = vld1q_f32(cr + u);
            float32x4_t gv = vld1q_f32(j->g + u);
            float32x4_t lb = vld1q_f32(j->log2_b + u);
            float32x4_t ex =
                vaddq_f32(vaddq_f32(v_bi, lb), vmulq_f32(vsubq_f32(gv, cv), v_ie));
            float32x4_t pij = ot_neon_exp2f4(ex);
            if (pr != NULL) {
                vst1q_f32(pr + u, pij);
            }
            ap = vaddq_f32(ap, pij);
            apc = vfmaq_f32(apc, pij, cv);
        }
        double rsum = (double)vaddvq_f32(ap);
        double rpc = (double)vaddvq_f32(apc);
        for (; u < m; u++) {
            double ex = (double)bi +
                        ((double)j->g[u] - (double)cr[u]) *
                            (double)j->inv_eps_l2 +
                        (double)j->log2_b[u];
            float pf = (ex > -126.0) ? (float)exp2(ex) : 0.0f;
            if (pr != NULL) {
                pr[u] = pf;
            }
            rsum += (double)pf;
            rpc += (double)pf * (double)cr[u];
        }
        const double target =
            (j->rho > 0.0f)
                ? ((double)j->a[i] * exp(-(double)j->f[i] / (double)j->rho))
                : (double)j->a[i];
        loc_cost += rpc;
        loc_mass += rsum;
        loc_err += fabs(rsum - target);
    }
    j->thr_cost[tid] = loc_cost;
    j->thr_err[tid] = loc_err;
    j->thr_mass[tid] = loc_mass;
}

bm_status bm_cpu_ot_sinkhorn_dense_f32(uint32_t n, uint32_t m, const float *c,
                                       const float *a, const float *b,
                                       float *f_out, float *g_out, float *p_out,
                                       const bm_ot_sinkhorn_params *params,
                                       bm_ot_sinkhorn_info *info)
{
    bm_status st = bm_ot_sinkhorn_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n == 0u || m == 0u || c == NULL || a == NULL || b == NULL ||
        f_out == NULL || g_out == NULL) {
        return BM_ERR_ARG;
    }
    size_t nm = 0u, c_bytes = 0u;
    if (ot_mul_sz_ovf(n, m, &nm) || ot_mul_sz_ovf(nm, sizeof(float), &c_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t n_bytes = (size_t)n * sizeof(float);
    const size_t m_bytes = (size_t)m * sizeof(float);
    if (ot_ranges_overlap(f_out, n_bytes, g_out, m_bytes) ||
        ot_ranges_overlap(f_out, n_bytes, c, c_bytes) ||
        ot_ranges_overlap(f_out, n_bytes, a, n_bytes) ||
        ot_ranges_overlap(f_out, n_bytes, b, m_bytes) ||
        ot_ranges_overlap(g_out, m_bytes, c, c_bytes) ||
        ot_ranges_overlap(g_out, m_bytes, a, n_bytes) ||
        ot_ranges_overlap(g_out, m_bytes, b, m_bytes)) {
        return BM_ERR_ARG;
    }
    if (p_out != NULL) {
        if (ot_ranges_overlap(p_out, c_bytes, c, c_bytes) ||
            ot_ranges_overlap(p_out, c_bytes, a, n_bytes) ||
            ot_ranges_overlap(p_out, c_bytes, b, m_bytes) ||
            ot_ranges_overlap(p_out, c_bytes, f_out, n_bytes) ||
            ot_ranges_overlap(p_out, c_bytes, g_out, m_bytes)) {
            return BM_ERR_ARG;
        }
    }

    const ot_sk_cfg cfg = ot_resolve_sk_cfg(params);
    if ((cfg.flags & BM_OT_SINKHORN_COMPUTE_DIVERGENCE) != 0u) {
        return BM_ERR_UNSUPPORTED;
    }
    const int balanced = (cfg.rho == 0.0f);
    const size_t max_nm = n > m ? (size_t)n : (size_t)m;
    size_t sc_bytes = 0u;
    float *sc = (float *)ot_scratch_acquire(
        ((size_t)n + (size_t)m + max_nm + 16u) * sizeof(float), &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    float *log2_a = sc;
    float *log2_b = log2_a + n;
    float *vec = log2_b + m;

    double sum_a = 0.0, sum_b = 0.0;
    st = ot_validate_weights(a, n, balanced, log2_a, &sum_a);
    if (st == BM_OK) {
        st = ot_validate_weights(b, m, balanced, log2_b, &sum_b);
    }
    if (st != BM_OK) {
        ot_scratch_release(sc, sc_bytes);
        return st;
    }

    memset(f_out, 0, n_bytes);
    memset(g_out, 0, m_bytes);
    const int fixed = (cfg.flags & BM_OT_SINKHORN_FIXED_ITERS) != 0u;
    uint32_t iters_done = 0u;
    int converged = 0;

    for (uint32_t it = 0u; it < cfg.max_iters; it++) {
        const float eps_t = ot_eps_at_iter(&cfg, it);
        const float inv_eps_l2 = (float)(OT_LOG2E / (double)eps_t);
        const int do_chk =
            (!fixed) && (eps_t <= cfg.eps * 1.0001f) &&
            (((it + 1u) % cfg.check_every) == 0u || (it + 1u) == cfg.max_iters);

        for (uint32_t j = 0u; j < m; j++) {
            vec[j] = fmaf(g_out[j], inv_eps_l2, log2_b[j]);
        }
        double err_f = 0.0;
        bm_cpu_ot_dense_lse_row_slice_f32(c, vec, a, f_out, f_out, 0u, n, m,
                                          eps_t, cfg.rho, do_chk, &err_f,
                                          cfg.threads);

        for (uint32_t i = 0u; i < n; i++) {
            vec[i] = fmaf(f_out[i], inv_eps_l2, log2_a[i]);
        }
        bm_cpu_ot_dense_lse_col_slice_f32(c, vec, g_out, n, m, 0u, m, eps_t,
                                          cfg.rho, cfg.threads);

        iters_done = it + 1u;
        if (do_chk && err_f <= cfg.tol) {
            converged = 1;
            break;
        }
    }

    if (p_out != NULL || info != NULL) {
        uint32_t nt = ot_neon_threads(cfg.threads);
        if (nt > n) nt = n;
        if ((uint64_t)n * m < 32768ull) nt = 1u;
        double tc[BM_OT_MAX_THREADS], te[BM_OT_MAX_THREADS],
            tm[BM_OT_MAX_THREADS];
        for (uint32_t i = 0u; i < nt; i++) {
            tc[i] = 0.0;
            te[i] = 0.0;
            tm[i] = 0.0;
        }
        ot_dense_plan_job pjob = {
            .c = c,
            .a = a,
            .log2_a = log2_a,
            .log2_b = log2_b,
            .f = f_out,
            .g = g_out,
            .p_out = p_out,
            .n = n,
            .m = m,
            .inv_eps_l2 = (float)(OT_LOG2E / (double)cfg.eps),
            .rho = cfg.rho,
            .thr_cost = tc,
            .thr_err = te,
            .thr_mass = tm,
            .parts = nt};
        if (nt == 1u) {
            ot_dense_plan_worker(&pjob, 0u);
        } else {
            bm_sme_pool_run(ot_dense_plan_worker, &pjob, nt);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            double sum_c = 0.0, sum_e = 0.0, sum_m = 0.0;
            for (uint32_t i = 0u; i < nt; i++) {
                sum_c += tc[i];
                sum_e += te[i];
                sum_m += tm[i];
            }
            info->iters = iters_done;
            info->transport_cost = sum_c;
            info->marginal_l1 = sum_e;
            info->entropic_cost =
                ot_dual_entropic_obj(n, m, a, b, f_out, g_out, cfg.eps, cfg.rho,
                                     sum_a, sum_b, sum_m);
            info->converged = (!fixed && converged) ? 1
                                                    : ((sum_e <= cfg.tol) ? 1 : 0);
        }
    }

    ot_scratch_release(sc, sc_bytes);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. Zero-Materialization Barycentric Transport Map CPU Engine (Dual-SME2+NEON)
// ---------------------------------------------------------------------------

typedef struct ot_bary_job {
    const float *x;
    const float *y;
    const float *y_pack;
    const float *x_norm;
    const float *y_norm;
    const float *col_vec;
    const float *v;
    const float *v_pack;
    float *t_out;
    uint32_t r_start;
    uint32_t r_count;
    uint32_t m;
    uint32_t m_pad;
    uint32_t d;
    uint32_t k;
    uint32_t k_pad;
    bm_ot_metric metric;
    float inv_eps_l2;
    int use_sme;
    float *thr_work;
    size_t thr_work_floats;
    _Atomic uint32_t next_blk;
} ot_bary_job;

static void ot_bary_worker(void *vctx, uint32_t tid)
{
    ot_bary_job *j = (ot_bary_job *)vctx;
    const uint32_t m = j->m;
    const uint32_t d = j->d;
    const uint32_t k = j->k;
    const uint32_t mc = 64u;
    const uint32_t kt = 128u;
    const uint32_t nblks = (j->r_count + mc - 1u) / mc;
    const uint32_t kc_step = d < OT_KC_MAX ? d : OT_KC_MAX;
    const size_t s_ld = kt + 8u;
    const size_t o_ld = ot_align_up(k, 8u);

    float *wbuf = j->thr_work + (size_t)tid * j->thr_work_floats;
    float *xp = wbuf;
    float *s_tile = xp + (size_t)mc * kc_step;
    float *w_pack = s_tile + (size_t)mc * s_ld;
    float *o_tile = w_pack + (size_t)mc * kt;
    float *o_part = o_tile + (size_t)mc * o_ld;

    const float32x4_t v_ie = vdupq_n_f32(j->inv_eps_l2);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_m2 = vdupq_n_f32(-2.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_m1 = vdupq_n_f32(-1.0f);

    for (;;) {
        const uint32_t blk = atomic_fetch_add_explicit(&j->next_blk, 1u,
                                                       memory_order_relaxed);
        if (blk >= nblks) {
            break;
        }
        const uint32_t r_off = blk * mc;
        const uint32_t rows = j->r_count - r_off < mc ? (j->r_count - r_off) : mc;
        const uint32_t g_r0 = j->r_start + r_off;
        const float *xb = j->x + (size_t)g_r0 * d;

        float mv[64], lv[64];
        for (uint32_t r = 0u; r < rows; r++) {
            mv[r] = -INFINITY;
            lv[r] = 0.0f;
            memset(o_tile + (size_t)r * o_ld, 0, (size_t)k * sizeof(float));
        }

        if (j->use_sme && d <= kc_step) {
            for (uint32_t mm = 0u; mm < rows; mm += OT_MR32) {
                const uint32_t mr =
                    rows - mm < OT_MR32 ? (rows - mm) : OT_MR32;
                ot_pack_trans_blk_f32(xb + (size_t)mm * d, d, mr, d,
                                      xp + (size_t)mm * d);
            }
        }

        for (uint32_t c0 = 0u; c0 < m; c0 += kt) {
            const uint32_t cc = m - c0 < kt ? (m - c0) : kt;
            // 1. Compute S[rows, cc] = X_blk * Y_tile^T
            if (j->use_sme) {
                if (d <= kc_step) {
                    ot_sme_panel_f32(xp, j->y_pack + (size_t)c0 * d, s_tile,
                                     s_ld, rows, cc, d, 0);
                } else {
                    for (uint32_t p0 = 0u; p0 < d; p0 += kc_step) {
                        const uint32_t kc =
                            d - p0 < kc_step ? (d - p0) : kc_step;
                        for (uint32_t mm = 0u; mm < rows; mm += OT_MR32) {
                            const uint32_t mr =
                                rows - mm < OT_MR32 ? (rows - mm) : OT_MR32;
                            ot_pack_trans_blk_f32(xb + (size_t)mm * d + p0, d,
                                                  mr, kc, xp + (size_t)mm * kc);
                        }
                        ot_sme_panel_f32(
                            xp, j->y_pack + (size_t)p0 * j->m_pad +
                                    (size_t)c0 * kc,
                            s_tile, s_ld, rows, cc, kc, p0 != 0u);
                    }
                }
            } else {
                for (uint32_t r = 0u; r < rows; r++) {
                    const float *xr = xb + (size_t)r * d;
                    float *sr = s_tile + (size_t)r * s_ld;
                    for (uint32_t u = 0u; u < cc; u++) {
                        sr[u] = ot_neon_dot_f32(
                            xr, j->y + (size_t)(c0 + u) * d, d);
                    }
                }
            }

            // 2. Online softmax in-place over s_tile[rows, cc] + rescale o_tile
            for (uint32_t r = 0u; r < rows; r++) {
                const float rn = j->x_norm[g_r0 + r];
                const float32x4_t v_rn = vdupq_n_f32(rn);
                float *sr = s_tile + (size_t)r * s_ld;
                float32x4_t vmax = vdupq_n_f32(-INFINITY);
                uint32_t u = 0u;
                for (; u + 4u <= cc; u += 4u) {
                    float32x4_t dp = vld1q_f32(sr + u);
                    float32x4_t cn = vld1q_f32(j->y_norm + c0 + u);
                    float32x4_t cv = vld1q_f32(j->col_vec + c0 + u);
                    float32x4_t c;
                    if (j->metric == BM_OT_METRIC_L2_SQ) {
                        c = vmaxq_f32(v_zero, vfmaq_f32(vaddq_f32(v_rn, cn),
                                                        v_m2, dp));
                    } else if (j->metric == BM_OT_METRIC_L2) {
                        c = vsqrtq_f32(
                            vmaxq_f32(v_zero, vfmaq_f32(vaddq_f32(v_rn, cn),
                                                        v_m2, dp)));
                    } else {
                        float32x4_t cs = vminq_f32(
                            v_one,
                            vmaxq_f32(v_m1, vmulq_f32(vmulq_f32(dp, v_rn), cn)));
                        c = vsubq_f32(v_one, cs);
                    }
                    float32x4_t z = vfmsq_f32(cv, c, v_ie);
                    vst1q_f32(sr + u, z);
                    vmax = vmaxq_f32(vmax, z);
                }
                float tm = vmaxvq_f32(vmax);
                for (; u < cc; u++) {
                    const float dp = sr[u];
                    const float cn = j->y_norm[c0 + u];
                    float c;
                    if (j->metric == BM_OT_METRIC_L2_SQ) {
                        c = fmaf(-2.0f, dp, rn + cn);
                        if (c < 0.0f) c = 0.0f;
                    } else if (j->metric == BM_OT_METRIC_L2) {
                        float c2 = fmaf(-2.0f, dp, rn + cn);
                        c = c2 > 0.0f ? sqrtf(c2) : 0.0f;
                    } else {
                        float cs = dp * rn * cn;
                        if (cs > 1.0f) cs = 1.0f;
                        if (cs < -1.0f) cs = -1.0f;
                        c = 1.0f - cs;
                    }
                    float z = fmaf(-c, j->inv_eps_l2, j->col_vec[c0 + u]);
                    sr[u] = z;
                    if (z > tm) tm = z;
                }
                const float m_old = mv[r];
                const float nm = tm > m_old ? tm : m_old;
                if (lv[r] > 0.0f && nm > m_old) {
                    const float alpha = exp2f(m_old - nm);
                    lv[r] *= alpha;
                    float *orow = o_tile + (size_t)r * o_ld;
                    const float32x4_t va = vdupq_n_f32(alpha);
                    uint32_t q = 0u;
                    for (; q + 4u <= k; q += 4u) {
                        vst1q_f32(orow + q, vmulq_f32(vld1q_f32(orow + q), va));
                    }
                    for (; q < k; q++) {
                        orow[q] *= alpha;
                    }
                }
                mv[r] = nm;
                const float32x4_t v_nm = vdupq_n_f32(nm);
                float32x4_t s0 = vdupq_n_f32(0.0f);
                u = 0u;
                for (; u + 4u <= cc; u += 4u) {
                    float32x4_t e = ot_neon_exp2f4(vsubq_f32(vld1q_f32(sr + u), v_nm));
                    vst1q_f32(sr + u, e);
                    s0 = vaddq_f32(s0, e);
                }
                float tsum = vaddvq_f32(s0);
                for (; u < cc; u++) {
                    float dval = sr[u] - nm;
                    float e = (dval > -126.0f) ? exp2f(dval) : 0.0f;
                    sr[u] = e;
                    tsum += e;
                }
                lv[r] += tsum;
            }

            // 3. Accumulate O_tile[rows, k] += W_tile[rows, cc] * V[c0..c0+cc, k]
            if (j->use_sme && j->v_pack != NULL) {
                for (uint32_t mm = 0u; mm < rows; mm += OT_MR32) {
                    const uint32_t mr =
                        rows - mm < OT_MR32 ? (rows - mm) : OT_MR32;
                    ot_pack_trans_blk_f32(s_tile + (size_t)mm * s_ld, s_ld, mr,
                                          cc, w_pack + (size_t)mm * cc);
                }
                // v_pack stores for each c0-tile [k_pad/32][cc][32].
                const float *vp_tile =
                    j->v_pack + (size_t)(c0 / kt) * (size_t)j->k_pad * kt;
                ot_sme_panel_f32(w_pack, vp_tile, o_part, o_ld, rows, k, cc, 0);
                for (uint32_t r = 0u; r < rows; r++) {
                    float *od = o_tile + (size_t)r * o_ld;
                    const float *op = o_part + (size_t)r * o_ld;
                    uint32_t q = 0u;
                    for (; q + 4u <= k; q += 4u) {
                        vst1q_f32(od + q,
                                  vaddq_f32(vld1q_f32(od + q), vld1q_f32(op + q)));
                    }
                    for (; q < k; q++) {
                        od[q] += op[q];
                    }
                }
            } else {
                for (uint32_t r = 0u; r < rows; r++) {
                    const float *wr = s_tile + (size_t)r * s_ld;
                    float *od = o_tile + (size_t)r * o_ld;
                    for (uint32_t u = 0u; u < cc; u++) {
                        const float wval = wr[u];
                        if (wval == 0.0f) continue;
                        const float32x4_t vw = vdupq_n_f32(wval);
                        const float *vr = j->v + (size_t)(c0 + u) * k;
                        uint32_t q = 0u;
                        for (; q + 4u <= k; q += 4u) {
                            vst1q_f32(od + q,
                                      vfmaq_f32(vld1q_f32(od + q), vw,
                                                vld1q_f32(vr + q)));
                        }
                        for (; q < k; q++) {
                            od[q] = fmaf(wval, vr[q], od[q]);
                        }
                    }
                }
            }
        }

        // Normalize and write T_out[g_r0..g_r0+rows, k]
        for (uint32_t r = 0u; r < rows; r++) {
            const float inv_l = (lv[r] > 0.0f) ? (1.0f / lv[r]) : 0.0f;
            const float32x4_t vil = vdupq_n_f32(inv_l);
            const float *os = o_tile + (size_t)r * o_ld;
            float *td = j->t_out + (size_t)(g_r0 + r) * k;
            uint32_t q = 0u;
            for (; q + 4u <= k; q += 4u) {
                vst1q_f32(td + q, vmulq_f32(vld1q_f32(os + q), vil));
            }
            for (; q < k; q++) {
                td[q] = os[q] * inv_l;
            }
        }
    }
}

typedef struct ot_pack_v_job {
    const float *v;
    float *v_pack;
    uint32_t m;
    uint32_t k;
    uint32_t k_pad;
    uint32_t kt;
    uint32_t n_tiles;
    uint32_t parts;
} ot_pack_v_job;

static void ot_pack_v_worker(void *vctx, uint32_t tid)
{
    const ot_pack_v_job *j = (const ot_pack_v_job *)vctx;
    const uint32_t t0 = (uint32_t)(((uint64_t)tid * j->n_tiles) / j->parts);
    const uint32_t t1 =
        (uint32_t)(((uint64_t)(tid + 1u) * j->n_tiles) / j->parts);
    for (uint32_t t = t0; t < t1; t++) {
        const uint32_t c0 = t * j->kt;
        const uint32_t cc = j->m - c0 < j->kt ? (j->m - c0) : j->kt;
        float *dst_tile =
            j->v_pack + (size_t)t * (size_t)j->k_pad * (size_t)j->kt;
        for (uint32_t q0 = 0u; q0 < j->k; q0 += OT_NR32) {
            const uint32_t qc =
                j->k - q0 < OT_NR32 ? (j->k - q0) : OT_NR32;
            ot_pack_notrans_blk_f32(j->v + (size_t)c0 * j->k + q0, j->k, cc, qc,
                                    dst_tile + (size_t)q0 * cc);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_ot_barycentric_slice_f32(
    uint32_t r_start, uint32_t r_count, uint32_t n_total, uint32_t m,
    uint32_t d, uint32_t k, const float *x, const float *y, const float *b,
    const float *g, const float *v, float *t_out, bm_ot_metric metric,
    float eps, uint32_t threads)
{
    (void)n_total;
    if (r_count == 0u || m == 0u || d == 0u || k == 0u) {
        return BM_OK;
    }
    const uint32_t mc = 64u;
    const uint32_t kt = 128u;
    const int use_sme =
        bm_sme_present() &&
        (uint64_t)r_count * (uint64_t)m * (uint64_t)(d + k) >= 65536ull;
    const uint32_t nblks = (r_count + mc - 1u) / mc;
    uint32_t nt =
        use_sme ? ot_sme_span_threads(threads) : ot_neon_threads(threads);
    if (nt > nblks) nt = nblks;
    if ((uint64_t)r_count * m * (d + k) < 65536ull) nt = 1u;
    if (nt < 1u) nt = 1u;

    const uint32_t m_pad = (uint32_t)ot_align_up(m, OT_NR32);
    const uint32_t k_pad = (uint32_t)ot_align_up(k, OT_NR32);
    const uint32_t kc_step = d < OT_KC_MAX ? d : OT_KC_MAX;
    const size_t s_ld = kt + 8u;
    const size_t o_ld = ot_align_up(k, 8u);
    const uint32_t n_vtiles = (m + kt - 1u) / kt;

    size_t thr_work_floats = (size_t)mc * kc_step + (size_t)mc * s_ld +
                             (size_t)mc * kt + (size_t)2u * mc * o_ld + 32u;
    size_t y_pack_el = use_sme ? (size_t)m_pad * d : 0u;
    size_t v_pack_el = use_sme ? (size_t)n_vtiles * (size_t)k_pad * kt : 0u;
    size_t meta_el = (size_t)r_count + (size_t)m * 2u + 32u;
    size_t total_el = 0u, total_bytes = 0u;
    if (ot_add_sz_ovf(meta_el, y_pack_el, &total_el) ||
        ot_add_sz_ovf(total_el, v_pack_el, &total_el) ||
        ot_add_sz_ovf(total_el, (size_t)nt * thr_work_floats, &total_el) ||
        ot_mul_sz_ovf(total_el, sizeof(float), &total_bytes)) {
        return BM_ERR_RANGE;
    }

    size_t sc_bytes = 0u;
    float *sc = (float *)ot_scratch_acquire(total_bytes, &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    float *x_norm_loc = sc;
    float *y_norm = x_norm_loc + r_count;
    float *col_vec = y_norm + m;
    float *thr_work = (float *)ot_align_up((uintptr_t)(col_vec + m), 64u);
    float *y_pack = use_sme ? (thr_work + (size_t)nt * thr_work_floats) : NULL;
    float *v_pack = use_sme ? (y_pack + y_pack_el) : NULL;

    const float inv_eps_l2 = (float)(OT_LOG2E / (double)eps);
    for (uint32_t j = 0u; j < m; j++) {
        col_vec[j] = fmaf(g[j], inv_eps_l2, log2f(b[j]));
    }
    ot_prepare_norms_and_pack(x + (size_t)r_start * d, r_count, d, metric,
                              x_norm_loc, NULL, 0u, threads);
    ot_prepare_norms_and_pack(y, m, d, metric, y_norm, y_pack,
                              use_sme ? 1u : 0u, threads);
    if (use_sme) {
        uint32_t pnt = ot_neon_threads(threads);
        if (pnt > n_vtiles) pnt = n_vtiles;
        if ((uint64_t)m * k < 32768ull) pnt = 1u;
        ot_pack_v_job pv = {.v = v,
                            .v_pack = v_pack,
                            .m = m,
                            .k = k,
                            .k_pad = k_pad,
                            .kt = kt,
                            .n_tiles = n_vtiles,
                            .parts = pnt};
        if (pnt == 1u) {
            ot_pack_v_worker(&pv, 0u);
        } else {
            bm_sme_pool_run(ot_pack_v_worker, &pv, pnt);
        }
    }

    // Note x_norm_loc is indexed relative to r_start; pass pointer shifted by
    // -r_start ONLY safely via r_start=0 and shifted x/t_out pointers!
    ot_bary_job job = {.x = x + (size_t)r_start * d,
                       .y = y,
                       .y_pack = y_pack,
                       .x_norm = x_norm_loc,
                       .y_norm = y_norm,
                       .col_vec = col_vec,
                       .v = v,
                       .v_pack = v_pack,
                       .t_out = t_out + (size_t)r_start * k,
                       .r_start = 0u,
                       .r_count = r_count,
                       .m = m,
                       .m_pad = m_pad,
                       .d = d,
                       .k = k,
                       .k_pad = k_pad,
                       .metric = metric,
                       .inv_eps_l2 = inv_eps_l2,
                       .use_sme = use_sme,
                       .thr_work = thr_work,
                       .thr_work_floats = thr_work_floats,
                       .next_blk = 0u};
    if (nt == 1u) {
        ot_bary_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ot_bary_worker, &job, nt);
    }

    ot_scratch_release(sc, sc_bytes);
    return BM_OK;
}

bm_status bm_cpu_ot_barycentric_map_f32(uint32_t n, uint32_t m, uint32_t d,
                                        uint32_t k, const float *x,
                                        const float *y, const float *a,
                                        const float *b, const float *f,
                                        const float *g, const float *v,
                                        float *t_out,
                                        const bm_ot_bary_params *params,
                                        bm_ot_bary_info *info)
{
    bm_status st = bm_ot_bary_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n == 0u || m == 0u || d == 0u || k == 0u || x == NULL || y == NULL ||
        a == NULL || b == NULL || f == NULL || g == NULL || v == NULL ||
        t_out == NULL) {
        return BM_ERR_ARG;
    }
    size_t x_el = 0u, y_el = 0u, v_el = 0u, t_el = 0u;
    size_t x_bytes = 0u, y_bytes = 0u, v_bytes = 0u, t_bytes = 0u;
    if (ot_mul_sz_ovf(n, d, &x_el) || ot_mul_sz_ovf(m, d, &y_el) ||
        ot_mul_sz_ovf(m, k, &v_el) || ot_mul_sz_ovf(n, k, &t_el) ||
        ot_mul_sz_ovf(x_el, sizeof(float), &x_bytes) ||
        ot_mul_sz_ovf(y_el, sizeof(float), &y_bytes) ||
        ot_mul_sz_ovf(v_el, sizeof(float), &v_bytes) ||
        ot_mul_sz_ovf(t_el, sizeof(float), &t_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t n_bytes = (size_t)n * sizeof(float);
    const size_t m_bytes = (size_t)m * sizeof(float);
    if (ot_ranges_overlap(t_out, t_bytes, x, x_bytes) ||
        ot_ranges_overlap(t_out, t_bytes, y, y_bytes) ||
        ot_ranges_overlap(t_out, t_bytes, a, n_bytes) ||
        ot_ranges_overlap(t_out, t_bytes, b, m_bytes) ||
        ot_ranges_overlap(t_out, t_bytes, f, n_bytes) ||
        ot_ranges_overlap(t_out, t_bytes, g, m_bytes) ||
        ot_ranges_overlap(t_out, t_bytes, v, v_bytes)) {
        return BM_ERR_ARG;
    }

    st = ot_validate_weights(a, n, 0, NULL, NULL);
    if (st == BM_OK) {
        st = ot_validate_weights(b, m, 0, NULL, NULL);
    }
    if (st != BM_OK) {
        return st;
    }
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(f[i])) return BM_ERR_NONFINITE;
    }
    for (uint32_t j = 0u; j < m; j++) {
        if (!isfinite(g[j])) return BM_ERR_NONFINITE;
    }

    const bm_ot_metric metric =
        (params != NULL) ? params->metric : BM_OT_METRIC_L2_SQ;
    const float eps =
        (params != NULL && params->eps > 0.0f) ? params->eps : 0.1f;
    const uint32_t threads = (params != NULL) ? params->threads : 0u;

    st = bm_cpu_ot_barycentric_slice_f32(0u, n, n, m, d, k, x, y, b, g, v,
                                         t_out, metric, eps, threads);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
    }
    return st;
}

// ---------------------------------------------------------------------------
// 4. Exact 1D & Sliced Wasserstein-p CPU Engine (Philox + SME2 + 10-Core Radix)
// ---------------------------------------------------------------------------

static inline void ot_philox4x32(uint32_t c0, uint32_t c1, uint32_t c2,
                                 uint32_t c3, uint64_t seed, uint32_t out[4])
{
    uint32_t k0 = (uint32_t)seed;
    uint32_t k1 = (uint32_t)(seed >> 32);
    for (int step = 0; step < 10; step++) {
        uint64_t p0 = (uint64_t)OT_PHILOX_M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)OT_PHILOX_M1 * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)p1;
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)p0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += OT_PHILOX_W0;
        k1 += OT_PHILOX_W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

// Deterministic Philox-4x32-10 Box-Muller L2-normalized projection directions.
// Shared identically by CPU, GPU, and HETERO.
__attribute__((visibility("hidden"))) void
bm_cpu_ot_sw_generate_theta_f32(uint32_t n_proj, uint32_t d, uint64_t seed,
                                uint32_t flags, float *theta_out)
{
    if (d == 1u && n_proj == 1u) {
        theta_out[0] = 1.0f;
        return;
    }
    for (uint32_t l = 0u; l < n_proj; l++) {
        float *row = theta_out + (size_t)l * d;
        double n2 = 0.0;
        uint32_t q = 0u;
        uint32_t blk = 0u;
        while (q < d) {
            uint32_t r[4];
            ot_philox4x32(blk, l, 0x53574F54u, 0u, seed, r);
            blk++;
            for (int pair = 0; pair < 2 && q < d; pair++) {
                uint32_t u0i = r[pair * 2 + 0];
                uint32_t u1i = r[pair * 2 + 1];
                double u1 = ((double)(u0i >> 9) + 0.5) * 0x1.0p-23;
                double u2 = ((double)(u1i >> 9) + 0.5) * 0x1.0p-23;
                double rad = sqrt(-2.0 * log(u1));
                double ang = OT_TWO_PI * u2;
                float z0 = (float)(rad * cos(ang));
                row[q++] = z0;
                n2 += (double)z0 * (double)z0;
                if (q < d) {
                    float z1 = (float)(rad * sin(ang));
                    row[q++] = z1;
                    n2 += (double)z1 * (double)z1;
                }
            }
        }
        if (n2 > 0.0) {
            const float inv = (float)(1.0 / sqrt(n2));
            for (uint32_t j = 0u; j < d; j++) {
                row[j] *= inv;
            }
        } else {
            row[0] = 1.0f;
        }
    }

    if ((flags & BM_OT_SW_ORTHOGONAL) != 0u && d > 1u) {
        for (uint32_t b0 = 0u; b0 < n_proj; b0 += d) {
            const uint32_t bcnt = n_proj - b0 < d ? (n_proj - b0) : d;
            for (uint32_t i = 0u; i < bcnt; i++) {
                float *vi = theta_out + (size_t)(b0 + i) * d;
                for (uint32_t prev = 0u; prev < i; prev++) {
                    const float *vp = theta_out + (size_t)(b0 + prev) * d;
                    double dot = 0.0;
                    for (uint32_t q = 0u; q < d; q++) {
                        dot += (double)vi[q] * (double)vp[q];
                    }
                    const float df = (float)dot;
                    for (uint32_t q = 0u; q < d; q++) {
                        vi[q] = fmaf(-df, vp[q], vi[q]);
                    }
                }
                double n2 = 0.0;
                for (uint32_t q = 0u; q < d; q++) {
                    n2 += (double)vi[q] * (double)vi[q];
                }
                if (n2 > 1e-12) {
                    const float inv = (float)(1.0 / sqrt(n2));
                    for (uint32_t q = 0u; q < d; q++) {
                        vi[q] *= inv;
                    }
                }
            }
        }
    }
}

static inline uint32_t ot_f32_to_ord(float f)
{
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    uint32_t mask = (0u - (bits >> 31)) | 0x80000000u;
    return bits ^ mask;
}

static inline float ot_ord_to_f32(uint32_t u)
{
    uint32_t mask = ((u >> 31) - 1u) | 0x80000000u;
    uint32_t bits = u ^ mask;
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

// Fast 3-pass 11-11-10 bit LSD radix sort for one L2-resident projection
// (keys only).
static void ot_radix_sort_keys_f32(float *vals, uint32_t *tmp_a,
                                   uint32_t *tmp_b, uint32_t n)
{
    if (n <= 1u) {
        return;
    }
    if (n <= 32u) {
        for (uint32_t i = 1u; i < n; i++) {
            float key = vals[i];
            uint32_t ok = ot_f32_to_ord(key);
            uint32_t j = i;
            while (j > 0u && ot_f32_to_ord(vals[j - 1u]) > ok) {
                vals[j] = vals[j - 1u];
                j--;
            }
            vals[j] = key;
        }
        return;
    }
    uint32_t h0[2048], h1[2048], h2[1024];
    memset(h0, 0, sizeof h0);
    memset(h1, 0, sizeof h1);
    memset(h2, 0, sizeof h2);

    for (uint32_t i = 0u; i < n; i++) {
        uint32_t u = ot_f32_to_ord(vals[i]);
        tmp_a[i] = u;
        h0[u & 0x7FFu]++;
        h1[(u >> 11) & 0x7FFu]++;
        h2[(u >> 22) & 0x3FFu]++;
    }

    uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
    for (uint32_t b = 0u; b < 2048u; b++) {
        uint32_t c0 = h0[b];
        h0[b] = s0;
        s0 += c0;
        uint32_t c1 = h1[b];
        h1[b] = s1;
        s1 += c1;
    }
    for (uint32_t b = 0u; b < 1024u; b++) {
        uint32_t c2 = h2[b];
        h2[b] = s2;
        s2 += c2;
    }

    for (uint32_t i = 0u; i < n; i++) {
        uint32_t u = tmp_a[i];
        tmp_b[h0[u & 0x7FFu]++] = u;
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t u = tmp_b[i];
        tmp_a[h1[(u >> 11) & 0x7FFu]++] = u;
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t u = tmp_a[i];
        vals[h2[(u >> 22) & 0x3FFu]++] = ot_ord_to_f32(u);
    }
}

// Fast 3-pass 11-11-10 bit LSD radix sort for key-value pairs (float key,
// float weight payload).
static void ot_radix_sort_kv_f32(float *keys, float *wts, uint32_t *ka,
                                 uint32_t *kb, float *wa, float *wb, uint32_t n)
{
    if (n <= 1u) {
        return;
    }
    uint32_t h0[2048], h1[2048], h2[1024];
    memset(h0, 0, sizeof h0);
    memset(h1, 0, sizeof h1);
    memset(h2, 0, sizeof h2);

    for (uint32_t i = 0u; i < n; i++) {
        uint32_t u = ot_f32_to_ord(keys[i]);
        ka[i] = u;
        wa[i] = wts[i];
        h0[u & 0x7FFu]++;
        h1[(u >> 11) & 0x7FFu]++;
        h2[(u >> 22) & 0x3FFu]++;
    }

    uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
    for (uint32_t b = 0u; b < 2048u; b++) {
        uint32_t c0 = h0[b];
        h0[b] = s0;
        s0 += c0;
        uint32_t c1 = h1[b];
        h1[b] = s1;
        s1 += c1;
    }
    for (uint32_t b = 0u; b < 1024u; b++) {
        uint32_t c2 = h2[b];
        h2[b] = s2;
        s2 += c2;
    }

    for (uint32_t i = 0u; i < n; i++) {
        uint32_t u = ka[i];
        uint32_t dst = h0[u & 0x7FFu]++;
        kb[dst] = u;
        wb[dst] = wa[i];
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t u = kb[i];
        uint32_t dst = h1[(u >> 11) & 0x7FFu]++;
        ka[dst] = u;
        wa[dst] = wb[i];
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t u = ka[i];
        uint32_t dst = h2[(u >> 22) & 0x3FFu]++;
        keys[dst] = ot_ord_to_f32(u);
        wts[dst] = wa[i];
    }
}

static double ot_1d_wp_uniform_eq(const float *u, const float *v, uint32_t n,
                                  uint32_t p)
{
    double acc = 0.0;
    uint32_t i = 0u;
    if (p == 2u) {
        for (; i + 4u <= n; i += 4u) {
            double d0 = (double)u[i + 0u] - (double)v[i + 0u];
            double d1 = (double)u[i + 1u] - (double)v[i + 1u];
            double d2 = (double)u[i + 2u] - (double)v[i + 2u];
            double d3 = (double)u[i + 3u] - (double)v[i + 3u];
            acc += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
        for (; i < n; i++) {
            double d = (double)u[i] - (double)v[i];
            acc += d * d;
        }
    } else {
        for (; i < n; i++) {
            acc += fabs((double)u[i] - (double)v[i]);
        }
    }
    return acc / (double)n;
}

static double ot_1d_wp_weighted_cdf(const float *u, const float *wa, uint32_t n,
                                    double sum_a, const float *v,
                                    const float *wb, uint32_t m, double sum_b,
                                    uint32_t p)
{
    const double inv_sa = (wa != NULL) ? (1.0 / sum_a) : (1.0 / (double)n);
    const double inv_sb = (wb != NULL) ? (1.0 / sum_b) : (1.0 / (double)m);
    uint32_t i = 0u, j = 0u;
    double t = 0.0;
    double ca = (n == 1u) ? 1.0 : ((wa != NULL ? (double)wa[0] : 1.0) * inv_sa);
    double cb = (m == 1u) ? 1.0 : ((wb != NULL ? (double)wb[0] : 1.0) * inv_sb);
    double acc = 0.0;

    while (i < n && j < m) {
        double t_next = ca < cb ? ca : cb;
        if (t_next > t) {
            double diff = fabs((double)u[i] - (double)v[j]);
            acc += (t_next - t) * (p == 2u ? (diff * diff) : diff);
            t = t_next;
        }
        if (ca <= cb) {
            i++;
            if (i < n) {
                ca = (i + 1u == n)
                         ? 1.0
                         : (ca + (wa != NULL ? (double)wa[i] : 1.0) * inv_sa);
            }
        } else {
            j++;
            if (j < m) {
                cb = (j + 1u == m)
                         ? 1.0
                         : (cb + (wb != NULL ? (double)wb[j] : 1.0) * inv_sb);
            }
        }
    }
    return acc;
}

typedef struct ot_sw_proj_job {
    const float *x;
    const float *y;
    const float *a;
    const float *b;
    const float *theta;
    double sum_a;
    double sum_b;
    float *proj_out;
    double *thr_sum;
    uint32_t n;
    uint32_t m;
    uint32_t d;
    uint32_t l_start;
    uint32_t l_count;
    uint32_t p;
    int weighted;
    float *thr_work;
    size_t thr_work_floats;
    _Atomic uint32_t next_l;
} ot_sw_proj_job;

// Fast NEON batched 4-row projection of X[n, d] onto theta_l[d]:
// computes u[i] = x_i . theta_l with 4-way dot unroll (streaming L1/L2!).
static void ot_project_1d_neon(const float *x, uint32_t n, uint32_t d,
                               const float *th, float *out)
{
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        const float *x0 = x + (size_t)(i + 0u) * d;
        const float *x1 = x + (size_t)(i + 1u) * d;
        const float *x2 = x + (size_t)(i + 2u) * d;
        const float *x3 = x + (size_t)(i + 3u) * d;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        uint32_t q = 0u;
        for (; q + 4u <= d; q += 4u) {
            float32x4_t tv = vld1q_f32(th + q);
            a0 = vfmaq_f32(a0, vld1q_f32(x0 + q), tv);
            a1 = vfmaq_f32(a1, vld1q_f32(x1 + q), tv);
            a2 = vfmaq_f32(a2, vld1q_f32(x2 + q), tv);
            a3 = vfmaq_f32(a3, vld1q_f32(x3 + q), tv);
        }
        float s0 = vaddvq_f32(a0);
        float s1 = vaddvq_f32(a1);
        float s2 = vaddvq_f32(a2);
        float s3 = vaddvq_f32(a3);
        for (; q < d; q++) {
            const float tv = th[q];
            s0 = fmaf(x0[q], tv, s0);
            s1 = fmaf(x1[q], tv, s1);
            s2 = fmaf(x2[q], tv, s2);
            s3 = fmaf(x3[q], tv, s3);
        }
        out[i + 0u] = s0;
        out[i + 1u] = s1;
        out[i + 2u] = s2;
        out[i + 3u] = s3;
    }
    for (; i < n; i++) {
        out[i] = ot_neon_dot_f32(x + (size_t)i * d, th, d);
    }
}

static void ot_sw_worker(void *vctx, uint32_t tid)
{
    ot_sw_proj_job *j = (ot_sw_proj_job *)vctx;
    const uint32_t n = j->n;
    const uint32_t m = j->m;
    const uint32_t d = j->d;
    const uint32_t max_nm = n > m ? n : m;
    float *wbuf = j->thr_work + (size_t)tid * j->thr_work_floats;
    float *u = wbuf;
    float *v = u + n;
    uint32_t *ka = (uint32_t *)(v + m);
    uint32_t *kb = ka + max_nm;
    float *wa_s = (float *)(kb + max_nm);
    float *wb_s = j->weighted ? (wa_s + n) : NULL;
    float *wa_t = j->weighted ? (wb_s + m) : NULL;
    float *wb_t = j->weighted ? (wa_t + max_nm) : NULL;

    double loc_sum = 0.0;
    for (;;) {
        const uint32_t idx =
            atomic_fetch_add_explicit(&j->next_l, 1u, memory_order_relaxed);
        if (idx >= j->l_count) {
            break;
        }
        const uint32_t l = j->l_start + idx;
        const float *th = j->theta + (size_t)l * d;
        ot_project_1d_neon(j->x, n, d, th, u);
        ot_project_1d_neon(j->y, m, d, th, v);

        double wp = 0.0;
        if (!j->weighted && n == m) {
            ot_radix_sort_keys_f32(u, ka, kb, n);
            ot_radix_sort_keys_f32(v, ka, kb, m);
            wp = ot_1d_wp_uniform_eq(u, v, n, j->p);
        } else if (!j->weighted) {
            ot_radix_sort_keys_f32(u, ka, kb, n);
            ot_radix_sort_keys_f32(v, ka, kb, m);
            wp = ot_1d_wp_weighted_cdf(u, NULL, n, (double)n, v, NULL, m,
                                       (double)m, j->p);
        } else {
            memcpy(wa_s, j->a, (size_t)n * sizeof(float));
            memcpy(wb_s, j->b, (size_t)m * sizeof(float));
            ot_radix_sort_kv_f32(u, wa_s, ka, kb, wa_t, wb_t, n);
            ot_radix_sort_kv_f32(v, wb_s, ka, kb, wa_t, wb_t, m);
            wp = ot_1d_wp_weighted_cdf(u, wa_s, n, j->sum_a, v, wb_s, m,
                                       j->sum_b, j->p);
        }
        if (j->proj_out != NULL) {
            j->proj_out[l] = (float)wp;
        }
        loc_sum += wp;
    }
    j->thr_sum[tid] = loc_sum;
}

// Dual-SME2 batched projection U[batch_l, n] = theta_batch[batch_l, d] * X^T.
// Reads X[n, d] ONCE per batch_l <= 32 projections, cutting DRAM traffic by
// up to 32x over per-projection dot loops.
typedef struct ot_sw_gemm_job {
    const float *th_pack; // [d, 32] packed (or [kc_step] chunks if d > OT_KC_MAX)
    const float *pts;     // [n, d]
    float *out;           // [batch_l, n]
    uint32_t batch_l;
    uint32_t n;
    uint32_t d;
    uint32_t kc_step;
    float *thr_work;
    size_t thr_work_floats;
    _Atomic uint32_t next_blk;
} ot_sw_gemm_job;

static void ot_sw_gemm_worker(void *vctx, uint32_t tid)
{
    ot_sw_gemm_job *j = (ot_sw_gemm_job *)vctx;
    const uint32_t blk_cols = 256u;
    const uint32_t nblks = (j->n + blk_cols - 1u) / blk_cols;
    const uint32_t d = j->d;
    const uint32_t kc_step = j->kc_step;
    float *bp = j->thr_work + (size_t)tid * j->thr_work_floats;

    for (;;) {
        const uint32_t blk = atomic_fetch_add_explicit(&j->next_blk, 1u,
                                                       memory_order_relaxed);
        if (blk >= nblks) {
            break;
        }
        const uint32_t c0 = blk * blk_cols;
        const uint32_t cc =
            j->n - c0 < blk_cols ? (j->n - c0) : blk_cols;
        const float *ps = j->pts + (size_t)c0 * d;
        for (uint32_t p0 = 0u; p0 < d; p0 += kc_step) {
            const uint32_t kc = d - p0 < kc_step ? (d - p0) : kc_step;
            for (uint32_t u = 0u; u < cc; u += OT_NR32) {
                const uint32_t uc = cc - u < OT_NR32 ? (cc - u) : OT_NR32;
                ot_pack_trans_blk_f32(ps + (size_t)u * d + p0, d, uc, kc,
                                      bp + (size_t)u * kc);
            }
            ot_sme_panel_f32(j->th_pack + (size_t)p0 * OT_MR32, bp,
                             j->out + c0, j->n, j->batch_l, cc, kc, p0 != 0u);
        }
    }
}

typedef struct ot_sw_sort_batch_job {
    float *u_batch;
    float *v_batch;
    const float *a;
    const float *b;
    double sum_a;
    double sum_b;
    float *proj_out;
    double *thr_sum;
    uint32_t n;
    uint32_t m;
    uint32_t l_base;
    uint32_t batch_l;
    uint32_t p;
    int weighted;
    float *thr_work;
    size_t thr_work_floats;
    _Atomic uint32_t next_l;
} ot_sw_sort_batch_job;

static void ot_sw_sort_batch_worker(void *vctx, uint32_t tid)
{
    ot_sw_sort_batch_job *j = (ot_sw_sort_batch_job *)vctx;
    const uint32_t n = j->n;
    const uint32_t m = j->m;
    const uint32_t max_nm = n > m ? n : m;
    float *wbuf = j->thr_work + (size_t)tid * j->thr_work_floats;
    uint32_t *ka = (uint32_t *)wbuf;
    uint32_t *kb = ka + max_nm;
    float *wa_s = (float *)(kb + max_nm);
    float *wb_s = j->weighted ? (wa_s + n) : NULL;
    float *wa_t = j->weighted ? (wb_s + m) : NULL;
    float *wb_t = j->weighted ? (wa_t + max_nm) : NULL;

    double loc_sum = 0.0;
    for (;;) {
        const uint32_t idx =
            atomic_fetch_add_explicit(&j->next_l, 1u, memory_order_relaxed);
        if (idx >= j->batch_l) {
            break;
        }
        float *u = j->u_batch + (size_t)idx * n;
        float *v = j->v_batch + (size_t)idx * m;
        double wp = 0.0;
        if (!j->weighted && n == m) {
            ot_radix_sort_keys_f32(u, ka, kb, n);
            ot_radix_sort_keys_f32(v, ka, kb, m);
            wp = ot_1d_wp_uniform_eq(u, v, n, j->p);
        } else if (!j->weighted) {
            ot_radix_sort_keys_f32(u, ka, kb, n);
            ot_radix_sort_keys_f32(v, ka, kb, m);
            wp = ot_1d_wp_weighted_cdf(u, NULL, n, (double)n, v, NULL, m,
                                       (double)m, j->p);
        } else {
            memcpy(wa_s, j->a, (size_t)n * sizeof(float));
            memcpy(wb_s, j->b, (size_t)m * sizeof(float));
            ot_radix_sort_kv_f32(u, wa_s, ka, kb, wa_t, wb_t, n);
            ot_radix_sort_kv_f32(v, wb_s, ka, kb, wa_t, wb_t, m);
            wp = ot_1d_wp_weighted_cdf(u, wa_s, n, j->sum_a, v, wb_s, m,
                                       j->sum_b, j->p);
        }
        if (j->proj_out != NULL) {
            j->proj_out[j->l_base + idx] = (float)wp;
        }
        loc_sum += wp;
    }
    j->thr_sum[tid] = loc_sum;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_ot_sw_slice_f32(
    uint32_t n, uint32_t m, uint32_t d, uint32_t l_start, uint32_t l_count,
    const float *x, const float *y, const float *a, const float *b,
    double sum_a, double sum_b, const float *theta, float *proj_out, uint32_t p,
    double *wp_sum_out, uint32_t threads)
{
    if (l_count == 0u) {
        if (wp_sum_out) *wp_sum_out = 0.0;
        return BM_OK;
    }
    const int weighted = (a != NULL && b != NULL);
    const uint32_t max_nm = n > m ? n : m;

    // Batched Dual-SME2 projection + 10-core L2-hot radix sort for large clouds.
    if (bm_sme_present() && l_count >= 4u && d >= 8u &&
        (uint64_t)((uint64_t)n + m) * d >= 65536ull &&
        max_nm <= (4u << 20)) {
        uint32_t batch_cap = (uint32_t)(((size_t)16u << 20) /
                                        ((size_t)max_nm * sizeof(float)));
        if (batch_cap > OT_MR32) batch_cap = OT_MR32;
        if (batch_cap < 4u) batch_cap = 4u;
        if (batch_cap > l_count) batch_cap = l_count;

        const uint32_t kc_step = d < OT_KC_MAX ? d : OT_KC_MAX;
        const uint32_t nt_sort = ot_neon_threads(threads);
        const uint32_t nt_gemm = ot_sme_span_threads(threads);
        const size_t gemm_thr_floats = (size_t)256u * kc_step + 32u;
        size_t sort_thr_floats = (size_t)2u * max_nm + 16u;
        if (weighted) {
            sort_thr_floats += (size_t)n + (size_t)m + (size_t)2u * max_nm;
        }
        const size_t uv_floats =
            (size_t)batch_cap * ((size_t)n + (size_t)m) + 64u;
        const size_t th_floats = (size_t)d * OT_MR32 + 32u;
        const size_t work_floats =
            ((size_t)nt_gemm * gemm_thr_floats >
             (size_t)nt_sort * sort_thr_floats)
                ? ((size_t)nt_gemm * gemm_thr_floats)
                : ((size_t)nt_sort * sort_thr_floats);
        size_t total_floats = 0u, need_bytes = 0u;
        if (!ot_add_sz_ovf(uv_floats, th_floats, &total_floats) &&
            !ot_add_sz_ovf(total_floats, work_floats, &total_floats) &&
            !ot_mul_sz_ovf(total_floats, sizeof(float), &need_bytes)) {
            size_t sc_bytes = 0u;
            float *sc = (float *)ot_scratch_acquire(need_bytes, &sc_bytes);
            if (sc != NULL) {
                float *u_batch = sc;
                float *v_batch = u_batch + (size_t)batch_cap * n;
                float *th_pack = (float *)ot_align_up(
                    (uintptr_t)(v_batch + (size_t)batch_cap * m), 64u);
                float *work = (float *)ot_align_up(
                    (uintptr_t)(th_pack + (size_t)d * OT_MR32), 64u);

                double total_sum = 0.0;
                for (uint32_t l0 = 0u; l0 < l_count; l0 += batch_cap) {
                    const uint32_t bl = l_count - l0 < batch_cap
                                            ? (l_count - l0)
                                            : batch_cap;
                    for (uint32_t p0 = 0u; p0 < d; p0 += kc_step) {
                        const uint32_t kc =
                            d - p0 < kc_step ? (d - p0) : kc_step;
                        ot_pack_trans_blk_f32(
                            theta + (size_t)(l_start + l0) * d + p0, d, bl, kc,
                            th_pack + (size_t)p0 * OT_MR32);
                    }

                    uint32_t nbx = (n + 255u) / 256u;
                    uint32_t gntx = nt_gemm < nbx ? nt_gemm : nbx;
                    if (gntx < 1u) gntx = 1u;
                    ot_sw_gemm_job gx = {.th_pack = th_pack,
                                         .pts = x,
                                         .out = u_batch,
                                         .batch_l = bl,
                                         .n = n,
                                         .d = d,
                                         .kc_step = kc_step,
                                         .thr_work = work,
                                         .thr_work_floats = gemm_thr_floats,
                                         .next_blk = 0u};
                    if (gntx == 1u) {
                        ot_sw_gemm_worker(&gx, 0u);
                    } else {
                        bm_sme_pool_run(ot_sw_gemm_worker, &gx, gntx);
                    }

                    uint32_t nby = (m + 255u) / 256u;
                    uint32_t gnty = nt_gemm < nby ? nt_gemm : nby;
                    if (gnty < 1u) gnty = 1u;
                    ot_sw_gemm_job gy = {.th_pack = th_pack,
                                         .pts = y,
                                         .out = v_batch,
                                         .batch_l = bl,
                                         .n = m,
                                         .d = d,
                                         .kc_step = kc_step,
                                         .thr_work = work,
                                         .thr_work_floats = gemm_thr_floats,
                                         .next_blk = 0u};
                    if (gnty == 1u) {
                        ot_sw_gemm_worker(&gy, 0u);
                    } else {
                        bm_sme_pool_run(ot_sw_gemm_worker, &gy, gnty);
                    }

                    uint32_t snt = nt_sort < bl ? nt_sort : bl;
                    if (snt < 1u) snt = 1u;
                    double thr_sum[BM_OT_MAX_THREADS];
                    for (uint32_t i = 0u; i < snt; i++) thr_sum[i] = 0.0;
                    ot_sw_sort_batch_job sj = {.u_batch = u_batch,
                                               .v_batch = v_batch,
                                               .a = a,
                                               .b = b,
                                               .sum_a = sum_a,
                                               .sum_b = sum_b,
                                               .proj_out = proj_out,
                                               .thr_sum = thr_sum,
                                               .n = n,
                                               .m = m,
                                               .l_base = l_start + l0,
                                               .batch_l = bl,
                                               .p = p,
                                               .weighted = weighted,
                                               .thr_work = work,
                                               .thr_work_floats = sort_thr_floats,
                                               .next_l = 0u};
                    if (snt == 1u) {
                        ot_sw_sort_batch_worker(&sj, 0u);
                    } else {
                        bm_sme_pool_run(ot_sw_sort_batch_worker, &sj, snt);
                    }
                    for (uint32_t i = 0u; i < snt; i++) {
                        total_sum += thr_sum[i];
                    }
                }
                if (wp_sum_out) *wp_sum_out = total_sum;
                ot_scratch_release(sc, sc_bytes);
                return BM_OK;
            }
        }
    }

    uint32_t nt = ot_neon_threads(threads);
    if (nt > l_count) nt = l_count;
    if ((uint64_t)l_count * ((uint64_t)n + m) < 8192ull) nt = 1u;
    if (nt < 1u) nt = 1u;

    size_t thr_work_floats = (size_t)n + (size_t)m + (size_t)2u * max_nm + 16u;
    if (weighted) {
        thr_work_floats += (size_t)n + (size_t)m + (size_t)2u * max_nm;
    }
    size_t need_bytes = 0u;
    if (ot_mul_sz_ovf((size_t)nt, thr_work_floats, &need_bytes) ||
        ot_mul_sz_ovf(need_bytes, sizeof(float), &need_bytes)) {
        return BM_ERR_RANGE;
    }
    size_t sc_bytes = 0u;
    float *thr_work = (float *)ot_scratch_acquire(need_bytes, &sc_bytes);
    if (thr_work == NULL) {
        return BM_ERR_MEMORY;
    }

    double thr_sum[BM_OT_MAX_THREADS];
    for (uint32_t i = 0u; i < nt; i++) thr_sum[i] = 0.0;
    ot_sw_proj_job job = {.x = x,
                          .y = y,
                          .a = a,
                          .b = b,
                          .theta = theta,
                          .sum_a = sum_a,
                          .sum_b = sum_b,
                          .proj_out = proj_out,
                          .thr_sum = thr_sum,
                          .n = n,
                          .m = m,
                          .d = d,
                          .l_start = l_start,
                          .l_count = l_count,
                          .p = p,
                          .weighted = weighted,
                          .thr_work = thr_work,
                          .thr_work_floats = thr_work_floats,
                          .next_l = 0u};
    if (nt == 1u) {
        ot_sw_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ot_sw_worker, &job, nt);
    }

    double sum = 0.0;
    for (uint32_t i = 0u; i < nt; i++) sum += thr_sum[i];
    if (wp_sum_out) *wp_sum_out = sum;
    ot_scratch_release(thr_work, sc_bytes);
    return BM_OK;
}

bm_status bm_cpu_ot_sliced_wasserstein_f32(
    uint32_t n, uint32_t m, uint32_t d, uint32_t n_proj, const float *x,
    const float *y, const float *a, const float *b, const float *theta,
    float *proj_out, double *dist_out, const bm_ot_sw_params *params,
    bm_ot_sw_info *info)
{
    bm_status st = bm_ot_sw_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n == 0u || m == 0u || d == 0u || n_proj == 0u || x == NULL ||
        y == NULL) {
        return BM_ERR_ARG;
    }
    if ((a == NULL) != (b == NULL)) {
        return BM_ERR_ARG;
    }
    size_t x_el = 0u, y_el = 0u, t_el = 0u;
    size_t x_bytes = 0u, y_bytes = 0u, t_bytes = 0u;
    if (ot_mul_sz_ovf(n, d, &x_el) || ot_mul_sz_ovf(m, d, &y_el) ||
        ot_mul_sz_ovf(n_proj, d, &t_el) ||
        ot_mul_sz_ovf(x_el, sizeof(float), &x_bytes) ||
        ot_mul_sz_ovf(y_el, sizeof(float), &y_bytes) ||
        ot_mul_sz_ovf(t_el, sizeof(float), &t_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t p_bytes = (size_t)n_proj * sizeof(float);
    if (proj_out != NULL) {
        if (ot_ranges_overlap(proj_out, p_bytes, x, x_bytes) ||
            ot_ranges_overlap(proj_out, p_bytes, y, y_bytes) ||
            (a != NULL &&
             ot_ranges_overlap(proj_out, p_bytes, a, (size_t)n * 4u)) ||
            (b != NULL &&
             ot_ranges_overlap(proj_out, p_bytes, b, (size_t)m * 4u)) ||
            (theta != NULL &&
             ot_ranges_overlap(proj_out, p_bytes, theta, t_bytes))) {
            return BM_ERR_ARG;
        }
    }

    double sum_a = (double)n, sum_b = (double)m;
    if (a != NULL) {
        st = ot_validate_weights(a, n, 0, NULL, &sum_a);
        if (st == BM_OK) {
            st = ot_validate_weights(b, m, 0, NULL, &sum_b);
        }
        if (st != BM_OK) {
            return st;
        }
    }

    const uint32_t p = (params != NULL && params->p != 0u) ? params->p : 2u;
    const uint64_t seed =
        (params != NULL && params->seed != 0ull) ? params->seed : 0x57533131ull;
    const uint32_t flags = (params != NULL) ? params->flags : 0u;
    const uint32_t threads = (params != NULL) ? params->threads : 0u;

    size_t th_sc_bytes = 0u;
    float *th_gen = NULL;
    const float *th_use = theta;
    if (th_use == NULL) {
        th_gen = (float *)ot_scratch_acquire(t_bytes, &th_sc_bytes);
        if (th_gen == NULL) {
            return BM_ERR_MEMORY;
        }
        bm_cpu_ot_sw_generate_theta_f32(n_proj, d, seed, flags, th_gen);
        th_use = th_gen;
    }

    double wp_sum = 0.0;
    st = bm_cpu_ot_sw_slice_f32(n, m, d, 0u, n_proj, x, y, a, b, sum_a, sum_b,
                                th_use, proj_out, p, &wp_sum, threads);
    if (th_gen != NULL) {
        ot_scratch_release(th_gen, th_sc_bytes);
    }
    if (st != BM_OK) {
        return st;
    }

    const double mean_wp = wp_sum / (double)n_proj;
    const double dist = (p == 2u) ? sqrt(mean_wp > 0.0 ? mean_wp : 0.0) : mean_wp;
    if (dist_out != NULL) {
        *dist_out = dist;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->distance = dist;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 5. Parallel Bertsekas Epsilon-Scaling Auction LSAP CPU Engine (10-Core NEON)
// ---------------------------------------------------------------------------

// Finds best (v1, j1) and second-best v2 of (row[j] + price[j]) using NEON.
static inline void ot_auction_row_best2_neon(const float *row,
                                             const float *price, uint32_t n,
                                             float *v1_out, uint32_t *j1_out,
                                             float *v2_out)
{
    float v1 = INFINITY;
    float v2 = INFINITY;
    uint32_t j1 = 0u;

    uint32_t j = 0u;
    if (n >= 16u) {
        float32x4_t vmin = vdupq_n_f32(INFINITY);
        uint32x4_t jmin = vdupq_n_u32(0u);
        const uint32_t init_idx[4] = {0u, 1u, 2u, 3u};
        uint32x4_t jcur = vld1q_u32(init_idx);
        const uint32x4_t v4 = vdupq_n_u32(4u);

        // Pass over row: track element-wise best and 2nd best in NEON vectors.
        float32x4_t v2min = vdupq_n_f32(INFINITY);
        for (; j + 4u <= n; j += 4u) {
            float32x4_t val = vaddq_f32(vld1q_f32(row + j), vld1q_f32(price + j));
            uint32x4_t lt1 = vcltq_f32(val, vmin);
            // If val < vmin: v2min = vmin; vmin = val; jmin = jcur
            // Else if val < v2min: v2min = val
            float32x4_t new_v2 = vbslq_f32(lt1, vmin, vminq_f32(v2min, val));
            vmin = vbslq_f32(lt1, val, vmin);
            jmin = vbslq_u32(lt1, jcur, jmin);
            v2min = new_v2;
            jcur = vaddq_u32(jcur, v4);
        }
        float b1[4], b2[4];
        uint32_t bj[4];
        vst1q_f32(b1, vmin);
        vst1q_f32(b2, v2min);
        vst1q_u32(bj, jmin);
        for (int el = 0; el < 4; el++) {
            float a = b1[el];
            uint32_t ja = bj[el];
            if (a < v1 || (a == v1 && ja < j1)) {
                v2 = v1;
                v1 = a;
                j1 = ja;
            } else if (a < v2) {
                v2 = a;
            }
            if (b2[el] < v2) {
                v2 = b2[el];
            }
        }
    }
    for (; j < n; j++) {
        float val = row[j] + price[j];
        if (val < v1 || (val == v1 && j < j1)) {
            v2 = v1;
            v1 = val;
            j1 = j;
        } else if (val < v2) {
            v2 = val;
        }
    }
    *v1_out = v1;
    *j1_out = j1;
    *v2_out = v2;
}

typedef struct ot_auction_bid_job {
    const float *c_red;
    const float *price;
    const uint32_t *active;
    uint32_t *row_target;
    float *row_bid;
    uint32_t n;
    uint32_t active_cnt;
    float eps;
    uint32_t parts;
} ot_auction_bid_job;

static void ot_auction_bid_worker(void *vctx, uint32_t tid)
{
    const ot_auction_bid_job *j = (const ot_auction_bid_job *)vctx;
    const uint32_t k0 = (uint32_t)(((uint64_t)tid * j->active_cnt) / j->parts);
    const uint32_t k1 =
        (uint32_t)(((uint64_t)(tid + 1u) * j->active_cnt) / j->parts);
    const uint32_t n = j->n;
    const float eps = j->eps;
    for (uint32_t idx = k0; idx < k1; idx++) {
        const uint32_t i = j->active[idx];
        float v1, v2;
        uint32_t j1;
        ot_auction_row_best2_neon(j->c_red + (size_t)i * n, j->price, n, &v1,
                                  &j1, &v2);
        float p_old = j->price[j1];
        float next_p = p_old + (v2 - v1) + eps;
        if (!isfinite(next_p)) next_p = FLT_MAX;
        if (!(next_p > p_old)) {
            uint32_t bits;
            memcpy(&bits, &p_old, sizeof bits);
            if (bits < 0x7F7FFFFFu) bits += 1u;
            memcpy(&next_p, &bits, sizeof next_p);
        }
        j->row_target[idx] = j1;
        j->row_bid[idx] = next_p;
    }
}

bm_status bm_cpu_ot_auction_f32(uint32_t n, const float *c,
                                uint32_t *assign_out,
                                const bm_ot_auction_params *params,
                                bm_ot_auction_info *info)
{
    bm_status st = bm_ot_auction_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n == 0u || c == NULL || assign_out == NULL) {
        return BM_ERR_ARG;
    }
    size_t nn = 0u, c_bytes = 0u;
    if (ot_mul_sz_ovf(n, n, &nn) ||
        ot_mul_sz_ovf(nn, sizeof(float), &c_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t a_bytes = (size_t)n * sizeof(uint32_t);
    if (ot_ranges_overlap(assign_out, a_bytes, c, c_bytes)) {
        return BM_ERR_ARG;
    }
    if (n == 1u) {
        if (!isfinite(c[0])) {
            return BM_ERR_NONFINITE;
        }
        assign_out[0] = 0u;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->iters = 1u;
            info->eps_stages = 1u;
            info->converged = 1;
            info->total_cost = (double)c[0];
            info->final_eps = 0.0;
        }
        return BM_OK;
    }

    // Allocate reduced cost matrix C'[n, n] + auction arrays.
    const size_t aux_bytes = (size_t)n * 8u * sizeof(uint32_t) + 128u;
    size_t total_bytes = 0u;
    if (ot_add_sz_ovf(c_bytes, aux_bytes, &total_bytes)) {
        return BM_ERR_RANGE;
    }
    size_t sc_bytes = 0u;
    uint8_t *sc = (uint8_t *)ot_scratch_acquire(total_bytes, &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }

    float *c_red = (float *)sc;
    float *price = (float *)ot_align_up((uintptr_t)(sc + c_bytes), 64u);
    float *row_bid = price + n;
    float *col_best_bid = row_bid + n;
    uint32_t *col_owner = (uint32_t *)(col_best_bid + n);
    uint32_t *col_best_row = col_owner + n;
    uint32_t *active = col_best_row + n;
    uint32_t *next_active = active + n;
    uint32_t *row_target = next_active + n;

    // Row-min + col-min invariant preprocessing: C'[i, j] = C[i, j] - r_i - q_j >= 0.
    // Preserves every bijection's cost difference identically while placing
    // near-optimal entries right at 0.0 for full float32 mantissa precision!
    double c_max_red = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        col_best_bid[j] = INFINITY; // reuse temporarily for col_min
    }
    for (uint32_t i = 0u; i < n; i++) {
        const float *sr = c + (size_t)i * n;
        float rmin = INFINITY;
        for (uint32_t j = 0u; j < n; j++) {
            float v = sr[j];
            if (!isfinite(v)) {
                ot_scratch_release(sc, sc_bytes);
                return BM_ERR_NONFINITE;
            }
            if (v < rmin) rmin = v;
        }
        float *dr = c_red + (size_t)i * n;
        for (uint32_t j = 0u; j < n; j++) {
            float v = sr[j] - rmin;
            if (v < 0.0f) v = 0.0f;
            dr[j] = v;
            if (v < col_best_bid[j]) col_best_bid[j] = v;
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        float *dr = c_red + (size_t)i * n;
        for (uint32_t j = 0u; j < n; j++) {
            float v = dr[j] - col_best_bid[j];
            if (v < 0.0f) v = 0.0f;
            dr[j] = v;
            if ((double)v > c_max_red) c_max_red = (double)v;
        }
    }

    if (c_max_red == 0.0) {
        double tot = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            assign_out[i] = i;
            tot += (double)c[(size_t)i * n + i];
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->iters = 1u;
            info->eps_stages = 1u;
            info->converged = 1;
            info->total_cost = tot;
            info->final_eps = 0.0;
        }
        ot_scratch_release(sc, sc_bytes);
        return BM_OK;
    }

    const float eps_factor =
        (params != NULL && params->eps_factor > 1.0f) ? params->eps_factor
                                                      : 6.0f;
    const uint32_t max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : 20000u;
    const uint32_t threads = (params != NULL) ? params->threads : 0u;

    // Auto epsilon schedule based on reduced-cost 2nd-min scale:
    // keeps eps_final small enough for <= 1e-4 relative accuracy on U(0,1)
    // and exact on integer-scaled costs.
    double sum_gap = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        const float *dr = c_red + (size_t)i * n;
        float m1 = INFINITY, m2 = INFINITY;
        for (uint32_t j = 0u; j < n; j++) {
            float v = dr[j];
            if (v < m1) {
                m2 = m1;
                m1 = v;
            } else if (v < m2) {
                m2 = v;
            }
        }
        if (isfinite(m2)) sum_gap += (double)(m2 - m1);
    }
    const double mean_gap = sum_gap / (double)n;
    float eps_init =
        (params != NULL && params->eps_init > 0.0f)
            ? params->eps_init
            : (float)(mean_gap > 0.0 ? (mean_gap * 2.0) : (c_max_red * 0.1));
    if (eps_init < (float)(c_max_red * 1e-6)) {
        eps_init = (float)(c_max_red * 0.05);
    }
    float eps_final = (params != NULL && params->eps_final > 0.0f)
                          ? params->eps_final
                          : (float)((mean_gap > 0.0 ? mean_gap : c_max_red) /
                                    ((double)n * 20.0));
    const float eps_floor = (float)(c_max_red * 1e-7);
    if (eps_final < eps_floor &&
        (params == NULL || params->eps_final == 0.0f)) {
        eps_final = eps_floor;
    }
    if (eps_final > eps_init) {
        eps_init = eps_final;
    }

    memset(price, 0, (size_t)n * sizeof(float));
    uint32_t total_iters = 0u;
    uint32_t stages = 0u;
    float eps = eps_init;
    int converged = 0;
    const uint32_t max_nt = ot_neon_threads(threads);

    for (;;) {
        stages++;
        // Re-center prices so min(price) == 0.0f (prevents float32 drift).
        float pmin = price[0];
        for (uint32_t j = 1u; j < n; j++) {
            if (price[j] < pmin) pmin = price[j];
        }
        if (pmin > 0.0f) {
            for (uint32_t j = 0u; j < n; j++) {
                price[j] -= pmin;
                if (price[j] < 0.0f) price[j] = 0.0f;
            }
        }
        for (uint32_t i = 0u; i < n; i++) {
            assign_out[i] = OT_AUCTION_UNASSIGNED;
            col_owner[i] = OT_AUCTION_UNASSIGNED;
            active[i] = i;
        }
        uint32_t active_cnt = n;
        for (uint32_t j = 0u; j < n; j++) {
            col_best_row[j] = OT_AUCTION_UNASSIGNED;
            col_best_bid[j] = -1.0f;
        }

        while (active_cnt > 0u && total_iters < max_iters) {
            total_iters++;
            if (active_cnt <= 24u || max_nt == 1u ||
                (uint64_t)active_cnt * n < 32768ull) {
                // Fast Gauss-Seidel step when few rows remain unassigned!
                uint32_t next_cnt = 0u;
                for (uint32_t idx = 0u; idx < active_cnt; idx++) {
                    const uint32_t i = active[idx];
                    float v1, v2;
                    uint32_t j1;
                    ot_auction_row_best2_neon(c_red + (size_t)i * n, price, n,
                                              &v1, &j1, &v2);
                    float p_old = price[j1];
                    float next_p = p_old + (v2 - v1) + eps;
                    if (!isfinite(next_p)) next_p = FLT_MAX;
                    if (!(next_p > p_old)) {
                        uint32_t bits;
                        memcpy(&bits, &p_old, sizeof bits);
                        if (bits < 0x7F7FFFFFu) bits += 1u;
                        memcpy(&next_p, &bits, sizeof next_p);
                    }
                    price[j1] = next_p;
                    uint32_t prev = col_owner[j1];
                    if (prev != OT_AUCTION_UNASSIGNED) {
                        assign_out[prev] = OT_AUCTION_UNASSIGNED;
                        next_active[next_cnt++] = prev;
                    }
                    col_owner[j1] = i;
                    assign_out[i] = j1;
                }
                uint32_t *sw = active;
                active = next_active;
                next_active = sw;
                active_cnt = next_cnt;
            } else {
                // Parallel 10-core Jacobi bid phase + deterministic commit.
                uint32_t nt = max_nt;
                if (nt > active_cnt) nt = active_cnt;
                ot_auction_bid_job bjob = {.c_red = c_red,
                                           .price = price,
                                           .active = active,
                                           .row_target = row_target,
                                           .row_bid = row_bid,
                                           .n = n,
                                           .active_cnt = active_cnt,
                                           .eps = eps,
                                           .parts = nt};
                bm_sme_pool_run(ot_auction_bid_worker, &bjob, nt);

                for (uint32_t idx = 0u; idx < active_cnt; idx++) {
                    const uint32_t i = active[idx];
                    const uint32_t j1 = row_target[idx];
                    const float bid = row_bid[idx];
                    if (bid > col_best_bid[j1] ||
                        (bid == col_best_bid[j1] && i < col_best_row[j1])) {
                        col_best_bid[j1] = bid;
                        col_best_row[j1] = i;
                    }
                }
                uint32_t next_cnt = 0u;
                for (uint32_t idx = 0u; idx < active_cnt; idx++) {
                    const uint32_t i = active[idx];
                    const uint32_t j1 = row_target[idx];
                    if (col_best_row[j1] == i) {
                        price[j1] = col_best_bid[j1];
                        uint32_t prev = col_owner[j1];
                        if (prev != OT_AUCTION_UNASSIGNED) {
                            assign_out[prev] = OT_AUCTION_UNASSIGNED;
                            next_active[next_cnt++] = prev;
                        }
                        col_owner[j1] = i;
                        assign_out[i] = j1;
                        col_best_row[j1] = OT_AUCTION_UNASSIGNED;
                        col_best_bid[j1] = -1.0f;
                    } else {
                        next_active[next_cnt++] = i;
                    }
                }
                uint32_t *sw = active;
                active = next_active;
                next_active = sw;
                active_cnt = next_cnt;
            }
        }

        if (active_cnt > 0u) {
            // Reached max_iters mid-stage: greedily complete bijection over
            // remaining unassigned columns so output is ALWAYS a valid bijection.
            uint32_t free_c = 0u;
            for (uint32_t j = 0u; j < n; j++) {
                if (col_owner[j] == OT_AUCTION_UNASSIGNED) {
                    next_active[free_c++] = j;
                }
            }
            for (uint32_t idx = 0u; idx < active_cnt; idx++) {
                assign_out[active[idx]] = next_active[idx];
            }
            converged = 0;
            break;
        }

        if (eps <= eps_final * 1.0001f) {
            converged = 1;
            break;
        }
        float next_eps = eps / eps_factor;
        if (next_eps < eps_final) next_eps = eps_final;
        eps = next_eps;
    }

    if (info != NULL) {
        double tot = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            tot += (double)c[(size_t)i * n + assign_out[i]];
        }
        memset(info, 0, sizeof *info);
        info->iters = total_iters;
        info->eps_stages = stages;
        info->converged = converged;
        info->total_cost = tot;
        info->final_eps = (double)eps;
    }

    ot_scratch_release(sc, sc_bytes);
    return BM_OK;
}
