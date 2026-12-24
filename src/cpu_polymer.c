// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/polymer.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Computational Polymer Physics engine.
// Zero SVE outside streaming mode; zero Apple compute frameworks.

#define BM_POLYMER_HIDDEN __attribute__((visibility("hidden")))
#define PL_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define PL_ST_NONFINITE 1u
#define PL_ST_RANGE 2u
#define PL_ST_MEMORY 4u
#define PL_PI 3.14159265358979323846264338327950288
#define PL_TWO_PI 6.28318530717958647692528676655900577
#define PL_WCA_RC_MUL 1.1224620483093729814335330496792 // 2^(1/6)

// ---------------------------------------------------------------------------
// Performance-Core Detection, Pool Wrapper & Per-Thread TLS Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_pl_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_pl_pcores = 1u;

static void detect_pl_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_POLYMER_MAX_THREADS) cores = BM_POLYMER_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_pl_pcores = cores;
}

BM_POLYMER_HIDDEN uint32_t bm_polymer_pcores(void)
{
    pthread_once(&g_pl_pcores_once, detect_pl_pcores);
    return g_pl_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_polymer_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

typedef struct pl_pool_wrap {
    void (*fn)(void *, uint32_t, uint32_t);
    void *ctx;
    uint32_t parts;
} pl_pool_wrap;

static void pl_pool_tramp(void *raw, uint32_t idx)
{
    pl_pool_wrap *w = (pl_pool_wrap *)raw;
    w->fn(w->ctx, idx, w->parts);
}

static void pl_pool_run(void (*fn)(void *, uint32_t, uint32_t), void *ctx,
                        uint32_t parts)
{
    if (parts <= 1u) {
        fn(ctx, 0u, 1u);
        return;
    }
    pl_pool_wrap w = {fn, ctx, parts};
    bm_sme_pool_run(pl_pool_tramp, &w, parts);
}

#define PL_TLS_SLOTS 16u

typedef struct pl_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} pl_tls_slot;

typedef struct pl_tls_pool {
    pl_tls_slot slots[PL_TLS_SLOTS];
} pl_tls_pool;

static pthread_once_t g_pl_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_pl_tls_key;

static void pl_tls_destroy(void *p)
{
    pl_tls_pool *tp = (pl_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < PL_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void pl_tls_key_init(void)
{
    pthread_key_create(&g_pl_tls_key, pl_tls_destroy);
}

static void *pl_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_pl_tls_once, pl_tls_key_init);
        pl_tls_pool *tp = (pl_tls_pool *)pthread_getspecific(g_pl_tls_key);
        if (tp == NULL) {
            tp = (pl_tls_pool *)calloc(1u, sizeof(pl_tls_pool));
            if (tp != NULL) pthread_setspecific(g_pl_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < PL_TLS_SLOTS; i++) {
                if (!tp->slots[i].in_use) {
                    if (tp->slots[i].cap < bytes) {
                        void *np = realloc(tp->slots[i].ptr, bytes);
                        if (np == NULL) return NULL;
                        tp->slots[i].ptr = np;
                        tp->slots[i].cap = bytes;
                    }
                    tp->slots[i].in_use = 1;
                    *slot_out = (int)i;
                    return tp->slots[i].ptr;
                }
            }
        }
    }
    return malloc(bytes);
}

static void pl_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < PL_TLS_SLOTS) {
        pl_tls_pool *tp = (pl_tls_pool *)pthread_getspecific(g_pl_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Overlap, Subnormal/Overflow Guards, Scaled SSQ & IEEE-Safe NEON Math
// ---------------------------------------------------------------------------

typedef struct pl_ptr_range {
    const void *ptr;
    size_t len;
} pl_ptr_range;

static inline int ptr_ranges_overlap(pl_ptr_range a, pl_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const pl_ptr_range *outs, size_t n_outs,
                              const pl_ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptr_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptr_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline bm_status flags_to_status(uint32_t fl)
{
    if ((fl & PL_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((fl & PL_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & PL_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline int is_pow2_u32(uint32_t x)
{
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline int check_pos_f32(float v)
{
    if (!isfinite(v) || !(v >= FLT_MIN)) return 0;
    float inv = 1.0f / v;
    return isfinite(inv) && inv >= FLT_MIN;
}

static inline int check_prod_pos_f32(float a, float b)
{
    if (!isfinite(a) || !isfinite(b)) return 0;
    float p = a * b;
    if (!isfinite(p) || !(p >= FLT_MIN)) return 0;
    float inv = 1.0f / p;
    return isfinite(inv) && inv >= FLT_MIN;
}

static inline int scan_finite_f32(const float *a, size_t n)
{
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        float32x4_t v = vld1q_f32(a + i);
        float32x4_t d = vsubq_f32(v, v);
        uint32x4_t ok = vceqq_f32(d, vdupq_n_f32(0.0f));
        if (vminvq_u32(ok) == 0u) return 0;
    }
    for (; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static inline void ssq_add_d(double *sc, double *ss, double x)
{
    double ax = fabs(x);
    if (ax == 0.0) return;
    if (!isfinite(ax)) {
        *sc = ax;
        *ss = 1.0;
        return;
    }
    if (!isfinite(*sc)) return;
    if (*sc == 0.0) {
        *sc = ax;
        *ss = 1.0;
    } else if (ax <= *sc) {
        double r = ax / *sc;
        *ss += r * r;
    } else {
        double r = *sc / ax;
        *ss = 1.0 + (*ss) * (r * r);
        *sc = ax;
    }
}

static inline void ssq_merge_d(double *sc, double *ss, double b_sc, double b_ss)
{
    if (b_sc == 0.0) return;
    if (!isfinite(b_sc) || !isfinite(b_ss)) {
        *sc = INFINITY;
        *ss = 1.0;
        return;
    }
    if (!isfinite(*sc)) return;
    if (*sc == 0.0) {
        *sc = b_sc;
        *ss = b_ss;
    } else if (b_sc <= *sc) {
        double r = b_sc / *sc;
        *ss += b_ss * (r * r);
    } else {
        double r = *sc / b_sc;
        *ss = b_ss + (*ss) * (r * r);
        *sc = b_sc;
    }
}

// IEEE-754 special-value-preserving 4-wide NEON expf (accuracy < 1.5 ULP).
static inline float32x4_t neon_exp_f32x4(float32x4_t x)
{
    uint32x4_t is_nan = vmvnq_u32(vceqq_f32(x, x));
    uint32x4_t is_over = vcgtq_f32(x, vdupq_n_f32(88.722839f));
    uint32x4_t is_under = vcltq_f32(x, vdupq_n_f32(-87.336545f));

    float32x4_t xc = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.37626266f)),
                               vdupq_n_f32(-87.336545f));
    float32x4_t fx = vrndaq_f32(vmulq_f32(xc, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vmlsq_f32(xc, fx, vdupq_n_f32(0.693359375f));
    r = vmlsq_f32(r, fx, vdupq_n_f32(-2.12194440e-4f));

    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(r, p, vmulq_f32(r, r));
    p = vaddq_f32(p, vdupq_n_f32(1.0f));

    int32x4_t k = vcvtq_s32_f32(fx);
    int32x4_t pow2i = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(pow2i));

    res = vbslq_f32(is_under, vdupq_n_f32(0.0f), res);
    res = vbslq_f32(is_over, vdupq_n_f32(INFINITY), res);
    res = vbslq_f32(is_nan, x, res);
    return res;
}

// IEEE-754 special-value-preserving 4-wide NEON logf (accuracy < 1.5 ULP).
static inline float32x4_t neon_log_f32x4(float32x4_t x)
{
    uint32x4_t is_nan = vmvnq_u32(vceqq_f32(x, x));
    uint32x4_t is_neg = vcltq_f32(x, vdupq_n_f32(0.0f));
    uint32x4_t is_zero = vceqq_f32(x, vdupq_n_f32(0.0f));
    uint32x4_t is_inf = vceqq_f32(x, vdupq_n_f32(INFINITY));

    float32x4_t xs = vmaxq_f32(x, vdupq_n_f32(FLT_MIN));
    uint32x4_t xi = vreinterpretq_u32_f32(xs);
    int32x4_t e = vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32(xi, 23)),
                            vdupq_n_s32(127));
    uint32x4_t mi = vorrq_u32(vandq_u32(xi, vdupq_n_u32(0x007FFFFFu)),
                              vdupq_n_u32(0x3F800000u));
    float32x4_t m = vreinterpretq_f32_u32(mi);

    uint32x4_t gt_sq2 = vcgtq_f32(m, vdupq_n_f32(1.4142135623730951f));
    m = vbslq_f32(gt_sq2, vmulq_f32(m, vdupq_n_f32(0.5f)), m);
    e = vbslq_s32(gt_sq2, vaddq_s32(e, vdupq_n_s32(1)), e);

    float32x4_t f = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t f2 = vmulq_f32(f, f);
    float32x4_t p = vdupq_n_f32(7.0376836292e-2f);
    p = vfmaq_f32(vdupq_n_f32(-1.1514610310e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.1676998740e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(-1.2420140846e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.4249322787e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(-1.6668057665e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(2.0000714765e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(-2.4999993993e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(3.3333331174e-1f), p, f);
    float32x4_t y = vmulq_f32(p, vmulq_f32(f, f2));
    float32x4_t ef = vcvtq_f32_s32(e);
    y = vfmaq_f32(y, ef, vdupq_n_f32(-2.12194440e-4f));
    y = vmlsq_f32(y, f2, vdupq_n_f32(0.5f));
    y = vaddq_f32(y, f);
    float32x4_t res = vfmaq_f32(y, ef, vdupq_n_f32(0.693359375f));

    res = vbslq_f32(is_zero, vdupq_n_f32(-INFINITY), res);
    res = vbslq_f32(is_inf, vdupq_n_f32(INFINITY), res);
    res = vbslq_f32(vorrq_u32(is_nan, is_neg), vdupq_n_f32(NAN), res);
    return res;
}

// ---------------------------------------------------------------------------
// Default Constructors & Strict Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_polymer_beadspring_params bm_polymer_beadspring_params_default(
    uint32_t n_chains, uint32_t n_beads, uint32_t n_steps, float dt)
{
    bm_polymer_beadspring_params p;
    memset(&p, 0, sizeof p);
    p.n_chains = n_chains;
    p.n_beads = n_beads;
    p.n_steps = n_steps;
    p.dt = dt;
    p.mass = 1.0f;
    p.k_fene = 30.0f;
    p.r0_fene = 1.5f;
    p.k_harm = 0.0f;
    p.r0_harm = 0.0f;
    p.eps_wca = 1.0f;
    p.sigma_wca = 1.0f;
    p.kappa_bend = 1.5f;
    p.gamma_lang = 0.5f;
    p.temp_kbt = 1.0f;
    p.box_len = 16.0f;
    p.seed = 0x5197BEEF12345678ull;
    p.threads = 0u;
    p.flags = 0u;
    return p;
}

bm_status bm_polymer_beadspring_params_check(
    const bm_polymer_beadspring_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->dt) || !isfinite(p->mass) || !isfinite(p->k_fene) ||
        !isfinite(p->r0_fene) || !isfinite(p->k_harm) ||
        !isfinite(p->r0_harm) || !isfinite(p->eps_wca) ||
        !isfinite(p->sigma_wca) || !isfinite(p->kappa_bend) ||
        !isfinite(p->gamma_lang) || !isfinite(p->temp_kbt) ||
        !isfinite(p->box_len)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_POLYMER_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->n_chains == 0u || p->n_beads < BM_POLYMER_MIN_BEADS ||
        p->n_beads > BM_POLYMER_MAX_BEADS ||
        p->n_steps > BM_POLYMER_MAX_MD_STEPS) {
        return BM_ERR_RANGE;
    }
    if (!check_pos_f32(p->dt) || !check_pos_f32(p->mass)) return BM_ERR_RANGE;
    float half_dt_m = (0.5f * p->dt) / p->mass;
    if (!isfinite(half_dt_m) || !(half_dt_m >= FLT_MIN)) return BM_ERR_RANGE;
    if (p->k_fene < 0.0f || p->r0_fene < 0.0f || p->k_harm < 0.0f ||
        p->r0_harm < 0.0f || p->eps_wca < 0.0f || p->sigma_wca < 0.0f ||
        p->kappa_bend < 0.0f || p->gamma_lang < 0.0f || p->temp_kbt < 0.0f ||
        p->box_len < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (p->k_fene > 0.0f) {
        if (!check_pos_f32(p->k_fene) || !check_pos_f32(p->r0_fene) ||
            !check_prod_pos_f32(p->r0_fene, p->r0_fene) ||
            !check_prod_pos_f32(p->k_fene, p->r0_fene * p->r0_fene)) {
            return BM_ERR_RANGE;
        }
    }
    if (p->k_harm > 0.0f && !check_pos_f32(p->k_harm)) return BM_ERR_RANGE;
    if (p->eps_wca > 0.0f) {
        if (!check_pos_f32(p->eps_wca) || !check_pos_f32(p->sigma_wca) ||
            !check_prod_pos_f32(p->sigma_wca, p->sigma_wca)) {
            return BM_ERR_RANGE;
        }
        float rc = (float)PL_WCA_RC_MUL * p->sigma_wca;
        if (!check_pos_f32(rc) || !check_prod_pos_f32(rc, rc)) {
            return BM_ERR_RANGE;
        }
        if (p->box_len > 0.0f) {
            if (!check_pos_f32(p->box_len) || !(p->box_len > 2.0f * rc)) {
                return BM_ERR_RANGE;
            }
        }
    } else if (p->box_len > 0.0f && !check_pos_f32(p->box_len)) {
        return BM_ERR_RANGE;
    }
    if (p->box_len > 0.0f) {
        float vol = p->box_len * p->box_len * p->box_len;
        if (!check_pos_f32(vol)) return BM_ERR_RANGE;
    }
    if (p->gamma_lang > 0.0f) {
        float gdt = p->gamma_lang * p->dt;
        if (!isfinite(gdt)) return BM_ERR_RANGE;
        if (p->temp_kbt > 0.0f) {
            float ktm = p->temp_kbt / p->mass;
            if (!isfinite(ktm)) return BM_ERR_RANGE;
        }
    }
    uint64_t total_beads = (uint64_t)p->n_chains * (uint64_t)p->n_beads;
    if (total_beads * 3ull * sizeof(float) > (uint64_t)UINT32_MAX ||
        total_beads * 24ull > PL_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

BM_POLYMER_HIDDEN void bm_polymer_scft_split_ns(uint32_t n_s, float f_a,
                                                uint32_t *na_out,
                                                uint32_t *nb_out)
{
    uint32_t half_s = n_s / 2u;
    double raw = (double)f_a * (double)half_s;
    uint32_t ha = (uint32_t)floor(raw + 0.5);
    if (ha < 1u) ha = 1u;
    if (ha >= half_s) ha = half_s - 1u;
    uint32_t na = ha * 2u;
    *na_out = na;
    *nb_out = n_s - na;
}

bm_polymer_scft_params bm_polymer_scft_params_default(uint32_t nx, uint32_t ny,
                                                      uint32_t n_s,
                                                      uint32_t n_iters,
                                                      float f_a, float chi_n)
{
    bm_polymer_scft_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.nz = 1u;
    p.n_s = n_s;
    p.n_iters = n_iters;
    p.anderson_m = 4u;
    p.f_a = f_a;
    p.chi_n = chi_n;
    p.rg2 = 1.0f;
    p.lx = 6.456f;
    p.ly = 6.456f;
    p.lz = 6.456f;
    p.mix_plus = 0.25f;
    p.mix_minus = 0.20f;
    p.tol = 0.0f;
    p.threads = 0u;
    p.flags = 0u;
    return p;
}

bm_status bm_polymer_scft_params_check(const bm_polymer_scft_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->f_a) || !isfinite(p->chi_n) || !isfinite(p->rg2) ||
        !isfinite(p->lx) || !isfinite(p->ly) || !isfinite(p->lz) ||
        !isfinite(p->mix_plus) || !isfinite(p->mix_minus) ||
        !isfinite(p->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_POLYMER_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!is_pow2_u32(p->nx) || !is_pow2_u32(p->ny) || !is_pow2_u32(p->nz) ||
        p->nx < BM_POLYMER_MIN_SCFT_N || p->nx > BM_POLYMER_MAX_SCFT_N ||
        p->ny < BM_POLYMER_MIN_SCFT_N || p->ny > BM_POLYMER_MAX_SCFT_N ||
        p->nz < 1u || p->nz > BM_POLYMER_MAX_SCFT_NZ) {
        return BM_ERR_RANGE;
    }
    uint64_t ngrid = (uint64_t)p->nx * p->ny * p->nz;
    if (ngrid > (1ull << 20)) return BM_ERR_RANGE;
    if (p->n_s < BM_POLYMER_MIN_SCFT_NS || p->n_s > BM_POLYMER_MAX_SCFT_NS ||
        (p->n_s & 1u) != 0u || p->n_iters == 0u ||
        p->n_iters > BM_POLYMER_MAX_SCFT_ITERS ||
        p->anderson_m > BM_POLYMER_MAX_SCFT_ANDERSON) {
        return BM_ERR_RANGE;
    }
    if (!(p->f_a > 0.0f && p->f_a < 1.0f) || !(p->f_a >= FLT_MIN) ||
        !((1.0f - p->f_a) >= FLT_MIN)) {
        return BM_ERR_RANGE;
    }
    if (p->chi_n < 0.0f || !check_pos_f32(p->rg2) || !check_pos_f32(p->lx) ||
        !check_pos_f32(p->ly) || (p->nz > 1u && !check_pos_f32(p->lz)) ||
        !check_pos_f32(p->mix_plus) || !check_pos_f32(p->mix_minus) ||
        p->mix_minus > 1.0f || p->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    uint32_t na = 0u, nb = 0u;
    bm_polymer_scft_split_ns(p->n_s, p->f_a, &na, &nb);
    float dsa = p->f_a / (float)na;
    float dsb = (1.0f - p->f_a) / (float)nb;
    if (!check_pos_f32(dsa) || !check_pos_f32(dsb)) return BM_ERR_RANGE;
    float kxm = (float)PL_TWO_PI * (float)(p->nx / 2u) / p->lx;
    float kym = (float)PL_TWO_PI * (float)(p->ny / 2u) / p->ly;
    if (!isfinite(kxm) || !isfinite(kym)) return BM_ERR_RANGE;
    uint64_t traj_bytes = (uint64_t)(p->n_s + 1u) * ngrid * sizeof(float);
    if (traj_bytes > (uint64_t)UINT32_MAX || traj_bytes > PL_MAX_RAM_BYTES / 2u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_polymer_flory_params bm_polymer_flory_params_default(uint32_t n_batches,
                                                        uint32_t n_comp)
{
    bm_polymer_flory_params p;
    memset(&p, 0, sizeof p);
    p.n_batches = n_batches;
    p.n_comp = n_comp;
    p.max_iters = 48u;
    p.tol = 1e-6f;
    p.threads = 0u;
    p.flags = 0u;
    return p;
}

bm_status bm_polymer_flory_params_check(const bm_polymer_flory_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->flags != 0u || p->threads > BM_POLYMER_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->n_batches == 0u || p->n_comp < BM_POLYMER_MIN_FLORY_COMP ||
        p->n_comp > BM_POLYMER_MAX_FLORY_COMP || p->max_iters == 0u ||
        p->max_iters > BM_POLYMER_MAX_FLORY_ITERS || !check_pos_f32(p->tol)) {
        return BM_ERR_RANGE;
    }
    uint64_t chi_bytes = (uint64_t)p->n_batches * p->n_comp * p->n_comp * 4ull;
    if (chi_bytes > (uint64_t)UINT32_MAX || chi_bytes * 4ull > PL_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_polymer_rheology_params bm_polymer_rheology_params_default(
    uint32_t n_samples, uint32_t n_freqs, uint32_t n_modes)
{
    bm_polymer_rheology_params p;
    memset(&p, 0, sizeof p);
    p.n_samples = n_samples;
    p.n_freqs = n_freqs;
    p.n_modes = n_modes;
    p.threads = 0u;
    p.flags = 0u;
    return p;
}

bm_status bm_polymer_rheology_params_check(const bm_polymer_rheology_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u || p->threads > BM_POLYMER_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->n_samples == 0u || p->n_freqs == 0u ||
        p->n_freqs > BM_POLYMER_MAX_RHEO_FREQS || p->n_modes == 0u ||
        p->n_modes > BM_POLYMER_MAX_RHEO_MODES) {
        return BM_ERR_RANGE;
    }
    uint64_t out_bytes = (uint64_t)p->n_samples * p->n_freqs * sizeof(float);
    if (out_bytes > (uint64_t)UINT32_MAX || out_bytes * 6ull > PL_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_polymer_wlc_params bm_polymer_wlc_params_default(uint32_t n_points,
                                                    uint32_t model)
{
    bm_polymer_wlc_params p;
    memset(&p, 0, sizeof p);
    p.n_points = n_points;
    p.model = model;
    p.kbt = 4.114f;           // pN * nm at 298 K
    p.l_p0 = 50.0f;           // nm (dsDNA)
    p.contour_len = 1000.0f;  // nm
    p.k_stretch = 1200.0f;    // pN (Odijk eWLC)
    p.l_bjerrum = 0.71f;      // nm in water
    p.charge_spacing = 0.17f; // nm for dsDNA
    p.kappa_debye = 1.0f;     // nm^-1
    p.threads = 0u;
    p.flags = 0u;
    return p;
}

bm_status bm_polymer_wlc_params_check(const bm_polymer_wlc_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->kbt) || !isfinite(p->l_p0) || !isfinite(p->contour_len) ||
        !isfinite(p->k_stretch) || !isfinite(p->l_bjerrum) ||
        !isfinite(p->charge_spacing) || !isfinite(p->kappa_debye)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_POLYMER_MAX_THREADS ||
        p->model > BM_POLYMER_WLC_FJC) {
        return BM_ERR_ARG;
    }
    if (p->n_points == 0u || !check_pos_f32(p->kbt) ||
        !check_pos_f32(p->l_p0) || !check_pos_f32(p->contour_len) ||
        p->k_stretch < 0.0f || p->l_bjerrum < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (p->k_stretch > 0.0f && !check_pos_f32(p->k_stretch)) {
        return BM_ERR_RANGE;
    }
    if (p->l_bjerrum > 0.0f) {
        if (!check_pos_f32(p->l_bjerrum) ||
            !check_pos_f32(p->charge_spacing) ||
            !check_pos_f32(p->kappa_debye)) {
            return BM_ERR_RANGE;
        }
        float beff = p->charge_spacing > p->l_bjerrum ? p->charge_spacing
                                                      : p->l_bjerrum;
        float kb = p->kappa_debye * beff;
        if (!check_prod_pos_f32(kb, kb)) return BM_ERR_RANGE;
        float lp = p->l_p0 + (0.25f * p->l_bjerrum) / (kb * kb);
        if (!check_pos_f32(lp)) return BM_ERR_RANGE;
    }
    uint64_t bytes = (uint64_t)p->n_points * sizeof(float);
    if (bytes * 4ull > (uint64_t)UINT32_MAX ||
        bytes * 12ull > PL_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_polymer_constitutive_params bm_polymer_constitutive_params_default(
    uint32_t n_traj, uint32_t n_steps, float dt)
{
    bm_polymer_constitutive_params p;
    memset(&p, 0, sizeof p);
    p.n_traj = n_traj;
    p.n_steps = n_steps;
    p.dt = dt;
    p.threads = 0u;
    p.flags = 0u;
    return p;
}

bm_status bm_polymer_constitutive_params_check(
    const bm_polymer_constitutive_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->dt)) return BM_ERR_NONFINITE;
    if (p->flags != 0u || p->threads > BM_POLYMER_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->n_traj == 0u || p->n_steps == 0u ||
        p->n_steps > BM_POLYMER_MAX_CONST_STEPS || !check_pos_f32(p->dt)) {
        return BM_ERR_RANGE;
    }
    uint64_t mat_bytes = (uint64_t)p->n_traj * 12ull * sizeof(float);
    if (mat_bytes > (uint64_t)UINT32_MAX || mat_bytes * 4ull > PL_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: Kremer-Grest Coarse-Grained Bead-Spring Polymer MD Engine
// ---------------------------------------------------------------------------

static inline void philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                 uint32_t c3, uint32_t k0, uint32_t k1,
                                 uint32_t out[4])
{
    for (int it = 0; it < 10; it++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t nc0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t nc1 = (uint32_t)p1;
        uint32_t nc2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t nc3 = (uint32_t)p0;
        c0 = nc0;
        c1 = nc1;
        c2 = nc2;
        c3 = nc3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static inline void philox_gauss3(uint32_t chain_id, uint32_t bead_id,
                                 uint32_t step, uint64_t seed, float g[3])
{
    uint32_t r[4];
    philox4x32_10(chain_id, bead_id, step, 0u, (uint32_t)seed,
                  (uint32_t)(seed >> 32), r);
    const float sc = 5.9604644775390625e-8f; // 2^-24
    float u0 = ((float)(r[0] >> 8) + 0.5f) * sc;
    float u1 = ((float)(r[1] >> 8) + 0.5f) * sc;
    float u2 = ((float)(r[2] >> 8) + 0.5f) * sc;
    float u3 = ((float)(r[3] >> 8) + 0.5f) * sc;
    float rad0 = sqrtf(-2.0f * logf(u0));
    float ang0 = (float)PL_TWO_PI * u1;
    float rad1 = sqrtf(-2.0f * logf(u2));
    float ang1 = (float)PL_TWO_PI * u3;
    g[0] = rad0 * cosf(ang0);
    g[1] = rad0 * sinf(ang0);
    g[2] = rad1 * cosf(ang1);
}

static inline float mic_delta(float d, float box_len, float inv_box)
{
    if (box_len > 0.0f) d -= box_len * rintf(d * inv_box);
    return d;
}

static uint32_t eval_chain_forces(const float *pos, float *frc, uint32_t nb,
                                  const bm_polymer_beadspring_params *par,
                                  int *cell_head, int *cell_next,
                                  float *u_pot_out, float *u_bond_out,
                                  float vir_out[6])
{
    for (uint32_t i = 0u; i < nb * 3u; i++) frc[i] = 0.0f;
    double u_bond = 0.0, u_wca = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    uint32_t err = 0u;

    // 1. Bonded FENE + optional harmonic bonds (adjacent pairs i, i+1)
    if (par->k_fene > 0.0f || par->k_harm > 0.0f) {
        const float kf = par->k_fene;
        const float r02 = par->r0_fene * par->r0_fene;
        const float kh = par->k_harm;
        const float r0h = par->r0_harm;
        for (uint32_t i = 0u; i + 1u < nb; i++) {
            float dx = pos[i * 3u + 0u] - pos[(i + 1u) * 3u + 0u];
            float dy = pos[i * 3u + 1u] - pos[(i + 1u) * 3u + 1u];
            float dz = pos[i * 3u + 2u] - pos[(i + 1u) * 3u + 2u];
            float r2 = dx * dx + dy * dy + dz * dz;
            if (!isfinite(r2)) {
                err |= PL_ST_NONFINITE;
                continue;
            }
            float fscal = 0.0f;
            if (kf > 0.0f) {
                float frac = r2 / r02;
                float denom = 1.0f - frac;
                if (!isfinite(denom)) {
                    err |= PL_ST_NONFINITE;
                    continue;
                }
                if (!(denom >= FLT_MIN)) {
                    err |= PL_ST_RANGE;
                    continue;
                }
                float lnd = logf(denom);
                if (!isfinite(lnd)) {
                    err |= PL_ST_NONFINITE;
                    continue;
                }
                u_bond += -0.5 * (double)kf * (double)r02 * (double)lnd;
                fscal += -kf / denom;
            }
            if (kh > 0.0f) {
                if (r0h == 0.0f) {
                    u_bond += 0.5 * (double)kh * (double)r2;
                    fscal += -kh;
                } else {
                    float r = sqrtf(r2);
                    if (!(r >= FLT_MIN)) {
                        err |= PL_ST_RANGE;
                        continue;
                    }
                    float dr = r - r0h;
                    u_bond += 0.5 * (double)kh * (double)dr * (double)dr;
                    fscal += (-kh * dr) / r;
                }
            }
            if (!isfinite(fscal)) {
                err |= PL_ST_NONFINITE;
                continue;
            }
            float fx = fscal * dx, fy = fscal * dy, fz = fscal * dz;
            if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) {
                err |= PL_ST_NONFINITE;
                continue;
            }
            frc[i * 3u + 0u] += fx;
            frc[i * 3u + 1u] += fy;
            frc[i * 3u + 2u] += fz;
            frc[(i + 1u) * 3u + 0u] -= fx;
            frc[(i + 1u) * 3u + 1u] -= fy;
            frc[(i + 1u) * 3u + 2u] -= fz;
            vir[0] += (double)dx * (double)fx;
            vir[1] += (double)dy * (double)fy;
            vir[2] += (double)dz * (double)fz;
            vir[3] += (double)dx * (double)fy;
            vir[4] += (double)dx * (double)fz;
            vir[5] += (double)dy * (double)fz;
        }
    }

    // 2. Kratky-Porod 3-bead bending potential U_b = kappa * (1 - cos theta)
    if (par->kappa_bend > 0.0f && nb >= 3u) {
        const float kap = par->kappa_bend;
        for (uint32_t i = 1u; i + 1u < nb; i++) {
            float ux = pos[i * 3u + 0u] - pos[(i - 1u) * 3u + 0u];
            float uy = pos[i * 3u + 1u] - pos[(i - 1u) * 3u + 1u];
            float uz = pos[i * 3u + 2u] - pos[(i - 1u) * 3u + 2u];
            float vx = pos[(i + 1u) * 3u + 0u] - pos[i * 3u + 0u];
            float vy = pos[(i + 1u) * 3u + 1u] - pos[i * 3u + 1u];
            float vz = pos[(i + 1u) * 3u + 2u] - pos[i * 3u + 2u];
            float a2 = ux * ux + uy * uy + uz * uz;
            float b2 = vx * vx + vy * vy + vz * vz;
            if (!isfinite(a2) || !isfinite(b2)) {
                err |= PL_ST_NONFINITE;
                continue;
            }
            float a = sqrtf(a2), b = sqrtf(b2);
            if (!(a >= FLT_MIN) || !(b >= FLT_MIN)) {
                err |= PL_ST_RANGE;
                continue;
            }
            float uhx = ux / a, uhy = uy / a, uhz = uz / a;
            float vhx = vx / b, vhy = vy / b, vhz = vz / b;
            float ct = uhx * vhx + uhy * vhy + uhz * vhz;
            if (!isfinite(ct)) {
                err |= PL_ST_NONFINITE;
                continue;
            }
            if (ct > 1.0f) ct = 1.0f;
            if (ct < -1.0f) ct = -1.0f;
            u_bond += (double)kap * (double)(1.0f - ct);
            float ka = kap / a, kb = kap / b;
            float gux = ka * (vhx - ct * uhx);
            float guy = ka * (vhy - ct * uhy);
            float guz = ka * (vhz - ct * uhz);
            float gvx = kb * (uhx - ct * vhx);
            float gvy = kb * (uhy - ct * vhy);
            float gvz = kb * (uhz - ct * vhz);
            if (!isfinite(gux) || !isfinite(guy) || !isfinite(guz) ||
                !isfinite(gvx) || !isfinite(gvy) || !isfinite(gvz)) {
                err |= PL_ST_NONFINITE;
                continue;
            }
            frc[(i - 1u) * 3u + 0u] -= gux;
            frc[(i - 1u) * 3u + 1u] -= guy;
            frc[(i - 1u) * 3u + 2u] -= guz;
            frc[i * 3u + 0u] += gux - gvx;
            frc[i * 3u + 1u] += guy - gvy;
            frc[i * 3u + 2u] += guz - gvz;
            frc[(i + 1u) * 3u + 0u] += gvx;
            frc[(i + 1u) * 3u + 1u] += gvy;
            frc[(i + 1u) * 3u + 2u] += gvz;
            vir[0] += (double)ux * (double)gux + (double)vx * (double)gvx;
            vir[1] += (double)uy * (double)guy + (double)vy * (double)gvy;
            vir[2] += (double)uz * (double)guz + (double)vz * (double)gvz;
            vir[3] += (double)ux * (double)guy + (double)vx * (double)gvy;
            vir[4] += (double)ux * (double)guz + (double)vx * (double)gvz;
            vir[5] += (double)uy * (double)guz + (double)vy * (double)gvz;
        }
    }

    // 3. WCA Excluded Volume via Periodic Cell-List Spatial Hashing
    if (par->eps_wca > 0.0f) {
        const float eps = par->eps_wca;
        const float sig2 = par->sigma_wca * par->sigma_wca;
        const float rc = (float)PL_WCA_RC_MUL * par->sigma_wca;
        const float rc2 = rc * rc;
        const float box = par->box_len;
        const float inv_box = box > 0.0f ? (1.0f / box) : 0.0f;

        if (box > 0.0f) {
            uint32_t mc = (uint32_t)floorf(box / rc);
            if (mc < 1u) mc = 1u;
            if (mc > 8u) mc = 8u;
            const uint32_t ncells = mc * mc * mc;
            const float cell_scale = (float)mc * inv_box;
            for (uint32_t c = 0u; c < ncells; c++) cell_head[c] = -1;
            for (uint32_t i = 0u; i < nb; i++) {
                float px = pos[i * 3u + 0u];
                float py = pos[i * 3u + 1u];
                float pz = pos[i * 3u + 2u];
                float wx = px - box * floorf(px * inv_box);
                float wy = py - box * floorf(py * inv_box);
                float wz = pz - box * floorf(pz * inv_box);
                if (!isfinite(wx) || !isfinite(wy) || !isfinite(wz)) {
                    err |= PL_ST_NONFINITE;
                    continue;
                }
                int cx = (int)floorf(wx * cell_scale);
                int cy = (int)floorf(wy * cell_scale);
                int cz = (int)floorf(wz * cell_scale);
                if (cx < 0) cx = 0;
                if (cx >= (int)mc) cx = (int)mc - 1;
                if (cy < 0) cy = 0;
                if (cy >= (int)mc) cy = (int)mc - 1;
                if (cz < 0) cz = 0;
                if (cz >= (int)mc) cz = (int)mc - 1;
                uint32_t cid = ((uint32_t)cz * mc + (uint32_t)cy) * mc + (uint32_t)cx;
                cell_next[i] = cell_head[cid];
                cell_head[cid] = (int)i;
            }
            const int d_lo = (mc >= 3u) ? -1 : 0;
            const int d_hi = (mc == 1u) ? 0 : 1;
            for (uint32_t i = 0u; i < nb; i++) {
                float px = pos[i * 3u + 0u];
                float py = pos[i * 3u + 1u];
                float pz = pos[i * 3u + 2u];
                float wx = px - box * floorf(px * inv_box);
                float wy = py - box * floorf(py * inv_box);
                float wz = pz - box * floorf(pz * inv_box);
                if (!isfinite(wx) || !isfinite(wy) || !isfinite(wz)) {
                    err |= PL_ST_NONFINITE;
                    continue;
                }
                int cx = (int)floorf(wx * cell_scale);
                int cy = (int)floorf(wy * cell_scale);
                int cz = (int)floorf(wz * cell_scale);
                if (cx < 0) cx = 0;
                if (cx >= (int)mc) cx = (int)mc - 1;
                if (cy < 0) cy = 0;
                if (cy >= (int)mc) cy = (int)mc - 1;
                if (cz < 0) cz = 0;
                if (cz >= (int)mc) cz = (int)mc - 1;

                float fxi = 0.0f, fyi = 0.0f, fzi = 0.0f;
                for (int dz = d_lo; dz <= d_hi; dz++) {
                    int nz = cz + dz;
                    if (nz < 0) nz += (int)mc;
                    else if (nz >= (int)mc) nz -= (int)mc;
                    for (int dy = d_lo; dy <= d_hi; dy++) {
                        int ny = cy + dy;
                        if (ny < 0) ny += (int)mc;
                        else if (ny >= (int)mc) ny -= (int)mc;
                        for (int dx = d_lo; dx <= d_hi; dx++) {
                            int nx = cx + dx;
                            if (nx < 0) nx += (int)mc;
                            else if (nx >= (int)mc) nx -= (int)mc;
                            uint32_t cid = ((uint32_t)nz * mc + (uint32_t)ny) * mc + (uint32_t)nx;
                            for (int j = cell_head[cid]; j >= 0; j = cell_next[j]) {
                                if ((uint32_t)j == i) continue;
                                float rx = mic_delta(px - pos[(uint32_t)j * 3u + 0u], box, inv_box);
                                float ry = mic_delta(py - pos[(uint32_t)j * 3u + 1u], box, inv_box);
                                float rz = mic_delta(pz - pos[(uint32_t)j * 3u + 2u], box, inv_box);
                                float r2 = rx * rx + ry * ry + rz * rz;
                                if (!isfinite(r2)) {
                                    err |= PL_ST_NONFINITE;
                                    continue;
                                }
                                if (r2 < rc2) {
                                    if (!(r2 >= FLT_MIN)) {
                                        err |= PL_ST_RANGE;
                                        continue;
                                    }
                                    float sr2 = sig2 / r2;
                                    float sr6 = sr2 * sr2 * sr2;
                                    float sr12 = sr6 * sr6;
                                    float fsc = (24.0f * eps * (2.0f * sr12 - sr6)) / r2;
                                    float ue = 4.0f * eps * (sr12 - sr6 + 0.25f);
                                    if (!isfinite(fsc) || !isfinite(ue)) {
                                        err |= PL_ST_NONFINITE;
                                        continue;
                                    }
                                    float fx = fsc * rx, fy = fsc * ry, fz = fsc * rz;
                                    fxi += fx;
                                    fyi += fy;
                                    fzi += fz;
                                    u_wca += 0.5 * (double)ue;
                                    vir[0] += 0.5 * (double)rx * (double)fx;
                                    vir[1] += 0.5 * (double)ry * (double)fy;
                                    vir[2] += 0.5 * (double)rz * (double)fz;
                                    vir[3] += 0.5 * (double)rx * (double)fy;
                                    vir[4] += 0.5 * (double)rx * (double)fz;
                                    vir[5] += 0.5 * (double)ry * (double)fz;
                                }
                            }
                        }
                    }
                }
                frc[i * 3u + 0u] += fxi;
                frc[i * 3u + 1u] += fyi;
                frc[i * 3u + 2u] += fzi;
            }
        } else {
            // Free-space direct WCA pair scan (box_len == 0)
            for (uint32_t i = 0u; i < nb; i++) {
                float px = pos[i * 3u + 0u];
                float py = pos[i * 3u + 1u];
                float pz = pos[i * 3u + 2u];
                float fxi = 0.0f, fyi = 0.0f, fzi = 0.0f;
                for (uint32_t j = 0u; j < nb; j++) {
                    if (j == i) continue;
                    float rx = px - pos[j * 3u + 0u];
                    float ry = py - pos[j * 3u + 1u];
                    float rz = pz - pos[j * 3u + 2u];
                    float r2 = rx * rx + ry * ry + rz * rz;
                    if (!isfinite(r2)) {
                        err |= PL_ST_NONFINITE;
                        continue;
                    }
                    if (r2 < rc2) {
                        if (!(r2 >= FLT_MIN)) {
                            err |= PL_ST_RANGE;
                            continue;
                        }
                        float sr2 = sig2 / r2;
                        float sr6 = sr2 * sr2 * sr2;
                        float sr12 = sr6 * sr6;
                        float fsc = (24.0f * eps * (2.0f * sr12 - sr6)) / r2;
                        float ue = 4.0f * eps * (sr12 - sr6 + 0.25f);
                        if (!isfinite(fsc) || !isfinite(ue)) {
                            err |= PL_ST_NONFINITE;
                            continue;
                        }
                        float fx = fsc * rx, fy = fsc * ry, fz = fsc * rz;
                        fxi += fx;
                        fyi += fy;
                        fzi += fz;
                        u_wca += 0.5 * (double)ue;
                        vir[0] += 0.5 * (double)rx * (double)fx;
                        vir[1] += 0.5 * (double)ry * (double)fy;
                        vir[2] += 0.5 * (double)rz * (double)fz;
                        vir[3] += 0.5 * (double)rx * (double)fy;
                        vir[4] += 0.5 * (double)rx * (double)fz;
                        vir[5] += 0.5 * (double)ry * (double)fz;
                    }
                }
                frc[i * 3u + 0u] += fxi;
                frc[i * 3u + 1u] += fyi;
                frc[i * 3u + 2u] += fzi;
            }
        }
    }

    if (!isfinite(u_bond) || !isfinite(u_wca)) err |= PL_ST_NONFINITE;
    *u_bond_out = (float)u_bond;
    *u_pot_out = (float)(u_bond + u_wca);
    for (int k = 0; k < 6; k++) {
        if (!isfinite(vir[k])) err |= PL_ST_NONFINITE;
        vir_out[k] = (float)vir[k];
        if (!isfinite(vir_out[k])) err |= PL_ST_NONFINITE;
    }
    if (!isfinite(*u_pot_out) || !isfinite(*u_bond_out)) err |= PL_ST_NONFINITE;
    return err;
}

typedef struct bs_worker_ctx {
    const float *pos_in;
    const float *vel_in;
    float *pos_out;
    float *vel_out;
    float *obs_out;
    float *stress_out;
    const bm_polymer_beadspring_params *par;
    uint32_t c0;
    uint32_t c1;
    int want_stats;
    _Atomic uint32_t err;
    double tot_part[BM_POLYMER_MAX_THREADS];
    double aux_part[BM_POLYMER_MAX_THREADS];
    double sc_part[BM_POLYMER_MAX_THREADS];
    double ss_part[BM_POLYMER_MAX_THREADS];
    double pk_part[BM_POLYMER_MAX_THREADS];
} bs_worker_ctx;

static void bs_worker(void *raw, uint32_t tid, uint32_t parts)
{
    bs_worker_ctx *w = (bs_worker_ctx *)raw;
    const bm_polymer_beadspring_params *par = w->par;
    const uint32_t nb = par->n_beads;
    const uint32_t nc_tot = w->c1 - w->c0;
    const uint32_t lo = w->c0 + (uint32_t)(((uint64_t)nc_tot * tid) / parts);
    const uint32_t hi =
        w->c0 + (uint32_t)(((uint64_t)nc_tot * (tid + 1u)) / parts);
    if (lo >= hi) return;

    int f_slot = -1, ch_slot = -1, cn_slot = -1;
    float *frc = (float *)pl_scratch_alloc((size_t)nb * 3u * sizeof(float), &f_slot);
    int *cell_head = (int *)pl_scratch_alloc(512u * sizeof(int), &ch_slot);
    int *cell_next = (int *)pl_scratch_alloc((size_t)nb * sizeof(int), &cn_slot);
    if (frc == NULL || cell_head == NULL || cell_next == NULL) {
        pl_scratch_free(frc, f_slot);
        pl_scratch_free(cell_head, ch_slot);
        pl_scratch_free(cell_next, cn_slot);
        atomic_fetch_or(&w->err, PL_ST_MEMORY);
        return;
    }

    const float dt = par->dt;
    const float half_dt = 0.5f * dt;
    const float half_dt_m = half_dt / par->mass;
    const float gdt = par->gamma_lang * dt;
    const float c1_ou = (par->gamma_lang > 0.0f)
                            ? (gdt > 88.0f ? 0.0f : expf(-gdt))
                            : 1.0f;
    const float c2_ou =
        (par->gamma_lang > 0.0f && par->temp_kbt > 0.0f)
            ? sqrtf(fmaxf(0.0f, 1.0f - c1_ou * c1_ou) * (par->temp_kbt / par->mass))
            : 0.0f;
    const float inv_vol =
        par->box_len > 0.0f
            ? (1.0f / (par->box_len * par->box_len * par->box_len))
            : 1.0f;

    uint32_t lerr = 0u;
    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;

    for (uint32_t ch = lo; ch < hi; ch++) {
        const float *pi = w->pos_in + (size_t)ch * nb * 3u;
        const float *vi = w->vel_in + (size_t)ch * nb * 3u;
        float *po = w->pos_out + (size_t)ch * nb * 3u;
        float *vo = w->vel_out + (size_t)ch * nb * 3u;
        if (!scan_finite_f32(pi, (size_t)nb * 3u) ||
            !scan_finite_f32(vi, (size_t)nb * 3u)) {
            lerr |= PL_ST_NONFINITE;
            continue;
        }
        memcpy(po, pi, (size_t)nb * 3u * sizeof(float));
        memcpy(vo, vi, (size_t)nb * 3u * sizeof(float));

        float u_pot = 0.0f, u_bond = 0.0f, vir[6] = {0};
        uint32_t ferr = eval_chain_forces(po, frc, nb, par, cell_head,
                                          cell_next, &u_pot, &u_bond, vir);
        lerr |= ferr;
        if (ferr != 0u) continue;

        for (uint32_t st = 0u; st < par->n_steps; st++) {
            // B (half kick) + A (half drift) + O (exact OU Langevin) + A (half drift)
            for (uint32_t i = 0u; i < nb; i++) {
                float vx = vo[i * 3u + 0u] + half_dt_m * frc[i * 3u + 0u];
                float vy = vo[i * 3u + 1u] + half_dt_m * frc[i * 3u + 1u];
                float vz = vo[i * 3u + 2u] + half_dt_m * frc[i * 3u + 2u];
                float px = po[i * 3u + 0u] + half_dt * vx;
                float py = po[i * 3u + 1u] + half_dt * vy;
                float pz = po[i * 3u + 2u] + half_dt * vz;
                if (par->gamma_lang > 0.0f) {
                    if (c2_ou > 0.0f) {
                        float g[3];
                        philox_gauss3(ch, i, st, par->seed, g);
                        vx = c1_ou * vx + c2_ou * g[0];
                        vy = c1_ou * vy + c2_ou * g[1];
                        vz = c1_ou * vz + c2_ou * g[2];
                    } else {
                        vx *= c1_ou;
                        vy *= c1_ou;
                        vz *= c1_ou;
                    }
                }
                px += half_dt * vx;
                py += half_dt * vy;
                pz += half_dt * vz;
                po[i * 3u + 0u] = px;
                po[i * 3u + 1u] = py;
                po[i * 3u + 2u] = pz;
                vo[i * 3u + 0u] = vx;
                vo[i * 3u + 1u] = vy;
                vo[i * 3u + 2u] = vz;
            }
            ferr = eval_chain_forces(po, frc, nb, par, cell_head, cell_next,
                                     &u_pot, &u_bond, vir);
            lerr |= ferr;
            if (ferr != 0u) break;
            // Final B (half kick)
            uint32_t j = 0u;
            const float32x4_t vh = vdupq_n_f32(half_dt_m);
            for (; j + 4u <= nb * 3u; j += 4u) {
                float32x4_t vv = vld1q_f32(vo + j);
                float32x4_t vf = vld1q_f32(frc + j);
                vst1q_f32(vo + j, vfmaq_f32(vv, vh, vf));
            }
            for (; j < nb * 3u; j++) vo[j] += half_dt_m * frc[j];
        }
        if (ferr != 0u) continue;
        if (!scan_finite_f32(po, (size_t)nb * 3u) ||
            !scan_finite_f32(vo, (size_t)nb * 3u)) {
            lerr |= PL_ST_NONFINITE;
            continue;
        }

        // Compute exact polymer observables
        double cmx = 0.0, cmy = 0.0, cmz = 0.0;
        double kin = 0.0, kv[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (uint32_t i = 0u; i < nb; i++) {
            cmx += (double)po[i * 3u + 0u];
            cmy += (double)po[i * 3u + 1u];
            cmz += (double)po[i * 3u + 2u];
            double vx = (double)vo[i * 3u + 0u];
            double vy = (double)vo[i * 3u + 1u];
            double vz = (double)vo[i * 3u + 2u];
            kin += 0.5 * (double)par->mass * (vx * vx + vy * vy + vz * vz);
            kv[0] += (double)par->mass * vx * vx;
            kv[1] += (double)par->mass * vy * vy;
            kv[2] += (double)par->mass * vz * vz;
            kv[3] += (double)par->mass * vx * vy;
            kv[4] += (double)par->mass * vx * vz;
            kv[5] += (double)par->mass * vy * vz;
        }
        cmx /= (double)nb;
        cmy /= (double)nb;
        cmz /= (double)nb;
        double rg2 = 0.0;
        for (uint32_t i = 0u; i < nb; i++) {
            double dx = (double)po[i * 3u + 0u] - cmx;
            double dy = (double)po[i * 3u + 1u] - cmy;
            double dz = (double)po[i * 3u + 2u] - cmz;
            rg2 += dx * dx + dy * dy + dz * dz;
        }
        rg2 /= (double)nb;
        double ex = (double)po[(nb - 1u) * 3u + 0u] - (double)po[0];
        double ey = (double)po[(nb - 1u) * 3u + 1u] - (double)po[1];
        double ez = (double)po[(nb - 1u) * 3u + 2u] - (double)po[2];
        double re2 = ex * ex + ey * ey + ez * ez;
        double t_kin = (2.0 * kin) / (3.0 * (double)nb);
        double e_tot = kin + (double)u_pot;
        double sxx = (kv[0] + (double)vir[0]) * (double)inv_vol;
        double syy = (kv[1] + (double)vir[1]) * (double)inv_vol;
        double szz = (kv[2] + (double)vir[2]) * (double)inv_vol;
        double sxy = (kv[3] + (double)vir[3]) * (double)inv_vol;
        double sxz = (kv[4] + (double)vir[4]) * (double)inv_vol;
        double syz = (kv[5] + (double)vir[5]) * (double)inv_vol;
        double p_vir = (sxx + syy + szz) / 3.0;

        float *oo = w->obs_out + (size_t)ch * 8u;
        oo[0] = (float)re2;
        oo[1] = (float)rg2;
        oo[2] = (float)t_kin;
        oo[3] = u_pot;
        oo[4] = (float)e_tot;
        oo[5] = (float)p_vir;
        oo[6] = (float)sxy;
        oo[7] = u_bond;
        for (int k = 0; k < 8; k++) {
            if (!isfinite(oo[k])) lerr |= PL_ST_NONFINITE;
        }
        if (w->stress_out != NULL) {
            float *so = w->stress_out + (size_t)ch * 6u;
            so[0] = (float)sxx;
            so[1] = (float)syy;
            so[2] = (float)szz;
            so[3] = (float)sxy;
            so[4] = (float)sxz;
            so[5] = (float)syz;
            for (int k = 0; k < 6; k++) {
                if (!isfinite(so[k])) lerr |= PL_ST_NONFINITE;
            }
        }
        if (w->want_stats) {
            l_tot += re2;
            l_aux += rg2;
            for (uint32_t j = 0u; j < nb * 3u; j++) {
                double av = fabs((double)po[j]);
                if (av > l_pk) l_pk = av;
                ssq_add_d(&l_sc, &l_ss, (double)po[j]);
            }
        }
    }

    pl_scratch_free(frc, f_slot);
    pl_scratch_free(cell_head, ch_slot);
    pl_scratch_free(cell_next, cn_slot);
    if (lerr != 0u) atomic_fetch_or(&w->err, lerr);
    if (w->want_stats) {
        w->tot_part[tid] = l_tot;
        w->aux_part[tid] = l_aux;
        w->sc_part[tid] = l_sc;
        w->ss_part[tid] = l_ss;
        w->pk_part[tid] = l_pk;
    }
}

BM_POLYMER_HIDDEN bm_status bm_polymer_cpu_beadspring_range(
    const float *pos_in, const float *vel_in, float *pos_out, float *vel_out,
    float *obs_out, float *stress_out,
    const bm_polymer_beadspring_params *params, uint32_t c0, uint32_t c1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    if (c0 >= c1) return BM_OK;
    bs_worker_ctx w;
    memset(&w, 0, sizeof w);
    w.pos_in = pos_in;
    w.vel_in = vel_in;
    w.pos_out = pos_out;
    w.vel_out = vel_out;
    w.obs_out = obs_out;
    w.stress_out = stress_out;
    w.par = params;
    w.c0 = c0;
    w.c1 = c1;
    w.want_stats = (tot_out != NULL);
    atomic_init(&w.err, 0u);

    uint32_t nt = resolve_threads(params->threads, c1 - c0, 1u);
    pl_pool_run(bs_worker, &w, nt);
    bm_status st = flags_to_status(atomic_load(&w.err));
    if (st != BM_OK) return st;

    if (tot_out != NULL) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            tot += w.tot_part[t];
            aux += w.aux_part[t];
            if (w.pk_part[t] > pk) pk = w.pk_part[t];
            ssq_merge_d(&sc, &ss, w.sc_part[t], w.ss_part[t]);
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_polymer_beadspring_f32(
    const float *pos_in, const float *vel_in, float *pos_out, float *vel_out,
    float *obs_out, float *stress_out,
    const bm_polymer_beadspring_params *params, bm_polymer_info *info)
{
    bm_status st = bm_polymer_beadspring_params_check(params);
    if (st != BM_OK) return st;
    if (pos_in == NULL || vel_in == NULL || pos_out == NULL ||
        vel_out == NULL || obs_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nc = params->n_chains, nb = params->n_beads;
    const size_t bp = nc * nb * 3u * sizeof(float);
    const size_t bo = nc * 8u * sizeof(float);
    const size_t bs = nc * 6u * sizeof(float);
    const pl_ptr_range ins[2] = {{pos_in, bp}, {vel_in, bp}};
    const pl_ptr_range outs[4] = {
        {pos_out, bp},
        {vel_out, bp},
        {obs_out, bo},
        {stress_out, stress_out != NULL ? bs : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_polymer_cpu_beadspring_range(
        pos_in, vel_in, pos_out, vel_out, obs_out, stress_out, params, 0u,
        (uint32_t)nc, info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nc;
        info->iterations = params->n_steps;
        info->counts[0] = (uint32_t)nb;
        info->total_value = tot / (double)nc;
        info->aux_value = aux / (double)nc;
        info->output_rms =
            sc > 0.0 ? sc * sqrt(ss / ((double)nc * (double)nb * 3.0)) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: 2D/3D Self-Consistent Field Theory (SCFT) AB-Diblock Engine
// ---------------------------------------------------------------------------

static void scft_fft1d_c2c(float *re, float *im, uint32_t n, int inv,
                           const float *tw_re, const float *tw_im)
{
    // Bit-reversal permutation
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1;
        for (; (j & bit) != 0u; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const float sign = inv ? 1.0f : -1.0f;
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        uint32_t half = len >> 1;
        uint32_t step = n / len;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t k = 0u; k < half; k++) {
                float wr = tw_re[k * step];
                float wi = sign * tw_im[k * step];
                uint32_t u = i + k, v = u + half;
                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
            }
        }
    }
    if (inv) {
        float sc = 1.0f / (float)n;
        for (uint32_t i = 0u; i < n; i++) {
            re[i] *= sc;
            im[i] *= sc;
        }
    }
}

static void scft_r2c_1d(const float *x, float *out_re, float *out_im,
                        uint32_t n, float *tmp_re, float *tmp_im,
                        const float *tw_m_re, const float *tw_m_im,
                        const float *tw_h_re, const float *tw_h_im)
{
    uint32_t m = n >> 1;
    for (uint32_t k = 0u; k < m; k++) {
        tmp_re[k] = x[2u * k + 0u];
        tmp_im[k] = x[2u * k + 1u];
    }
    scft_fft1d_c2c(tmp_re, tmp_im, m, 0, tw_m_re, tw_m_im);
    out_re[0] = tmp_re[0] + tmp_im[0];
    out_im[0] = 0.0f;
    out_re[m] = tmp_re[0] - tmp_im[0];
    out_im[m] = 0.0f;
    for (uint32_t k = 1u; k < m; k++) {
        uint32_t mk = m - k;
        float ar = 0.5f * (tmp_re[k] + tmp_re[mk]);
        float ai = 0.5f * (tmp_im[k] - tmp_im[mk]);
        float br = 0.5f * (tmp_im[k] + tmp_im[mk]);
        float bi = -0.5f * (tmp_re[k] - tmp_re[mk]);
        float wr = tw_h_re[k], wi = -tw_h_im[k];
        float wbr = wr * br - wi * bi;
        float wbi = wr * bi + wi * br;
        out_re[k] = ar + wbr;
        out_im[k] = ai + wbi;
    }
}

static void scft_c2r_1d(const float *in_re, const float *in_im, float *x,
                        uint32_t n, float *tmp_re, float *tmp_im,
                        const float *tw_m_re, const float *tw_m_im,
                        const float *tw_h_re, const float *tw_h_im)
{
    uint32_t m = n >> 1;
    tmp_re[0] = 0.5f * (in_re[0] + in_re[m]);
    tmp_im[0] = 0.5f * (in_re[0] - in_re[m]);
    for (uint32_t k = 1u; k < m; k++) {
        uint32_t mk = m - k;
        float xr = in_re[k], xi = in_im[k];
        float yr = in_re[mk], yi = -in_im[mk];
        float er = 0.5f * (xr + yr);
        float ei = 0.5f * (xi + yi);
        float dr = 0.5f * (xr - yr);
        float di = 0.5f * (xi - yi);
        // i * e^{+i 2pi k / n} * (dr + i di)
        float wr = tw_h_re[k], wi = tw_h_im[k];
        float or_ = wr * dr - wi * di;
        float oi_ = wr * di + wi * dr;
        tmp_re[k] = er - oi_;
        tmp_im[k] = ei + or_;
    }
    scft_fft1d_c2c(tmp_re, tmp_im, m, 1, tw_m_re, tw_m_im);
    for (uint32_t k = 0u; k < m; k++) {
        x[2u * k + 0u] = tmp_re[k];
        x[2u * k + 1u] = tmp_im[k];
    }
}

typedef struct scft_cpu_ws {
    uint32_t nx, ny, nz, nh;
    float *q_hat_re, *q_hat_im;
    const float *in_q, *exp_w, *kern_k;
    float *out_q;
    const float *tw_xm_re, *tw_xm_im, *tw_xh_re, *tw_xh_im;
    const float *tw_y_re, *tw_y_im;
    const float *tw_z_re, *tw_z_im;
} scft_cpu_ws;

static void scft_x_r2c_worker(void *raw, uint32_t tid, uint32_t parts)
{
    scft_cpu_ws *w = (scft_cpu_ws *)raw;
    uint32_t nrows = w->ny * w->nz;
    uint32_t r0 = (uint32_t)(((uint64_t)nrows * tid) / parts);
    uint32_t r1 = (uint32_t)(((uint64_t)nrows * (tid + 1u)) / parts);
    float row_buf[BM_POLYMER_MAX_SCFT_N];
    float tr[BM_POLYMER_MAX_SCFT_N / 2u], ti[BM_POLYMER_MAX_SCFT_N / 2u];
    for (uint32_t r = r0; r < r1; r++) {
        const float *qi = w->in_q + (size_t)r * w->nx;
        const float *ew = w->exp_w + (size_t)r * w->nx;
        for (uint32_t x = 0u; x < w->nx; x++) row_buf[x] = qi[x] * ew[x];
        scft_r2c_1d(row_buf, w->q_hat_re + (size_t)r * w->nh,
                    w->q_hat_im + (size_t)r * w->nh, w->nx, tr, ti,
                    w->tw_xm_re, w->tw_xm_im, w->tw_xh_re, w->tw_xh_im);
    }
}

static void scft_y_diff_2d_worker(void *raw, uint32_t tid, uint32_t parts)
{
    scft_cpu_ws *w = (scft_cpu_ws *)raw;
    uint32_t c0 = (uint32_t)(((uint64_t)w->nh * tid) / parts);
    uint32_t c1 = (uint32_t)(((uint64_t)w->nh * (tid + 1u)) / parts);
    float cr[BM_POLYMER_MAX_SCFT_N], ci[BM_POLYMER_MAX_SCFT_N];
    for (uint32_t kx = c0; kx < c1; kx++) {
        for (uint32_t y = 0u; y < w->ny; y++) {
            size_t idx = (size_t)y * w->nh + kx;
            cr[y] = w->q_hat_re[idx];
            ci[y] = w->q_hat_im[idx];
        }
        scft_fft1d_c2c(cr, ci, w->ny, 0, w->tw_y_re, w->tw_y_im);
        for (uint32_t ky = 0u; ky < w->ny; ky++) {
            float kv = w->kern_k[(size_t)ky * w->nh + kx];
            cr[ky] *= kv;
            ci[ky] *= kv;
        }
        scft_fft1d_c2c(cr, ci, w->ny, 1, w->tw_y_re, w->tw_y_im);
        for (uint32_t y = 0u; y < w->ny; y++) {
            size_t idx = (size_t)y * w->nh + kx;
            w->q_hat_re[idx] = cr[y];
            w->q_hat_im[idx] = ci[y];
        }
    }
}

static void scft_y_fft_3d_worker(void *raw, uint32_t tid, uint32_t parts)
{
    scft_cpu_ws *w = (scft_cpu_ws *)raw;
    int inv = (w->out_q != NULL) ? 1 : 0;
    uint32_t ncols = w->nz * w->nh;
    uint32_t c0 = (uint32_t)(((uint64_t)ncols * tid) / parts);
    uint32_t c1 = (uint32_t)(((uint64_t)ncols * (tid + 1u)) / parts);
    float cr[BM_POLYMER_MAX_SCFT_N], ci[BM_POLYMER_MAX_SCFT_N];
    for (uint32_t c = c0; c < c1; c++) {
        uint32_t z = c / w->nh, kx = c % w->nh;
        size_t base = (size_t)z * w->ny * w->nh + kx;
        for (uint32_t y = 0u; y < w->ny; y++) {
            cr[y] = w->q_hat_re[base + (size_t)y * w->nh];
            ci[y] = w->q_hat_im[base + (size_t)y * w->nh];
        }
        scft_fft1d_c2c(cr, ci, w->ny, inv, w->tw_y_re, w->tw_y_im);
        for (uint32_t y = 0u; y < w->ny; y++) {
            w->q_hat_re[base + (size_t)y * w->nh] = cr[y];
            w->q_hat_im[base + (size_t)y * w->nh] = ci[y];
        }
    }
}

static void scft_z_diff_3d_worker(void *raw, uint32_t tid, uint32_t parts)
{
    scft_cpu_ws *w = (scft_cpu_ws *)raw;
    uint32_t np = w->ny * w->nh;
    uint32_t p0 = (uint32_t)(((uint64_t)np * tid) / parts);
    uint32_t p1 = (uint32_t)(((uint64_t)np * (tid + 1u)) / parts);
    float cr[BM_POLYMER_MAX_SCFT_NZ], ci[BM_POLYMER_MAX_SCFT_NZ];
    const size_t z_stride = (size_t)w->ny * w->nh;
    for (uint32_t p = p0; p < p1; p++) {
        for (uint32_t z = 0u; z < w->nz; z++) {
            cr[z] = w->q_hat_re[(size_t)z * z_stride + p];
            ci[z] = w->q_hat_im[(size_t)z * z_stride + p];
        }
        scft_fft1d_c2c(cr, ci, w->nz, 0, w->tw_z_re, w->tw_z_im);
        for (uint32_t kz = 0u; kz < w->nz; kz++) {
            float kv = w->kern_k[(size_t)kz * z_stride + p];
            cr[kz] *= kv;
            ci[kz] *= kv;
        }
        scft_fft1d_c2c(cr, ci, w->nz, 1, w->tw_z_re, w->tw_z_im);
        for (uint32_t z = 0u; z < w->nz; z++) {
            w->q_hat_re[(size_t)z * z_stride + p] = cr[z];
            w->q_hat_im[(size_t)z * z_stride + p] = ci[z];
        }
    }
}

static void scft_x_c2r_worker(void *raw, uint32_t tid, uint32_t parts)
{
    scft_cpu_ws *w = (scft_cpu_ws *)raw;
    uint32_t nrows = w->ny * w->nz;
    uint32_t r0 = (uint32_t)(((uint64_t)nrows * tid) / parts);
    uint32_t r1 = (uint32_t)(((uint64_t)nrows * (tid + 1u)) / parts);
    float row_buf[BM_POLYMER_MAX_SCFT_N];
    float tr[BM_POLYMER_MAX_SCFT_N / 2u], ti[BM_POLYMER_MAX_SCFT_N / 2u];
    for (uint32_t r = r0; r < r1; r++) {
        scft_c2r_1d(w->q_hat_re + (size_t)r * w->nh,
                    w->q_hat_im + (size_t)r * w->nh, row_buf, w->nx, tr, ti,
                    w->tw_xm_re, w->tw_xm_im, w->tw_xh_re, w->tw_xh_im);
        const float *ew = w->exp_w + (size_t)r * w->nx;
        float *qo = w->out_q + (size_t)r * w->nx;
        for (uint32_t x = 0u; x < w->nx; x++) qo[x] = row_buf[x] * ew[x];
    }
}

static void scft_step_bch(scft_cpu_ws *ws, const float *q_in, float *q_out,
                          const float *exp_w, const float *kern_k, uint32_t nt)
{
    ws->in_q = q_in;
    ws->exp_w = exp_w;
    ws->kern_k = kern_k;
    ws->out_q = NULL;
    pl_pool_run(scft_x_r2c_worker, ws, nt);
    if (ws->nz == 1u) {
        pl_pool_run(scft_y_diff_2d_worker, ws, nt);
    } else {
        ws->out_q = NULL; // forward Y
        pl_pool_run(scft_y_fft_3d_worker, ws, nt);
        pl_pool_run(scft_z_diff_3d_worker, ws, nt);
        ws->out_q = q_out; // non-NULL signals inverse Y
        pl_pool_run(scft_y_fft_3d_worker, ws, nt);
    }
    ws->out_q = q_out;
    pl_pool_run(scft_x_c2r_worker, ws, nt);
}

static int solve_small_sym_d(int m, const double *A_in, const double *b_in,
                             double *x_out)
{
    double A[8 * 8], b[8];
    double tr = 0.0;
    for (int i = 0; i < m; i++) {
        b[i] = b_in[i];
        tr += fabs(A_in[i * m + i]);
        for (int j = 0; j < m; j++) A[i * m + j] = A_in[i * m + j];
    }
    double reg = 1e-6 * fmax(tr / (double)m, 1e-12);
    for (int i = 0; i < m; i++) A[i * m + i] += reg;

    for (int k = 0; k < m; k++) {
        int piv = k;
        double mx = fabs(A[k * m + k]);
        for (int i = k + 1; i < m; i++) {
            double v = fabs(A[i * m + k]);
            if (v > mx) { mx = v; piv = i; }
        }
        if (!(mx > 1e-30) || !isfinite(mx)) return 0;
        if (piv != k) {
            for (int j = k; j < m; j++) {
                double t = A[k * m + j];
                A[k * m + j] = A[piv * m + j];
                A[piv * m + j] = t;
            }
            double tb = b[k]; b[k] = b[piv]; b[piv] = tb;
        }
        double inv = 1.0 / A[k * m + k];
        for (int i = k + 1; i < m; i++) {
            double f = A[i * m + k] * inv;
            for (int j = k + 1; j < m; j++) A[i * m + j] -= f * A[k * m + j];
            b[i] -= f * b[k];
        }
    }
    double sum_x = 0.0;
    for (int i = m - 1; i >= 0; i--) {
        double s = b[i];
        for (int j = i + 1; j < m; j++) s -= A[i * m + j] * x_out[j];
        x_out[i] = s / A[i * m + i];
        if (!isfinite(x_out[i]) || fabs(x_out[i]) > 200.0) return 0;
        sum_x += x_out[i];
    }
    // Reject backward extrapolation toward an unstable fixed point (1 - sum c <= 0)
    if (sum_x > 0.95) return 0;
    return 1;
}

bm_status bm_cpu_polymer_scft_f32(const float *wa_in, const float *wb_in,
                                  float *wa_out, float *wb_out,
                                  float *phi_a_out, float *phi_b_out,
                                  float *metrics_out,
                                  const bm_polymer_scft_params *params,
                                  bm_polymer_info *info)
{
    bm_status st = bm_polymer_scft_params_check(params);
    if (st != BM_OK) return st;
    if (wa_in == NULL || wb_in == NULL || wa_out == NULL || wb_out == NULL ||
        phi_a_out == NULL || phi_b_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    const size_t ngrid = (size_t)nx * ny * nz;
    const size_t bg = ngrid * sizeof(float);
    const size_t bm_b = 8u * sizeof(float);
    const pl_ptr_range ins[2] = {{wa_in, bg}, {wb_in, bg}};
    const pl_ptr_range outs[5] = {
        {wa_out, bg},
        {wb_out, bg},
        {phi_a_out, bg},
        {phi_b_out, bg},
        {metrics_out, metrics_out != NULL ? bm_b : 0u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;
    if (!scan_finite_f32(wa_in, ngrid) || !scan_finite_f32(wb_in, ngrid)) {
        return BM_ERR_NONFINITE;
    }

    uint32_t na = 0u, nb = 0u;
    bm_polymer_scft_split_ns(params->n_s, params->f_a, &na, &nb);
    const uint32_t ns = params->n_s;
    const float dsa = params->f_a / (float)na;
    const float dsb = (1.0f - params->f_a) / (float)nb;
    const uint32_t nh = (nx >> 1) + 1u;
    const size_t nhat = (size_t)nz * ny * nh;
    const uint32_t am = params->anderson_m;

    // Precompute twiddles & spectral diffusion kernels
    float tw_xm_re[BM_POLYMER_MAX_SCFT_N / 2u], tw_xm_im[BM_POLYMER_MAX_SCFT_N / 2u];
    float tw_xh_re[BM_POLYMER_MAX_SCFT_N / 2u], tw_xh_im[BM_POLYMER_MAX_SCFT_N / 2u];
    float tw_y_re[BM_POLYMER_MAX_SCFT_N], tw_y_im[BM_POLYMER_MAX_SCFT_N];
    float tw_z_re[BM_POLYMER_MAX_SCFT_NZ], tw_z_im[BM_POLYMER_MAX_SCFT_NZ];
    for (uint32_t k = 0u; k < (nx >> 1); k++) {
        double a1 = PL_TWO_PI * (double)k / (double)(nx >> 1);
        tw_xm_re[k] = (float)cos(a1);
        tw_xm_im[k] = (float)sin(a1);
        double a2 = PL_TWO_PI * (double)k / (double)nx;
        tw_xh_re[k] = (float)cos(a2);
        tw_xh_im[k] = (float)sin(a2);
    }
    for (uint32_t k = 0u; k < ny; k++) {
        double a = PL_TWO_PI * (double)k / (double)ny;
        tw_y_re[k] = (float)cos(a);
        tw_y_im[k] = (float)sin(a);
    }
    for (uint32_t k = 0u; k < nz; k++) {
        double a = PL_TWO_PI * (double)k / (double)nz;
        tw_z_re[k] = (float)cos(a);
        tw_z_im[k] = (float)sin(a);
    }

    int sl[12];
    for (int i = 0; i < 12; i++) sl[i] = -1;
    float *q_traj = (float *)pl_scratch_alloc((size_t)(ns + 1u) * ngrid * sizeof(float), &sl[0]);
    float *qd_a = (float *)pl_scratch_alloc(ngrid * sizeof(float), &sl[1]);
    float *qd_b = (float *)pl_scratch_alloc(ngrid * sizeof(float), &sl[2]);
    float *q_hat_re = (float *)pl_scratch_alloc(nhat * sizeof(float), &sl[3]);
    float *q_hat_im = (float *)pl_scratch_alloc(nhat * sizeof(float), &sl[4]);
    float *kern_a = (float *)pl_scratch_alloc(nhat * sizeof(float), &sl[5]);
    float *kern_b = (float *)pl_scratch_alloc(nhat * sizeof(float), &sl[6]);
    float *exp_wa = (float *)pl_scratch_alloc(ngrid * sizeof(float), &sl[7]);
    float *exp_wb = (float *)pl_scratch_alloc(ngrid * sizeof(float), &sl[8]);
    float *wp = (float *)pl_scratch_alloc(ngrid * sizeof(float), &sl[9]);
    float *wm = (float *)pl_scratch_alloc(ngrid * sizeof(float), &sl[10]);
    size_t hist_floats = (am > 0u) ? ((size_t)am * 4u * ngrid + 2u * ngrid) : 16u;
    float *hist = (float *)pl_scratch_alloc(hist_floats * sizeof(float), &sl[11]);

    if (!q_traj || !qd_a || !qd_b || !q_hat_re || !q_hat_im || !kern_a ||
        !kern_b || !exp_wa || !exp_wb || !wp || !wm || !hist) {
        pl_scratch_free(q_traj, sl[0]);
        pl_scratch_free(qd_a, sl[1]);
        pl_scratch_free(qd_b, sl[2]);
        pl_scratch_free(q_hat_re, sl[3]);
        pl_scratch_free(q_hat_im, sl[4]);
        pl_scratch_free(kern_a, sl[5]);
        pl_scratch_free(kern_b, sl[6]);
        pl_scratch_free(exp_wa, sl[7]);
        pl_scratch_free(exp_wb, sl[8]);
        pl_scratch_free(wp, sl[9]);
        pl_scratch_free(wm, sl[10]);
        pl_scratch_free(hist, sl[11]);
        return BM_ERR_MEMORY;
    }

    const double dkx = PL_TWO_PI / (double)params->lx;
    const double dky = PL_TWO_PI / (double)params->ly;
    const double dkz = (nz > 1u) ? (PL_TWO_PI / (double)params->lz) : 0.0;
    for (uint32_t kz = 0u; kz < nz; kz++) {
        int iz = (kz <= (nz >> 1)) ? (int)kz : (int)kz - (int)nz;
        double kz2 = (double)iz * dkz * (double)iz * dkz;
        for (uint32_t ky = 0u; ky < ny; ky++) {
            int iy = (ky <= (ny >> 1)) ? (int)ky : (int)ky - (int)ny;
            double ky2 = (double)iy * dky * (double)iy * dky;
            for (uint32_t kx = 0u; kx < nh; kx++) {
                double kx2 = (double)kx * dkx * (double)kx * dkx;
                double k2 = kx2 + ky2 + kz2;
                double arg_a = (double)dsa * (double)params->rg2 * k2;
                double arg_b = (double)dsb * (double)params->rg2 * k2;
                size_t idx = ((size_t)kz * ny + ky) * nh + kx;
                kern_a[idx] = (arg_a > 88.0) ? 0.0f : (float)exp(-arg_a);
                kern_b[idx] = (arg_b > 88.0) ? 0.0f : (float)exp(-arg_b);
            }
        }
    }

    scft_cpu_ws ws;
    memset(&ws, 0, sizeof ws);
    ws.nx = nx; ws.ny = ny; ws.nz = nz; ws.nh = nh;
    ws.q_hat_re = q_hat_re; ws.q_hat_im = q_hat_im;
    ws.tw_xm_re = tw_xm_re; ws.tw_xm_im = tw_xm_im;
    ws.tw_xh_re = tw_xh_re; ws.tw_xh_im = tw_xh_im;
    ws.tw_y_re = tw_y_re; ws.tw_y_im = tw_y_im;
    ws.tw_z_re = tw_z_re; ws.tw_z_im = tw_z_im;

    const uint32_t nt = resolve_threads(params->threads, ny * nz, 2u);
    for (size_t i = 0u; i < ngrid; i++) {
        wp[i] = 0.5f * (wa_in[i] + wb_in[i]);
        wm[i] = 0.5f * (wb_in[i] - wa_in[i]);
    }

    float *dp_cur = (am > 0u) ? (hist + (size_t)am * 4u * ngrid) : NULL;
    float *dm_cur = (am > 0u) ? (dp_cur + ngrid) : NULL;
    uint32_t hist_count = 0u;
    uint32_t iters_done = 0u;
    double last_Q = 1.0, last_F = 0.0, last_incomp = 0.0, last_rms = 0.0;
    double prev_rms = INFINITY;
    double last_ma = 0.0, last_mb = 0.0, last_adj = 0.0;
    const double f_hom =
        (double)params->chi_n * (double)params->f_a * (1.0 - (double)params->f_a);
    bm_status res_st = BM_OK;

    for (uint32_t it = 0u; it < params->n_iters; it++) {
        iters_done = it + 1u;
        // Gauge-center w_+ internally for overflow-free Boltzmann factors
        double mean_wp = 0.0;
        for (size_t i = 0u; i < ngrid; i++) mean_wp += (double)wp[i];
        mean_wp /= (double)ngrid;
        if (!isfinite(mean_wp)) { res_st = BM_ERR_NONFINITE; break; }

        for (size_t i = 0u; i < ngrid; i++) {
            float wa_eff = (wp[i] - (float)mean_wp) - wm[i];
            float wb_eff = (wp[i] - (float)mean_wp) + wm[i];
            float ea = -0.5f * dsa * wa_eff;
            float eb = -0.5f * dsb * wb_eff;
            if (!isfinite(ea) || !isfinite(eb) || ea > 85.0f || eb > 85.0f) {
                res_st = BM_ERR_NONFINITE;
                break;
            }
            exp_wa[i] = (ea < -88.0f) ? 0.0f : expf(ea);
            exp_wb[i] = (eb < -88.0f) ? 0.0f : expf(eb);
            q_traj[i] = 1.0f;
        }
        if (res_st != BM_OK) break;

        // Forward propagator q(r, s): k = 0..na-1 (A), na..ns-1 (B)
        for (uint32_t k = 0u; k < na; k++) {
            scft_step_bch(&ws, q_traj + (size_t)k * ngrid,
                          q_traj + (size_t)(k + 1u) * ngrid, exp_wa, kern_a, nt);
        }
        for (uint32_t k = na; k < ns; k++) {
            scft_step_bch(&ws, q_traj + (size_t)k * ngrid,
                          q_traj + (size_t)(k + 1u) * ngrid, exp_wb, kern_b, nt);
        }

        // Partition function Q_eff = (1/V) sum q(r, 1)
        double q_sum = 0.0;
        const float *q_end = q_traj + (size_t)ns * ngrid;
        for (size_t i = 0u; i < ngrid; i++) {
            if (!isfinite(q_end[i])) { res_st = BM_ERR_NONFINITE; break; }
            q_sum += (double)q_end[i];
        }
        if (res_st != BM_OK) break;
        double Q_eff = q_sum / (double)ngrid;
        if (!isfinite(Q_eff)) { res_st = BM_ERR_NONFINITE; break; }
        if (!(Q_eff >= (double)FLT_MIN)) { res_st = BM_ERR_RANGE; break; }

        // Backward propagator q_dag(r, s') + in-flight Simpson density integration
        for (size_t i = 0u; i < ngrid; i++) {
            qd_a[i] = 1.0f;
            phi_a_out[i] = 0.0f;
            phi_b_out[i] = 0.0f;
        }
        double max_adj = 0.0;
        float *qd_cur = qd_a, *qd_nxt = qd_b;
        for (uint32_t kp = 0u; kp <= ns; kp++) {
            uint32_t k = ns - kp;
            const float *qk = q_traj + (size_t)k * ngrid;
            double qk_sum = 0.0;
            // Simpson weights for A (k in 0..na) and B (k in na..ns)
            float w_a = 0.0f, w_b = 0.0f;
            if (k <= na) {
                float mult = (k == 0u || k == na) ? 1.0f : ((k & 1u) ? 4.0f : 2.0f);
                w_a = (dsa / 3.0f) * mult;
            }
            if (k >= na) {
                uint32_t kb = k - na;
                float mult = (kb == 0u || kb == nb) ? 1.0f : ((kb & 1u) ? 4.0f : 2.0f);
                w_b = (dsb / 3.0f) * mult;
            }
            for (size_t i = 0u; i < ngrid; i++) {
                float prod = qk[i] * qd_cur[i];
                qk_sum += (double)prod;
                if (w_a > 0.0f) phi_a_out[i] += w_a * prod;
                if (w_b > 0.0f) phi_b_out[i] += w_b * prod;
            }
            double qk_avg = qk_sum / (double)ngrid;
            double aerr = fabs(qk_avg - Q_eff) / Q_eff;
            if (aerr > max_adj) max_adj = aerr;

            if (kp < ns) {
                if (kp < nb) {
                    scft_step_bch(&ws, qd_cur, qd_nxt, exp_wb, kern_b, nt);
                } else {
                    scft_step_bch(&ws, qd_cur, qd_nxt, exp_wa, kern_a, nt);
                }
                float *tmp = qd_cur; qd_cur = qd_nxt; qd_nxt = tmp;
            }
        }

        // Normalize densities and compute free energy + saddle residuals
        const float inv_Q = (float)(1.0 / Q_eff);
        double f_int = 0.0, ma = 0.0, mb = 0.0, max_inc = 0.0, sum_r2 = 0.0;
        const float half_chi = 0.5f * params->chi_n;
        for (size_t i = 0u; i < ngrid; i++) {
            float pa = phi_a_out[i] * inv_Q;
            float pb = phi_b_out[i] * inv_Q;
            if (!isfinite(pa) || !isfinite(pb)) { res_st = BM_ERR_NONFINITE; break; }
            phi_a_out[i] = pa;
            phi_b_out[i] = pb;
            ma += (double)pa;
            mb += (double)pb;
            float wa_eff = (wp[i] - (float)mean_wp) - wm[i];
            float wb_eff = (wp[i] - (float)mean_wp) + wm[i];
            f_int += (double)params->chi_n * (double)pa * (double)pb -
                     (double)wa_eff * (double)pa - (double)wb_eff * (double)pb;
            float dp = pa + pb - 1.0f;
            float dm = half_chi * (pa - pb) - wm[i];
            double adp = fabs((double)dp);
            if (adp > max_inc) max_inc = adp;
            sum_r2 += (double)dp * (double)dp + (double)dm * (double)dm;
            if (am > 0u) {
                dp_cur[i] = dp;
                dm_cur[i] = dm;
            }
        }
        if (res_st != BM_OK) break;

        double ln_Q_full = log(Q_eff) - mean_wp;
        last_Q = (ln_Q_full < -88.0) ? 0.0 : ((ln_Q_full > 88.0) ? (double)FLT_MAX : exp(ln_Q_full));
        last_F = -log(Q_eff) + f_int / (double)ngrid;
        last_incomp = max_inc;
        last_rms = sqrt(sum_r2 / (2.0 * (double)ngrid));
        last_ma = ma / (double)ngrid;
        last_mb = mb / (double)ngrid;
        last_adj = max_adj;

        // Saddle-point update (Picard or safeguarded Anderson acceleration)
        // Flush Anderson history while residual is growing (escaping an
        // unstable saddle such as the homogeneous phase above Leibler ODT).
        if (am > 0u && it > 0u && last_rms > prev_rms) {
            hist_count = 0u;
        }
        prev_rms = last_rms;
        int converged = (params->tol > 0.0f && last_rms <= (double)params->tol &&
                         last_incomp <= (double)params->tol);
        if (am == 0u || hist_count == 0u) {
            if (am > 0u) {
                uint32_t slot = hist_count % am;
                float *hw = hist + (size_t)slot * 4u * ngrid;
                memcpy(hw + 0u * ngrid, wp, bg);
                memcpy(hw + 1u * ngrid, wm, bg);
                memcpy(hw + 2u * ngrid, dp_cur, bg);
                memcpy(hw + 3u * ngrid, dm_cur, bg);
                hist_count++;
            }
            if (!converged) {
                double new_mean_wp = 0.0;
                for (size_t i = 0u; i < ngrid; i++) {
                    float dp = phi_a_out[i] + phi_b_out[i] - 1.0f;
                    float dm = half_chi * (phi_a_out[i] - phi_b_out[i]) - wm[i];
                    wp[i] = (wp[i] - (float)mean_wp) + params->mix_plus * dp;
                    wm[i] = wm[i] + params->mix_minus * dm;
                    new_mean_wp += (double)wp[i];
                }
                float sh = (float)(new_mean_wp / (double)ngrid);
                for (size_t i = 0u; i < ngrid; i++) wp[i] -= sh;
            }
        } else {
            uint32_t m = hist_count < am ? hist_count : am;
            double U[8 * 8], rhs[8], coeff[8];
            for (uint32_t a = 0u; a < m; a++) {
                rhs[a] = 0.0;
                for (uint32_t b = 0u; b < m; b++) U[a * m + b] = 0.0;
            }
            for (uint32_t a = 0u; a < m; a++) {
                uint32_t sa = (hist_count - 1u - a) % am;
                const float *hda_p = hist + ((size_t)sa * 4u + 2u) * ngrid;
                const float *hda_m = hist + ((size_t)sa * 4u + 3u) * ngrid;
                double rv = 0.0;
                for (size_t i = 0u; i < ngrid; i++) {
                    double dpa = (double)dp_cur[i] - (double)hda_p[i];
                    double dma = (double)dm_cur[i] - (double)hda_m[i];
                    rv += dpa * (double)dp_cur[i] + dma * (double)dm_cur[i];
                }
                rhs[a] = rv;
                for (uint32_t b = a; b < m; b++) {
                    uint32_t sb = (hist_count - 1u - b) % am;
                    const float *hdb_p = hist + ((size_t)sb * 4u + 2u) * ngrid;
                    const float *hdb_m = hist + ((size_t)sb * 4u + 3u) * ngrid;
                    double uv = 0.0;
                    for (size_t i = 0u; i < ngrid; i++) {
                        double dpa = (double)dp_cur[i] - (double)hda_p[i];
                        double dma = (double)dm_cur[i] - (double)hda_m[i];
                        double dpb = (double)dp_cur[i] - (double)hdb_p[i];
                        double dmb = (double)dm_cur[i] - (double)hdb_m[i];
                        uv += dpa * dpb + dma * dmb;
                    }
                    U[a * m + b] = uv;
                    U[b * m + a] = uv;
                }
            }
            int ok = solve_small_sym_d((int)m, U, rhs, coeff);
            if (!ok) {
                for (uint32_t a = 0u; a < m; a++) coeff[a] = 0.0;
            }
            // Save current state before overwriting wp/wm
            uint32_t next_slot = hist_count % am;
            float *hw_save = hist + (size_t)next_slot * 4u * ngrid;
            // Compute accelerated update using old history first
            if (!converged) {
                double new_mean_wp = 0.0;
                for (size_t i = 0u; i < ngrid; i++) {
                    double wp_bar = (double)(wp[i] - (float)mean_wp);
                    double wm_bar = (double)wm[i];
                    double dp_bar = (double)dp_cur[i];
                    double dm_bar = (double)dm_cur[i];
                    double wp_cur_c = wp_bar;
                    for (uint32_t a = 0u; a < m; a++) {
                        uint32_t sa = (hist_count - 1u - a) % am;
                        const float *hs = hist + (size_t)sa * 4u * ngrid;
                        double ca = coeff[a];
                        wp_bar += ca * ((double)hs[0u * ngrid + i] - wp_cur_c);
                        wm_bar += ca * ((double)hs[1u * ngrid + i] - (double)wm[i]);
                        dp_bar += ca * ((double)hs[2u * ngrid + i] - (double)dp_cur[i]);
                        dm_bar += ca * ((double)hs[3u * ngrid + i] - (double)dm_cur[i]);
                    }
                    // Save centered pre-update fields into history ring
                    float wpn = (float)(wp_bar + (double)params->mix_plus * dp_bar);
                    float wmn = (float)(wm_bar + (double)params->mix_minus * dm_bar);
                    hw_save[0u * ngrid + i] = (float)wp_cur_c;
                    hw_save[1u * ngrid + i] = wm[i];
                    hw_save[2u * ngrid + i] = dp_cur[i];
                    hw_save[3u * ngrid + i] = dm_cur[i];
                    wp[i] = wpn;
                    wm[i] = wmn;
                    new_mean_wp += (double)wpn;
                }
                hist_count++;
                float sh = (float)(new_mean_wp / (double)ngrid);
                for (size_t i = 0u; i < ngrid; i++) wp[i] -= sh;
            }
        }
        if (converged) break;
    }

    if (res_st == BM_OK) {
        double sc = 0.0, ss = 0.0, pk = 0.0;
        for (size_t i = 0u; i < ngrid; i++) {
            wa_out[i] = wp[i] - wm[i];
            wb_out[i] = wp[i] + wm[i];
            if (!isfinite(wa_out[i]) || !isfinite(wb_out[i]) ||
                !isfinite(phi_a_out[i]) || !isfinite(phi_b_out[i])) {
                res_st = BM_ERR_NONFINITE;
                break;
            }
            if (info != NULL) {
                double av = fabs((double)phi_a_out[i]);
                if (av > pk) pk = av;
                ssq_add_d(&sc, &ss, (double)phi_a_out[i]);
            }
        }
        if (res_st == BM_OK && metrics_out != NULL) {
            metrics_out[0] = (float)last_Q;
            metrics_out[1] = (float)last_F;
            metrics_out[2] = (float)last_incomp;
            metrics_out[3] = (float)last_rms;
            metrics_out[4] = (float)last_ma;
            metrics_out[5] = (float)last_mb;
            metrics_out[6] = (float)last_adj;
            metrics_out[7] = (float)f_hom;
            for (int k = 0; k < 8; k++) {
                if (!isfinite(metrics_out[k])) res_st = BM_ERR_NONFINITE;
            }
        }
        if (res_st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = (uint32_t)ngrid;
            info->iterations = iters_done;
            info->counts[0] = na;
            info->counts[1] = nb;
            info->total_value = last_F;
            info->aux_value = last_incomp;
            info->output_rms =
                sc > 0.0 ? sc * sqrt(ss / (double)ngrid) : 0.0;
            info->output_peak = pk;
        }
    }

    pl_scratch_free(q_traj, sl[0]);
    pl_scratch_free(qd_a, sl[1]);
    pl_scratch_free(qd_b, sl[2]);
    pl_scratch_free(q_hat_re, sl[3]);
    pl_scratch_free(q_hat_im, sl[4]);
    pl_scratch_free(kern_a, sl[5]);
    pl_scratch_free(kern_b, sl[6]);
    pl_scratch_free(exp_wa, sl[7]);
    pl_scratch_free(exp_wb, sl[8]);
    pl_scratch_free(wp, sl[9]);
    pl_scratch_free(wm, sl[10]);
    pl_scratch_free(hist, sl[11]);
    return res_st;
}

// ---------------------------------------------------------------------------
// Pillar 3: Batched Multicomponent Flory-Huggins Phase-Equilibrium Engine
// ---------------------------------------------------------------------------

static void fh_eval_thermo_d(uint32_t m, const double *phi, const double *nch,
                             const double *chi, double *f_out, double *mu_out,
                             double *pi_osm_out)
{
    double f_ent = 0.0, f_int = 0.0, pi_lat = 0.0;
    double g[BM_POLYMER_MAX_FLORY_COMP];
    for (uint32_t i = 0u; i < m; i++) {
        double lp = log(phi[i]);
        double inv_n = 1.0 / nch[i];
        f_ent += phi[i] * inv_n * lp;
        double chi_p = 0.0;
        for (uint32_t j = 0u; j < m; j++) chi_p += chi[i * m + j] * phi[j];
        f_int += 0.5 * phi[i] * chi_p;
        g[i] = (1.0 + lp) * inv_n + chi_p;
        pi_lat += phi[i] * inv_n;
    }
    pi_lat += f_int;
    *f_out = f_ent + f_int;
    for (uint32_t i = 0u; i < m; i++) mu_out[i] = g[i] - pi_lat;
    *pi_osm_out = -mu_out[m - 1u];
}

// Symmetric Jacobi eigensolver for small d x d matrix (d = m - 1 <= 15).
// Returns minimum eigenvalue and writes corresponding normalized eigenvector.
static double fh_jacobi_min_eig_d(uint32_t d, const double *H_in,
                                  double *vmin_out)
{
    double A[15 * 15], V[15 * 15];
    for (uint32_t i = 0u; i < d; i++) {
        for (uint32_t j = 0u; j < d; j++) {
            A[i * d + j] = H_in[i * d + j];
            V[i * d + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    if (d == 1u) {
        vmin_out[0] = 1.0;
        return A[0];
    }
    for (int sweep = 0; sweep < 16; sweep++) {
        double off = 0.0;
        for (uint32_t p = 0u; p < d; p++) {
            for (uint32_t q = p + 1u; q < d; q++) {
                off += fabs(A[p * d + q]);
            }
        }
        if (off < 1e-13) break;
        for (uint32_t p = 0u; p < d; p++) {
            for (uint32_t q = p + 1u; q < d; q++) {
                double apq = A[p * d + q];
                if (fabs(apq) < 1e-15) continue;
                double app = A[p * d + p], aqq = A[q * d + q];
                double tau = 0.5 * (aqq - app) / apq;
                double t = (tau >= 0.0)
                               ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                               : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                A[p * d + p] = app - t * apq;
                A[q * d + q] = aqq + t * apq;
                A[p * d + q] = 0.0;
                A[q * d + p] = 0.0;
                for (uint32_t k = 0u; k < d; k++) {
                    if (k == p || k == q) continue;
                    double akp = A[k * d + p], akq = A[k * d + q];
                    A[k * d + p] = c * akp - s * akq;
                    A[p * d + k] = A[k * d + p];
                    A[k * d + q] = s * akp + c * akq;
                    A[q * d + k] = A[k * d + q];
                }
                for (uint32_t k = 0u; k < d; k++) {
                    double vkp = V[k * d + p], vkq = V[k * d + q];
                    V[k * d + p] = c * vkp - s * vkq;
                    V[k * d + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    uint32_t best = 0u;
    double lmin = A[0];
    for (uint32_t i = 1u; i < d; i++) {
        if (A[i * d + i] < lmin) {
            lmin = A[i * d + i];
            best = i;
        }
    }
    for (uint32_t i = 0u; i < d; i++) vmin_out[i] = V[i * d + best];
    return lmin;
}

static int fh_chol_solve_d(uint32_t m, const double *H_in, const double *g_in,
                           double *step_out)
{
    // Symmetric diagonally equilibrated modified Cholesky: H_tilde_ij = D_i H_ij D_j
    double L[BM_POLYMER_MAX_FLORY_COMP * BM_POLYMER_MAX_FLORY_COMP];
    double D[BM_POLYMER_MAX_FLORY_COMP];
    for (uint32_t i = 0u; i < m; i++) {
        D[i] = 1.0 / sqrt(fmax(fabs(H_in[i * m + i]), 1e-12));
    }
    double shift = 0.0;
    int ok = 0;
    for (int attempt = 0; attempt < 16; attempt++) {
        ok = 1;
        for (uint32_t i = 0u; i < m; i++) {
            for (uint32_t j = 0u; j <= i; j++) {
                double s = H_in[i * m + j] * D[i] * D[j] + ((i == j) ? shift : 0.0);
                for (uint32_t k = 0u; k < j; k++) s -= L[i * m + k] * L[j * m + k];
                if (i == j) {
                    if (!(s > 1e-12) || !isfinite(s)) { ok = 0; break; }
                    L[i * m + i] = sqrt(s);
                } else {
                    L[i * m + j] = s / L[j * m + j];
                }
            }
            if (!ok) break;
        }
        if (ok) break;
        shift = (shift == 0.0) ? 1e-6 : shift * 8.0;
    }
    if (!ok) return 0;
    double y[BM_POLYMER_MAX_FLORY_COMP];
    for (uint32_t i = 0u; i < m; i++) {
        double s = -g_in[i] * D[i];
        for (uint32_t k = 0u; k < i; k++) s -= L[i * m + k] * y[k];
        y[i] = s / L[i * m + i];
    }
    for (int i = (int)m - 1; i >= 0; i--) {
        double s = y[i];
        for (uint32_t k = (uint32_t)i + 1u; k < m; k++) s -= L[k * m + (uint32_t)i] * step_out[k];
        step_out[i] = s / L[(uint32_t)i * m + (uint32_t)i];
        if (!isfinite(step_out[i])) return 0;
    }
    for (uint32_t i = 0u; i < m; i++) {
        step_out[i] *= D[i];
        if (!isfinite(step_out[i])) return 0;
    }
    return 1;
}

static void fh_build_M_block_d(uint32_t m, const double *phi, const double *nch,
                               const double *chi, double scale, double *H_acc)
{
    // H_acc += scale * (I - 1 phi^T)^T F (I - 1 phi^T), F_{ab} = d_{ab}/(N_a phi_a) + chi_{ab}
    double Fp[BM_POLYMER_MAX_FLORY_COMP];
    double pFp = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        double s = 1.0 / nch[i];
        for (uint32_t j = 0u; j < m; j++) s += chi[i * m + j] * phi[j];
        Fp[i] = s;
        pFp += phi[i] * s;
    }
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < m; j++) {
            double fij = ((i == j) ? (1.0 / (nch[i] * phi[i])) : 0.0) + chi[i * m + j];
            double mij = fij - Fp[i] - Fp[j] + pFp;
            H_acc[i * m + j] += scale * mij;
        }
    }
}

static uint32_t fh_solve_one(uint32_t m, const float *phi_f, const float *nch_f,
                             const float *chi_f, uint32_t max_iters, float tol,
                             float *thermo_out, float *mu_out,
                             float *phi_a_out, float *phi_b_out,
                             float *hess_out, int *two_ph_flag)
{
    double phi0[BM_POLYMER_MAX_FLORY_COMP], nch[BM_POLYMER_MAX_FLORY_COMP];
    double chi[BM_POLYMER_MAX_FLORY_COMP * BM_POLYMER_MAX_FLORY_COMP];
    double phi_sum = 0.0;
    uint32_t err = 0u;
    for (uint32_t i = 0u; i < m; i++) {
        float pv = phi_f[i], nv = nch_f[i];
        if (!isfinite(pv) || !isfinite(nv)) err |= PL_ST_NONFINITE;
        else if (!check_pos_f32(pv) || !check_pos_f32(nv)) err |= PL_ST_RANGE;
        phi0[i] = (double)pv;
        nch[i] = (double)nv;
        phi_sum += phi0[i];
    }
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < m; j++) {
            float cv = chi_f[i * m + j];
            if (!isfinite(cv)) err |= PL_ST_NONFINITE;
            chi[i * m + j] = (double)cv;
        }
    }
    if (err != 0u) return err;
    if (fabs(phi_sum - 1.0) > 1e-2) return PL_ST_RANGE;
    for (uint32_t i = 0u; i < m; i++) {
        phi0[i] /= phi_sum;
        if (!(phi0[i] >= (double)FLT_MIN)) return PL_ST_RANGE;
        if (fabs(chi[i * m + i]) > 1e-4) return PL_ST_RANGE;
        for (uint32_t j = i + 1u; j < m; j++) {
            if (fabs(chi[i * m + j] - chi[j * m + i]) > 1e-4 * (1.0 + fabs(chi[i * m + j]))) {
                return PL_ST_RANGE;
            }
            double avg = 0.5 * (chi[i * m + j] + chi[j * m + i]);
            chi[i * m + j] = avg;
            chi[j * m + i] = avg;
        }
    }

    double f1 = 0.0, pi_osm = 0.0, mu1[BM_POLYMER_MAX_FLORY_COMP];
    fh_eval_thermo_d(m, phi0, nch, chi, &f1, mu1, &pi_osm);
    if (!isfinite(f1) || !isfinite(pi_osm)) return PL_ST_NONFINITE;

    // Build exact (m-1) x (m-1) reduced Hessian on the simplex
    const uint32_t d = m - 1u;
    double Hred[15 * 15], vmin_red[15];
    double inv_nm = 1.0 / (nch[d] * phi0[d]);
    for (uint32_t i = 0u; i < d; i++) {
        for (uint32_t j = 0u; j < d; j++) {
            double hij = ((i == j) ? (1.0 / (nch[i] * phi0[i])) : 0.0) +
                         inv_nm + chi[i * m + j] - chi[i * m + d] - chi[j * m + d];
            Hred[i * d + j] = hij;
            if (hess_out != NULL) {
                hess_out[i * d + j] = (float)hij;
                if (!isfinite(hess_out[i * d + j])) err |= PL_ST_NONFINITE;
            }
        }
    }
    if (err != 0u) return err;

    double lmin = fh_jacobi_min_eig_d(d, Hred, vmin_red);
    if (!isfinite(lmin)) return PL_ST_NONFINITE;

    // Lift vmin_red to full M-component zero-sum perturbation vector vfull
    double vfull[BM_POLYMER_MAX_FLORY_COMP];
    double vs = 0.0, vmax = 0.0;
    for (uint32_t i = 0u; i < d; i++) {
        vfull[i] = vmin_red[i];
        vs += vmin_red[i];
    }
    vfull[d] = -vs;
    for (uint32_t i = 0u; i < m; i++) {
        if (fabs(vfull[i]) > vmax) vmax = fabs(vfull[i]);
    }
    if (vmax > 0.0) {
        for (uint32_t i = 0u; i < m; i++) vfull[i] /= vmax;
    }

    // Generate candidate two-phase initial splits x_i = theta * phi_alpha_i in (0, phi0_i)
    double best_x[BM_POLYMER_MAX_FLORY_COMP];
    double best_f2 = f1;
    int have_cand = 0;

    // Candidate 1 & 2: symmetric split along minimum eigenvector (moderate & deep)
    double dmax = 1e30;
    for (uint32_t i = 0u; i < m; i++) {
        double av = fabs(vfull[i]);
        if (av > 1e-12) {
            double lim = phi0[i] / av;
            if (lim < dmax) dmax = lim;
        }
    }
    const double fracs[2] = {0.45, 0.90};
    for (int ci = 0; ci < 2; ci++) {
        double del = fracs[ci] * dmax;
        double xc[BM_POLYMER_MAX_FLORY_COMP], pa[BM_POLYMER_MAX_FLORY_COMP],
            pb[BM_POLYMER_MAX_FLORY_COMP];
        double th = 0.0;
        int valid = 1;
        for (uint32_t i = 0u; i < m; i++) {
            double v = 0.5 * (phi0[i] + del * vfull[i]);
            if (!(v > 1e-12 * phi0[i] && v < (1.0 - 1e-12) * phi0[i])) {
                valid = 0;
                break;
            }
            xc[i] = v;
            th += v;
        }
        if (valid && th > 1e-6 && th < 1.0 - 1e-6) {
            for (uint32_t i = 0u; i < m; i++) {
                pa[i] = xc[i] / th;
                pb[i] = (phi0[i] - xc[i]) / (1.0 - th);
            }
            double fa = 0.0, fb = 0.0, pia = 0.0, pib = 0.0;
            double mua[BM_POLYMER_MAX_FLORY_COMP], mub[BM_POLYMER_MAX_FLORY_COMP];
            fh_eval_thermo_d(m, pa, nch, chi, &fa, mua, &pia);
            fh_eval_thermo_d(m, pb, nch, chi, &fb, mub, &pib);
            double f2 = th * fa + (1.0 - th) * fb;
            if (isfinite(f2) && (!have_cand || f2 < best_f2)) {
                best_f2 = f2;
                memcpy(best_x, xc, m * sizeof(double));
                have_cand = 1;
            }
        }
    }

    // Candidate 3: asymmetric enriched-species trials (catches off-center metastable binodal!)
    for (uint32_t sp = 0u; sp < m; sp++) {
        // Test phase alpha strongly enriched in species sp (k_sp = 0.9, others 0.1)
        double xc[BM_POLYMER_MAX_FLORY_COMP], pa[BM_POLYMER_MAX_FLORY_COMP],
            pb[BM_POLYMER_MAX_FLORY_COMP];
        double th = 0.0;
        for (uint32_t i = 0u; i < m; i++) {
            xc[i] = phi0[i] * ((i == sp) ? 0.90 : 0.10);
            th += xc[i];
        }
        if (th > 1e-6 && th < 1.0 - 1e-6) {
            for (uint32_t i = 0u; i < m; i++) {
                pa[i] = xc[i] / th;
                pb[i] = (phi0[i] - xc[i]) / (1.0 - th);
            }
            double fa = 0.0, fb = 0.0, pia = 0.0, pib = 0.0;
            double mua[BM_POLYMER_MAX_FLORY_COMP], mub[BM_POLYMER_MAX_FLORY_COMP];
            fh_eval_thermo_d(m, pa, nch, chi, &fa, mua, &pia);
            fh_eval_thermo_d(m, pb, nch, chi, &fb, mub, &pib);
            double f2 = th * fa + (1.0 - th) * fb;
            if (isfinite(f2) && f2 < best_f2) {
                best_f2 = f2;
                memcpy(best_x, xc, m * sizeof(double));
                have_cand = 1;
            }
        }
    }

    // Run damped modified-Cholesky Newton minimization of F_2ph(x)
    int is_two_phase = 0;
    double res_f2 = f1, res_th = 0.5;
    double res_pa[BM_POLYMER_MAX_FLORY_COMP], res_pb[BM_POLYMER_MAX_FLORY_COMP];
    memcpy(res_pa, phi0, m * sizeof(double));
    memcpy(res_pb, phi0, m * sizeof(double));

    int should_run = (lmin < 1e-5) || (have_cand && best_f2 < f1 - 1e-7);
    if (should_run && have_cand) {
        double x[BM_POLYMER_MAX_FLORY_COMP];
        memcpy(x, best_x, m * sizeof(double));
        double pa[BM_POLYMER_MAX_FLORY_COMP], pb[BM_POLYMER_MAX_FLORY_COMP];
        double mua[BM_POLYMER_MAX_FLORY_COMP], mub[BM_POLYMER_MAX_FLORY_COMP];
        double g[BM_POLYMER_MAX_FLORY_COMP], step[BM_POLYMER_MAX_FLORY_COMP];
        double H2[BM_POLYMER_MAX_FLORY_COMP * BM_POLYMER_MAX_FLORY_COMP];
        double cur_f2 = f1, th = 0.0, fa = 0.0, fb = 0.0, pia = 0.0, pib = 0.0;
        for (uint32_t i = 0u; i < m; i++) th += x[i];
        if (th > 1e-9 && th < 1.0 - 1e-9) {
            for (uint32_t i = 0u; i < m; i++) {
                pa[i] = x[i] / th;
                pb[i] = (phi0[i] - x[i]) / (1.0 - th);
            }
            fh_eval_thermo_d(m, pa, nch, chi, &fa, mua, &pia);
            fh_eval_thermo_d(m, pb, nch, chi, &fb, mub, &pib);
            cur_f2 = th * fa + (1.0 - th) * fb;
        }

        for (uint32_t it = 0u; it < max_iters; it++) {
            if (!(th > 1e-9 && th < 1.0 - 1e-9)) break;
            double gmax = 0.0;
            for (uint32_t i = 0u; i < m; i++) {
                g[i] = mua[i] - mub[i];
                if (fabs(g[i]) > gmax) gmax = fabs(g[i]);
            }
            if (gmax <= (double)tol && fabs(pia - pib) <= (double)tol) break;

            memset(H2, 0, m * m * sizeof(double));
            fh_build_M_block_d(m, pa, nch, chi, 1.0 / th, H2);
            fh_build_M_block_d(m, pb, nch, chi, 1.0 / (1.0 - th), H2);
            if (!fh_chol_solve_d(m, H2, g, step)) {
                for (uint32_t i = 0u; i < m; i++) {
                    step[i] = -g[i] / fmax(fabs(H2[i * m + i]), 1.0);
                }
            }

            double dir_deriv = 0.0;
            double amax = 1.0;
            for (uint32_t i = 0u; i < m; i++) {
                dir_deriv += g[i] * step[i];
                if (step[i] < 0.0) {
                    double lim = -0.95 * x[i] / step[i];
                    if (lim < amax) amax = lim;
                } else if (step[i] > 0.0) {
                    double lim = 0.95 * (phi0[i] - x[i]) / step[i];
                    if (lim < amax) amax = lim;
                }
            }
            if (!(dir_deriv < 0.0)) break;

            double alpha = amax;
            int accepted = 0;
            for (int ls = 0; ls < 24; ls++) {
                double xn[BM_POLYMER_MAX_FLORY_COMP], thn = 0.0;
                int ok = 1;
                for (uint32_t i = 0u; i < m; i++) {
                    xn[i] = x[i] + alpha * step[i];
                    if (!(xn[i] > 1e-14 * phi0[i] &&
                          (phi0[i] - xn[i]) > 1e-14 * phi0[i])) {
                        ok = 0;
                        break;
                    }
                    thn += xn[i];
                }
                if (ok && thn > 1e-9 && thn < 1.0 - 1e-9) {
                    double pan[BM_POLYMER_MAX_FLORY_COMP],
                        pbn[BM_POLYMER_MAX_FLORY_COMP];
                    for (uint32_t i = 0u; i < m; i++) {
                        pan[i] = xn[i] / thn;
                        pbn[i] = (phi0[i] - xn[i]) / (1.0 - thn);
                    }
                    double fan = 0.0, fbn = 0.0, pian = 0.0, pibn = 0.0;
                    double muan[BM_POLYMER_MAX_FLORY_COMP],
                        mubn[BM_POLYMER_MAX_FLORY_COMP];
                    fh_eval_thermo_d(m, pan, nch, chi, &fan, muan, &pian);
                    fh_eval_thermo_d(m, pbn, nch, chi, &fbn, mubn, &pibn);
                    double fn = thn * fan + (1.0 - thn) * fbn;
                    if (isfinite(fn) && fn <= cur_f2 + 1e-4 * alpha * dir_deriv) {
                        memcpy(x, xn, m * sizeof(double));
                        memcpy(pa, pan, m * sizeof(double));
                        memcpy(pb, pbn, m * sizeof(double));
                        memcpy(mua, muan, m * sizeof(double));
                        memcpy(mub, mubn, m * sizeof(double));
                        th = thn; pia = pian; pib = pibn;
                        cur_f2 = fn;
                        accepted = 1;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if (!accepted) break;
        }

        if (th > 1e-6 && th < 1.0 - 1e-6 && cur_f2 < f1 - 1e-9) {
            double sep = 0.0;
            for (uint32_t i = 0u; i < m; i++) {
                pa[i] = x[i] / th;
                pb[i] = (phi0[i] - x[i]) / (1.0 - th);
                double diff = fabs(pa[i] - pb[i]);
                if (diff > sep) sep = diff;
            }
            if (sep > 1e-4) {
                // Canonical phase ordering: phi_alpha[0] <= phi_beta[0]
                if (pa[0] > pb[0]) {
                    for (uint32_t i = 0u; i < m; i++) {
                        double t = pa[i]; pa[i] = pb[i]; pb[i] = t;
                    }
                    th = 1.0 - th;
                }
                is_two_phase = 1;
                res_f2 = cur_f2;
                res_th = th;
                memcpy(res_pa, pa, m * sizeof(double));
                memcpy(res_pb, pb, m * sizeof(double));
            }
        }
    }

    thermo_out[0] = (float)f1;
    thermo_out[1] = (float)pi_osm;
    thermo_out[2] = (float)lmin;
    thermo_out[3] = (float)res_f2;
    thermo_out[4] = (float)res_th;
    thermo_out[5] = is_two_phase ? 1.0f : 0.0f;
    for (int k = 0; k < 6; k++) {
        if (!isfinite(thermo_out[k])) err |= PL_ST_NONFINITE;
    }
    for (uint32_t i = 0u; i < m; i++) {
        mu_out[i] = (float)mu1[i];
        if (!isfinite(mu_out[i])) err |= PL_ST_NONFINITE;
        if (phi_a_out != NULL) {
            phi_a_out[i] = (float)res_pa[i];
            if (!isfinite(phi_a_out[i])) err |= PL_ST_NONFINITE;
        }
        if (phi_b_out != NULL) {
            phi_b_out[i] = (float)res_pb[i];
            if (!isfinite(phi_b_out[i])) err |= PL_ST_NONFINITE;
        }
    }
    *two_ph_flag = is_two_phase;
    return err;
}

typedef struct flory_worker_ctx {
    const float *phi_in;
    const float *n_chain_in;
    const float *chi_in;
    float *thermo_out;
    float *mu_out;
    float *phi_alpha_out;
    float *phi_beta_out;
    float *hess_out;
    const bm_polymer_flory_params *par;
    uint32_t b0, b1;
    int want_stats;
    _Atomic uint32_t err;
    uint32_t cnt_2ph[BM_POLYMER_MAX_THREADS];
    uint32_t cnt_spin[BM_POLYMER_MAX_THREADS];
    double tot_part[BM_POLYMER_MAX_THREADS];
    double aux_part[BM_POLYMER_MAX_THREADS];
    double sc_part[BM_POLYMER_MAX_THREADS];
    double ss_part[BM_POLYMER_MAX_THREADS];
    double pk_part[BM_POLYMER_MAX_THREADS];
} flory_worker_ctx;

static void flory_worker(void *raw, uint32_t tid, uint32_t parts)
{
    flory_worker_ctx *w = (flory_worker_ctx *)raw;
    const uint32_t m = w->par->n_comp;
    const uint32_t d = m - 1u;
    const uint32_t nb = w->b1 - w->b0;
    const uint32_t lo = w->b0 + (uint32_t)(((uint64_t)nb * tid) / parts);
    const uint32_t hi = w->b0 + (uint32_t)(((uint64_t)nb * (tid + 1u)) / parts);
    uint32_t lerr = 0u, c2 = 0u, cspin = 0u;
    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;

    for (uint32_t b = lo; b < hi; b++) {
        float *th = w->thermo_out + (size_t)b * 6u;
        float *mu = w->mu_out + (size_t)b * m;
        float *pa = w->phi_alpha_out != NULL ? (w->phi_alpha_out + (size_t)b * m) : NULL;
        float *pb = w->phi_beta_out != NULL ? (w->phi_beta_out + (size_t)b * m) : NULL;
        float *hs = w->hess_out != NULL ? (w->hess_out + (size_t)b * d * d) : NULL;
        int is2 = 0;
        uint32_t fe = fh_solve_one(
            m, w->phi_in + (size_t)b * m, w->n_chain_in + (size_t)b * m,
            w->chi_in + (size_t)b * m * m, w->par->max_iters, w->par->tol, th,
            mu, pa, pb, hs, &is2);
        lerr |= fe;
        if (fe == 0u && w->want_stats) {
            if (is2) c2++;
            if (th[2] < 0.0f) cspin++;
            l_tot += (double)th[3];
            l_aux += (double)th[2];
            for (int k = 0; k < 6; k++) {
                double av = fabs((double)th[k]);
                if (av > l_pk) l_pk = av;
                ssq_add_d(&l_sc, &l_ss, (double)th[k]);
            }
        }
    }
    if (lerr != 0u) atomic_fetch_or(&w->err, lerr);
    if (w->want_stats) {
        w->cnt_2ph[tid] = c2;
        w->cnt_spin[tid] = cspin;
        w->tot_part[tid] = l_tot;
        w->aux_part[tid] = l_aux;
        w->sc_part[tid] = l_sc;
        w->ss_part[tid] = l_ss;
        w->pk_part[tid] = l_pk;
    }
}

BM_POLYMER_HIDDEN bm_status bm_polymer_cpu_flory_range(
    const float *phi_in, const float *n_chain_in, const float *chi_in,
    float *thermo_out, float *mu_out, float *phi_alpha_out, float *phi_beta_out,
    float *hess_out, const bm_polymer_flory_params *params, uint32_t b0,
    uint32_t b1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out, uint32_t *c2_out, uint32_t *cspin_out)
{
    if (b0 >= b1) return BM_OK;
    flory_worker_ctx w;
    memset(&w, 0, sizeof w);
    w.phi_in = phi_in;
    w.n_chain_in = n_chain_in;
    w.chi_in = chi_in;
    w.thermo_out = thermo_out;
    w.mu_out = mu_out;
    w.phi_alpha_out = phi_alpha_out;
    w.phi_beta_out = phi_beta_out;
    w.hess_out = hess_out;
    w.par = params;
    w.b0 = b0;
    w.b1 = b1;
    w.want_stats = (tot_out != NULL);
    atomic_init(&w.err, 0u);

    uint32_t nt = resolve_threads(params->threads, b1 - b0, 16u);
    pl_pool_run(flory_worker, &w, nt);
    bm_status st = flags_to_status(atomic_load(&w.err));
    if (st != BM_OK) return st;

    if (tot_out != NULL) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        uint32_t c2 = 0u, cs = 0u;
        for (uint32_t t = 0u; t < nt; t++) {
            tot += w.tot_part[t];
            aux += w.aux_part[t];
            c2 += w.cnt_2ph[t];
            cs += w.cnt_spin[t];
            if (w.pk_part[t] > pk) pk = w.pk_part[t];
            ssq_merge_d(&sc, &ss, w.sc_part[t], w.ss_part[t]);
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
        *c2_out = c2;
        *cspin_out = cs;
    }
    return BM_OK;
}

bm_status bm_cpu_polymer_flory_f32(const float *phi_in, const float *n_chain_in,
                                   const float *chi_in, float *thermo_out,
                                   float *mu_out, float *phi_alpha_out,
                                   float *phi_beta_out, float *hess_out,
                                   const bm_polymer_flory_params *params,
                                   bm_polymer_info *info)
{
    bm_status st = bm_polymer_flory_params_check(params);
    if (st != BM_OK) return st;
    if (phi_in == NULL || n_chain_in == NULL || chi_in == NULL ||
        thermo_out == NULL || mu_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nb = params->n_batches, m = params->n_comp, d = m - 1u;
    const size_t bp = nb * m * sizeof(float);
    const size_t bc = nb * m * m * sizeof(float);
    const size_t bt = nb * 6u * sizeof(float);
    const size_t bh = nb * d * d * sizeof(float);
    const pl_ptr_range ins[3] = {{phi_in, bp}, {n_chain_in, bp}, {chi_in, bc}};
    const pl_ptr_range outs[5] = {
        {thermo_out, bt},
        {mu_out, bp},
        {phi_alpha_out, phi_alpha_out != NULL ? bp : 0u},
        {phi_beta_out, phi_beta_out != NULL ? bp : 0u},
        {hess_out, hess_out != NULL ? bh : 0u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t c2 = 0u, cs = 0u;
    st = bm_polymer_cpu_flory_range(
        phi_in, n_chain_in, chi_in, thermo_out, mu_out, phi_alpha_out,
        phi_beta_out, hess_out, params, 0u, (uint32_t)nb,
        info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL, info != NULL ? &c2 : NULL,
        info != NULL ? &cs : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nb;
        info->iterations = params->max_iters;
        info->counts[0] = c2;
        info->counts[1] = cs;
        info->total_value = tot / (double)nb;
        info->aux_value = aux / (double)nb;
        info->output_rms =
            sc > 0.0 ? sc * sqrt(ss / ((double)nb * 6.0)) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched Rouse, Zimm & Doi-Edwards / Likhtman-McLeish Rheology
// ---------------------------------------------------------------------------

static uint32_t rheo_build_modes(const float s[8], uint32_t n_modes,
                                 float *g_out, float *tau_out, float *g0_sum_out,
                                 float *eta0_out, float *je0_out,
                                 float *tau_eff_out, float *c_cr_out,
                                 float *inv_td_eff_out)
{
    for (int k = 0; k < 8; k++) {
        if (!isfinite(s[k])) return PL_ST_NONFINITE;
    }
    int model = (int)rintf(s[0]);
    if (fabsf(s[0] - (float)model) > 1e-5f || model < 0 || model > 2) {
        return PL_ST_RANGE;
    }
    float g0 = s[1], tau1 = s[2], pa = s[3], pb = s[4], tfast = s[5];
    if (!check_pos_f32(g0) || !check_pos_f32(tau1) || pa < 0.0f ||
        tfast < 0.0f) {
        return PL_ST_RANGE;
    }
    if (model == BM_POLYMER_RHEO_ZIMM && (pb < 0.5f || pb > 0.6f)) {
        return PL_ST_RANGE;
    }
    if (model == BM_POLYMER_RHEO_TUBE && (pb < 0.0f || pb > 1.0f)) {
        return PL_ST_RANGE;
    }

    double sum_g = 0.0, sum_gt = 0.0, sum_gt2 = 0.0;
    float c_cr = 0.0f, inv_tde = 0.0f;

    if (model == BM_POLYMER_RHEO_ROUSE) {
        for (uint32_t p = 1u; p <= n_modes; p++) {
            double dp = (double)p;
            double tp = (0.5 * (double)tau1) / (dp * dp);
            if (!(tp >= (double)FLT_MIN) || !isfinite(tp)) return PL_ST_RANGE;
            g_out[p - 1u] = g0;
            tau_out[p - 1u] = (float)tp;
            sum_g += (double)g0;
            sum_gt += (double)g0 * tp;
            sum_gt2 += (double)g0 * tp * tp;
        }
    } else if (model == BM_POLYMER_RHEO_ZIMM) {
        // Exact pre-averaged Oseen-tensor Rouse-Zimm hydrodynamic spectrum:
        // H_p = 1 + 4 h* (P / p)^(2 - 3 nu), lambda_p / lambda_1 = p^2 (H_p / H_1).
        // Reduces identically to Rouse at h* = 0 and gives Zimm p^(3 nu)
        // non-draining scaling (G' ~ G'' ~ omega^(1/(3 nu))) for h* > 0.
        double h_scale = 4.0 * (double)pa;
        double exp_h = 2.0 - 3.0 * (double)pb;
        double h1 = 1.0 + h_scale * pow((double)n_modes, exp_h);
        for (uint32_t p = 1u; p <= n_modes; p++) {
            double dp = (double)p;
            double hp = 1.0 + h_scale * pow((double)n_modes / dp, exp_h);
            double rate = (dp * dp) * (hp / h1);
            double tp = (0.5 * (double)tau1) / rate;
            if (!(tp >= (double)FLT_MIN) || !isfinite(tp)) return PL_ST_RANGE;
            g_out[p - 1u] = g0;
            tau_out[p - 1u] = (float)tp;
            sum_g += (double)g0;
            sum_gt += (double)g0 * tp;
            sum_gt2 += (double)g0 * tp * tp;
        }
    } else {
        // Entangled Doi-Edwards + Likhtman-McLeish CLF + 2-term Double Reptation CR
        double f_clf = 1.0;
        if (pa > 0.0f) {
            double z = (double)pa;
            if (z >= 4.0) {
                double rz = sqrt(z);
                f_clf = 1.0 - 3.38 / rz + 4.17 / z - 1.55 / (z * rz);
                if (f_clf < 0.05) f_clf = 0.05;
                if (f_clf > 1.0) f_clf = 1.0;
            } else {
                f_clf = 0.05 + 0.10875 * (z * 0.25);
            }
        }
        double td_eff = (double)tau1 * f_clf;
        if (!(td_eff >= (double)FLT_MIN) || !isfinite(td_eff)) return PL_ST_RANGE;
        c_cr = pb;
        inv_tde = (float)(1.0 / td_eff);
        if (!isfinite(inv_tde)) return PL_ST_RANGE;

        const double c8pi2 = 8.0 / (PL_PI * PL_PI);
        const double eta_inf = (PL_PI * PL_PI) / 12.0;
        double w_acc = 0.0, eta_acc = 0.0;
        const double a0 = c8pi2, a1 = 1.0 - c8pi2;
        for (uint32_t p = 1u; p <= n_modes; p++) {
            double wp = 0.0, tp = 0.0;
            if (n_modes == 1u) {
                wp = 1.0;
                tp = eta_inf * td_eff;
            } else if (p < n_modes) {
                double m_odd = (double)(2u * p - 1u);
                double m2 = m_odd * m_odd;
                wp = c8pi2 / m2;
                tp = td_eff / m2;
                w_acc += wp;
                eta_acc += wp / m2;
            } else {
                wp = fmax(1e-12, 1.0 - w_acc);
                double er = fmax(1e-18, eta_inf - eta_acc);
                tp = td_eff * (er / wp);
            }
            if (!(tp >= (double)FLT_MIN) || !isfinite(tp)) return PL_ST_RANGE;
            double gp = (double)g0 * wp;
            g_out[p - 1u] = (float)gp;
            tau_out[p - 1u] = (float)tp;
            if (c_cr == 0.0f) {
                sum_g += gp;
                sum_gt += gp * tp;
                sum_gt2 += gp * tp * tp;
            } else {
                double inv_t = 1.0 / tp;
                double t_cr0 = 1.0 / (inv_t + 1.0 / td_eff);
                double t_cr1 = 1.0 / (inv_t + 9.0 / td_eff);
                double w0 = 1.0 - (double)c_cr;
                double w1 = (double)c_cr * a0;
                double w2 = (double)c_cr * a1;
                sum_g += gp;
                sum_gt += gp * (w0 * tp + w1 * t_cr0 + w2 * t_cr1);
                sum_gt2 += gp * (w0 * tp * tp + w1 * t_cr0 * t_cr0 +
                                 w2 * t_cr1 * t_cr1);
            }
        }
        // Optional fast intra-tube Rouse mode added via tfast into last summary if enabled
        if (tfast > 0.0f && n_modes >= 2u) {
            double g_fast = (double)g0 / fmax((double)pa, 1.0);
            double tp = 0.5 * (double)tfast;
            if (!(tp >= (double)FLT_MIN) || !isfinite(tp)) return PL_ST_RANGE;
            // Blend into mode P-1 only if caller uses explicit tfast; kept clean on tfast == 0
            sum_g += g_fast;
            sum_gt += g_fast * tp;
            sum_gt2 += g_fast * tp * tp;
        }
    }

    if (!isfinite(sum_g) || !isfinite(sum_gt) || !isfinite(sum_gt2) ||
        !(sum_gt >= (double)FLT_MIN)) {
        return PL_ST_NONFINITE;
    }
    *g0_sum_out = (float)sum_g;
    *eta0_out = (float)sum_gt;
    *je0_out = (float)(sum_gt2 / (sum_gt * sum_gt));
    *tau_eff_out = (float)(sum_gt2 / sum_gt);
    *c_cr_out = c_cr;
    *inv_td_eff_out = inv_tde;
    if (!isfinite(*g0_sum_out) || !isfinite(*eta0_out) ||
        !isfinite(*je0_out) || !isfinite(*tau_eff_out)) {
        return PL_ST_NONFINITE;
    }
    return 0u;
}

typedef struct rheo_worker_ctx {
    const float *samples_in;
    const float *omega_in;
    const float *time_in;
    float *gp_out;
    float *gpp_out;
    float *gt_out;
    float *eta_star_out;
    float *props_out;
    const bm_polymer_rheology_params *par;
    uint32_t s0, s1;
    int want_stats;
    _Atomic uint32_t err;
    double tot_part[BM_POLYMER_MAX_THREADS];
    double aux_part[BM_POLYMER_MAX_THREADS];
    double sc_part[BM_POLYMER_MAX_THREADS];
    double ss_part[BM_POLYMER_MAX_THREADS];
    double pk_part[BM_POLYMER_MAX_THREADS];
} rheo_worker_ctx;

static void rheo_worker(void *raw, uint32_t tid, uint32_t parts)
{
    rheo_worker_ctx *w = (rheo_worker_ctx *)raw;
    const uint32_t nf = w->par->n_freqs;
    const uint32_t nm = w->par->n_modes;
    const uint32_t ns = w->s1 - w->s0;
    const uint32_t lo = w->s0 + (uint32_t)(((uint64_t)ns * tid) / parts);
    const uint32_t hi = w->s0 + (uint32_t)(((uint64_t)ns * (tid + 1u)) / parts);
    if (lo >= hi) return;

    float g_m[BM_POLYMER_MAX_RHEO_MODES], t_m[BM_POLYMER_MAX_RHEO_MODES];
    float inv_t_m[BM_POLYMER_MAX_RHEO_MODES];
    const float a0_cr = (float)(8.0 / (PL_PI * PL_PI));
    const float a1_cr = 1.0f - a0_cr;

    uint32_t lerr = 0u;
    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;

    for (uint32_t s = lo; s < hi; s++) {
        const float *sp = w->samples_in + (size_t)s * 8u;
        float g0_sum = 0.0f, eta0 = 0.0f, je0 = 0.0f, tau_eff = 0.0f;
        float c_cr = 0.0f, inv_tde = 0.0f;
        uint32_t me = rheo_build_modes(sp, nm, g_m, t_m, &g0_sum, &eta0, &je0,
                                       &tau_eff, &c_cr, &inv_tde);
        if (me != 0u) {
            lerr |= me;
            continue;
        }
        int is_tube = ((int)rintf(sp[0]) == BM_POLYMER_RHEO_TUBE);
        float tfast = sp[5];
        float g_fast = (is_tube && tfast > 0.0f && nm >= 2u)
                           ? (sp[1] / fmaxf(sp[3], 1.0f))
                           : 0.0f;
        float tau_fast = 0.5f * tfast;
        for (uint32_t p = 0u; p < nm; p++) inv_t_m[p] = 1.0f / t_m[p];

        if (w->props_out != NULL) {
            float *pr = w->props_out + (size_t)s * 4u;
            pr[0] = eta0;
            pr[1] = je0;
            pr[2] = g0_sum;
            pr[3] = tau_eff;
            for (int k = 0; k < 4; k++) {
                if (!isfinite(pr[k])) lerr |= PL_ST_NONFINITE;
            }
        }

        float *gp = w->gp_out + (size_t)s * nf;
        float *gpp = w->gpp_out + (size_t)s * nf;
        float *gt = w->gt_out + (size_t)s * nf;
        float *es = w->eta_star_out != NULL ? (w->eta_star_out + (size_t)s * nf)
                                            : NULL;

        uint32_t f = 0u;
        // 4-wide NEON fast path when c_cr == 0 && g_fast == 0 (Rouse / Zimm / pure DE)
        if (c_cr == 0.0f && g_fast == 0.0f) {
            const float32x4_t v_one = vdupq_n_f32(1.0f);
            const float32x4_t v_big = vdupq_n_f32(1e18f);
            const float32x4_t v_zero = vdupq_n_f32(0.0f);
            for (; f + 4u <= nf; f += 4u) {
                float32x4_t vw = vld1q_f32(w->omega_in + f);
                float32x4_t vt = vld1q_f32(w->time_in + f);
                float32x4_t acc_gp = v_zero;
                float32x4_t acc_gpp = v_zero;
                float32x4_t acc_gt = v_zero;
                for (uint32_t p = 0u; p < nm; p++) {
                    float32x4_t vg = vdupq_n_f32(g_m[p]);
                    float32x4_t vtau = vdupq_n_f32(t_m[p]);
                    float32x4_t vitau = vdupq_n_f32(inv_t_m[p]);
                    float32x4_t x = vmulq_f32(vw, vtau);
                    uint32x4_t huge = vcgtq_f32(x, v_big);
                    float32x4_t xs = vbslq_f32(huge, v_one, x);
                    float32x4_t x2 = vmulq_f32(xs, xs);
                    float32x4_t invd = vdivq_f32(v_one, vaddq_f32(v_one, x2));
                    float32x4_t tgp = vbslq_f32(huge, v_one, vmulq_f32(x2, invd));
                    float32x4_t tgpp = vbslq_f32(huge, vdivq_f32(v_one, x),
                                                 vmulq_f32(xs, invd));
                    acc_gp = vfmaq_f32(acc_gp, vg, tgp);
                    acc_gpp = vfmaq_f32(acc_gpp, vg, tgpp);

                    float32x4_t arg = vnegq_f32(vmulq_f32(vt, vitau));
                    float32x4_t ex = neon_exp_f32x4(arg);
                    acc_gt = vfmaq_f32(acc_gt, vg, ex);
                }
                vst1q_f32(gp + f, acc_gp);
                vst1q_f32(gpp + f, acc_gpp);
                vst1q_f32(gt + f, acc_gt);
                if (es != NULL) {
                    float32x4_t agp = vabsq_f32(acc_gp);
                    float32x4_t agpp = vabsq_f32(acc_gpp);
                    float32x4_t vmx = vmaxq_f32(agp, agpp);
                    uint32x4_t is_z = vandq_u32(vceqq_f32(acc_gp, v_zero),
                                                vceqq_f32(acc_gpp, v_zero));
                    float32x4_t smx = vbslq_f32(is_z, v_one, vmx);
                    float32x4_t r1 = vdivq_f32(agp, smx);
                    float32x4_t r2 = vdivq_f32(agpp, smx);
                    float32x4_t hyp = vmulq_f32(
                        vmx, vsqrtq_f32(vfmaq_f32(vmulq_f32(r1, r1), r2, r2)));
                    float32x4_t est =
                        vbslq_f32(is_z, v_zero, vdivq_f32(hyp, vw));
                    vst1q_f32(es + f, est);
                }
            }
        }
        // Scalar tail & CR / fast-Rouse path
        for (; f < nf; f++) {
            float om = w->omega_in[f];
            float tm = w->time_in[f];
            double s_gp = 0.0, s_gpp = 0.0, s_gt = 0.0;
            for (uint32_t p = 0u; p < nm; p++) {
                float gm = g_m[p], ta = t_m[p], ita = inv_t_m[p];
                if (c_cr == 0.0f) {
                    float x = om * ta;
                    if (x > 1e18f) {
                        s_gp += (double)gm;
                        s_gpp += (double)gm / (double)x;
                    } else {
                        float x2 = x * x;
                        float inv = 1.0f / (1.0f + x2);
                        s_gp += (double)(gm * x2 * inv);
                        s_gpp += (double)(gm * x * inv);
                    }
                    float arg = tm * ita;
                    if (arg <= 88.0f) s_gt += (double)(gm * expf(-arg));
                } else {
                    float w0 = 1.0f - c_cr;
                    float w1 = c_cr * a0_cr;
                    float w2 = c_cr * a1_cr;
                    float rates[3] = {ita, ita + inv_tde, ita + 9.0f * inv_tde};
                    float wts[3] = {w0, w1, w2};
                    for (int r = 0; r < 3; r++) {
                        float tr = 1.0f / rates[r];
                        float gmr = gm * wts[r];
                        float x = om * tr;
                        if (x > 1e18f) {
                            s_gp += (double)gmr;
                            s_gpp += (double)gmr / (double)x;
                        } else {
                            float x2 = x * x;
                            float inv = 1.0f / (1.0f + x2);
                            s_gp += (double)(gmr * x2 * inv);
                            s_gpp += (double)(gmr * x * inv);
                        }
                        float arg = tm * rates[r];
                        if (arg <= 88.0f) s_gt += (double)(gmr * expf(-arg));
                    }
                }
            }
            if (g_fast > 0.0f) {
                float x = om * tau_fast;
                if (x > 1e18f) {
                    s_gp += (double)g_fast;
                    s_gpp += (double)g_fast / (double)x;
                } else {
                    float x2 = x * x;
                    float inv = 1.0f / (1.0f + x2);
                    s_gp += (double)(g_fast * x2 * inv);
                    s_gpp += (double)(g_fast * x * inv);
                }
                float arg = tm / tau_fast;
                if (arg <= 88.0f) s_gt += (double)(g_fast * expf(-arg));
            }
            gp[f] = (float)s_gp;
            gpp[f] = (float)s_gpp;
            gt[f] = (float)s_gt;
            if (es != NULL) {
                es[f] = (float)(hypot(s_gp, s_gpp) / (double)om);
            }
        }

        // Strict output finiteness verification across all active arrays
        for (uint32_t j = 0u; j < nf; j++) {
            if (!isfinite(gp[j]) || !isfinite(gpp[j]) || !isfinite(gt[j]) ||
                (es != NULL && !isfinite(es[j]))) {
                lerr |= PL_ST_NONFINITE;
                break;
            }
            if (w->want_stats) {
                l_tot += (double)gp[j];
                l_aux += (double)gpp[j];
                double av = fabs((double)gp[j]);
                if (av > l_pk) l_pk = av;
                ssq_add_d(&l_sc, &l_ss, (double)gp[j]);
            }
        }
    }

    if (lerr != 0u) atomic_fetch_or(&w->err, lerr);
    if (w->want_stats) {
        w->tot_part[tid] = l_tot;
        w->aux_part[tid] = l_aux;
        w->sc_part[tid] = l_sc;
        w->ss_part[tid] = l_ss;
        w->pk_part[tid] = l_pk;
    }
}

BM_POLYMER_HIDDEN bm_status bm_polymer_cpu_rheology_range(
    const float *samples_in, const float *omega_in, const float *time_in,
    float *gp_out, float *gpp_out, float *gt_out, float *eta_star_out,
    float *props_out, const bm_polymer_rheology_params *params, uint32_t s0,
    uint32_t s1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    if (s0 >= s1) return BM_OK;
    // Validate shared omega_in / time_in with strict NONFINITE > RANGE
    uint32_t grid_err = 0u;
    for (uint32_t f = 0u; f < params->n_freqs; f++) {
        float om = omega_in[f], tm = time_in[f];
        if (!isfinite(om) || !isfinite(tm)) grid_err |= PL_ST_NONFINITE;
        else if (!check_pos_f32(om) || tm < 0.0f) grid_err |= PL_ST_RANGE;
    }
    if ((grid_err & PL_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;

    rheo_worker_ctx w;
    memset(&w, 0, sizeof w);
    w.samples_in = samples_in;
    w.omega_in = omega_in;
    w.time_in = time_in;
    w.gp_out = gp_out;
    w.gpp_out = gpp_out;
    w.gt_out = gt_out;
    w.eta_star_out = eta_star_out;
    w.props_out = props_out;
    w.par = params;
    w.s0 = s0;
    w.s1 = s1;
    w.want_stats = (tot_out != NULL);
    atomic_init(&w.err, grid_err);

    uint32_t nt = resolve_threads(params->threads, s1 - s0, 2u);
    pl_pool_run(rheo_worker, &w, nt);
    bm_status st = flags_to_status(atomic_load(&w.err));
    if (st != BM_OK) return st;

    if (tot_out != NULL) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            tot += w.tot_part[t];
            aux += w.aux_part[t];
            if (w.pk_part[t] > pk) pk = w.pk_part[t];
            ssq_merge_d(&sc, &ss, w.sc_part[t], w.ss_part[t]);
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_polymer_rheology_f32(const float *samples_in,
                                      const float *omega_in,
                                      const float *time_in, float *gp_out,
                                      float *gpp_out, float *gt_out,
                                      float *eta_star_out, float *props_out,
                                      const bm_polymer_rheology_params *params,
                                      bm_polymer_info *info)
{
    bm_status st = bm_polymer_rheology_params_check(params);
    if (st != BM_OK) return st;
    if (samples_in == NULL || omega_in == NULL || time_in == NULL ||
        gp_out == NULL || gpp_out == NULL || gt_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t ns = params->n_samples, nf = params->n_freqs;
    const size_t bs = ns * 8u * sizeof(float);
    const size_t bf = nf * sizeof(float);
    const size_t bo = ns * nf * sizeof(float);
    const size_t bp = ns * 4u * sizeof(float);
    const pl_ptr_range ins[3] = {{samples_in, bs}, {omega_in, bf}, {time_in, bf}};
    const pl_ptr_range outs[5] = {
        {gp_out, bo},
        {gpp_out, bo},
        {gt_out, bo},
        {eta_star_out, eta_star_out != NULL ? bo : 0u},
        {props_out, props_out != NULL ? bp : 0u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_polymer_cpu_rheology_range(
        samples_in, omega_in, time_in, gp_out, gpp_out, gt_out, eta_star_out,
        props_out, params, 0u, (uint32_t)ns, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)ns;
        info->iterations = params->n_modes;
        info->counts[0] = (uint32_t)nf;
        double denom = (double)ns * (double)nf;
        info->total_value = tot / denom;
        info->aux_value = aux / denom;
        info->output_rms = sc > 0.0 ? sc * sqrt(ss / denom) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Semiflexible WLC, Bouchiat eWLC & Inverse-Langevin FJC + OSF
// ---------------------------------------------------------------------------

// Exact Bouchiat et al. (1999) 7th-order WLC coefficients a_2..a_7
#define PL_B_A2 (-0.5164228)
#define PL_B_A3 (-2.737418)
#define PL_B_A4 (16.07497)
#define PL_B_A5 (-38.87607)
#define PL_B_A6 (39.49944)
#define PL_B_A7 (-14.17718)

static inline double wlc_ftilde_d(uint32_t model, double x, double *df_out,
                                  double *work_dimless_out)
{
    double omx = 1.0 - x;
    double inv = 1.0 / omx;
    double inv2 = inv * inv;
    // Cancellation-free exact form: 1/(4(1-x)^2) - 1/4 = x(2 - x) / (4(1-x)^2)
    double f = 0.25 * x * (2.0 - x) * inv2 + x;
    double df = 0.5 * inv2 * inv + 1.0;
    double wk = 0.25 * (x * x) * inv + 0.5 * x * x;
    if (model == BM_POLYMER_WLC_BOUCHIAT_EWLC) {
        double x2 = x * x;
        double poly =
            x2 * (PL_B_A2 +
                  x * (PL_B_A3 +
                       x * (PL_B_A4 +
                            x * (PL_B_A5 + x * (PL_B_A6 + x * PL_B_A7)))));
        double dpoly =
            x * (2.0 * PL_B_A2 +
                 x * (3.0 * PL_B_A3 +
                      x * (4.0 * PL_B_A4 +
                           x * (5.0 * PL_B_A5 +
                                x * (6.0 * PL_B_A6 + 7.0 * PL_B_A7 * x)))));
        double ipoly =
            x2 * x *
            (PL_B_A2 / 3.0 +
             x * (PL_B_A3 / 4.0 +
                  x * (PL_B_A4 / 5.0 +
                       x * (PL_B_A5 / 6.0 +
                            x * (PL_B_A6 / 7.0 + x * (PL_B_A7 / 8.0))))));
        f += poly;
        df += dpoly;
        wk += ipoly;
    }
    if (df_out != NULL) *df_out = df;
    if (work_dimless_out != NULL) *work_dimless_out = wk;
    return f;
}

static inline double wlc_inv_ftilde_d(uint32_t model, double ftilde)
{
    if (ftilde <= 0.0) return 0.0;
    double x;
    if (ftilde < 1.0) {
        double a = (2.0 / 3.0) * ftilde;
        x = a / (1.0 + a);
    } else {
        x = 1.0 - 0.5 / sqrt(ftilde + 0.75);
    }
    if (x < 0.0) x = 0.0;
    if (x > 1.0 - 1e-12) x = 1.0 - 1e-12;
    double lo = 0.0, hi = 1.0 - 1e-12;
    for (int it = 0; it < 12; it++) {
        double df = 0.0;
        double val = wlc_ftilde_d(model, x, &df, NULL) - ftilde;
        if (val < 0.0) lo = x;
        else hi = x;
        if (fabs(val) <= 1e-10 * (1.0 + ftilde)) break;
        double xn = x - val / df;
        if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
        x = xn;
    }
    return x;
}

static inline double langevin_d(double u, double *dl_out, double *lnsinhu_out)
{
    if (u < 1e-3) {
        double u2 = u * u;
        if (dl_out != NULL) {
            *dl_out = (1.0 / 3.0) - u2 / 15.0 + (2.0 / 189.0) * u2 * u2;
        }
        if (lnsinhu_out != NULL) {
            *lnsinhu_out = (u2 / 6.0) - (u2 * u2 / 180.0);
        }
        return u * ((1.0 / 3.0) - u2 / 45.0 + (2.0 / 945.0) * u2 * u2);
    }
    if (u > 20.0) {
        double inv = 1.0 / u;
        if (dl_out != NULL) *dl_out = inv * inv;
        if (lnsinhu_out != NULL) *lnsinhu_out = u - log(2.0 * u);
        return 1.0 - inv;
    }
    double e2 = exp(-2.0 * u);
    double coth = (1.0 + e2) / (1.0 - e2);
    if (dl_out != NULL) {
        double sh = 0.5 * exp(u) * (1.0 - e2);
        *dl_out = 1.0 / (u * u) - 1.0 / (sh * sh);
    }
    if (lnsinhu_out != NULL) {
        *lnsinhu_out = u + log(0.5 * (1.0 - e2) / u);
    }
    return coth - 1.0 / u;
}

static inline double inv_langevin_d(double x)
{
    if (x <= 0.0) return 0.0;
    // Jedynak / Kroger rational Pade initial approximation (< 0.15% error)
    double u = x * (3.0 - 2.6 * x + 0.7 * x * x) / ((1.0 - x) * (1.0 + 0.1 * x));
    for (int it = 0; it < 5; it++) {
        double dl = 0.0;
        double lv = langevin_d(u, &dl, NULL) - x;
        if (fabs(lv) < 1e-12) break;
        double un = u - lv / dl;
        if (un > 0.0 && isfinite(un)) u = un;
    }
    return u;
}

static inline uint32_t wlc_eval_point(uint32_t model, float kbt, float lp0,
                                      float L, float k_st, float lb, float b_ch,
                                      float kap_d, float qx, int have_qf,
                                      float qf, float *f_out, float *ext_out,
                                      float *comp_out, float *work_out,
                                      float *lp_out)
{
    if (!isfinite(qx) || (have_qf && !isfinite(qf)) || !isfinite(lp0) ||
        !isfinite(L) || !isfinite(k_st) || !isfinite(kap_d)) {
        return PL_ST_NONFINITE;
    }
    if (!check_pos_f32(lp0) || !check_pos_f32(L) || k_st < 0.0f || qx < 0.0f ||
        (have_qf && qf < 0.0f)) {
        return PL_ST_RANGE;
    }
    if (k_st > 0.0f && !check_pos_f32(k_st)) return PL_ST_RANGE;

    double lp = (double)lp0;
    if (lb > 0.0f) {
        if (!check_pos_f32(kap_d)) return PL_ST_RANGE;
        double beff = (b_ch > lb) ? (double)b_ch : (double)lb;
        double kb = (double)kap_d * beff;
        if (!isfinite(kb) || !(kb * kb >= (double)FLT_MIN)) return PL_ST_RANGE;
        lp += (0.25 * (double)lb) / (kb * kb);
    }
    if (!isfinite(lp) || !(lp >= (double)FLT_MIN)) return PL_ST_RANGE;
    if (lp_out != NULL) {
        *lp_out = (float)lp;
        if (!isfinite(*lp_out)) return PL_ST_NONFINITE;
    }

    const double f0 = (model == BM_POLYMER_WLC_FJC) ? ((double)kbt / (2.0 * lp))
                                                    : ((double)kbt / lp);
    if (!isfinite(f0) || !(f0 >= (double)FLT_MIN)) return PL_ST_RANGE;

    // Forward evaluation: f(z / L), compliance dz/df, work W(z)
    double f_val = 0.0, comp_val = 0.0, work_val = 0.0;
    if (k_st == 0.0f) {
        if (!(qx < 1.0f) || !(1.0f - qx >= 1e-6f)) return PL_ST_RANGE;
        double x = (double)qx;
        if (model == BM_POLYMER_WLC_FJC) {
            double u = inv_langevin_d(x);
            double dl = 0.0, lns = 0.0;
            (void)langevin_d(u, &dl, &lns);
            f_val = f0 * u;
            comp_val = ((double)L / f0) * dl;
            work_val = (double)L * f0 * (x * u - lns);
        } else {
            double df = 0.0, wk = 0.0;
            double ft = wlc_ftilde_d(model, x, &df, &wk);
            f_val = f0 * ft;
            comp_val = (double)L / (f0 * df);
            work_val = (double)L * f0 * wk;
        }
    } else {
        // Extensible chain: y = x + f(x) / K_0, solve for x in [0, 1)
        double y = (double)qx;
        double c_ext = f0 / (double)k_st;
        double x = 0.0;
        if (y > 0.0) {
            double lo = 0.0, hi = 1.0 - 1e-7;
            // Smart initial guess
            x = (y < 0.85) ? y : (1.0 - 0.5 / sqrt(fmax(1.0, (y - 0.9) / c_ext)));
            if (x <= lo) x = 0.5 * y;
            if (x >= hi) x = 0.99;
            for (int it = 0; it < 16; it++) {
                double df = 0.0, ft = 0.0;
                if (model == BM_POLYMER_WLC_FJC) {
                    double u = inv_langevin_d(x);
                    double dl = 0.0;
                    (void)langevin_d(u, &dl, NULL);
                    ft = u;
                    df = 1.0 / dl;
                } else {
                    ft = wlc_ftilde_d(model, x, &df, NULL);
                }
                double res = x + c_ext * ft - y;
                if (res < 0.0) lo = x;
                else hi = x;
                if (fabs(res) <= 1e-10 * (1.0 + y)) break;
                double xn = x - res / (1.0 + c_ext * df);
                if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
                x = xn;
            }
        }
        if (model == BM_POLYMER_WLC_FJC) {
            double u = inv_langevin_d(x);
            double dl = 0.0, lns = 0.0;
            (void)langevin_d(u, &dl, &lns);
            f_val = f0 * u;
            comp_val = (double)L * (dl / f0 + 1.0 / (double)k_st);
            work_val = (double)L * (f0 * (x * u - lns) +
                                    0.5 * f_val * f_val / (double)k_st);
        } else {
            double df = 0.0, wk = 0.0;
            double ft = wlc_ftilde_d(model, x, &df, &wk);
            f_val = f0 * ft;
            comp_val = (double)L * (1.0 / (f0 * df) + 1.0 / (double)k_st);
            work_val = (double)L * (f0 * wk + 0.5 * f_val * f_val / (double)k_st);
        }
    }

    *f_out = (float)f_val;
    if (!isfinite(*f_out)) return PL_ST_NONFINITE;
    if (comp_out != NULL) {
        *comp_out = (float)comp_val;
        if (!isfinite(*comp_out)) return PL_ST_NONFINITE;
    }
    if (work_out != NULL) {
        *work_out = (float)work_val;
        if (!isfinite(*work_out)) return PL_ST_NONFINITE;
    }

    // Inverse evaluation: z(f) / L
    if (ext_out != NULL) {
        double ft_q = (double)qf / f0;
        double x_inv = 0.0;
        if (ft_q > 0.0) {
            if (model == BM_POLYMER_WLC_FJC) {
                x_inv = langevin_d(ft_q, NULL, NULL);
            } else {
                x_inv = wlc_inv_ftilde_d(model, ft_q);
            }
        }
        if (k_st > 0.0f) x_inv += (double)qf / (double)k_st;
        *ext_out = (float)x_inv;
        if (!isfinite(*ext_out)) return PL_ST_NONFINITE;
    }
    return 0u;
}

typedef struct wlc_worker_ctx {
    const float *qx_in;
    const float *qf_in;
    const float *pp_in;
    float *f_out;
    float *ext_out;
    float *comp_out;
    float *work_out;
    float *lp_out;
    const bm_polymer_wlc_params *par;
    uint32_t i0, i1;
    int want_stats;
    _Atomic uint32_t err;
    double tot_part[BM_POLYMER_MAX_THREADS];
    double aux_part[BM_POLYMER_MAX_THREADS];
    double sc_part[BM_POLYMER_MAX_THREADS];
    double ss_part[BM_POLYMER_MAX_THREADS];
    double pk_part[BM_POLYMER_MAX_THREADS];
} wlc_worker_ctx;

static void wlc_worker(void *raw, uint32_t tid, uint32_t parts)
{
    wlc_worker_ctx *w = (wlc_worker_ctx *)raw;
    const bm_polymer_wlc_params *par = w->par;
    const uint32_t n = w->i1 - w->i0;
    const uint32_t lo = w->i0 + (uint32_t)(((uint64_t)n * tid) / parts);
    const uint32_t hi = w->i0 + (uint32_t)(((uint64_t)n * (tid + 1u)) / parts);
    const int have_qf = (w->ext_out != NULL);
    const int have_pp = (w->pp_in != NULL);
    uint32_t lerr = 0u;
    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;

    // 4-wide NEON fast path for uniform WLC / eWLC / FJC
    uint32_t i = lo;
    if (!have_pp && par->model != BM_POLYMER_WLC_FJC) {
        double lp = (double)par->l_p0;
        if (par->l_bjerrum > 0.0f) {
            double beff = par->charge_spacing > par->l_bjerrum
                              ? (double)par->charge_spacing
                              : (double)par->l_bjerrum;
            double kb = (double)par->kappa_debye * beff;
            lp += (0.25 * (double)par->l_bjerrum) / (kb * kb);
        }
        const float lp_f = (float)lp;
        const float f0_f = (float)((double)par->kbt / lp);
        const float inv_f0_f = 1.0f / f0_f;
        const float L_f = par->contour_len;
        const float kst_f = par->k_stretch;
        const float inv_kst_f = kst_f > 0.0f ? (1.0f / kst_f) : 0.0f;
        const float c_ext_f = kst_f > 0.0f ? (f0_f / kst_f) : 0.0f;
        const float32x4_t v_one = vdupq_n_f32(1.0f);
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        const float32x4_t v_lim = vdupq_n_f32(1.0f - 1e-6f);
        const float32x4_t v_f0 = vdupq_n_f32(f0_f);
        const float32x4_t v_if0 = vdupq_n_f32(inv_f0_f);
        const float32x4_t v_L = vdupq_n_f32(L_f);
        const float32x4_t v_lp = vdupq_n_f32(lp_f);
        const float32x4_t v_ikst = vdupq_n_f32(inv_kst_f);
        const float32x4_t v_cext = vdupq_n_f32(c_ext_f);
        const int is_bouch = (par->model == BM_POLYMER_WLC_BOUCHIAT_EWLC);

        for (; i + 4u <= hi; i += 4u) {
            float32x4_t vy = vld1q_f32(w->qx_in + i);
            uint32x4_t y_fin = vceqq_f32(vsubq_f32(vy, vy), v_zero);
            uint32x4_t y_ok = (kst_f == 0.0f)
                                  ? vandq_u32(vcgeq_f32(vy, v_zero), vcleq_f32(vy, v_lim))
                                  : vandq_u32(vcgeq_f32(vy, v_zero), vcleq_f32(vy, vdupq_n_f32(1.8f)));
            int need_scalar = (vminvq_u32(vandq_u32(y_fin, y_ok)) == 0u);
            float32x4_t vqf = v_zero;
            if (have_qf && !need_scalar) {
                vqf = vld1q_f32(w->qf_in + i);
                uint32x4_t f_fin = vceqq_f32(vsubq_f32(vqf, vqf), v_zero);
                uint32x4_t f_ok = vandq_u32(vcgeq_f32(vqf, v_zero),
                                            vcleq_f32(vqf, vdupq_n_f32(1e6f * f0_f)));
                if (vminvq_u32(vandq_u32(f_fin, f_ok)) == 0u) need_scalar = 1;
            }
            if (need_scalar) {
                for (uint32_t k = 0u; k < 4u; k++) {
                    uint32_t idx = i + k;
                    uint32_t pe = wlc_eval_point(
                        par->model, par->kbt, par->l_p0, L_f, kst_f,
                        par->l_bjerrum, par->charge_spacing, par->kappa_debye,
                        w->qx_in[idx], have_qf, have_qf ? w->qf_in[idx] : 0.0f,
                        &w->f_out[idx],
                        w->ext_out ? &w->ext_out[idx] : NULL,
                        w->comp_out ? &w->comp_out[idx] : NULL,
                        w->work_out ? &w->work_out[idx] : NULL,
                        w->lp_out ? &w->lp_out[idx] : NULL);
                    lerr |= pe;
                    if (pe == 0u && w->want_stats) {
                        double fv = (double)w->f_out[idx];
                        l_tot += fv;
                        if (w->ext_out) l_aux += (double)w->ext_out[idx];
                        if (fabs(fv) > l_pk) l_pk = fabs(fv);
                        ssq_add_d(&l_sc, &l_ss, fv);
                    }
                }
                continue;
            }

            float32x4_t vx = vy;
            if (kst_f > 0.0f) {
                // Solve x + c_ext * ft(x) = y via safeguarded 4-wide NEON Newton
                float32x4_t vlo = v_zero;
                float32x4_t vhi = vdupq_n_f32(1.0f - 1e-6f);
                float32x4_t vhi_g = vsubq_f32(
                    v_one, vdivq_f32(vdupq_n_f32(0.5f),
                                     vsqrtq_f32(vmaxq_f32(
                                         v_one, vdivq_f32(vsubq_f32(vy, vdupq_n_f32(0.85f)),
                                                          v_cext)))));
                vx = vbslq_f32(vcltq_f32(vy, vdupq_n_f32(0.85f)), vy, vhi_g);
                vx = vmaxq_f32(v_zero, vminq_f32(vx, vdupq_n_f32(0.995f)));
                const float32x4_t v_tol_y = vmulq_f32(vdupq_n_f32(2e-7f), vy);
                for (int it = 0; it < 12; it++) {
                    float32x4_t inv = vdivq_f32(v_one, vsubq_f32(v_one, vx));
                    float32x4_t inv2 = vmulq_f32(inv, inv);
                    float32x4_t ft = vfmaq_f32(
                        vx, vmulq_f32(vdupq_n_f32(0.25f), vmulq_f32(vx, vsubq_f32(vdupq_n_f32(2.0f), vx))),
                        inv2);
                    float32x4_t df = vfmaq_f32(v_one, vdupq_n_f32(0.5f), vmulq_f32(inv2, inv));
                    if (is_bouch) {
                        float32x4_t x2 = vmulq_f32(vx, vx);
                        float32x4_t p = vdupq_n_f32((float)PL_B_A7);
                        p = vfmaq_f32(vdupq_n_f32((float)PL_B_A6), p, vx);
                        p = vfmaq_f32(vdupq_n_f32((float)PL_B_A5), p, vx);
                        p = vfmaq_f32(vdupq_n_f32((float)PL_B_A4), p, vx);
                        p = vfmaq_f32(vdupq_n_f32((float)PL_B_A3), p, vx);
                        p = vfmaq_f32(vdupq_n_f32((float)PL_B_A2), p, vx);
                        ft = vfmaq_f32(ft, p, x2);
                        float32x4_t dp = vdupq_n_f32((float)(7.0 * PL_B_A7));
                        dp = vfmaq_f32(vdupq_n_f32((float)(6.0 * PL_B_A6)), dp, vx);
                        dp = vfmaq_f32(vdupq_n_f32((float)(5.0 * PL_B_A5)), dp, vx);
                        dp = vfmaq_f32(vdupq_n_f32((float)(4.0 * PL_B_A4)), dp, vx);
                        dp = vfmaq_f32(vdupq_n_f32((float)(3.0 * PL_B_A3)), dp, vx);
                        dp = vfmaq_f32(vdupq_n_f32((float)(2.0 * PL_B_A2)), dp, vx);
                        df = vfmaq_f32(df, dp, vx);
                    }
                    float32x4_t res = vsubq_f32(vfmaq_f32(vx, v_cext, ft), vy);
                    uint32x4_t done = vcleq_f32(vabsq_f32(res), v_tol_y);
                    uint32x4_t lt0 = vcltq_f32(res, v_zero);
                    vlo = vbslq_f32(lt0, vx, vlo);
                    vhi = vbslq_f32(lt0, vhi, vx);
                    float32x4_t xn = vsubq_f32(vx, vdivq_f32(res, vfmaq_f32(v_one, v_cext, df)));
                    uint32x4_t inb = vandq_u32(vcgeq_f32(xn, vlo), vcleq_f32(xn, vhi));
                    float32x4_t next_x = vbslq_f32(
                        inb, xn, vmulq_f32(vdupq_n_f32(0.5f), vaddq_f32(vlo, vhi)));
                    vx = vbslq_f32(done, vx, next_x);
                }
            }

            float32x4_t inv = vdivq_f32(v_one, vsubq_f32(v_one, vx));
            float32x4_t inv2 = vmulq_f32(inv, inv);
            float32x4_t ft = vfmaq_f32(
                vx, vmulq_f32(vdupq_n_f32(0.25f), vmulq_f32(vx, vsubq_f32(vdupq_n_f32(2.0f), vx))),
                inv2);
            float32x4_t df = vfmaq_f32(v_one, vdupq_n_f32(0.5f), vmulq_f32(inv2, inv));
            float32x4_t x2 = vmulq_f32(vx, vx);
            float32x4_t wk = vfmaq_f32(vmulq_f32(vdupq_n_f32(0.5f), x2),
                                       vmulq_f32(vdupq_n_f32(0.25f), x2), inv);
            if (is_bouch) {
                float32x4_t p = vdupq_n_f32((float)PL_B_A7);
                p = vfmaq_f32(vdupq_n_f32((float)PL_B_A6), p, vx);
                p = vfmaq_f32(vdupq_n_f32((float)PL_B_A5), p, vx);
                p = vfmaq_f32(vdupq_n_f32((float)PL_B_A4), p, vx);
                p = vfmaq_f32(vdupq_n_f32((float)PL_B_A3), p, vx);
                p = vfmaq_f32(vdupq_n_f32((float)PL_B_A2), p, vx);
                ft = vfmaq_f32(ft, p, x2);

                float32x4_t dp = vdupq_n_f32((float)(7.0 * PL_B_A7));
                dp = vfmaq_f32(vdupq_n_f32((float)(6.0 * PL_B_A6)), dp, vx);
                dp = vfmaq_f32(vdupq_n_f32((float)(5.0 * PL_B_A5)), dp, vx);
                dp = vfmaq_f32(vdupq_n_f32((float)(4.0 * PL_B_A4)), dp, vx);
                dp = vfmaq_f32(vdupq_n_f32((float)(3.0 * PL_B_A3)), dp, vx);
                dp = vfmaq_f32(vdupq_n_f32((float)(2.0 * PL_B_A2)), dp, vx);
                df = vfmaq_f32(df, dp, vx);

                float32x4_t ip = vdupq_n_f32((float)(PL_B_A7 / 8.0));
                ip = vfmaq_f32(vdupq_n_f32((float)(PL_B_A6 / 7.0)), ip, vx);
                ip = vfmaq_f32(vdupq_n_f32((float)(PL_B_A5 / 6.0)), ip, vx);
                ip = vfmaq_f32(vdupq_n_f32((float)(PL_B_A4 / 5.0)), ip, vx);
                ip = vfmaq_f32(vdupq_n_f32((float)(PL_B_A3 / 4.0)), ip, vx);
                ip = vfmaq_f32(vdupq_n_f32((float)(PL_B_A2 / 3.0)), ip, vx);
                wk = vfmaq_f32(wk, ip, vmulq_f32(x2, vx));
            }
            float32x4_t fout = vmulq_f32(v_f0, ft);
            vst1q_f32(w->f_out + i, fout);
            if (w->comp_out != NULL) {
                float32x4_t c0 = vdivq_f32(v_if0, df);
                vst1q_f32(w->comp_out + i, vmulq_f32(v_L, vaddq_f32(c0, v_ikst)));
            }
            if (w->work_out != NULL) {
                float32x4_t w0 = vmulq_f32(v_f0, wk);
                if (kst_f > 0.0f) {
                    w0 = vfmaq_f32(w0, vmulq_f32(vdupq_n_f32(0.5f), fout),
                                   vmulq_f32(fout, v_ikst));
                }
                vst1q_f32(w->work_out + i, vmulq_f32(v_L, w0));
            }
            if (w->lp_out != NULL) vst1q_f32(w->lp_out + i, v_lp);

            if (have_qf) {
                // 4-wide NEON inverse z(f)/L via safeguarded Newton
                float32x4_t vft = vmulq_f32(vqf, v_if0);
                float32x4_t va = vmulq_f32(vdupq_n_f32(2.0f / 3.0f), vft);
                float32x4_t xg_lo = vdivq_f32(va, vaddq_f32(v_one, va));
                float32x4_t xg_hi = vsubq_f32(
                    v_one, vdivq_f32(vdupq_n_f32(0.5f),
                                     vsqrtq_f32(vaddq_f32(vft, vdupq_n_f32(0.75f)))));
                float32x4_t xi = vbslq_f32(vcltq_f32(vft, v_one), xg_lo, xg_hi);
                xi = vmaxq_f32(v_zero, vminq_f32(xi, vdupq_n_f32(1.0f - 1e-6f)));
                float32x4_t ilo = v_zero, ihi = vdupq_n_f32(1.0f - 1e-6f);
                for (int it = 0; it < 10; it++) {
                    float32x4_t iinv = vdivq_f32(v_one, vsubq_f32(v_one, xi));
                    float32x4_t iinv2 = vmulq_f32(iinv, iinv);
                    float32x4_t ift = vfmaq_f32(
                        xi, vmulq_f32(vdupq_n_f32(0.25f), vmulq_f32(xi, vsubq_f32(vdupq_n_f32(2.0f), xi))),
                        iinv2);
                    float32x4_t idf = vfmaq_f32(v_one, vdupq_n_f32(0.5f),
                                                vmulq_f32(iinv2, iinv));
                    if (is_bouch) {
                        float32x4_t xi2 = vmulq_f32(xi, xi);
                        float32x4_t p = vdupq_n_f32((float)PL_B_A7);
                        p = vfmaq_f32(vdupq_n_f32((float)PL_B_A6), p, xi);
                        p = vfmaq_f32(vdupq_n_f32((float)PL_B_A5), p, xi);
                        p = vfmaq_f32(vdupq_n_f32((float)PL_B_A4), p, xi);
                        p = vfmaq_f32(vdupq_n_f32((float)PL_B_A3), p, xi);
                        p = vfmaq_f32(vdupq_n_f32((float)PL_B_A2), p, xi);
                        ift = vfmaq_f32(ift, p, xi2);
                        float32x4_t dp = vdupq_n_f32((float)(7.0 * PL_B_A7));
                        dp = vfmaq_f32(vdupq_n_f32((float)(6.0 * PL_B_A6)), dp, xi);
                        dp = vfmaq_f32(vdupq_n_f32((float)(5.0 * PL_B_A5)), dp, xi);
                        dp = vfmaq_f32(vdupq_n_f32((float)(4.0 * PL_B_A4)), dp, xi);
                        dp = vfmaq_f32(vdupq_n_f32((float)(3.0 * PL_B_A3)), dp, xi);
                        dp = vfmaq_f32(vdupq_n_f32((float)(2.0 * PL_B_A2)), dp, xi);
                        idf = vfmaq_f32(idf, dp, xi);
                    }
                    float32x4_t ires = vsubq_f32(ift, vft);
                    uint32x4_t idone = vcleq_f32(
                        vabsq_f32(ires),
                        vmulq_f32(vdupq_n_f32(2e-7f), vft));
                    uint32x4_t lt0 = vcltq_f32(ires, v_zero);
                    ilo = vbslq_f32(lt0, xi, ilo);
                    ihi = vbslq_f32(lt0, ihi, xi);
                    float32x4_t xn = vsubq_f32(xi, vdivq_f32(ires, idf));
                    uint32x4_t inb = vandq_u32(vcgeq_f32(xn, ilo), vcleq_f32(xn, ihi));
                    float32x4_t nxt_i = vbslq_f32(
                        inb, xn, vmulq_f32(vdupq_n_f32(0.5f), vaddq_f32(ilo, ihi)));
                    xi = vbslq_f32(idone, xi, nxt_i);
                }
                xi = vbslq_f32(vcleq_f32(vft, v_zero), v_zero, xi);
                if (kst_f > 0.0f) xi = vfmaq_f32(xi, vqf, v_ikst);
                vst1q_f32(w->ext_out + i, xi);
            }
            for (uint32_t k = 0u; k < 4u; k++) {
                uint32_t idx = i + k;
                if (!isfinite(w->f_out[idx]) ||
                    (w->ext_out && !isfinite(w->ext_out[idx])) ||
                    (w->comp_out && !isfinite(w->comp_out[idx])) ||
                    (w->work_out && !isfinite(w->work_out[idx]))) {
                    lerr |= PL_ST_NONFINITE;
                } else if (w->want_stats) {
                    double fv = (double)w->f_out[idx];
                    l_tot += fv;
                    if (w->ext_out) l_aux += (double)w->ext_out[idx];
                    if (fabs(fv) > l_pk) l_pk = fabs(fv);
                    ssq_add_d(&l_sc, &l_ss, fv);
                }
            }
        }
    } else if (!have_pp && par->k_stretch == 0.0f &&
               par->model == BM_POLYMER_WLC_FJC) {
        // 4-wide NEON fast path for uniform inextensible FJC (uses neon_exp/neon_log)
        double lp = (double)par->l_p0;
        if (par->l_bjerrum > 0.0f) {
            double beff = par->charge_spacing > par->l_bjerrum
                              ? (double)par->charge_spacing
                              : (double)par->l_bjerrum;
            double kb = (double)par->kappa_debye * beff;
            lp += (0.25 * (double)par->l_bjerrum) / (kb * kb);
        }
        const float lp_f = (float)lp;
        const float f0_f = (float)((double)par->kbt / (2.0 * lp));
        const float L_f = par->contour_len;
        const float32x4_t v_one = vdupq_n_f32(1.0f);
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        const float32x4_t v_f0 = vdupq_n_f32(f0_f);
        const float32x4_t v_if0 = vdupq_n_f32(1.0f / f0_f);
        const float32x4_t v_L = vdupq_n_f32(L_f);
        const float32x4_t v_lp = vdupq_n_f32(lp_f);

        for (; i + 4u <= hi; i += 4u) {
            float32x4_t vx = vld1q_f32(w->qx_in + i);
            uint32x4_t x_ok = vandq_u32(
                vceqq_f32(vsubq_f32(vx, vx), v_zero),
                vandq_u32(vcgtq_f32(vx, vdupq_n_f32(1e-3f)),
                          vcltq_f32(vx, vdupq_n_f32(0.95f))));
            int need_scalar = (vminvq_u32(x_ok) == 0u);
            float32x4_t vqf = v_zero;
            if (have_qf && !need_scalar) {
                vqf = vld1q_f32(w->qf_in + i);
                uint32x4_t f_ok = vandq_u32(
                    vceqq_f32(vsubq_f32(vqf, vqf), v_zero),
                    vandq_u32(vcgtq_f32(vqf, vdupq_n_f32(1e-3f * f0_f)),
                              vcltq_f32(vqf, vdupq_n_f32(18.0f * f0_f))));
                if (vminvq_u32(f_ok) == 0u) need_scalar = 1;
            }
            if (need_scalar) {
                for (uint32_t k = 0u; k < 4u; k++) {
                    uint32_t idx = i + k;
                    uint32_t pe = wlc_eval_point(
                        par->model, par->kbt, par->l_p0, L_f, 0.0f,
                        par->l_bjerrum, par->charge_spacing, par->kappa_debye,
                        w->qx_in[idx], have_qf, have_qf ? w->qf_in[idx] : 0.0f,
                        &w->f_out[idx],
                        w->ext_out ? &w->ext_out[idx] : NULL,
                        w->comp_out ? &w->comp_out[idx] : NULL,
                        w->work_out ? &w->work_out[idx] : NULL,
                        w->lp_out ? &w->lp_out[idx] : NULL);
                    lerr |= pe;
                    if (pe == 0u && w->want_stats) {
                        double fv = (double)w->f_out[idx];
                        l_tot += fv;
                        if (w->ext_out) l_aux += (double)w->ext_out[idx];
                        if (fabs(fv) > l_pk) l_pk = fabs(fv);
                        ssq_add_d(&l_sc, &l_ss, fv);
                    }
                }
                continue;
            }
            // Kröger-Padé + 3 Newton iterations in 4-wide NEON
            float32x4_t num = vfmaq_f32(vfmaq_f32(vdupq_n_f32(3.0f), vdupq_n_f32(-2.6f), vx),
                                        vdupq_n_f32(0.7f), vmulq_f32(vx, vx));
            float32x4_t den = vmulq_f32(vsubq_f32(v_one, vx),
                                        vfmaq_f32(v_one, vdupq_n_f32(0.1f), vx));
            float32x4_t vu = vdivq_f32(vmulq_f32(vx, num), den);
            for (int it = 0; it < 4; it++) {
                float32x4_t e2 = neon_exp_f32x4(vmulq_f32(vdupq_n_f32(-2.0f), vu));
                float32x4_t ome2 = vsubq_f32(v_one, e2);
                float32x4_t coth = vdivq_f32(vaddq_f32(v_one, e2), ome2);
                float32x4_t invu = vdivq_f32(v_one, vu);
                float32x4_t lv = vsubq_f32(vsubq_f32(coth, invu), vx);
                float32x4_t ep = neon_exp_f32x4(vu);
                float32x4_t sh = vmulq_f32(vdupq_n_f32(0.5f), vmulq_f32(ep, ome2));
                float32x4_t dl = vsubq_f32(vmulq_f32(invu, invu),
                                           vdivq_f32(v_one, vmulq_f32(sh, sh)));
                vu = vsubq_f32(vu, vdivq_f32(lv, dl));
            }
            vst1q_f32(w->f_out + i, vmulq_f32(v_f0, vu));
            if (w->comp_out != NULL || w->work_out != NULL) {
                float32x4_t e2 = neon_exp_f32x4(vmulq_f32(vdupq_n_f32(-2.0f), vu));
                float32x4_t ome2 = vsubq_f32(v_one, e2);
                if (w->comp_out != NULL) {
                    float32x4_t invu = vdivq_f32(v_one, vu);
                    float32x4_t sh = vmulq_f32(vdupq_n_f32(0.5f),
                                               vmulq_f32(neon_exp_f32x4(vu), ome2));
                    float32x4_t dl = vsubq_f32(vmulq_f32(invu, invu),
                                               vdivq_f32(v_one, vmulq_f32(sh, sh)));
                    vst1q_f32(w->comp_out + i, vmulq_f32(vmulq_f32(v_L, v_if0), dl));
                }
                if (w->work_out != NULL) {
                    float32x4_t lns = vaddq_f32(
                        vu, neon_log_f32x4(vdivq_f32(vmulq_f32(vdupq_n_f32(0.5f), ome2), vu)));
                    float32x4_t wk = vsubq_f32(vmulq_f32(vx, vu), lns);
                    vst1q_f32(w->work_out + i, vmulq_f32(vmulq_f32(v_L, v_f0), wk));
                }
            }
            if (w->lp_out != NULL) vst1q_f32(w->lp_out + i, v_lp);
            if (have_qf) {
                float32x4_t uq = vmulq_f32(vqf, v_if0);
                float32x4_t e2 = neon_exp_f32x4(vmulq_f32(vdupq_n_f32(-2.0f), uq));
                float32x4_t coth = vdivq_f32(vaddq_f32(v_one, e2), vsubq_f32(v_one, e2));
                vst1q_f32(w->ext_out + i, vsubq_f32(coth, vdivq_f32(v_one, uq)));
            }
            for (uint32_t k = 0u; k < 4u; k++) {
                uint32_t idx = i + k;
                if (!isfinite(w->f_out[idx]) ||
                    (w->ext_out && !isfinite(w->ext_out[idx])) ||
                    (w->comp_out && !isfinite(w->comp_out[idx])) ||
                    (w->work_out && !isfinite(w->work_out[idx]))) {
                    lerr |= PL_ST_NONFINITE;
                } else if (w->want_stats) {
                    double fv = (double)w->f_out[idx];
                    l_tot += fv;
                    if (w->ext_out) l_aux += (double)w->ext_out[idx];
                    if (fabs(fv) > l_pk) l_pk = fabs(fv);
                    ssq_add_d(&l_sc, &l_ss, fv);
                }
            }
        }
    }

    for (; i < hi; i++) {
        float lp0 = have_pp ? w->pp_in[(size_t)i * 4u + 0u] : par->l_p0;
        float L = have_pp ? w->pp_in[(size_t)i * 4u + 1u] : par->contour_len;
        float kst = have_pp ? w->pp_in[(size_t)i * 4u + 2u] : par->k_stretch;
        float kd = have_pp ? w->pp_in[(size_t)i * 4u + 3u] : par->kappa_debye;
        uint32_t pe = wlc_eval_point(
            par->model, par->kbt, lp0, L, kst, par->l_bjerrum,
            par->charge_spacing, kd, w->qx_in[i], have_qf,
            have_qf ? w->qf_in[i] : 0.0f, &w->f_out[i],
            w->ext_out ? &w->ext_out[i] : NULL,
            w->comp_out ? &w->comp_out[i] : NULL,
            w->work_out ? &w->work_out[i] : NULL,
            w->lp_out ? &w->lp_out[i] : NULL);
        lerr |= pe;
        if (pe == 0u && w->want_stats) {
            double fv = (double)w->f_out[i];
            l_tot += fv;
            if (w->ext_out) l_aux += (double)w->ext_out[i];
            if (fabs(fv) > l_pk) l_pk = fabs(fv);
            ssq_add_d(&l_sc, &l_ss, fv);
        }
    }

    if (lerr != 0u) atomic_fetch_or(&w->err, lerr);
    if (w->want_stats) {
        w->tot_part[tid] = l_tot;
        w->aux_part[tid] = l_aux;
        w->sc_part[tid] = l_sc;
        w->ss_part[tid] = l_ss;
        w->pk_part[tid] = l_pk;
    }
}

BM_POLYMER_HIDDEN bm_status bm_polymer_cpu_wlc_range(
    const float *query_x_in, const float *query_f_in,
    const float *point_params_in, float *force_out, float *ext_inv_out,
    float *compliance_out, float *work_out, float *lp_eff_out,
    const bm_polymer_wlc_params *params, uint32_t i0, uint32_t i1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    if (i0 >= i1) return BM_OK;
    wlc_worker_ctx w;
    memset(&w, 0, sizeof w);
    w.qx_in = query_x_in;
    w.qf_in = query_f_in;
    w.pp_in = point_params_in;
    w.f_out = force_out;
    w.ext_out = ext_inv_out;
    w.comp_out = compliance_out;
    w.work_out = work_out;
    w.lp_out = lp_eff_out;
    w.par = params;
    w.i0 = i0;
    w.i1 = i1;
    w.want_stats = (tot_out != NULL);
    atomic_init(&w.err, 0u);

    uint32_t nt = resolve_threads(params->threads, i1 - i0, 256u);
    pl_pool_run(wlc_worker, &w, nt);
    bm_status st = flags_to_status(atomic_load(&w.err));
    if (st != BM_OK) return st;

    if (tot_out != NULL) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            tot += w.tot_part[t];
            aux += w.aux_part[t];
            if (w.pk_part[t] > pk) pk = w.pk_part[t];
            ssq_merge_d(&sc, &ss, w.sc_part[t], w.ss_part[t]);
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_polymer_wlc_f32(const float *query_x_in,
                                 const float *query_f_in,
                                 const float *point_params_in, float *force_out,
                                 float *ext_inv_out, float *compliance_out,
                                 float *work_out, float *lp_eff_out,
                                 const bm_polymer_wlc_params *params,
                                 bm_polymer_info *info)
{
    bm_status st = bm_polymer_wlc_params_check(params);
    if (st != BM_OK) return st;
    if (query_x_in == NULL || force_out == NULL) return BM_ERR_ARG;
    if (ext_inv_out != NULL && query_f_in == NULL) return BM_ERR_ARG;
    const size_t n = params->n_points;
    const size_t bn = n * sizeof(float);
    const size_t bpp = n * 4u * sizeof(float);
    const pl_ptr_range ins[3] = {
        {query_x_in, bn},
        {query_f_in, ext_inv_out != NULL ? bn : 0u},
        {point_params_in, point_params_in != NULL ? bpp : 0u},
    };
    const pl_ptr_range outs[5] = {
        {force_out, bn},
        {ext_inv_out, ext_inv_out != NULL ? bn : 0u},
        {compliance_out, compliance_out != NULL ? bn : 0u},
        {work_out, work_out != NULL ? bn : 0u},
        {lp_eff_out, lp_eff_out != NULL ? bn : 0u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_polymer_cpu_wlc_range(
        query_x_in, query_f_in, point_params_in, force_out, ext_inv_out,
        compliance_out, work_out, lp_eff_out, params, 0u, (uint32_t)n,
        info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)n;
        info->iterations = 1u;
        info->counts[0] = params->model;
        info->total_value = tot / (double)n;
        info->aux_value = ext_inv_out != NULL ? (aux / (double)n) : 0.0;
        info->output_rms = sc > 0.0 ? sc * sqrt(ss / (double)n) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Log-Conformation SPD Constitutive ODE Engine
// (Oldroyd-B, Giesekus, FENE-P & Rolie-Poly)
// ---------------------------------------------------------------------------

// Overflow-safe exact 3x3 symmetric Jacobi eigensolver:
// A = {a00, a11, a22, a01, a02, a12} -> evals e[3], columns of Q in Q[9] row-major
static void sym3_jacobi_d(const double a[6], double e[3], double Q[9])
{
    double amax = 0.0;
    for (int i = 0; i < 6; i++) {
        double v = fabs(a[i]);
        if (v > amax) amax = v;
    }
    Q[0] = 1.0; Q[1] = 0.0; Q[2] = 0.0;
    Q[3] = 0.0; Q[4] = 1.0; Q[5] = 0.0;
    Q[6] = 0.0; Q[7] = 0.0; Q[8] = 1.0;
    if (amax == 0.0) {
        e[0] = 0.0; e[1] = 0.0; e[2] = 0.0;
        return;
    }
    double inv_s = 1.0 / amax;
    double m00 = a[0] * inv_s, m11 = a[1] * inv_s, m22 = a[2] * inv_s;
    double m01 = a[3] * inv_s, m02 = a[4] * inv_s, m12 = a[5] * inv_s;

    for (int sw = 0; sw < 8; sw++) {
        double off = fabs(m01) + fabs(m02) + fabs(m12);
        if (off < 1e-14) break;
        // Rotate (0, 1)
        if (fabs(m01) > 1e-15) {
            double tau = 0.5 * (m11 - m00) / m01;
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            m00 -= t * m01; m11 += t * m01; m01 = 0.0;
            double n02 = c * m02 - s * m12, n12 = s * m02 + c * m12;
            m02 = n02; m12 = n12;
            for (int r = 0; r < 3; r++) {
                double q0 = Q[r * 3 + 0], q1 = Q[r * 3 + 1];
                Q[r * 3 + 0] = c * q0 - s * q1;
                Q[r * 3 + 1] = s * q0 + c * q1;
            }
        }
        // Rotate (0, 2)
        if (fabs(m02) > 1e-15) {
            double tau = 0.5 * (m22 - m00) / m02;
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            m00 -= t * m02; m22 += t * m02; m02 = 0.0;
            double n01 = c * m01 - s * m12, n12 = s * m01 + c * m12;
            m01 = n01; m12 = n12;
            for (int r = 0; r < 3; r++) {
                double q0 = Q[r * 3 + 0], q2 = Q[r * 3 + 2];
                Q[r * 3 + 0] = c * q0 - s * q2;
                Q[r * 3 + 2] = s * q0 + c * q2;
            }
        }
        // Rotate (1, 2)
        if (fabs(m12) > 1e-15) {
            double tau = 0.5 * (m22 - m11) / m12;
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            m11 -= t * m12; m22 += t * m12; m12 = 0.0;
            double n01 = c * m01 - s * m02, n02 = s * m01 + c * m02;
            m01 = n01; m02 = n02;
            for (int r = 0; r < 3; r++) {
                double q1 = Q[r * 3 + 1], q2 = Q[r * 3 + 2];
                Q[r * 3 + 1] = c * q1 - s * q2;
                Q[r * 3 + 2] = s * q1 + c * q2;
            }
        }
    }
    e[0] = m00 * amax;
    e[1] = m11 * amax;
    e[2] = m22 * amax;
}

static inline void sym3_reconstruct_d(const double Q[9], const double d[3],
                                      double out[6])
{
    out[0] = Q[0] * Q[0] * d[0] + Q[1] * Q[1] * d[1] + Q[2] * Q[2] * d[2];
    out[1] = Q[3] * Q[3] * d[0] + Q[4] * Q[4] * d[1] + Q[5] * Q[5] * d[2];
    out[2] = Q[6] * Q[6] * d[0] + Q[7] * Q[7] * d[1] + Q[8] * Q[8] * d[2];
    out[3] = Q[0] * Q[3] * d[0] + Q[1] * Q[4] * d[1] + Q[2] * Q[5] * d[2];
    out[4] = Q[0] * Q[6] * d[0] + Q[1] * Q[7] * d[1] + Q[2] * Q[8] * d[2];
    out[5] = Q[3] * Q[6] * d[0] + Q[4] * Q[7] * d[1] + Q[5] * Q[8] * d[2];
}

// Compute Q * M_sym * Q^T where M_sym = {m00, m11, m22, m01, m02, m12}
static inline void sym3_rotate_back_d(const double Q[9], const double M[6],
                                      double out[6])
{
    double T[9];
    // T = Q * M_sym (3x3)
    for (int r = 0; r < 3; r++) {
        double q0 = Q[r * 3 + 0], q1 = Q[r * 3 + 1], q2 = Q[r * 3 + 2];
        T[r * 3 + 0] = q0 * M[0] + q1 * M[3] + q2 * M[4];
        T[r * 3 + 1] = q0 * M[3] + q1 * M[1] + q2 * M[5];
        T[r * 3 + 2] = q0 * M[4] + q1 * M[5] + q2 * M[2];
    }
    out[0] = T[0] * Q[0] + T[1] * Q[1] + T[2] * Q[2];
    out[1] = T[3] * Q[3] + T[4] * Q[4] + T[5] * Q[5];
    out[2] = T[6] * Q[6] + T[7] * Q[7] + T[8] * Q[8];
    out[3] = T[0] * Q[3] + T[1] * Q[4] + T[2] * Q[5];
    out[4] = T[0] * Q[6] + T[1] * Q[7] + T[2] * Q[8];
    out[5] = T[3] * Q[6] + T[4] * Q[7] + T[5] * Q[8];
}

// Overflow-free Fattal-Kupferman off-diagonal weight for delta = psi_j - psi_i:
// w_ij = L_ij * (delta / (1 - e^-delta)) + L_ji * (delta * e^-delta / (1 - e^-delta))
static inline double fk_offdiag_d(double Lij, double Lji, double psi_i,
                                  double psi_j)
{
    double del = psi_j - psi_i;
    if (fabs(del) < 1e-4) {
        double d2 = del * del;
        double c = 1.0 - d2 / 24.0 + (7.0 / 5760.0) * d2 * d2;
        double e_p = 1.0 + 0.5 * del + d2 / 8.0 + (del * d2) / 48.0;
        double e_m = 1.0 - 0.5 * del + d2 / 8.0 - (del * d2) / 48.0;
        return (Lij * e_p + Lji * e_m) * c;
    }
    if (del > 0.0) {
        double em = (del > 700.0) ? 0.0 : exp(-del);
        double fac = del / (1.0 - em);
        return Lij * fac + Lji * (fac * em);
    }
    double ad = -del;
    double em = (ad > 700.0) ? 0.0 : exp(-ad);
    double fac = ad / (1.0 - em);
    return Lij * (fac * em) + Lji * fac;
}

// Evaluates log-conformation RHS dPsi/dt = Q * dPsi_tilde * Q^T.
// If relax_on == 0, evaluates pure convection (used in Strang FENE-P).
static int logconf_rhs_d(const double psi[6], const double L[9], int model,
                         double inv_lam, double alpha_g, double lmax_sq,
                         double inv_lam_r, double beta_ccr, double delta_ccr,
                         int relax_on, double dpsi[6])
{
    double ev[3], Q[9];
    sym3_jacobi_d(psi, ev, Q);
    // Compute L_tilde = Q^T * L * Q
    double LQ[9], Lt[9];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            LQ[r * 3 + c] = L[r * 3 + 0] * Q[0 * 3 + c] +
                            L[r * 3 + 1] * Q[1 * 3 + c] +
                            L[r * 3 + 2] * Q[2 * 3 + c];
        }
    }
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            Lt[r * 3 + c] = Q[0 * 3 + r] * LQ[0 * 3 + c] +
                            Q[1 * 3 + r] * LQ[1 * 3 + c] +
                            Q[2 * 3 + r] * LQ[2 * 3 + c];
        }
    }

    double dp_t[6];
    double rel[3] = {0.0, 0.0, 0.0};
    if (relax_on) {
        if (model == BM_POLYMER_CONST_OLDROYD_B) {
            for (int k = 0; k < 3; k++) {
                double em = (ev[k] < -700.0) ? 1e300 : exp(-ev[k]);
                rel[k] = -inv_lam * (1.0 - em);
            }
        } else if (model == BM_POLYMER_CONST_GIESEKUS) {
            for (int k = 0; k < 3; k++) {
                if (ev[k] > 700.0 || ev[k] < -700.0) return 0;
                double a = exp(ev[k]), em = 1.0 / a;
                rel[k] = -inv_lam * ((1.0 - em) + alpha_g * (a - 2.0 + em));
            }
        } else if (model == BM_POLYMER_CONST_FENEP) {
            if (ev[0] > 700.0 || ev[1] > 700.0 || ev[2] > 700.0) return 0;
            double a0 = exp(ev[0]), a1 = exp(ev[1]), a2 = exp(ev[2]);
            double tr = a0 + a1 + a2;
            if (!(tr < lmax_sq - 1e-12 * lmax_sq)) return 0;
            double fp = (lmax_sq - 3.0) / (lmax_sq - tr);
            rel[0] = -inv_lam * (fp - 1.0 / a0);
            rel[1] = -inv_lam * (fp - 1.0 / a1);
            rel[2] = -inv_lam * (fp - 1.0 / a2);
        } else {
            // Rolie-Poly
            if (ev[0] > 700.0 || ev[1] > 700.0 || ev[2] > 700.0) return 0;
            double a[3] = {exp(ev[0]), exp(ev[1]), exp(ev[2])};
            double tr = a[0] + a[1] + a[2];
            double lam_s = sqrt(fmax(tr / 3.0, 1e-30));
            double ks = 1.0;
            if (lmax_sq > 3.0) {
                double lm2 = lmax_sq / 3.0;
                double denom = lm2 - tr / 3.0;
                if (!(denom > 1e-12 * lm2)) return 0;
                ks = (lm2 - 1.0) / denom;
            }
            double stretch_fac = 2.0 * inv_lam_r * ks * (1.0 - 1.0 / lam_s);
            double ccr_fac = beta_ccr * pow(lam_s, 2.0 * delta_ccr);
            for (int k = 0; k < 3; k++) {
                double em = 1.0 / a[k];
                double r_d = -inv_lam * (1.0 - em);
                double r_s = -stretch_fac * (1.0 + ccr_fac * (1.0 - em));
                rel[k] = r_d + r_s;
            }
        }
    }

    dp_t[0] = 2.0 * Lt[0] + rel[0];
    dp_t[1] = 2.0 * Lt[4] + rel[1];
    dp_t[2] = 2.0 * Lt[8] + rel[2];
    dp_t[3] = fk_offdiag_d(Lt[1], Lt[3], ev[0], ev[1]);
    dp_t[4] = fk_offdiag_d(Lt[2], Lt[6], ev[0], ev[2]);
    dp_t[5] = fk_offdiag_d(Lt[5], Lt[7], ev[1], ev[2]);
    sym3_rotate_back_d(Q, dp_t, dpsi);
    for (int i = 0; i < 6; i++) {
        if (!isfinite(dpsi[i])) return 0;
    }
    return 1;
}

// Exact unconditionally SPD & tr(A) < L_max^2 implicit FENE-P relaxation step
static void fenep_implicit_relax_d(double psi[6], double dt_sub, double inv_lam,
                                   double lmax_sq)
{
    double ev[3], Q[9];
    sym3_jacobi_d(psi, ev, Q);
    double a0 = exp(fmin(ev[0], 60.0));
    double a1 = exp(fmin(ev[1], 60.0));
    double a2 = exp(fmin(ev[2], 60.0));
    double s0 = a0 + a1 + a2;
    double alpha = dt_sub * inv_lam;
    double b = lmax_sq;
    // Exact closed-form quadratic: S^2 - [b(1+alpha) + s0] S + b(s0 + 3 alpha) = 0
    double B = b * (1.0 + alpha) + s0;
    double C = b * (s0 + 3.0 * alpha);
    double cb = C / B;
    double disc_s = sqrt(fmax(0.0, 1.0 - (4.0 * cb) / B));
    double S_new = (2.0 * cb) / (1.0 + disc_s);
    if (S_new >= b * (1.0 - 1e-12)) S_new = b * (1.0 - 1e-12);
    double fp = (b - 3.0) / (b - S_new);
    double inv_den = 1.0 / (1.0 + alpha * fp);
    double ev_new[3];
    ev_new[0] = log(fmax((a0 + alpha) * inv_den, 1e-30));
    ev_new[1] = log(fmax((a1 + alpha) * inv_den, 1e-30));
    ev_new[2] = log(fmax((a2 + alpha) * inv_den, 1e-30));
    sym3_reconstruct_d(Q, ev_new, psi);
}

static void eval_const_stress_d(const double A[6], int model, double gp,
                                double lmax_sq, double tau_out[6])
{
    double tr = A[0] + A[1] + A[2];
    double fp = 1.0;
    if (model == BM_POLYMER_CONST_FENEP) {
        fp = (lmax_sq - 3.0) / fmax(lmax_sq - tr, 1e-12 * lmax_sq);
    }
    tau_out[0] = gp * (fp * A[0] - 1.0);
    tau_out[1] = gp * (fp * A[1] - 1.0);
    tau_out[2] = gp * (fp * A[2] - 1.0);
    tau_out[3] = gp * (fp * A[3]);
    tau_out[4] = gp * (fp * A[4]);
    tau_out[5] = gp * (fp * A[5]);
}

static uint32_t const_solve_one(const float a_init[6], const float flow[12],
                                const float mat[8], uint32_t n_steps, float dt,
                                float a_out[6], float stress_out[6],
                                float *obs_out, float *hist_out)
{
    for (int k = 0; k < 6; k++) {
        if (!isfinite(a_init[k])) return PL_ST_NONFINITE;
    }
    for (int k = 0; k < 12; k++) {
        if (!isfinite(flow[k])) return PL_ST_NONFINITE;
    }
    for (int k = 0; k < 8; k++) {
        if (!isfinite(mat[k])) return PL_ST_NONFINITE;
    }
    int model = (int)rintf(mat[0]);
    if (fabsf(mat[0] - (float)model) > 1e-5f || model < 0 || model > 3) {
        return PL_ST_RANGE;
    }
    float eta_p = mat[1], lam = mat[2], alpha_g = mat[3], lmax_sq = mat[4];
    float lam_r = mat[5], beta_ccr = mat[6], delta_ccr = mat[7];
    float omega_osc = flow[9];
    if (!check_pos_f32(eta_p) || !check_pos_f32(lam) || omega_osc < 0.0f) {
        return PL_ST_RANGE;
    }
    if (model == BM_POLYMER_CONST_GIESEKUS &&
        (alpha_g < 0.0f || alpha_g > 1.0f)) {
        return PL_ST_RANGE;
    }
    if (model == BM_POLYMER_CONST_FENEP && !(lmax_sq > 3.0f)) {
        return PL_ST_RANGE;
    }
    if (model == BM_POLYMER_CONST_ROLIE_POLY) {
        if (!check_pos_f32(lam_r) || beta_ccr < 0.0f || beta_ccr > 1.0f ||
            (lmax_sq != 0.0f && !(lmax_sq > 3.0f))) {
            return PL_ST_RANGE;
        }
    }

    double A0[6], ev0[3], Q0[9];
    for (int k = 0; k < 6; k++) A0[k] = (double)a_init[k];
    sym3_jacobi_d(A0, ev0, Q0);
    if (!(ev0[0] >= (double)FLT_MIN) || !(ev0[1] >= (double)FLT_MIN) ||
        !(ev0[2] >= (double)FLT_MIN)) {
        return PL_ST_RANGE;
    }
    if (model == BM_POLYMER_CONST_FENEP &&
        !((ev0[0] + ev0[1] + ev0[2]) < (double)lmax_sq)) {
        return PL_ST_RANGE;
    }

    double psi[6], log_ev[3] = {log(ev0[0]), log(ev0[1]), log(ev0[2])};
    sym3_reconstruct_d(Q0, log_ev, psi);

    const double gp = (double)eta_p / (double)lam;
    const double inv_lam = 1.0 / (double)lam;
    const double inv_lam_r =
        (model == BM_POLYMER_CONST_ROLIE_POLY) ? (1.0 / (double)lam_r) : 0.0;
    const double dt_d = (double)dt;
    double Lbase[9];
    for (int k = 0; k < 9; k++) Lbase[k] = (double)flow[k];

    if (hist_out != NULL) {
        double tau0[6];
        eval_const_stress_d(A0, model, gp, (double)lmax_sq, tau0);
        hist_out[0] = (float)tau0[3];
        hist_out[1] = (float)(tau0[0] - tau0[1]);
        hist_out[2] = (float)(tau0[1] - tau0[2]);
        hist_out[3] = (float)(tau0[0] - tau0[1]);
        for (int k = 0; k < 4; k++) {
            if (!isfinite(hist_out[k])) return PL_ST_NONFINITE;
        }
    }

    for (uint32_t st = 0u; st < n_steps; st++) {
        double t0 = (double)st * dt_d;
        double tm = t0 + 0.5 * dt_d;
        double t1 = t0 + dt_d;
        double s0 = (omega_osc > 0.0f) ? cos((double)omega_osc * t0) : 1.0;
        double sm = (omega_osc > 0.0f) ? cos((double)omega_osc * tm) : 1.0;
        double s1 = (omega_osc > 0.0f) ? cos((double)omega_osc * t1) : 1.0;
        double L0[9], Lm[9], L1[9];
        for (int k = 0; k < 9; k++) {
            L0[k] = Lbase[k] * s0;
            Lm[k] = Lbase[k] * sm;
            L1[k] = Lbase[k] * s1;
        }

        // Try 4th-order RK4 on full log-conformation RHS
        double k1[6], k2[6], k3[6], k4[6], pt[6];
        int rk_ok = logconf_rhs_d(psi, L0, model, inv_lam, (double)alpha_g,
                                  (double)lmax_sq, inv_lam_r, (double)beta_ccr,
                                  (double)delta_ccr, 1, k1);
        if (rk_ok) {
            for (int i = 0; i < 6; i++) pt[i] = psi[i] + 0.5 * dt_d * k1[i];
            rk_ok = logconf_rhs_d(pt, Lm, model, inv_lam, (double)alpha_g,
                                  (double)lmax_sq, inv_lam_r, (double)beta_ccr,
                                  (double)delta_ccr, 1, k2);
        }
        if (rk_ok) {
            for (int i = 0; i < 6; i++) pt[i] = psi[i] + 0.5 * dt_d * k2[i];
            rk_ok = logconf_rhs_d(pt, Lm, model, inv_lam, (double)alpha_g,
                                  (double)lmax_sq, inv_lam_r, (double)beta_ccr,
                                  (double)delta_ccr, 1, k3);
        }
        if (rk_ok) {
            for (int i = 0; i < 6; i++) pt[i] = psi[i] + dt_d * k3[i];
            rk_ok = logconf_rhs_d(pt, L1, model, inv_lam, (double)alpha_g,
                                  (double)lmax_sq, inv_lam_r, (double)beta_ccr,
                                  (double)delta_ccr, 1, k4);
        }
        if (rk_ok) {
            double psi_n[6];
            for (int i = 0; i < 6; i++) {
                psi_n[i] = psi[i] + (dt_d / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
            if (model == BM_POLYMER_CONST_FENEP) {
                double evc[3], Qc[9];
                sym3_jacobi_d(psi_n, evc, Qc);
                if (evc[0] > 60.0 || evc[1] > 60.0 || evc[2] > 60.0 ||
                    (exp(evc[0]) + exp(evc[1]) + exp(evc[2])) >=
                        (double)lmax_sq * (1.0 - 1e-6)) {
                    rk_ok = 0;
                }
            }
            if (rk_ok) {
                memcpy(psi, psi_n, sizeof psi);
            }
        }
        // Stiff FENE-P Strang fallback: half exact implicit quadratic + RK4 conv + half implicit
        if (!rk_ok && model == BM_POLYMER_CONST_FENEP) {
            fenep_implicit_relax_d(psi, 0.5 * dt_d, inv_lam, (double)lmax_sq);
            int cok = logconf_rhs_d(psi, L0, model, inv_lam, 0.0, (double)lmax_sq, 0.0, 0.0, 0.0, 0, k1);
            if (cok) {
                for (int i = 0; i < 6; i++) pt[i] = psi[i] + 0.5 * dt_d * k1[i];
                cok = logconf_rhs_d(pt, Lm, model, inv_lam, 0.0, (double)lmax_sq, 0.0, 0.0, 0.0, 0, k2);
            }
            if (cok) {
                for (int i = 0; i < 6; i++) pt[i] = psi[i] + 0.5 * dt_d * k2[i];
                cok = logconf_rhs_d(pt, Lm, model, inv_lam, 0.0, (double)lmax_sq, 0.0, 0.0, 0.0, 0, k3);
            }
            if (cok) {
                for (int i = 0; i < 6; i++) pt[i] = psi[i] + dt_d * k3[i];
                cok = logconf_rhs_d(pt, L1, model, inv_lam, 0.0, (double)lmax_sq, 0.0, 0.0, 0.0, 0, k4);
            }
            if (!cok) return PL_ST_NONFINITE;
            for (int i = 0; i < 6; i++) {
                psi[i] += (dt_d / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
            fenep_implicit_relax_d(psi, 0.5 * dt_d, inv_lam, (double)lmax_sq);
        } else if (!rk_ok) {
            return PL_ST_NONFINITE;
        }

        if (hist_out != NULL) {
            double evs[3], Qs[9], As[6], ts[6];
            sym3_jacobi_d(psi, evs, Qs);
            if (evs[0] > 88.0 || evs[1] > 88.0 || evs[2] > 88.0) {
                return PL_ST_NONFINITE;
            }
            double ea[3] = {exp(evs[0]), exp(evs[1]), exp(evs[2])};
            sym3_reconstruct_d(Qs, ea, As);
            eval_const_stress_d(As, model, gp, (double)lmax_sq, ts);
            float *hp = hist_out + (size_t)(st + 1u) * 4u;
            hp[0] = (float)ts[3];
            hp[1] = (float)(ts[0] - ts[1]);
            hp[2] = (float)(ts[1] - ts[2]);
            hp[3] = (float)(ts[0] - ts[1]);
            for (int k = 0; k < 4; k++) {
                if (!isfinite(hp[k])) return PL_ST_NONFINITE;
            }
        }
    }

    // Reconstruct final SPD A = exp(Psi) and polymer extra stress tau_p
    double evf[3], Qf[9], Af[6], tauf[6];
    sym3_jacobi_d(psi, evf, Qf);
    if (evf[0] > 88.0 || evf[1] > 88.0 || evf[2] > 88.0) return PL_ST_NONFINITE;
    double eaf[3] = {exp(evf[0]), exp(evf[1]), exp(evf[2])};
    sym3_reconstruct_d(Qf, eaf, Af);
    eval_const_stress_d(Af, model, gp, (double)lmax_sq, tauf);

    for (int k = 0; k < 6; k++) {
        a_out[k] = (float)Af[k];
        stress_out[k] = (float)tauf[k];
        if (!isfinite(a_out[k]) || !isfinite(stress_out[k])) {
            return PL_ST_NONFINITE;
        }
    }
    if (obs_out != NULL) {
        double n1 = tauf[0] - tauf[1];
        double n2 = tauf[1] - tauf[2];
        double gdot = (flow[10] != 0.0f) ? (double)flow[10] : (double)flow[1];
        double edot = (flow[11] != 0.0f) ? (double)flow[11] : (double)flow[0];
        double eta_p_tr = (fabs(gdot) >= (double)FLT_MIN) ? (tauf[3] / gdot) : 0.0;
        double eta_e_tr = (fabs(edot) >= (double)FLT_MIN) ? (n1 / edot) : 0.0;
        double lmin = fmin(eaf[0], fmin(eaf[1], eaf[2]));
        double trA = eaf[0] + eaf[1] + eaf[2];
        obs_out[0] = (float)n1;
        obs_out[1] = (float)n2;
        obs_out[2] = (float)eta_p_tr;
        obs_out[3] = (float)eta_e_tr;
        obs_out[4] = (float)lmin;
        obs_out[5] = (float)trA;
        for (int k = 0; k < 6; k++) {
            if (!isfinite(obs_out[k])) return PL_ST_NONFINITE;
        }
    }
    return 0u;
}

typedef struct const_worker_ctx {
    const float *a_init_in;
    const float *flow_in;
    const float *mat_in;
    float *a_out;
    float *stress_out;
    float *obs_out;
    float *history_out;
    const bm_polymer_constitutive_params *par;
    uint32_t t0, t1;
    int want_stats;
    _Atomic uint32_t err;
    double tot_part[BM_POLYMER_MAX_THREADS];
    double aux_part[BM_POLYMER_MAX_THREADS];
    double sc_part[BM_POLYMER_MAX_THREADS];
    double ss_part[BM_POLYMER_MAX_THREADS];
    double pk_part[BM_POLYMER_MAX_THREADS];
} const_worker_ctx;

static void const_worker(void *raw, uint32_t tid, uint32_t parts)
{
    const_worker_ctx *w = (const_worker_ctx *)raw;
    const uint32_t nt = w->t1 - w->t0;
    const uint32_t lo = w->t0 + (uint32_t)(((uint64_t)nt * tid) / parts);
    const uint32_t hi = w->t0 + (uint32_t)(((uint64_t)nt * (tid + 1u)) / parts);
    const size_t h_stride = (size_t)(w->par->n_steps + 1u) * 4u;
    uint32_t lerr = 0u;
    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;

    for (uint32_t tr = lo; tr < hi; tr++) {
        float *ao = w->a_out + (size_t)tr * 6u;
        float *so = w->stress_out + (size_t)tr * 6u;
        float *oo = w->obs_out != NULL ? (w->obs_out + (size_t)tr * 6u) : NULL;
        float *ho = w->history_out != NULL ? (w->history_out + (size_t)tr * h_stride)
                                           : NULL;
        uint32_t fe = const_solve_one(
            w->a_init_in + (size_t)tr * 6u, w->flow_in + (size_t)tr * 12u,
            w->mat_in + (size_t)tr * 8u, w->par->n_steps, w->par->dt, ao, so,
            oo, ho);
        lerr |= fe;
        if (fe == 0u && w->want_stats) {
            l_tot += (double)(so[0] - so[1]); // mean N1
            l_aux += (double)(ao[0] + ao[1] + ao[2]); // mean tr(A)
            for (int k = 0; k < 6; k++) {
                double av = fabs((double)so[k]);
                if (av > l_pk) l_pk = av;
                ssq_add_d(&l_sc, &l_ss, (double)so[k]);
            }
        }
    }
    if (lerr != 0u) atomic_fetch_or(&w->err, lerr);
    if (w->want_stats) {
        w->tot_part[tid] = l_tot;
        w->aux_part[tid] = l_aux;
        w->sc_part[tid] = l_sc;
        w->ss_part[tid] = l_ss;
        w->pk_part[tid] = l_pk;
    }
}

BM_POLYMER_HIDDEN bm_status bm_polymer_cpu_constitutive_range(
    const float *a_init_in, const float *flow_in, const float *mat_in,
    float *a_out, float *stress_out, float *obs_out, float *history_out,
    const bm_polymer_constitutive_params *params, uint32_t t0, uint32_t t1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    if (t0 >= t1) return BM_OK;
    const_worker_ctx w;
    memset(&w, 0, sizeof w);
    w.a_init_in = a_init_in;
    w.flow_in = flow_in;
    w.mat_in = mat_in;
    w.a_out = a_out;
    w.stress_out = stress_out;
    w.obs_out = obs_out;
    w.history_out = history_out;
    w.par = params;
    w.t0 = t0;
    w.t1 = t1;
    w.want_stats = (tot_out != NULL);
    atomic_init(&w.err, 0u);

    uint32_t nt = resolve_threads(params->threads, t1 - t0, 8u);
    pl_pool_run(const_worker, &w, nt);
    bm_status st = flags_to_status(atomic_load(&w.err));
    if (st != BM_OK) return st;

    if (tot_out != NULL) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            tot += w.tot_part[t];
            aux += w.aux_part[t];
            if (w.pk_part[t] > pk) pk = w.pk_part[t];
            ssq_merge_d(&sc, &ss, w.sc_part[t], w.ss_part[t]);
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_polymer_constitutive_f32(
    const float *a_init_in, const float *flow_in, const float *mat_in,
    float *a_out, float *stress_out, float *obs_out, float *history_out,
    const bm_polymer_constitutive_params *params, bm_polymer_info *info)
{
    bm_status st = bm_polymer_constitutive_params_check(params);
    if (st != BM_OK) return st;
    if (a_init_in == NULL || flow_in == NULL || mat_in == NULL ||
        a_out == NULL || stress_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nt = params->n_traj;
    const size_t ba = nt * 6u * sizeof(float);
    const size_t bf = nt * 12u * sizeof(float);
    const size_t bm = nt * 8u * sizeof(float);
    const uint64_t bh64 = (uint64_t)nt * (uint64_t)(params->n_steps + 1u) * 4ull * sizeof(float);
    if (history_out != NULL && (bh64 > (uint64_t)UINT32_MAX || bh64 > PL_MAX_RAM_BYTES / 2u)) {
        return BM_ERR_RANGE;
    }
    const size_t bh = (size_t)bh64;
    const pl_ptr_range ins[3] = {{a_init_in, ba}, {flow_in, bf}, {mat_in, bm}};
    const pl_ptr_range outs[4] = {
        {a_out, ba},
        {stress_out, ba},
        {obs_out, obs_out != NULL ? ba : 0u},
        {history_out, history_out != NULL ? bh : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_polymer_cpu_constitutive_range(
        a_init_in, flow_in, mat_in, a_out, stress_out, obs_out, history_out,
        params, 0u, (uint32_t)nt, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nt;
        info->iterations = params->n_steps;
        info->total_value = tot / (double)nt;
        info->aux_value = aux / (double)nt;
        info->output_rms = sc > 0.0 ? sc * sqrt(ss / ((double)nt * 6.0)) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}
