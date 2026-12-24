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

#include <baremetal/game.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Computational Game Theory, Multi-Agent
// Equilibrium & Cooperative Allocation engine. Emits zero SVE instructions
// outside streaming mode and makes zero Apple compute framework calls.

#define GAME_HIDDEN __attribute__((visibility("hidden")))
#define GAME_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define GAME_ST_NONFINITE 1u
#define GAME_ST_RANGE 2u
#define GAME_ST_MEMORY 4u

#define GAME_PHILOX_M0 0xD2511F53u
#define GAME_PHILOX_M1 0xCD9E8D57u
#define GAME_PHILOX_W0 0x9E3779B9u
#define GAME_PHILOX_W1 0xBB67AE85u
#define GAME_MC_CHUNK 32u

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_game_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_game_pcores = 1u;

static void detect_game_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_GAME_MAX_THREADS) cores = BM_GAME_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_game_pcores = cores;
}

GAME_HIDDEN uint32_t bm_game_pcores(void)
{
    pthread_once(&g_game_pcores_once, detect_game_pcores);
    return g_game_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_game_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

// ---------------------------------------------------------------------------
// Pointer Overlap, Overflow-Safe Math, SSQ, NEON & Philox4x32-10 Helpers
// ---------------------------------------------------------------------------

typedef struct game_ptr_range {
    const void *ptr;
    size_t len;
} game_ptr_range;

static inline int ptr_ranges_overlap(game_ptr_range a, game_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t pa = (uintptr_t)a.ptr, pb = (uintptr_t)b.ptr;
    if (pa < pb) return (pb - pa) < a.len;
    return (pa - pb) < b.len;
}

static int check_ptr_overlaps(const game_ptr_range *outs, size_t n_outs,
                              const game_ptr_range *ins, size_t n_ins)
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

static inline int f32_pos_ok(float x)
{
    return isfinite(x) && (x >= FLT_MIN) && isfinite(1.0f / x);
}

static inline int f32_nonneg_opt_ok(float x)
{
    if (!isfinite(x)) return 0;
    if (x == 0.0f) return 1;
    return (x >= FLT_MIN) && isfinite(1.0f / x);
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & GAME_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & GAME_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & GAME_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline void ssq_add(double *sc, double *ss, double v)
{
    double av = fabs(v);
    if (av == 0.0) return;
    if (*sc == 0.0) {
        *sc = av;
        *ss = 1.0;
    } else if (av <= *sc) {
        double r = av / *sc;
        *ss += r * r;
    } else {
        double r = *sc / av;
        *ss = 1.0 + (*ss) * (r * r);
        *sc = av;
    }
}

static inline void ssq_merge(double *sc, double *ss, double b_sc, double b_ss)
{
    if (b_sc == 0.0) return;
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

static inline double ssq_rms(double sc, double ss, size_t n)
{
    if (n == 0u || sc == 0.0 || !isfinite(sc) || !isfinite(ss)) return 0.0;
    return sc * sqrt(ss / (double)n);
}

static inline int neon_all_finite(float32x4_t v)
{
    uint32x4_t abs_bits =
        vandq_u32(vreinterpretq_u32_f32(v), vdupq_n_u32(0x7FFFFFFFu));
    uint32x4_t ok = vcltq_u32(abs_bits, vdupq_n_u32(0x7F800000u));
    return vminvq_u32(ok) != 0u;
}

// Pure normal-mode ARM64 NEON expf preserving IEEE NaN and +/-Inf.
static inline float32x4_t neon_exp_f32(float32x4_t x)
{
    const float32x4_t hi = vdupq_n_f32(88.722839f);
    const float32x4_t lo = vdupq_n_f32(-87.336544f);
    uint32x4_t is_nan = vmvnq_u32(vceqq_f32(x, x));
    uint32x4_t under = vcltq_f32(x, lo);
    uint32x4_t over = vcgtq_f32(x, hi);
    float32x4_t xc = vminq_f32(vmaxq_f32(x, lo), hi);
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);

    float32x4_t fn = vrndnq_f32(vmulq_f32(xc, log2e));
    float32x4_t r = vmlsq_f32(xc, fn, ln2_hi);
    r = vmlsq_f32(r, fn, ln2_lo);

    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vmlaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
    p = vmlaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vmlaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.0f), p, r);

    int32x4_t ni = vcvtq_s32_f32(fn);
    int32x4_t n1 = vshrq_n_s32(ni, 1);
    int32x4_t n2 = vsubq_s32(ni, n1);
    float32x4_t s1 =
        vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n1, vdupq_n_s32(127)), 23));
    float32x4_t s2 =
        vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n2, vdupq_n_s32(127)), 23));
    float32x4_t res = vmulq_f32(vmulq_f32(p, s1), s2);
    res = vbslq_f32(under, vdupq_n_f32(0.0f), res);
    res = vbslq_f32(over, vdupq_n_f32(INFINITY), res);
    return vbslq_f32(is_nan, x, res);
}

// Pure normal-mode ARM64 NEON dot product.
static inline float neon_dot_f32(const float *a, const float *b, uint32_t n)
{
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
    }
    acc0 = vaddq_f32(acc0, acc1);
    for (; i + 4u <= n; i += 4u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float s = vaddvq_f32(acc0);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

// Pure normal-mode ARM64 NEON shift-invariant softmax with pre-check NaN guard.
static inline int neon_softmax_f32(const float *z, float *out, uint32_t n)
{
    float mx = -INFINITY;
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        float32x4_t v = vld1q_f32(z + i);
        if (!neon_all_finite(v)) return 0;
        float m4 = vmaxvq_f32(v);
        if (m4 > mx) mx = m4;
    }
    for (; i < n; i++) {
        if (!isfinite(z[i])) return 0;
        if (z[i] > mx) mx = z[i];
    }
    float32x4_t vmx = vdupq_n_f32(mx);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    i = 0u;
    for (; i + 4u <= n; i += 4u) {
        float32x4_t e = neon_exp_f32(vsubq_f32(vld1q_f32(z + i), vmx));
        vst1q_f32(out + i, e);
        vsum = vaddq_f32(vsum, e);
    }
    float sum = vaddvq_f32(vsum);
    for (; i < n; i++) {
        float e = expf(z[i] - mx);
        out[i] = e;
        sum += e;
    }
    if (!isfinite(sum) || sum <= 0.0f) return 0;
    for (i = 0u; i < n; i++) out[i] = out[i] / sum;
    return 1;
}

// Exact Euclidean projection onto the probability simplex Delta_n via
// safeguarded Michelot/Condat piecewise-linear Newton root-finding.
static inline int simplex_project_f32(const float *v, float *out, uint32_t n)
{
    double sum = 0.0;
    float mx = -INFINITY;
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(v[i])) return 0;
        sum += (double)v[i];
        if (v[i] > mx) mx = v[i];
    }
    double theta = (sum - 1.0) / (double)n;
    uint32_t prev_cnt = n + 1u;
    for (uint32_t iter = 0u; iter < 24u; iter++) {
        double active_sum = 0.0;
        uint32_t cnt = 0u;
        for (uint32_t i = 0u; i < n; i++) {
            if ((double)v[i] > theta) {
                active_sum += (double)v[i];
                cnt++;
            }
        }
        if (cnt == 0u) {
            theta = (double)mx - 1.0;
            break;
        }
        double next_theta = (active_sum - 1.0) / (double)cnt;
        if (cnt == prev_cnt || fabs(next_theta - theta) <= 1.0e-9) {
            theta = next_theta;
            break;
        }
        prev_cnt = cnt;
        theta = next_theta;
    }
    float th_f = (float)theta;
    float psum = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        float val = v[i] - th_f;
        float clamped = val > 0.0f ? val : 0.0f;
        out[i] = clamped;
        psum += clamped;
    }
    if (!isfinite(psum) || psum <= 0.0f) {
        float uni = 1.0f / (float)n;
        for (uint32_t i = 0u; i < n; i++) out[i] = uni;
        return 1;
    }
    for (uint32_t i = 0u; i < n; i++) out[i] = out[i] / psum;
    return 1;
}

// Canonical Philox4x32-10 counter-based PRNG (10 mixing steps).
static inline void philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                 uint32_t c3, uint32_t k0, uint32_t k1,
                                 uint32_t out[4])
{
    for (uint32_t s = 0u; s < 10u; s++) {
        uint64_t p0 = (uint64_t)GAME_PHILOX_M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)GAME_PHILOX_M1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += GAME_PHILOX_W0;
        k1 += GAME_PHILOX_W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (ARG -> NONFINITE -> RANGE)
// ---------------------------------------------------------------------------

bm_game_zerosum_params bm_game_zerosum_params_default(uint32_t n_games,
                                                      uint32_t m, uint32_t n,
                                                      uint32_t n_iters)
{
    bm_game_zerosum_params p;
    memset(&p, 0, sizeof p);
    p.n_games = n_games;
    p.m = m;
    p.n = n;
    p.n_iters = n_iters;
    p.step_size = 0.0f;
    p.tol = 0.0f;
    p.algo = BM_GAME_ZEROSUM_OMWU;
    p.threads = 0u;
    p.flags = 0u;
    return p;
}

bm_game_cfr_params bm_game_cfr_params_default(uint32_t n_games,
                                              uint32_t n_nodes,
                                              uint32_t n_edges,
                                              uint32_t n_levels,
                                              uint32_t n_infosets,
                                              uint32_t total_actions,
                                              uint32_t n_iters)
{
    bm_game_cfr_params p;
    memset(&p, 0, sizeof p);
    p.n_games = n_games;
    p.n_nodes = n_nodes;
    p.n_edges = n_edges;
    p.n_levels = n_levels;
    p.n_infosets = n_infosets;
    p.total_actions = total_actions;
    p.n_iters = n_iters;
    p.dcfr_alpha = 1.5f;
    p.dcfr_beta = 0.0f;
    p.dcfr_gamma = 2.0f;
    p.algo = BM_GAME_CFR_PLUS;
    p.threads = 0u;
    p.flags = 0u;
    return p;
}

bm_game_qre_params bm_game_qre_params_default(uint32_t n_games, uint32_t m,
                                              uint32_t n, uint32_t n_steps,
                                              float lambda_max)
{
    bm_game_qre_params p;
    memset(&p, 0, sizeof p);
    p.n_games = n_games;
    p.m = m;
    p.n = n;
    p.n_steps = n_steps;
    p.max_newton = 6u;
    p.lambda_max = lambda_max;
    p.tol = 1.0e-6f;
    p.damping = 1.0e-6f;
    p.threads = 0u;
    p.flags = 0u;
    return p;
}

bm_game_ce_params bm_game_ce_params_default(uint32_t n_games, uint32_t m,
                                            uint32_t n, uint32_t n_iters)
{
    bm_game_ce_params p;
    memset(&p, 0, sizeof p);
    p.n_games = n_games;
    p.m = m;
    p.n = n;
    p.n_iters = n_iters;
    p.welfare_weight = 0.0f;
    p.tol = 1.0e-5f;
    p.step_scale = 1.0f;
    p.algo = BM_GAME_CE_PDHG;
    p.threads = 0u;
    p.flags = 0u;
    return p;
}

bm_game_replicator_params bm_game_replicator_params_default(uint32_t n_games,
                                                            uint32_t m,
                                                            uint32_t n_steps,
                                                            float dt)
{
    bm_game_replicator_params p;
    memset(&p, 0, sizeof p);
    p.n_games = n_games;
    p.m = m;
    p.n = m;
    p.n_steps = n_steps;
    p.dt = dt;
    p.mut_rate = 0.0f;
    p.rep_mode = BM_GAME_REP_SYMMETRIC;
    p.threads = 0u;
    p.flags = 0u;
    return p;
}

bm_game_shapley_params bm_game_shapley_params_default(uint32_t n_games,
                                                      uint32_t n_players)
{
    bm_game_shapley_params p;
    memset(&p, 0, sizeof p);
    p.n_games = n_games;
    p.n_players = n_players;
    p.n_samples = 0u;
    p.seed = 0x19500001ull;
    p.quota = 0.5f;
    p.synergy_scale = 0.1f;
    p.coop_mode = BM_GAME_SHAPLEY_EXACT;
    p.threads = 0u;
    p.flags = 0u;
    return p;
}

bm_status bm_game_zerosum_params_check(const bm_game_zerosum_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_games == 0u || p->n_games > BM_GAME_ZS_MAX_GAMES ||
        p->m < BM_GAME_ZS_MIN_DIM || p->m > BM_GAME_ZS_MAX_DIM ||
        p->n < BM_GAME_ZS_MIN_DIM || p->n > BM_GAME_ZS_MAX_DIM ||
        p->n_iters == 0u || p->n_iters > BM_GAME_ZS_MAX_ITERS ||
        p->algo > BM_GAME_ZEROSUM_RM_PLUS ||
        p->threads > BM_GAME_MAX_THREADS ||
        (p->flags & ~(BM_GAME_ZS_FLAG_LAST_ITER | BM_GAME_ZS_FLAG_UNIFORM_AVG |
                      BM_GAME_ZS_FLAG_FIXED_ITERS)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->step_size) || !isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (!f32_nonneg_opt_ok(p->step_size) || !f32_nonneg_opt_ok(p->tol)) {
        return BM_ERR_RANGE;
    }
    if (p->step_size > 100.0f) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_game_cfr_params_check(const bm_game_cfr_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_games == 0u || p->n_games > BM_GAME_CFR_MAX_GAMES ||
        p->n_nodes < BM_GAME_CFR_MIN_NODES ||
        p->n_nodes > BM_GAME_CFR_MAX_NODES || p->n_edges != p->n_nodes - 1u ||
        p->n_levels < BM_GAME_CFR_MIN_LEVELS ||
        p->n_levels > BM_GAME_CFR_MAX_LEVELS ||
        p->n_infosets == 0u || p->n_infosets > BM_GAME_CFR_MAX_INFOSETS ||
        p->total_actions < 2u || p->total_actions > BM_GAME_CFR_MAX_ACTIONS ||
        p->n_iters == 0u || p->n_iters > BM_GAME_CFR_MAX_ITERS ||
        p->algo > BM_GAME_CFR_DCFR || p->threads > BM_GAME_MAX_THREADS ||
        (p->flags & ~BM_GAME_CFR_FLAG_SKIP_EXPLOIT) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dcfr_alpha) || !isfinite(p->dcfr_beta) ||
        !isfinite(p->dcfr_gamma)) {
        return BM_ERR_NONFINITE;
    }
    if (!f32_nonneg_opt_ok(p->dcfr_alpha) || p->dcfr_alpha > 10.0f ||
        p->dcfr_beta < -10.0f || p->dcfr_beta > 10.0f ||
        (p->dcfr_beta != 0.0f && fabsf(p->dcfr_beta) < FLT_MIN) ||
        !f32_nonneg_opt_ok(p->dcfr_gamma) || p->dcfr_gamma > 10.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_game_qre_params_check(const bm_game_qre_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_games == 0u || p->n_games > BM_GAME_QRE_MAX_GAMES ||
        p->m < BM_GAME_QRE_MIN_DIM || p->m > BM_GAME_QRE_MAX_DIM ||
        p->n < BM_GAME_QRE_MIN_DIM || p->n > BM_GAME_QRE_MAX_DIM ||
        p->n_steps == 0u || p->n_steps > BM_GAME_QRE_MAX_STEPS ||
        p->max_newton > BM_GAME_QRE_MAX_NEWTON ||
        p->threads > BM_GAME_MAX_THREADS ||
        (p->flags & ~(BM_GAME_QRE_FLAG_FIXED_NEWTON |
                      BM_GAME_QRE_FLAG_NO_PREDICTOR)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->lambda_max) || !isfinite(p->tol) ||
        !isfinite(p->damping)) {
        return BM_ERR_NONFINITE;
    }
    if (!f32_nonneg_opt_ok(p->lambda_max) || p->lambda_max > 1.0e4f ||
        !f32_nonneg_opt_ok(p->tol) || !f32_nonneg_opt_ok(p->damping) ||
        p->damping > 10.0f) {
        return BM_ERR_RANGE;
    }
    if (p->lambda_max > 0.0f) {
        float dl = p->lambda_max / (float)p->n_steps;
        if (!f32_pos_ok(dl)) return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_game_ce_params_check(const bm_game_ce_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_games == 0u || p->n_games > BM_GAME_CE_MAX_GAMES ||
        p->m < BM_GAME_CE_MIN_DIM || p->m > BM_GAME_CE_MAX_DIM ||
        p->n < BM_GAME_CE_MIN_DIM || p->n > BM_GAME_CE_MAX_DIM ||
        p->n_iters == 0u || p->n_iters > BM_GAME_CE_MAX_ITERS ||
        p->algo > BM_GAME_CE_SWAP_RM || p->threads > BM_GAME_MAX_THREADS ||
        (p->flags & ~BM_GAME_CE_FLAG_FIXED_ITERS) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->welfare_weight) || !isfinite(p->tol) ||
        !isfinite(p->step_scale)) {
        return BM_ERR_NONFINITE;
    }
    if (!f32_nonneg_opt_ok(p->welfare_weight) || p->welfare_weight > 1.0e4f ||
        !f32_nonneg_opt_ok(p->tol) || !f32_nonneg_opt_ok(p->step_scale) ||
        p->step_scale > 10.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_game_replicator_params_check(const bm_game_replicator_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_games == 0u || p->n_games > BM_GAME_REP_MAX_GAMES ||
        p->m < BM_GAME_REP_MIN_DIM || p->m > BM_GAME_REP_MAX_DIM ||
        p->n < BM_GAME_REP_MIN_DIM || p->n > BM_GAME_REP_MAX_DIM ||
        p->n_steps == 0u || p->n_steps > BM_GAME_REP_MAX_STEPS ||
        p->rep_mode > BM_GAME_REP_ASYMMETRIC ||
        p->threads > BM_GAME_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (p->rep_mode == BM_GAME_REP_SYMMETRIC && p->n != p->m) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dt) || !isfinite(p->mut_rate)) return BM_ERR_NONFINITE;
    if (!f32_pos_ok(p->dt) || p->dt > 10.0f ||
        !f32_nonneg_opt_ok(p->mut_rate) || p->mut_rate > 1.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_game_shapley_params_check(const bm_game_shapley_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_games == 0u || p->n_games > BM_GAME_SHAP_MAX_GAMES ||
        p->n_players == 0u || p->coop_mode > BM_GAME_SHAPLEY_MC_SYNERGY ||
        p->threads > BM_GAME_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (p->coop_mode == BM_GAME_SHAPLEY_EXACT) {
        if (p->n_players > BM_GAME_SHAP_MAX_EXACT_PLAYERS) return BM_ERR_ARG;
        uint64_t tot = (uint64_t)p->n_games << p->n_players;
        if (tot > (uint64_t)BM_GAME_SHAP_MAX_EXACT_ELEMS) return BM_ERR_ARG;
    } else {
        if (p->n_players > BM_GAME_SHAP_MAX_MC_PLAYERS ||
            p->n_samples == 0u || p->n_samples > BM_GAME_SHAP_MAX_MC_SAMPLES) {
            return BM_ERR_ARG;
        }
    }
    if (!isfinite(p->quota) || !isfinite(p->synergy_scale)) {
        return BM_ERR_NONFINITE;
    }
    if (p->coop_mode == BM_GAME_SHAPLEY_MC_VOTING && !f32_pos_ok(p->quota)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 1: Batched Zero-Sum Matrix Game Saddle-Point Solver (OMWU / RM+)
// ===========================================================================

typedef struct zs_job {
    const float *a_in;
    float *x_out;
    float *y_out;
    float *diag_out;
    const bm_game_zerosum_params *p;
    uint32_t g0, g1;
    uint32_t n_threads;
    _Atomic uint32_t st_flags;
    double part_tot[BM_GAME_MAX_THREADS];
    double part_aux[BM_GAME_MAX_THREADS];
    double part_sc[BM_GAME_MAX_THREADS];
    double part_ss[BM_GAME_MAX_THREADS];
    double part_pk[BM_GAME_MAX_THREADS];
    uint32_t part_it[BM_GAME_MAX_THREADS];
} zs_job;

static void __attribute__((noinline)) zs_worker(void *arg, uint32_t tid)
{
    zs_job *j = (zs_job *)arg;
    const bm_game_zerosum_params *p = j->p;
    const uint32_t m = p->m, n = p->n, mn = m * n;
    const uint32_t n_iters = p->n_iters;
    const float eta = p->step_size == 0.0f ? 0.5f : p->step_size;
    const int is_rm = (p->algo == BM_GAME_ZEROSUM_RM_PLUS);
    const int last_iter = (p->flags & BM_GAME_ZS_FLAG_LAST_ITER) != 0u;
    const int uniform_avg = (p->flags & BM_GAME_ZS_FLAG_UNIFORM_AVG) != 0u;
    const int fixed_it = (p->flags & BM_GAME_ZS_FLAG_FIXED_ITERS) != 0u;
    const float tol = p->tol;

    const uint32_t total = j->g1 - j->g0;
    const uint32_t start = j->g0 + (uint32_t)(((uint64_t)total * tid) / j->n_threads);
    const uint32_t end =
        j->g0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / j->n_threads);

    float an[BM_GAME_ZS_MAX_DIM * BM_GAME_ZS_MAX_DIM];
    float ant[BM_GAME_ZS_MAX_DIM * BM_GAME_ZS_MAX_DIM];
    float x[BM_GAME_ZS_MAX_DIM], y[BM_GAME_ZS_MAX_DIM];
    float xb[BM_GAME_ZS_MAX_DIM], yb[BM_GAME_ZS_MAX_DIM];
    float u[BM_GAME_ZS_MAX_DIM], w[BM_GAME_ZS_MAX_DIM];
    float gx_p[BM_GAME_ZS_MAX_DIM], gy_p[BM_GAME_ZS_MAX_DIM];
    float gx[BM_GAME_ZS_MAX_DIM], gy[BM_GAME_ZS_MAX_DIM];

    uint32_t l_flags = 0u;
    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;
    uint32_t l_it = 0u;

    for (uint32_t g = start; g < end; g++) {
        const float *ag = j->a_in + (size_t)g * mn;
        float amin = INFINITY, amax = -INFINITY;
        int bad_nf = 0;
        for (uint32_t idx = 0u; idx < mn; idx++) {
            float v = ag[idx];
            if (!isfinite(v)) {
                bad_nf = 1;
                break;
            }
            if (v < amin) amin = v;
            if (v > amax) amax = v;
        }
        if (bad_nf) {
            l_flags |= GAME_ST_NONFINITE;
            continue;
        }

        // Affine-equivariant normalization to [-1, 1] using half-span.
        float half_span = 0.5f * (amax - amin);
        float mid = 0.5f * (amax + amin);
        if (!isfinite(half_span) || !isfinite(mid)) {
            half_span = 0.5f * amax - 0.5f * amin;
            mid = 0.5f * amax + 0.5f * amin;
        }

        float inv_m = 1.0f / (float)m;
        float inv_n = 1.0f / (float)n;
        uint32_t used_it = 0u;

        if (!(half_span >= FLT_MIN)) {
            // Constant payoff matrix: uniform strategies are exact saddle.
            for (uint32_t i = 0u; i < m; i++) xb[i] = inv_m;
            for (uint32_t c = 0u; c < n; c++) yb[c] = inv_n;
            used_it = 1u;
        } else {
            for (uint32_t i = 0u; i < m; i++) {
                for (uint32_t c = 0u; c < n; c++) {
                    float nv = (ag[i * n + c] - mid) / half_span;
                    an[i * n + c] = nv;
                    ant[c * m + i] = nv;
                }
            }
            for (uint32_t i = 0u; i < m; i++) {
                x[i] = inv_m;
                xb[i] = 0.0f;
                u[i] = 0.0f;
                gx_p[i] = 0.0f;
            }
            for (uint32_t c = 0u; c < n; c++) {
                y[c] = inv_n;
                yb[c] = 0.0f;
                w[c] = 0.0f;
                gy_p[c] = 0.0f;
            }
            float w_sum = 0.0f;

            if (!is_rm) {
                // OMWU: Row minimizes, Column maximizes.
                for (uint32_t it = 0u; it < n_iters; it++) {
                    used_it = it + 1u;
                    for (uint32_t i = 0u; i < m; i++) {
                        gx[i] = neon_dot_f32(an + i * n, y, n);
                    }
                    for (uint32_t c = 0u; c < n; c++) {
                        gy[c] = neon_dot_f32(ant + c * m, x, m);
                    }
                    if (it == 0u) {
                        for (uint32_t i = 0u; i < m; i++) {
                            u[i] -= eta * gx[i];
                            gx_p[i] = gx[i];
                        }
                        for (uint32_t c = 0u; c < n; c++) {
                            w[c] += eta * gy[c];
                            gy_p[c] = gy[c];
                        }
                    } else {
                        for (uint32_t i = 0u; i < m; i++) {
                            u[i] -= eta * (2.0f * gx[i] - gx_p[i]);
                            gx_p[i] = gx[i];
                        }
                        for (uint32_t c = 0u; c < n; c++) {
                            w[c] += eta * (2.0f * gy[c] - gy_p[c]);
                            gy_p[c] = gy[c];
                        }
                    }
                    // Shift log-weights to <= 0 before softmax.
                    float umx = u[0], wmx = w[0];
                    for (uint32_t i = 1u; i < m; i++) {
                        if (u[i] > umx) umx = u[i];
                    }
                    for (uint32_t c = 1u; c < n; c++) {
                        if (w[c] > wmx) wmx = w[c];
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        float d = u[i] - umx;
                        u[i] = d < -60.0f ? -60.0f : d;
                    }
                    for (uint32_t c = 0u; c < n; c++) {
                        float d = w[c] - wmx;
                        w[c] = d < -60.0f ? -60.0f : d;
                    }
                    if (!neon_softmax_f32(u, x, m) || !neon_softmax_f32(w, y, n)) {
                        bad_nf = 1;
                        break;
                    }
                    float wt = uniform_avg ? 1.0f : (float)(it + 1u);
                    w_sum += wt;
                    for (uint32_t i = 0u; i < m; i++) xb[i] += wt * x[i];
                    for (uint32_t c = 0u; c < n; c++) yb[c] += wt * y[c];

                    if (!fixed_it && tol > 0.0f && ((it + 1u) & 15u) == 0u) {
                        float vx_lo = INFINITY, vy_hi = -INFINITY;
                        for (uint32_t i = 0u; i < m; i++) {
                            float val = neon_dot_f32(an + i * n, yb, n) / w_sum;
                            if (val < vx_lo) vx_lo = val;
                        }
                        for (uint32_t c = 0u; c < n; c++) {
                            float val = neon_dot_f32(ant + c * m, xb, m) / w_sum;
                            if (val > vy_hi) vy_hi = val;
                        }
                        if ((vy_hi - vx_lo) * half_span <= tol) break;
                    }
                }
            } else {
                // Alternating Predictive Regret Matching+ (PRM+) with linear averaging.
                for (uint32_t it = 0u; it < n_iters; it++) {
                    used_it = it + 1u;
                    // 1. Row predicts x from max(0, R_x + prev_inst_x).
                    float rsum = 0.0f;
                    for (uint32_t i = 0u; i < m; i++) {
                        float rp = u[i] + gx_p[i];
                        if (rp < 0.0f) rp = 0.0f;
                        x[i] = rp;
                        rsum += rp;
                    }
                    if (rsum > 0.0f) {
                        for (uint32_t i = 0u; i < m; i++) x[i] = x[i] / rsum;
                    } else {
                        for (uint32_t i = 0u; i < m; i++) x[i] = inv_m;
                    }
                    // 2. Column observes x, updates R_y & predicts y.
                    float vy = 0.0f;
                    for (uint32_t c = 0u; c < n; c++) {
                        gy[c] = neon_dot_f32(ant + c * m, x, m);
                        vy += y[c] * gy[c];
                    }
                    float csum = 0.0f;
                    for (uint32_t c = 0u; c < n; c++) {
                        float inst_y = gy[c] - vy;
                        float r = w[c] + inst_y;
                        w[c] = r > 0.0f ? r : 0.0f;
                        gy_p[c] = inst_y;
                        float cp = w[c] + inst_y;
                        if (cp < 0.0f) cp = 0.0f;
                        y[c] = cp;
                        csum += cp;
                    }
                    if (csum > 0.0f) {
                        for (uint32_t c = 0u; c < n; c++) y[c] = y[c] / csum;
                    } else {
                        for (uint32_t c = 0u; c < n; c++) y[c] = inv_n;
                    }
                    // 3. Row observes predicted y, updates R_x & prev_inst_x.
                    float vx = 0.0f;
                    for (uint32_t i = 0u; i < m; i++) {
                        gx[i] = neon_dot_f32(an + i * n, y, n);
                        vx += x[i] * gx[i];
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        float inst_x = vx - gx[i];
                        float r = u[i] + inst_x;
                        u[i] = r > 0.0f ? r : 0.0f;
                        gx_p[i] = inst_x;
                    }
                    float wt = uniform_avg ? 1.0f : (float)(it + 1u);
                    w_sum += wt;
                    for (uint32_t i = 0u; i < m; i++) xb[i] += wt * x[i];
                    for (uint32_t c = 0u; c < n; c++) yb[c] += wt * y[c];

                    if (!fixed_it && tol > 0.0f && ((it + 1u) & 15u) == 0u) {
                        float vx_lo = INFINITY, vy_hi = -INFINITY;
                        for (uint32_t i = 0u; i < m; i++) {
                            float val = neon_dot_f32(an + i * n, yb, n) / w_sum;
                            if (val < vx_lo) vx_lo = val;
                        }
                        for (uint32_t c = 0u; c < n; c++) {
                            float val = neon_dot_f32(ant + c * m, xb, m) / w_sum;
                            if (val > vy_hi) vy_hi = val;
                        }
                        if ((vy_hi - vx_lo) * half_span <= tol) break;
                    }
                }
            }
            if (bad_nf) {
                l_flags |= GAME_ST_NONFINITE;
                continue;
            }
            if (last_iter) {
                for (uint32_t i = 0u; i < m; i++) xb[i] = x[i];
                for (uint32_t c = 0u; c < n; c++) yb[c] = y[c];
            } else {
                float sx = 0.0f, sy = 0.0f;
                for (uint32_t i = 0u; i < m; i++) sx += xb[i];
                for (uint32_t c = 0u; c < n; c++) sy += yb[c];
                for (uint32_t i = 0u; i < m; i++) xb[i] = xb[i] / sx;
                for (uint32_t c = 0u; c < n; c++) yb[c] = yb[c] / sy;
            }
        }

        // Exact unnormalized duality-gap certificate.
        float v_lo = INFINITY, v_hi = -INFINITY, v_game = 0.0f;
        for (uint32_t i = 0u; i < m; i++) {
            float ay = neon_dot_f32(ag + i * n, yb, n);
            if (!isfinite(ay)) bad_nf = 1;
            if (ay < v_lo) v_lo = ay;
            v_game += xb[i] * ay;
        }
        for (uint32_t c = 0u; c < n; c++) {
            float xa = 0.0f;
            for (uint32_t i = 0u; i < m; i++) xa += xb[i] * ag[i * n + c];
            if (!isfinite(xa)) bad_nf = 1;
            if (xa > v_hi) v_hi = xa;
        }
        float gap = v_hi - v_lo;
        if (!isfinite(v_game) || !isfinite(gap)) bad_nf = 1;
        if (bad_nf) {
            l_flags |= GAME_ST_NONFINITE;
            continue;
        }
        if (gap < 0.0f) gap = 0.0f;

        float *xo = j->x_out + (size_t)g * m;
        float *yo = j->y_out + (size_t)g * n;
        for (uint32_t i = 0u; i < m; i++) {
            xo[i] = xb[i];
            ssq_add(&l_sc, &l_ss, (double)xb[i]);
            if (fabs((double)xb[i]) > l_pk) l_pk = fabs((double)xb[i]);
        }
        for (uint32_t c = 0u; c < n; c++) {
            yo[c] = yb[c];
            ssq_add(&l_sc, &l_ss, (double)yb[c]);
            if (fabs((double)yb[c]) > l_pk) l_pk = fabs((double)yb[c]);
        }
        if (j->diag_out != NULL) {
            float *dg = j->diag_out + (size_t)g * BM_GAME_DIAG_STRIDE;
            dg[0] = v_game;
            dg[1] = v_lo;
            dg[2] = v_hi;
            dg[3] = gap;
        }
        l_tot += (double)v_game;
        if ((double)gap > l_aux) l_aux = (double)gap;
        if (used_it > l_it) l_it = used_it;
    }

    if (l_flags != 0u) {
        atomic_fetch_or_explicit(&j->st_flags, l_flags, memory_order_relaxed);
    }
    j->part_tot[tid] = l_tot;
    j->part_aux[tid] = l_aux;
    j->part_sc[tid] = l_sc;
    j->part_ss[tid] = l_ss;
    j->part_pk[tid] = l_pk;
    j->part_it[tid] = l_it;
}

GAME_HIDDEN bm_status bm_game_cpu_zerosum_range(
    const float *a_in, float *x_out, float *y_out, float *diag_out,
    const bm_game_zerosum_params *params, uint32_t g0, uint32_t g1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *it_out)
{
    if (g1 <= g0) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        if (it_out) *it_out = 0u;
        return BM_OK;
    }
    uint32_t cnt = g1 - g0;
    uint32_t nt = resolve_threads(params->threads, cnt, 4u);
    zs_job job;
    memset(&job, 0, sizeof job);
    job.a_in = a_in;
    job.x_out = x_out;
    job.y_out = y_out;
    job.diag_out = diag_out;
    job.p = params;
    job.g0 = g0;
    job.g1 = g1;
    job.n_threads = nt;
    atomic_init(&job.st_flags, 0u);
    if (nt <= 1u) {
        zs_worker(&job, 0u);
    } else {
        bm_sme_pool_run(zs_worker, &job, nt);
    }
    uint32_t fl = atomic_load_explicit(&job.st_flags, memory_order_relaxed);
    bm_status st = flags_to_status(fl);
    if (st != BM_OK) return st;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t it_m = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        tot += job.part_tot[t];
        if (job.part_aux[t] > aux) aux = job.part_aux[t];
        ssq_merge(&sc, &ss, job.part_sc[t], job.part_ss[t]);
        if (job.part_pk[t] > pk) pk = job.part_pk[t];
        if (job.part_it[t] > it_m) it_m = job.part_it[t];
    }
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    if (it_out) *it_out = it_m;
    return BM_OK;
}

bm_status bm_cpu_game_zerosum_f32(const float *a_in, float *x_out, float *y_out,
                                  float *diag_out,
                                  const bm_game_zerosum_params *params,
                                  bm_game_info *info)
{
    bm_status st = bm_game_zerosum_params_check(params);
    if (st != BM_OK) return st;
    if (a_in == NULL || x_out == NULL || y_out == NULL) return BM_ERR_ARG;

    const size_t ng = params->n_games, m = params->m, n = params->n;
    game_ptr_range ins[1] = {{a_in, ng * m * n * 4u}};
    game_ptr_range outs[3] = {
        {x_out, ng * m * 4u},
        {y_out, ng * n * 4u},
        {diag_out, diag_out ? ng * BM_GAME_DIAG_STRIDE * 4u : 0u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t it_m = 0u;
    st = bm_game_cpu_zerosum_range(a_in, x_out, y_out, diag_out, params, 0u,
                                   params->n_games, &tot, &aux, &sc, &ss, &pk,
                                   &it_m);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_games;
        info->iters_used = it_m;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, ng * (m + n));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 2: Batched Extensive-Form CFR+ / DCFR Solver (4-Wide NEON SoA)
// ===========================================================================

typedef struct cfr_topo {
    uint32_t n_nodes;
    uint32_t n_edges;
    uint32_t n_levels;
    uint32_t n_infosets;
    uint32_t total_actions;
    uint32_t node_type[BM_GAME_CFR_MAX_NODES];
    uint32_t node_info[BM_GAME_CFR_MAX_NODES];
    uint32_t node_coff[BM_GAME_CFR_MAX_NODES];
    uint32_t node_ccnt[BM_GAME_CFR_MAX_NODES];
    uint32_t edge_child[BM_GAME_CFR_MAX_NODES];
    float edge_prob[BM_GAME_CFR_MAX_NODES];
    uint32_t level_off[BM_GAME_CFR_MAX_LEVELS + 1u];
    uint32_t info_player[BM_GAME_CFR_MAX_INFOSETS];
    uint32_t info_aoff[BM_GAME_CFR_MAX_INFOSETS];
    uint32_t info_acnt[BM_GAME_CFR_MAX_INFOSETS];
    uint32_t info_level[BM_GAME_CFR_MAX_INFOSETS];
    uint32_t is_node_off[BM_GAME_CFR_MAX_INFOSETS];
    uint32_t is_node_cnt[BM_GAME_CFR_MAX_INFOSETS];
    uint32_t is_nodes[BM_GAME_CFR_MAX_NODES];
    float reach_c[BM_GAME_CFR_MAX_NODES];
} cfr_topo;

static bm_status cfr_prepare_topo(const uint32_t *node_meta,
                                  const uint32_t *edge_child,
                                  const float *edge_prob,
                                  const uint32_t *level_off,
                                  const uint32_t *info_meta,
                                  const bm_game_cfr_params *p, cfr_topo *tp)
{
    memset(tp, 0, sizeof *tp);
    const uint32_t nn = p->n_nodes, ne = p->n_edges, nl = p->n_levels;
    const uint32_t ni = p->n_infosets, ta = p->total_actions;
    tp->n_nodes = nn;
    tp->n_edges = ne;
    tp->n_levels = nl;
    tp->n_infosets = ni;
    tp->total_actions = ta;

    // Scan edge_prob for NONFINITE first (NONFINITE > RANGE priority).
    uint32_t fl = 0u;
    for (uint32_t e = 0u; e < ne; e++) {
        if (!isfinite(edge_prob[e])) fl |= GAME_ST_NONFINITE;
    }

    // Validate level offsets.
    if (level_off[0] != 0u || level_off[nl] != nn) return BM_ERR_ARG;
    uint32_t node_lvl[BM_GAME_CFR_MAX_NODES];
    for (uint32_t d = 0u; d < nl; d++) {
        tp->level_off[d] = level_off[d];
        if (level_off[d + 1u] <= level_off[d] || level_off[d + 1u] > nn) {
            return BM_ERR_ARG;
        }
        for (uint32_t v = level_off[d]; v < level_off[d + 1u]; v++) {
            node_lvl[v] = d;
        }
    }
    tp->level_off[nl] = nn;
    if (level_off[1] != 1u) return BM_ERR_ARG; // unique root node 0

    // Validate infoset metadata and disjointness of action slices.
    uint8_t act_used[BM_GAME_CFR_MAX_ACTIONS];
    memset(act_used, 0, ta);
    for (uint32_t I = 0u; I < ni; I++) {
        uint32_t pl = info_meta[I * 4u + 0u];
        uint32_t aoff = info_meta[I * 4u + 1u];
        uint32_t acnt = info_meta[I * 4u + 2u];
        if ((pl != 1u && pl != 2u) || acnt == 0u || aoff > ta ||
            acnt > ta - aoff) {
            return BM_ERR_ARG;
        }
        for (uint32_t a = 0u; a < acnt; a++) {
            if (act_used[aoff + a]) return BM_ERR_ARG;
            act_used[aoff + a] = 1u;
        }
        tp->info_player[I] = pl;
        tp->info_aoff[I] = aoff;
        tp->info_acnt[I] = acnt;
        tp->info_level[I] = UINT32_MAX;
    }

    uint8_t parent_seen[BM_GAME_CFR_MAX_NODES];
    memset(parent_seen, 0, nn);
    parent_seen[0] = 1u;

    for (uint32_t v = 0u; v < nn; v++) {
        uint32_t nt = node_meta[v * 4u + 0u];
        uint32_t iid = node_meta[v * 4u + 1u];
        uint32_t coff = node_meta[v * 4u + 2u];
        uint32_t ccnt = node_meta[v * 4u + 3u];
        if (nt > BM_GAME_CFR_NODE_PLAYER2) return BM_ERR_ARG;
        tp->node_type[v] = nt;
        tp->node_info[v] = iid;
        tp->node_coff[v] = coff;
        tp->node_ccnt[v] = ccnt;

        if (nt == BM_GAME_CFR_NODE_TERMINAL) {
            if (ccnt != 0u) return BM_ERR_ARG;
        } else {
            if (ccnt == 0u || coff > ne || ccnt > ne - coff) return BM_ERR_ARG;
            if (node_lvl[v] + 1u >= nl) return BM_ERR_ARG;
            if (nt == BM_GAME_CFR_NODE_PLAYER1 ||
                nt == BM_GAME_CFR_NODE_PLAYER2) {
                uint32_t expect_pl = (nt == BM_GAME_CFR_NODE_PLAYER1) ? 1u : 2u;
                if (iid >= ni || tp->info_player[iid] != expect_pl ||
                    ccnt != tp->info_acnt[iid]) {
                    return BM_ERR_ARG;
                }
                if (tp->info_level[iid] == UINT32_MAX) {
                    tp->info_level[iid] = node_lvl[v];
                } else if (tp->info_level[iid] != node_lvl[v]) {
                    return BM_ERR_ARG;
                }
                tp->is_node_cnt[iid]++;
            }
            float psum = 0.0f;
            for (uint32_t k = 0u; k < ccnt; k++) {
                uint32_t e = coff + k;
                uint32_t ch = edge_child[e];
                if (ch == 0u || ch >= nn || node_lvl[ch] != node_lvl[v] + 1u ||
                    parent_seen[ch]) {
                    return BM_ERR_ARG;
                }
                parent_seen[ch] = 1u;
                tp->edge_child[e] = ch;
                tp->edge_prob[e] = edge_prob[e];
                if (nt == BM_GAME_CFR_NODE_CHANCE) {
                    float ep = edge_prob[e];
                    if (isfinite(ep)) {
                        if (ep < 0.0f) fl |= GAME_ST_RANGE;
                        psum += ep;
                    }
                }
            }
            if (nt == BM_GAME_CFR_NODE_CHANCE && (fl & GAME_ST_NONFINITE) == 0u) {
                if (!isfinite(psum) || fabsf(psum - 1.0f) > 1.0e-3f) {
                    fl |= GAME_ST_RANGE;
                }
            }
        }
    }
    for (uint32_t v = 0u; v < nn; v++) {
        if (!parent_seen[v]) return BM_ERR_ARG;
    }
    for (uint32_t I = 0u; I < ni; I++) {
        if (tp->is_node_cnt[I] == 0u) return BM_ERR_ARG;
    }
    if (fl != 0u) return flags_to_status(fl);

    // Build infoset -> nodes CSR.
    uint32_t acc = 0u;
    for (uint32_t I = 0u; I < ni; I++) {
        tp->is_node_off[I] = acc;
        acc += tp->is_node_cnt[I];
        tp->is_node_cnt[I] = 0u;
    }
    for (uint32_t v = 0u; v < nn; v++) {
        uint32_t nt = tp->node_type[v];
        if (nt == BM_GAME_CFR_NODE_PLAYER1 || nt == BM_GAME_CFR_NODE_PLAYER2) {
            uint32_t I = tp->node_info[v];
            tp->is_nodes[tp->is_node_off[I] + tp->is_node_cnt[I]++] = v;
        }
    }

    // Precompute constant chance reach probabilities top-down.
    tp->reach_c[0] = 1.0f;
    for (uint32_t d = 0u; d < nl; d++) {
        for (uint32_t v = tp->level_off[d]; v < tp->level_off[d + 1u]; v++) {
            uint32_t nt = tp->node_type[v];
            uint32_t coff = tp->node_coff[v], ccnt = tp->node_ccnt[v];
            float rc = tp->reach_c[v];
            if (nt == BM_GAME_CFR_NODE_CHANCE) {
                for (uint32_t k = 0u; k < ccnt; k++) {
                    tp->reach_c[tp->edge_child[coff + k]] =
                        rc * tp->edge_prob[coff + k];
                }
            } else if (nt != BM_GAME_CFR_NODE_TERMINAL) {
                for (uint32_t k = 0u; k < ccnt; k++) {
                    tp->reach_c[tp->edge_child[coff + k]] = rc;
                }
            }
        }
    }
    return BM_OK;
}

typedef struct cfr_job {
    const cfr_topo *tp;
    const float *payoffs_in;
    float *strat_out;
    float *diag_out;
    const bm_game_cfr_params *p;
    uint32_t g0, g1;
    uint32_t n_threads;
    _Atomic uint32_t st_flags;
    double part_tot[BM_GAME_MAX_THREADS];
    double part_aux[BM_GAME_MAX_THREADS];
    double part_sc[BM_GAME_MAX_THREADS];
    double part_ss[BM_GAME_MAX_THREADS];
    double part_pk[BM_GAME_MAX_THREADS];
} cfr_job;

// Solve 4 independent games simultaneously in ARM64 NEON float32x4_t SoA.
static void cfr_solve_4_neon(const cfr_topo *tp, const bm_game_cfr_params *p,
                             const float *pay4[4], float *strat4[4],
                             float *diag4[4], uint32_t active_n,
                             uint32_t *flags_io, double *tot_io, double *aux_io,
                             double *sc_io, double *ss_io, double *pk_io)
{
    const uint32_t nn = tp->n_nodes, nl = tp->n_levels;
    const uint32_t ni = tp->n_infosets, ta = tp->total_actions;
    const uint32_t n_iters = p->n_iters;
    const int is_dcfr = (p->algo == BM_GAME_CFR_DCFR);
    const int skip_exp = (p->flags & BM_GAME_CFR_FLAG_SKIP_EXPLOIT) != 0u;
    const float d_alpha = p->dcfr_alpha == 0.0f ? 1.5f : p->dcfr_alpha;
    const float d_beta = p->dcfr_beta;
    const float d_gamma = p->dcfr_gamma == 0.0f ? 2.0f : p->dcfr_gamma;

    float32x4_t pay[BM_GAME_CFR_MAX_NODES];
    float32x4_t val[BM_GAME_CFR_MAX_NODES];
    float32x4_t r1[BM_GAME_CFR_MAX_NODES];
    float32x4_t r2[BM_GAME_CFR_MAX_NODES];
    float32x4_t reg[BM_GAME_CFR_MAX_ACTIONS];
    float32x4_t ssum[BM_GAME_CFR_MAX_ACTIONS];
    float32x4_t strat[BM_GAME_CFR_MAX_ACTIONS];

    int bad_nf = 0;
    for (uint32_t v = 0u; v < nn; v++) {
        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t q = 0u; q < active_n; q++) {
            float pv = pay4[q][v];
            if (!isfinite(pv)) bad_nf = 1;
            tmp[q] = pv;
        }
        pay[v] = vld1q_f32(tmp);
    }
    if (bad_nf) {
        *flags_io |= GAME_ST_NONFINITE;
        return;
    }

    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone = vdupq_n_f32(1.0f);

    for (uint32_t I = 0u; I < ni; I++) {
        uint32_t aoff = tp->info_aoff[I], acnt = tp->info_acnt[I];
        float32x4_t uni = vdupq_n_f32(1.0f / (float)acnt);
        for (uint32_t a = 0u; a < acnt; a++) {
            reg[aoff + a] = vzero;
            ssum[aoff + a] = vzero;
            strat[aoff + a] = uni;
        }
    }

    for (uint32_t it = 0u; it < n_iters; it++) {
        float t_f = (float)(it + 1u);
        float32x4_t v_dp = vone, v_dm = vone, v_ds = vone;
        float32x4_t v_wt = vdupq_n_f32(is_dcfr ? 1.0f : t_f);
        if (is_dcfr) {
            float dp = (d_alpha > 0.0f) ? (1.0f / (1.0f + powf(t_f, -d_alpha)))
                                        : 0.5f;
            float dm;
            if (d_beta > 0.0f) {
                dm = 1.0f / (1.0f + powf(t_f, -d_beta));
            } else if (d_beta < 0.0f) {
                float tb_p = powf(t_f, d_beta);
                dm = tb_p / (tb_p + 1.0f);
            } else {
                dm = 0.5f;
            }
            v_dp = vdupq_n_f32(dp);
            v_dm = vdupq_n_f32(dm);
            v_ds = vdupq_n_f32(powf(t_f / (t_f + 1.0f), d_gamma));
        }

        // Alternating player updates: pl = 1 then pl = 2.
        for (uint32_t pl = 1u; pl <= 2u; pl++) {
            // Top-down reach probabilities.
            r1[0] = vone;
            r2[0] = vone;
            for (uint32_t d = 0u; d < nl; d++) {
                uint32_t v0 = tp->level_off[d], v1 = tp->level_off[d + 1u];
                for (uint32_t v = v0; v < v1; v++) {
                    uint32_t nt = tp->node_type[v];
                    if (nt == BM_GAME_CFR_NODE_TERMINAL) continue;
                    uint32_t coff = tp->node_coff[v], ccnt = tp->node_ccnt[v];
                    float32x4_t vr1 = r1[v], vr2 = r2[v];
                    if (nt == BM_GAME_CFR_NODE_CHANCE) {
                        for (uint32_t k = 0u; k < ccnt; k++) {
                            uint32_t ch = tp->edge_child[coff + k];
                            r1[ch] = vr1;
                            r2[ch] = vr2;
                        }
                    } else if (nt == BM_GAME_CFR_NODE_PLAYER1) {
                        uint32_t aoff = tp->info_aoff[tp->node_info[v]];
                        for (uint32_t k = 0u; k < ccnt; k++) {
                            uint32_t ch = tp->edge_child[coff + k];
                            r1[ch] = vmulq_f32(vr1, strat[aoff + k]);
                            r2[ch] = vr2;
                        }
                    } else {
                        uint32_t aoff = tp->info_aoff[tp->node_info[v]];
                        for (uint32_t k = 0u; k < ccnt; k++) {
                            uint32_t ch = tp->edge_child[coff + k];
                            r1[ch] = vr1;
                            r2[ch] = vmulq_f32(vr2, strat[aoff + k]);
                        }
                    }
                }
            }

            // Bottom-up counterfactual values (from Player 1 perspective).
            for (int d = (int)nl - 1; d >= 0; d--) {
                uint32_t v0 = tp->level_off[d], v1 = tp->level_off[d + 1u];
                for (uint32_t v = v0; v < v1; v++) {
                    uint32_t nt = tp->node_type[v];
                    if (nt == BM_GAME_CFR_NODE_TERMINAL) {
                        val[v] = pay[v];
                    } else if (nt == BM_GAME_CFR_NODE_CHANCE) {
                        uint32_t coff = tp->node_coff[v], ccnt = tp->node_ccnt[v];
                        float32x4_t acc = vzero;
                        for (uint32_t k = 0u; k < ccnt; k++) {
                            acc = vfmaq_f32(
                                acc, vdupq_n_f32(tp->edge_prob[coff + k]),
                                val[tp->edge_child[coff + k]]);
                        }
                        val[v] = acc;
                    } else {
                        uint32_t coff = tp->node_coff[v], ccnt = tp->node_ccnt[v];
                        uint32_t aoff = tp->info_aoff[tp->node_info[v]];
                        float32x4_t acc = vzero;
                        for (uint32_t k = 0u; k < ccnt; k++) {
                            acc = vfmaq_f32(acc, strat[aoff + k],
                                            val[tp->edge_child[coff + k]]);
                        }
                        val[v] = acc;
                    }
                }
            }

            // Update regrets, strategy sums, and current strategies for player pl.
            for (uint32_t I = 0u; I < ni; I++) {
                if (tp->info_player[I] != pl) continue;
                uint32_t aoff = tp->info_aoff[I], acnt = tp->info_acnt[I];
                uint32_t noff = tp->is_node_off[I], ncnt = tp->is_node_cnt[I];
                float32x4_t own_sum = vzero;
                for (uint32_t m_i = 0u; m_i < ncnt; m_i++) {
                    uint32_t v = tp->is_nodes[noff + m_i];
                    own_sum = vaddq_f32(own_sum, pl == 1u ? r1[v] : r2[v]);
                }
                float32x4_t own_r = vmulq_f32(own_sum, vdupq_n_f32(1.0f / (float)ncnt));

                float32x4_t pos_sum = vzero;
                for (uint32_t a = 0u; a < acnt; a++) {
                    float32x4_t dr = vzero;
                    for (uint32_t m_i = 0u; m_i < ncnt; m_i++) {
                        uint32_t v = tp->is_nodes[noff + m_i];
                        uint32_t ch = tp->edge_child[tp->node_coff[v] + a];
                        float32x4_t cfr = vmulq_f32(
                            vdupq_n_f32(tp->reach_c[v]),
                            pl == 1u ? r2[v] : r1[v]);
                        float32x4_t diff = pl == 1u ? vsubq_f32(val[ch], val[v])
                                                    : vsubq_f32(val[v], val[ch]);
                        dr = vfmaq_f32(dr, cfr, diff);
                    }
                    float32x4_t rcur = reg[aoff + a];
                    if (!is_dcfr) {
                        // CFR+: clamp regret at 0.
                        float32x4_t rn = vaddq_f32(rcur, dr);
                        if (!neon_all_finite(rn)) bad_nf = 1;
                        rn = vmaxq_f32(rn, vzero);
                        reg[aoff + a] = rn;
                        pos_sum = vaddq_f32(pos_sum, rn);
                        ssum[aoff + a] = vfmaq_f32(
                            ssum[aoff + a], vmulq_f32(v_wt, own_r),
                            strat[aoff + a]);
                    } else {
                        uint32x4_t pos_m = vcgtq_f32(rcur, vzero);
                        float32x4_t disc = vbslq_f32(pos_m, v_dp, v_dm);
                        float32x4_t rn = vfmaq_f32(dr, rcur, disc);
                        if (!neon_all_finite(rn)) bad_nf = 1;
                        reg[aoff + a] = rn;
                        pos_sum = vaddq_f32(pos_sum, vmaxq_f32(rn, vzero));
                        ssum[aoff + a] = vfmaq_f32(
                            vmulq_f32(ssum[aoff + a], v_ds), own_r,
                            strat[aoff + a]);
                    }
                }
                float32x4_t uni = vdupq_n_f32(1.0f / (float)acnt);
                uint32x4_t has_pos = vcgtq_f32(pos_sum, vzero);
                float32x4_t safe_den = vbslq_f32(has_pos, pos_sum, vone);
                for (uint32_t a = 0u; a < acnt; a++) {
                    float32x4_t rp = vmaxq_f32(reg[aoff + a], vzero);
                    strat[aoff + a] =
                        vbslq_f32(has_pos, vdivq_f32(rp, safe_den), uni);
                }
            }
        }
    }

    // Normalize average strategy bar_sigma into strat[].
    for (uint32_t I = 0u; I < ni; I++) {
        uint32_t aoff = tp->info_aoff[I], acnt = tp->info_acnt[I];
        float32x4_t s = vzero;
        for (uint32_t a = 0u; a < acnt; a++) {
            if (!neon_all_finite(ssum[aoff + a])) bad_nf = 1;
            s = vaddq_f32(s, ssum[aoff + a]);
        }
        float32x4_t uni = vdupq_n_f32(1.0f / (float)acnt);
        uint32x4_t ok = vcgtq_f32(s, vzero);
        float32x4_t den = vbslq_f32(ok, s, vone);
        for (uint32_t a = 0u; a < acnt; a++) {
            strat[aoff + a] = vbslq_f32(ok, vdivq_f32(ssum[aoff + a], den), uni);
        }
    }
    if (bad_nf) {
        *flags_io |= GAME_ST_NONFINITE;
        return;
    }

    // Compute exact game value v1(bar_sigma).
    for (int d = (int)nl - 1; d >= 0; d--) {
        uint32_t v0 = tp->level_off[d], v1 = tp->level_off[d + 1u];
        for (uint32_t v = v0; v < v1; v++) {
            uint32_t nt = tp->node_type[v];
            if (nt == BM_GAME_CFR_NODE_TERMINAL) {
                val[v] = pay[v];
            } else if (nt == BM_GAME_CFR_NODE_CHANCE) {
                uint32_t coff = tp->node_coff[v], ccnt = tp->node_ccnt[v];
                float32x4_t acc = vzero;
                for (uint32_t k = 0u; k < ccnt; k++) {
                    acc = vfmaq_f32(acc, vdupq_n_f32(tp->edge_prob[coff + k]),
                                    val[tp->edge_child[coff + k]]);
                }
                val[v] = acc;
            } else {
                uint32_t coff = tp->node_coff[v], ccnt = tp->node_ccnt[v];
                uint32_t aoff = tp->info_aoff[tp->node_info[v]];
                float32x4_t acc = vzero;
                for (uint32_t k = 0u; k < ccnt; k++) {
                    acc = vfmaq_f32(acc, strat[aoff + k],
                                    val[tp->edge_child[coff + k]]);
                }
                val[v] = acc;
            }
        }
    }
    float v1_avg[4], v1_br[4], v2_br[4], expl[4];
    vst1q_f32(v1_avg, val[0]);
    for (uint32_t q = 0u; q < 4u; q++) {
        if (q < active_n && !isfinite(v1_avg[q])) bad_nf = 1;
        v1_br[q] = v1_avg[q];
        v2_br[q] = v1_avg[q];
        expl[q] = 0.0f;
    }

    if (!skip_exp) {
        // Compute reach probabilities under bar_sigma once.
        r1[0] = vone;
        r2[0] = vone;
        for (uint32_t d = 0u; d < nl; d++) {
            for (uint32_t v = tp->level_off[d]; v < tp->level_off[d + 1u]; v++) {
                uint32_t nt = tp->node_type[v];
                if (nt == BM_GAME_CFR_NODE_TERMINAL) continue;
                uint32_t coff = tp->node_coff[v], ccnt = tp->node_ccnt[v];
                if (nt == BM_GAME_CFR_NODE_CHANCE) {
                    for (uint32_t k = 0u; k < ccnt; k++) {
                        uint32_t ch = tp->edge_child[coff + k];
                        r1[ch] = r1[v];
                        r2[ch] = r2[v];
                    }
                } else if (nt == BM_GAME_CFR_NODE_PLAYER1) {
                    uint32_t aoff = tp->info_aoff[tp->node_info[v]];
                    for (uint32_t k = 0u; k < ccnt; k++) {
                        uint32_t ch = tp->edge_child[coff + k];
                        r1[ch] = vmulq_f32(r1[v], strat[aoff + k]);
                        r2[ch] = r2[v];
                    }
                } else {
                    uint32_t aoff = tp->info_aoff[tp->node_info[v]];
                    for (uint32_t k = 0u; k < ccnt; k++) {
                        uint32_t ch = tp->edge_child[coff + k];
                        r1[ch] = r1[v];
                        r2[ch] = vmulq_f32(r2[v], strat[aoff + k]);
                    }
                }
            }
        }

        // Exact Best Response for Player 1 (max u1) and Player 2 (min u1).
        for (uint32_t br_pl = 1u; br_pl <= 2u; br_pl++) {
            uint32_t br_type = (br_pl == 1u) ? BM_GAME_CFR_NODE_PLAYER1
                                             : BM_GAME_CFR_NODE_PLAYER2;
            for (int d = (int)nl - 1; d >= 0; d--) {
                // First evaluate non-BR nodes at level d.
                for (uint32_t v = tp->level_off[d]; v < tp->level_off[d + 1u];
                     v++) {
                    uint32_t nt = tp->node_type[v];
                    if (nt == BM_GAME_CFR_NODE_TERMINAL) {
                        val[v] = pay[v];
                    } else if (nt == BM_GAME_CFR_NODE_CHANCE) {
                        uint32_t coff = tp->node_coff[v], ccnt = tp->node_ccnt[v];
                        float32x4_t acc = vzero;
                        for (uint32_t k = 0u; k < ccnt; k++) {
                            acc = vfmaq_f32(
                                acc, vdupq_n_f32(tp->edge_prob[coff + k]),
                                val[tp->edge_child[coff + k]]);
                        }
                        val[v] = acc;
                    } else if (nt != br_type) {
                        uint32_t coff = tp->node_coff[v], ccnt = tp->node_ccnt[v];
                        uint32_t aoff = tp->info_aoff[tp->node_info[v]];
                        float32x4_t acc = vzero;
                        for (uint32_t k = 0u; k < ccnt; k++) {
                            acc = vfmaq_f32(acc, strat[aoff + k],
                                            val[tp->edge_child[coff + k]]);
                        }
                        val[v] = acc;
                    }
                }
                // Then pick best-response action per BR infoset at level d.
                for (uint32_t I = 0u; I < ni; I++) {
                    if (tp->info_player[I] != br_pl ||
                        tp->info_level[I] != (uint32_t)d) {
                        continue;
                    }
                    uint32_t acnt = tp->info_acnt[I];
                    uint32_t noff = tp->is_node_off[I], ncnt = tp->is_node_cnt[I];
                    float best_q[4];
                    uint32_t best_a[4] = {0u, 0u, 0u, 0u};
                    for (uint32_t q = 0u; q < 4u; q++) {
                        best_q[q] = (br_pl == 1u) ? -INFINITY : INFINITY;
                    }
                    for (uint32_t a = 0u; a < acnt; a++) {
                        float32x4_t qv = vzero;
                        for (uint32_t m_i = 0u; m_i < ncnt; m_i++) {
                            uint32_t v = tp->is_nodes[noff + m_i];
                            uint32_t ch = tp->edge_child[tp->node_coff[v] + a];
                            float32x4_t cfr = vmulq_f32(
                                vdupq_n_f32(tp->reach_c[v]),
                                br_pl == 1u ? r2[v] : r1[v]);
                            qv = vfmaq_f32(qv, cfr, val[ch]);
                        }
                        float qa[4];
                        vst1q_f32(qa, qv);
                        for (uint32_t q = 0u; q < active_n; q++) {
                            if (br_pl == 1u ? (qa[q] > best_q[q])
                                            : (qa[q] < best_q[q])) {
                                best_q[q] = qa[q];
                                best_a[q] = a;
                            }
                        }
                    }
                    for (uint32_t m_i = 0u; m_i < ncnt; m_i++) {
                        uint32_t v = tp->is_nodes[noff + m_i];
                        uint32_t coff = tp->node_coff[v];
                        float out_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (uint32_t q = 0u; q < active_n; q++) {
                            float tmp[4];
                            vst1q_f32(tmp, val[tp->edge_child[coff + best_a[q]]]);
                            out_v[q] = tmp[q];
                        }
                        val[v] = vld1q_f32(out_v);
                    }
                }
            }
            if (br_pl == 1u) vst1q_f32(v1_br, val[0]);
            else vst1q_f32(v2_br, val[0]);
        }
        for (uint32_t q = 0u; q < active_n; q++) {
            float e = 0.5f * (v1_br[q] - v2_br[q]);
            if (!isfinite(e) || !isfinite(v1_avg[q])) bad_nf = 1;
            expl[q] = e > 0.0f ? e : 0.0f;
        }
    }
    if (bad_nf) {
        *flags_io |= GAME_ST_NONFINITE;
        return;
    }

    // Store outputs and update diagnostics.
    for (uint32_t a = 0u; a < ta; a++) {
        float sv[4];
        vst1q_f32(sv, strat[a]);
        for (uint32_t q = 0u; q < active_n; q++) {
            strat4[q][a] = sv[q];
            ssq_add(sc_io, ss_io, (double)sv[q]);
            if (fabs((double)sv[q]) > *pk_io) *pk_io = fabs((double)sv[q]);
        }
    }
    for (uint32_t q = 0u; q < active_n; q++) {
        if (diag4[q] != NULL) {
            diag4[q][0] = v1_avg[q];
            diag4[q][1] = v1_br[q];
            diag4[q][2] = v2_br[q];
            diag4[q][3] = expl[q];
        }
        *tot_io += (double)v1_avg[q];
        if ((double)expl[q] > *aux_io) *aux_io = (double)expl[q];
    }
}

static void __attribute__((noinline)) cfr_worker(void *arg, uint32_t tid)
{
    cfr_job *j = (cfr_job *)arg;
    const bm_game_cfr_params *p = j->p;
    const uint32_t nn = p->n_nodes, ta = p->total_actions;
    const uint32_t total = j->g1 - j->g0;
    const uint32_t start =
        j->g0 + (uint32_t)(((uint64_t)total * tid) / j->n_threads);
    const uint32_t end =
        j->g0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / j->n_threads);

    uint32_t l_flags = 0u;
    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;

    for (uint32_t g = start; g < end; g += 4u) {
        uint32_t active = (g + 4u <= end) ? 4u : (end - g);
        const float *pay4[4];
        float *strat4[4];
        float *diag4[4];
        for (uint32_t q = 0u; q < active; q++) {
            pay4[q] = j->payoffs_in + (size_t)(g + q) * nn;
            strat4[q] = j->strat_out + (size_t)(g + q) * ta;
            diag4[q] = j->diag_out
                           ? (j->diag_out + (size_t)(g + q) * BM_GAME_DIAG_STRIDE)
                           : NULL;
        }
        for (uint32_t q = active; q < 4u; q++) {
            pay4[q] = pay4[0];
            strat4[q] = strat4[0];
            diag4[q] = NULL;
        }
        cfr_solve_4_neon(j->tp, p, pay4, strat4, diag4, active, &l_flags,
                         &l_tot, &l_aux, &l_sc, &l_ss, &l_pk);
    }

    if (l_flags != 0u) {
        atomic_fetch_or_explicit(&j->st_flags, l_flags, memory_order_relaxed);
    }
    j->part_tot[tid] = l_tot;
    j->part_aux[tid] = l_aux;
    j->part_sc[tid] = l_sc;
    j->part_ss[tid] = l_ss;
    j->part_pk[tid] = l_pk;
}

GAME_HIDDEN bm_status bm_game_cpu_cfr_range(
    const uint32_t *node_meta_in, const uint32_t *edge_child_in,
    const float *edge_prob_in, const uint32_t *level_off_in,
    const uint32_t *infoset_meta_in, const float *payoffs_in, float *strat_out,
    float *diag_out, const bm_game_cfr_params *params, uint32_t g0, uint32_t g1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    cfr_topo tp;
    bm_status st = cfr_prepare_topo(node_meta_in, edge_child_in, edge_prob_in,
                                    level_off_in, infoset_meta_in, params, &tp);
    if (st != BM_OK) {
        // Still check payoffs_in in [g0, g1) for NONFINITE if topo failed with RANGE.
        if (st == BM_ERR_RANGE) {
            for (uint32_t g = g0; g < g1; g++) {
                const float *pg = payoffs_in + (size_t)g * params->n_nodes;
                for (uint32_t v = 0u; v < params->n_nodes; v++) {
                    if (!isfinite(pg[v])) return BM_ERR_NONFINITE;
                }
            }
        }
        return st;
    }
    if (g1 <= g0) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }
    uint32_t cnt = g1 - g0;
    uint32_t nt = resolve_threads(params->threads, cnt, 4u);
    cfr_job job;
    memset(&job, 0, sizeof job);
    job.tp = &tp;
    job.payoffs_in = payoffs_in;
    job.strat_out = strat_out;
    job.diag_out = diag_out;
    job.p = params;
    job.g0 = g0;
    job.g1 = g1;
    job.n_threads = nt;
    atomic_init(&job.st_flags, 0u);
    if (nt <= 1u) {
        cfr_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cfr_worker, &job, nt);
    }
    uint32_t fl = atomic_load_explicit(&job.st_flags, memory_order_relaxed);
    st = flags_to_status(fl);
    if (st != BM_OK) return st;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        tot += job.part_tot[t];
        if (job.part_aux[t] > aux) aux = job.part_aux[t];
        ssq_merge(&sc, &ss, job.part_sc[t], job.part_ss[t]);
        if (job.part_pk[t] > pk) pk = job.part_pk[t];
    }
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_game_cfr_f32(const uint32_t *node_meta_in,
                              const uint32_t *edge_child_in,
                              const float *edge_prob_in,
                              const uint32_t *level_off_in,
                              const uint32_t *infoset_meta_in,
                              const float *payoffs_in, float *strat_out,
                              float *diag_out, const bm_game_cfr_params *params,
                              bm_game_info *info)
{
    bm_status st = bm_game_cfr_params_check(params);
    if (st != BM_OK) return st;
    if (node_meta_in == NULL || edge_child_in == NULL || edge_prob_in == NULL ||
        level_off_in == NULL || infoset_meta_in == NULL || payoffs_in == NULL ||
        strat_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t ng = params->n_games, nn = params->n_nodes;
    const size_t ne = params->n_edges, nl = params->n_levels;
    const size_t ni = params->n_infosets, ta = params->total_actions;
    game_ptr_range ins[6] = {
        {node_meta_in, nn * BM_GAME_CFR_NODE_META_STRIDE * 4u},
        {edge_child_in, ne * 4u},
        {edge_prob_in, ne * 4u},
        {level_off_in, (nl + 1u) * 4u},
        {infoset_meta_in, ni * BM_GAME_CFR_INFO_META_STRIDE * 4u},
        {payoffs_in, ng * nn * 4u},
    };
    game_ptr_range outs[2] = {
        {strat_out, ng * ta * 4u},
        {diag_out, diag_out ? ng * BM_GAME_DIAG_STRIDE * 4u : 0u},
    };
    if (check_ptr_overlaps(outs, 2u, ins, 6u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_game_cpu_cfr_range(node_meta_in, edge_child_in, edge_prob_in,
                               level_off_in, infoset_meta_in, payoffs_in,
                               strat_out, diag_out, params, 0u, params->n_games,
                               &tot, &aux, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_games;
        info->iters_used = params->n_iters;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, ng * ta);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 3: Batched General-Sum Bimatrix Logit QRE Continuation Solver
// ===========================================================================

// In-place partial-pivoted LU solve of k x k system A * x = b (row-major).
// Returns 1 on success, 0 on non-finite or singular pivot even with damping.
static inline int lu_solve_k(float *mat, float *rhs, uint32_t k, float damp)
{
    uint32_t piv[BM_GAME_QRE_MAX_DIM];
    for (uint32_t i = 0u; i < k; i++) piv[i] = i;

    for (uint32_t col = 0u; col < k; col++) {
        uint32_t best = col;
        float best_v = fabsf(mat[col * k + col]);
        for (uint32_t r = col + 1u; r < k; r++) {
            float v = fabsf(mat[r * k + col]);
            if (v > best_v) {
                best_v = v;
                best = r;
            }
        }
        if (!isfinite(best_v)) return 0;
        if (best != col) {
            for (uint32_t c = 0u; c < k; c++) {
                float tmp = mat[col * k + c];
                mat[col * k + c] = mat[best * k + c];
                mat[best * k + c] = tmp;
            }
            float tr = rhs[col];
            rhs[col] = rhs[best];
            rhs[best] = tr;
            uint32_t tp = piv[col];
            piv[col] = piv[best];
            piv[best] = tp;
        }
        float diag = mat[col * k + col];
        if (fabsf(diag) < 1.0e-10f) {
            diag = diag >= 0.0f ? (diag + fmaxf(damp, 1.0e-5f))
                                : (diag - fmaxf(damp, 1.0e-5f));
            mat[col * k + col] = diag;
        }
        for (uint32_t r = col + 1u; r < k; r++) {
            float factor = mat[r * k + col] / diag;
            mat[r * k + col] = factor;
            float *mr = mat + r * k;
            const float *mc = mat + col * k;
            uint32_t c = col + 1u;
            float32x4_t vf = vdupq_n_f32(factor);
            for (; c + 4u <= k; c += 4u) {
                float32x4_t vr = vld1q_f32(mr + c);
                float32x4_t vc = vld1q_f32(mc + c);
                vst1q_f32(mr + c, vfmsq_f32(vr, vf, vc));
            }
            for (; c < k; c++) mr[c] -= factor * mc[c];
            rhs[r] -= factor * rhs[col];
        }
    }
    for (int r = (int)k - 1; r >= 0; r--) {
        float s = rhs[r];
        const float *mr = mat + (uint32_t)r * k;
        for (uint32_t c = (uint32_t)r + 1u; c < k; c++) s -= mr[c] * rhs[c];
        float d = mr[r];
        if (!isfinite(d) || fabsf(d) < FLT_MIN) return 0;
        rhs[r] = s / d;
        if (!isfinite(rhs[r])) return 0;
    }
    return 1;
}

static inline void clip_renorm_simplex(float *v, uint32_t n)
{
    float s = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        float val = v[i] > 0.0f ? v[i] : 0.0f;
        v[i] = val;
        s += val;
    }
    if (s > 0.0f && isfinite(s)) {
        for (uint32_t i = 0u; i < n; i++) v[i] = v[i] / s;
    } else {
        float uni = 1.0f / (float)n;
        for (uint32_t i = 0u; i < n; i++) v[i] = uni;
    }
}

typedef struct qre_job {
    const float *a_in;
    const float *b_in;
    float *x_out;
    float *y_out;
    float *diag_out;
    const bm_game_qre_params *p;
    uint32_t g0, g1;
    uint32_t n_threads;
    _Atomic uint32_t st_flags;
    double part_tot[BM_GAME_MAX_THREADS];
    double part_aux[BM_GAME_MAX_THREADS];
    double part_sc[BM_GAME_MAX_THREADS];
    double part_ss[BM_GAME_MAX_THREADS];
    double part_pk[BM_GAME_MAX_THREADS];
    uint32_t part_it[BM_GAME_MAX_THREADS];
} qre_job;

static void __attribute__((noinline)) qre_worker(void *arg, uint32_t tid)
{
    qre_job *j = (qre_job *)arg;
    const bm_game_qre_params *p = j->p;
    const uint32_t m = p->m, n = p->n, mn = m * n;
    const uint32_t n_steps = p->n_steps;
    const uint32_t max_nw = p->max_newton == 0u ? 6u : p->max_newton;
    const float lmax = p->lambda_max;
    const float tol = p->tol == 0.0f ? 1.0e-6f : p->tol;
    const float damp = p->damping == 0.0f ? 1.0e-6f : p->damping;
    const int fixed_nw = (p->flags & BM_GAME_QRE_FLAG_FIXED_NEWTON) != 0u;
    const int no_pred = (p->flags & BM_GAME_QRE_FLAG_NO_PREDICTOR) != 0u;

    const uint32_t total = j->g1 - j->g0;
    const uint32_t start =
        j->g0 + (uint32_t)(((uint64_t)total * tid) / j->n_threads);
    const uint32_t end =
        j->g0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / j->n_threads);

    float ac[BM_GAME_QRE_MAX_DIM * BM_GAME_QRE_MAX_DIM];
    float bc[BM_GAME_QRE_MAX_DIM * BM_GAME_QRE_MAX_DIM];
    float bt[BM_GAME_QRE_MAX_DIM * BM_GAME_QRE_MAX_DIM];
    float u_mat[BM_GAME_QRE_MAX_DIM * BM_GAME_QRE_MAX_DIM];
    float v_mat[BM_GAME_QRE_MAX_DIM * BM_GAME_QRE_MAX_DIM];
    float s_mat[BM_GAME_QRE_MAX_DIM * BM_GAME_QRE_MAX_DIM];
    float s1[BM_GAME_QRE_MAX_DIM], s2[BM_GAME_QRE_MAX_DIM];
    float p1[BM_GAME_QRE_MAX_DIM], p2[BM_GAME_QRE_MAX_DIM];
    float f1[BM_GAME_QRE_MAX_DIM], f2[BM_GAME_QRE_MAX_DIM];
    float u1[BM_GAME_QRE_MAX_DIM], u2[BM_GAME_QRE_MAX_DIM];
    float z1[BM_GAME_QRE_MAX_DIM], z2[BM_GAME_QRE_MAX_DIM];
    float d1[BM_GAME_QRE_MAX_DIM], d2[BM_GAME_QRE_MAX_DIM];
    float t1[BM_GAME_QRE_MAX_DIM], t2[BM_GAME_QRE_MAX_DIM];
    float p_at[BM_GAME_QRE_MAX_DIM], b_q[BM_GAME_QRE_MAX_DIM];

    uint32_t l_flags = 0u;
    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;
    uint32_t l_it = 0u;

    for (uint32_t g = start; g < end; g++) {
        const float *ag = j->a_in + (size_t)g * mn;
        const float *bg = j->b_in + (size_t)g * mn;
        float amin = INFINITY, amax = -INFINITY;
        float bmin = INFINITY, bmax = -INFINITY;
        int bad_nf = 0;
        for (uint32_t idx = 0u; idx < mn; idx++) {
            float va = ag[idx], vb = bg[idx];
            if (!isfinite(va) || !isfinite(vb)) {
                bad_nf = 1;
                break;
            }
            if (va < amin) amin = va;
            if (va > amax) amax = va;
            if (vb < bmin) bmin = vb;
            if (vb > bmax) bmax = vb;
        }
        if (bad_nf) {
            l_flags |= GAME_ST_NONFINITE;
            continue;
        }

        // Exact constant-shift invariant centering.
        float amid = 0.5f * amin + 0.5f * amax;
        float bmid = 0.5f * bmin + 0.5f * bmax;
        for (uint32_t i = 0u; i < m; i++) {
            for (uint32_t c = 0u; c < n; c++) {
                float ca = ag[i * n + c] - amid;
                float cb = bg[i * n + c] - bmid;
                ac[i * n + c] = ca;
                bc[i * n + c] = cb;
                bt[c * m + i] = cb;
            }
        }

        float inv_m = 1.0f / (float)m;
        float inv_n = 1.0f / (float)n;
        for (uint32_t i = 0u; i < m; i++) s1[i] = inv_m;
        for (uint32_t c = 0u; c < n; c++) s2[c] = inv_n;

        uint32_t total_nw = 0u;
        float dl = lmax / (float)n_steps;

        if (lmax > 0.0f) {
            for (uint32_t st = 0u; st < n_steps; st++) {
                float lam_prev = (float)st * dl;
                float lam = (st + 1u == n_steps) ? lmax : ((float)(st + 1u) * dl);

                // Tangent predictor step from lam_prev to lam.
                if (!no_pred) {
                    for (uint32_t i = 0u; i < m; i++) {
                        u1[i] = neon_dot_f32(ac + i * n, s2, n);
                        z1[i] = lam_prev * u1[i];
                    }
                    for (uint32_t c = 0u; c < n; c++) {
                        u2[c] = neon_dot_f32(bt + c * m, s1, m);
                        z2[c] = lam_prev * u2[c];
                    }
                    if (!neon_softmax_f32(z1, p1, m) ||
                        !neon_softmax_f32(z2, p2, n)) {
                        bad_nf = 1;
                        break;
                    }
                    float mu1 = neon_dot_f32(p1, u1, m);
                    float mu2 = neon_dot_f32(p2, u2, n);
                    float rhs1[BM_GAME_QRE_MAX_DIM], rhs2[BM_GAME_QRE_MAX_DIM];
                    for (uint32_t i = 0u; i < m; i++) {
                        rhs1[i] = p1[i] * (u1[i] - mu1);
                    }
                    for (uint32_t c = 0u; c < n; c++) {
                        rhs2[c] = p2[c] * (u2[c] - mu2);
                    }
                    int pred_ok = 1;
                    if (st == 0u) {
                        for (uint32_t i = 0u; i < m; i++) d1[i] = rhs1[i];
                        for (uint32_t c = 0u; c < n; c++) d2[c] = rhs2[c];
                    } else if (m <= n) {
                        for (uint32_t c = 0u; c < n; c++) {
                            float s = 0.0f;
                            for (uint32_t i = 0u; i < m; i++) s += p1[i] * ac[i * n + c];
                            p_at[c] = s;
                        }
                        for (uint32_t i = 0u; i < m; i++) {
                            b_q[i] = neon_dot_f32(bc + i * n, p2, n);
                        }
                        for (uint32_t i = 0u; i < m; i++) {
                            float lp = lam_prev * p1[i];
                            for (uint32_t c = 0u; c < n; c++) {
                                u_mat[i * n + c] = lp * (ac[i * n + c] - p_at[c]);
                            }
                        }
                        for (uint32_t c = 0u; c < n; c++) {
                            float lq = lam_prev * p2[c];
                            for (uint32_t i = 0u; i < m; i++) {
                                v_mat[c * m + i] = lq * (bt[c * m + i] - b_q[i]);
                            }
                        }
                        for (uint32_t i = 0u; i < m; i++) {
                            for (uint32_t k = 0u; k < m; k++) {
                                float sum = 0.0f;
                                for (uint32_t c = 0u; c < n; c++) {
                                    sum += u_mat[i * n + c] * v_mat[c * m + k];
                                }
                                s_mat[i * m + k] = (i == k ? (1.0f + damp) : 0.0f) - sum;
                            }
                            d1[i] = rhs1[i] + neon_dot_f32(u_mat + i * n, rhs2, n);
                        }
                        pred_ok = lu_solve_k(s_mat, d1, m, damp);
                        if (pred_ok) {
                            for (uint32_t c = 0u; c < n; c++) {
                                d2[c] = rhs2[c] + neon_dot_f32(v_mat + c * m, d1, m);
                            }
                        }
                    } else {
                        for (uint32_t c = 0u; c < n; c++) {
                            float s = 0.0f;
                            for (uint32_t i = 0u; i < m; i++) s += p1[i] * ac[i * n + c];
                            p_at[c] = s;
                        }
                        for (uint32_t i = 0u; i < m; i++) {
                            b_q[i] = neon_dot_f32(bc + i * n, p2, n);
                        }
                        for (uint32_t i = 0u; i < m; i++) {
                            float lp = lam_prev * p1[i];
                            for (uint32_t c = 0u; c < n; c++) {
                                u_mat[i * n + c] = lp * (ac[i * n + c] - p_at[c]);
                            }
                        }
                        for (uint32_t c = 0u; c < n; c++) {
                            float lq = lam_prev * p2[c];
                            for (uint32_t i = 0u; i < m; i++) {
                                v_mat[c * m + i] = lq * (bt[c * m + i] - b_q[i]);
                            }
                        }
                        for (uint32_t c = 0u; c < n; c++) {
                            for (uint32_t k = 0u; k < n; k++) {
                                float sum = 0.0f;
                                for (uint32_t i = 0u; i < m; i++) {
                                    sum += v_mat[c * m + i] * u_mat[i * n + k];
                                }
                                s_mat[c * n + k] = (c == k ? (1.0f + damp) : 0.0f) - sum;
                            }
                            d2[c] = rhs2[c] + neon_dot_f32(v_mat + c * m, rhs1, m);
                        }
                        pred_ok = lu_solve_k(s_mat, d2, n, damp);
                        if (pred_ok) {
                            for (uint32_t i = 0u; i < m; i++) {
                                d1[i] = rhs1[i] + neon_dot_f32(u_mat + i * n, d2, n);
                            }
                        }
                    }
                    if (pred_ok) {
                        float step_lim = 1.0f;
                        for (uint32_t i = 0u; i < m; i++) {
                            if (d1[i] < 0.0f && s1[i] + dl * d1[i] < 0.1f * s1[i]) {
                                float cand = (0.9f * s1[i]) / (-dl * d1[i]);
                                if (cand < step_lim) step_lim = cand;
                            }
                        }
                        for (uint32_t c = 0u; c < n; c++) {
                            if (d2[c] < 0.0f && s2[c] + dl * d2[c] < 0.1f * s2[c]) {
                                float cand = (0.9f * s2[c]) / (-dl * d2[c]);
                                if (cand < step_lim) step_lim = cand;
                            }
                        }
                        float sc = step_lim * dl;
                        for (uint32_t i = 0u; i < m; i++) s1[i] += sc * d1[i];
                        for (uint32_t c = 0u; c < n; c++) s2[c] += sc * d2[c];
                        clip_renorm_simplex(s1, m);
                        clip_renorm_simplex(s2, n);
                    }
                }

                // Damped Schur-complement Newton corrector at lambda = lam.
                for (uint32_t nw = 0u; nw < max_nw; nw++) {
                    for (uint32_t i = 0u; i < m; i++) {
                        u1[i] = neon_dot_f32(ac + i * n, s2, n);
                        z1[i] = lam * u1[i];
                    }
                    for (uint32_t c = 0u; c < n; c++) {
                        u2[c] = neon_dot_f32(bt + c * m, s1, m);
                        z2[c] = lam * u2[c];
                    }
                    if (!neon_softmax_f32(z1, p1, m) ||
                        !neon_softmax_f32(z2, p2, n)) {
                        bad_nf = 1;
                        break;
                    }
                    float r_inf = 0.0f;
                    for (uint32_t i = 0u; i < m; i++) {
                        f1[i] = s1[i] - p1[i];
                        float af = fabsf(f1[i]);
                        if (af > r_inf) r_inf = af;
                    }
                    for (uint32_t c = 0u; c < n; c++) {
                        f2[c] = s2[c] - p2[c];
                        float af = fabsf(f2[c]);
                        if (af > r_inf) r_inf = af;
                    }
                    if (!fixed_nw && r_inf <= tol) break;
                    total_nw++;

                    for (uint32_t c = 0u; c < n; c++) {
                        float s = 0.0f;
                        for (uint32_t i = 0u; i < m; i++) s += p1[i] * ac[i * n + c];
                        p_at[c] = s;
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        b_q[i] = neon_dot_f32(bc + i * n, p2, n);
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        float lp = lam * p1[i];
                        for (uint32_t c = 0u; c < n; c++) {
                            u_mat[i * n + c] = lp * (ac[i * n + c] - p_at[c]);
                        }
                    }
                    for (uint32_t c = 0u; c < n; c++) {
                        float lq = lam * p2[c];
                        for (uint32_t i = 0u; i < m; i++) {
                            v_mat[c * m + i] = lq * (bt[c * m + i] - b_q[i]);
                        }
                    }

                    int solved = 0;
                    if (m <= n) {
                        for (uint32_t i = 0u; i < m; i++) {
                            for (uint32_t k = 0u; k < m; k++) {
                                float sum = 0.0f;
                                for (uint32_t c = 0u; c < n; c++) {
                                    sum += u_mat[i * n + c] * v_mat[c * m + k];
                                }
                                s_mat[i * m + k] = (i == k ? (1.0f + damp) : 0.0f) - sum;
                            }
                            d1[i] = -(f1[i] + neon_dot_f32(u_mat + i * n, f2, n));
                        }
                        solved = lu_solve_k(s_mat, d1, m, damp);
                        if (solved) {
                            for (uint32_t c = 0u; c < n; c++) {
                                d2[c] = -f2[c] + neon_dot_f32(v_mat + c * m, d1, m);
                            }
                        }
                    } else {
                        for (uint32_t c = 0u; c < n; c++) {
                            for (uint32_t k = 0u; k < n; k++) {
                                float sum = 0.0f;
                                for (uint32_t i = 0u; i < m; i++) {
                                    sum += v_mat[c * m + i] * u_mat[i * n + k];
                                }
                                s_mat[c * n + k] = (c == k ? (1.0f + damp) : 0.0f) - sum;
                            }
                            d2[c] = -(f2[c] + neon_dot_f32(v_mat + c * m, f1, m));
                        }
                        solved = lu_solve_k(s_mat, d2, n, damp);
                        if (solved) {
                            for (uint32_t i = 0u; i < m; i++) {
                                d1[i] = -f1[i] + neon_dot_f32(u_mat + i * n, d2, n);
                            }
                        }
                    }

                    int accepted = 0;
                    if (solved) {
                        float alpha = 1.0f;
                        for (int ls = 0; ls < 5; ls++) {
                            for (uint32_t i = 0u; i < m; i++) {
                                t1[i] = s1[i] + alpha * d1[i];
                            }
                            for (uint32_t c = 0u; c < n; c++) {
                                t2[c] = s2[c] + alpha * d2[c];
                            }
                            clip_renorm_simplex(t1, m);
                            clip_renorm_simplex(t2, n);
                            for (uint32_t i = 0u; i < m; i++) {
                                z1[i] = lam * neon_dot_f32(ac + i * n, t2, n);
                            }
                            for (uint32_t c = 0u; c < n; c++) {
                                z2[c] = lam * neon_dot_f32(bt + c * m, t1, m);
                            }
                            if (neon_softmax_f32(z1, p1, m) &&
                                neon_softmax_f32(z2, p2, n)) {
                                float nr = 0.0f;
                                for (uint32_t i = 0u; i < m; i++) {
                                    float af = fabsf(t1[i] - p1[i]);
                                    if (af > nr) nr = af;
                                }
                                for (uint32_t c = 0u; c < n; c++) {
                                    float af = fabsf(t2[c] - p2[c]);
                                    if (af > nr) nr = af;
                                }
                                if (nr < r_inf || nr <= tol) {
                                    for (uint32_t i = 0u; i < m; i++) s1[i] = t1[i];
                                    for (uint32_t c = 0u; c < n; c++) s2[c] = t2[c];
                                    accepted = 1;
                                    break;
                                }
                            }
                            alpha *= 0.5f;
                        }
                    }
                    if (!accepted) {
                        // Damped Picard fixed-point safeguard.
                        for (uint32_t i = 0u; i < m; i++) {
                            s1[i] = 0.5f * (s1[i] + p1[i]);
                        }
                        for (uint32_t c = 0u; c < n; c++) {
                            s2[c] = 0.5f * (s2[c] + p2[c]);
                        }
                        clip_renorm_simplex(s1, m);
                        clip_renorm_simplex(s2, n);
                    }
                }
                if (bad_nf) break;
            }
        }
        if (bad_nf) {
            l_flags |= GAME_ST_NONFINITE;
            continue;
        }

        // Exact final QRE residual and Nash exploitability certificates.
        float max_u1 = -INFINITY, max_u2 = -INFINITY;
        float pay1 = 0.0f, pay2 = 0.0f;
        int cert_nf = 0;
        for (uint32_t i = 0u; i < m; i++) {
            float r = neon_dot_f32(ac + i * n, s2, n);
            u1[i] = r;
            z1[i] = lmax * r;
            if (!isfinite(r)) cert_nf = 1;
            else if (r > max_u1) max_u1 = r;
            pay1 += s1[i] * r;
        }
        for (uint32_t c = 0u; c < n; c++) {
            float r = neon_dot_f32(bt + c * m, s1, m);
            u2[c] = r;
            z2[c] = lmax * r;
            if (!isfinite(r)) cert_nf = 1;
            else if (r > max_u2) max_u2 = r;
            pay2 += s2[c] * r;
        }
        if (cert_nf || !neon_softmax_f32(z1, p1, m) ||
            !neon_softmax_f32(z2, p2, n)) {
            l_flags |= GAME_ST_NONFINITE;
            continue;
        }
        float qre_res = 0.0f;
        for (uint32_t i = 0u; i < m; i++) {
            float d = fabsf(s1[i] - p1[i]);
            if (!isfinite(d)) qre_res = INFINITY;
            else if (d > qre_res) qre_res = d;
        }
        for (uint32_t c = 0u; c < n; c++) {
            float d = fabsf(s2[c] - p2[c]);
            if (!isfinite(d)) qre_res = INFINITY;
            else if (d > qre_res) qre_res = d;
        }
        float raw_eps1 = max_u1 - pay1;
        float raw_eps2 = max_u2 - pay2;
        float eps1 = raw_eps1 > 0.0f ? raw_eps1 : 0.0f;
        float eps2 = raw_eps2 > 0.0f ? raw_eps2 : 0.0f;
        float nash_eps = eps1 > eps2 ? eps1 : eps2;
        float eu1 = pay1 + amid, eu2 = pay2 + bmid;
        if (!isfinite(max_u1) || !isfinite(max_u2) || !isfinite(pay1) ||
            !isfinite(pay2) || !isfinite(raw_eps1) || !isfinite(raw_eps2) ||
            !isfinite(qre_res) || !isfinite(nash_eps) || !isfinite(eu1) ||
            !isfinite(eu2)) {
            l_flags |= GAME_ST_NONFINITE;
            continue;
        }

        float *xo = j->x_out + (size_t)g * m;
        float *yo = j->y_out + (size_t)g * n;
        for (uint32_t i = 0u; i < m; i++) {
            xo[i] = s1[i];
            ssq_add(&l_sc, &l_ss, (double)s1[i]);
            if (fabs((double)s1[i]) > l_pk) l_pk = fabs((double)s1[i]);
        }
        for (uint32_t c = 0u; c < n; c++) {
            yo[c] = s2[c];
            ssq_add(&l_sc, &l_ss, (double)s2[c]);
            if (fabs((double)s2[c]) > l_pk) l_pk = fabs((double)s2[c]);
        }
        if (j->diag_out != NULL) {
            float *dg = j->diag_out + (size_t)g * BM_GAME_DIAG_STRIDE;
            dg[0] = qre_res;
            dg[1] = nash_eps;
            dg[2] = eu1;
            dg[3] = eu2;
        }
        l_tot += (double)(eu1 + eu2);
        if ((double)qre_res > l_aux) l_aux = (double)qre_res;
        if (total_nw > l_it) l_it = total_nw;
    }

    if (l_flags != 0u) {
        atomic_fetch_or_explicit(&j->st_flags, l_flags, memory_order_relaxed);
    }
    j->part_tot[tid] = l_tot;
    j->part_aux[tid] = l_aux;
    j->part_sc[tid] = l_sc;
    j->part_ss[tid] = l_ss;
    j->part_pk[tid] = l_pk;
    j->part_it[tid] = l_it;
}

GAME_HIDDEN bm_status bm_game_cpu_qre_range(
    const float *a_in, const float *b_in, float *x_out, float *y_out,
    float *diag_out, const bm_game_qre_params *params, uint32_t g0, uint32_t g1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *it_out)
{
    if (g1 <= g0) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        if (it_out) *it_out = 0u;
        return BM_OK;
    }
    uint32_t cnt = g1 - g0;
    uint32_t nt = resolve_threads(params->threads, cnt, 4u);
    qre_job job;
    memset(&job, 0, sizeof job);
    job.a_in = a_in;
    job.b_in = b_in;
    job.x_out = x_out;
    job.y_out = y_out;
    job.diag_out = diag_out;
    job.p = params;
    job.g0 = g0;
    job.g1 = g1;
    job.n_threads = nt;
    atomic_init(&job.st_flags, 0u);
    if (nt <= 1u) {
        qre_worker(&job, 0u);
    } else {
        bm_sme_pool_run(qre_worker, &job, nt);
    }
    uint32_t fl = atomic_load_explicit(&job.st_flags, memory_order_relaxed);
    bm_status st = flags_to_status(fl);
    if (st != BM_OK) return st;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t it_m = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        tot += job.part_tot[t];
        if (job.part_aux[t] > aux) aux = job.part_aux[t];
        ssq_merge(&sc, &ss, job.part_sc[t], job.part_ss[t]);
        if (job.part_pk[t] > pk) pk = job.part_pk[t];
        if (job.part_it[t] > it_m) it_m = job.part_it[t];
    }
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    if (it_out) *it_out = it_m;
    return BM_OK;
}

bm_status bm_cpu_game_qre_f32(const float *a_in, const float *b_in,
                              float *x_out, float *y_out, float *diag_out,
                              const bm_game_qre_params *params,
                              bm_game_info *info)
{
    bm_status st = bm_game_qre_params_check(params);
    if (st != BM_OK) return st;
    if (a_in == NULL || b_in == NULL || x_out == NULL || y_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t ng = params->n_games, m = params->m, n = params->n;
    game_ptr_range ins[2] = {
        {a_in, ng * m * n * 4u},
        {b_in, ng * m * n * 4u},
    };
    game_ptr_range outs[3] = {
        {x_out, ng * m * 4u},
        {y_out, ng * n * 4u},
        {diag_out, diag_out ? ng * BM_GAME_DIAG_STRIDE * 4u : 0u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t it_m = 0u;
    st = bm_game_cpu_qre_range(a_in, b_in, x_out, y_out, diag_out, params, 0u,
                               params->n_games, &tot, &aux, &sc, &ss, &pk,
                               &it_m);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_games;
        info->iters_used = it_m;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, ng * (m + n));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 4: Batched Correlated Equilibrium (CE) & CCE Solver
// ===========================================================================

static inline float ce_eval_regret(const float *ag, const float *bg,
                                   const float *mu, uint32_t m, uint32_t n,
                                   int is_cce, float *u1_out, float *u2_out)
{
    float u1 = 0.0f, u2 = 0.0f;
    for (uint32_t idx = 0u; idx < m * n; idx++) {
        u1 += mu[idx] * ag[idx];
        u2 += mu[idx] * bg[idx];
    }
    *u1_out = u1;
    *u2_out = u2;
    float mx_reg = 0.0f;
    if (!is_cce) {
        for (uint32_t i = 0u; i < m; i++) {
            const float *mui = mu + i * n;
            const float *ai = ag + i * n;
            float base = neon_dot_f32(mui, ai, n);
            for (uint32_t ip = 0u; ip < m; ip++) {
                if (ip == i) continue;
                float dev = neon_dot_f32(mui, ag + ip * n, n) - base;
                if (!isfinite(dev)) mx_reg = INFINITY;
                else if (dev > mx_reg) mx_reg = dev;
            }
        }
        for (uint32_t c = 0u; c < n; c++) {
            float base = 0.0f;
            for (uint32_t i = 0u; i < m; i++) base += mu[i * n + c] * bg[i * n + c];
            for (uint32_t cp = 0u; cp < n; cp++) {
                if (cp == c) continue;
                float s = 0.0f;
                for (uint32_t i = 0u; i < m; i++) s += mu[i * n + c] * bg[i * n + cp];
                float dev = s - base;
                if (!isfinite(dev)) mx_reg = INFINITY;
                else if (dev > mx_reg) mx_reg = dev;
            }
        }
    } else {
        float col_m[BM_GAME_CE_MAX_DIM], row_m[BM_GAME_CE_MAX_DIM];
        for (uint32_t i = 0u; i < m; i++) {
            float s = 0.0f;
            for (uint32_t c = 0u; c < n; c++) s += mu[i * n + c];
            row_m[i] = s;
        }
        for (uint32_t c = 0u; c < n; c++) {
            float s = 0.0f;
            for (uint32_t i = 0u; i < m; i++) s += mu[i * n + c];
            col_m[c] = s;
        }
        for (uint32_t ip = 0u; ip < m; ip++) {
            float dev = neon_dot_f32(ag + ip * n, col_m, n) - u1;
            if (!isfinite(dev)) mx_reg = INFINITY;
            else if (dev > mx_reg) mx_reg = dev;
        }
        for (uint32_t cp = 0u; cp < n; cp++) {
            float s = 0.0f;
            for (uint32_t i = 0u; i < m; i++) s += bg[i * n + cp] * row_m[i];
            float dev = s - u2;
            if (!isfinite(dev)) mx_reg = INFINITY;
            else if (dev > mx_reg) mx_reg = dev;
        }
    }
    return mx_reg;
}

typedef struct ce_job {
    const float *a_in;
    const float *b_in;
    float *mu_out;
    float *diag_out;
    const bm_game_ce_params *p;
    uint32_t g0, g1;
    uint32_t n_threads;
    _Atomic uint32_t st_flags;
    double part_tot[BM_GAME_MAX_THREADS];
    double part_aux[BM_GAME_MAX_THREADS];
    double part_sc[BM_GAME_MAX_THREADS];
    double part_ss[BM_GAME_MAX_THREADS];
    double part_pk[BM_GAME_MAX_THREADS];
    uint32_t part_it[BM_GAME_MAX_THREADS];
} ce_job;

static void __attribute__((noinline)) ce_worker(void *arg, uint32_t tid)
{
    ce_job *j = (ce_job *)arg;
    const bm_game_ce_params *p = j->p;
    const uint32_t m = p->m, n = p->n, mn = m * n;
    const uint32_t n_iters = p->n_iters;
    const float ww = p->welfare_weight;
    const float tol = p->tol == 0.0f ? 1.0e-5f : p->tol;
    const float step_sc = p->step_scale == 0.0f ? 1.0f : p->step_scale;
    const uint32_t algo = p->algo;
    const int fixed_it = (p->flags & BM_GAME_CE_FLAG_FIXED_ITERS) != 0u;

    const uint32_t total = j->g1 - j->g0;
    const uint32_t start =
        j->g0 + (uint32_t)(((uint64_t)total * tid) / j->n_threads);
    const uint32_t end =
        j->g0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / j->n_threads);

    float an[BM_GAME_CE_MAX_DIM * BM_GAME_CE_MAX_DIM];
    float bn[BM_GAME_CE_MAX_DIM * BM_GAME_CE_MAX_DIM];
    float bnt[BM_GAME_CE_MAX_DIM * BM_GAME_CE_MAX_DIM];
    float mu[BM_GAME_CE_MAX_DIM * BM_GAME_CE_MAX_DIM];
    float mu_new[BM_GAME_CE_MAX_DIM * BM_GAME_CE_MAX_DIM];
    float mu_bar[BM_GAME_CE_MAX_DIM * BM_GAME_CE_MAX_DIM];
    float mu_avg[BM_GAME_CE_MAX_DIM * BM_GAME_CE_MAX_DIM];
    float grad[BM_GAME_CE_MAX_DIM * BM_GAME_CE_MAX_DIM];
    float al[BM_GAME_CE_MAX_DIM * BM_GAME_CE_MAX_DIM];
    float be[BM_GAME_CE_MAX_DIM * BM_GAME_CE_MAX_DIM];
    float al_avg[BM_GAME_CE_MAX_DIM * BM_GAME_CE_MAX_DIM];
    float be_avg[BM_GAME_CE_MAX_DIM * BM_GAME_CE_MAX_DIM];
    float row_al_s[BM_GAME_CE_MAX_DIM], row_be_s[BM_GAME_CE_MAX_DIM];

    uint32_t l_flags = 0u;
    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;
    uint32_t l_it = 0u;

    for (uint32_t g = start; g < end; g++) {
        const float *ag = j->a_in + (size_t)g * mn;
        const float *bg = j->b_in + (size_t)g * mn;
        float amin = INFINITY, amax = -INFINITY;
        float bmin = INFINITY, bmax = -INFINITY;
        int bad_nf = 0;
        for (uint32_t idx = 0u; idx < mn; idx++) {
            float va = ag[idx], vb = bg[idx];
            if (!isfinite(va) || !isfinite(vb)) {
                bad_nf = 1;
                break;
            }
            if (va < amin) amin = va;
            if (va > amax) amax = va;
            if (vb < bmin) bmin = vb;
            if (vb > bmax) bmax = vb;
        }
        if (bad_nf) {
            l_flags |= GAME_ST_NONFINITE;
            continue;
        }

        float sa = 0.5f * amax - 0.5f * amin;
        float sb = 0.5f * bmax - 0.5f * bmin;
        float span = sa > sb ? sa : sb;
        float amid = 0.5f * amax + 0.5f * amin;
        float bmid = 0.5f * bmax + 0.5f * bmin;
        float uni = 1.0f / (float)mn;
        uint32_t used_it = 0u;

        if (!(span >= FLT_MIN)) {
            for (uint32_t idx = 0u; idx < mn; idx++) mu[idx] = uni;
            used_it = 1u;
        } else {
            float fa2 = 0.0f, fb2 = 0.0f, rmax2 = 0.0f, cmax2 = 0.0f;
            for (uint32_t i = 0u; i < m; i++) {
                float rs = 0.0f;
                for (uint32_t c = 0u; c < n; c++) {
                    float na = (ag[i * n + c] - amid) / span;
                    float nb = (bg[i * n + c] - bmid) / span;
                    an[i * n + c] = na;
                    bn[i * n + c] = nb;
                    bnt[c * m + i] = nb;
                    fa2 += na * na;
                    fb2 += nb * nb;
                    rs += na * na;
                }
                if (rs > rmax2) rmax2 = rs;
            }
            for (uint32_t c = 0u; c < n; c++) {
                float cs = 0.0f;
                for (uint32_t i = 0u; i < m; i++) {
                    float nb = bnt[c * m + i];
                    cs += nb * nb;
                }
                if (cs > cmax2) cmax2 = cs;
            }

            if (algo == BM_GAME_CE_PDHG) {
                // Exact spectral norm bound ||K||_2 <= L.
                float l_bnd = sqrtf(2.0f * (fa2 + (float)m * rmax2 + fb2 +
                                            (float)n * cmax2));
                if (l_bnd < 1.0e-6f) l_bnd = 1.0f;
                float ratio = step_sc / sqrtf((float)mn);
                float tau = (0.95f / l_bnd) * ratio;
                float sig = (0.95f / l_bnd) / ratio;
                // Objective scale normalized cleanly when utilitarian welfare > 0.
                float w_obj = ww > 0.0f ? (0.25f * ww / (1.0f + 0.25f * ww)) : 0.0f;

                for (uint32_t idx = 0u; idx < mn; idx++) {
                    mu[idx] = uni;
                    mu_avg[idx] = 0.0f;
                }
                for (uint32_t i = 0u; i < m * m; i++) {
                    al[i] = 0.0f;
                    al_avg[i] = 0.0f;
                }
                for (uint32_t c = 0u; c < n * n; c++) {
                    be[c] = 0.0f;
                    be_avg[c] = 0.0f;
                }
                float w_acc = 0.0f;

                for (uint32_t it = 0u; it < n_iters; it++) {
                    used_it = it + 1u;
                    // Row sums of alpha and beta for K^T(al, be).
                    for (uint32_t i = 0u; i < m; i++) {
                        float s = 0.0f;
                        for (uint32_t ip = 0u; ip < m; ip++) s += al[i * m + ip];
                        row_al_s[i] = s;
                    }
                    for (uint32_t c = 0u; c < n; c++) {
                        float s = 0.0f;
                        for (uint32_t cp = 0u; cp < n; cp++) s += be[c * n + cp];
                        row_be_s[c] = s;
                    }
                    // grad_{i,c} = -w_obj*(an+bn) + (al*an)_{i,c} - row_al_s[i]*an_{i,c}
                    //              + (bn*be^T)_{i,c} - row_be_s[c]*bn_{i,c}
                    for (uint32_t i = 0u; i < m; i++) {
                        const float *ali = al + i * m;
                        const float *ani = an + i * n;
                        const float *bni = bn + i * n;
                        float ras = row_al_s[i];
                        for (uint32_t c = 0u; c < n; c++) {
                            float s_a = 0.0f;
                            for (uint32_t ip = 0u; ip < m; ip++) {
                                s_a += ali[ip] * an[ip * n + c];
                            }
                            float s_b = neon_dot_f32(bni, be + c * n, n);
                            float g_val = -w_obj * (ani[c] + bni[c]) +
                                          (s_a - ras * ani[c]) +
                                          (s_b - row_be_s[c] * bni[c]);
                            grad[i * n + c] = mu[i * n + c] - tau * g_val;
                        }
                    }
                    if (!simplex_project_f32(grad, mu_new, mn)) {
                        bad_nf = 1;
                        break;
                    }
                    for (uint32_t idx = 0u; idx < mn; idx++) {
                        mu_bar[idx] = 2.0f * mu_new[idx] - mu[idx];
                        mu[idx] = mu_new[idx];
                    }
                    // Dual updates: R1(mu_bar) = mu_bar * an^T - u1_row,
                    //               R2(mu_bar) = mu_bar^T * bn - u2_col.
                    for (uint32_t i = 0u; i < m; i++) {
                        const float *mbi = mu_bar + i * n;
                        float base = neon_dot_f32(mbi, an + i * n, n);
                        for (uint32_t ip = 0u; ip < m; ip++) {
                            if (ip == i) {
                                al[i * m + ip] = 0.0f;
                                continue;
                            }
                            float r = neon_dot_f32(mbi, an + ip * n, n) - base;
                            float nv = al[i * m + ip] + sig * r;
                            al[i * m + ip] = nv > 0.0f ? nv : 0.0f;
                        }
                    }
                    for (uint32_t c = 0u; c < n; c++) {
                        float mbc[BM_GAME_CE_MAX_DIM];
                        for (uint32_t i = 0u; i < m; i++) mbc[i] = mu_bar[i * n + c];
                        float base = neon_dot_f32(mbc, bnt + c * m, m);
                        for (uint32_t cp = 0u; cp < n; cp++) {
                            if (cp == c) {
                                be[c * n + cp] = 0.0f;
                                continue;
                            }
                            float r = neon_dot_f32(mbc, bnt + cp * m, m) - base;
                            float nv = be[c * n + cp] + sig * r;
                            be[c * n + cp] = nv > 0.0f ? nv : 0.0f;
                        }
                    }
                    w_acc += 1.0f;
                    for (uint32_t idx = 0u; idx < mn; idx++) mu_avg[idx] += mu[idx];
                    for (uint32_t i = 0u; i < m * m; i++) al_avg[i] += al[i];
                    for (uint32_t c = 0u; c < n * n; c++) be_avg[c] += be[c];

                    // Periodic ergodic restart every 32 iterations.
                    if (((it + 1u) & 31u) == 0u) {
                        for (uint32_t idx = 0u; idx < mn; idx++) {
                            mu[idx] = mu_avg[idx] / w_acc;
                            mu_avg[idx] = 0.0f;
                        }
                        for (uint32_t i = 0u; i < m * m; i++) {
                            al[i] = al_avg[i] / w_acc;
                            al_avg[i] = 0.0f;
                        }
                        for (uint32_t c = 0u; c < n * n; c++) {
                            be[c] = be_avg[c] / w_acc;
                            be_avg[c] = 0.0f;
                        }
                        w_acc = 0.0f;
                        if (!fixed_it && ww == 0.0f) {
                            float tu1 = 0.0f, tu2 = 0.0f;
                            float reg = ce_eval_regret(ag, bg, mu, m, n, 0, &tu1, &tu2);
                            if (reg <= tol) break;
                        }
                    }
                }
                if (w_acc > 0.0f) {
                    for (uint32_t idx = 0u; idx < mn; idx++) {
                        mu[idx] = mu_avg[idx] / w_acc;
                    }
                }
            } else if (algo == BM_GAME_CE_CCE_PDHG) {
                // Coarse Correlated Equilibrium PDHG (m + n external regret duals).
                float l_bnd = sqrtf(2.0f * (fa2 + (float)m * fa2 + fb2 + (float)n * fb2));
                if (l_bnd < 1.0e-6f) l_bnd = 1.0f;
                float ratio = step_sc / sqrtf((float)mn);
                float tau = (0.95f / l_bnd) * ratio;
                float sig = (0.95f / l_bnd) / ratio;
                float w_obj = ww > 0.0f ? (0.25f * ww / (1.0f + 0.25f * ww)) : 0.0f;

                float al1[BM_GAME_CE_MAX_DIM], be1[BM_GAME_CE_MAX_DIM];
                float al1_avg[BM_GAME_CE_MAX_DIM], be1_avg[BM_GAME_CE_MAX_DIM];
                for (uint32_t idx = 0u; idx < mn; idx++) {
                    mu[idx] = uni;
                    mu_avg[idx] = 0.0f;
                }
                for (uint32_t i = 0u; i < m; i++) {
                    al1[i] = 0.0f;
                    al1_avg[i] = 0.0f;
                }
                for (uint32_t c = 0u; c < n; c++) {
                    be1[c] = 0.0f;
                    be1_avg[c] = 0.0f;
                }
                float w_acc = 0.0f;

                for (uint32_t it = 0u; it < n_iters; it++) {
                    used_it = it + 1u;
                    float sum_a = 0.0f, sum_b = 0.0f;
                    for (uint32_t i = 0u; i < m; i++) sum_a += al1[i];
                    for (uint32_t c = 0u; c < n; c++) sum_b += be1[c];

                    float al_a[BM_GAME_CE_MAX_DIM], b_be[BM_GAME_CE_MAX_DIM];
                    for (uint32_t c = 0u; c < n; c++) {
                        float s = 0.0f;
                        for (uint32_t ip = 0u; ip < m; ip++) s += al1[ip] * an[ip * n + c];
                        al_a[c] = s;
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        b_be[i] = neon_dot_f32(bn + i * n, be1, n);
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        for (uint32_t c = 0u; c < n; c++) {
                            float g_val = -w_obj * (an[i * n + c] + bn[i * n + c]) +
                                          (al_a[c] - sum_a * an[i * n + c]) +
                                          (b_be[i] - sum_b * bn[i * n + c]);
                            grad[i * n + c] = mu[i * n + c] - tau * g_val;
                        }
                    }
                    if (!simplex_project_f32(grad, mu_new, mn)) {
                        bad_nf = 1;
                        break;
                    }
                    for (uint32_t idx = 0u; idx < mn; idx++) {
                        mu_bar[idx] = 2.0f * mu_new[idx] - mu[idx];
                        mu[idx] = mu_new[idx];
                    }
                    float u1_b = 0.0f, u2_b = 0.0f;
                    float col_m[BM_GAME_CE_MAX_DIM], row_m[BM_GAME_CE_MAX_DIM];
                    for (uint32_t i = 0u; i < m; i++) row_m[i] = 0.0f;
                    for (uint32_t c = 0u; c < n; c++) col_m[c] = 0.0f;
                    for (uint32_t i = 0u; i < m; i++) {
                        for (uint32_t c = 0u; c < n; c++) {
                            float mv = mu_bar[i * n + c];
                            row_m[i] += mv;
                            col_m[c] += mv;
                            u1_b += mv * an[i * n + c];
                            u2_b += mv * bn[i * n + c];
                        }
                    }
                    for (uint32_t ip = 0u; ip < m; ip++) {
                        float r = neon_dot_f32(an + ip * n, col_m, n) - u1_b;
                        float nv = al1[ip] + sig * r;
                        al1[ip] = nv > 0.0f ? nv : 0.0f;
                    }
                    for (uint32_t cp = 0u; cp < n; cp++) {
                        float r = neon_dot_f32(bnt + cp * m, row_m, m) - u2_b;
                        float nv = be1[cp] + sig * r;
                        be1[cp] = nv > 0.0f ? nv : 0.0f;
                    }
                    w_acc += 1.0f;
                    for (uint32_t idx = 0u; idx < mn; idx++) mu_avg[idx] += mu[idx];
                    for (uint32_t i = 0u; i < m; i++) al1_avg[i] += al1[i];
                    for (uint32_t c = 0u; c < n; c++) be1_avg[c] += be1[c];

                    if (((it + 1u) & 31u) == 0u) {
                        for (uint32_t idx = 0u; idx < mn; idx++) {
                            mu[idx] = mu_avg[idx] / w_acc;
                            mu_avg[idx] = 0.0f;
                        }
                        for (uint32_t i = 0u; i < m; i++) {
                            al1[i] = al1_avg[i] / w_acc;
                            al1_avg[i] = 0.0f;
                        }
                        for (uint32_t c = 0u; c < n; c++) {
                            be1[c] = be1_avg[c] / w_acc;
                            be1_avg[c] = 0.0f;
                        }
                        w_acc = 0.0f;
                        if (!fixed_it && ww == 0.0f) {
                            float tu1 = 0.0f, tu2 = 0.0f;
                            float reg = ce_eval_regret(ag, bg, mu, m, n, 1, &tu1, &tu2);
                            if (reg <= tol) break;
                        }
                    }
                }
                if (w_acc > 0.0f) {
                    for (uint32_t idx = 0u; idx < mn; idx++) {
                        mu[idx] = mu_avg[idx] / w_acc;
                    }
                }
            } else {
                // Blum-Mansour / Hart-Mas-Colell Swap-Regret Matching+.
                float x[BM_GAME_CE_MAX_DIM], y[BM_GAME_CE_MAX_DIM];
                float xn[BM_GAME_CE_MAX_DIM], yn[BM_GAME_CE_MAX_DIM];
                float pm[BM_GAME_CE_MAX_DIM * BM_GAME_CE_MAX_DIM];
                float qm[BM_GAME_CE_MAX_DIM * BM_GAME_CE_MAX_DIM];
                float inv_m = 1.0f / (float)m, inv_n = 1.0f / (float)n;
                for (uint32_t i = 0u; i < m; i++) x[i] = inv_m;
                for (uint32_t c = 0u; c < n; c++) y[c] = inv_n;
                for (uint32_t i = 0u; i < m * m; i++) al[i] = 0.0f;
                for (uint32_t c = 0u; c < n * n; c++) be[c] = 0.0f;
                for (uint32_t idx = 0u; idx < mn; idx++) mu_avg[idx] = 0.0f;
                float w_acc = 0.0f;

                for (uint32_t it = 0u; it < n_iters; it++) {
                    used_it = it + 1u;
                    float wt = (float)(it + 1u);
                    w_acc += wt;
                    for (uint32_t i = 0u; i < m; i++) {
                        for (uint32_t c = 0u; c < n; c++) {
                            mu_avg[i * n + c] += wt * x[i] * y[c];
                        }
                    }
                    // Instantaneous payoffs u1 = an * y, u2 = bnt * x.
                    float u1v[BM_GAME_CE_MAX_DIM], u2v[BM_GAME_CE_MAX_DIM];
                    for (uint32_t i = 0u; i < m; i++) {
                        u1v[i] = neon_dot_f32(an + i * n, y, n);
                    }
                    for (uint32_t c = 0u; c < n; c++) {
                        u2v[c] = neon_dot_f32(bnt + c * m, x, m);
                    }
                    // Update internal swap regrets+ and smooth Hart-Mas-Colell transition matrices.
                    for (uint32_t i = 0u; i < m; i++) {
                        float rs = 0.0f;
                        for (uint32_t ip = 0u; ip < m; ip++) {
                            if (ip == i) {
                                al[i * m + ip] = 0.0f;
                                continue;
                            }
                            float r = al[i * m + ip] + x[i] * (u1v[ip] - u1v[i]);
                            float rp = r > 0.0f ? r : 0.0f;
                            al[i * m + ip] = rp;
                            rs += rp;
                        }
                        float den = rs + 2.0f;
                        for (uint32_t ip = 0u; ip < m; ip++) {
                            pm[i * m + ip] = (ip == i) ? (2.0f / den) : (al[i * m + ip] / den);
                        }
                    }
                    for (uint32_t c = 0u; c < n; c++) {
                        float rs = 0.0f;
                        for (uint32_t cp = 0u; cp < n; cp++) {
                            if (cp == c) {
                                be[c * n + cp] = 0.0f;
                                continue;
                            }
                            float r = be[c * n + cp] + y[c] * (u2v[cp] - u2v[c]);
                            float rp = r > 0.0f ? r : 0.0f;
                            be[c * n + cp] = rp;
                            rs += rp;
                        }
                        float den = rs + 2.0f;
                        for (uint32_t cp = 0u; cp < n; cp++) {
                            qm[c * n + cp] = (cp == c) ? (2.0f / den) : (be[c * n + cp] / den);
                        }
                    }
                    // Stationary distribution x = x * P, y = y * Q (damped power steps).
                    for (int pw = 0; pw < 16; pw++) {
                        for (uint32_t ip = 0u; ip < m; ip++) {
                            float s = 0.0f;
                            for (uint32_t i = 0u; i < m; i++) s += x[i] * pm[i * m + ip];
                            xn[ip] = 0.5f * (x[ip] + s);
                        }
                        float sx = 0.0f;
                        for (uint32_t i = 0u; i < m; i++) sx += xn[i];
                        for (uint32_t i = 0u; i < m; i++) x[i] = xn[i] / sx;

                        for (uint32_t cp = 0u; cp < n; cp++) {
                            float s = 0.0f;
                            for (uint32_t c = 0u; c < n; c++) s += y[c] * qm[c * n + cp];
                            yn[cp] = 0.5f * (y[cp] + s);
                        }
                        float sy = 0.0f;
                        for (uint32_t c = 0u; c < n; c++) sy += yn[c];
                        for (uint32_t c = 0u; c < n; c++) y[c] = yn[c] / sy;
                    }
                }
                for (uint32_t idx = 0u; idx < mn; idx++) {
                    mu[idx] = mu_avg[idx] / w_acc;
                }
            }
            if (bad_nf) {
                l_flags |= GAME_ST_NONFINITE;
                continue;
            }
        }

        // Exact unnormalized swap / CCE regret certificate.
        float u1 = 0.0f, u2 = 0.0f;
        int is_cce = (algo == BM_GAME_CE_CCE_PDHG);
        float mx_reg = ce_eval_regret(ag, bg, mu, m, n, is_cce, &u1, &u2);
        float welf = u1 + u2;
        if (!isfinite(mx_reg) || !isfinite(u1) || !isfinite(u2) ||
            !isfinite(welf)) {
            l_flags |= GAME_ST_NONFINITE;
            continue;
        }

        float *mo = j->mu_out + (size_t)g * mn;
        for (uint32_t idx = 0u; idx < mn; idx++) {
            mo[idx] = mu[idx];
            ssq_add(&l_sc, &l_ss, (double)mu[idx]);
            if (fabs((double)mu[idx]) > l_pk) l_pk = fabs((double)mu[idx]);
        }
        if (j->diag_out != NULL) {
            float *dg = j->diag_out + (size_t)g * BM_GAME_DIAG_STRIDE;
            dg[0] = mx_reg;
            dg[1] = u1;
            dg[2] = u2;
            dg[3] = welf;
        }
        l_tot += (double)welf;
        if ((double)mx_reg > l_aux) l_aux = (double)mx_reg;
        if (used_it > l_it) l_it = used_it;
    }

    if (l_flags != 0u) {
        atomic_fetch_or_explicit(&j->st_flags, l_flags, memory_order_relaxed);
    }
    j->part_tot[tid] = l_tot;
    j->part_aux[tid] = l_aux;
    j->part_sc[tid] = l_sc;
    j->part_ss[tid] = l_ss;
    j->part_pk[tid] = l_pk;
    j->part_it[tid] = l_it;
}

GAME_HIDDEN bm_status bm_game_cpu_ce_range(
    const float *a_in, const float *b_in, float *mu_out, float *diag_out,
    const bm_game_ce_params *params, uint32_t g0, uint32_t g1, double *tot_out,
    double *aux_out, double *sc_out, double *ss_out, double *pk_out,
    uint32_t *it_out)
{
    if (g1 <= g0) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        if (it_out) *it_out = 0u;
        return BM_OK;
    }
    uint32_t cnt = g1 - g0;
    uint32_t nt = resolve_threads(params->threads, cnt, 4u);
    ce_job job;
    memset(&job, 0, sizeof job);
    job.a_in = a_in;
    job.b_in = b_in;
    job.mu_out = mu_out;
    job.diag_out = diag_out;
    job.p = params;
    job.g0 = g0;
    job.g1 = g1;
    job.n_threads = nt;
    atomic_init(&job.st_flags, 0u);
    if (nt <= 1u) {
        ce_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ce_worker, &job, nt);
    }
    uint32_t fl = atomic_load_explicit(&job.st_flags, memory_order_relaxed);
    bm_status st = flags_to_status(fl);
    if (st != BM_OK) return st;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t it_m = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        tot += job.part_tot[t];
        if (job.part_aux[t] > aux) aux = job.part_aux[t];
        ssq_merge(&sc, &ss, job.part_sc[t], job.part_ss[t]);
        if (job.part_pk[t] > pk) pk = job.part_pk[t];
        if (job.part_it[t] > it_m) it_m = job.part_it[t];
    }
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    if (it_out) *it_out = it_m;
    return BM_OK;
}

bm_status bm_cpu_game_ce_f32(const float *a_in, const float *b_in,
                             float *mu_out, float *diag_out,
                             const bm_game_ce_params *params,
                             bm_game_info *info)
{
    bm_status st = bm_game_ce_params_check(params);
    if (st != BM_OK) return st;
    if (a_in == NULL || b_in == NULL || mu_out == NULL) return BM_ERR_ARG;
    const size_t ng = params->n_games, m = params->m, n = params->n;
    game_ptr_range ins[2] = {
        {a_in, ng * m * n * 4u},
        {b_in, ng * m * n * 4u},
    };
    game_ptr_range outs[2] = {
        {mu_out, ng * m * n * 4u},
        {diag_out, diag_out ? ng * BM_GAME_DIAG_STRIDE * 4u : 0u},
    };
    if (check_ptr_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t it_m = 0u;
    st = bm_game_cpu_ce_range(a_in, b_in, mu_out, diag_out, params, 0u,
                              params->n_games, &tot, &aux, &sc, &ss, &pk,
                              &it_m);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_games;
        info->iters_used = it_m;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, ng * m * n);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 5: Batched Evolutionary Replicator-Mutator Dynamics & ESS Engine
// ===========================================================================

static inline int softmax_masked_f32(const float *z, const uint8_t *alive,
                                     float *out, uint32_t n)
{
    float mx = -INFINITY;
    uint32_t n_alive = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        if (!alive[i]) continue;
        if (!isfinite(z[i])) return 0;
        if (z[i] > mx) mx = z[i];
        n_alive++;
    }
    if (n_alive == 0u) return 0;
    float sum = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        if (!alive[i]) {
            out[i] = 0.0f;
            continue;
        }
        float d = z[i] - mx;
        if (d < -80.0f) d = -80.0f;
        float e = expf(d);
        out[i] = e;
        sum += e;
    }
    if (!isfinite(sum) || sum <= 0.0f) return 0;
    for (uint32_t i = 0u; i < n; i++) out[i] = out[i] / sum;
    return 1;
}

// Positivity-preserving 6-term Poisson-Taylor exact step for dx/dt = (Q^T - I)x.
static inline int apply_matrix_mutation(float *x, const float *qt, uint32_t n,
                                        float h)
{
    if (h <= 0.0f) return 1;
    uint32_t n_sub = (uint32_t)ceilf(h / 0.5f);
    if (n_sub < 1u) n_sub = 1u;
    float hs = h / (float)n_sub;
    float emh = expf(-hs);
    float term[BM_GAME_REP_MAX_DIM], nxt[BM_GAME_REP_MAX_DIM],
        acc[BM_GAME_REP_MAX_DIM];
    for (uint32_t sub = 0u; sub < n_sub; sub++) {
        for (uint32_t i = 0u; i < n; i++) {
            term[i] = x[i];
            acc[i] = x[i];
        }
        for (uint32_t k = 1u; k <= 6u; k++) {
            float sc = hs / (float)k;
            for (uint32_t i = 0u; i < n; i++) {
                float v = sc * neon_dot_f32(qt + i * n, term, n);
                nxt[i] = v;
                acc[i] += v;
            }
            for (uint32_t i = 0u; i < n; i++) term[i] = nxt[i];
        }
        float sum = 0.0f;
        for (uint32_t i = 0u; i < n; i++) {
            float v = emh * acc[i];
            if (!isfinite(v)) return 0;
            if (v < 0.0f) v = 0.0f;
            x[i] = v;
            sum += v;
        }
        if (!isfinite(sum) || sum <= 0.0f) return 0;
        for (uint32_t i = 0u; i < n; i++) x[i] = x[i] / sum;
    }
    return 1;
}

static inline void apply_uniform_mutation(float *x, uint32_t n, float mut_rate,
                                          float h)
{
    if (mut_rate <= 0.0f || h <= 0.0f) return;
    float a = expf(-mut_rate * h);
    float b = (1.0f - a) / (float)n;
    float s = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        float v = a * x[i] + b;
        x[i] = v;
        s += v;
    }
    for (uint32_t i = 0u; i < n; i++) x[i] = x[i] / s;
}

typedef struct rep_job {
    const float *a_in;
    const float *x0_in;
    const float *b_in;
    const float *y0_in;
    const float *q1_in;
    const float *q2_in;
    float *x_out;
    float *y_out;
    float *diag_out;
    const bm_game_replicator_params *p;
    uint32_t g0, g1;
    uint32_t n_threads;
    _Atomic uint32_t st_flags;
    double part_tot[BM_GAME_MAX_THREADS];
    double part_aux[BM_GAME_MAX_THREADS];
    double part_sc[BM_GAME_MAX_THREADS];
    double part_ss[BM_GAME_MAX_THREADS];
    double part_pk[BM_GAME_MAX_THREADS];
} rep_job;

static void __attribute__((noinline)) rep_worker(void *arg, uint32_t tid)
{
    rep_job *j = (rep_job *)arg;
    const bm_game_replicator_params *p = j->p;
    const uint32_t m = p->m, n = p->n, mn = m * n;
    const uint32_t n_steps = p->n_steps;
    const float dt = p->dt, h_mut = 0.5f * dt;
    const float mut_rate = p->mut_rate;
    const int asym = (p->rep_mode == BM_GAME_REP_ASYMMETRIC);
    const int has_q1 = (j->q1_in != NULL);
    const int has_q2 = (asym && j->q2_in != NULL);
    const int has_mut1 = has_q1 || (mut_rate > 0.0f);
    const int has_mut2 = asym && (has_q2 || (mut_rate > 0.0f));

    const uint32_t total = j->g1 - j->g0;
    const uint32_t start =
        j->g0 + (uint32_t)(((uint64_t)total * tid) / j->n_threads);
    const uint32_t end =
        j->g0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / j->n_threads);

    float x[BM_GAME_REP_MAX_DIM], y[BM_GAME_REP_MAX_DIM];
    float zx[BM_GAME_REP_MAX_DIM], zy[BM_GAME_REP_MAX_DIM];
    float xt[BM_GAME_REP_MAX_DIM], yt[BM_GAME_REP_MAX_DIM];
    float zt[BM_GAME_REP_MAX_DIM], zty[BM_GAME_REP_MAX_DIM];
    float k1x[BM_GAME_REP_MAX_DIM], k2x[BM_GAME_REP_MAX_DIM],
        k3x[BM_GAME_REP_MAX_DIM], k4x[BM_GAME_REP_MAX_DIM];
    float k1y[BM_GAME_REP_MAX_DIM], k2y[BM_GAME_REP_MAX_DIM],
        k3y[BM_GAME_REP_MAX_DIM], k4y[BM_GAME_REP_MAX_DIM];
    float bt[BM_GAME_REP_MAX_DIM * BM_GAME_REP_MAX_DIM];
    float q1t[BM_GAME_REP_MAX_DIM * BM_GAME_REP_MAX_DIM];
    float q2t[BM_GAME_REP_MAX_DIM * BM_GAME_REP_MAX_DIM];
    uint8_t alive_x[BM_GAME_REP_MAX_DIM], alive_y[BM_GAME_REP_MAX_DIM];

    uint32_t l_flags = 0u;
    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;

    for (uint32_t g = start; g < end; g++) {
        const float *ag = j->a_in + (size_t)g * mn;
        const float *x0g = j->x0_in + (size_t)g * m;
        const float *bg = asym ? (j->b_in + (size_t)g * mn) : NULL;
        const float *y0g = asym ? (j->y0_in + (size_t)g * n) : NULL;
        const float *q1g = has_q1 ? (j->q1_in + (size_t)g * m * m) : NULL;
        const float *q2g = has_q2 ? (j->q2_in + (size_t)g * n * n) : NULL;

        // Scan ALL inputs for NONFINITE before RANGE (preserve NONFINITE > RANGE).
        uint32_t gf = 0u;
        for (uint32_t idx = 0u; idx < mn; idx++) {
            if (!isfinite(ag[idx])) gf |= GAME_ST_NONFINITE;
            if (asym && !isfinite(bg[idx])) gf |= GAME_ST_NONFINITE;
        }
        float sx0 = 0.0f;
        for (uint32_t i = 0u; i < m; i++) {
            float v = x0g[i];
            if (!isfinite(v)) gf |= GAME_ST_NONFINITE;
            else if (v < 0.0f) gf |= GAME_ST_RANGE;
            else sx0 += v;
        }
        if ((gf & GAME_ST_NONFINITE) == 0u && (!isfinite(sx0) || sx0 < FLT_MIN)) {
            gf |= GAME_ST_RANGE;
        }
        float sy0 = 0.0f;
        if (asym) {
            for (uint32_t c = 0u; c < n; c++) {
                float v = y0g[c];
                if (!isfinite(v)) gf |= GAME_ST_NONFINITE;
                else if (v < 0.0f) gf |= GAME_ST_RANGE;
                else sy0 += v;
            }
            if ((gf & GAME_ST_NONFINITE) == 0u &&
                (!isfinite(sy0) || sy0 < FLT_MIN)) {
                gf |= GAME_ST_RANGE;
            }
        }
        if (has_q1) {
            for (uint32_t r = 0u; r < m; r++) {
                float rs = 0.0f;
                for (uint32_t c = 0u; c < m; c++) {
                    float v = q1g[r * m + c];
                    if (!isfinite(v)) gf |= GAME_ST_NONFINITE;
                    else if (v < 0.0f) gf |= GAME_ST_RANGE;
                    else rs += v;
                    q1t[c * m + r] = v;
                }
                if ((gf & GAME_ST_NONFINITE) == 0u &&
                    (!isfinite(rs) || fabsf(rs - 1.0f) > 1.0e-3f)) {
                    gf |= GAME_ST_RANGE;
                }
            }
        }
        if (has_q2) {
            for (uint32_t r = 0u; r < n; r++) {
                float rs = 0.0f;
                for (uint32_t c = 0u; c < n; c++) {
                    float v = q2g[r * n + c];
                    if (!isfinite(v)) gf |= GAME_ST_NONFINITE;
                    else if (v < 0.0f) gf |= GAME_ST_RANGE;
                    else rs += v;
                    q2t[c * n + r] = v;
                }
                if ((gf & GAME_ST_NONFINITE) == 0u &&
                    (!isfinite(rs) || fabsf(rs - 1.0f) > 1.0e-3f)) {
                    gf |= GAME_ST_RANGE;
                }
            }
        }
        if (gf != 0u) {
            l_flags |= gf;
            continue;
        }

        for (uint32_t i = 0u; i < m; i++) x[i] = x0g[i] / sx0;
        if (asym) {
            for (uint32_t c = 0u; c < n; c++) y[c] = y0g[c] / sy0;
            for (uint32_t i = 0u; i < m; i++) {
                for (uint32_t c = 0u; c < n; c++) bt[c * m + i] = bg[i * n + c];
            }
        }

        int bad_nf = 0;
        if (!asym) {
            // Symmetric single-population replicator-mutator dynamics.
            if (!has_mut1) {
                float zmx = -INFINITY;
                for (uint32_t i = 0u; i < m; i++) {
                    alive_x[i] = (x[i] > 0.0f) ? 1u : 0u;
                    if (alive_x[i]) {
                        zx[i] = logf(x[i]);
                        if (zx[i] > zmx) zmx = zx[i];
                    } else {
                        zx[i] = -INFINITY;
                    }
                }
                for (uint32_t i = 0u; i < m; i++) {
                    if (alive_x[i]) zx[i] -= zmx;
                }
                for (uint32_t st = 0u; st < n_steps; st++) {
                    for (uint32_t i = 0u; i < m; i++) {
                        k1x[i] = neon_dot_f32(ag + i * m, x, m);
                        zt[i] = alive_x[i] ? (zx[i] + 0.5f * dt * k1x[i]) : -INFINITY;
                    }
                    if (!softmax_masked_f32(zt, alive_x, xt, m)) {
                        bad_nf = 1;
                        break;
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        k2x[i] = neon_dot_f32(ag + i * m, xt, m);
                        zt[i] = alive_x[i] ? (zx[i] + 0.5f * dt * k2x[i]) : -INFINITY;
                    }
                    if (!softmax_masked_f32(zt, alive_x, xt, m)) {
                        bad_nf = 1;
                        break;
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        k3x[i] = neon_dot_f32(ag + i * m, xt, m);
                        zt[i] = alive_x[i] ? (zx[i] + dt * k3x[i]) : -INFINITY;
                    }
                    if (!softmax_masked_f32(zt, alive_x, xt, m)) {
                        bad_nf = 1;
                        break;
                    }
                    float zmax = -INFINITY;
                    for (uint32_t i = 0u; i < m; i++) {
                        k4x[i] = neon_dot_f32(ag + i * m, xt, m);
                        if (alive_x[i]) {
                            float nz = zx[i] + (dt / 6.0f) *
                                                   (k1x[i] + 2.0f * k2x[i] +
                                                    2.0f * k3x[i] + k4x[i]);
                            if (!isfinite(nz)) {
                                bad_nf = 1;
                                break;
                            }
                            zx[i] = nz;
                            if (nz > zmax) zmax = nz;
                        }
                    }
                    if (bad_nf) break;
                    for (uint32_t i = 0u; i < m; i++) {
                        if (alive_x[i]) {
                            float d = zx[i] - zmax;
                            zx[i] = d < -80.0f ? -80.0f : d;
                        }
                    }
                    if (!softmax_masked_f32(zx, alive_x, x, m)) {
                        bad_nf = 1;
                        break;
                    }
                }
            } else {
                // Strang-split replicator-mutator dynamics.
                for (uint32_t st = 0u; st < n_steps; st++) {
                    if (has_q1) {
                        if (!apply_matrix_mutation(x, q1t, m, h_mut)) {
                            bad_nf = 1;
                            break;
                        }
                    } else {
                        apply_uniform_mutation(x, m, mut_rate, h_mut);
                    }
                    float zmx = -INFINITY;
                    for (uint32_t i = 0u; i < m; i++) {
                        alive_x[i] = (x[i] > 0.0f) ? 1u : 0u;
                        if (alive_x[i]) {
                            zx[i] = logf(x[i]);
                            if (zx[i] > zmx) zmx = zx[i];
                        } else {
                            zx[i] = -INFINITY;
                        }
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        if (alive_x[i]) zx[i] -= zmx;
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        k1x[i] = neon_dot_f32(ag + i * m, x, m);
                        zt[i] = alive_x[i] ? (zx[i] + 0.5f * dt * k1x[i]) : -INFINITY;
                    }
                    if (!softmax_masked_f32(zt, alive_x, xt, m)) {
                        bad_nf = 1;
                        break;
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        k2x[i] = neon_dot_f32(ag + i * m, xt, m);
                        zt[i] = alive_x[i] ? (zx[i] + 0.5f * dt * k2x[i]) : -INFINITY;
                    }
                    if (!softmax_masked_f32(zt, alive_x, xt, m)) {
                        bad_nf = 1;
                        break;
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        k3x[i] = neon_dot_f32(ag + i * m, xt, m);
                        zt[i] = alive_x[i] ? (zx[i] + dt * k3x[i]) : -INFINITY;
                    }
                    if (!softmax_masked_f32(zt, alive_x, xt, m)) {
                        bad_nf = 1;
                        break;
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        k4x[i] = neon_dot_f32(ag + i * m, xt, m);
                        if (alive_x[i]) {
                            zx[i] += (dt / 6.0f) * (k1x[i] + 2.0f * k2x[i] +
                                                    2.0f * k3x[i] + k4x[i]);
                        }
                    }
                    if (!softmax_masked_f32(zx, alive_x, x, m)) {
                        bad_nf = 1;
                        break;
                    }
                    if (has_q1) {
                        if (!apply_matrix_mutation(x, q1t, m, h_mut)) {
                            bad_nf = 1;
                            break;
                        }
                    } else {
                        apply_uniform_mutation(x, m, mut_rate, h_mut);
                    }
                }
            }
        } else {
            // Asymmetric two-population replicator-mutator dynamics.
            for (uint32_t st = 0u; st < n_steps; st++) {
                if (has_mut1) {
                    if (has_q1) {
                        if (!apply_matrix_mutation(x, q1t, m, h_mut)) {
                            bad_nf = 1;
                            break;
                        }
                    } else {
                        apply_uniform_mutation(x, m, mut_rate, h_mut);
                    }
                }
                if (has_mut2) {
                    if (has_q2) {
                        if (!apply_matrix_mutation(y, q2t, n, h_mut)) {
                            bad_nf = 1;
                            break;
                        }
                    } else {
                        apply_uniform_mutation(y, n, mut_rate, h_mut);
                    }
                }
                float zmx = -INFINITY, zmy = -INFINITY;
                for (uint32_t i = 0u; i < m; i++) {
                    alive_x[i] = (x[i] > 0.0f) ? 1u : 0u;
                    if (alive_x[i]) {
                        zx[i] = logf(x[i]);
                        if (zx[i] > zmx) zmx = zx[i];
                    } else {
                        zx[i] = -INFINITY;
                    }
                }
                for (uint32_t i = 0u; i < m; i++) {
                    if (alive_x[i]) zx[i] -= zmx;
                }
                for (uint32_t c = 0u; c < n; c++) {
                    alive_y[c] = (y[c] > 0.0f) ? 1u : 0u;
                    if (alive_y[c]) {
                        zy[c] = logf(y[c]);
                        if (zy[c] > zmy) zmy = zy[c];
                    } else {
                        zy[c] = -INFINITY;
                    }
                }
                for (uint32_t c = 0u; c < n; c++) {
                    if (alive_y[c]) zy[c] -= zmy;
                }

                for (uint32_t i = 0u; i < m; i++) {
                    k1x[i] = neon_dot_f32(ag + i * n, y, n);
                    zt[i] = alive_x[i] ? (zx[i] + 0.5f * dt * k1x[i]) : -INFINITY;
                }
                for (uint32_t c = 0u; c < n; c++) {
                    k1y[c] = neon_dot_f32(bt + c * m, x, m);
                    zty[c] = alive_y[c] ? (zy[c] + 0.5f * dt * k1y[c]) : -INFINITY;
                }
                if (!softmax_masked_f32(zt, alive_x, xt, m) ||
                    !softmax_masked_f32(zty, alive_y, yt, n)) {
                    bad_nf = 1;
                    break;
                }
                for (uint32_t i = 0u; i < m; i++) {
                    k2x[i] = neon_dot_f32(ag + i * n, yt, n);
                    zt[i] = alive_x[i] ? (zx[i] + 0.5f * dt * k2x[i]) : -INFINITY;
                }
                for (uint32_t c = 0u; c < n; c++) {
                    k2y[c] = neon_dot_f32(bt + c * m, xt, m);
                    zty[c] = alive_y[c] ? (zy[c] + 0.5f * dt * k2y[c]) : -INFINITY;
                }
                if (!softmax_masked_f32(zt, alive_x, xt, m) ||
                    !softmax_masked_f32(zty, alive_y, yt, n)) {
                    bad_nf = 1;
                    break;
                }
                for (uint32_t i = 0u; i < m; i++) {
                    k3x[i] = neon_dot_f32(ag + i * n, yt, n);
                    zt[i] = alive_x[i] ? (zx[i] + dt * k3x[i]) : -INFINITY;
                }
                for (uint32_t c = 0u; c < n; c++) {
                    k3y[c] = neon_dot_f32(bt + c * m, xt, m);
                    zty[c] = alive_y[c] ? (zy[c] + dt * k3y[c]) : -INFINITY;
                }
                if (!softmax_masked_f32(zt, alive_x, xt, m) ||
                    !softmax_masked_f32(zty, alive_y, yt, n)) {
                    bad_nf = 1;
                    break;
                }
                for (uint32_t i = 0u; i < m; i++) {
                    k4x[i] = neon_dot_f32(ag + i * n, yt, n);
                    if (alive_x[i]) {
                        zx[i] += (dt / 6.0f) * (k1x[i] + 2.0f * k2x[i] +
                                                2.0f * k3x[i] + k4x[i]);
                    }
                }
                for (uint32_t c = 0u; c < n; c++) {
                    k4y[c] = neon_dot_f32(bt + c * m, xt, m);
                    if (alive_y[c]) {
                        zy[c] += (dt / 6.0f) * (k1y[c] + 2.0f * k2y[c] +
                                                2.0f * k3y[c] + k4y[c]);
                    }
                }
                if (!softmax_masked_f32(zx, alive_x, x, m) ||
                    !softmax_masked_f32(zy, alive_y, y, n)) {
                    bad_nf = 1;
                    break;
                }
                if (has_mut1) {
                    if (has_q1) {
                        if (!apply_matrix_mutation(x, q1t, m, h_mut)) {
                            bad_nf = 1;
                            break;
                        }
                    } else {
                        apply_uniform_mutation(x, m, mut_rate, h_mut);
                    }
                }
                if (has_mut2) {
                    if (has_q2) {
                        if (!apply_matrix_mutation(y, q2t, n, h_mut)) {
                            bad_nf = 1;
                            break;
                        }
                    } else {
                        apply_uniform_mutation(y, n, mut_rate, h_mut);
                    }
                }
            }
        }
        if (bad_nf) {
            l_flags |= GAME_ST_NONFINITE;
            continue;
        }

        // Terminal fitness & stability diagnostics.
        float mean_fit = 0.0f, max_fit = -INFINITY, ent = 0.0f, spd = 0.0f;
        const float *opp = asym ? y : x;
        for (uint32_t i = 0u; i < m; i++) {
            k1x[i] = neon_dot_f32(ag + i * n, opp, n);
            if (!isfinite(k1x[i])) bad_nf = 1;
            mean_fit += x[i] * k1x[i];
            if (k1x[i] > max_fit) max_fit = k1x[i];
            if (x[i] > 0.0f) ent -= x[i] * logf(x[i]);
        }
        for (uint32_t i = 0u; i < m; i++) {
            float dx = x[i] * (k1x[i] - mean_fit);
            if (has_q1) {
                dx += neon_dot_f32(q1t + i * m, x, m) - x[i];
            } else if (mut_rate > 0.0f) {
                dx += mut_rate * (1.0f / (float)m - x[i]);
            }
            spd += fabsf(dx);
        }
        float inv_adv = max_fit - mean_fit;
        if (bad_nf || !isfinite(max_fit) || !isfinite(mean_fit) ||
            !isfinite(inv_adv) || !isfinite(ent) || !isfinite(spd)) {
            l_flags |= GAME_ST_NONFINITE;
            continue;
        }

        float *xo = j->x_out + (size_t)g * m;
        for (uint32_t i = 0u; i < m; i++) {
            xo[i] = x[i];
            ssq_add(&l_sc, &l_ss, (double)x[i]);
            if (fabs((double)x[i]) > l_pk) l_pk = fabs((double)x[i]);
        }
        if (asym && j->y_out != NULL) {
            float *yo = j->y_out + (size_t)g * n;
            for (uint32_t c = 0u; c < n; c++) {
                yo[c] = y[c];
                ssq_add(&l_sc, &l_ss, (double)y[c]);
                if (fabs((double)y[c]) > l_pk) l_pk = fabs((double)y[c]);
            }
        }
        if (j->diag_out != NULL) {
            float *dg = j->diag_out + (size_t)g * BM_GAME_DIAG_STRIDE;
            dg[0] = mean_fit;
            dg[1] = inv_adv;
            dg[2] = ent;
            dg[3] = spd;
        }
        l_tot += (double)mean_fit;
        if ((double)spd > l_aux) l_aux = (double)spd;
    }

    if (l_flags != 0u) {
        atomic_fetch_or_explicit(&j->st_flags, l_flags, memory_order_relaxed);
    }
    j->part_tot[tid] = l_tot;
    j->part_aux[tid] = l_aux;
    j->part_sc[tid] = l_sc;
    j->part_ss[tid] = l_ss;
    j->part_pk[tid] = l_pk;
}

GAME_HIDDEN bm_status bm_game_cpu_replicator_range(
    const float *a_in, const float *x0_in, const float *b_in,
    const float *y0_in, const float *q1_in, const float *q2_in, float *x_out,
    float *y_out, float *diag_out, const bm_game_replicator_params *params,
    uint32_t g0, uint32_t g1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    if (g1 <= g0) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }
    uint32_t cnt = g1 - g0;
    uint32_t nt = resolve_threads(params->threads, cnt, 4u);
    rep_job job;
    memset(&job, 0, sizeof job);
    job.a_in = a_in;
    job.x0_in = x0_in;
    job.b_in = b_in;
    job.y0_in = y0_in;
    job.q1_in = q1_in;
    job.q2_in = q2_in;
    job.x_out = x_out;
    job.y_out = y_out;
    job.diag_out = diag_out;
    job.p = params;
    job.g0 = g0;
    job.g1 = g1;
    job.n_threads = nt;
    atomic_init(&job.st_flags, 0u);
    if (nt <= 1u) {
        rep_worker(&job, 0u);
    } else {
        bm_sme_pool_run(rep_worker, &job, nt);
    }
    uint32_t fl = atomic_load_explicit(&job.st_flags, memory_order_relaxed);
    bm_status st = flags_to_status(fl);
    if (st != BM_OK) return st;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        tot += job.part_tot[t];
        if (job.part_aux[t] > aux) aux = job.part_aux[t];
        ssq_merge(&sc, &ss, job.part_sc[t], job.part_ss[t]);
        if (job.part_pk[t] > pk) pk = job.part_pk[t];
    }
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_game_replicator_f32(
    const float *a_in, const float *x0_in, const float *b_in,
    const float *y0_in, const float *q1_in, const float *q2_in, float *x_out,
    float *y_out, float *diag_out, const bm_game_replicator_params *params,
    bm_game_info *info)
{
    bm_status st = bm_game_replicator_params_check(params);
    if (st != BM_OK) return st;
    const int asym = (params->rep_mode == BM_GAME_REP_ASYMMETRIC);
    if (a_in == NULL || x0_in == NULL || x_out == NULL) return BM_ERR_ARG;
    if (asym && (b_in == NULL || y0_in == NULL || y_out == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t ng = params->n_games, m = params->m, n = params->n;
    game_ptr_range ins[6] = {
        {a_in, ng * m * n * 4u},
        {x0_in, ng * m * 4u},
        {asym ? b_in : NULL, asym ? ng * m * n * 4u : 0u},
        {asym ? y0_in : NULL, asym ? ng * n * 4u : 0u},
        {q1_in, q1_in ? ng * m * m * 4u : 0u},
        {asym ? q2_in : NULL, (asym && q2_in) ? ng * n * n * 4u : 0u},
    };
    game_ptr_range outs[3] = {
        {x_out, ng * m * 4u},
        {asym ? y_out : NULL, asym ? ng * n * 4u : 0u},
        {diag_out, diag_out ? ng * BM_GAME_DIAG_STRIDE * 4u : 0u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 6u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_game_cpu_replicator_range(a_in, x0_in, b_in, y0_in, q1_in, q2_in,
                                      x_out, y_out, diag_out, params, 0u,
                                      params->n_games, &tot, &aux, &sc, &ss,
                                      &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_games;
        info->iters_used = params->n_steps;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, ng * (asym ? (m + n) : m));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 6: Batched Exact Hypercube & Antithetic Philox4x32-10 MC Shapley
// ===========================================================================

typedef struct shap_job {
    const float *data_in;
    const float *aux_in;
    float *phi_out;
    float *banzhaf_out;
    float *diag_out;
    const bm_game_shapley_params *p;
    uint32_t g0, g1;
    uint32_t n_threads;
    _Atomic uint32_t st_flags;
    double part_tot[BM_GAME_MAX_THREADS];
    double part_aux[BM_GAME_MAX_THREADS];
    double part_sc[BM_GAME_MAX_THREADS];
    double part_ss[BM_GAME_MAX_THREADS];
    double part_pk[BM_GAME_MAX_THREADS];
} shap_job;

static const uint8_t k_pop4[16] = {
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
};

static void shap_eval_perm_mc(const float *w, uint32_t n, uint32_t mode,
                              float quota, float syn, const uint16_t *perm,
                              float *mf, float *mr)
{
    if (mode == BM_GAME_SHAPLEY_MC_AIRPORT) {
        float cm = 0.0f;
        for (uint32_t t = 0u; t < n; t++) {
            uint32_t idx = perm[t];
            float wi = w[idx];
            float nm = wi > cm ? wi : cm;
            mf[idx] = nm - cm;
            cm = nm;
        }
        cm = 0.0f;
        for (int t = (int)n - 1; t >= 0; t--) {
            uint32_t idx = perm[t];
            float wi = w[idx];
            float nm = wi > cm ? wi : cm;
            mr[idx] = nm - cm;
            cm = nm;
        }
    } else if (mode == BM_GAME_SHAPLEY_MC_VOTING) {
        float cs = 0.0f;
        for (uint32_t t = 0u; t < n; t++) {
            uint32_t idx = perm[t];
            float ns = cs + w[idx];
            mf[idx] = (cs < quota && ns >= quota) ? 1.0f : 0.0f;
            cs = ns;
        }
        cs = 0.0f;
        for (int t = (int)n - 1; t >= 0; t--) {
            uint32_t idx = perm[t];
            float ns = cs + w[idx];
            mr[idx] = (cs < quota && ns >= quota) ? 1.0f : 0.0f;
            cs = ns;
        }
    } else {
        float cs = 0.0f;
        for (uint32_t t = 0u; t < n; t++) {
            uint32_t idx = perm[t];
            float wi = w[idx];
            mf[idx] = fmaf(syn * wi, cs, wi);
            cs += wi;
        }
        cs = 0.0f;
        for (int t = (int)n - 1; t >= 0; t--) {
            uint32_t idx = perm[t];
            float wi = w[idx];
            mr[idx] = fmaf(syn * wi, cs, wi);
            cs += wi;
        }
    }
}

static void shap_eval_banzhaf_mc_pair(const float *w, uint32_t n, uint32_t mode,
                                      float quota, float syn,
                                      const uint8_t *bits, float *bf, float *br)
{
    if (mode == BM_GAME_SHAPLEY_MC_AIRPORT) {
        float m1f = 0.0f, m2f = 0.0f, m1r = 0.0f, m2r = 0.0f;
        uint32_t i1f = UINT32_MAX, i1r = UINT32_MAX;
        for (uint32_t i = 0u; i < n; i++) {
            float wi = w[i];
            if (bits[i]) {
                if (wi >= m1f) {
                    m2f = m1f;
                    m1f = wi;
                    i1f = i;
                } else if (wi > m2f) {
                    m2f = wi;
                }
            } else {
                if (wi >= m1r) {
                    m2r = m1r;
                    m1r = wi;
                    i1r = i;
                } else if (wi > m2r) {
                    m2r = wi;
                }
            }
        }
        for (uint32_t i = 0u; i < n; i++) {
            float base_f = (i == i1f) ? m2f : m1f;
            float base_r = (i == i1r) ? m2r : m1r;
            bf[i] = w[i] > base_f ? (w[i] - base_f) : 0.0f;
            br[i] = w[i] > base_r ? (w[i] - base_r) : 0.0f;
        }
    } else if (mode == BM_GAME_SHAPLEY_MC_VOTING) {
        float sf = 0.0f, sr = 0.0f;
        for (uint32_t i = 0u; i < n; i++) {
            if (bits[i]) sf += w[i];
            else sr += w[i];
        }
        for (uint32_t i = 0u; i < n; i++) {
            float wf = bits[i] ? (sf - w[i]) : sf;
            float wr = bits[i] ? sr : (sr - w[i]);
            bf[i] = (wf < quota && (wf + w[i]) >= quota) ? 1.0f : 0.0f;
            br[i] = (wr < quota && (wr + w[i]) >= quota) ? 1.0f : 0.0f;
        }
    } else {
        float sf = 0.0f, sr = 0.0f;
        for (uint32_t i = 0u; i < n; i++) {
            if (bits[i]) sf += w[i];
            else sr += w[i];
        }
        for (uint32_t i = 0u; i < n; i++) {
            float wf = bits[i] ? (sf - w[i]) : sf;
            float wr = bits[i] ? sr : (sr - w[i]);
            bf[i] = fmaf(syn * w[i], wf, w[i]);
            br[i] = fmaf(syn * w[i], wr, w[i]);
        }
    }
}

static void __attribute__((noinline)) shap_worker(void *arg, uint32_t tid)
{
    shap_job *j = (shap_job *)arg;
    const bm_game_shapley_params *p = j->p;
    const uint32_t np = p->n_players;
    const uint32_t mode = p->coop_mode;
    const uint32_t total = j->g1 - j->g0;
    const uint32_t start =
        j->g0 + (uint32_t)(((uint64_t)total * tid) / j->n_threads);
    const uint32_t end =
        j->g0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / j->n_threads);

    uint32_t l_flags = 0u;
    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;

    if (mode == BM_GAME_SHAPLEY_EXACT) {
        const uint32_t n_coal = 1u << np;
        const double inv_bz = 1.0 / (double)(1u << (np - 1u));
        double w_sh[BM_GAME_SHAP_MAX_EXACT_PLAYERS + 1u];
        double cp[BM_GAME_SHAP_MAX_EXACT_PLAYERS + 1u];
        double cm[BM_GAME_SHAP_MAX_EXACT_PLAYERS + 1u];
        w_sh[0] = 1.0 / (double)np;
        for (uint32_t k = 1u; k < np; k++) {
            w_sh[k] = w_sh[k - 1u] * (double)k / (double)(np - k);
        }
        for (uint32_t k = 0u; k <= np; k++) {
            cp[k] = (k >= 1u) ? w_sh[k - 1u] : 0.0;
            cm[k] = (k < np) ? w_sh[k] : 0.0;
        }

        for (uint32_t g = start; g < end; g++) {
            const float *vg = j->data_in + (size_t)g * n_coal;
            double phi[BM_GAME_SHAP_MAX_EXACT_PLAYERS];
            double bz[BM_GAME_SHAP_MAX_EXACT_PLAYERS];
            for (uint32_t i = 0u; i < np; i++) {
                phi[i] = 0.0;
                bz[i] = 0.0;
            }
            int bad_nf = 0;

            if (np < 4u) {
                for (uint32_t s = 0u; s < n_coal; s++) {
                    if (!isfinite(vg[s])) bad_nf = 1;
                }
                if (bad_nf) {
                    l_flags |= GAME_ST_NONFINITE;
                    continue;
                }
                for (uint32_t i = 0u; i < np; i++) {
                    uint32_t bit = 1u << i;
                    double ps = 0.0, bs = 0.0;
                    for (uint32_t s = 0u; s < n_coal; s++) {
                        if ((s & bit) != 0u) continue;
                        uint32_t k = (uint32_t)__builtin_popcount(s);
                        double d = (double)vg[s | bit] - (double)vg[s];
                        ps += w_sh[k] * d;
                        bs += d;
                    }
                    phi[i] = ps;
                    bz[i] = bs * inv_bz;
                }
            } else {
                // 4-bit block-sliced NEON coalesced streaming sweep (1x DRAM read).
                float v0_raw = vg[0];
                if (!isfinite(v0_raw)) {
                    l_flags |= GAME_ST_NONFINITE;
                    continue;
                }
                float v0_use = fabsf(v0_raw) <= 1.0e30f ? v0_raw : 0.0f;
                float32x4_t vv0 = vdupq_n_f32(v0_use);
                const uint32_t n_hi = n_coal >> 4;
                for (uint32_t hi = 0u; hi < n_hi; hi++) {
                    const float *blk = vg + (hi << 4);
                    float32x4_t r0 = vld1q_f32(blk + 0u);
                    float32x4_t r1 = vld1q_f32(blk + 4u);
                    float32x4_t r2 = vld1q_f32(blk + 8u);
                    float32x4_t r3 = vld1q_f32(blk + 12u);
                    if (!neon_all_finite(r0) || !neon_all_finite(r1) ||
                        !neon_all_finite(r2) || !neon_all_finite(r3)) {
                        bad_nf = 1;
                        break;
                    }
                    float b[16];
                    vst1q_f32(b + 0u, vsubq_f32(r0, vv0));
                    vst1q_f32(b + 4u, vsubq_f32(r1, vv0));
                    vst1q_f32(b + 8u, vsubq_f32(r2, vv0));
                    vst1q_f32(b + 12u, vsubq_f32(r3, vv0));

                    uint32_t pop_hi = (uint32_t)__builtin_popcount(hi);
                    // Exact pairwise updates for low players 0..3.
                    double p0 = 0.0, b0 = 0.0, p1 = 0.0, b1 = 0.0;
                    double p2 = 0.0, b2 = 0.0, p3 = 0.0, b3 = 0.0;
                    for (uint32_t lo = 0u; lo < 16u; lo += 2u) {
                        double d = (double)b[lo + 1u] - (double)b[lo];
                        p0 += w_sh[pop_hi + k_pop4[lo]] * d;
                        b0 += d;
                    }
                    for (uint32_t lo = 0u; lo < 16u; lo++) {
                        if ((lo & 2u) == 0u) {
                            double d = (double)b[lo | 2u] - (double)b[lo];
                            p1 += w_sh[pop_hi + k_pop4[lo]] * d;
                            b1 += d;
                        }
                        if ((lo & 4u) == 0u) {
                            double d = (double)b[lo | 4u] - (double)b[lo];
                            p2 += w_sh[pop_hi + k_pop4[lo]] * d;
                            b2 += d;
                        }
                        if ((lo & 8u) == 0u) {
                            double d = (double)b[lo | 8u] - (double)b[lo];
                            p3 += w_sh[pop_hi + k_pop4[lo]] * d;
                            b3 += d;
                        }
                    }
                    phi[0] += p0; bz[0] += b0;
                    phi[1] += p1; bz[1] += b1;
                    phi[2] += p2; bz[2] += b2;
                    phi[3] += p3; bz[3] += b3;

                    // Block-reduced sums for high players 4..np-1.
                    if (np > 4u) {
                        double sp = 0.0, sm = 0.0, sb = 0.0;
                        for (uint32_t lo = 0u; lo < 16u; lo++) {
                            uint32_t k = pop_hi + k_pop4[lo];
                            double v = (double)b[lo];
                            sp += cp[k] * v;
                            sm += cm[k] * v;
                            sb += v;
                        }
                        for (uint32_t i = 4u; i < np; i++) {
                            if ((hi >> (i - 4u)) & 1u) {
                                phi[i] += sp;
                                bz[i] += sb;
                            } else {
                                phi[i] -= sm;
                                bz[i] -= sb;
                            }
                        }
                    }
                }
                if (bad_nf) {
                    l_flags |= GAME_ST_NONFINITE;
                    continue;
                }
                for (uint32_t i = 0u; i < np; i++) bz[i] *= inv_bz;
            }

            double grand_v = (double)vg[n_coal - 1u] - (double)vg[0];
            double phi_sum = 0.0, bz_sum = 0.0;
            for (uint32_t i = 0u; i < np; i++) {
                float pf = (float)phi[i], bf = (float)bz[i];
                if (!isfinite(pf) || !isfinite(bf)) {
                    bad_nf = 1;
                    break;
                }
                phi_sum += (double)pf;
                bz_sum += (double)bf;
            }
            double eff_err = fabs(phi_sum - grand_v);
            float gv_f = (float)grand_v, ps_f = (float)phi_sum,
                  ee_f = (float)eff_err, bs_f = (float)bz_sum;
            if (bad_nf || !isfinite(gv_f) || !isfinite(ps_f) ||
                !isfinite(ee_f) || !isfinite(bs_f)) {
                l_flags |= GAME_ST_NONFINITE;
                continue;
            }
            float *po = j->phi_out + (size_t)g * np;
            float *bo = j->banzhaf_out ? (j->banzhaf_out + (size_t)g * np) : NULL;
            for (uint32_t i = 0u; i < np; i++) {
                float pf = (float)phi[i], bf = (float)bz[i];
                po[i] = pf;
                if (bo != NULL) bo[i] = bf;
                ssq_add(&l_sc, &l_ss, (double)pf);
                if (fabs((double)pf) > l_pk) l_pk = fabs((double)pf);
            }
            if (j->diag_out != NULL) {
                float *dg = j->diag_out + (size_t)g * BM_GAME_DIAG_STRIDE;
                dg[0] = gv_f;
                dg[1] = ps_f;
                dg[2] = ee_f;
                dg[3] = bs_f;
            }
            l_tot += phi_sum;
            if (eff_err > l_aux) l_aux = eff_err;
        }
    } else {
        // Antithetic Philox4x32-10 Monte-Carlo Shapley (and optional Banzhaf).
        const uint32_t nsamp = p->n_samples;
        const uint32_t n_chunks = (nsamp + GAME_MC_CHUNK - 1u) / GAME_MC_CHUNK;
        const uint32_t k0 = (uint32_t)p->seed;
        const uint32_t k1 = (uint32_t)(p->seed >> 32);
        const float syn = p->synergy_scale;

        uint16_t perm[BM_GAME_SHAP_MAX_MC_PLAYERS];
        uint8_t bits[BM_GAME_SHAP_MAX_MC_PLAYERS];
        float mf[BM_GAME_SHAP_MAX_MC_PLAYERS], mr[BM_GAME_SHAP_MAX_MC_PLAYERS];
        float ch_phi[BM_GAME_SHAP_MAX_MC_PLAYERS],
            tot_phi[BM_GAME_SHAP_MAX_MC_PLAYERS];
        float ch_bz[BM_GAME_SHAP_MAX_MC_PLAYERS],
            tot_bz[BM_GAME_SHAP_MAX_MC_PLAYERS];

        for (uint32_t g = start; g < end; g++) {
            const float *wg = j->data_in + (size_t)g * np;
            uint32_t gf = 0u;
            for (uint32_t i = 0u; i < np; i++) {
                float v = wg[i];
                if (!isfinite(v)) gf |= GAME_ST_NONFINITE;
                else if (mode != BM_GAME_SHAPLEY_MC_SYNERGY && v < 0.0f) {
                    gf |= GAME_ST_RANGE;
                }
            }
            float q_val = p->quota;
            if (mode == BM_GAME_SHAPLEY_MC_VOTING && j->aux_in != NULL) {
                q_val = j->aux_in[g];
                if (!isfinite(q_val)) gf |= GAME_ST_NONFINITE;
                else if (!f32_pos_ok(q_val)) gf |= GAME_ST_RANGE;
            }
            if (gf != 0u) {
                l_flags |= gf;
                continue;
            }

            for (uint32_t i = 0u; i < np; i++) {
                tot_phi[i] = 0.0f;
                tot_bz[i] = 0.0f;
            }
            for (uint32_t ch = 0u; ch < n_chunks; ch++) {
                uint32_t s0 = ch * GAME_MC_CHUNK;
                uint32_t s1 = s0 + GAME_MC_CHUNK;
                if (s1 > nsamp) s1 = nsamp;
                for (uint32_t i = 0u; i < np; i++) {
                    ch_phi[i] = 0.0f;
                    ch_bz[i] = 0.0f;
                }
                for (uint32_t s = s0; s < s1; s++) {
                    for (uint32_t i = 0u; i < np; i++) perm[i] = (uint16_t)i;
                    uint32_t draw = 0u, r4[4] = {0u, 0u, 0u, 0u};
                    for (uint32_t kk = np; kk > 1u; kk--) {
                        uint32_t k = kk - 1u;
                        if ((draw & 3u) == 0u) {
                            philox4x32_10(g, s, draw >> 2, 0u, k0, k1, r4);
                        }
                        uint32_t r = r4[draw & 3u];
                        draw++;
                        uint32_t sw = (uint32_t)(((uint64_t)r * (uint64_t)kk) >> 32);
                        uint16_t tmp = perm[k];
                        perm[k] = perm[sw];
                        perm[sw] = tmp;
                    }
                    shap_eval_perm_mc(wg, np, mode, q_val, syn, perm, mf, mr);
                    for (uint32_t i = 0u; i < np; i++) {
                        ch_phi[i] = fmaf(0.5f, mf[i] + mr[i], ch_phi[i]);
                    }
                    if (j->banzhaf_out != NULL) {
                        uint32_t bblk = 0u;
                        for (uint32_t i = 0u; i < np; i++) {
                            if ((i & 127u) == 0u) {
                                philox4x32_10(g, s, bblk++, 1u, k0, k1, r4);
                            }
                            uint32_t w_idx = (i & 127u) >> 5;
                            bits[i] = (uint8_t)((r4[w_idx] >> (i & 31u)) & 1u);
                        }
                        shap_eval_banzhaf_mc_pair(wg, np, mode, q_val, syn, bits,
                                                  mf, mr);
                        for (uint32_t i = 0u; i < np; i++) {
                            ch_bz[i] = fmaf(0.5f, mf[i] + mr[i], ch_bz[i]);
                        }
                    }
                }
                for (uint32_t i = 0u; i < np; i++) {
                    tot_phi[i] = tot_phi[i] + ch_phi[i];
                    if (j->banzhaf_out != NULL) {
                        tot_bz[i] = tot_bz[i] + ch_bz[i];
                    }
                }
            }

            float f_ns = (float)nsamp;
            float *po = j->phi_out + (size_t)g * np;
            float *bo = j->banzhaf_out ? (j->banzhaf_out + (size_t)g * np) : NULL;
            double phi_sum = 0.0, bz_sum = 0.0;
            int bad_nf = 0;
            for (uint32_t i = 0u; i < np; i++) {
                float pf = tot_phi[i] / f_ns;
                if (!isfinite(pf)) {
                    bad_nf = 1;
                    break;
                }
                phi_sum += (double)pf;
                if (bo != NULL) {
                    float bf = tot_bz[i] / f_ns;
                    if (!isfinite(bf)) {
                        bad_nf = 1;
                        break;
                    }
                    bz_sum += (double)bf;
                }
            }
            // Grand coalition value v(N) - v(empty).
            double grand_v = 0.0;
            if (!bad_nf) {
                if (mode == BM_GAME_SHAPLEY_MC_AIRPORT) {
                    float mx = 0.0f;
                    for (uint32_t i = 0u; i < np; i++) {
                        if (wg[i] > mx) mx = wg[i];
                    }
                    grand_v = (double)mx;
                } else if (mode == BM_GAME_SHAPLEY_MC_VOTING) {
                    float s = 0.0f;
                    for (uint32_t i = 0u; i < np; i++) s += wg[i];
                    grand_v = s >= q_val ? 1.0 : 0.0;
                } else {
                    double s = 0.0, s2 = 0.0;
                    for (uint32_t i = 0u; i < np; i++) {
                        s += (double)wg[i];
                        if (syn != 0.0f) s2 += (double)wg[i] * (double)wg[i];
                    }
                    grand_v = (syn != 0.0f)
                                  ? (s + 0.5 * (double)syn * (s * s - s2))
                                  : s;
                }
            }
            double eff_err = fabs(phi_sum - grand_v);
            float gv_f = (float)grand_v, ps_f = (float)phi_sum,
                  ee_f = (float)eff_err, bs_f = (float)bz_sum;
            if (bad_nf || !isfinite(gv_f) || !isfinite(ps_f) ||
                !isfinite(ee_f) || !isfinite(bs_f)) {
                l_flags |= GAME_ST_NONFINITE;
                continue;
            }
            for (uint32_t i = 0u; i < np; i++) {
                float pf = tot_phi[i] / f_ns;
                po[i] = pf;
                ssq_add(&l_sc, &l_ss, (double)pf);
                if (fabs((double)pf) > l_pk) l_pk = fabs((double)pf);
                if (bo != NULL) bo[i] = tot_bz[i] / f_ns;
            }
            if (j->diag_out != NULL) {
                float *dg = j->diag_out + (size_t)g * BM_GAME_DIAG_STRIDE;
                dg[0] = gv_f;
                dg[1] = ps_f;
                dg[2] = ee_f;
                dg[3] = bs_f;
            }
            l_tot += phi_sum;
            if (eff_err > l_aux) l_aux = eff_err;
        }
    }

    if (l_flags != 0u) {
        atomic_fetch_or_explicit(&j->st_flags, l_flags, memory_order_relaxed);
    }
    j->part_tot[tid] = l_tot;
    j->part_aux[tid] = l_aux;
    j->part_sc[tid] = l_sc;
    j->part_ss[tid] = l_ss;
    j->part_pk[tid] = l_pk;
}

GAME_HIDDEN bm_status bm_game_cpu_shapley_range(
    const float *data_in, const float *aux_in, float *phi_out,
    float *banzhaf_out, float *diag_out, const bm_game_shapley_params *params,
    uint32_t g0, uint32_t g1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    if (g1 <= g0) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }
    uint32_t cnt = g1 - g0;
    uint32_t nt = resolve_threads(params->threads, cnt, 1u);
    shap_job job;
    memset(&job, 0, sizeof job);
    job.data_in = data_in;
    job.aux_in = aux_in;
    job.phi_out = phi_out;
    job.banzhaf_out = banzhaf_out;
    job.diag_out = diag_out;
    job.p = params;
    job.g0 = g0;
    job.g1 = g1;
    job.n_threads = nt;
    atomic_init(&job.st_flags, 0u);
    if (nt <= 1u) {
        shap_worker(&job, 0u);
    } else {
        bm_sme_pool_run(shap_worker, &job, nt);
    }
    uint32_t fl = atomic_load_explicit(&job.st_flags, memory_order_relaxed);
    bm_status st = flags_to_status(fl);
    if (st != BM_OK) return st;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        tot += job.part_tot[t];
        if (job.part_aux[t] > aux) aux = job.part_aux[t];
        ssq_merge(&sc, &ss, job.part_sc[t], job.part_ss[t]);
        if (job.part_pk[t] > pk) pk = job.part_pk[t];
    }
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_game_shapley_f32(const float *data_in, const float *aux_in,
                                  float *phi_out, float *banzhaf_out,
                                  float *diag_out,
                                  const bm_game_shapley_params *params,
                                  bm_game_info *info)
{
    bm_status st = bm_game_shapley_params_check(params);
    if (st != BM_OK) return st;
    if (data_in == NULL || phi_out == NULL) return BM_ERR_ARG;

    const size_t ng = params->n_games, np = params->n_players;
    const size_t in_stride = (params->coop_mode == BM_GAME_SHAPLEY_EXACT)
                                 ? ((size_t)1u << np)
                                 : np;
    const int use_aux =
        (params->coop_mode == BM_GAME_SHAPLEY_MC_VOTING && aux_in != NULL);
    game_ptr_range ins[2] = {
        {data_in, ng * in_stride * 4u},
        {use_aux ? aux_in : NULL, use_aux ? ng * 4u : 0u},
    };
    game_ptr_range outs[3] = {
        {phi_out, ng * np * 4u},
        {banzhaf_out, banzhaf_out ? ng * np * 4u : 0u},
        {diag_out, diag_out ? ng * BM_GAME_DIAG_STRIDE * 4u : 0u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_game_cpu_shapley_range(data_in, aux_in, phi_out, banzhaf_out,
                                   diag_out, params, 0u, params->n_games, &tot,
                                   &aux, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_games;
        info->iters_used = (params->coop_mode == BM_GAME_SHAPLEY_EXACT)
                               ? (1u << params->n_players)
                               : params->n_samples;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, ng * np);
        info->output_peak = pk;
    }
    return BM_OK;
}
