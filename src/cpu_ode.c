// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/ode.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON batched ODE, stiff Rosenbrock4/SDIRK34,
// O(1)-memory continuous adjoint Neural-ODE, and zero-materialization
// antithetic Milstein/Euler-Maruyama SDE engine. Emits zero SVE/SME
// instructions.

#define ODE_CPU_SCRATCH_SLOTS 4u
#define ODE_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)

#define ODE_MAX_STATE_VAL 1.0e12f
#define ODE_MAX_PARAM_VAL 1.0e9f
#define ODE_MIN_PIVOT 1.0e-12f
#define ODE_MIN_RTOL 1.0e-7f
#define ODE_MAX_RTOL 1.0e-1f
#define ODE_MIN_ATOL 1.0e-12f
#define ODE_MAX_ATOL 1.0e3f
#define ODE_MIN_H 1.0e-10f
#define ODE_MAX_SPAN 1.0e7f
#define ODE_MAX_H_RATIO 1.0e14
#define ODE_MIN_R2 1.0e-18f

// ---------------------------------------------------------------------------
// Performance-Core Detection & Bounded Global CPU Scratch Pool (<= 32 MiB)
// ---------------------------------------------------------------------------

static pthread_once_t g_ode_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_ode_pcores = 1u;

static void detect_ode_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_ODE_MAX_THREADS) cores = BM_ODE_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_ode_pcores = cores;
}

static uint32_t ode_pcores(void)
{
    pthread_once(&g_ode_pcores_once, detect_ode_pcores);
    return g_ode_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? ode_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

typedef struct ode_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} ode_scratch_slot;

static pthread_mutex_t g_ode_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static ode_scratch_slot g_ode_scratch[ODE_CPU_SCRATCH_SLOTS];
static size_t g_ode_scratch_total = 0u;

static void *ode_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= ODE_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_ode_scratch_lock);
        for (uint32_t i = 0u; i < ODE_CPU_SCRATCH_SLOTS; i++) {
            if (!g_ode_scratch[i].in_use && g_ode_scratch[i].cap >= bytes) {
                g_ode_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_ode_scratch[i].ptr;
                pthread_mutex_unlock(&g_ode_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < ODE_CPU_SCRATCH_SLOTS; i++) {
            if (!g_ode_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_ode_scratch[i].cap;
                if (g_ode_scratch_total - cur_cap + new_cap <=
                    ODE_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_ode_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_ode_scratch_lock);
                        return NULL;
                    }
                    g_ode_scratch_total =
                        g_ode_scratch_total - cur_cap + new_cap;
                    g_ode_scratch[i].ptr = np;
                    g_ode_scratch[i].cap = new_cap;
                    g_ode_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_ode_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_ode_scratch_lock);
    }
    return malloc(bytes);
}

static void ode_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_ode_scratch_lock);
        g_ode_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_ode_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_ode_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_ode_scratch_lock);
    for (uint32_t i = 0u; i < ODE_CPU_SCRATCH_SLOTS; i++) {
        free(g_ode_scratch[i].ptr);
        g_ode_scratch[i].ptr = NULL;
        g_ode_scratch[i].cap = 0u;
        g_ode_scratch[i].in_use = 0;
    }
    g_ode_scratch_total = 0u;
    pthread_mutex_unlock(&g_ode_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Aliasing & Pure Validators
// ---------------------------------------------------------------------------

static inline int mul_ov_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int ptrs_overlap(const void *a, size_t a_bytes, const void *b,
                               size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) return 0;
    const uintptr_t ua = (uintptr_t)a;
    const uintptr_t ub = (uintptr_t)b;
    const uintptr_t ea =
        (ua <= UINTPTR_MAX - a_bytes) ? (ua + a_bytes) : UINTPTR_MAX;
    const uintptr_t eb =
        (ub <= UINTPTR_MAX - b_bytes) ? (ub + b_bytes) : UINTPTR_MAX;
    return ua < eb && ub < ea;
}

static inline int ptrs_partial_overlap(const void *a, const void *b,
                                       size_t bytes)
{
    if (a == NULL || b == NULL || bytes == 0u || a == b) return 0;
    return ptrs_overlap(a, bytes, b, bytes);
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline void atomic_record_err(int *err_slot, bm_status st)
{
    if (st == BM_OK) return;
    int cur = __atomic_load_n(err_slot, __ATOMIC_RELAXED);
    for (;;) {
        bm_status next = merge_err((bm_status)cur, st);
        if ((int)next == cur) return;
        if (__atomic_compare_exchange_n(err_slot, &cur, (int)next, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            return;
        }
    }
}

size_t bm_ode_mlp_weight_count(uint32_t dim, uint32_t hidden_dim)
{
    if (dim == 0u || hidden_dim == 0u) return 0u;
    size_t d = (size_t)dim;
    size_t h = (size_t)hidden_dim;
    size_t hd = 0u, two_hd = 0u;
    if (mul_ov_sz(h, d, &hd) || mul_ov_sz(2u, hd, &two_hd)) return 0u;
    size_t extra = 2u * h + d;
    if (two_hd > SIZE_MAX - extra) return 0u;
    return two_hd + extra;
}

static bm_status check_adaptive_bounds(float t0, float t1, float h_init,
                                       float h_min, float h_max, float rtol,
                                       float atol, uint32_t max_steps,
                                       uint32_t threads)
{
    if (!isfinite(t0) || !isfinite(t1) || !isfinite(h_init) ||
        !isfinite(h_min) || !isfinite(h_max) || !isfinite(rtol) ||
        !isfinite(atol)) {
        return BM_ERR_NONFINITE;
    }
    if (max_steps == 0u || max_steps > BM_ODE_MAX_ADAPTIVE_STEPS ||
        threads > BM_ODE_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    const double span = fabs((double)t1 - (double)t0);
    if (span <= 0.0 || span > (double)ODE_MAX_SPAN || !isfinite(t1 - t0)) {
        return BM_ERR_RANGE;
    }
    if (h_min < ODE_MIN_H || h_max < h_min || h_max > ODE_MAX_SPAN) {
        return BM_ERR_RANGE;
    }
    if (h_init < 0.0f ||
        (h_init > 0.0f && (h_init < h_min || h_init > h_max))) {
        return BM_ERR_RANGE;
    }
    if (rtol < ODE_MIN_RTOL || rtol > ODE_MAX_RTOL || atol < ODE_MIN_ATOL ||
        atol > ODE_MAX_ATOL) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(1.0f / h_min) || !isfinite(1.0f / rtol) ||
        !isfinite(1.0f / atol) || !isfinite(h_max / h_min)) {
        return BM_ERR_RANGE;
    }
    if ((double)h_max / (double)h_min > ODE_MAX_H_RATIO ||
        span / (double)h_min > ODE_MAX_H_RATIO) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_ode_rk45_params_check(const bm_ode_rk45_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->batch == 0u || p->dim == 0u || p->dim > BM_ODE_RK45_MAX_DIM) {
        return BM_ERR_RANGE;
    }
    if (p->method != BM_ODE_RK45_DOPRI5 && p->method != BM_ODE_RK45_TSIT5) {
        return BM_ERR_ARG;
    }
    if ((p->flags & ~BM_ODE_FLAG_SHARED_PARAMS) != 0u) return BM_ERR_ARG;
    switch (p->system) {
    case BM_ODE_SYS_HARMONIC:
        if ((p->dim & 1u) != 0u || p->dim < 2u) return BM_ERR_RANGE;
        break;
    case BM_ODE_SYS_KEPLER:
        if (p->dim != 4u && p->dim != 6u) return BM_ERR_RANGE;
        break;
    case BM_ODE_SYS_LORENZ:
        if (p->dim != 3u) return BM_ERR_RANGE;
        break;
    case BM_ODE_SYS_FITZHUGH:
    case BM_ODE_SYS_LOTKA_VOLTERRA:
        if (p->dim != 2u) return BM_ERR_RANGE;
        break;
    case BM_ODE_SYS_MLP_FLOW:
        if (p->mlp_hidden == 0u || p->mlp_hidden > BM_ODE_RK45_MAX_DIM) {
            return BM_ERR_RANGE;
        }
        break;
    default:
        return BM_ERR_ARG;
    }
    return check_adaptive_bounds(p->t0, p->t1, p->h_init, p->h_min, p->h_max,
                                 p->rtol, p->atol, p->max_steps, p->threads);
}

bm_status bm_ode_stiff_params_check(const bm_ode_stiff_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->batch == 0u || p->dim == 0u || p->dim > BM_ODE_STIFF_MAX_DIM) {
        return BM_ERR_RANGE;
    }
    if (p->method != BM_ODE_STIFF_ROS4 && p->method != BM_ODE_STIFF_SDIRK34) {
        return BM_ERR_ARG;
    }
    if ((p->flags & ~(BM_ODE_FLAG_FD_JACOBIAN | BM_ODE_FLAG_SHARED_PARAMS)) !=
        0u) {
        return BM_ERR_ARG;
    }
    if (p->newton_iters > 16u) return BM_ERR_RANGE;
    switch (p->system) {
    case BM_ODE_STIFF_ROBERTSON:
    case BM_ODE_STIFF_OREGONATOR:
        if (p->dim != 3u) return BM_ERR_RANGE;
        break;
    case BM_ODE_STIFF_VANDERPOL:
        if (p->dim != 2u) return BM_ERR_RANGE;
        break;
    case BM_ODE_STIFF_CHAIN:
        if (p->dim < 2u || p->dim > BM_ODE_STIFF_MAX_DIM) return BM_ERR_RANGE;
        break;
    default:
        return BM_ERR_ARG;
    }
    return check_adaptive_bounds(p->t0, p->t1, p->h_init, p->h_min, p->h_max,
                                 p->rtol, p->atol, p->max_steps, p->threads);
}

bm_status bm_ode_adjoint_params_check(const bm_ode_adjoint_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->batch == 0u || p->dim == 0u || p->dim > BM_ODE_ADJOINT_MAX_DIM ||
        p->hidden_dim == 0u || p->hidden_dim > BM_ODE_ADJOINT_MAX_HIDDEN ||
        p->n_steps == 0u || p->n_steps > BM_ODE_ADJOINT_MAX_STEPS ||
        p->threads > BM_ODE_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->scheme != BM_ODE_ADJOINT_RK4 &&
        p->scheme != BM_ODE_ADJOINT_MIDPOINT) {
        return BM_ERR_ARG;
    }
    if (p->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(p->t0) || !isfinite(p->t1)) return BM_ERR_NONFINITE;
    const float span = p->t1 - p->t0;
    if (!isfinite(span) || fabsf(span) <= 0.0f || fabsf(span) > ODE_MAX_SPAN) {
        return BM_ERR_RANGE;
    }
    const float dt = span / (float)p->n_steps;
    if (!isfinite(dt) || fabsf(dt) < ODE_MIN_H || !isfinite(1.0f / dt)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_ode_sde_params_check(const bm_ode_sde_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_paths == 0u || p->dim == 0u || p->dim > BM_ODE_SDE_MAX_DIM ||
        p->n_steps == 0u || p->n_steps > BM_ODE_SDE_MAX_STEPS ||
        p->threads > BM_ODE_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->scheme != BM_ODE_SDE_EULER_MARUYAMA &&
        p->scheme != BM_ODE_SDE_MILSTEIN) {
        return BM_ERR_ARG;
    }
    if (p->system < BM_ODE_SDE_GBM || p->system > BM_ODE_SDE_FLOW_SDE) {
        return BM_ERR_ARG;
    }
    if ((p->flags & ~BM_ODE_FLAG_ANTITHETIC) != 0u) return BM_ERR_ARG;
    if ((p->flags & BM_ODE_FLAG_ANTITHETIC) != 0u && (p->n_paths & 1u) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->t0) || !isfinite(p->t1)) return BM_ERR_NONFINITE;
    const float span = p->t1 - p->t0;
    if (!isfinite(span) || span <= 0.0f || span > ODE_MAX_SPAN) {
        return BM_ERR_RANGE;
    }
    const float dt = span / (float)p->n_steps;
    if (!isfinite(dt) || dt < ODE_MIN_H || !isfinite(1.0f / dt) ||
        !isfinite(sqrtf(dt))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Baremetal Math & Philox4x32-10 + Box-Muller (Bit-Identical with Metal GPU)
// ---------------------------------------------------------------------------

static inline uint32_t f32_to_u32(float x)
{
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof u);
    return u;
}

static inline float u32_to_f32(uint32_t u)
{
    float x = 0.0f;
    memcpy(&x, &u, sizeof x);
    return x;
}

static inline float ode_exp_norm_f1(float x)
{
    float k = rintf(x * 1.4426950408889634f);
    float r = fmaf(-k, 0.693145751953125f, x);
    r = fmaf(-k, 1.428606765330187045e-6f, r);
    float r2 = r * r;
    float p23 = fmaf(0x1.5554dep-3f, r, 0x1.000000p-1f);
    float p45 = fmaf(0x1.120b66p-7f, r, 0x1.5554b8p-5f);
    float poly = fmaf(r2, fmaf(r2, fmaf(0x1.6d7580p-10f, r2, p45), p23), r);
    float s = u32_to_f32((uint32_t)((int32_t)k + 127) << 23);
    return fmaf(poly, s, s);
}

static inline float ode_exp_f1(float x)
{
    uint32_t xi = f32_to_u32(x);
    uint32_t ax = xi & 0x7fffffffu;
    if (ax < 0x42ad47aeu) return ode_exp_norm_f1(x);
    if (ax > 0x7f800000u) return x;
    if (x >= 88.72283935546875f) return INFINITY;
    if (x <= -87.3365478515625f) return 0.0f;
    float k = rintf(x * 1.4426950408889634f);
    float r = fmaf(-k, 0.693145751953125f, x);
    r = fmaf(-k, 1.428606765330187045e-6f, r);
    float r2 = r * r;
    float p23 = fmaf(0x1.5554dep-3f, r, 0x1.000000p-1f);
    float p45 = fmaf(0x1.120b66p-7f, r, 0x1.5554b8p-5f);
    float poly = fmaf(r2, fmaf(r2, fmaf(0x1.6d7580p-10f, r2, p45), p23), r);
    int32_t ki = (int32_t)k;
    int32_t k1 = ki >> 1;
    int32_t k2 = ki - k1;
    float s1 = u32_to_f32((uint32_t)(k1 + 127) << 23);
    float s2 = u32_to_f32((uint32_t)(k2 + 127) << 23);
    return fmaf(poly, s1, s1) * s2;
}

static inline float ode_log_f1(float x)
{
    uint32_t xi = f32_to_u32(x);
    uint32_t tmp = xi - 0x3f3504f3u;
    int32_t e = ((int32_t)tmp) >> 23;
    float m = u32_to_f32((tmp & 0x007fffffu) + 0x3f3504f3u);
    float r = m - 1.0f;
    float r2 = r * r;
    float r4 = r2 * r2;
    float r8 = r4 * r4;
    float p0 = fmaf(0x1.555548p-2f, r, -0x1.fffffep-2f);
    float p1 = fmaf(0x1.99a7b6p-3f, r, -0x1.0001f8p-2f);
    float p2 = fmaf(0x1.22463ep-3f, r, -0x1.548f8cp-3f);
    float p3 = fmaf(0x1.088b42p-3f, r, -0x1.0bb94cp-3f);
    float poly =
        r2 * fmaf(r8, -0x1.4a4e3cp-4f,
                  fmaf(r4, fmaf(r2, p3, p2), fmaf(r2, p1, p0)));
    float ef = (float)e;
    float lo = fmaf(ef, 1.428606765330187045e-6f, poly);
    return fmaf(ef, 0.693145751953125f, r + lo);
}

static inline float ode_pow_pos_f1(float base, float exp_p)
{
    return ode_exp_f1(exp_p * ode_log_f1(base));
}

static inline float ode_tanh_f1(float x)
{
    float ax = fabsf(x);
    if (ax > 9.0f) return x > 0.0f ? 1.0f : -1.0f;
    if (ax < 1.0e-4f) return x - (x * x * x) * (1.0f / 3.0f);
    float e2 = ode_exp_norm_f1(-2.0f * ax);
    float t = (1.0f - e2) / (1.0f + e2);
    return x < 0.0f ? -t : t;
}

static inline float32x4_t ode_exp_norm_v4(float32x4_t x)
{
    float32x4_t k = vrndnq_f32(vmulq_n_f32(x, 1.4426950408889634f));
    float32x4_t r = vfmsq_n_f32(x, k, 0.693145751953125f);
    r = vfmsq_n_f32(r, k, 1.428606765330187045e-6f);
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p23 =
        vfmaq_n_f32(vdupq_n_f32(0x1.000000p-1f), r, 0x1.5554dep-3f);
    float32x4_t p45 =
        vfmaq_n_f32(vdupq_n_f32(0x1.5554b8p-5f), r, 0x1.120b66p-7f);
    float32x4_t p456 = vfmaq_n_f32(p45, r2, 0x1.6d7580p-10f);
    float32x4_t poly = vfmaq_f32(r, r2, vfmaq_f32(p23, r2, p456));
    int32x4_t ki = vaddq_s32(vcvtq_s32_f32(k), vdupq_n_s32(127));
    float32x4_t s = vreinterpretq_f32_s32(vshlq_n_s32(ki, 23));
    return vfmaq_f32(s, poly, s);
}

static inline float32x4_t ode_log_v4(float32x4_t x)
{
    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t tmp = vsubq_u32(xi, vdupq_n_u32(0x3f3504f3u));
    int32x4_t e = vshrq_n_s32(vreinterpretq_s32_u32(tmp), 23);
    float32x4_t m = vreinterpretq_f32_u32(
        vaddq_u32(vandq_u32(tmp, vdupq_n_u32(0x007fffffu)),
                  vdupq_n_u32(0x3f3504f3u)));
    float32x4_t r = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t r4 = vmulq_f32(r2, r2);
    float32x4_t r8 = vmulq_f32(r4, r4);
    float32x4_t p0 =
        vfmaq_n_f32(vdupq_n_f32(-0x1.fffffep-2f), r, 0x1.555548p-2f);
    float32x4_t p1 =
        vfmaq_n_f32(vdupq_n_f32(-0x1.0001f8p-2f), r, 0x1.99a7b6p-3f);
    float32x4_t p2 =
        vfmaq_n_f32(vdupq_n_f32(-0x1.548f8cp-3f), r, 0x1.22463ep-3f);
    float32x4_t p3 =
        vfmaq_n_f32(vdupq_n_f32(-0x1.0bb94cp-3f), r, 0x1.088b42p-3f);
    float32x4_t p01 = vfmaq_f32(p0, r2, p1);
    float32x4_t p23 = vfmaq_f32(p2, r2, p3);
    float32x4_t p03 = vfmaq_f32(p01, r4, p23);
    float32x4_t poly =
        vmulq_f32(r2, vfmaq_n_f32(p03, r8, -0x1.4a4e3cp-4f));
    float32x4_t ef = vcvtq_f32_s32(e);
    float32x4_t lo = vfmaq_n_f32(poly, ef, 1.428606765330187045e-6f);
    return vfmaq_n_f32(vaddq_f32(r, lo), ef, 0.693145751953125f);
}

static inline float32x4_t ode_tanh_v4(float32x4_t x)
{
    float32x4_t ax = vabsq_f32(x);
    float32x4_t axc = vminq_f32(ax, vdupq_n_f32(9.0f));
    float32x4_t e2 = ode_exp_norm_v4(vmulq_n_f32(axc, -2.0f));
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t t = vdivq_f32(vsubq_f32(one, e2), vaddq_f32(one, e2));
    uint32x4_t big = vcgtq_f32(ax, vdupq_n_f32(9.0f));
    t = vbslq_f32(big, one, t);
    uint32x4_t sgn = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000u));
    return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(t), sgn));
}

static inline void ode_sincospi2_f1(float u, float *sn, float *cs)
{
    float u4 = u * 4.0f;
    float qf = rintf(u4);
    uint32_t q = (uint32_t)(int32_t)qf;
    float t = u4 - qf;
    float t2 = t * t;
    float t4 = t2 * t2;
    float s01 = fmaf(t2, -0x1.4abbcep-1f, 0x1.921fb6p+0f);
    float s23 = fmaf(t2, -0x1.32ca9ep-8f, 0x1.466bbap-4f);
    float sr = t * fmaf(t4, fmaf(t4, 0x1.4bc87ap-13f, s23), s01);
    float c01 = fmaf(t2, 0x1.03c1f0p-2f, -0x1.3bd3ccp+0f);
    float c23 = fmaf(t2, 0x1.e1ece8p-11f, -0x1.55d3c2p-6f);
    float cr = fmaf(t2, fmaf(t4, fmaf(t4, -0x1.a20280p-16f, c23), c01), 1.0f);
    int sw = (q & 1u) != 0u;
    uint32_t s_neg = (q & 2u) << 30;
    uint32_t c_neg = ((q + 1u) & 2u) << 30;
    *sn = u32_to_f32(f32_to_u32(sw ? cr : sr) ^ s_neg);
    *cs = u32_to_f32(f32_to_u32(sw ? sr : cr) ^ c_neg);
}

static inline void ode_sincospi2_v4(float32x4_t u, float32x4_t *sn,
                                    float32x4_t *cs)
{
    float32x4_t u4 = vmulq_n_f32(u, 4.0f);
    float32x4_t qf = vrndnq_f32(u4);
    uint32x4_t q = vreinterpretq_u32_s32(vcvtq_s32_f32(qf));
    float32x4_t t = vsubq_f32(u4, qf);
    float32x4_t t2 = vmulq_f32(t, t);
    float32x4_t t4 = vmulq_f32(t2, t2);
    float32x4_t s01 =
        vfmaq_n_f32(vdupq_n_f32(0x1.921fb6p+0f), t2, -0x1.4abbcep-1f);
    float32x4_t s23 =
        vfmaq_n_f32(vdupq_n_f32(0x1.466bbap-4f), t2, -0x1.32ca9ep-8f);
    float32x4_t sr = vmulq_f32(
        t, vfmaq_f32(s01, t4, vfmaq_n_f32(s23, t4, 0x1.4bc87ap-13f)));
    float32x4_t c01 =
        vfmaq_n_f32(vdupq_n_f32(-0x1.3bd3ccp+0f), t2, 0x1.03c1f0p-2f);
    float32x4_t c23 =
        vfmaq_n_f32(vdupq_n_f32(-0x1.55d3c2p-6f), t2, 0x1.e1ece8p-11f);
    float32x4_t cr = vfmaq_f32(
        vdupq_n_f32(1.0f), t2,
        vfmaq_f32(c01, t4, vfmaq_n_f32(c23, t4, -0x1.a20280p-16f)));
    uint32x4_t sw = vtstq_u32(q, vdupq_n_u32(1u));
    uint32x4_t s_neg = vshlq_n_u32(vandq_u32(q, vdupq_n_u32(2u)), 30);
    uint32x4_t c_neg =
        vshlq_n_u32(vandq_u32(vaddq_u32(q, vdupq_n_u32(1u)), vdupq_n_u32(2u)),
                    30);
    float32x4_t sp = vbslq_f32(sw, cr, sr);
    float32x4_t cp = vbslq_f32(sw, sr, cr);
    *sn = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(sp), s_neg));
    *cs = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(cp), c_neg));
}

static inline void ode_philox_normals4_f1(uint32_t c0, uint32_t c1,
                                          uint32_t tag, uint32_t k0,
                                          uint32_t k1, float out[4])
{
    uint32_t c2 = tag, c3 = 0u;
    for (int s = 0; s < 10; s++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)p1;
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)p0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    float u0 = fmaf((float)(c0 >> 9), 0x1.0p-23f, 0x1.0p-24f);
    float u1 = fmaf((float)(c1 >> 9), 0x1.0p-23f, 0x1.0p-24f);
    float u2 = fmaf((float)(c2 >> 9), 0x1.0p-23f, 0x1.0p-24f);
    float u3 = fmaf((float)(c3 >> 9), 0x1.0p-23f, 0x1.0p-24f);
    float r0 = sqrtf(-2.0f * ode_log_f1(u0));
    float r1 = sqrtf(-2.0f * ode_log_f1(u2));
    float s0, cs0, s1, cs1;
    ode_sincospi2_f1(u1, &s0, &cs0);
    ode_sincospi2_f1(u3, &s1, &cs1);
    out[0] = r0 * cs0;
    out[1] = r0 * s0;
    out[2] = r1 * cs1;
    out[3] = r1 * s1;
}

static inline void ode_philox_normals4_v4(uint32x4_t c0, uint32x4_t c1,
                                          uint32_t tag, uint32_t k0,
                                          uint32_t k1, float32x4_t out[4])
{
    uint32x4_t c2 = vdupq_n_u32(tag);
    uint32x4_t c3 = vdupq_n_u32(0u);
    const uint32x2_t m0 = vdup_n_u32(0xD2511F53u);
    const uint32x2_t m1 = vdup_n_u32(0xCD9E8D57u);
    for (int s = 0; s < 10; s++) {
        uint64x2_t p0_lo = vmull_u32(vget_low_u32(c0), m0);
        uint64x2_t p0_hi = vmull_high_u32(c0, vcombine_u32(m0, m0));
        uint64x2_t p1_lo = vmull_u32(vget_low_u32(c2), m1);
        uint64x2_t p1_hi = vmull_high_u32(c2, vcombine_u32(m1, m1));
        uint32x4_t hi0 = vuzp2q_u32(vreinterpretq_u32_u64(p0_lo),
                                    vreinterpretq_u32_u64(p0_hi));
        uint32x4_t lo0 = vuzp1q_u32(vreinterpretq_u32_u64(p0_lo),
                                    vreinterpretq_u32_u64(p0_hi));
        uint32x4_t hi1 = vuzp2q_u32(vreinterpretq_u32_u64(p1_lo),
                                    vreinterpretq_u32_u64(p1_hi));
        uint32x4_t lo1 = vuzp1q_u32(vreinterpretq_u32_u64(p1_lo),
                                    vreinterpretq_u32_u64(p1_hi));
        uint32x4_t n0 = veorq_u32(veorq_u32(hi1, c1), vdupq_n_u32(k0));
        uint32x4_t n2 = veorq_u32(veorq_u32(hi0, c3), vdupq_n_u32(k1));
        c0 = n0;
        c1 = lo1;
        c2 = n2;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const float32x4_t off = vdupq_n_f32(0x1.0p-24f);
    float32x4_t u0 = vfmaq_n_f32(off, vcvtq_f32_u32(vshrq_n_u32(c0, 9)), 0x1.0p-23f);
    float32x4_t u1 = vfmaq_n_f32(off, vcvtq_f32_u32(vshrq_n_u32(c1, 9)), 0x1.0p-23f);
    float32x4_t u2 = vfmaq_n_f32(off, vcvtq_f32_u32(vshrq_n_u32(c2, 9)), 0x1.0p-23f);
    float32x4_t u3 = vfmaq_n_f32(off, vcvtq_f32_u32(vshrq_n_u32(c3, 9)), 0x1.0p-23f);
    float32x4_t r0 = vsqrtq_f32(vmulq_n_f32(ode_log_v4(u0), -2.0f));
    float32x4_t r1 = vsqrtq_f32(vmulq_n_f32(ode_log_v4(u2), -2.0f));
    float32x4_t s0, cs0, s1, cs1;
    ode_sincospi2_v4(u1, &s0, &cs0);
    ode_sincospi2_v4(u3, &s1, &cs1);
    out[0] = vmulq_f32(r0, cs0);
    out[1] = vmulq_f32(r0, s0);
    out[2] = vmulq_f32(r1, cs1);
    out[3] = vmulq_f32(r1, s1);
}

// ---------------------------------------------------------------------------
// Pillar 1: Batched Adaptive Explicit DOPRI5 / Tsit5 (4-Wide NEON + Scalar)
// ---------------------------------------------------------------------------

typedef struct rk45_tableau {
    float c[7];
    float a[7][6];
    float b[7];
    float e[7];
} rk45_tableau;

static const rk45_tableau g_dopri5 = {
    .c = {0.0f, 0.2f, 0.3f, 0.8f, 8.0f / 9.0f, 1.0f, 1.0f},
    .a =
        {
            {0.0f},
            {1.0f / 5.0f},
            {3.0f / 40.0f, 9.0f / 40.0f},
            {44.0f / 45.0f, -56.0f / 15.0f, 32.0f / 9.0f},
            {19372.0f / 6561.0f, -25360.0f / 2187.0f, 64448.0f / 6561.0f,
             -212.0f / 729.0f},
            {9017.0f / 3168.0f, -355.0f / 33.0f, 46732.0f / 5247.0f,
             49.0f / 176.0f, -5103.0f / 18656.0f},
            {35.0f / 384.0f, 0.0f, 500.0f / 1113.0f, 125.0f / 192.0f,
             -2187.0f / 6784.0f, 11.0f / 84.0f},
        },
    .b = {35.0f / 384.0f, 0.0f, 500.0f / 1113.0f, 125.0f / 192.0f,
          -2187.0f / 6784.0f, 11.0f / 84.0f, 0.0f},
    .e = {71.0f / 57600.0f, 0.0f, -71.0f / 16695.0f, 71.0f / 1920.0f,
          -17253.0f / 339200.0f, 22.0f / 525.0f, -1.0f / 40.0f},
};

static const rk45_tableau g_tsit5 = {
    .c = {0.0f, 0.161f, 0.327f, 0.9f, 0.9800255409045097f, 1.0f, 1.0f},
    .a =
        {
            {0.0f},
            {0.161f},
            {-0.008480655492356989f, 0.335480655492357f},
            {2.8971530571054935f, -6.359448489975075f, 4.3622954328695815f},
            {5.325864828439257f, -11.748883564062828f, 7.4955393428898365f,
             -0.09249506636175525f},
            {5.86145544294642f, -12.92096931784711f, 8.159367898576159f,
             -0.071584973281401f, -0.028269050394068383f},
            {0.09646076681806523f, 0.01f, 0.4798896504144996f,
             1.379008574103742f, -3.290069515436081f, 2.324710524099774f},
        },
    .b = {0.09646076681806523f, 0.01f, 0.4798896504144996f, 1.379008574103742f,
          -3.290069515436081f, 2.324710524099774f, 0.0f},
    .e = {0.001780011052226f, 0.000816434459657f, -0.007880878010262f,
          0.144711007173263f, -0.582357165452555f, 0.458082105929187f,
          -1.0f / 66.0f},
};

static inline bm_status validate_rk45_sys_p(bm_ode_explicit_system sys,
                                            const float p[4])
{
    if (sys == BM_ODE_SYS_MLP_FLOW) return BM_OK;
    for (uint32_t k = 0u; k < 4u; k++) {
        if (!isfinite(p[k])) return BM_ERR_NONFINITE;
        if (fabsf(p[k]) > ODE_MAX_PARAM_VAL) return BM_ERR_RANGE;
    }
    switch (sys) {
    case BM_ODE_SYS_HARMONIC:
        if (p[0] < 0.0f || p[1] < 0.0f || p[2] < 0.0f || p[3] < 0.0f) {
            return BM_ERR_RANGE;
        }
        break;
    case BM_ODE_SYS_KEPLER:
        if (p[0] <= 0.0f || p[1] < 0.0f || p[2] < 0.0f || p[3] < 0.0f) {
            return BM_ERR_RANGE;
        }
        break;
    case BM_ODE_SYS_LORENZ:
        if (p[0] < 0.0f || p[2] < 0.0f) return BM_ERR_RANGE;
        break;
    case BM_ODE_SYS_FITZHUGH:
        if (p[2] < 1.0e-6f || !isfinite(1.0f / p[2])) return BM_ERR_RANGE;
        break;
    case BM_ODE_SYS_LOTKA_VOLTERRA:
        if (p[0] < 0.0f || p[1] < 0.0f || p[2] < 0.0f || p[3] < 0.0f) {
            return BM_ERR_RANGE;
        }
        break;
    case BM_ODE_SYS_MLP_FLOW:
        break;
    }
    return BM_OK;
}

static inline int rk45_eval_rhs_scalar(bm_ode_explicit_system sys, uint32_t dim,
                                       uint32_t mlp_h, float t,
                                       const float *y, const float p[4],
                                       const float *w, float *dy)
{
    switch (sys) {
    case BM_ODE_SYS_HARMONIC: {
        const uint32_t m = dim >> 1;
        const float w2 = p[0] * p[0];
        const float kc = p[1];
        const float d2 = 2.0f * p[2];
        const float dec = p[3];
        for (uint32_t j = 0u; j < m; j++) {
            float q = y[2u * j];
            float v = y[2u * j + 1u];
            float cpl = 0.0f;
            if (kc != 0.0f && m > 1u) {
                if (j > 0u) cpl += y[2u * (j - 1u)] - q;
                if (j + 1u < m) cpl += y[2u * (j + 1u)] - q;
            }
            dy[2u * j] = v - dec * q;
            dy[2u * j + 1u] = -w2 * q - d2 * v + kc * cpl;
        }
        return 0;
    }
    case BM_ODE_SYS_KEPLER: {
        const float mu = p[0];
        const float eps2 = p[1] * p[1];
        const float j2 = p[2];
        const float drag = p[3];
        if (dim == 4u) {
            float x = y[0], yy = y[1], vx = y[2], vy = y[3];
            float r2 = x * x + yy * yy + eps2;
            if (!isfinite(r2)) return 1;
            if (r2 < ODE_MIN_R2) return 2;
            float inv_r = 1.0f / sqrtf(r2);
            float inv_r3 = inv_r * inv_r * inv_r;
            float fac = -mu * inv_r3;
            if (j2 != 0.0f) fac *= (1.0f + 1.5f * j2 * inv_r * inv_r);
            dy[0] = vx;
            dy[1] = vy;
            dy[2] = fac * x - drag * vx;
            dy[3] = fac * yy - drag * vy;
        } else {
            float x = y[0], yy = y[1], z = y[2];
            float vx = y[3], vy = y[4], vz = y[5];
            float r2 = x * x + yy * yy + z * z + eps2;
            if (!isfinite(r2)) return 1;
            if (r2 < ODE_MIN_R2) return 2;
            float inv_r = 1.0f / sqrtf(r2);
            float inv_r3 = inv_r * inv_r * inv_r;
            float fac = -mu * inv_r3;
            float j2_xy = 1.0f, j2_z = 1.0f;
            if (j2 != 0.0f) {
                float zr2 = (z * z) * inv_r * inv_r;
                float c = 1.5f * j2 * inv_r * inv_r;
                j2_xy = 1.0f + c * (1.0f - 5.0f * zr2);
                j2_z = 1.0f + c * (3.0f - 5.0f * zr2);
            }
            dy[0] = vx;
            dy[1] = vy;
            dy[2] = vz;
            dy[3] = fac * j2_xy * x - drag * vx;
            dy[4] = fac * j2_xy * yy - drag * vy;
            dy[5] = fac * j2_z * z - drag * vz;
        }
        return 0;
    }
    case BM_ODE_SYS_LORENZ: {
        float x = y[0], yy = y[1], z = y[2];
        dy[0] = p[0] * (yy - x);
        dy[1] = x * (p[1] - z) - yy;
        dy[2] = x * yy - p[2] * z + p[3];
        return 0;
    }
    case BM_ODE_SYS_FITZHUGH: {
        float v = y[0], ww = y[1];
        dy[0] = v - (v * v * v) * (1.0f / 3.0f) - ww + p[3];
        dy[1] = (v + p[0] - p[1] * ww) / p[2];
        return 0;
    }
    case BM_ODE_SYS_LOTKA_VOLTERRA: {
        float x = y[0], yy = y[1];
        dy[0] = p[0] * x - p[1] * x * yy;
        dy[1] = p[3] * x * yy - p[2] * yy;
        return 0;
    }
    case BM_ODE_SYS_MLP_FLOW: {
        const float *w1 = w;
        const float *wt = w1 + (size_t)mlp_h * dim;
        const float *b1 = wt + mlp_h;
        const float *w2 = b1 + mlp_h;
        const float *b2 = w2 + (size_t)dim * mlp_h;
        float h_act[BM_ODE_RK45_MAX_DIM];
        for (uint32_t j = 0u; j < mlp_h; j++) {
            float acc = fmaf(wt[j], t, b1[j]);
            const float *row = w1 + (size_t)j * dim;
            for (uint32_t k = 0u; k < dim; k++) acc = fmaf(row[k], y[k], acc);
            h_act[j] = ode_tanh_f1(acc);
        }
        for (uint32_t i = 0u; i < dim; i++) {
            float acc = b2[i];
            const float *row = w2 + (size_t)i * mlp_h;
            for (uint32_t j = 0u; j < mlp_h; j++) acc = fmaf(row[j], h_act[j], acc);
            dy[i] = acc;
        }
        return 0;
    }
    }
    return 2;
}

static inline float choose_init_step(float t0, float t1, float h_init,
                                     float h_min, float h_max)
{
    float span = fabsf(t1 - t0);
    float h = (h_init > 0.0f) ? h_init : (0.01f * span);
    if (h < h_min) h = h_min;
    if (h > h_max) h = h_max;
    if (h > span) h = span;
    return h;
}

static bm_status rk45_integrate_one(
    const bm_ode_rk45_params *params, const rk45_tableau *tab, const float *y0,
    const float *sys_p, const float *mlp_w, float *y1_out, uint32_t *acc_out,
    uint32_t *rej_out, uint32_t *stat_out)
{
    const uint32_t D = params->dim;
    const float dir = (params->t1 >= params->t0) ? 1.0f : -1.0f;
    float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (params->system != BM_ODE_SYS_MLP_FLOW) {
        memcpy(p, sys_p, 4u * sizeof(float));
        bm_status pst = validate_rk45_sys_p(params->system, p);
        if (pst != BM_OK) {
            *stat_out = (pst == BM_ERR_NONFINITE) ? BM_ODE_STATUS_NONFINITE
                                                  : BM_ODE_STATUS_SINGULAR;
            return pst;
        }
    }

    float y[BM_ODE_RK45_MAX_DIM];
    for (uint32_t i = 0u; i < D; i++) {
        y[i] = y0[i];
        if (!isfinite(y[i])) {
            *stat_out = BM_ODE_STATUS_NONFINITE;
            return BM_ERR_NONFINITE;
        }
        if (fabsf(y[i]) > ODE_MAX_STATE_VAL) {
            *stat_out = BM_ODE_STATUS_SINGULAR;
            return BM_ERR_RANGE;
        }
    }

    float k[7][BM_ODE_RK45_MAX_DIM];
    float yt[BM_ODE_RK45_MAX_DIM];
    float ynew[BM_ODE_RK45_MAX_DIM];

    float t = params->t0;
    float h = choose_init_step(params->t0, params->t1, params->h_init,
                               params->h_min, params->h_max);
    float err_prev = 1.0e-4f;
    uint32_t n_acc = 0u;
    uint32_t n_rej = 0u;
    int prev_rej = 0;

    int rc = rk45_eval_rhs_scalar(params->system, D, params->mlp_hidden, t, y,
                                  p, mlp_w, k[0]);
    if (rc != 0) {
        *stat_out =
            (rc == 1) ? BM_ODE_STATUS_NONFINITE : BM_ODE_STATUS_SINGULAR;
        return (rc == 1) ? BM_ERR_NONFINITE : BM_ERR_RANGE;
    }
    for (uint32_t i = 0u; i < D; i++) {
        if (!isfinite(k[0][i])) {
            *stat_out = BM_ODE_STATUS_NONFINITE;
            return BM_ERR_NONFINITE;
        }
    }

    const float t1 = params->t1;
    const float inv_d = 1.0f / (float)D;
    uint32_t status = BM_ODE_STATUS_OK;
    bm_status ret = BM_OK;

    while (dir * (t1 - t) > 0.0f) {
        if (n_acc + n_rej >= params->max_steps) {
            status = BM_ODE_STATUS_MAX_STEPS;
            break;
        }
        float rem = dir * (t1 - t);
        int last_step = 0;
        float hs = h;
        if (hs >= rem) {
            hs = rem;
            last_step = 1;
        }
        float dh = dir * hs;

        int bad = 0;
        for (int s = 1; s < 7; s++) {
            for (uint32_t i = 0u; i < D; i++) {
                float sum = 0.0f;
                for (int j = 0; j < s; j++) {
                    float aij = tab->a[s][j];
                    if (aij != 0.0f) sum = fmaf(aij, k[j][i], sum);
                }
                yt[i] = fmaf(dh, sum, y[i]);
                if (!isfinite(yt[i])) {
                    bad = 1;
                    break;
                }
                if (fabsf(yt[i]) > ODE_MAX_STATE_VAL) bad = (bad == 1) ? 1 : 2;
            }
            if (bad != 0) break;
            float ts = (s == 6 && last_step) ? t1 : fmaf(tab->c[s], dh, t);
            rc = rk45_eval_rhs_scalar(params->system, D, params->mlp_hidden, ts,
                                      yt, p, mlp_w, k[s]);
            if (rc != 0) {
                bad = rc;
                break;
            }
            for (uint32_t i = 0u; i < D; i++) {
                if (!isfinite(k[s][i])) {
                    bad = 1;
                    break;
                }
            }
            if (bad != 0) break;
            if (s == 6) memcpy(ynew, yt, D * sizeof(float));
        }

        if (bad == 1) {
            status = BM_ODE_STATUS_NONFINITE;
            ret = BM_ERR_NONFINITE;
            break;
        }
        if (bad == 2) {
            n_rej++;
            float hn = hs * 0.25f;
            if (hn < params->h_min) {
                status = BM_ODE_STATUS_SINGULAR;
                ret = BM_ERR_RANGE;
                break;
            }
            h = hn;
            prev_rej = 1;
            continue;
        }

        float err2 = 0.0f;
        for (uint32_t i = 0u; i < D; i++) {
            float ei = 0.0f;
            for (int j = 0; j < 7; j++) {
                float ej = tab->e[j];
                if (ej != 0.0f) ei = fmaf(ej, k[j][i], ei);
            }
            ei *= dh;
            float sc = fmaf(params->rtol, fmaxf(fabsf(y[i]), fabsf(ynew[i])),
                            params->atol);
            float r = ei / sc;
            err2 = fmaf(r, r, err2);
        }
        if (!isfinite(err2)) {
            status = BM_ODE_STATUS_NONFINITE;
            ret = BM_ERR_NONFINITE;
            break;
        }
        float err = sqrtf(err2 * inv_d);

        if (err <= 1.0f) {
            t = last_step ? t1 : (t + dh);
            memcpy(y, ynew, D * sizeof(float));
            memcpy(k[0], k[6], D * sizeof(float));
            n_acc++;
            if (last_step) break;
            float em = err > 1.0e-4f ? err : 1.0e-4f;
            float fac = 0.9f * ode_pow_pos_f1(em, -0.14f) *
                        ode_pow_pos_f1(err_prev, 0.08f);
            if (fac < 0.2f) fac = 0.2f;
            if (fac > 5.0f) fac = 5.0f;
            if (prev_rej && fac > 1.0f) fac = 1.0f;
            h = hs * fac;
            if (h > params->h_max) h = params->h_max;
            if (h < params->h_min) h = params->h_min;
            err_prev = em;
            prev_rej = 0;
        } else {
            n_rej++;
            float fac = 0.9f * ode_pow_pos_f1(err, -0.2f);
            if (fac < 0.2f) fac = 0.2f;
            if (fac > 0.9f) fac = 0.9f;
            float hn = hs * fac;
            if (hn < params->h_min && rem > params->h_min) {
                status = BM_ODE_STATUS_STEP_UNDERFLOW;
                ret = BM_ERR_RANGE;
                break;
            }
            h = hn < params->h_min ? params->h_min : hn;
            prev_rej = 1;
        }
    }

    memcpy(y1_out, y, D * sizeof(float));
    *acc_out = n_acc;
    *rej_out = n_rej;
    *stat_out = status;
    return ret;
}

// 4-wide NEON lockstep RHS for Kepler4 & Lorenz3 (highest-throughput CPU paths).
static inline int rk45_eval_rhs_v4(bm_ode_explicit_system sys,
                                   const float32x4_t y[4],
                                   const float32x4_t p[4], float32x4_t dy[4])
{
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    if (sys == BM_ODE_SYS_KEPLER) {
        float32x4_t x = y[0], yy = y[1], vx = y[2], vy = y[3];
        float32x4_t r2 = vfmaq_f32(vfmaq_f32(vmulq_f32(p[1], p[1]), x, x), yy, yy);
        uint32x4_t ok_r2 = vcgtq_f32(r2, vdupq_n_f32(ODE_MIN_R2));
        uint32x4_t nf_r2 =
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(r2), exp_m), exp_m);
        if (vminvq_u32(ok_r2) == 0u || vmaxvq_u32(nf_r2) != 0u) return 1;
        float32x4_t inv_r = vdivq_f32(vdupq_n_f32(1.0f), vsqrtq_f32(r2));
        float32x4_t inv_r2 = vmulq_f32(inv_r, inv_r);
        float32x4_t fac = vnegq_f32(vmulq_f32(p[0], vmulq_f32(inv_r2, inv_r)));
        if (vmaxvq_f32(vabsq_f32(p[2])) != 0.0f) {
            fac = vmulq_f32(
                fac, vfmaq_n_f32(vdupq_n_f32(1.0f), vmulq_f32(p[2], inv_r2),
                                 1.5f));
        }
        dy[0] = vx;
        dy[1] = vy;
        dy[2] = vfmsq_f32(vmulq_f32(fac, x), p[3], vx);
        dy[3] = vfmsq_f32(vmulq_f32(fac, yy), p[3], vy);
        return 0;
    }
    if (sys == BM_ODE_SYS_LORENZ) {
        float32x4_t x = y[0], yy = y[1], z = y[2];
        dy[0] = vmulq_f32(p[0], vsubq_f32(yy, x));
        dy[1] = vsubq_f32(vmulq_f32(x, vsubq_f32(p[1], z)), yy);
        dy[2] = vaddq_f32(vfmsq_f32(vmulq_f32(x, yy), p[2], z), p[3]);
        return 0;
    }
    return 1;
}

static bm_status rk45_integrate_group4_neon(
    const bm_ode_rk45_params *params, const rk45_tableau *tab,
    const float *y0_base, const float *sp_base, int shared_p, float *y1_base,
    uint32_t *acc4, uint32_t *rej4, uint32_t *stat4)
{
    const uint32_t D = params->dim;
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    const float32x4_t max_st = vdupq_n_f32(ODE_MAX_STATE_VAL);
    float32x4_t p[4];
    float pv[4][4];
    for (int g = 0; g < 4; g++) {
        const float *sp = shared_p ? sp_base : (sp_base + (size_t)g * 4u);
        if (validate_rk45_sys_p(params->system, sp) != BM_OK) goto fallback;
        for (int k = 0; k < 4; k++) pv[k][g] = sp[k];
    }
    for (int k = 0; k < 4; k++) p[k] = vld1q_f32(pv[k]);

    float32x4_t y[4];
    float yv[4][4];
    for (uint32_t d = 0u; d < D; d++) {
        for (int g = 0; g < 4; g++) {
            float v = y0_base[(size_t)g * D + d];
            if (!isfinite(v) || fabsf(v) > ODE_MAX_STATE_VAL) goto fallback;
            yv[d][g] = v;
        }
        y[d] = vld1q_f32(yv[d]);
    }

    float32x4_t k[7][4], yt[4], ynew[4];
    if (rk45_eval_rhs_v4(params->system, y, p, k[0]) != 0) goto fallback;
    for (uint32_t d = 0u; d < D; d++) {
        uint32x4_t nf =
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(k[0][d]), exp_m), exp_m);
        if (vmaxvq_u32(nf) != 0u) goto fallback;
    }

    const float dir = (params->t1 >= params->t0) ? 1.0f : -1.0f;
    const float t1 = params->t1;
    const float inv_d = 1.0f / (float)D;
    float t_arr[4] = {params->t0, params->t0, params->t0, params->t0};
    float h0 = choose_init_step(params->t0, params->t1, params->h_init,
                                params->h_min, params->h_max);
    float h_arr[4] = {h0, h0, h0, h0};
    float ep_arr[4] = {1.0e-4f, 1.0e-4f, 1.0e-4f, 1.0e-4f};
    uint32_t acc[4] = {0u, 0u, 0u, 0u};
    uint32_t rej[4] = {0u, 0u, 0u, 0u};
    uint32_t st[4] = {BM_ODE_STATUS_OK, BM_ODE_STATUS_OK, BM_ODE_STATUS_OK,
                      BM_ODE_STATUS_OK};
    int done[4] = {0, 0, 0, 0};
    int prev_rej[4] = {0, 0, 0, 0};
    int active_cnt = 4;

    while (active_cnt > 0) {
        float hs_arr[4], dh_arr[4];
        int last_arr[4] = {0, 0, 0, 0};
        for (int g = 0; g < 4; g++) {
            if (done[g]) {
                hs_arr[g] = 0.0f;
                dh_arr[g] = 0.0f;
                continue;
            }
            if (acc[g] + rej[g] >= params->max_steps) {
                st[g] = BM_ODE_STATUS_MAX_STEPS;
                done[g] = 1;
                active_cnt--;
                hs_arr[g] = 0.0f;
                dh_arr[g] = 0.0f;
                continue;
            }
            float rem = dir * (t1 - t_arr[g]);
            float hs = h_arr[g];
            if (hs >= rem) {
                hs = rem;
                last_arr[g] = 1;
            }
            hs_arr[g] = hs;
            dh_arr[g] = dir * hs;
        }
        if (active_cnt == 0) break;
        float32x4_t dh = vld1q_f32(dh_arr);

        for (int s = 1; s < 7; s++) {
            for (uint32_t d = 0u; d < D; d++) {
                float32x4_t sum = vdupq_n_f32(0.0f);
                for (int j = 0; j < s; j++) {
                    float aij = tab->a[s][j];
                    if (aij != 0.0f) sum = vfmaq_n_f32(sum, k[j][d], aij);
                }
                yt[d] = vfmaq_f32(y[d], dh, sum);
                uint32x4_t nf = vceqq_u32(
                    vandq_u32(vreinterpretq_u32_f32(yt[d]), exp_m), exp_m);
                uint32x4_t ov = vcgtq_f32(vabsq_f32(yt[d]), max_st);
                if (vmaxvq_u32(vorrq_u32(nf, ov)) != 0u) goto fallback;
            }
            if (rk45_eval_rhs_v4(params->system, yt, p, k[s]) != 0) {
                goto fallback;
            }
            for (uint32_t d = 0u; d < D; d++) {
                uint32x4_t nf = vceqq_u32(
                    vandq_u32(vreinterpretq_u32_f32(k[s][d]), exp_m), exp_m);
                if (vmaxvq_u32(nf) != 0u) goto fallback;
            }
            if (s == 6) {
                for (uint32_t d = 0u; d < D; d++) ynew[d] = yt[d];
            }
        }

        float32x4_t err2 = vdupq_n_f32(0.0f);
        const float32x4_t v_atol = vdupq_n_f32(params->atol);
        for (uint32_t d = 0u; d < D; d++) {
            float32x4_t ei = vdupq_n_f32(0.0f);
            for (int j = 0; j < 7; j++) {
                float ej = tab->e[j];
                if (ej != 0.0f) ei = vfmaq_n_f32(ei, k[j][d], ej);
            }
            ei = vmulq_f32(ei, dh);
            float32x4_t sc = vfmaq_n_f32(
                v_atol, vmaxq_f32(vabsq_f32(y[d]), vabsq_f32(ynew[d])),
                params->rtol);
            float32x4_t r = vdivq_f32(ei, sc);
            err2 = vfmaq_f32(err2, r, r);
        }
        uint32x4_t nf_e =
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(err2), exp_m), exp_m);
        if (vmaxvq_u32(nf_e) != 0u) goto fallback;
        float32x4_t verr = vsqrtq_f32(vmulq_n_f32(err2, inv_d));
        float err_arr[4];
        vst1q_f32(err_arr, verr);

        uint32_t acc_mask_arr[4] = {0u, 0u, 0u, 0u};
        for (int g = 0; g < 4; g++) {
            if (done[g]) continue;
            float err = err_arr[g];
            if (err <= 1.0f) {
                acc_mask_arr[g] = 0xffffffffu;
                t_arr[g] = last_arr[g] ? t1 : (t_arr[g] + dh_arr[g]);
                acc[g]++;
                if (last_arr[g]) {
                    done[g] = 1;
                    active_cnt--;
                    continue;
                }
                float em = err > 1.0e-4f ? err : 1.0e-4f;
                float fac = 0.9f * ode_pow_pos_f1(em, -0.14f) *
                            ode_pow_pos_f1(ep_arr[g], 0.08f);
                if (fac < 0.2f) fac = 0.2f;
                if (fac > 5.0f) fac = 5.0f;
                if (prev_rej[g] && fac > 1.0f) fac = 1.0f;
                float hn = hs_arr[g] * fac;
                if (hn > params->h_max) hn = params->h_max;
                if (hn < params->h_min) hn = params->h_min;
                h_arr[g] = hn;
                ep_arr[g] = em;
                prev_rej[g] = 0;
            } else {
                rej[g]++;
                float fac = 0.9f * ode_pow_pos_f1(err, -0.2f);
                if (fac < 0.2f) fac = 0.2f;
                if (fac > 0.9f) fac = 0.9f;
                float hn = hs_arr[g] * fac;
                float rem = dir * (t1 - t_arr[g]);
                if (hn < params->h_min && rem > params->h_min) goto fallback;
                h_arr[g] = hn < params->h_min ? params->h_min : hn;
                prev_rej[g] = 1;
            }
        }
        uint32x4_t am = vld1q_u32(acc_mask_arr);
        for (uint32_t d = 0u; d < D; d++) {
            y[d] = vbslq_f32(am, ynew[d], y[d]);
            k[0][d] = vbslq_f32(am, k[6][d], k[0][d]);
        }
    }

    for (uint32_t d = 0u; d < D; d++) vst1q_f32(yv[d], y[d]);
    for (int g = 0; g < 4; g++) {
        for (uint32_t d = 0u; d < D; d++) y1_base[(size_t)g * D + d] = yv[d][g];
        acc4[g] = acc[g];
        rej4[g] = rej[g];
        stat4[g] = st[g];
    }
    return BM_OK;

fallback: {
    bm_status worst = BM_OK;
    for (int g = 0; g < 4; g++) {
        const float *sp = shared_p ? sp_base : (sp_base + (size_t)g * 4u);
        bm_status s = rk45_integrate_one(
            params, tab, y0_base + (size_t)g * D, sp, NULL,
            y1_base + (size_t)g * D, &acc4[g], &rej4[g], &stat4[g]);
        worst = merge_err(worst, s);
    }
    return worst;
}
}

typedef struct rk45_job {
    const bm_ode_rk45_params *params;
    const rk45_tableau *tab;
    const float *y0;
    const float *sys_params;
    const float *mlp_weights;
    float *y1_out;
    uint32_t *steps_out;
    uint32_t *rejects_out;
    uint32_t *status_out;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t n_threads;
    int err;
    uint64_t steps_sum[BM_ODE_MAX_THREADS];
    uint64_t rejects_sum[BM_ODE_MAX_THREADS];
    uint32_t conv_sum[BM_ODE_MAX_THREADS];
    uint32_t max_sum[BM_ODE_MAX_THREADS];
} rk45_job;

static void rk45_worker(void *ctx, uint32_t tid)
{
    rk45_job *j = (rk45_job *)ctx;
    const uint32_t n_threads = j->n_threads;
    const uint32_t total = j->b_end - j->b_start;
    const uint32_t lo =
        j->b_start + (uint32_t)(((uint64_t)total * tid) / n_threads);
    const uint32_t hi =
        j->b_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / n_threads);
    const uint32_t D = j->params->dim;
    const int shared_p = (j->params->flags & BM_ODE_FLAG_SHARED_PARAMS) != 0u;
    const int use_neon4 =
        ((j->params->system == BM_ODE_SYS_KEPLER && D == 4u) ||
         (j->params->system == BM_ODE_SYS_LORENZ && D == 3u));

    uint64_t ssum = 0ull, rsum = 0ull;
    uint32_t csum = 0u, msum = 0u;
    uint32_t b = lo;

    if (use_neon4) {
        for (; b + 4u <= hi; b += 4u) {
            uint32_t a4[4], r4[4], st4[4];
            const float *sp =
                shared_p ? j->sys_params : (j->sys_params + (size_t)b * 4u);
            bm_status st = rk45_integrate_group4_neon(
                j->params, j->tab, j->y0 + (size_t)b * D, sp, shared_p,
                j->y1_out + (size_t)b * D, a4, r4, st4);
            atomic_record_err(&j->err, st);
            for (int g = 0; g < 4; g++) {
                uint32_t idx = b + (uint32_t)g;
                if (j->steps_out != NULL) j->steps_out[idx] = a4[g];
                if (j->rejects_out != NULL) j->rejects_out[idx] = r4[g];
                if (j->status_out != NULL) j->status_out[idx] = st4[g];
                ssum += a4[g];
                rsum += r4[g];
                if (st4[g] == BM_ODE_STATUS_OK) csum++;
                else if (st4[g] == BM_ODE_STATUS_MAX_STEPS) msum++;
            }
        }
    }

    for (; b < hi; b++) {
        uint32_t a = 0u, r = 0u, s_code = 0u;
        const float *sp =
            j->sys_params == NULL
                ? NULL
                : (shared_p ? j->sys_params : (j->sys_params + (size_t)b * 4u));
        bm_status st = rk45_integrate_one(
            j->params, j->tab, j->y0 + (size_t)b * D, sp, j->mlp_weights,
            j->y1_out + (size_t)b * D, &a, &r, &s_code);
        atomic_record_err(&j->err, st);
        if (j->steps_out != NULL) j->steps_out[b] = a;
        if (j->rejects_out != NULL) j->rejects_out[b] = r;
        if (j->status_out != NULL) j->status_out[b] = s_code;
        ssum += a;
        rsum += r;
        if (s_code == BM_ODE_STATUS_OK) csum++;
        else if (s_code == BM_ODE_STATUS_MAX_STEPS) msum++;
    }

    j->steps_sum[tid] = ssum;
    j->rejects_sum[tid] = rsum;
    j->conv_sum[tid] = csum;
    j->max_sum[tid] = msum;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_ode_rk45_range(
    const float *y0, const float *sys_params, const float *mlp_weights,
    float *y1_out, uint32_t *steps_out, uint32_t *rejects_out,
    uint32_t *status_out, const bm_ode_rk45_params *params, uint32_t b_start,
    uint32_t b_end, uint64_t *steps_sum_out, uint64_t *rejects_sum_out,
    uint32_t *conv_sum_out, uint32_t *max_sum_out)
{
    if (b_start >= b_end) {
        if (steps_sum_out) *steps_sum_out = 0ull;
        if (rejects_sum_out) *rejects_sum_out = 0ull;
        if (conv_sum_out) *conv_sum_out = 0u;
        if (max_sum_out) *max_sum_out = 0u;
        return BM_OK;
    }
    if (params->system == BM_ODE_SYS_MLP_FLOW) {
        size_t wc = bm_ode_mlp_weight_count(params->dim, params->mlp_hidden);
        for (size_t i = 0u; i < wc; i++) {
            if (!isfinite(mlp_weights[i])) return BM_ERR_NONFINITE;
            if (fabsf(mlp_weights[i]) > ODE_MAX_PARAM_VAL) return BM_ERR_RANGE;
        }
    }
    rk45_job job;
    memset(&job, 0, sizeof job);
    job.params = params;
    job.tab =
        (params->method == BM_ODE_RK45_TSIT5) ? &g_tsit5 : &g_dopri5;
    job.y0 = y0;
    job.sys_params = sys_params;
    job.mlp_weights = mlp_weights;
    job.y1_out = y1_out;
    job.steps_out = steps_out;
    job.rejects_out = rejects_out;
    job.status_out = status_out;
    job.b_start = b_start;
    job.b_end = b_end;

    uint32_t nt = resolve_threads(params->threads, b_end - b_start, 16u);
    job.n_threads = nt;
    if (nt <= 1u) {
        rk45_worker(&job, 0u);
    } else {
        bm_sme_pool_run(rk45_worker, &job, nt);
    }
    uint64_t ss = 0ull, rs = 0ull;
    uint32_t cs = 0u, ms = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        ss += job.steps_sum[t];
        rs += job.rejects_sum[t];
        cs += job.conv_sum[t];
        ms += job.max_sum[t];
    }
    if (steps_sum_out) *steps_sum_out = ss;
    if (rejects_sum_out) *rejects_sum_out = rs;
    if (conv_sum_out) *conv_sum_out = cs;
    if (max_sum_out) *max_sum_out = ms;
    return (bm_status)__atomic_load_n(&job.err, __ATOMIC_RELAXED);
}

bm_status bm_cpu_ode_rk45_f32(const float *y0, const float *sys_params,
                              const float *mlp_weights, float *y1_out,
                              uint32_t *steps_out, uint32_t *rejects_out,
                              uint32_t *status_out,
                              const bm_ode_rk45_params *params,
                              bm_ode_info *info)
{
    bm_status st = bm_ode_rk45_params_check(params);
    if (st != BM_OK) return st;
    if (y0 == NULL || y1_out == NULL) return BM_ERR_ARG;
    if (params->system == BM_ODE_SYS_MLP_FLOW) {
        if (mlp_weights == NULL) return BM_ERR_ARG;
    } else {
        if (sys_params == NULL) return BM_ERR_ARG;
    }

    const size_t B = (size_t)params->batch;
    const size_t D = (size_t)params->dim;
    size_t y_b = 0u, u_b = 0u, sp_b = 0u, w_b = 0u;
    if (mul_ov_sz(B * D, sizeof(float), &y_b) ||
        mul_ov_sz(B, sizeof(uint32_t), &u_b)) {
        return BM_ERR_RANGE;
    }
    if (params->system != BM_ODE_SYS_MLP_FLOW) {
        size_t n_sp = (params->flags & BM_ODE_FLAG_SHARED_PARAMS) ? 4u : B * 4u;
        if (mul_ov_sz(n_sp, sizeof(float), &sp_b)) return BM_ERR_RANGE;
    } else {
        size_t wc = bm_ode_mlp_weight_count(params->dim, params->mlp_hidden);
        if (wc == 0u || mul_ov_sz(wc, sizeof(float), &w_b)) return BM_ERR_RANGE;
    }

    if (ptrs_partial_overlap(y1_out, y0, y_b)) return BM_ERR_ARG;
    const void *outs[4] = {y1_out, steps_out, rejects_out, status_out};
    const size_t olens[4] = {y_b, steps_out ? u_b : 0u, rejects_out ? u_b : 0u,
                             status_out ? u_b : 0u};
    const void *ins[3] = {y0, sys_params, mlp_weights};
    const size_t ilens[3] = {y_b, sp_b, w_b};
    for (int i = 0; i < 4; i++) {
        for (int k = i + 1; k < 4; k++) {
            if (ptrs_overlap(outs[i], olens[i], outs[k], olens[k])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < 3; k++) {
            if (i == 0 && k == 0) continue; // exact in-place y1_out == y0 ok
            if (ptrs_overlap(outs[i], olens[i], ins[k], ilens[k])) {
                return BM_ERR_ARG;
            }
        }
    }

    uint64_t ss = 0ull, rs = 0ull;
    uint32_t cs = 0u, ms = 0u;
    st = bm_cpu_ode_rk45_range(y0, sys_params, mlp_weights, y1_out, steps_out,
                               rejects_out, status_out, params, 0u,
                               params->batch, &ss, &rs, &cs, &ms);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_batch = params->batch;
        info->total_steps = ss;
        info->total_rejects = rs;
        info->converged_count = cs;
        info->max_steps_count = ms;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 2: Batched Stiff Implicit Rosenbrock4 & SDIRK34 (NEON + Pivoted LU)
// ---------------------------------------------------------------------------

// Verified L-stable 4-stage Rosenbrock (order 4(3), R(-inf)=0, max|c|<=1.98).
static const float ROS4_GAM = 0.5728160624821349f;
static const float ROS4_A21 = 0.8728805505791732f;
static const float ROS4_A31 = 1.9720830308888724f;
static const float ROS4_A32 = 1.8033558460910550f;
static const float ROS4_GC21 = -1.2707097969391163f;
static const float ROS4_GC31 = 0.4461973096456187f;
static const float ROS4_GC32 = 1.9706910157504160f;
static const float ROS4_GC41 = -0.6689412265712331f;
static const float ROS4_GC42 = -0.1675660883592675f;
static const float ROS4_GC43 = -0.4644151073362930f;
static const float ROS4_M[4] = {1.9774068847011890f, 1.2256166485277937f,
                                0.1509176638499386f, 0.7923798986815752f};
static const float ROS4_E[4] = {0.2177464135953893f, 0.2419884699642180f,
                                -0.1255971949000476f, 0.7923798986815752f};

// Verified L-stable 3-stage stiffly-accurate Alexander SDIRK3(2).
static const float SDIRK_GAM = 0.4358665215084590f;
static const float SDIRK_A21 = 0.2820667392457704f;
static const float SDIRK_B1 = 1.2084966491760107f;
static const float SDIRK_B2 = -0.6443631706844699f;
static const float SDIRK_B3 = 0.4358665215084590f;
static const float SDIRK_E1 = 0.2858665215084596f;
static const float SDIRK_E2 = -0.5717330430169188f;
static const float SDIRK_E3 = 0.2858665215084590f;

static inline bm_status validate_stiff_sys_p(bm_ode_stiff_system sys,
                                             const float p[4])
{
    for (uint32_t k = 0u; k < 4u; k++) {
        if (!isfinite(p[k])) return BM_ERR_NONFINITE;
        if (fabsf(p[k]) > ODE_MAX_PARAM_VAL) return BM_ERR_RANGE;
    }
    switch (sys) {
    case BM_ODE_STIFF_ROBERTSON:
        if (p[0] < 0.0f || p[1] < 0.0f || p[2] < 0.0f) return BM_ERR_RANGE;
        break;
    case BM_ODE_STIFF_VANDERPOL:
        if (p[0] <= 0.0f || p[0] > 1.0e6f) return BM_ERR_RANGE;
        break;
    case BM_ODE_STIFF_OREGONATOR:
        if (p[0] < 1.0e-4f || p[0] > 1.0e5f || p[1] < 0.0f || p[2] < 0.0f) {
            return BM_ERR_RANGE;
        }
        break;
    case BM_ODE_STIFF_CHAIN:
        if (p[0] < 0.0f || p[0] > 1.0e6f || p[1] < 0.0f || p[1] > 1.0e7f ||
            p[2] < 0.0f || p[2] > 1.0e6f) {
            return BM_ERR_RANGE;
        }
        break;
    }
    return BM_OK;
}

static inline void stiff_eval_rhs(bm_ode_stiff_system sys, uint32_t D,
                                  const float *y, const float p[4], float *f)
{
    switch (sys) {
    case BM_ODE_STIFF_ROBERTSON: {
        float y0 = y[0], y1 = y[1], y2 = y[2];
        float r1 = p[0] * y0;
        float r2 = p[1] * y1 * y1;
        float r3 = p[2] * y1 * y2;
        f[0] = -r1 + r3;
        f[1] = r1 - r3 - r2;
        f[2] = r2;
        break;
    }
    case BM_ODE_STIFF_VANDERPOL: {
        float y0 = y[0], y1 = y[1];
        f[0] = y1;
        f[1] = p[0] * ((1.0f - y0 * y0) * y1 - y0);
        break;
    }
    case BM_ODE_STIFF_OREGONATOR: {
        float y0 = y[0], y1 = y[1], y2 = y[2];
        float inv_s = 1.0f / p[0];
        f[0] = p[0] * (y1 - y0 * y1 + y0 - p[2] * y0 * y0);
        f[1] = inv_s * (-y1 - y0 * y1 + y2);
        f[2] = p[1] * (y0 - y2);
        break;
    }
    case BM_ODE_STIFF_CHAIN: {
        const float ad = p[0];
        const float lam = p[1];
        const float bnl = p[2];
        const float frc = p[3];
        const float inv_d = 1.0f / (float)D;
        const float gmf = (D > 2u) ? (0.25f * ad * inv_d) : 0.0f;
        float ysum = 0.0f;
        if (gmf != 0.0f) {
            for (uint32_t j = 0u; j < D; j++) ysum += y[j];
        }
        for (uint32_t i = 0u; i < D; i++) {
            float r = (float)(i + 1u) * inv_d;
            float di = lam * r * r;
            float yi = y[i];
            float lap = -2.0f * yi;
            if (i > 0u) lap += y[i - 1u];
            if (i + 1u < D) lap += y[i + 1u];
            float val = -di * yi + ad * lap - gmf * ysum - bnl * yi * yi * yi;
            if (i == 0u) val += frc;
            f[i] = val;
        }
        break;
    }
    }
}

static inline void stiff_eval_jac(bm_ode_stiff_system sys, uint32_t D,
                                  int use_fd, const float *y, const float p[4],
                                  float *J)
{
    if (use_fd) {
        float yp[BM_ODE_STIFF_MAX_DIM], ym[BM_ODE_STIFF_MAX_DIM];
        float fp[BM_ODE_STIFF_MAX_DIM], fm[BM_ODE_STIFF_MAX_DIM];
        memcpy(yp, y, D * sizeof(float));
        memcpy(ym, y, D * sizeof(float));
        for (uint32_t j = 0u; j < D; j++) {
            float eps = 3.4526698e-4f * fmaxf(fabsf(y[j]), 1.0f);
            yp[j] = y[j] + eps;
            ym[j] = y[j] - eps;
            stiff_eval_rhs(sys, D, yp, p, fp);
            stiff_eval_rhs(sys, D, ym, p, fm);
            float inv2e = 0.5f / eps;
            for (uint32_t i = 0u; i < D; i++) {
                J[i * D + j] = (fp[i] - fm[i]) * inv2e;
            }
            yp[j] = y[j];
            ym[j] = y[j];
        }
        return;
    }
    memset(J, 0, (size_t)D * D * sizeof(float));
    switch (sys) {
    case BM_ODE_STIFF_ROBERTSON: {
        float y1 = y[1], y2 = y[2];
        float k1 = p[0], k2 = p[1], k3 = p[2];
        J[0] = -k1;
        J[1] = k3 * y2;
        J[2] = k3 * y1;
        J[3] = k1;
        J[4] = -k3 * y2 - 2.0f * k2 * y1;
        J[5] = -k3 * y1;
        J[6] = 0.0f;
        J[7] = 2.0f * k2 * y1;
        J[8] = 0.0f;
        break;
    }
    case BM_ODE_STIFF_VANDERPOL: {
        float y0 = y[0], y1 = y[1];
        J[0] = 0.0f;
        J[1] = 1.0f;
        J[2] = p[0] * (-2.0f * y0 * y1 - 1.0f);
        J[3] = p[0] * (1.0f - y0 * y0);
        break;
    }
    case BM_ODE_STIFF_OREGONATOR: {
        float y0 = y[0], y1 = y[1];
        float s = p[0], w = p[1], q = p[2], inv_s = 1.0f / s;
        J[0] = s * (-y1 + 1.0f - 2.0f * q * y0);
        J[1] = s * (1.0f - y0);
        J[2] = 0.0f;
        J[3] = -inv_s * y1;
        J[4] = inv_s * (-1.0f - y0);
        J[5] = inv_s;
        J[6] = w;
        J[7] = 0.0f;
        J[8] = -w;
        break;
    }
    case BM_ODE_STIFF_CHAIN: {
        const float ad = p[0];
        const float lam = p[1];
        const float bnl = p[2];
        const float inv_d = 1.0f / (float)D;
        const float gmf = (D > 2u) ? (0.25f * ad * inv_d) : 0.0f;
        for (uint32_t i = 0u; i < D; i++) {
            float r = (float)(i + 1u) * inv_d;
            float di = lam * r * r;
            float *row = J + i * D;
            for (uint32_t j = 0u; j < D; j++) row[j] = -gmf;
            row[i] += -di - 2.0f * ad - 3.0f * bnl * y[i] * y[i];
            if (i > 0u) row[i - 1u] += ad;
            if (i + 1u < D) row[i + 1u] += ad;
        }
        break;
    }
    }
}

// NEON-accelerated partial-pivoted LU factorization on D x D matrix M (D <= 32).
// Returns 0 on success, 1 on non-finite, 2 on finite singular pivot.
static inline int stiff_lu_factor(uint32_t D, float *M, uint32_t *piv)
{
    for (uint32_t i = 0u; i < D; i++) piv[i] = i;
    for (uint32_t k = 0u; k < D; k++) {
        uint32_t p_row = k;
        float max_v = -1.0f;
        for (uint32_t r = k; r < D; r++) {
            float v = M[r * D + k];
            if (!isfinite(v)) return 1;
            float av = fabsf(v);
            if (av > max_v) {
                max_v = av;
                p_row = r;
            }
        }
        if (!isfinite(max_v)) return 1;
        if (max_v <= ODE_MIN_PIVOT) return 2;
        if (p_row != k) {
            uint32_t tp = piv[k];
            piv[k] = piv[p_row];
            piv[p_row] = tp;
            float *rk = M + k * D;
            float *rp = M + p_row * D;
            uint32_t c = 0u;
            for (; c + 4u <= D; c += 4u) {
                float32x4_t vk = vld1q_f32(rk + c);
                float32x4_t vp = vld1q_f32(rp + c);
                vst1q_f32(rk + c, vp);
                vst1q_f32(rp + c, vk);
            }
            for (; c < D; c++) {
                float tmp = rk[c];
                rk[c] = rp[c];
                rp[c] = tmp;
            }
        }
        const float inv_piv = 1.0f / M[k * D + k];
        if (!isfinite(inv_piv)) return 1;
        const float *rk = M + k * D;
        for (uint32_t r = k + 1u; r < D; r++) {
            float *rr = M + r * D;
            float mult = rr[k] * inv_piv;
            rr[k] = mult;
            uint32_t c = k + 1u;
            for (; c + 4u <= D; c += 4u) {
                float32x4_t vr = vld1q_f32(rr + c);
                float32x4_t vk = vld1q_f32(rk + c);
                vst1q_f32(rr + c, vfmsq_n_f32(vr, vk, mult));
            }
            for (; c < D; c++) rr[c] = fmaf(-mult, rk[c], rr[c]);
        }
    }
    return 0;
}

static inline int stiff_lu_solve(uint32_t D, const float *LU,
                                 const uint32_t *piv, const float *rhs,
                                 float *x)
{
    for (uint32_t i = 0u; i < D; i++) x[i] = rhs[piv[i]];
    for (uint32_t i = 1u; i < D; i++) {
        const float *ri = LU + i * D;
        float s = x[i];
        for (uint32_t j = 0u; j < i; j++) s = fmaf(-ri[j], x[j], s);
        x[i] = s;
    }
    for (int i = (int)D - 1; i >= 0; i--) {
        const float *ri = LU + (uint32_t)i * D;
        float s = x[i];
        for (uint32_t j = (uint32_t)i + 1u; j < D; j++) {
            s = fmaf(-ri[j], x[j], s);
        }
        float v = s / ri[i];
        if (!isfinite(v)) return 1;
        x[i] = v;
    }
    return 0;
}

static bm_status stiff_integrate_one(const bm_ode_stiff_params *params,
                                     const float *y0, const float *sys_p,
                                     float *y1_out, uint32_t *acc_out,
                                     uint32_t *rej_out, uint32_t *stat_out)
{
    const uint32_t D = params->dim;
    const int use_fd = (params->flags & BM_ODE_FLAG_FD_JACOBIAN) != 0u;
    const float dir = (params->t1 >= params->t0) ? 1.0f : -1.0f;
    float p[4];
    memcpy(p, sys_p, 4u * sizeof(float));
    bm_status pst = validate_stiff_sys_p(params->system, p);
    if (pst != BM_OK) {
        *stat_out = (pst == BM_ERR_NONFINITE) ? BM_ODE_STATUS_NONFINITE
                                              : BM_ODE_STATUS_SINGULAR;
        return pst;
    }

    float y[BM_ODE_STIFF_MAX_DIM];
    for (uint32_t i = 0u; i < D; i++) {
        y[i] = y0[i];
        if (!isfinite(y[i])) {
            *stat_out = BM_ODE_STATUS_NONFINITE;
            return BM_ERR_NONFINITE;
        }
        if (fabsf(y[i]) > ODE_MAX_STATE_VAL) {
            *stat_out = BM_ODE_STATUS_SINGULAR;
            return BM_ERR_RANGE;
        }
    }

    float J[BM_ODE_STIFF_MAX_DIM * BM_ODE_STIFF_MAX_DIM];
    float M[BM_ODE_STIFF_MAX_DIM * BM_ODE_STIFF_MAX_DIM];
    uint32_t piv[BM_ODE_STIFF_MAX_DIM];
    float f0[BM_ODE_STIFF_MAX_DIM], ys[BM_ODE_STIFF_MAX_DIM];
    float rhs[BM_ODE_STIFF_MAX_DIM], ynew[BM_ODE_STIFF_MAX_DIM];
    float u[4][BM_ODE_STIFF_MAX_DIM];

    float t = params->t0;
    const float t1 = params->t1;
    float h = choose_init_step(params->t0, params->t1, params->h_init,
                               params->h_min, params->h_max);
    const float inv_d = 1.0f / (float)D;
    const uint32_t max_newt =
        params->newton_iters == 0u ? 6u : params->newton_iters;
    uint32_t n_acc = 0u, n_rej = 0u;
    uint32_t status = BM_ODE_STATUS_OK;
    bm_status ret = BM_OK;
    int prev_rej = 0;

    while (dir * (t1 - t) > 0.0f) {
        if (n_acc + n_rej >= params->max_steps) {
            status = BM_ODE_STATUS_MAX_STEPS;
            break;
        }
        float rem = dir * (t1 - t);
        int last_step = 0;
        float hs = h;
        if (hs >= rem) {
            hs = rem;
            last_step = 1;
        }
        float dh = dir * hs;

        stiff_eval_jac(params->system, D, use_fd, y, p, J);
        const float gam =
            (params->method == BM_ODE_STIFF_SDIRK34) ? SDIRK_GAM : ROS4_GAM;
        const float gh = gam * dh;
        int bad_j = 0;
        for (uint32_t i = 0u; i < D; i++) {
            for (uint32_t j = 0u; j < D; j++) {
                float v = ((i == j) ? 1.0f : 0.0f) - gh * J[i * D + j];
                if (!isfinite(v)) bad_j = 1;
                M[i * D + j] = v;
            }
        }
        if (bad_j) {
            status = BM_ODE_STATUS_NONFINITE;
            ret = BM_ERR_NONFINITE;
            break;
        }
        int lu_rc = stiff_lu_factor(D, M, piv);
        if (lu_rc == 1) {
            status = BM_ODE_STATUS_NONFINITE;
            ret = BM_ERR_NONFINITE;
            break;
        }
        if (lu_rc == 2) {
            n_rej++;
            float hn = hs * 0.5f;
            if (hn < params->h_min) {
                status = BM_ODE_STATUS_SINGULAR;
                ret = BM_ERR_RANGE;
                break;
            }
            h = hn;
            prev_rej = 1;
            continue;
        }

        float err2 = 0.0f;
        int step_bad = 0; // 1=nonfinite, 2=reject/retry

        if (params->method == BM_ODE_STIFF_ROS4) {
            // Stage 0
            stiff_eval_rhs(params->system, D, y, p, f0);
            for (uint32_t i = 0u; i < D; i++) rhs[i] = gh * f0[i];
            if (stiff_lu_solve(D, M, piv, rhs, u[0]) != 0) step_bad = 1;

            // Stage 1
            if (step_bad == 0) {
                for (uint32_t i = 0u; i < D; i++) {
                    ys[i] = fmaf(ROS4_A21, u[0][i], y[i]);
                    if (!isfinite(ys[i])) step_bad = 1;
                }
                if (step_bad == 0) {
                    stiff_eval_rhs(params->system, D, ys, p, f0);
                    for (uint32_t i = 0u; i < D; i++) {
                        rhs[i] = fmaf(ROS4_GC21, u[0][i], gh * f0[i]);
                    }
                    if (stiff_lu_solve(D, M, piv, rhs, u[1]) != 0) step_bad = 1;
                }
            }

            // Stage 2 (f0 reused by Stage 3!)
            if (step_bad == 0) {
                for (uint32_t i = 0u; i < D; i++) {
                    ys[i] =
                        fmaf(ROS4_A32, u[1][i], fmaf(ROS4_A31, u[0][i], y[i]));
                    if (!isfinite(ys[i])) step_bad = 1;
                }
                if (step_bad == 0) {
                    stiff_eval_rhs(params->system, D, ys, p, f0);
                    for (uint32_t i = 0u; i < D; i++) {
                        rhs[i] = fmaf(ROS4_GC32, u[1][i],
                                      fmaf(ROS4_GC31, u[0][i], gh * f0[i]));
                    }
                    if (stiff_lu_solve(D, M, piv, rhs, u[2]) != 0) step_bad = 1;
                }
            }

            // Stage 3 (reuses f0 from stage 2)
            if (step_bad == 0) {
                for (uint32_t i = 0u; i < D; i++) {
                    rhs[i] = fmaf(ROS4_GC43, u[2][i],
                                  fmaf(ROS4_GC42, u[1][i],
                                       fmaf(ROS4_GC41, u[0][i], gh * f0[i])));
                }
                if (stiff_lu_solve(D, M, piv, rhs, u[3]) != 0) step_bad = 1;
            }

            if (step_bad == 0) {
                for (uint32_t i = 0u; i < D; i++) {
                    float dy =
                        fmaf(ROS4_M[3], u[3][i],
                             fmaf(ROS4_M[2], u[2][i],
                                  fmaf(ROS4_M[1], u[1][i], ROS4_M[0] * u[0][i])));
                    float ei =
                        fmaf(ROS4_E[3], u[3][i],
                             fmaf(ROS4_E[2], u[2][i],
                                  fmaf(ROS4_E[1], u[1][i], ROS4_E[0] * u[0][i])));
                    ynew[i] = y[i] + dy;
                    if (!isfinite(ynew[i]) || !isfinite(ei)) {
                        step_bad = 1;
                        break;
                    }
                    if (fabsf(ynew[i]) > ODE_MAX_STATE_VAL) step_bad = 2;
                    float sc =
                        fmaf(params->rtol, fmaxf(fabsf(y[i]), fabsf(ynew[i])),
                             params->atol);
                    float r = ei / sc;
                    err2 = fmaf(r, r, err2);
                }
            }
        } else {
            // L-stable 3-stage stiffly-accurate SDIRK34 with simplified Newton.
            float ks[3][BM_ODE_STIFF_MAX_DIM];
            float base[BM_ODE_STIFF_MAX_DIM];
            float dz[BM_ODE_STIFF_MAX_DIM];
            for (int s = 0; s < 3 && step_bad == 0; s++) {
                for (uint32_t i = 0u; i < D; i++) {
                    float bi = y[i];
                    if (s == 1) bi = fmaf(dh * SDIRK_A21, ks[0][i], bi);
                    else if (s == 2) {
                        bi = fmaf(dh * SDIRK_B2, ks[1][i],
                                  fmaf(dh * SDIRK_B1, ks[0][i], bi));
                    }
                    base[i] = bi;
                    ys[i] = bi;
                }
                int conv = 0;
                float prev_nd = 1.0e30f;
                for (uint32_t it = 0u; it < max_newt; it++) {
                    stiff_eval_rhs(params->system, D, ys, p, f0);
                    for (uint32_t i = 0u; i < D; i++) {
                        rhs[i] = fmaf(gh, f0[i], base[i]) - ys[i];
                        if (!isfinite(rhs[i])) {
                            step_bad = 1;
                            break;
                        }
                    }
                    if (step_bad != 0) break;
                    if (stiff_lu_solve(D, M, piv, rhs, dz) != 0) {
                        step_bad = 1;
                        break;
                    }
                    float nd2 = 0.0f;
                    for (uint32_t i = 0u; i < D; i++) {
                        ys[i] += dz[i];
                        if (!isfinite(ys[i])) {
                            step_bad = 1;
                            break;
                        }
                        float sc = fmaf(params->rtol,
                                        fmaxf(fabsf(y[i]), fabsf(ys[i])),
                                        params->atol);
                        float r = dz[i] / sc;
                        nd2 = fmaf(r, r, nd2);
                    }
                    if (step_bad != 0) break;
                    float nd = sqrtf(nd2 * inv_d);
                    if (nd <= 0.1f) {
                        conv = 1;
                        break;
                    }
                    if (it > 0u && nd > 2.0f * prev_nd) break;
                    prev_nd = nd;
                }
                if (step_bad != 0) break;
                if (!conv) {
                    step_bad = 2;
                    break;
                }
                stiff_eval_rhs(params->system, D, ys, p, ks[s]);
                for (uint32_t i = 0u; i < D; i++) {
                    if (!isfinite(ks[s][i])) {
                        step_bad = 1;
                        break;
                    }
                }
            }
            if (step_bad == 0) {
                for (uint32_t i = 0u; i < D; i++) {
                    float dy = dh * fmaf(SDIRK_B3, ks[2][i],
                                         fmaf(SDIRK_B2, ks[1][i],
                                              SDIRK_B1 * ks[0][i]));
                    float ei = dh * fmaf(SDIRK_E3, ks[2][i],
                                         fmaf(SDIRK_E2, ks[1][i],
                                              SDIRK_E1 * ks[0][i]));
                    ynew[i] = y[i] + dy;
                    if (!isfinite(ynew[i]) || !isfinite(ei)) {
                        step_bad = 1;
                        break;
                    }
                    if (fabsf(ynew[i]) > ODE_MAX_STATE_VAL) step_bad = 2;
                    float sc =
                        fmaf(params->rtol, fmaxf(fabsf(y[i]), fabsf(ynew[i])),
                             params->atol);
                    float r = ei / sc;
                    err2 = fmaf(r, r, err2);
                }
            }
        }

        if (step_bad == 1 || !isfinite(err2)) {
            status = BM_ODE_STATUS_NONFINITE;
            ret = BM_ERR_NONFINITE;
            break;
        }
        if (step_bad == 2) {
            n_rej++;
            float hn = hs * 0.5f;
            if (hn < params->h_min && rem > params->h_min) {
                status = BM_ODE_STATUS_STEP_UNDERFLOW;
                ret = BM_ERR_RANGE;
                break;
            }
            h = hn < params->h_min ? params->h_min : hn;
            prev_rej = 1;
            continue;
        }

        float err = sqrtf(err2 * inv_d);
        const float ord_exp =
            (params->method == BM_ODE_STIFF_SDIRK34) ? (-1.0f / 3.0f) : -0.25f;
        if (err <= 1.0f) {
            t = last_step ? t1 : (t + dh);
            memcpy(y, ynew, D * sizeof(float));
            n_acc++;
            if (last_step) break;
            float em = err > 1.0e-4f ? err : 1.0e-4f;
            float fac = 0.9f * ode_pow_pos_f1(em, ord_exp);
            if (fac < 0.2f) fac = 0.2f;
            if (fac > 5.0f) fac = 5.0f;
            if (prev_rej && fac > 1.0f) fac = 1.0f;
            h = hs * fac;
            if (h > params->h_max) h = params->h_max;
            if (h < params->h_min) h = params->h_min;
            prev_rej = 0;
        } else {
            n_rej++;
            float fac = 0.9f * ode_pow_pos_f1(err, ord_exp);
            if (fac < 0.2f) fac = 0.2f;
            if (fac > 0.8f) fac = 0.8f;
            float hn = hs * fac;
            if (hn < params->h_min && rem > params->h_min) {
                status = BM_ODE_STATUS_STEP_UNDERFLOW;
                ret = BM_ERR_RANGE;
                break;
            }
            h = hn < params->h_min ? params->h_min : hn;
            prev_rej = 1;
        }
    }

    memcpy(y1_out, y, D * sizeof(float));
    *acc_out = n_acc;
    *rej_out = n_rej;
    *stat_out = status;
    return ret;
}

// 4-wide NEON 3x3 branchless partial-pivoted LU with mandatory +Inf pivot guard.
// Returns 0 if all 4 trajectories have finite, non-singular pivots; 1 otherwise.
static inline int neon_lu3_factor_v4(float32x4_t M[3][3], uint32x4_t sw01[1],
                                     uint32x4_t sw02[1], uint32x4_t sw12[1],
                                     float32x4_t inv_diag[3])
{
    const float32x4_t min_piv = vdupq_n_f32(ODE_MIN_PIVOT);
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    const float32x4_t ones = vdupq_n_f32(1.0f);

    // Check all 9 entries finite first so +Inf never silently slips past pivots.
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            uint32x4_t nf = vceqq_u32(
                vandq_u32(vreinterpretq_u32_f32(M[r][c]), exp_m), exp_m);
            if (vmaxvq_u32(nf) != 0u) return 1;
        }
    }

    // Column 0 partial pivot: swap row 0 with argmax(|M[0..2][0]|)
    float32x4_t a0 = vabsq_f32(M[0][0]);
    float32x4_t a1 = vabsq_f32(M[1][0]);
    float32x4_t a2 = vabsq_f32(M[2][0]);
    uint32x4_t m01 = vcgtq_f32(a1, a0);
    sw01[0] = m01;
    for (int c = 0; c < 3; c++) {
        float32x4_t r0 = M[0][c], r1 = M[1][c];
        M[0][c] = vbslq_f32(m01, r1, r0);
        M[1][c] = vbslq_f32(m01, r0, r1);
    }
    a0 = vabsq_f32(M[0][0]);
    uint32x4_t m02 = vcgtq_f32(a2, a0);
    sw02[0] = m02;
    for (int c = 0; c < 3; c++) {
        float32x4_t r0 = M[0][c], r2 = M[2][c];
        M[0][c] = vbslq_f32(m02, r2, r0);
        M[2][c] = vbslq_f32(m02, r0, r2);
    }

    // Pivot 0 guard: vcgtq_f32 returns TRUE for +Inf, so pair with exp_m check!
    float32x4_t dv0 = vabsq_f32(M[0][0]);
    uint32x4_t nf0 =
        vceqq_u32(vandq_u32(vreinterpretq_u32_f32(dv0), exp_m), exp_m);
    if (vminvq_u32(vcgtq_f32(dv0, min_piv)) == 0u || vmaxvq_u32(nf0) != 0u) {
        return 1;
    }
    inv_diag[0] = vdivq_f32(ones, M[0][0]);
    M[1][0] = vmulq_f32(M[1][0], inv_diag[0]);
    M[2][0] = vmulq_f32(M[2][0], inv_diag[0]);
    M[1][1] = vfmsq_f32(M[1][1], M[1][0], M[0][1]);
    M[1][2] = vfmsq_f32(M[1][2], M[1][0], M[0][2]);
    M[2][1] = vfmsq_f32(M[2][1], M[2][0], M[0][1]);
    M[2][2] = vfmsq_f32(M[2][2], M[2][0], M[0][2]);

    // Column 1 partial pivot
    uint32x4_t m12 = vcgtq_f32(vabsq_f32(M[2][1]), vabsq_f32(M[1][1]));
    sw12[0] = m12;
    for (int c = 0; c < 3; c++) {
        float32x4_t r1 = M[1][c], r2 = M[2][c];
        M[1][c] = vbslq_f32(m12, r2, r1);
        M[2][c] = vbslq_f32(m12, r1, r2);
    }

    // Pivot 1 guard (+Inf safe)
    float32x4_t dv1 = vabsq_f32(M[1][1]);
    uint32x4_t nf1 =
        vceqq_u32(vandq_u32(vreinterpretq_u32_f32(dv1), exp_m), exp_m);
    if (vminvq_u32(vcgtq_f32(dv1, min_piv)) == 0u || vmaxvq_u32(nf1) != 0u) {
        return 1;
    }
    inv_diag[1] = vdivq_f32(ones, M[1][1]);
    M[2][1] = vmulq_f32(M[2][1], inv_diag[1]);
    M[2][2] = vfmsq_f32(M[2][2], M[2][1], M[1][2]);

    // Pivot 2 guard (+Inf safe)
    float32x4_t dv2 = vabsq_f32(M[2][2]);
    uint32x4_t nf2 =
        vceqq_u32(vandq_u32(vreinterpretq_u32_f32(dv2), exp_m), exp_m);
    if (vminvq_u32(vcgtq_f32(dv2, min_piv)) == 0u || vmaxvq_u32(nf2) != 0u) {
        return 1;
    }
    inv_diag[2] = vdivq_f32(ones, M[2][2]);
    return 0;
}

static inline void neon_lu3_solve_v4(const float32x4_t M[3][3],
                                     uint32x4_t sw01, uint32x4_t sw02,
                                     uint32x4_t sw12,
                                     const float32x4_t inv_diag[3],
                                     const float32x4_t b[3], float32x4_t x[3])
{
    float32x4_t r0 = b[0], r1 = b[1], r2 = b[2];
    float32x4_t t0 = vbslq_f32(sw01, r1, r0);
    r1 = vbslq_f32(sw01, r0, r1);
    r0 = t0;
    t0 = vbslq_f32(sw02, r2, r0);
    r2 = vbslq_f32(sw02, r0, r2);
    r0 = t0;
    float32x4_t t1 = vbslq_f32(sw12, r2, r1);
    r2 = vbslq_f32(sw12, r1, r2);
    r1 = t1;

    // Forward substitution L y = P b
    r1 = vfmsq_f32(r1, M[1][0], r0);
    r2 = vfmsq_f32(vfmsq_f32(r2, M[2][0], r0), M[2][1], r1);

    // Back substitution U x = y
    x[2] = vmulq_f32(r2, inv_diag[2]);
    x[1] = vmulq_f32(vfmsq_f32(r1, M[1][2], x[2]), inv_diag[1]);
    x[0] = vmulq_f32(vfmsq_f32(vfmsq_f32(r0, M[0][2], x[2]), M[0][1], x[1]),
                     inv_diag[0]);
}

// 4-wide NEON ROS4 for Robertson chemical kinetics (dim=3, analytical J).
static bm_status stiff_ros4_robertson_group4_neon(
    const bm_ode_stiff_params *params, const float *y0_base,
    const float *sp_base, int shared_p, float *y1_base, uint32_t *acc4,
    uint32_t *rej4, uint32_t *stat4)
{
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    const float32x4_t max_st = vdupq_n_f32(ODE_MAX_STATE_VAL);
    float pv[3][4], yv[3][4];
    for (int g = 0; g < 4; g++) {
        const float *sp = shared_p ? sp_base : (sp_base + (size_t)g * 4u);
        if (validate_stiff_sys_p(BM_ODE_STIFF_ROBERTSON, sp) != BM_OK) {
            goto fallback;
        }
        pv[0][g] = sp[0];
        pv[1][g] = sp[1];
        pv[2][g] = sp[2];
        for (int d = 0; d < 3; d++) {
            float v = y0_base[(size_t)g * 3u + (uint32_t)d];
            if (!isfinite(v) || fabsf(v) > ODE_MAX_STATE_VAL) goto fallback;
            yv[d][g] = v;
        }
    }
    const float32x4_t k1 = vld1q_f32(pv[0]);
    const float32x4_t k2 = vld1q_f32(pv[1]);
    const float32x4_t k3 = vld1q_f32(pv[2]);
    float32x4_t y[3] = {vld1q_f32(yv[0]), vld1q_f32(yv[1]), vld1q_f32(yv[2])};

    const float dir = (params->t1 >= params->t0) ? 1.0f : -1.0f;
    const float t1 = params->t1;
    float h0 = choose_init_step(params->t0, params->t1, params->h_init,
                                params->h_min, params->h_max);
    float t_arr[4] = {params->t0, params->t0, params->t0, params->t0};
    float h_arr[4] = {h0, h0, h0, h0};
    uint32_t acc[4] = {0u, 0u, 0u, 0u};
    uint32_t rej[4] = {0u, 0u, 0u, 0u};
    uint32_t st[4] = {BM_ODE_STATUS_OK, BM_ODE_STATUS_OK, BM_ODE_STATUS_OK,
                      BM_ODE_STATUS_OK};
    int done[4] = {0, 0, 0, 0};
    int prev_rej[4] = {0, 0, 0, 0};
    int active_cnt = 4;

    while (active_cnt > 0) {
        float hs_arr[4], dh_arr[4];
        int last_arr[4] = {0, 0, 0, 0};
        for (int g = 0; g < 4; g++) {
            if (done[g]) {
                hs_arr[g] = 0.0f;
                dh_arr[g] = 0.0f;
                continue;
            }
            if (acc[g] + rej[g] >= params->max_steps) {
                st[g] = BM_ODE_STATUS_MAX_STEPS;
                done[g] = 1;
                active_cnt--;
                hs_arr[g] = 0.0f;
                dh_arr[g] = 0.0f;
                continue;
            }
            float rem = dir * (t1 - t_arr[g]);
            float hs = h_arr[g];
            if (hs >= rem) {
                hs = rem;
                last_arr[g] = 1;
            }
            hs_arr[g] = hs;
            dh_arr[g] = dir * hs;
        }
        if (active_cnt == 0) break;

        float32x4_t gh = vmulq_n_f32(vld1q_f32(dh_arr), ROS4_GAM);
        float32x4_t one = vdupq_n_f32(1.0f);
        float32x4_t zero = vdupq_n_f32(0.0f);
        float32x4_t k3y2 = vmulq_f32(k3, y[2]);
        float32x4_t k3y1 = vmulq_f32(k3, y[1]);
        float32x4_t t2k2y1 = vmulq_n_f32(vmulq_f32(k2, y[1]), 2.0f);

        float32x4_t M[3][3];
        M[0][0] = vfmaq_f32(one, gh, k1);
        M[0][1] = vnegq_f32(vmulq_f32(gh, k3y2));
        M[0][2] = vnegq_f32(vmulq_f32(gh, k3y1));
        M[1][0] = vnegq_f32(vmulq_f32(gh, k1));
        M[1][1] = vfmaq_f32(one, gh, vaddq_f32(k3y2, t2k2y1));
        M[1][2] = vmulq_f32(gh, k3y1);
        M[2][0] = zero;
        M[2][1] = vnegq_f32(vmulq_f32(gh, t2k2y1));
        M[2][2] = one;

        uint32x4_t sw01[1], sw02[1], sw12[1];
        float32x4_t inv_d[3];
        if (neon_lu3_factor_v4(M, sw01, sw02, sw12, inv_d) != 0) goto fallback;

        float32x4_t u[4][3], f[3], rhs[3], ys[3];

        // Stage 0
        {
            float32x4_t r1 = vmulq_f32(k1, y[0]);
            float32x4_t r2 = vmulq_f32(k2, vmulq_f32(y[1], y[1]));
            float32x4_t r3 = vmulq_f32(k3, vmulq_f32(y[1], y[2]));
            rhs[0] = vmulq_f32(gh, vsubq_f32(r3, r1));
            rhs[1] = vmulq_f32(gh, vsubq_f32(vsubq_f32(r1, r3), r2));
            rhs[2] = vmulq_f32(gh, r2);
            neon_lu3_solve_v4(M, sw01[0], sw02[0], sw12[0], inv_d, rhs, u[0]);
        }

        // Stage 1
        for (int d = 0; d < 3; d++) ys[d] = vfmaq_n_f32(y[d], u[0][d], ROS4_A21);
        {
            float32x4_t r1 = vmulq_f32(k1, ys[0]);
            float32x4_t r2 = vmulq_f32(k2, vmulq_f32(ys[1], ys[1]));
            float32x4_t r3 = vmulq_f32(k3, vmulq_f32(ys[1], ys[2]));
            rhs[0] = vfmaq_n_f32(vmulq_f32(gh, vsubq_f32(r3, r1)), u[0][0],
                                 ROS4_GC21);
            rhs[1] = vfmaq_n_f32(
                vmulq_f32(gh, vsubq_f32(vsubq_f32(r1, r3), r2)), u[0][1],
                ROS4_GC21);
            rhs[2] = vfmaq_n_f32(vmulq_f32(gh, r2), u[0][2], ROS4_GC21);
            neon_lu3_solve_v4(M, sw01[0], sw02[0], sw12[0], inv_d, rhs, u[1]);
        }

        // Stage 2 & Stage 3 (shared f evaluation)
        for (int d = 0; d < 3; d++) {
            ys[d] = vfmaq_n_f32(vfmaq_n_f32(y[d], u[0][d], ROS4_A31), u[1][d],
                                ROS4_A32);
        }
        {
            float32x4_t r1 = vmulq_f32(k1, ys[0]);
            float32x4_t r2 = vmulq_f32(k2, vmulq_f32(ys[1], ys[1]));
            float32x4_t r3 = vmulq_f32(k3, vmulq_f32(ys[1], ys[2]));
            f[0] = vmulq_f32(gh, vsubq_f32(r3, r1));
            f[1] = vmulq_f32(gh, vsubq_f32(vsubq_f32(r1, r3), r2));
            f[2] = vmulq_f32(gh, r2);
            for (int d = 0; d < 3; d++) {
                rhs[d] = vfmaq_n_f32(vfmaq_n_f32(f[d], u[0][d], ROS4_GC31),
                                     u[1][d], ROS4_GC32);
            }
            neon_lu3_solve_v4(M, sw01[0], sw02[0], sw12[0], inv_d, rhs, u[2]);
            for (int d = 0; d < 3; d++) {
                rhs[d] = vfmaq_n_f32(
                    vfmaq_n_f32(vfmaq_n_f32(f[d], u[0][d], ROS4_GC41), u[1][d],
                                ROS4_GC42),
                    u[2][d], ROS4_GC43);
            }
            neon_lu3_solve_v4(M, sw01[0], sw02[0], sw12[0], inv_d, rhs, u[3]);
        }

        float32x4_t ynew[3];
        float32x4_t err2 = vdupq_n_f32(0.0f);
        const float32x4_t v_atol = vdupq_n_f32(params->atol);
        for (int d = 0; d < 3; d++) {
            float32x4_t dy = vfmaq_n_f32(
                vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(u[0][d], ROS4_M[0]),
                                        u[1][d], ROS4_M[1]),
                            u[2][d], ROS4_M[2]),
                u[3][d], ROS4_M[3]);
            float32x4_t ei = vfmaq_n_f32(
                vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(u[0][d], ROS4_E[0]),
                                        u[1][d], ROS4_E[1]),
                            u[2][d], ROS4_E[2]),
                u[3][d], ROS4_E[3]);
            ynew[d] = vaddq_f32(y[d], dy);
            uint32x4_t nf = vceqq_u32(
                vandq_u32(vreinterpretq_u32_f32(ynew[d]), exp_m), exp_m);
            uint32x4_t ov = vcgtq_f32(vabsq_f32(ynew[d]), max_st);
            if (vmaxvq_u32(vorrq_u32(nf, ov)) != 0u) goto fallback;
            float32x4_t sc = vfmaq_n_f32(
                v_atol, vmaxq_f32(vabsq_f32(y[d]), vabsq_f32(ynew[d])),
                params->rtol);
            float32x4_t r = vdivq_f32(ei, sc);
            err2 = vfmaq_f32(err2, r, r);
        }
        uint32x4_t nf_e =
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(err2), exp_m), exp_m);
        if (vmaxvq_u32(nf_e) != 0u) goto fallback;
        float err_arr[4];
        vst1q_f32(err_arr, vsqrtq_f32(vmulq_n_f32(err2, 1.0f / 3.0f)));

        uint32_t acc_mask_arr[4] = {0u, 0u, 0u, 0u};
        for (int g = 0; g < 4; g++) {
            if (done[g]) continue;
            float err = err_arr[g];
            if (err <= 1.0f) {
                acc_mask_arr[g] = 0xffffffffu;
                t_arr[g] = last_arr[g] ? t1 : (t_arr[g] + dh_arr[g]);
                acc[g]++;
                if (last_arr[g]) {
                    done[g] = 1;
                    active_cnt--;
                    continue;
                }
                float em = err > 1.0e-4f ? err : 1.0e-4f;
                float fac = 0.9f * ode_pow_pos_f1(em, -0.25f);
                if (fac < 0.2f) fac = 0.2f;
                if (fac > 5.0f) fac = 5.0f;
                if (prev_rej[g] && fac > 1.0f) fac = 1.0f;
                float hn = hs_arr[g] * fac;
                if (hn > params->h_max) hn = params->h_max;
                if (hn < params->h_min) hn = params->h_min;
                h_arr[g] = hn;
                prev_rej[g] = 0;
            } else {
                rej[g]++;
                float fac = 0.9f * ode_pow_pos_f1(err, -0.25f);
                if (fac < 0.2f) fac = 0.2f;
                if (fac > 0.8f) fac = 0.8f;
                float hn = hs_arr[g] * fac;
                float rem = dir * (t1 - t_arr[g]);
                if (hn < params->h_min && rem > params->h_min) goto fallback;
                h_arr[g] = hn < params->h_min ? params->h_min : hn;
                prev_rej[g] = 1;
            }
        }
        uint32x4_t am = vld1q_u32(acc_mask_arr);
        for (int d = 0; d < 3; d++) y[d] = vbslq_f32(am, ynew[d], y[d]);
    }

    for (int d = 0; d < 3; d++) vst1q_f32(yv[d], y[d]);
    for (int g = 0; g < 4; g++) {
        for (int d = 0; d < 3; d++) y1_base[(size_t)g * 3u + (uint32_t)d] = yv[d][g];
        acc4[g] = acc[g];
        rej4[g] = rej[g];
        stat4[g] = st[g];
    }
    return BM_OK;

fallback: {
    bm_status worst = BM_OK;
    for (int g = 0; g < 4; g++) {
        const float *sp = shared_p ? sp_base : (sp_base + (size_t)g * 4u);
        bm_status s = stiff_integrate_one(params, y0_base + (size_t)g * 3u, sp,
                                          y1_base + (size_t)g * 3u, &acc4[g],
                                          &rej4[g], &stat4[g]);
        worst = merge_err(worst, s);
    }
    return worst;
}
}

typedef struct stiff_job {
    const bm_ode_stiff_params *params;
    const float *y0;
    const float *sys_params;
    float *y1_out;
    uint32_t *steps_out;
    uint32_t *rejects_out;
    uint32_t *status_out;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t n_threads;
    int err;
    uint64_t steps_sum[BM_ODE_MAX_THREADS];
    uint64_t rejects_sum[BM_ODE_MAX_THREADS];
    uint32_t conv_sum[BM_ODE_MAX_THREADS];
    uint32_t max_sum[BM_ODE_MAX_THREADS];
} stiff_job;

static void stiff_worker(void *ctx, uint32_t tid)
{
    stiff_job *j = (stiff_job *)ctx;
    const uint32_t n_threads = j->n_threads;
    const uint32_t total = j->b_end - j->b_start;
    const uint32_t lo =
        j->b_start + (uint32_t)(((uint64_t)total * tid) / n_threads);
    const uint32_t hi =
        j->b_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / n_threads);
    const uint32_t D = j->params->dim;
    const int shared_p = (j->params->flags & BM_ODE_FLAG_SHARED_PARAMS) != 0u;
    const int use_rob_neon4 =
        (j->params->system == BM_ODE_STIFF_ROBERTSON &&
         j->params->method == BM_ODE_STIFF_ROS4 &&
         (j->params->flags & BM_ODE_FLAG_FD_JACOBIAN) == 0u);

    uint64_t ssum = 0ull, rsum = 0ull;
    uint32_t csum = 0u, msum = 0u;
    uint32_t b = lo;

    if (use_rob_neon4) {
        for (; b + 4u <= hi; b += 4u) {
            uint32_t a4[4], r4[4], st4[4];
            const float *sp =
                shared_p ? j->sys_params : (j->sys_params + (size_t)b * 4u);
            bm_status st = stiff_ros4_robertson_group4_neon(
                j->params, j->y0 + (size_t)b * 3u, sp, shared_p,
                j->y1_out + (size_t)b * 3u, a4, r4, st4);
            atomic_record_err(&j->err, st);
            for (int g = 0; g < 4; g++) {
                uint32_t idx = b + (uint32_t)g;
                if (j->steps_out != NULL) j->steps_out[idx] = a4[g];
                if (j->rejects_out != NULL) j->rejects_out[idx] = r4[g];
                if (j->status_out != NULL) j->status_out[idx] = st4[g];
                ssum += a4[g];
                rsum += r4[g];
                if (st4[g] == BM_ODE_STATUS_OK) csum++;
                else if (st4[g] == BM_ODE_STATUS_MAX_STEPS) msum++;
            }
        }
    }

    for (; b < hi; b++) {
        uint32_t a = 0u, r = 0u, s_code = 0u;
        const float *sp =
            shared_p ? j->sys_params : (j->sys_params + (size_t)b * 4u);
        bm_status st = stiff_integrate_one(j->params, j->y0 + (size_t)b * D, sp,
                                           j->y1_out + (size_t)b * D, &a, &r,
                                           &s_code);
        atomic_record_err(&j->err, st);
        if (j->steps_out != NULL) j->steps_out[b] = a;
        if (j->rejects_out != NULL) j->rejects_out[b] = r;
        if (j->status_out != NULL) j->status_out[b] = s_code;
        ssum += a;
        rsum += r;
        if (s_code == BM_ODE_STATUS_OK) csum++;
        else if (s_code == BM_ODE_STATUS_MAX_STEPS) msum++;
    }

    j->steps_sum[tid] = ssum;
    j->rejects_sum[tid] = rsum;
    j->conv_sum[tid] = csum;
    j->max_sum[tid] = msum;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_ode_stiff_range(
    const float *y0, const float *sys_params, float *y1_out,
    uint32_t *steps_out, uint32_t *rejects_out, uint32_t *status_out,
    const bm_ode_stiff_params *params, uint32_t b_start, uint32_t b_end,
    uint64_t *steps_sum_out, uint64_t *rejects_sum_out, uint32_t *conv_sum_out,
    uint32_t *max_sum_out)
{
    if (b_start >= b_end) {
        if (steps_sum_out) *steps_sum_out = 0ull;
        if (rejects_sum_out) *rejects_sum_out = 0ull;
        if (conv_sum_out) *conv_sum_out = 0u;
        if (max_sum_out) *max_sum_out = 0u;
        return BM_OK;
    }
    stiff_job job;
    memset(&job, 0, sizeof job);
    job.params = params;
    job.y0 = y0;
    job.sys_params = sys_params;
    job.y1_out = y1_out;
    job.steps_out = steps_out;
    job.rejects_out = rejects_out;
    job.status_out = status_out;
    job.b_start = b_start;
    job.b_end = b_end;

    uint32_t nt = resolve_threads(params->threads, b_end - b_start, 8u);
    job.n_threads = nt;
    if (nt <= 1u) {
        stiff_worker(&job, 0u);
    } else {
        bm_sme_pool_run(stiff_worker, &job, nt);
    }
    uint64_t ss = 0ull, rs = 0ull;
    uint32_t cs = 0u, ms = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        ss += job.steps_sum[t];
        rs += job.rejects_sum[t];
        cs += job.conv_sum[t];
        ms += job.max_sum[t];
    }
    if (steps_sum_out) *steps_sum_out = ss;
    if (rejects_sum_out) *rejects_sum_out = rs;
    if (conv_sum_out) *conv_sum_out = cs;
    if (max_sum_out) *max_sum_out = ms;
    return (bm_status)__atomic_load_n(&job.err, __ATOMIC_RELAXED);
}

bm_status bm_cpu_ode_stiff_f32(const float *y0, const float *sys_params,
                               float *y1_out, uint32_t *steps_out,
                               uint32_t *rejects_out, uint32_t *status_out,
                               const bm_ode_stiff_params *params,
                               bm_ode_info *info)
{
    bm_status st = bm_ode_stiff_params_check(params);
    if (st != BM_OK) return st;
    if (y0 == NULL || sys_params == NULL || y1_out == NULL) return BM_ERR_ARG;

    const size_t B = (size_t)params->batch;
    const size_t D = (size_t)params->dim;
    size_t y_b = 0u, u_b = 0u, sp_b = 0u;
    size_t n_sp = (params->flags & BM_ODE_FLAG_SHARED_PARAMS) ? 4u : B * 4u;
    if (mul_ov_sz(B * D, sizeof(float), &y_b) ||
        mul_ov_sz(B, sizeof(uint32_t), &u_b) ||
        mul_ov_sz(n_sp, sizeof(float), &sp_b)) {
        return BM_ERR_RANGE;
    }
    if (ptrs_partial_overlap(y1_out, y0, y_b)) return BM_ERR_ARG;
    const void *outs[4] = {y1_out, steps_out, rejects_out, status_out};
    const size_t olens[4] = {y_b, steps_out ? u_b : 0u, rejects_out ? u_b : 0u,
                             status_out ? u_b : 0u};
    const void *ins[2] = {y0, sys_params};
    const size_t ilens[2] = {y_b, sp_b};
    for (int i = 0; i < 4; i++) {
        for (int k = i + 1; k < 4; k++) {
            if (ptrs_overlap(outs[i], olens[i], outs[k], olens[k])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < 2; k++) {
            if (i == 0 && k == 0) continue;
            if (ptrs_overlap(outs[i], olens[i], ins[k], ilens[k])) {
                return BM_ERR_ARG;
            }
        }
    }

    uint64_t ss = 0ull, rs = 0ull;
    uint32_t cs = 0u, ms = 0u;
    st = bm_cpu_ode_stiff_range(y0, sys_params, y1_out, steps_out, rejects_out,
                                status_out, params, 0u, params->batch, &ss, &rs,
                                &cs, &ms);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_batch = params->batch;
        info->total_steps = ss;
        info->total_rejects = rs;
        info->converged_count = cs;
        info->max_steps_count = ms;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 3: O(1)-Memory Continuous Adjoint Neural-ODE (10-Core NEON)
// ---------------------------------------------------------------------------

// NEON matrix-vector y[rows] = A[rows, cols] * x[cols] + bias[rows] (4-wide dot)
static inline void neon_gemv_bias(uint32_t rows, uint32_t cols, const float *A,
                                  const float *x, const float *bias,
                                  float *out)
{
    for (uint32_t r = 0u; r < rows; r++) {
        const float *ar = A + (size_t)r * cols;
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint32_t c = 0u;
        for (; c + 4u <= cols; c += 4u) {
            acc = vfmaq_f32(acc, vld1q_f32(ar + c), vld1q_f32(x + c));
        }
        float s = vaddvq_f32(acc) + (bias != NULL ? bias[r] : 0.0f);
        for (; c < cols; c++) s = fmaf(ar[c], x[c], s);
        out[r] = s;
    }
}

// NEON transposed matrix-vector out[cols] = scale * A^T * x[rows]
static inline void neon_gemv_trans(uint32_t rows, uint32_t cols, const float *A,
                                   const float *x, float scale, float *out)
{
    memset(out, 0, cols * sizeof(float));
    for (uint32_t r = 0u; r < rows; r++) {
        const float *ar = A + (size_t)r * cols;
        const float xr = scale * x[r];
        uint32_t c = 0u;
        for (; c + 4u <= cols; c += 4u) {
            float32x4_t ov = vld1q_f32(out + c);
            vst1q_f32(out + c, vfmaq_n_f32(ov, vld1q_f32(ar + c), xr));
        }
        for (; c < cols; c++) out[c] = fmaf(xr, ar[c], out[c]);
    }
}

static inline void adjoint_fwd_eval(uint32_t D, uint32_t H, float t,
                                    const float *z, const float *w1,
                                    const float *wt, const float *b1,
                                    const float *w2, const float *b2,
                                    float *h_act, float *fz)
{
    for (uint32_t j = 0u; j < H; j++) {
        const float *row = w1 + (size_t)j * D;
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint32_t c = 0u;
        for (; c + 4u <= D; c += 4u) {
            acc = vfmaq_f32(acc, vld1q_f32(row + c), vld1q_f32(z + c));
        }
        float s = vaddvq_f32(acc) + fmaf(wt[j], t, b1[j]);
        for (; c < D; c++) s = fmaf(row[c], z[c], s);
        h_act[j] = s;
    }
    uint32_t j = 0u;
    for (; j + 4u <= H; j += 4u) {
        vst1q_f32(h_act + j, ode_tanh_v4(vld1q_f32(h_act + j)));
    }
    for (; j < H; j++) h_act[j] = ode_tanh_f1(h_act[j]);
    neon_gemv_bias(D, H, w2, h_act, b2, fz);
}

static inline void adjoint_aug_eval(
    uint32_t D, uint32_t H, float t, float w_stage, const float *z,
    const float *a, const float *w1, const float *wt, const float *b1,
    const float *w2, const float *b2, float *h_act, float *du, float *fz,
    float *fa, double *dw1, double *dwt, double *db1, double *dw2, double *db2)
{
    adjoint_fwd_eval(D, H, t, z, w1, wt, b1, w2, b2, h_act, fz);
    // dh = W2^T * a, du = dh * (1 - h^2)
    neon_gemv_trans(D, H, w2, a, 1.0f, du);
    uint32_t j = 0u;
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; j + 4u <= H; j += 4u) {
        float32x4_t hv = vld1q_f32(h_act + j);
        float32x4_t d = vld1q_f32(du + j);
        vst1q_f32(du + j, vmulq_f32(d, vfmsq_f32(one, hv, hv)));
    }
    for (; j < H; j++) du[j] *= (1.0f - h_act[j] * h_act[j]);
    // fa = -W1^T * du
    neon_gemv_trans(H, D, w1, du, -1.0f, fa);

    // Parameter gradient accumulation in double (exact O(1) activation memory)
    const double ws = (double)w_stage;
    const double wst = ws * (double)t;
    for (uint32_t i = 0u; i < D; i++) {
        const double ai = ws * (double)a[i];
        db2[i] += ai;
        double *row = dw2 + (size_t)i * H;
        for (uint32_t k = 0u; k < H; k++) row[k] += ai * (double)h_act[k];
    }
    for (uint32_t k = 0u; k < H; k++) {
        const double duk = (double)du[k];
        db1[k] += ws * duk;
        dwt[k] += wst * duk;
        const double sdu = ws * duk;
        double *row = dw1 + (size_t)k * D;
        for (uint32_t i = 0u; i < D; i++) row[i] += sdu * (double)z[i];
    }
}

typedef struct adjoint_job {
    const bm_ode_adjoint_params *params;
    const float *z0;
    const float *target;
    const float *weights;
    float *z1_out;
    float *dz0_out;
    double *dw_threads; // [n_threads, P]
    double loss_sum[BM_ODE_MAX_THREADS];
    size_t n_params;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t n_threads;
    int err;
} adjoint_job;

static void adjoint_worker(void *ctx, uint32_t tid)
{
    adjoint_job *j = (adjoint_job *)ctx;
    const uint32_t n_threads = j->n_threads;
    const uint32_t total = j->b_end - j->b_start;
    const uint32_t lo =
        j->b_start + (uint32_t)(((uint64_t)total * tid) / n_threads);
    const uint32_t hi =
        j->b_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / n_threads);
    const uint32_t D = j->params->dim;
    const uint32_t H = j->params->hidden_dim;
    const uint32_t N = j->params->n_steps;
    const float dt = (j->params->t1 - j->params->t0) / (float)N;
    const float inv_bd =
        1.0f / ((float)j->params->batch * (float)j->params->dim);

    const float *w1 = j->weights;
    const float *wt = w1 + (size_t)H * D;
    const float *b1 = wt + H;
    const float *w2 = b1 + H;
    const float *b2 = w2 + (size_t)D * H;

    double *dw_base = j->dw_threads + (size_t)tid * j->n_params;
    memset(dw_base, 0, j->n_params * sizeof(double));
    double *dw1 = dw_base;
    double *dwt = dw1 + (size_t)H * D;
    double *db1 = dwt + H;
    double *dw2 = db1 + H;
    double *db2 = dw2 + (size_t)D * H;

    float z[BM_ODE_ADJOINT_MAX_DIM], a[BM_ODE_ADJOINT_MAX_DIM];
    float zt[BM_ODE_ADJOINT_MAX_DIM], at[BM_ODE_ADJOINT_MAX_DIM];
    float kz1[BM_ODE_ADJOINT_MAX_DIM], kz2[BM_ODE_ADJOINT_MAX_DIM],
        kz3[BM_ODE_ADJOINT_MAX_DIM], kz4[BM_ODE_ADJOINT_MAX_DIM];
    float ka1[BM_ODE_ADJOINT_MAX_DIM], ka2[BM_ODE_ADJOINT_MAX_DIM],
        ka3[BM_ODE_ADJOINT_MAX_DIM], ka4[BM_ODE_ADJOINT_MAX_DIM];
    float h_act[BM_ODE_ADJOINT_MAX_HIDDEN], du[BM_ODE_ADJOINT_MAX_HIDDEN];

    double local_loss = 0.0;
    for (uint32_t b = lo; b < hi; b++) {
        const float *zb0 = j->z0 + (size_t)b * D;
        const float *tgt = j->target + (size_t)b * D;
        int bad = 0;
        for (uint32_t i = 0u; i < D; i++) {
            z[i] = zb0[i];
            if (!isfinite(z[i]) || !isfinite(tgt[i])) {
                bad = 1;
                break;
            }
            if (fabsf(z[i]) > ODE_MAX_STATE_VAL ||
                fabsf(tgt[i]) > ODE_MAX_STATE_VAL) {
                bad = 2;
            }
        }
        if (bad != 0) {
            atomic_record_err(&j->err,
                              bad == 1 ? BM_ERR_NONFINITE : BM_ERR_RANGE);
            continue;
        }

        // Forward pass: O(1) activation memory (no trajectory tape)
        for (uint32_t st = 0u; st < N; st++) {
            float t = fmaf((float)st, dt, j->params->t0);
            if (j->params->scheme == BM_ODE_ADJOINT_RK4) {
                adjoint_fwd_eval(D, H, t, z, w1, wt, b1, w2, b2, h_act, kz1);
                for (uint32_t i = 0u; i < D; i++)
                    zt[i] = fmaf(0.5f * dt, kz1[i], z[i]);
                adjoint_fwd_eval(D, H, t + 0.5f * dt, zt, w1, wt, b1, w2, b2,
                                 h_act, kz2);
                for (uint32_t i = 0u; i < D; i++)
                    zt[i] = fmaf(0.5f * dt, kz2[i], z[i]);
                adjoint_fwd_eval(D, H, t + 0.5f * dt, zt, w1, wt, b1, w2, b2,
                                 h_act, kz3);
                for (uint32_t i = 0u; i < D; i++)
                    zt[i] = fmaf(dt, kz3[i], z[i]);
                adjoint_fwd_eval(D, H, t + dt, zt, w1, wt, b1, w2, b2, h_act,
                                 kz4);
                const float dt6 = dt * (1.0f / 6.0f);
                for (uint32_t i = 0u; i < D; i++) {
                    z[i] = fmaf(dt6,
                                kz1[i] + 2.0f * (kz2[i] + kz3[i]) + kz4[i],
                                z[i]);
                }
            } else {
                adjoint_fwd_eval(D, H, t, z, w1, wt, b1, w2, b2, h_act, kz1);
                for (uint32_t i = 0u; i < D; i++)
                    zt[i] = fmaf(0.5f * dt, kz1[i], z[i]);
                adjoint_fwd_eval(D, H, t + 0.5f * dt, zt, w1, wt, b1, w2, b2,
                                 h_act, kz2);
                for (uint32_t i = 0u; i < D; i++)
                    z[i] = fmaf(dt, kz2[i], z[i]);
            }
        }

        for (uint32_t i = 0u; i < D; i++) {
            if (!isfinite(z[i])) {
                bad = 1;
                break;
            }
            if (fabsf(z[i]) > ODE_MAX_STATE_VAL) bad = 2;
        }
        if (bad != 0) {
            atomic_record_err(&j->err,
                              bad == 1 ? BM_ERR_NONFINITE : BM_ERR_RANGE);
            continue;
        }

        float *z1b = j->z1_out + (size_t)b * D;
        double sample_loss = 0.0;
        for (uint32_t i = 0u; i < D; i++) {
            z1b[i] = z[i];
            float diff = z[i] - tgt[i];
            sample_loss += 0.5 * (double)diff * (double)diff;
            a[i] = diff * inv_bd;
        }
        local_loss += sample_loss * (double)inv_bd;

        // Backward augmented adjoint pass from t1 down to t0 (step -dt)
        const float h_bwd = -dt;
        for (int st = (int)N - 1; st >= 0; st--) {
            float t_hi = fmaf((float)(st + 1), dt, j->params->t0);
            float t_mid = fmaf((float)st + 0.5f, dt, j->params->t0);
            float t_lo = fmaf((float)st, dt, j->params->t0);
            if (j->params->scheme == BM_ODE_ADJOINT_RK4) {
                const float dt6 = dt * (1.0f / 6.0f);
                const float dt3 = dt * (1.0f / 3.0f);
                adjoint_aug_eval(D, H, t_hi, dt6, z, a, w1, wt, b1, w2, b2,
                                 h_act, du, kz1, ka1, dw1, dwt, db1, dw2, db2);
                for (uint32_t i = 0u; i < D; i++) {
                    zt[i] = fmaf(0.5f * h_bwd, kz1[i], z[i]);
                    at[i] = fmaf(0.5f * h_bwd, ka1[i], a[i]);
                }
                adjoint_aug_eval(D, H, t_mid, dt3, zt, at, w1, wt, b1, w2, b2,
                                 h_act, du, kz2, ka2, dw1, dwt, db1, dw2, db2);
                for (uint32_t i = 0u; i < D; i++) {
                    zt[i] = fmaf(0.5f * h_bwd, kz2[i], z[i]);
                    at[i] = fmaf(0.5f * h_bwd, ka2[i], a[i]);
                }
                adjoint_aug_eval(D, H, t_mid, dt3, zt, at, w1, wt, b1, w2, b2,
                                 h_act, du, kz3, ka3, dw1, dwt, db1, dw2, db2);
                for (uint32_t i = 0u; i < D; i++) {
                    zt[i] = fmaf(h_bwd, kz3[i], z[i]);
                    at[i] = fmaf(h_bwd, ka3[i], a[i]);
                }
                adjoint_aug_eval(D, H, t_lo, dt6, zt, at, w1, wt, b1, w2, b2,
                                 h_act, du, kz4, ka4, dw1, dwt, db1, dw2, db2);
                const float hb6 = h_bwd * (1.0f / 6.0f);
                for (uint32_t i = 0u; i < D; i++) {
                    z[i] = fmaf(hb6,
                                kz1[i] + 2.0f * (kz2[i] + kz3[i]) + kz4[i],
                                z[i]);
                    a[i] = fmaf(hb6,
                                ka1[i] + 2.0f * (ka2[i] + ka3[i]) + ka4[i],
                                a[i]);
                }
            } else {
                // Midpoint: evaluate k1 at t_hi (weight 0 for grad, step half),
                // then evaluate k2 at t_mid (weight dt for grad, full step).
                adjoint_aug_eval(D, H, t_hi, 0.0f, z, a, w1, wt, b1, w2, b2,
                                 h_act, du, kz1, ka1, dw1, dwt, db1, dw2, db2);
                for (uint32_t i = 0u; i < D; i++) {
                    zt[i] = fmaf(0.5f * h_bwd, kz1[i], z[i]);
                    at[i] = fmaf(0.5f * h_bwd, ka1[i], a[i]);
                }
                adjoint_aug_eval(D, H, t_mid, dt, zt, at, w1, wt, b1, w2, b2,
                                 h_act, du, kz2, ka2, dw1, dwt, db1, dw2, db2);
                for (uint32_t i = 0u; i < D; i++) {
                    z[i] = fmaf(h_bwd, kz2[i], z[i]);
                    a[i] = fmaf(h_bwd, ka2[i], a[i]);
                }
            }
        }

        for (uint32_t i = 0u; i < D; i++) {
            if (!isfinite(a[i])) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
                break;
            }
        }
        if (j->dz0_out != NULL) {
            memcpy(j->dz0_out + (size_t)b * D, a, D * sizeof(float));
        }
    }
    j->loss_sum[tid] = local_loss;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_ode_adjoint_range(
    const float *z0, const float *target, const float *weights, float *z1_out,
    float *dz0_out, double *dweights_sum_f64, double *loss_sum_f64,
    const bm_ode_adjoint_params *params, uint32_t b_start, uint32_t b_end)
{
    const size_t P = bm_ode_mlp_weight_count(params->dim, params->hidden_dim);
    if (b_start >= b_end) {
        if (dweights_sum_f64) memset(dweights_sum_f64, 0, P * sizeof(double));
        if (loss_sum_f64) *loss_sum_f64 = 0.0;
        return BM_OK;
    }
    for (size_t i = 0u; i < P; i++) {
        if (!isfinite(weights[i])) return BM_ERR_NONFINITE;
        if (fabsf(weights[i]) > ODE_MAX_PARAM_VAL) return BM_ERR_RANGE;
    }

    uint32_t nt = resolve_threads(params->threads, b_end - b_start, 4u);
    size_t sc_bytes = 0u;
    if (mul_ov_sz((size_t)nt * P, sizeof(double), &sc_bytes)) {
        return BM_ERR_RANGE;
    }
    int sc_slot = -1;
    double *dw_threads = (double *)ode_scratch_borrow(sc_bytes, &sc_slot);
    if (dw_threads == NULL) return BM_ERR_MEMORY;

    adjoint_job job;
    memset(&job, 0, sizeof job);
    job.params = params;
    job.z0 = z0;
    job.target = target;
    job.weights = weights;
    job.z1_out = z1_out;
    job.dz0_out = dz0_out;
    job.dw_threads = dw_threads;
    job.n_params = P;
    job.b_start = b_start;
    job.b_end = b_end;

    job.n_threads = nt;
    if (nt <= 1u) {
        adjoint_worker(&job, 0u);
    } else {
        bm_sme_pool_run(adjoint_worker, &job, nt);
    }

    bm_status err = (bm_status)__atomic_load_n(&job.err, __ATOMIC_RELAXED);
    if (err == BM_OK) {
        double lsum = 0.0;
        for (uint32_t t = 0u; t < nt; t++) lsum += job.loss_sum[t];
        if (!isfinite(lsum)) err = BM_ERR_NONFINITE;
        if (loss_sum_f64) *loss_sum_f64 = lsum;
        if (dweights_sum_f64 != NULL) {
            for (size_t k = 0u; k < P; k++) {
                double s = 0.0;
                for (uint32_t t = 0u; t < nt; t++) {
                    s += dw_threads[(size_t)t * P + k];
                }
                if (!isfinite(s)) err = BM_ERR_NONFINITE;
                dweights_sum_f64[k] = s;
            }
        }
    }
    ode_scratch_release(sc_slot, dw_threads);
    return err;
}

bm_status bm_cpu_ode_adjoint_f32(const float *z0, const float *target,
                                 const float *weights, float *z1_out,
                                 float *dz0_out, float *dweights_out,
                                 float *loss_out,
                                 const bm_ode_adjoint_params *params,
                                 bm_ode_info *info)
{
    bm_status st = bm_ode_adjoint_params_check(params);
    if (st != BM_OK) return st;
    if (z0 == NULL || target == NULL || weights == NULL || z1_out == NULL ||
        dweights_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t B = (size_t)params->batch;
    const size_t D = (size_t)params->dim;
    const size_t P = bm_ode_mlp_weight_count(params->dim, params->hidden_dim);
    size_t z_b = 0u, w_b = 0u;
    if (P == 0u || mul_ov_sz(B * D, sizeof(float), &z_b) ||
        mul_ov_sz(P, sizeof(float), &w_b)) {
        return BM_ERR_RANGE;
    }

    const void *outs[4] = {z1_out, dz0_out, dweights_out, loss_out};
    const size_t olens[4] = {z_b, dz0_out ? z_b : 0u, w_b,
                             loss_out ? sizeof(float) : 0u};
    const void *ins[3] = {z0, target, weights};
    const size_t ilens[3] = {z_b, z_b, w_b};
    for (int i = 0; i < 4; i++) {
        for (int k = i + 1; k < 4; k++) {
            if (ptrs_overlap(outs[i], olens[i], outs[k], olens[k])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < 3; k++) {
            if (ptrs_overlap(outs[i], olens[i], ins[k], ilens[k])) {
                return BM_ERR_ARG;
            }
        }
    }

    int sc_slot = -1;
    double *dw64 = (double *)ode_scratch_borrow(P * sizeof(double), &sc_slot);
    if (dw64 == NULL) return BM_ERR_MEMORY;
    double lsum = 0.0;
    st = bm_cpu_ode_adjoint_range(z0, target, weights, z1_out, dz0_out, dw64,
                                  &lsum, params, 0u, params->batch);
    if (st == BM_OK) {
        for (size_t k = 0u; k < P; k++) dweights_out[k] = (float)dw64[k];
        if (loss_out != NULL) *loss_out = (float)lsum;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_batch = params->batch;
            info->mean_loss = lsum;
        }
    }
    ode_scratch_release(sc_slot, dw64);
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 4: Zero-Materialization Batched Antithetic Milstein / EM SDE Engine
// ---------------------------------------------------------------------------

static inline bm_status validate_sde_sys_p(bm_ode_sde_system sys,
                                           const float p[4])
{
    for (uint32_t k = 0u; k < 4u; k++) {
        if (!isfinite(p[k])) return BM_ERR_NONFINITE;
        if (fabsf(p[k]) > ODE_MAX_PARAM_VAL) return BM_ERR_RANGE;
    }
    switch (sys) {
    case BM_ODE_SDE_GBM:
        if (p[1] < 0.0f || p[2] < 0.0f) return BM_ERR_RANGE;
        break;
    case BM_ODE_SDE_OU:
        if (p[0] <= 0.0f || p[2] < 0.0f || p[3] < 0.0f) return BM_ERR_RANGE;
        break;
    case BM_ODE_SDE_CIR:
        if (p[0] <= 0.0f || p[1] <= 0.0f || p[2] < 0.0f || p[3] < 0.0f) {
            return BM_ERR_RANGE;
        }
        break;
    case BM_ODE_SDE_LANGEVIN:
        if (p[1] < 1.0e-6f || p[2] < 0.0f || p[3] < 0.0f ||
            !isfinite(1.0f / p[1])) {
            return BM_ERR_RANGE;
        }
        break;
    case BM_ODE_SDE_FLOW_SDE:
        if (p[0] <= 0.0f || p[1] < p[0] || p[3] < 1.0e-6f ||
            !isfinite(1.0f / p[3])) {
            return BM_ERR_RANGE;
        }
        break;
    }
    return BM_OK;
}

static inline void sde_step_scalar(bm_ode_sde_system sys,
                                   bm_ode_sde_scheme scheme, uint32_t D,
                                   float t, float dt, float sdt,
                                   const float p[4], float *x, const float *z)
{
    const float inv_d = 1.0f / (float)D;
    float mean_x = 0.0f;
    if (sys == BM_ODE_SDE_GBM && p[2] != 0.0f) {
        for (uint32_t d = 0u; d < D; d++) mean_x += x[d];
        mean_x *= inv_d;
    } else if (sys == BM_ODE_SDE_CIR && p[3] != 0.0f) {
        for (uint32_t d = 0u; d < D; d++) mean_x += fmaxf(x[d], 0.0f);
        mean_x *= inv_d;
    }

    float x_prev[BM_ODE_SDE_MAX_DIM];
    if ((sys == BM_ODE_SDE_OU && p[3] != 0.0f) ||
        (sys == BM_ODE_SDE_LANGEVIN && p[3] != 0.0f)) {
        memcpy(x_prev, x, D * sizeof(float));
    }

    switch (sys) {
    case BM_ODE_SDE_GBM: {
        const float mu = p[0], sig = p[1], kc = p[2];
        const float half_s2 = 0.5f * sig * sig;
        for (uint32_t d = 0u; d < D; d++) {
            float xi = x[d];
            float dw = sdt * z[d];
            float drift = mu * xi + kc * (mean_x - xi);
            float xn = fmaf(drift, dt, xi) + sig * xi * dw;
            if (scheme == BM_ODE_SDE_MILSTEIN) {
                xn = fmaf(half_s2 * xi, fmaf(dw, dw, -dt), xn);
            }
            x[d] = xn;
        }
        break;
    }
    case BM_ODE_SDE_OU: {
        const float th = p[0], mb = p[1], sig = p[2], kc = p[3];
        for (uint32_t d = 0u; d < D; d++) {
            float xi = x[d];
            float cpl = kc != 0.0f ? (x_prev[(d + 1u) % D] - xi) : 0.0f;
            float drift = th * (mb - xi) + kc * cpl;
            x[d] = fmaf(drift, dt, xi) + sig * sdt * z[d];
        }
        break;
    }
    case BM_ODE_SDE_CIR: {
        const float kap = p[0], th = p[1], sig = p[2], kc = p[3];
        const float q_s2 = 0.25f * sig * sig;
        for (uint32_t d = 0u; d < D; d++) {
            float xp = fmaxf(x[d], 0.0f);
            float dw = sdt * z[d];
            float drift = kap * (th - xp) + kc * (mean_x - xp);
            float xn = fmaf(drift, dt, x[d]) + sig * sqrtf(xp) * dw;
            if (scheme == BM_ODE_SDE_MILSTEIN) {
                xn = fmaf(q_s2, fmaf(dw, dw, -dt), xn);
            }
            x[d] = fmaxf(xn, 0.0f);
        }
        break;
    }
    case BM_ODE_SDE_LANGEVIN: {
        const float a2 = p[0] * p[0], inv_g = 1.0f / p[1], sig = p[2],
                    kc = p[3];
        for (uint32_t d = 0u; d < D; d++) {
            float xi = x[d];
            float cpl = 0.0f;
            if (kc != 0.0f && D > 1u) {
                cpl = x_prev[(d + 1u) % D] + x_prev[(d + D - 1u) % D] -
                      2.0f * xi;
            }
            float drift = -inv_g * xi * (xi * xi - a2) + kc * cpl;
            x[d] = fmaf(drift, dt, xi) + sig * sdt * z[d];
        }
        break;
    }
    case BM_ODE_SDE_FLOW_SDE: {
        const float bmin = p[0], bmax = p[1], m_tgt = p[2], s_tgt = p[3];
        float s_rev = 1.0f - t;
        if (s_rev < 0.0f) s_rev = 0.0f;
        if (s_rev > 1.0f) s_rev = 1.0f;
        float beta = bmin + (bmax - bmin) * s_rev;
        float int_b = bmin * s_rev + 0.5f * (bmax - bmin) * s_rev * s_rev;
        float abar = ode_exp_f1(-int_b);
        float var_t = fmaxf(abar * s_tgt * s_tgt + (1.0f - abar), 1.0e-4f);
        float inv_v = 1.0f / var_t;
        float mean_t = sqrtf(abar) * m_tgt;
        float g_s = sqrtf(beta) * sdt;
        for (uint32_t d = 0u; d < D; d++) {
            float xi = x[d];
            float score = -(xi - mean_t) * inv_v;
            float drift = 0.5f * beta * xi + beta * score;
            x[d] = fmaf(drift, dt, xi) + g_s * z[d];
        }
        break;
    }
    }
}

// 4-wide NEON vectorized SDE step for GBM/OU/CIR (fast paths across 4 paths).
static inline void sde_step_v4(bm_ode_sde_system sys, bm_ode_sde_scheme scheme,
                               uint32_t D, float dt, float sdt,
                               const float p[4], float32x4_t x[BM_ODE_SDE_MAX_DIM],
                               const float32x4_t z[BM_ODE_SDE_MAX_DIM])
{
    const float inv_d = 1.0f / (float)D;
    if (sys == BM_ODE_SDE_GBM) {
        const float mu = p[0], sig = p[1], kc = p[2];
        const float half_s2 = 0.5f * sig * sig;
        float32x4_t mean_x = vdupq_n_f32(0.0f);
        if (kc != 0.0f) {
            for (uint32_t d = 0u; d < D; d++) mean_x = vaddq_f32(mean_x, x[d]);
            mean_x = vmulq_n_f32(mean_x, inv_d);
        }
        for (uint32_t d = 0u; d < D; d++) {
            float32x4_t xi = x[d];
            float32x4_t dw = vmulq_n_f32(z[d], sdt);
            float32x4_t drift = vmulq_n_f32(xi, mu);
            if (kc != 0.0f) {
                drift = vfmaq_n_f32(drift, vsubq_f32(mean_x, xi), kc);
            }
            float32x4_t xn = vfmaq_n_f32(xi, drift, dt);
            xn = vfmaq_f32(xn, vmulq_n_f32(xi, sig), dw);
            if (scheme == BM_ODE_SDE_MILSTEIN) {
                float32x4_t dw2_dt = vfmsq_f32(vdupq_n_f32(-dt), vnegq_f32(dw), dw);
                xn = vfmaq_f32(xn, vmulq_n_f32(xi, half_s2), dw2_dt);
            }
            x[d] = xn;
        }
    } else if (sys == BM_ODE_SDE_OU) {
        const float th = p[0], mb = p[1], sig = p[2], kc = p[3];
        float32x4_t xp[BM_ODE_SDE_MAX_DIM];
        if (kc != 0.0f) {
            for (uint32_t d = 0u; d < D; d++) xp[d] = x[d];
        }
        const float32x4_t v_mb = vdupq_n_f32(mb);
        for (uint32_t d = 0u; d < D; d++) {
            float32x4_t xi = x[d];
            float32x4_t drift = vmulq_n_f32(vsubq_f32(v_mb, xi), th);
            if (kc != 0.0f) {
                drift = vfmaq_n_f32(drift, vsubq_f32(xp[(d + 1u) % D], xi), kc);
            }
            x[d] = vfmaq_n_f32(vfmaq_n_f32(xi, drift, dt), z[d], sig * sdt);
        }
    } else if (sys == BM_ODE_SDE_CIR) {
        const float kap = p[0], th = p[1], sig = p[2], kc = p[3];
        const float q_s2 = 0.25f * sig * sig;
        const float32x4_t zero = vdupq_n_f32(0.0f);
        const float32x4_t v_th = vdupq_n_f32(th);
        float32x4_t mean_x = vdupq_n_f32(0.0f);
        if (kc != 0.0f) {
            for (uint32_t d = 0u; d < D; d++) {
                mean_x = vaddq_f32(mean_x, vmaxq_f32(x[d], zero));
            }
            mean_x = vmulq_n_f32(mean_x, inv_d);
        }
        for (uint32_t d = 0u; d < D; d++) {
            float32x4_t xp = vmaxq_f32(x[d], zero);
            float32x4_t dw = vmulq_n_f32(z[d], sdt);
            float32x4_t drift = vmulq_n_f32(vsubq_f32(v_th, xp), kap);
            if (kc != 0.0f) {
                drift = vfmaq_n_f32(drift, vsubq_f32(mean_x, xp), kc);
            }
            float32x4_t xn = vfmaq_n_f32(x[d], drift, dt);
            xn = vfmaq_f32(xn, vmulq_n_f32(vsqrtq_f32(xp), sig), dw);
            if (scheme == BM_ODE_SDE_MILSTEIN) {
                float32x4_t dw2_dt = vsubq_f32(vmulq_f32(dw, dw), vdupq_n_f32(dt));
                xn = vfmaq_n_f32(xn, dw2_dt, q_s2);
            }
            x[d] = vmaxq_f32(xn, zero);
        }
    }
}

typedef struct sde_job {
    const bm_ode_sde_params *params;
    const float *x0;
    const float *sys_params;
    float *x_out;
    uint32_t p_start;
    uint32_t p_end;
    uint32_t n_threads;
    int err;
    double sum_dx[BM_ODE_MAX_THREADS][BM_ODE_SDE_MAX_DIM];
    double sum_dxdx[BM_ODE_MAX_THREADS][BM_ODE_SDE_MAX_DIM * BM_ODE_SDE_MAX_DIM];
} sde_job;

static void sde_worker(void *ctx, uint32_t tid)
{
    sde_job *j = (sde_job *)ctx;
    const uint32_t n_threads = j->n_threads;
    const uint32_t D = j->params->dim;
    const uint32_t N = j->params->n_steps;
    const int anti = (j->params->flags & BM_ODE_FLAG_ANTITHETIC) != 0u;
    const uint32_t n_groups =
        anti ? ((j->p_end - j->p_start) >> 1) : (j->p_end - j->p_start);
    const uint32_t u_lo = (uint32_t)(((uint64_t)n_groups * tid) / n_threads);
    const uint32_t u_hi =
        (uint32_t)(((uint64_t)n_groups * (tid + 1u)) / n_threads);
    const uint32_t base_u = anti ? (j->p_start >> 1) : j->p_start;

    const float dt = (j->params->t1 - j->params->t0) / (float)N;
    const float sdt = sqrtf(dt);
    const uint32_t k0 = (uint32_t)j->params->seed;
    const uint32_t k1 = (uint32_t)(j->params->seed >> 32);
    const uint32_t n_chunks = (D + 3u) >> 2;
    const int fast_v4 = (j->params->system == BM_ODE_SDE_GBM ||
                         j->params->system == BM_ODE_SDE_OU ||
                         j->params->system == BM_ODE_SDE_CIR);

    double *ldx = j->sum_dx[tid];
    double *ldxdx = j->sum_dxdx[tid];
    memset(ldx, 0, D * sizeof(double));
    memset(ldxdx, 0, (size_t)D * D * sizeof(double));

    uint32_t u = u_lo;
    if (fast_v4) {
        const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
        const float32x4_t max_st = vdupq_n_f32(ODE_MAX_STATE_VAL);
        for (; u + 4u <= u_hi; u += 4u) {
            const uint32_t g0 = base_u + u;
            const uint32_t idx_arr[4] = {g0, g0 + 1u, g0 + 2u, g0 + 3u};
            const uint32x4_t c0 = vld1q_u32(idx_arr);
            float32x4_t xp[BM_ODE_SDE_MAX_DIM], xm[BM_ODE_SDE_MAX_DIM];
            float32x4_t zv[BM_ODE_SDE_MAX_DIM], zm[BM_ODE_SDE_MAX_DIM];
            for (uint32_t d = 0u; d < D; d++) {
                xp[d] = vdupq_n_f32(j->x0[d]);
                xm[d] = xp[d];
            }
            for (uint32_t step = 0u; step < N; step++) {
                const uint32x4_t c1 = vdupq_n_u32(step);
                for (uint32_t ch = 0u; ch < n_chunks; ch++) {
                    float32x4_t n4[4];
                    ode_philox_normals4_v4(c0, c1, ch, k0, k1, n4);
                    for (uint32_t r = 0u; r < 4u && ch * 4u + r < D; r++) {
                        uint32_t d = ch * 4u + r;
                        zv[d] = n4[r];
                        if (anti) zm[d] = vnegq_f32(n4[r]);
                    }
                }
                sde_step_v4(j->params->system, j->params->scheme, D, dt, sdt,
                            j->sys_params, xp, zv);
                if (anti) {
                    sde_step_v4(j->params->system, j->params->scheme, D, dt,
                                sdt, j->sys_params, xm, zm);
                }
            }

            float sp[BM_ODE_SDE_MAX_DIM][4], sm[BM_ODE_SDE_MAX_DIM][4];
            int bad = 0;
            for (uint32_t d = 0u; d < D; d++) {
                uint32x4_t nfp = vceqq_u32(
                    vandq_u32(vreinterpretq_u32_f32(xp[d]), exp_m), exp_m);
                uint32x4_t ovp = vcgtq_f32(vabsq_f32(xp[d]), max_st);
                if (vmaxvq_u32(nfp) != 0u) bad = 1;
                else if (vmaxvq_u32(ovp) != 0u && bad == 0) bad = 2;
                vst1q_f32(sp[d], xp[d]);
                if (anti) {
                    uint32x4_t nfm = vceqq_u32(
                        vandq_u32(vreinterpretq_u32_f32(xm[d]), exp_m), exp_m);
                    uint32x4_t ovm = vcgtq_f32(vabsq_f32(xm[d]), max_st);
                    if (vmaxvq_u32(nfm) != 0u) bad = 1;
                    else if (vmaxvq_u32(ovm) != 0u && bad == 0) bad = 2;
                    vst1q_f32(sm[d], xm[d]);
                }
            }
            if (bad != 0) {
                atomic_record_err(&j->err,
                                  bad == 1 ? BM_ERR_NONFINITE : BM_ERR_RANGE);
                continue;
            }
            for (int g = 0; g < 4; g++) {
                uint32_t pid0 = anti ? ((g0 + (uint32_t)g) * 2u)
                                     : (g0 + (uint32_t)g);
                double dxp[BM_ODE_SDE_MAX_DIM];
                for (uint32_t d = 0u; d < D; d++) {
                    if (j->x_out != NULL) {
                        j->x_out[(size_t)pid0 * D + d] = sp[d][g];
                    }
                    dxp[d] = (double)sp[d][g] - (double)j->x0[d];
                    ldx[d] += dxp[d];
                }
                for (uint32_t a = 0u; a < D; a++) {
                    for (uint32_t b = 0u; b < D; b++) {
                        ldxdx[a * D + b] += dxp[a] * dxp[b];
                    }
                }
                if (anti) {
                    uint32_t pid1 = pid0 + 1u;
                    double dxm[BM_ODE_SDE_MAX_DIM];
                    for (uint32_t d = 0u; d < D; d++) {
                        if (j->x_out != NULL) {
                            j->x_out[(size_t)pid1 * D + d] = sm[d][g];
                        }
                        dxm[d] = (double)sm[d][g] - (double)j->x0[d];
                        ldx[d] += dxm[d];
                    }
                    for (uint32_t a = 0u; a < D; a++) {
                        for (uint32_t b = 0u; b < D; b++) {
                            ldxdx[a * D + b] += dxm[a] * dxm[b];
                        }
                    }
                }
            }
        }
    }

    for (; u < u_hi; u++) {
        const uint32_t g_idx = base_u + u;
        float xp[BM_ODE_SDE_MAX_DIM], xm[BM_ODE_SDE_MAX_DIM];
        float zp[BM_ODE_SDE_MAX_DIM], zm[BM_ODE_SDE_MAX_DIM];
        memcpy(xp, j->x0, D * sizeof(float));
        if (anti) memcpy(xm, j->x0, D * sizeof(float));
        for (uint32_t step = 0u; step < N; step++) {
            float t = fmaf((float)step, dt, j->params->t0);
            for (uint32_t ch = 0u; ch < n_chunks; ch++) {
                float n4[4];
                ode_philox_normals4_f1(g_idx, step, ch, k0, k1, n4);
                for (uint32_t r = 0u; r < 4u && ch * 4u + r < D; r++) {
                    uint32_t d = ch * 4u + r;
                    zp[d] = n4[r];
                    if (anti) zm[d] = -n4[r];
                }
            }
            sde_step_scalar(j->params->system, j->params->scheme, D, t, dt, sdt,
                            j->sys_params, xp, zp);
            if (anti) {
                sde_step_scalar(j->params->system, j->params->scheme, D, t, dt,
                                sdt, j->sys_params, xm, zm);
            }
        }
        int bad = 0;
        for (uint32_t d = 0u; d < D; d++) {
            if (!isfinite(xp[d]) || (anti && !isfinite(xm[d]))) {
                bad = 1;
                break;
            }
            if (fabsf(xp[d]) > ODE_MAX_STATE_VAL ||
                (anti && fabsf(xm[d]) > ODE_MAX_STATE_VAL)) {
                bad = 2;
            }
        }
        if (bad != 0) {
            atomic_record_err(&j->err,
                              bad == 1 ? BM_ERR_NONFINITE : BM_ERR_RANGE);
            continue;
        }
        uint32_t pid0 = anti ? (g_idx * 2u) : g_idx;
        double dxp[BM_ODE_SDE_MAX_DIM];
        for (uint32_t d = 0u; d < D; d++) {
            if (j->x_out != NULL) j->x_out[(size_t)pid0 * D + d] = xp[d];
            dxp[d] = (double)xp[d] - (double)j->x0[d];
            ldx[d] += dxp[d];
        }
        for (uint32_t a = 0u; a < D; a++) {
            for (uint32_t b = 0u; b < D; b++) {
                ldxdx[a * D + b] += dxp[a] * dxp[b];
            }
        }
        if (anti) {
            uint32_t pid1 = pid0 + 1u;
            double dxm[BM_ODE_SDE_MAX_DIM];
            for (uint32_t d = 0u; d < D; d++) {
                if (j->x_out != NULL) j->x_out[(size_t)pid1 * D + d] = xm[d];
                dxm[d] = (double)xm[d] - (double)j->x0[d];
                ldx[d] += dxm[d];
            }
            for (uint32_t a = 0u; a < D; a++) {
                for (uint32_t b = 0u; b < D; b++) {
                    ldxdx[a * D + b] += dxm[a] * dxm[b];
                }
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_ode_sde_range(
    const float *x0, const float *sys_params, float *x_out,
    double *sum_dx_f64, double *sum_dxdx_f64, const bm_ode_sde_params *params,
    uint32_t p_start, uint32_t p_end)
{
    const uint32_t D = params->dim;
    if (p_start >= p_end) {
        if (sum_dx_f64) memset(sum_dx_f64, 0, D * sizeof(double));
        if (sum_dxdx_f64) memset(sum_dxdx_f64, 0, (size_t)D * D * sizeof(double));
        return BM_OK;
    }
    bm_status pst = validate_sde_sys_p(params->system, sys_params);
    if (pst != BM_OK) return pst;
    for (uint32_t d = 0u; d < D; d++) {
        if (!isfinite(x0[d])) return BM_ERR_NONFINITE;
        if (fabsf(x0[d]) > ODE_MAX_STATE_VAL) return BM_ERR_RANGE;
    }

    sde_job job;
    memset(&job, 0, sizeof job);
    job.params = params;
    job.x0 = x0;
    job.sys_params = sys_params;
    job.x_out = x_out;
    job.p_start = p_start;
    job.p_end = p_end;

    const int anti = (params->flags & BM_ODE_FLAG_ANTITHETIC) != 0u;
    const uint32_t n_work = anti ? ((p_end - p_start) >> 1) : (p_end - p_start);
    uint32_t nt = resolve_threads(params->threads, n_work, 64u);
    job.n_threads = nt;
    if (nt <= 1u) {
        sde_worker(&job, 0u);
    } else {
        bm_sme_pool_run(sde_worker, &job, nt);
    }

    bm_status err = (bm_status)__atomic_load_n(&job.err, __ATOMIC_RELAXED);
    if (err == BM_OK) {
        if (sum_dx_f64 != NULL) {
            for (uint32_t d = 0u; d < D; d++) {
                double s = 0.0;
                for (uint32_t t = 0u; t < nt; t++) s += job.sum_dx[t][d];
                sum_dx_f64[d] = s;
            }
        }
        if (sum_dxdx_f64 != NULL) {
            for (uint32_t k = 0u; k < D * D; k++) {
                double s = 0.0;
                for (uint32_t t = 0u; t < nt; t++) s += job.sum_dxdx[t][k];
                sum_dxdx_f64[k] = s;
            }
        }
    }
    return err;
}

bm_status bm_cpu_ode_sde_f32(const float *x0, const float *sys_params,
                             float *x_out, float *mean_out, float *cov_out,
                             const bm_ode_sde_params *params,
                             bm_ode_info *info)
{
    bm_status st = bm_ode_sde_params_check(params);
    if (st != BM_OK) return st;
    if (x0 == NULL || sys_params == NULL || mean_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t N = (size_t)params->n_paths;
    const size_t D = (size_t)params->dim;
    size_t x_b = 0u;
    const size_t m_b = D * sizeof(float);
    const size_t c_b = D * D * sizeof(float);
    const size_t sp_b = 4u * sizeof(float);
    if (x_out != NULL && mul_ov_sz(N * D, sizeof(float), &x_b)) {
        return BM_ERR_RANGE;
    }

    const void *outs[3] = {x_out, mean_out, cov_out};
    const size_t olens[3] = {x_out ? x_b : 0u, m_b, cov_out ? c_b : 0u};
    const void *ins[2] = {x0, sys_params};
    const size_t ilens[2] = {m_b, sp_b};
    for (int i = 0; i < 3; i++) {
        for (int k = i + 1; k < 3; k++) {
            if (ptrs_overlap(outs[i], olens[i], outs[k], olens[k])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < 2; k++) {
            if (ptrs_overlap(outs[i], olens[i], ins[k], ilens[k])) {
                return BM_ERR_ARG;
            }
        }
    }

    double sum_dx[BM_ODE_SDE_MAX_DIM];
    double sum_dxdx[BM_ODE_SDE_MAX_DIM * BM_ODE_SDE_MAX_DIM];
    st = bm_cpu_ode_sde_range(x0, sys_params, x_out, sum_dx, sum_dxdx, params,
                              0u, params->n_paths);
    if (st == BM_OK) {
        const double inv_n = 1.0 / (double)params->n_paths;
        double mdx[BM_ODE_SDE_MAX_DIM];
        for (uint32_t d = 0u; d < params->dim; d++) {
            mdx[d] = sum_dx[d] * inv_n;
            mean_out[d] = (float)((double)x0[d] + mdx[d]);
        }
        if (cov_out != NULL) {
            for (uint32_t a = 0u; a < params->dim; a++) {
                for (uint32_t b = 0u; b < params->dim; b++) {
                    double cv =
                        sum_dxdx[a * params->dim + b] * inv_n - mdx[a] * mdx[b];
                    if (a == b && cv < 0.0) cv = 0.0;
                    cov_out[a * params->dim + b] = (float)cv;
                }
            }
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_batch = params->n_paths;
        }
    }
    return st;
}
