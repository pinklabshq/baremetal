// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>
#include <baremetal/train.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON ML training and optimization engine.
// All reductions, softmax statistics, inner products, and nonlinearities
// accumulate strictly in float32 before a single final cast to output dtype.

static pthread_once_t train_p_cores_once = PTHREAD_ONCE_INIT;
static uint32_t train_cached_p_cores = 1u;

static void detect_p_cores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_TRAIN_MAX_THREADS) {
        cores = BM_TRAIN_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    train_cached_p_cores = cores;
}

static uint32_t get_p_cores(void)
{
    pthread_once(&train_p_cores_once, detect_p_cores);
    return train_cached_p_cores;
}

// 4-slot mutex-protected reusable CPU scratch cache freed at library unload.
#define TRAIN_CPU_SCRATCH_SLOTS 4u
#define TRAIN_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)

typedef struct train_cpu_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} train_cpu_scratch_slot;

static pthread_mutex_t g_train_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static train_cpu_scratch_slot g_train_scratch[TRAIN_CPU_SCRATCH_SLOTS];

static void *cpu_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    if (bytes <= TRAIN_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_train_scratch_lock);
        for (uint32_t i = 0u; i < TRAIN_CPU_SCRATCH_SLOTS; i++) {
            if (!g_train_scratch[i].in_use) {
                if (g_train_scratch[i].cap < bytes) {
                    size_t new_cap = bytes < 262144u ? 262144u : bytes;
                    void *np = realloc(g_train_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_train_scratch_lock);
                        return NULL;
                    }
                    g_train_scratch[i].ptr = np;
                    g_train_scratch[i].cap = new_cap;
                }
                g_train_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_train_scratch[i].ptr;
                pthread_mutex_unlock(&g_train_scratch_lock);
                return res;
            }
        }
        pthread_mutex_unlock(&g_train_scratch_lock);
    }
    return malloc(bytes);
}

static void cpu_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_train_scratch_lock);
        g_train_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_train_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_train_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_train_scratch_lock);
    for (uint32_t i = 0u; i < TRAIN_CPU_SCRATCH_SLOTS; i++) {
        free(g_train_scratch[i].ptr);
        g_train_scratch[i].ptr = NULL;
        g_train_scratch[i].cap = 0u;
        g_train_scratch[i].in_use = 0;
    }
    pthread_mutex_unlock(&g_train_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Overlap, and Descriptor Validation Helpers
// ---------------------------------------------------------------------------

static int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0u && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static int mul_size_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static int ranges_overlap(const void *a, size_t a_bytes, const void *b,
                          size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    if (ua < ub) {
        return (ub - ua) < a_bytes;
    }
    return (ua - ub) < b_bytes;
}

static int partial_overlap(const void *a, size_t a_bytes, const void *b,
                           size_t b_bytes)
{
    return a != b && ranges_overlap(a, a_bytes, b, b_bytes);
}

static int valid_dtype(bm_train_dtype dt)
{
    return dt == BM_TRAIN_F32 || dt == BM_TRAIN_F16;
}

size_t bm_train_dtype_bytes(bm_train_dtype dtype)
{
    switch (dtype) {
    case BM_TRAIN_F32:
        return 4u;
    case BM_TRAIN_F16:
        return 2u;
    default:
        return 0u;
    }
}

bm_status bm_train_xent_desc_check(const bm_train_xent_desc *desc)
{
    if (desc == NULL || !valid_dtype(desc->dtype)) {
        return BM_ERR_ARG;
    }
    if (desc->rows == 0u || desc->vocab == 0u) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->label_smoothing) || desc->label_smoothing < 0.0f ||
        desc->label_smoothing >= 1.0f) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->grad_scale)) {
        return BM_ERR_ARG;
    }
    size_t n = 0u, bytes = 0u;
    if (mul_size_ovf((size_t)desc->rows, (size_t)desc->vocab, &n) ||
        mul_size_ovf(n, bm_train_dtype_bytes(desc->dtype), &bytes)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status adamw_hyper_check(const bm_train_adamw_desc *desc,
                                   int require_count)
{
    if (desc == NULL || !valid_dtype(desc->grad_dtype)) {
        return BM_ERR_ARG;
    }
    if (require_count && desc->count == 0u) {
        return BM_ERR_RANGE;
    }
    if (desc->step == 0u) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->lr) || desc->lr < 0.0f || !isfinite(desc->beta1) ||
        desc->beta1 < 0.0f || desc->beta1 >= 1.0f || !isfinite(desc->beta2) ||
        desc->beta2 < 0.0f || desc->beta2 >= 1.0f || !isfinite(desc->eps) ||
        desc->eps <= 0.0f || !isfinite(desc->weight_decay) ||
        desc->weight_decay < 0.0f || !isfinite(desc->grad_scale)) {
        return BM_ERR_RANGE;
    }
    double bc1 = 1.0 - pow((double)desc->beta1, (double)desc->step);
    double bc2 = 1.0 - pow((double)desc->beta2, (double)desc->step);
    if (!(bc1 > 0.0) || !(bc2 > 0.0) || !isfinite(1.0 / bc1) ||
        !isfinite(1.0 / bc2)) {
        return BM_ERR_RANGE;
    }
    if (require_count) {
        uint64_t bytes = 0u;
        if (desc->count > (uint64_t)SIZE_MAX / sizeof(float) ||
            mul_u64_ovf(desc->count, sizeof(float), &bytes)) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_train_adamw_desc_check(const bm_train_adamw_desc *desc)
{
    return adamw_hyper_check(desc, 1);
}

bm_status bm_train_sdpa_desc_check(const bm_train_sdpa_desc *desc)
{
    if (desc == NULL || !valid_dtype(desc->dtype)) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->heads_q == 0u || desc->heads_kv == 0u ||
        desc->seq_q == 0u || desc->seq_kv == 0u) {
        return BM_ERR_RANGE;
    }
    if (desc->heads_q < desc->heads_kv ||
        (desc->heads_q % desc->heads_kv) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->head_dim != 64u && desc->head_dim != 128u) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!isfinite(desc->scale) || desc->scale <= 0.0f) {
        return BM_ERR_RANGE;
    }
    if (desc->causal != 0 && desc->seq_kv < desc->seq_q) {
        return BM_ERR_RANGE;
    }
    size_t eb = bm_train_dtype_bytes(desc->dtype);
    size_t t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
    if (mul_size_ovf((size_t)desc->batch, (size_t)desc->heads_q, &t0) ||
        mul_size_ovf(t0, (size_t)desc->seq_q, &t1) ||
        mul_size_ovf(t1, (size_t)desc->head_dim, &t2) ||
        mul_size_ovf(t2, eb, &t3)) {
        return BM_ERR_RANGE;
    }
    if (mul_size_ovf(t1, sizeof(float), &t3)) {
        return BM_ERR_RANGE;
    }
    if (mul_size_ovf((size_t)desc->batch, (size_t)desc->heads_kv, &t0) ||
        mul_size_ovf(t0, (size_t)desc->seq_kv, &t1) ||
        mul_size_ovf(t1, (size_t)desc->head_dim, &t2) ||
        mul_size_ovf(t2, eb, &t3)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_train_rmsnorm_desc_check(const bm_train_rmsnorm_desc *desc)
{
    if (desc == NULL || !valid_dtype(desc->dtype)) {
        return BM_ERR_ARG;
    }
    if (desc->rows == 0u || desc->dim == 0u || !isfinite(desc->eps) ||
        desc->eps <= 0.0f) {
        return BM_ERR_RANGE;
    }
    size_t n = 0u, bytes = 0u;
    if (mul_size_ovf((size_t)desc->rows, (size_t)desc->dim, &n) ||
        mul_size_ovf(n, bm_train_dtype_bytes(desc->dtype), &bytes)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_train_swiglu_desc_check(const bm_train_swiglu_desc *desc)
{
    if (desc == NULL || !valid_dtype(desc->dtype)) {
        return BM_ERR_ARG;
    }
    if (desc->count == 0u) {
        return BM_ERR_RANGE;
    }
    size_t eb = bm_train_dtype_bytes(desc->dtype);
    if (desc->count > (uint64_t)(SIZE_MAX / eb)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static uint32_t choose_threads(uint32_t requested, uint64_t items,
                               uint64_t work_bytes, uint64_t min_par_bytes)
{
    if (items <= 1u || requested == 1u) {
        return 1u;
    }
    uint32_t max_t = get_p_cores();
    uint32_t t;
    if (requested == 0u) {
        if (work_bytes < min_par_bytes) {
            return 1u;
        }
        t = max_t;
    } else {
        t = requested < max_t ? requested : max_t;
    }
    if ((uint64_t)t > items) {
        t = (uint32_t)items;
    }
    return t > 0u ? t : 1u;
}

// ---------------------------------------------------------------------------
// Scalar and NEON FP16 Conversions & <= 1 ULP NEON expf4
// ---------------------------------------------------------------------------

static inline float f16_u16_to_f32(uint16_t bits)
{
    float16_t h;
    memcpy(&h, &bits, sizeof h);
    return (float)h;
}

static inline uint16_t f32_to_f16_u16(float v)
{
    float16_t h = (float16_t)v;
    uint16_t bits;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}

static inline void load8_f16_to_f32(const uint16_t *p, float32x4_t *v0,
                                    float32x4_t *v1)
{
    float16x8_t h = vld1q_f16((const float16_t *)p);
    *v0 = vcvt_f32_f16(vget_low_f16(h));
    *v1 = vcvt_f32_f16(vget_high_f16(h));
}

static inline void store8_f32_to_f16(uint16_t *p, float32x4_t v0,
                                     float32x4_t v1)
{
    float16x8_t h = vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1));
    vst1q_f16((float16_t *)p, h);
}

// Cody-Waite 38-bit reduction + degree-6 Estrin minimax polynomial with
// split-exponent scaling (<= 1 ULP across [-104, +88.7]).
static inline float32x4_t neon_expf4(float32x4_t x)
{
    const float32x4_t lo = vdupq_n_f32(-104.0f);
    const float32x4_t hi = vdupq_n_f32(88.72283935546875f);
    x = vmaxq_f32(vminq_f32(x, hi), lo);

    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187045e-6f);

    float32x4_t n = vrndnq_f32(vmulq_f32(x, inv_ln2));
    float32x4_t r = vfmsq_f32(x, n, ln2_hi);
    r = vfmsq_f32(r, n, ln2_lo);

    const float32x4_t c1 = vdupq_n_f32(1.0f);
    const float32x4_t c2 = vdupq_n_f32(0.5f);
    const float32x4_t c3 = vdupq_n_f32(0.1666666716337204f);
    const float32x4_t c4 = vdupq_n_f32(0.0416666641831398f);
    const float32x4_t c5 = vdupq_n_f32(0.0083333672955632f);
    const float32x4_t c6 = vdupq_n_f32(0.0013889660825953f);

    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p01 = vfmaq_f32(c1, r, c1);
    float32x4_t p23 = vfmaq_f32(c2, r, c3);
    float32x4_t p45 = vfmaq_f32(c4, r, c5);
    float32x4_t poly = vfmaq_f32(p45, r2, c6);
    poly = vfmaq_f32(p23, r2, poly);
    poly = vfmaq_f32(p01, r2, poly);

    int32x4_t ni = vcvtq_s32_f32(n);
    int32x4_t n1 = vshrq_n_s32(ni, 1);
    int32x4_t n2 = vsubq_s32(ni, n1);
    float32x4_t s1 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(n1, vdupq_n_s32(127)), 23));
    float32x4_t s2 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(n2, vdupq_n_s32(127)), 23));
    return vmulq_f32(vmulq_f32(poly, s1), s2);
}

// ---------------------------------------------------------------------------
// 1. Fused Online Cross-Entropy Loss + Backward Gradient
// ---------------------------------------------------------------------------

typedef struct xent_cpu_ctx {
    const void *logits;
    const int32_t *targets;
    float *loss_out;
    void *dlogits;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t vocab;
    int32_t ignore_index;
    float label_smoothing;
    float grad_scale;
    bm_train_dtype dtype;
    uint32_t parts;
    double part_sum[BM_TRAIN_MAX_THREADS];
    uint32_t part_active[BM_TRAIN_MAX_THREADS];
    _Atomic int err;
} xent_cpu_ctx;

static void xent_row_f32(const float *row_in, float *row_out, uint32_t vocab,
                         uint32_t y, float ls, float gscale, float *loss_slot)
{
    const uint32_t tile = 256u;
    float m = -INFINITY;
    float s = 0.0f;
    double sum_x = 0.0;
    const int use_ls = (ls > 0.0f);

    for (uint32_t t0 = 0u; t0 < vocab; t0 += tile) {
        uint32_t t1 = t0 + tile;
        if (t1 > vocab) {
            t1 = vocab;
        }
        float32x4_t m0 = vdupq_n_f32(-INFINITY);
        float32x4_t m1 = vdupq_n_f32(-INFINITY);
        float32x4_t m2 = vdupq_n_f32(-INFINITY);
        float32x4_t m3 = vdupq_n_f32(-INFINITY);
        float32x4_t sx0 = vdupq_n_f32(0.0f);
        float32x4_t sx1 = vdupq_n_f32(0.0f);
        uint32_t v = t0;
        for (; v + 16u <= t1; v += 16u) {
            float32x4_t x0 = vld1q_f32(row_in + v);
            float32x4_t x1 = vld1q_f32(row_in + v + 4u);
            float32x4_t x2 = vld1q_f32(row_in + v + 8u);
            float32x4_t x3 = vld1q_f32(row_in + v + 12u);
            m0 = vmaxq_f32(m0, x0);
            m1 = vmaxq_f32(m1, x1);
            m2 = vmaxq_f32(m2, x2);
            m3 = vmaxq_f32(m3, x3);
            if (use_ls) {
                sx0 = vaddq_f32(sx0, vaddq_f32(x0, x1));
                sx1 = vaddq_f32(sx1, vaddq_f32(x2, x3));
            }
        }
        float tm = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        if (use_ls) {
            sum_x += (double)vaddvq_f32(vaddq_f32(sx0, sx1));
        }
        for (; v < t1; v++) {
            float xv = row_in[v];
            if (xv > tm) {
                tm = xv;
            }
            if (use_ls) {
                sum_x += (double)xv;
            }
        }
        if (tm > m) {
            if (s > 0.0f) {
                s *= expf(m - tm);
            }
            m = tm;
        }
        float32x4_t vm = vdupq_n_f32(m);
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        v = t0;
        for (; v + 16u <= t1; v += 16u) {
            a0 = vaddq_f32(a0, neon_expf4(vsubq_f32(vld1q_f32(row_in + v), vm)));
            a1 = vaddq_f32(
                a1, neon_expf4(vsubq_f32(vld1q_f32(row_in + v + 4u), vm)));
            a2 = vaddq_f32(
                a2, neon_expf4(vsubq_f32(vld1q_f32(row_in + v + 8u), vm)));
            a3 = vaddq_f32(
                a3, neon_expf4(vsubq_f32(vld1q_f32(row_in + v + 12u), vm)));
        }
        float ts = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; v < t1; v++) {
            ts += expf(row_in[v] - m);
        }
        s += ts;
    }

    float lse = m + logf(s);
    float inv_s = 1.0f / s;
    float xy = row_in[y];
    float one_m_ls = 1.0f - ls;
    float ls_div_v = ls / (float)vocab;
    float loss = lse - one_m_ls * xy -
                 (use_ls ? (float)((double)ls * (sum_x / (double)vocab)) : 0.0f);
    *loss_slot = loss;

    float32x4_t vm = vdupq_n_f32(m);
    float32x4_t vinv = vdupq_n_f32(inv_s);
    float32x4_t vsub = vdupq_n_f32(ls_div_v);
    float32x4_t vgs = vdupq_n_f32(gscale);
    uint32_t v = 0u;
    for (; v + 16u <= vocab; v += 16u) {
        float32x4_t p0 = vmulq_f32(
            neon_expf4(vsubq_f32(vld1q_f32(row_in + v), vm)), vinv);
        float32x4_t p1 = vmulq_f32(
            neon_expf4(vsubq_f32(vld1q_f32(row_in + v + 4u), vm)), vinv);
        float32x4_t p2 = vmulq_f32(
            neon_expf4(vsubq_f32(vld1q_f32(row_in + v + 8u), vm)), vinv);
        float32x4_t p3 = vmulq_f32(
            neon_expf4(vsubq_f32(vld1q_f32(row_in + v + 12u), vm)), vinv);
        vst1q_f32(row_out + v, vmulq_f32(vsubq_f32(p0, vsub), vgs));
        vst1q_f32(row_out + v + 4u, vmulq_f32(vsubq_f32(p1, vsub), vgs));
        vst1q_f32(row_out + v + 8u, vmulq_f32(vsubq_f32(p2, vsub), vgs));
        vst1q_f32(row_out + v + 12u, vmulq_f32(vsubq_f32(p3, vsub), vgs));
    }
    for (; v < vocab; v++) {
        float p = expf(row_in[v] - m) * inv_s;
        row_out[v] = (p - ls_div_v) * gscale;
    }
    row_out[y] = (expf(xy - m) * inv_s - ls_div_v - one_m_ls) * gscale;
}

static void xent_row_f16(const uint16_t *row_in, uint16_t *row_out,
                         uint32_t vocab, uint32_t y, float ls, float gscale,
                         float *loss_slot)
{
    const uint32_t tile = 256u;
    float m = -INFINITY;
    float s = 0.0f;
    double sum_x = 0.0;
    const int use_ls = (ls > 0.0f);

    for (uint32_t t0 = 0u; t0 < vocab; t0 += tile) {
        uint32_t t1 = t0 + tile;
        if (t1 > vocab) {
            t1 = vocab;
        }
        float32x4_t m0 = vdupq_n_f32(-INFINITY);
        float32x4_t m1 = vdupq_n_f32(-INFINITY);
        float32x4_t m2 = vdupq_n_f32(-INFINITY);
        float32x4_t m3 = vdupq_n_f32(-INFINITY);
        float32x4_t sx0 = vdupq_n_f32(0.0f);
        float32x4_t sx1 = vdupq_n_f32(0.0f);
        uint32_t v = t0;
        for (; v + 16u <= t1; v += 16u) {
            float32x4_t x0, x1, x2, x3;
            load8_f16_to_f32(row_in + v, &x0, &x1);
            load8_f16_to_f32(row_in + v + 8u, &x2, &x3);
            m0 = vmaxq_f32(m0, x0);
            m1 = vmaxq_f32(m1, x1);
            m2 = vmaxq_f32(m2, x2);
            m3 = vmaxq_f32(m3, x3);
            if (use_ls) {
                sx0 = vaddq_f32(sx0, vaddq_f32(x0, x1));
                sx1 = vaddq_f32(sx1, vaddq_f32(x2, x3));
            }
        }
        float tm = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        if (use_ls) {
            sum_x += (double)vaddvq_f32(vaddq_f32(sx0, sx1));
        }
        for (; v < t1; v++) {
            float xv = f16_u16_to_f32(row_in[v]);
            if (xv > tm) {
                tm = xv;
            }
            if (use_ls) {
                sum_x += (double)xv;
            }
        }
        if (tm > m) {
            if (s > 0.0f) {
                s *= expf(m - tm);
            }
            m = tm;
        }
        float32x4_t vm = vdupq_n_f32(m);
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        v = t0;
        for (; v + 16u <= t1; v += 16u) {
            float32x4_t x0, x1, x2, x3;
            load8_f16_to_f32(row_in + v, &x0, &x1);
            load8_f16_to_f32(row_in + v + 8u, &x2, &x3);
            a0 = vaddq_f32(a0, neon_expf4(vsubq_f32(x0, vm)));
            a1 = vaddq_f32(a1, neon_expf4(vsubq_f32(x1, vm)));
            a2 = vaddq_f32(a2, neon_expf4(vsubq_f32(x2, vm)));
            a3 = vaddq_f32(a3, neon_expf4(vsubq_f32(x3, vm)));
        }
        float ts = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; v < t1; v++) {
            ts += expf(f16_u16_to_f32(row_in[v]) - m);
        }
        s += ts;
    }

    float lse = m + logf(s);
    float inv_s = 1.0f / s;
    float xy = f16_u16_to_f32(row_in[y]);
    float one_m_ls = 1.0f - ls;
    float ls_div_v = ls / (float)vocab;
    float loss = lse - one_m_ls * xy -
                 (use_ls ? (float)((double)ls * (sum_x / (double)vocab)) : 0.0f);
    *loss_slot = loss;

    float32x4_t vm = vdupq_n_f32(m);
    float32x4_t vinv = vdupq_n_f32(inv_s);
    float32x4_t vsub = vdupq_n_f32(ls_div_v);
    float32x4_t vgs = vdupq_n_f32(gscale);
    uint32_t v = 0u;
    for (; v + 16u <= vocab; v += 16u) {
        float32x4_t x0, x1, x2, x3;
        load8_f16_to_f32(row_in + v, &x0, &x1);
        load8_f16_to_f32(row_in + v + 8u, &x2, &x3);
        float32x4_t g0 = vmulq_f32(
            vsubq_f32(vmulq_f32(neon_expf4(vsubq_f32(x0, vm)), vinv), vsub),
            vgs);
        float32x4_t g1 = vmulq_f32(
            vsubq_f32(vmulq_f32(neon_expf4(vsubq_f32(x1, vm)), vinv), vsub),
            vgs);
        float32x4_t g2 = vmulq_f32(
            vsubq_f32(vmulq_f32(neon_expf4(vsubq_f32(x2, vm)), vinv), vsub),
            vgs);
        float32x4_t g3 = vmulq_f32(
            vsubq_f32(vmulq_f32(neon_expf4(vsubq_f32(x3, vm)), vinv), vsub),
            vgs);
        store8_f32_to_f16(row_out + v, g0, g1);
        store8_f32_to_f16(row_out + v + 8u, g2, g3);
    }
    for (; v < vocab; v++) {
        float p = expf(f16_u16_to_f32(row_in[v]) - m) * inv_s;
        row_out[v] = f32_to_f16_u16((p - ls_div_v) * gscale);
    }
    row_out[y] = f32_to_f16_u16(
        (expf(xy - m) * inv_s - ls_div_v - one_m_ls) * gscale);
}

static void xent_worker(void *vctx, uint32_t idx)
{
    xent_cpu_ctx *c = (xent_cpu_ctx *)vctx;
    uint32_t total = c->row_end - c->row_start;
    uint32_t r0 = c->row_start + (uint32_t)(((uint64_t)total * idx) / c->parts);
    uint32_t r1 =
        c->row_start + (uint32_t)(((uint64_t)total * (idx + 1u)) / c->parts);
    double sum_loss = 0.0;
    uint32_t active = 0u;
    size_t row_bytes = (size_t)c->vocab * bm_train_dtype_bytes(c->dtype);

    for (uint32_t r = r0; r < r1; r++) {
        int32_t y = c->targets[r];
        if (y == c->ignore_index) {
            if (c->loss_out != NULL) {
                c->loss_out[r] = 0.0f;
            }
            memset((uint8_t *)c->dlogits + (size_t)r * row_bytes, 0, row_bytes);
            continue;
        }
        if (y < 0 || (uint32_t)y >= c->vocab) {
            atomic_store_explicit(&c->err, (int)BM_ERR_RANGE,
                                  memory_order_relaxed);
            return;
        }
        float loss = 0.0f;
        if (c->dtype == BM_TRAIN_F32) {
            const float *ri = (const float *)c->logits + (size_t)r * c->vocab;
            float *ro = (float *)c->dlogits + (size_t)r * c->vocab;
            xent_row_f32(ri, ro, c->vocab, (uint32_t)y, c->label_smoothing,
                         c->grad_scale, &loss);
        } else {
            const uint16_t *ri =
                (const uint16_t *)c->logits + (size_t)r * c->vocab;
            uint16_t *ro = (uint16_t *)c->dlogits + (size_t)r * c->vocab;
            xent_row_f16(ri, ro, c->vocab, (uint32_t)y, c->label_smoothing,
                         c->grad_scale, &loss);
        }
        if (c->loss_out != NULL) {
            c->loss_out[r] = loss;
        }
        sum_loss += (double)loss;
        active++;
    }
    c->part_sum[idx] = sum_loss;
    c->part_active[idx] = active;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_train_xent_rows(const bm_train_xent_desc *desc, const void *logits,
                       const int32_t *targets, float *loss_out, void *dlogits,
                       bm_train_xent_summary *summary_out, uint32_t threads,
                       uint32_t row_start, uint32_t row_end)
{
    bm_status st = bm_train_xent_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (logits == NULL || targets == NULL || dlogits == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_TRAIN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (row_start > row_end || row_end > desc->rows) {
        return BM_ERR_RANGE;
    }
    size_t l_bytes =
        (size_t)desc->rows * desc->vocab * bm_train_dtype_bytes(desc->dtype);
    size_t t_bytes = (size_t)desc->rows * sizeof(int32_t);
    size_t loss_bytes = (size_t)desc->rows * sizeof(float);
    if (partial_overlap(logits, l_bytes, dlogits, l_bytes) ||
        ranges_overlap(targets, t_bytes, dlogits, l_bytes) ||
        (loss_out != NULL &&
         (ranges_overlap(loss_out, loss_bytes, logits, l_bytes) ||
          ranges_overlap(loss_out, loss_bytes, dlogits, l_bytes) ||
          ranges_overlap(loss_out, loss_bytes, targets, t_bytes)))) {
        return BM_ERR_ARG;
    }
    if (row_start == row_end) {
        if (summary_out != NULL) {
            memset(summary_out, 0, sizeof *summary_out);
        }
        return BM_OK;
    }

    uint32_t nrows = row_end - row_start;
    uint64_t work_bytes = (uint64_t)nrows * desc->vocab *
                          bm_train_dtype_bytes(desc->dtype) * 2u;
    uint32_t parts = choose_threads(threads, nrows, work_bytes, 65536u);

    xent_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.logits = logits;
    ctx.targets = targets;
    ctx.loss_out = loss_out;
    ctx.dlogits = dlogits;
    ctx.row_start = row_start;
    ctx.row_end = row_end;
    ctx.vocab = desc->vocab;
    ctx.ignore_index = desc->ignore_index;
    ctx.label_smoothing = desc->label_smoothing;
    ctx.grad_scale = desc->grad_scale;
    ctx.dtype = desc->dtype;
    ctx.parts = parts;
    atomic_init(&ctx.err, (int)BM_OK);

    if (parts <= 1u) {
        xent_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(xent_worker, &ctx, parts);
    }
    int err = atomic_load_explicit(&ctx.err, memory_order_relaxed);
    if (err != (int)BM_OK) {
        return (bm_status)err;
    }
    if (summary_out != NULL) {
        double sum = 0.0;
        uint32_t act = 0u;
        for (uint32_t i = 0u; i < parts; i++) {
            sum += ctx.part_sum[i];
            act += ctx.part_active[i];
        }
        summary_out->sum_loss = (float)sum;
        summary_out->mean_loss = act > 0u ? (float)(sum / (double)act) : 0.0f;
        summary_out->active_tokens = act;
        summary_out->reserved = 0u;
    }
    return BM_OK;
}

bm_status bm_cpu_train_xent(const bm_train_xent_desc *desc, const void *logits,
                            const int32_t *targets, float *loss_out,
                            void *dlogits, bm_train_xent_summary *summary_out,
                            uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_train_xent_rows(desc, logits, targets, loss_out, dlogits,
                                  summary_out, threads, 0u, desc->rows);
}

// ---------------------------------------------------------------------------
// 2. Global L2 Gradient Norm & Fused Decoupled AdamW
// ---------------------------------------------------------------------------

typedef struct gnorm_cpu_ctx {
    const void *grad;
    uint64_t start;
    uint64_t end;
    bm_train_dtype dtype;
    uint32_t parts;
    double part_ss[BM_TRAIN_MAX_THREADS];
} gnorm_cpu_ctx;

static double sum_sq_f32_range(const float *p, uint64_t n)
{
    double total = 0.0;
    const uint64_t chunk = 65536u;
    for (uint64_t base = 0u; base < n; base += chunk) {
        uint64_t len = n - base;
        if (len > chunk) {
            len = chunk;
        }
        const float *q = p + base;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        uint64_t i = 0u;
        for (; i + 16u <= len; i += 16u) {
            float32x4_t v0 = vld1q_f32(q + i);
            float32x4_t v1 = vld1q_f32(q + i + 4u);
            float32x4_t v2 = vld1q_f32(q + i + 8u);
            float32x4_t v3 = vld1q_f32(q + i + 12u);
            a0 = vfmaq_f32(a0, v0, v0);
            a1 = vfmaq_f32(a1, v1, v1);
            a2 = vfmaq_f32(a2, v2, v2);
            a3 = vfmaq_f32(a3, v3, v3);
        }
        double sub = (double)vaddvq_f32(
            vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; i < len; i++) {
            double v = (double)q[i];
            sub += v * v;
        }
        total += sub;
    }
    return total;
}

static double sum_sq_f16_range(const uint16_t *p, uint64_t n)
{
    double total = 0.0;
    const uint64_t chunk = 65536u;
    for (uint64_t base = 0u; base < n; base += chunk) {
        uint64_t len = n - base;
        if (len > chunk) {
            len = chunk;
        }
        const uint16_t *q = p + base;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        uint64_t i = 0u;
        for (; i + 16u <= len; i += 16u) {
            float32x4_t v0, v1, v2, v3;
            load8_f16_to_f32(q + i, &v0, &v1);
            load8_f16_to_f32(q + i + 8u, &v2, &v3);
            a0 = vfmaq_f32(a0, v0, v0);
            a1 = vfmaq_f32(a1, v1, v1);
            a2 = vfmaq_f32(a2, v2, v2);
            a3 = vfmaq_f32(a3, v3, v3);
        }
        double sub = (double)vaddvq_f32(
            vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; i < len; i++) {
            double v = (double)f16_u16_to_f32(q[i]);
            sub += v * v;
        }
        total += sub;
    }
    return total;
}

static void gnorm_worker(void *vctx, uint32_t idx)
{
    gnorm_cpu_ctx *c = (gnorm_cpu_ctx *)vctx;
    uint64_t total = c->end - c->start;
    uint64_t i0 = c->start + (total * idx) / c->parts;
    uint64_t i1 = c->start + (total * (idx + 1u)) / c->parts;
    if (c->dtype == BM_TRAIN_F32) {
        c->part_ss[idx] = sum_sq_f32_range((const float *)c->grad + i0, i1 - i0);
    } else {
        c->part_ss[idx] =
            sum_sq_f16_range((const uint16_t *)c->grad + i0, i1 - i0);
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_train_grad_norm_range(const void *grad, uint64_t elem_start,
                             uint64_t elem_end, bm_train_dtype dtype,
                             uint32_t threads, double *sum_sq_out)
{
    if (grad == NULL || sum_sq_out == NULL || !valid_dtype(dtype)) {
        return BM_ERR_ARG;
    }
    if (threads > BM_TRAIN_MAX_THREADS || elem_start > elem_end) {
        return BM_ERR_RANGE;
    }
    if (elem_start == elem_end) {
        *sum_sq_out = 0.0;
        return BM_OK;
    }
    uint64_t n = elem_end - elem_start;
    uint64_t work_bytes = n * bm_train_dtype_bytes(dtype);
    uint32_t parts = choose_threads(threads, (n + 1023u) / 1024u, work_bytes,
                                    131072u);

    gnorm_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.grad = grad;
    ctx.start = elem_start;
    ctx.end = elem_end;
    ctx.dtype = dtype;
    ctx.parts = parts;

    if (parts <= 1u) {
        gnorm_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(gnorm_worker, &ctx, parts);
    }
    double ss = 0.0;
    for (uint32_t i = 0u; i < parts; i++) {
        ss += ctx.part_ss[i];
    }
    *sum_sq_out = ss;
    return BM_OK;
}

bm_status bm_cpu_train_grad_norm(const bm_train_grad_cpu_tensor *tensors,
                                 uint32_t num_tensors, bm_train_dtype dtype,
                                 float max_norm, float eps,
                                 bm_train_grad_norm_out *out, uint32_t threads)
{
    if (tensors == NULL || out == NULL || !valid_dtype(dtype) ||
        num_tensors == 0u || num_tensors > BM_TRAIN_MAX_MULTI_TENSORS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(max_norm) || !isfinite(eps) || eps <= 0.0f ||
        threads > BM_TRAIN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    size_t eb = bm_train_dtype_bytes(dtype);
    for (uint32_t t = 0u; t < num_tensors; t++) {
        if (tensors[t].grad == NULL || tensors[t].count == 0u ||
            tensors[t].count > (uint64_t)(SIZE_MAX / eb)) {
            return BM_ERR_ARG;
        }
    }
    double ss = 0.0;
    for (uint32_t t = 0u; t < num_tensors; t++) {
        double part_ss = 0.0;
        bm_status st = bm_cpu_train_grad_norm_range(
            tensors[t].grad, 0u, tensors[t].count, dtype, threads, &part_ss);
        if (st != BM_OK) {
            return st;
        }
        ss += part_ss;
    }
    double norm = sqrt(ss);
    double clip = 1.0;
    if (max_norm > 0.0f) {
        double ratio = (double)max_norm / (norm + (double)eps);
        clip = ratio < 1.0 ? ratio : 1.0;
    }
    out->norm = (float)norm;
    out->clip_scale = (float)clip;
    return BM_OK;
}

typedef struct adamw_cpu_ctx {
    float *param;
    const void *grad;
    float *m;
    float *v;
    uint16_t *model_f16;
    uint64_t start;
    uint64_t end;
    bm_train_dtype grad_dtype;
    float gscale;
    float decay_factor;
    float beta1;
    float one_m_b1;
    float beta2;
    float one_m_b2;
    float step_size;
    float inv_bc2;
    float eps;
    uint32_t parts;
} adamw_cpu_ctx;

static void adamw_worker(void *vctx, uint32_t idx)
{
    const adamw_cpu_ctx *c = (const adamw_cpu_ctx *)vctx;
    uint64_t total = c->end - c->start;
    uint64_t i0 = c->start + (total * idx) / c->parts;
    uint64_t i1 = c->start + (total * (idx + 1u)) / c->parts;
    // Align inner boundaries to 16 floats (64B) when possible.
    if (idx > 0u) {
        i0 = (i0 + 15u) & ~(uint64_t)15u;
    }
    if (idx + 1u < c->parts) {
        i1 = (i1 + 15u) & ~(uint64_t)15u;
    }
    if (i0 >= i1 || i0 >= c->end) {
        return;
    }
    if (i1 > c->end) {
        i1 = c->end;
    }

    float *p = c->param + i0;
    float *m = c->m + i0;
    float *v = c->v + i0;
    uint16_t *mf16 = c->model_f16 != NULL ? (c->model_f16 + i0) : NULL;
    uint64_t n = i1 - i0;

    const float32x4_t vgscale = vdupq_n_f32(c->gscale);
    const float32x4_t vdecay = vdupq_n_f32(c->decay_factor);
    const float32x4_t vb1 = vdupq_n_f32(c->beta1);
    const float32x4_t v1mb1 = vdupq_n_f32(c->one_m_b1);
    const float32x4_t vb2 = vdupq_n_f32(c->beta2);
    const float32x4_t v1mb2 = vdupq_n_f32(c->one_m_b2);
    const float32x4_t vstep = vdupq_n_f32(c->step_size);
    const float32x4_t vinv_bc2 = vdupq_n_f32(c->inv_bc2);
    const float32x4_t veps = vdupq_n_f32(c->eps);

    if (c->grad_dtype == BM_TRAIN_F32) {
        const float *g = (const float *)c->grad + i0;
        uint64_t i = 0u;
        for (; i + 16u <= n; i += 16u) {
            float32x4_t g0 = vmulq_f32(vld1q_f32(g + i), vgscale);
            float32x4_t g1 = vmulq_f32(vld1q_f32(g + i + 4u), vgscale);
            float32x4_t g2 = vmulq_f32(vld1q_f32(g + i + 8u), vgscale);
            float32x4_t g3 = vmulq_f32(vld1q_f32(g + i + 12u), vgscale);

            float32x4_t m0 =
                vfmaq_f32(vmulq_f32(vb1, vld1q_f32(m + i)), v1mb1, g0);
            float32x4_t m1 =
                vfmaq_f32(vmulq_f32(vb1, vld1q_f32(m + i + 4u)), v1mb1, g1);
            float32x4_t m2 =
                vfmaq_f32(vmulq_f32(vb1, vld1q_f32(m + i + 8u)), v1mb1, g2);
            float32x4_t m3 =
                vfmaq_f32(vmulq_f32(vb1, vld1q_f32(m + i + 12u)), v1mb1, g3);

            float32x4_t v0 = vfmaq_f32(vmulq_f32(vb2, vld1q_f32(v + i)), v1mb2,
                                       vmulq_f32(g0, g0));
            float32x4_t v1 = vfmaq_f32(vmulq_f32(vb2, vld1q_f32(v + i + 4u)),
                                       v1mb2, vmulq_f32(g1, g1));
            float32x4_t v2 = vfmaq_f32(vmulq_f32(vb2, vld1q_f32(v + i + 8u)),
                                       v1mb2, vmulq_f32(g2, g2));
            float32x4_t v3 = vfmaq_f32(vmulq_f32(vb2, vld1q_f32(v + i + 12u)),
                                       v1mb2, vmulq_f32(g3, g3));

            vst1q_f32(m + i, m0);
            vst1q_f32(m + i + 4u, m1);
            vst1q_f32(m + i + 8u, m2);
            vst1q_f32(m + i + 12u, m3);
            vst1q_f32(v + i, v0);
            vst1q_f32(v + i + 4u, v1);
            vst1q_f32(v + i + 8u, v2);
            vst1q_f32(v + i + 12u, v3);

            float32x4_t d0 =
                vaddq_f32(vsqrtq_f32(vmulq_f32(v0, vinv_bc2)), veps);
            float32x4_t d1 =
                vaddq_f32(vsqrtq_f32(vmulq_f32(v1, vinv_bc2)), veps);
            float32x4_t d2 =
                vaddq_f32(vsqrtq_f32(vmulq_f32(v2, vinv_bc2)), veps);
            float32x4_t d3 =
                vaddq_f32(vsqrtq_f32(vmulq_f32(v3, vinv_bc2)), veps);

            float32x4_t p0 = vsubq_f32(vmulq_f32(vld1q_f32(p + i), vdecay),
                                       vdivq_f32(vmulq_f32(vstep, m0), d0));
            float32x4_t p1 = vsubq_f32(vmulq_f32(vld1q_f32(p + i + 4u), vdecay),
                                       vdivq_f32(vmulq_f32(vstep, m1), d1));
            float32x4_t p2 = vsubq_f32(vmulq_f32(vld1q_f32(p + i + 8u), vdecay),
                                       vdivq_f32(vmulq_f32(vstep, m2), d2));
            float32x4_t p3 =
                vsubq_f32(vmulq_f32(vld1q_f32(p + i + 12u), vdecay),
                          vdivq_f32(vmulq_f32(vstep, m3), d3));

            vst1q_f32(p + i, p0);
            vst1q_f32(p + i + 4u, p1);
            vst1q_f32(p + i + 8u, p2);
            vst1q_f32(p + i + 12u, p3);
        }
        for (; i < n; i++) {
            float gv = g[i] * c->gscale;
            float mv = c->beta1 * m[i] + c->one_m_b1 * gv;
            float vv = c->beta2 * v[i] + c->one_m_b2 * gv * gv;
            m[i] = mv;
            v[i] = vv;
            float pv = p[i] * c->decay_factor -
                       (c->step_size * mv) / (sqrtf(vv * c->inv_bc2) + c->eps);
            p[i] = pv;
        }
    } else {
        const uint16_t *g = (const uint16_t *)c->grad + i0;
        uint64_t i = 0u;
        for (; i + 8u <= n; i += 8u) {
            float32x4_t g0, g1;
            load8_f16_to_f32(g + i, &g0, &g1);
            g0 = vmulq_f32(g0, vgscale);
            g1 = vmulq_f32(g1, vgscale);

            float32x4_t m0 =
                vfmaq_f32(vmulq_f32(vb1, vld1q_f32(m + i)), v1mb1, g0);
            float32x4_t m1 =
                vfmaq_f32(vmulq_f32(vb1, vld1q_f32(m + i + 4u)), v1mb1, g1);
            float32x4_t v0 = vfmaq_f32(vmulq_f32(vb2, vld1q_f32(v + i)), v1mb2,
                                       vmulq_f32(g0, g0));
            float32x4_t v1 = vfmaq_f32(vmulq_f32(vb2, vld1q_f32(v + i + 4u)),
                                       v1mb2, vmulq_f32(g1, g1));
            vst1q_f32(m + i, m0);
            vst1q_f32(m + i + 4u, m1);
            vst1q_f32(v + i, v0);
            vst1q_f32(v + i + 4u, v1);

            float32x4_t d0 =
                vaddq_f32(vsqrtq_f32(vmulq_f32(v0, vinv_bc2)), veps);
            float32x4_t d1 =
                vaddq_f32(vsqrtq_f32(vmulq_f32(v1, vinv_bc2)), veps);
            float32x4_t p0 = vsubq_f32(vmulq_f32(vld1q_f32(p + i), vdecay),
                                       vdivq_f32(vmulq_f32(vstep, m0), d0));
            float32x4_t p1 = vsubq_f32(vmulq_f32(vld1q_f32(p + i + 4u), vdecay),
                                       vdivq_f32(vmulq_f32(vstep, m1), d1));
            vst1q_f32(p + i, p0);
            vst1q_f32(p + i + 4u, p1);
            if (mf16 != NULL) {
                store8_f32_to_f16(mf16 + i, p0, p1);
            }
        }
        for (; i < n; i++) {
            float gv = f16_u16_to_f32(g[i]) * c->gscale;
            float mv = c->beta1 * m[i] + c->one_m_b1 * gv;
            float vv = c->beta2 * v[i] + c->one_m_b2 * gv * gv;
            m[i] = mv;
            v[i] = vv;
            float pv = p[i] * c->decay_factor -
                       (c->step_size * mv) / (sqrtf(vv * c->inv_bc2) + c->eps);
            p[i] = pv;
            if (mf16 != NULL) {
                mf16[i] = f32_to_f16_u16(pv);
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_train_adamw_range(const bm_train_adamw_desc *desc, float *param,
                         const void *grad, float *m, float *v,
                         uint16_t *model_param_f16, float extra_scale,
                         uint64_t elem_start, uint64_t elem_end,
                         uint32_t threads)
{
    bm_status st = adamw_hyper_check(desc, 0);
    if (st != BM_OK) {
        return st;
    }
    if (param == NULL || grad == NULL || m == NULL || v == NULL ||
        !isfinite(extra_scale)) {
        return BM_ERR_ARG;
    }
    if (desc->grad_dtype == BM_TRAIN_F32 && model_param_f16 != NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_TRAIN_MAX_THREADS || elem_start > elem_end) {
        return BM_ERR_RANGE;
    }
    if (elem_start == elem_end) {
        return BM_OK;
    }
    uint64_t n = elem_end - elem_start;
    if (n > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return BM_ERR_RANGE;
    }
    size_t f_bytes = (size_t)n * sizeof(float);
    size_t g_bytes = (size_t)n * bm_train_dtype_bytes(desc->grad_dtype);
    const void *ps = param + elem_start;
    const void *gs = (const uint8_t *)grad +
                     (size_t)elem_start * bm_train_dtype_bytes(desc->grad_dtype);
    const void *ms = m + elem_start;
    const void *vs = v + elem_start;
    if (ranges_overlap(ps, f_bytes, gs, g_bytes) ||
        ranges_overlap(ps, f_bytes, ms, f_bytes) ||
        ranges_overlap(ps, f_bytes, vs, f_bytes) ||
        ranges_overlap(ms, f_bytes, gs, g_bytes) ||
        ranges_overlap(ms, f_bytes, vs, f_bytes) ||
        ranges_overlap(vs, f_bytes, gs, g_bytes)) {
        return BM_ERR_ARG;
    }
    if (model_param_f16 != NULL) {
        const void *mfs = model_param_f16 + elem_start;
        size_t mf_bytes = (size_t)n * sizeof(uint16_t);
        if (ranges_overlap(mfs, mf_bytes, ps, f_bytes) ||
            ranges_overlap(mfs, mf_bytes, gs, g_bytes) ||
            ranges_overlap(mfs, mf_bytes, ms, f_bytes) ||
            ranges_overlap(mfs, mf_bytes, vs, f_bytes)) {
            return BM_ERR_ARG;
        }
    }

    double bc1 = 1.0 - pow((double)desc->beta1, (double)desc->step);
    double bc2 = 1.0 - pow((double)desc->beta2, (double)desc->step);
    uint64_t work_bytes = n * (desc->grad_dtype == BM_TRAIN_F32 ? 28u : 26u);
    uint32_t parts =
        choose_threads(threads, (n + 1023u) / 1024u, work_bytes, 131072u);

    adamw_cpu_ctx ctx = {
        .param = param,
        .grad = grad,
        .m = m,
        .v = v,
        .model_f16 = model_param_f16,
        .start = elem_start,
        .end = elem_end,
        .grad_dtype = desc->grad_dtype,
        .gscale = (float)((double)desc->grad_scale * (double)extra_scale),
        .decay_factor = (float)(1.0 - (double)desc->lr * (double)desc->weight_decay),
        .beta1 = desc->beta1,
        .one_m_b1 = (float)(1.0 - (double)desc->beta1),
        .beta2 = desc->beta2,
        .one_m_b2 = (float)(1.0 - (double)desc->beta2),
        .step_size = (float)((double)desc->lr / bc1),
        .inv_bc2 = (float)(1.0 / bc2),
        .eps = desc->eps,
        .parts = parts,
    };

    if (parts <= 1u) {
        adamw_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(adamw_worker, &ctx, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_train_adamw(const bm_train_adamw_desc *desc, float *param,
                             const void *grad, float *m, float *v,
                             uint16_t *model_param_f16, uint32_t threads)
{
    bm_status st = bm_train_adamw_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    return bm_cpu_train_adamw_range(desc, param, grad, m, v, model_param_f16,
                                    1.0f, 0u, desc->count, threads);
}

bm_status bm_cpu_train_adamw_multi(const bm_train_adamw_desc *desc,
                                   const bm_train_adamw_cpu_tensor *tensors,
                                   uint32_t num_tensors, uint32_t threads)
{
    bm_status st = adamw_hyper_check(desc, 0);
    if (st != BM_OK) {
        return st;
    }
    if (tensors == NULL || num_tensors == 0u ||
        num_tensors > BM_TRAIN_MAX_MULTI_TENSORS) {
        return BM_ERR_ARG;
    }
    if (threads > BM_TRAIN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    for (uint32_t t = 0u; t < num_tensors; t++) {
        if (tensors[t].count == 0u || tensors[t].param == NULL ||
            tensors[t].grad == NULL || tensors[t].m == NULL ||
            tensors[t].v == NULL) {
            return BM_ERR_ARG;
        }
        if (desc->grad_dtype == BM_TRAIN_F32 &&
            tensors[t].model_param_f16 != NULL) {
            return BM_ERR_ARG;
        }
    }
    for (uint32_t t = 0u; t < num_tensors; t++) {
        st = bm_cpu_train_adamw_range(
            desc, tensors[t].param, tensors[t].grad, tensors[t].m, tensors[t].v,
            tensors[t].model_param_f16, 1.0f, 0u, tensors[t].count, threads);
        if (st != BM_OK) {
            return st;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. O(N)-Memory FlashAttention-2 Forward-with-LSE & Backward
// ---------------------------------------------------------------------------

static inline float dot_f32_d(const float *a, const float *b, uint32_t d)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    for (uint32_t j = 0u; j < d; j += 16u) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + j), vld1q_f32(b + j));
        a1 = vfmaq_f32(a1, vld1q_f32(a + j + 4u), vld1q_f32(b + j + 4u));
        a2 = vfmaq_f32(a2, vld1q_f32(a + j + 8u), vld1q_f32(b + j + 8u));
        a3 = vfmaq_f32(a3, vld1q_f32(a + j + 12u), vld1q_f32(b + j + 12u));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
}

static inline void axpy_f32_d(float *acc, const float *x, float w, uint32_t d)
{
    float32x4_t vw = vdupq_n_f32(w);
    for (uint32_t j = 0u; j < d; j += 16u) {
        vst1q_f32(acc + j, vfmaq_f32(vld1q_f32(acc + j), vld1q_f32(x + j), vw));
        vst1q_f32(acc + j + 4u,
                  vfmaq_f32(vld1q_f32(acc + j + 4u), vld1q_f32(x + j + 4u), vw));
        vst1q_f32(acc + j + 8u,
                  vfmaq_f32(vld1q_f32(acc + j + 8u), vld1q_f32(x + j + 8u), vw));
        vst1q_f32(
            acc + j + 12u,
            vfmaq_f32(vld1q_f32(acc + j + 12u), vld1q_f32(x + j + 12u), vw));
    }
}

static inline void scale_f32_d(float *acc, float w, uint32_t d)
{
    float32x4_t vw = vdupq_n_f32(w);
    for (uint32_t j = 0u; j < d; j += 16u) {
        vst1q_f32(acc + j, vmulq_f32(vld1q_f32(acc + j), vw));
        vst1q_f32(acc + j + 4u, vmulq_f32(vld1q_f32(acc + j + 4u), vw));
        vst1q_f32(acc + j + 8u, vmulq_f32(vld1q_f32(acc + j + 8u), vw));
        vst1q_f32(acc + j + 12u, vmulq_f32(vld1q_f32(acc + j + 12u), vw));
    }
}

static inline void load_row_d(const void *src, size_t elem_off, float *dst,
                              uint32_t d, bm_train_dtype dt)
{
    if (dt == BM_TRAIN_F32) {
        memcpy(dst, (const float *)src + elem_off, (size_t)d * sizeof(float));
    } else {
        const uint16_t *p = (const uint16_t *)src + elem_off;
        for (uint32_t j = 0u; j < d; j += 8u) {
            float32x4_t v0, v1;
            load8_f16_to_f32(p + j, &v0, &v1);
            vst1q_f32(dst + j, v0);
            vst1q_f32(dst + j + 4u, v1);
        }
    }
}

static inline void store_row_d(void *dst, size_t elem_off, const float *src,
                               uint32_t d, bm_train_dtype dt)
{
    if (dt == BM_TRAIN_F32) {
        memcpy((float *)dst + elem_off, src, (size_t)d * sizeof(float));
    } else {
        uint16_t *p = (uint16_t *)dst + elem_off;
        for (uint32_t j = 0u; j < d; j += 8u) {
            store8_f32_to_f16(p + j, vld1q_f32(src + j),
                              vld1q_f32(src + j + 4u));
        }
    }
}

#define CPU_SDPA_BC 32u

typedef struct sdpa_fwd_cpu_ctx {
    bm_train_sdpa_desc desc;
    const void *q;
    const void *k;
    const void *v;
    void *o;
    float *lse;
    uint32_t g_start;
    uint32_t g_end;
    uint32_t gqa;
    uint32_t q_tiles;
    uint32_t total_tasks;
    _Atomic uint32_t next_task;
} sdpa_fwd_cpu_ctx;

static void sdpa_fwd_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    sdpa_fwd_cpu_ctx *c = (sdpa_fwd_cpu_ctx *)vctx;
    const bm_train_sdpa_desc d = c->desc;
    const uint32_t D = d.head_dim;
    const uint32_t Nq = d.seq_q;
    const uint32_t Nkv = d.seq_kv;
    const int64_t shift = (int64_t)Nkv - (int64_t)Nq;

    float k_tile[CPU_SDPA_BC * 128u];
    float v_tile[CPU_SDPA_BC * 128u];
    float q_row[128u];
    float o_row[128u];
    float s_buf[CPU_SDPA_BC];

    for (;;) {
        uint32_t task =
            atomic_fetch_add_explicit(&c->next_task, 1u, memory_order_relaxed);
        if (task >= c->total_tasks) {
            break;
        }
        uint32_t h_rel = task / c->q_tiles;
        uint32_t qt = task - h_rel * c->q_tiles;
        uint32_t g = c->g_start + (h_rel / c->gqa);
        uint32_t g_sub = h_rel % c->gqa;
        uint32_t b = g / d.heads_kv;
        uint32_t hkv = g % d.heads_kv;
        uint32_t hq = hkv * c->gqa + g_sub;

        uint32_t q0 = qt * 16u;
        uint32_t q1 = q0 + 16u;
        if (q1 > Nq) {
            q1 = Nq;
        }

        size_t q_head = ((size_t)b * d.heads_q + hq) * Nq;
        size_t kv_head = ((size_t)b * d.heads_kv + hkv) * Nkv;

        for (uint32_t qi = q0; qi < q1; qi++) {
            load_row_d(c->q, (q_head + qi) * D, q_row, D, d.dtype);
            memset(o_row, 0, (size_t)D * sizeof(float));
            float m = -INFINITY;
            float l = 0.0f;

            uint32_t k_end = Nkv;
            if (d.causal) {
                int64_t lim = (int64_t)qi + shift + 1;
                k_end = lim <= 0 ? 0u : (lim > (int64_t)Nkv ? Nkv : (uint32_t)lim);
            }

            for (uint32_t k0 = 0u; k0 < k_end; k0 += CPU_SDPA_BC) {
                uint32_t bc = k_end - k0;
                if (bc > CPU_SDPA_BC) {
                    bc = CPU_SDPA_BC;
                }
                float tm = -INFINITY;
                for (uint32_t j = 0u; j < bc; j++) {
                    load_row_d(c->k, (kv_head + k0 + j) * D, k_tile + j * D, D,
                               d.dtype);
                    float sc = dot_f32_d(q_row, k_tile + j * D, D) * d.scale;
                    s_buf[j] = sc;
                    if (sc > tm) {
                        tm = sc;
                    }
                }
                float m_new = tm > m ? tm : m;
                if (l > 0.0f && m_new > m) {
                    float alpha = expf(m - m_new);
                    l *= alpha;
                    scale_f32_d(o_row, alpha, D);
                }
                m = m_new;
                uint32_t j = 0u;
                float32x4_t vm = vdupq_n_f32(m);
                for (; j + 4u <= bc; j += 4u) {
                    float32x4_t p = neon_expf4(vsubq_f32(vld1q_f32(s_buf + j), vm));
                    vst1q_f32(s_buf + j, p);
                }
                for (; j < bc; j++) {
                    s_buf[j] = expf(s_buf[j] - m);
                }
                for (j = 0u; j < bc; j++) {
                    float pj = s_buf[j];
                    l += pj;
                    load_row_d(c->v, (kv_head + k0 + j) * D, v_tile + j * D, D,
                               d.dtype);
                    axpy_f32_d(o_row, v_tile + j * D, pj, D);
                }
            }
            float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
            scale_f32_d(o_row, inv_l, D);
            store_row_d(c->o, (q_head + qi) * D, o_row, D, d.dtype);
            c->lse[q_head + qi] = l > 0.0f ? (m + logf(l)) : -INFINITY;
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_train_sdpa_fwd_lse_groups(const bm_train_sdpa_desc *desc, const void *q,
                                 const void *k, const void *v, void *o,
                                 float *lse, uint32_t threads, uint32_t g_start,
                                 uint32_t g_end)
{
    bm_status st = bm_train_sdpa_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (q == NULL || k == NULL || v == NULL || o == NULL || lse == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_TRAIN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    uint32_t total_g = desc->batch * desc->heads_kv;
    if (g_start > g_end || g_end > total_g) {
        return BM_ERR_RANGE;
    }
    size_t eb = bm_train_dtype_bytes(desc->dtype);
    size_t q_bytes =
        (size_t)desc->batch * desc->heads_q * desc->seq_q * desc->head_dim * eb;
    size_t kv_bytes = (size_t)desc->batch * desc->heads_kv * desc->seq_kv *
                      desc->head_dim * eb;
    size_t lse_bytes =
        (size_t)desc->batch * desc->heads_q * desc->seq_q * sizeof(float);
    if (ranges_overlap(o, q_bytes, q, q_bytes) ||
        ranges_overlap(o, q_bytes, k, kv_bytes) ||
        ranges_overlap(o, q_bytes, v, kv_bytes) ||
        ranges_overlap(o, q_bytes, lse, lse_bytes) ||
        ranges_overlap(lse, lse_bytes, q, q_bytes) ||
        ranges_overlap(lse, lse_bytes, k, kv_bytes) ||
        ranges_overlap(lse, lse_bytes, v, kv_bytes)) {
        return BM_ERR_ARG;
    }
    if (g_start == g_end) {
        return BM_OK;
    }

    uint32_t gqa = desc->heads_q / desc->heads_kv;
    uint32_t q_tiles = (desc->seq_q + 15u) / 16u;
    uint32_t total_tasks = (g_end - g_start) * gqa * q_tiles;
    uint64_t flops = (uint64_t)(g_end - g_start) * gqa * desc->seq_q *
                     desc->seq_kv * desc->head_dim * 4u;
    uint32_t parts = choose_threads(threads, total_tasks, flops, 262144u);

    sdpa_fwd_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.desc = *desc;
    ctx.q = q;
    ctx.k = k;
    ctx.v = v;
    ctx.o = o;
    ctx.lse = lse;
    ctx.g_start = g_start;
    ctx.g_end = g_end;
    ctx.gqa = gqa;
    ctx.q_tiles = q_tiles;
    ctx.total_tasks = total_tasks;
    atomic_init(&ctx.next_task, 0u);

    if (parts <= 1u) {
        sdpa_fwd_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(sdpa_fwd_worker, &ctx, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_train_sdpa_fwd_lse(const bm_train_sdpa_desc *desc,
                                    const void *q, const void *k, const void *v,
                                    void *o, float *lse, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_train_sdpa_fwd_lse_groups(desc, q, k, v, o, lse, threads, 0u,
                                            desc->batch * desc->heads_kv);
}

typedef struct sdpa_bwd_cpu_ctx {
    bm_train_sdpa_desc desc;
    const void *q;
    const void *k;
    const void *v;
    const void *o;
    const void *do_in;
    const float *lse;
    float *d_vec;
    void *dq;
    void *dk;
    void *dv;
    uint32_t g_start;
    uint32_t g_end;
    uint32_t gqa;
    uint32_t q_tiles;
    uint32_t kv_tiles;
    uint32_t total_tasks;
    _Atomic uint32_t next_task;
} sdpa_bwd_cpu_ctx;

static void sdpa_bwd_dvec_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    sdpa_bwd_cpu_ctx *c = (sdpa_bwd_cpu_ctx *)vctx;
    const bm_train_sdpa_desc d = c->desc;
    const uint32_t D = d.head_dim;
    const uint32_t Nq = d.seq_q;
    float o_row[128u];
    float do_row[128u];

    for (;;) {
        uint32_t h_rel =
            atomic_fetch_add_explicit(&c->next_task, 1u, memory_order_relaxed);
        if (h_rel >= c->total_tasks) {
            break;
        }
        uint32_t g = c->g_start + (h_rel / c->gqa);
        uint32_t g_sub = h_rel % c->gqa;
        uint32_t b = g / d.heads_kv;
        uint32_t hkv = g % d.heads_kv;
        uint32_t hq = hkv * c->gqa + g_sub;
        size_t q_head = ((size_t)b * d.heads_q + hq) * Nq;
        float *dst = c->d_vec + (size_t)h_rel * Nq;
        for (uint32_t qi = 0u; qi < Nq; qi++) {
            load_row_d(c->o, (q_head + qi) * D, o_row, D, d.dtype);
            load_row_d(c->do_in, (q_head + qi) * D, do_row, D, d.dtype);
            dst[qi] = dot_f32_d(o_row, do_row, D);
        }
    }
}

static void sdpa_bwd_dkdv_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    sdpa_bwd_cpu_ctx *c = (sdpa_bwd_cpu_ctx *)vctx;
    const bm_train_sdpa_desc d = c->desc;
    const uint32_t D = d.head_dim;
    const uint32_t Nq = d.seq_q;
    const uint32_t Nkv = d.seq_kv;
    const int64_t shift = (int64_t)Nkv - (int64_t)Nq;

    float k_tile[CPU_SDPA_BC * 128u];
    float v_tile[CPU_SDPA_BC * 128u];
    float dk_tile[CPU_SDPA_BC * 128u];
    float dv_tile[CPU_SDPA_BC * 128u];
    float q_row[128u];
    float do_row[128u];
    float s_buf[CPU_SDPA_BC];

    for (;;) {
        uint32_t task =
            atomic_fetch_add_explicit(&c->next_task, 1u, memory_order_relaxed);
        if (task >= c->total_tasks) {
            break;
        }
        uint32_t g_rel = task / c->kv_tiles;
        uint32_t kt = task - g_rel * c->kv_tiles;
        uint32_t g = c->g_start + g_rel;
        uint32_t b = g / d.heads_kv;
        uint32_t hkv = g % d.heads_kv;

        uint32_t k0 = kt * CPU_SDPA_BC;
        uint32_t bc = Nkv - k0;
        if (bc > CPU_SDPA_BC) {
            bc = CPU_SDPA_BC;
        }

        size_t kv_head = ((size_t)b * d.heads_kv + hkv) * Nkv;
        for (uint32_t j = 0u; j < bc; j++) {
            load_row_d(c->k, (kv_head + k0 + j) * D, k_tile + j * D, D,
                       d.dtype);
            load_row_d(c->v, (kv_head + k0 + j) * D, v_tile + j * D, D,
                       d.dtype);
        }
        memset(dk_tile, 0, (size_t)bc * D * sizeof(float));
        memset(dv_tile, 0, (size_t)bc * D * sizeof(float));

        uint32_t q_start = 0u;
        if (d.causal) {
            int64_t qs = (int64_t)k0 - shift;
            q_start = qs <= 0 ? 0u : (qs >= (int64_t)Nq ? Nq : (uint32_t)qs);
        }

        for (uint32_t g_sub = 0u; g_sub < c->gqa; g_sub++) {
            uint32_t hq = hkv * c->gqa + g_sub;
            size_t q_head = ((size_t)b * d.heads_q + hq) * Nq;
            const float *dvec_h =
                c->d_vec + (size_t)(g_rel * c->gqa + g_sub) * Nq;

            for (uint32_t qi = q_start; qi < Nq; qi++) {
                uint32_t valid_bc = bc;
                if (d.causal) {
                    int64_t max_j = (int64_t)qi + shift;
                    if (max_j < (int64_t)k0) {
                        continue;
                    }
                    int64_t lim = max_j - (int64_t)k0 + 1;
                    if (lim < (int64_t)valid_bc) {
                        valid_bc = (uint32_t)lim;
                    }
                }
                load_row_d(c->q, (q_head + qi) * D, q_row, D, d.dtype);
                load_row_d(c->do_in, (q_head + qi) * D, do_row, D, d.dtype);
                float lse_i = c->lse[q_head + qi];
                float di = dvec_h[qi];

                for (uint32_t j = 0u; j < valid_bc; j++) {
                    s_buf[j] =
                        dot_f32_d(q_row, k_tile + j * D, D) * d.scale - lse_i;
                }
                uint32_t j = 0u;
                for (; j + 4u <= valid_bc; j += 4u) {
                    vst1q_f32(s_buf + j, neon_expf4(vld1q_f32(s_buf + j)));
                }
                for (; j < valid_bc; j++) {
                    s_buf[j] = expf(s_buf[j]);
                }
                for (j = 0u; j < valid_bc; j++) {
                    float pij = s_buf[j];
                    float dp = dot_f32_d(do_row, v_tile + j * D, D);
                    float ds = pij * (dp - di) * d.scale;
                    axpy_f32_d(dv_tile + j * D, do_row, pij, D);
                    axpy_f32_d(dk_tile + j * D, q_row, ds, D);
                }
            }
        }
        for (uint32_t j = 0u; j < bc; j++) {
            store_row_d(c->dk, (kv_head + k0 + j) * D, dk_tile + j * D, D,
                        d.dtype);
            store_row_d(c->dv, (kv_head + k0 + j) * D, dv_tile + j * D, D,
                        d.dtype);
        }
    }
}

static void sdpa_bwd_dq_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    sdpa_bwd_cpu_ctx *c = (sdpa_bwd_cpu_ctx *)vctx;
    const bm_train_sdpa_desc d = c->desc;
    const uint32_t D = d.head_dim;
    const uint32_t Nq = d.seq_q;
    const uint32_t Nkv = d.seq_kv;
    const int64_t shift = (int64_t)Nkv - (int64_t)Nq;

    float k_tile[CPU_SDPA_BC * 128u];
    float v_tile[CPU_SDPA_BC * 128u];
    float q_row[128u];
    float do_row[128u];
    float dq_row[128u];
    float s_buf[CPU_SDPA_BC];

    for (;;) {
        uint32_t task =
            atomic_fetch_add_explicit(&c->next_task, 1u, memory_order_relaxed);
        if (task >= c->total_tasks) {
            break;
        }
        uint32_t h_rel = task / c->q_tiles;
        uint32_t qt = task - h_rel * c->q_tiles;
        uint32_t g = c->g_start + (h_rel / c->gqa);
        uint32_t g_sub = h_rel % c->gqa;
        uint32_t b = g / d.heads_kv;
        uint32_t hkv = g % d.heads_kv;
        uint32_t hq = hkv * c->gqa + g_sub;

        uint32_t q0 = qt * 16u;
        uint32_t q1 = q0 + 16u;
        if (q1 > Nq) {
            q1 = Nq;
        }

        size_t q_head = ((size_t)b * d.heads_q + hq) * Nq;
        size_t kv_head = ((size_t)b * d.heads_kv + hkv) * Nkv;
        const float *dvec_h = c->d_vec + (size_t)h_rel * Nq;

        for (uint32_t qi = q0; qi < q1; qi++) {
            load_row_d(c->q, (q_head + qi) * D, q_row, D, d.dtype);
            load_row_d(c->do_in, (q_head + qi) * D, do_row, D, d.dtype);
            memset(dq_row, 0, (size_t)D * sizeof(float));
            float lse_i = c->lse[q_head + qi];
            float di = dvec_h[qi];

            uint32_t k_end = Nkv;
            if (d.causal) {
                int64_t lim = (int64_t)qi + shift + 1;
                k_end = lim <= 0 ? 0u : (lim > (int64_t)Nkv ? Nkv : (uint32_t)lim);
            }
            for (uint32_t k0 = 0u; k0 < k_end; k0 += CPU_SDPA_BC) {
                uint32_t bc = k_end - k0;
                if (bc > CPU_SDPA_BC) {
                    bc = CPU_SDPA_BC;
                }
                for (uint32_t j = 0u; j < bc; j++) {
                    load_row_d(c->k, (kv_head + k0 + j) * D, k_tile + j * D, D,
                               d.dtype);
                    s_buf[j] =
                        dot_f32_d(q_row, k_tile + j * D, D) * d.scale - lse_i;
                }
                uint32_t j = 0u;
                for (; j + 4u <= bc; j += 4u) {
                    vst1q_f32(s_buf + j, neon_expf4(vld1q_f32(s_buf + j)));
                }
                for (; j < bc; j++) {
                    s_buf[j] = expf(s_buf[j]);
                }
                for (j = 0u; j < bc; j++) {
                    load_row_d(c->v, (kv_head + k0 + j) * D, v_tile + j * D, D,
                               d.dtype);
                    float dp = dot_f32_d(do_row, v_tile + j * D, D);
                    float ds = s_buf[j] * (dp - di) * d.scale;
                    axpy_f32_d(dq_row, k_tile + j * D, ds, D);
                }
            }
            store_row_d(c->dq, (q_head + qi) * D, dq_row, D, d.dtype);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_train_sdpa_bwd_groups(const bm_train_sdpa_desc *desc, const void *q,
                             const void *k, const void *v, const void *o,
                             const void *do_in, const float *lse, void *dq,
                             void *dk, void *dv, uint32_t threads,
                             uint32_t g_start, uint32_t g_end)
{
    bm_status st = bm_train_sdpa_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (q == NULL || k == NULL || v == NULL || o == NULL || do_in == NULL ||
        lse == NULL || dq == NULL || dk == NULL || dv == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_TRAIN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    uint32_t total_g = desc->batch * desc->heads_kv;
    if (g_start > g_end || g_end > total_g) {
        return BM_ERR_RANGE;
    }
    size_t eb = bm_train_dtype_bytes(desc->dtype);
    size_t q_bytes =
        (size_t)desc->batch * desc->heads_q * desc->seq_q * desc->head_dim * eb;
    size_t kv_bytes = (size_t)desc->batch * desc->heads_kv * desc->seq_kv *
                      desc->head_dim * eb;
    size_t lse_bytes =
        (size_t)desc->batch * desc->heads_q * desc->seq_q * sizeof(float);
    const void *outs[3] = {dq, dk, dv};
    const size_t out_b[3] = {q_bytes, kv_bytes, kv_bytes};
    const void *ins[6] = {q, k, v, o, do_in, lse};
    const size_t in_b[6] = {q_bytes, kv_bytes, kv_bytes,
                            q_bytes, q_bytes,  lse_bytes};
    for (int i = 0; i < 3; i++) {
        for (int j = i + 1; j < 3; j++) {
            if (ranges_overlap(outs[i], out_b[i], outs[j], out_b[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int j = 0; j < 6; j++) {
            if (ranges_overlap(outs[i], out_b[i], ins[j], in_b[j])) {
                return BM_ERR_ARG;
            }
        }
    }
    if (g_start == g_end) {
        return BM_OK;
    }

    uint32_t gqa = desc->heads_q / desc->heads_kv;
    uint32_t ng = g_end - g_start;
    uint32_t nh = ng * gqa;
    size_t dvec_bytes = (size_t)nh * desc->seq_q * sizeof(float);
    int sc_slot = -1;
    float *d_vec = (float *)cpu_scratch_borrow(dvec_bytes, &sc_slot);
    if (d_vec == NULL) {
        return BM_ERR_MEMORY;
    }

    sdpa_bwd_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.desc = *desc;
    ctx.q = q;
    ctx.k = k;
    ctx.v = v;
    ctx.o = o;
    ctx.do_in = do_in;
    ctx.lse = lse;
    ctx.d_vec = d_vec;
    ctx.dq = dq;
    ctx.dk = dk;
    ctx.dv = dv;
    ctx.g_start = g_start;
    ctx.g_end = g_end;
    ctx.gqa = gqa;
    ctx.q_tiles = (desc->seq_q + 15u) / 16u;
    ctx.kv_tiles = (desc->seq_kv + CPU_SDPA_BC - 1u) / CPU_SDPA_BC;

    // Pass 1: D_vec
    ctx.total_tasks = nh;
    atomic_init(&ctx.next_task, 0u);
    uint32_t p1 = choose_threads(
        threads, nh, (uint64_t)nh * desc->seq_q * desc->head_dim * eb * 2u,
        65536u);
    if (p1 <= 1u) {
        sdpa_bwd_dvec_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(sdpa_bwd_dvec_worker, &ctx, p1);
    }

    // Pass 2: dK, dV
    ctx.total_tasks = ng * ctx.kv_tiles;
    atomic_init(&ctx.next_task, 0u);
    uint64_t flops = (uint64_t)nh * desc->seq_q * desc->seq_kv *
                     desc->head_dim * 6u;
    uint32_t p2 = choose_threads(threads, ctx.total_tasks, flops, 262144u);
    if (p2 <= 1u) {
        sdpa_bwd_dkdv_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(sdpa_bwd_dkdv_worker, &ctx, p2);
    }

    // Pass 3: dQ
    ctx.total_tasks = nh * ctx.q_tiles;
    atomic_init(&ctx.next_task, 0u);
    uint32_t p3 = choose_threads(threads, ctx.total_tasks, flops, 262144u);
    if (p3 <= 1u) {
        sdpa_bwd_dq_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(sdpa_bwd_dq_worker, &ctx, p3);
    }

    cpu_scratch_release(sc_slot, d_vec);
    return BM_OK;
}

bm_status bm_cpu_train_sdpa_bwd(const bm_train_sdpa_desc *desc, const void *q,
                                const void *k, const void *v, const void *o,
                                const void *do_in, const float *lse, void *dq,
                                void *dk, void *dv, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_train_sdpa_bwd_groups(desc, q, k, v, o, do_in, lse, dq, dk,
                                        dv, threads, 0u,
                                        desc->batch * desc->heads_kv);
}

// ---------------------------------------------------------------------------
// 4. Fused RMSNorm Backward
// ---------------------------------------------------------------------------

typedef struct rms_bwd_cpu_ctx {
    const void *x;
    const void *weight;
    const void *dy;
    void *dx;
    float *part_dw; // [parts, dim] float32
    uint32_t row_start;
    uint32_t row_end;
    uint32_t dim;
    float eps;
    bm_train_dtype dtype;
    uint32_t parts;
} rms_bwd_cpu_ctx;

static void rms_bwd_worker(void *vctx, uint32_t idx)
{
    const rms_bwd_cpu_ctx *c = (const rms_bwd_cpu_ctx *)vctx;
    uint32_t total = c->row_end - c->row_start;
    uint32_t r0 = c->row_start + (uint32_t)(((uint64_t)total * idx) / c->parts);
    uint32_t r1 =
        c->row_start + (uint32_t)(((uint64_t)total * (idx + 1u)) / c->parts);
    uint32_t D = c->dim;
    float *dw = c->part_dw + (size_t)idx * D;
    memset(dw, 0, (size_t)D * sizeof(float));
    const float inv_d = 1.0f / (float)D;

    if (c->dtype == BM_TRAIN_F32) {
        const float *w = (const float *)c->weight;
        for (uint32_t r = r0; r < r1; r++) {
            const float *xr = (const float *)c->x + (size_t)r * D;
            const float *dyr = (const float *)c->dy + (size_t)r * D;
            float *dxr = (float *)c->dx + (size_t)r * D;

            float32x4_t sq0 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
            float32x4_t sq2 = vdupq_n_f32(0.0f), sq3 = vdupq_n_f32(0.0f);
            float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
            float32x4_t d2 = vdupq_n_f32(0.0f), d3 = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 16u <= D; j += 16u) {
                float32x4_t x0 = vld1q_f32(xr + j);
                float32x4_t x1 = vld1q_f32(xr + j + 4u);
                float32x4_t x2 = vld1q_f32(xr + j + 8u);
                float32x4_t x3 = vld1q_f32(xr + j + 12u);
                float32x4_t y0 = vmulq_f32(vld1q_f32(dyr + j), vld1q_f32(w + j));
                float32x4_t y1 =
                    vmulq_f32(vld1q_f32(dyr + j + 4u), vld1q_f32(w + j + 4u));
                float32x4_t y2 =
                    vmulq_f32(vld1q_f32(dyr + j + 8u), vld1q_f32(w + j + 8u));
                float32x4_t y3 =
                    vmulq_f32(vld1q_f32(dyr + j + 12u), vld1q_f32(w + j + 12u));
                sq0 = vfmaq_f32(sq0, x0, x0);
                sq1 = vfmaq_f32(sq1, x1, x1);
                sq2 = vfmaq_f32(sq2, x2, x2);
                sq3 = vfmaq_f32(sq3, x3, x3);
                d0 = vfmaq_f32(d0, y0, x0);
                d1 = vfmaq_f32(d1, y1, x1);
                d2 = vfmaq_f32(d2, y2, x2);
                d3 = vfmaq_f32(d3, y3, x3);
            }
            float ss = vaddvq_f32(
                vaddq_f32(vaddq_f32(sq0, sq1), vaddq_f32(sq2, sq3)));
            float dot_yx =
                vaddvq_f32(vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3)));
            for (; j < D; j++) {
                float xv = xr[j];
                ss += xv * xv;
                dot_yx += (dyr[j] * w[j]) * xv;
            }
            float inv = 1.0f / sqrtf(ss * inv_d + c->eps);
            float coeff = inv * inv * (dot_yx * inv_d);
            float32x4_t vinv = vdupq_n_f32(inv);
            float32x4_t vcoeff = vdupq_n_f32(coeff);

            j = 0u;
            for (; j + 16u <= D; j += 16u) {
                float32x4_t x0 = vld1q_f32(xr + j);
                float32x4_t x1 = vld1q_f32(xr + j + 4u);
                float32x4_t x2 = vld1q_f32(xr + j + 8u);
                float32x4_t x3 = vld1q_f32(xr + j + 12u);
                float32x4_t g0 = vld1q_f32(dyr + j);
                float32x4_t g1 = vld1q_f32(dyr + j + 4u);
                float32x4_t g2 = vld1q_f32(dyr + j + 8u);
                float32x4_t g3 = vld1q_f32(dyr + j + 12u);

                float32x4_t dx0 = vmulq_f32(
                    vinv,
                    vfmsq_f32(vmulq_f32(g0, vld1q_f32(w + j)), vcoeff, x0));
                float32x4_t dx1 = vmulq_f32(
                    vinv, vfmsq_f32(vmulq_f32(g1, vld1q_f32(w + j + 4u)),
                                    vcoeff, x1));
                float32x4_t dx2 = vmulq_f32(
                    vinv, vfmsq_f32(vmulq_f32(g2, vld1q_f32(w + j + 8u)),
                                    vcoeff, x2));
                float32x4_t dx3 = vmulq_f32(
                    vinv, vfmsq_f32(vmulq_f32(g3, vld1q_f32(w + j + 12u)),
                                    vcoeff, x3));
                vst1q_f32(dxr + j, dx0);
                vst1q_f32(dxr + j + 4u, dx1);
                vst1q_f32(dxr + j + 8u, dx2);
                vst1q_f32(dxr + j + 12u, dx3);

                vst1q_f32(dw + j, vfmaq_f32(vld1q_f32(dw + j),
                                            vmulq_f32(g0, x0), vinv));
                vst1q_f32(dw + j + 4u, vfmaq_f32(vld1q_f32(dw + j + 4u),
                                                 vmulq_f32(g1, x1), vinv));
                vst1q_f32(dw + j + 8u, vfmaq_f32(vld1q_f32(dw + j + 8u),
                                                 vmulq_f32(g2, x2), vinv));
                vst1q_f32(dw + j + 12u, vfmaq_f32(vld1q_f32(dw + j + 12u),
                                                  vmulq_f32(g3, x3), vinv));
            }
            for (; j < D; j++) {
                float xv = xr[j];
                float gv = dyr[j];
                dxr[j] = inv * (gv * w[j] - coeff * xv);
                dw[j] += gv * xv * inv;
            }
        }
    } else {
        const uint16_t *w = (const uint16_t *)c->weight;
        for (uint32_t r = r0; r < r1; r++) {
            const uint16_t *xr = (const uint16_t *)c->x + (size_t)r * D;
            const uint16_t *dyr = (const uint16_t *)c->dy + (size_t)r * D;
            uint16_t *dxr = (uint16_t *)c->dx + (size_t)r * D;

            float32x4_t sq0 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
            float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 8u <= D; j += 8u) {
                float32x4_t x0, x1, g0, g1, w0, w1;
                load8_f16_to_f32(xr + j, &x0, &x1);
                load8_f16_to_f32(dyr + j, &g0, &g1);
                load8_f16_to_f32(w + j, &w0, &w1);
                sq0 = vfmaq_f32(sq0, x0, x0);
                sq1 = vfmaq_f32(sq1, x1, x1);
                d0 = vfmaq_f32(d0, vmulq_f32(g0, w0), x0);
                d1 = vfmaq_f32(d1, vmulq_f32(g1, w1), x1);
            }
            float ss = vaddvq_f32(vaddq_f32(sq0, sq1));
            float dot_yx = vaddvq_f32(vaddq_f32(d0, d1));
            for (; j < D; j++) {
                float xv = f16_u16_to_f32(xr[j]);
                float gv = f16_u16_to_f32(dyr[j]);
                float wv = f16_u16_to_f32(w[j]);
                ss += xv * xv;
                dot_yx += (gv * wv) * xv;
            }
            float inv = 1.0f / sqrtf(ss * inv_d + c->eps);
            float coeff = inv * inv * (dot_yx * inv_d);
            float32x4_t vinv = vdupq_n_f32(inv);
            float32x4_t vcoeff = vdupq_n_f32(coeff);

            j = 0u;
            for (; j + 8u <= D; j += 8u) {
                float32x4_t x0, x1, g0, g1, w0, w1;
                load8_f16_to_f32(xr + j, &x0, &x1);
                load8_f16_to_f32(dyr + j, &g0, &g1);
                load8_f16_to_f32(w + j, &w0, &w1);
                float32x4_t dx0 =
                    vmulq_f32(vinv, vfmsq_f32(vmulq_f32(g0, w0), vcoeff, x0));
                float32x4_t dx1 =
                    vmulq_f32(vinv, vfmsq_f32(vmulq_f32(g1, w1), vcoeff, x1));
                store8_f32_to_f16(dxr + j, dx0, dx1);
                vst1q_f32(dw + j, vfmaq_f32(vld1q_f32(dw + j),
                                            vmulq_f32(g0, x0), vinv));
                vst1q_f32(dw + j + 4u, vfmaq_f32(vld1q_f32(dw + j + 4u),
                                                 vmulq_f32(g1, x1), vinv));
            }
            for (; j < D; j++) {
                float xv = f16_u16_to_f32(xr[j]);
                float gv = f16_u16_to_f32(dyr[j]);
                float wv = f16_u16_to_f32(w[j]);
                dxr[j] = f32_to_f16_u16(inv * (gv * wv - coeff * xv));
                dw[j] += gv * xv * inv;
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_train_rmsnorm_bwd_rows(const bm_train_rmsnorm_desc *desc, const void *x,
                              const void *weight, const void *dy, void *dx,
                              float *dw_f32_out, uint32_t threads,
                              uint32_t row_start, uint32_t row_end)
{
    bm_status st = bm_train_rmsnorm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (x == NULL || weight == NULL || dy == NULL || dx == NULL ||
        dw_f32_out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_TRAIN_MAX_THREADS || row_start > row_end ||
        row_end > desc->rows) {
        return BM_ERR_RANGE;
    }
    size_t eb = bm_train_dtype_bytes(desc->dtype);
    size_t mat_bytes = (size_t)desc->rows * desc->dim * eb;
    size_t w_bytes = (size_t)desc->dim * eb;
    size_t dw_bytes = (size_t)desc->dim * sizeof(float);
    if (partial_overlap(dx, mat_bytes, x, mat_bytes) ||
        partial_overlap(dx, mat_bytes, dy, mat_bytes) ||
        ranges_overlap(dx, mat_bytes, weight, w_bytes) ||
        ranges_overlap(dx, mat_bytes, dw_f32_out, dw_bytes) ||
        ranges_overlap(dw_f32_out, dw_bytes, x, mat_bytes) ||
        ranges_overlap(dw_f32_out, dw_bytes, weight, w_bytes) ||
        ranges_overlap(dw_f32_out, dw_bytes, dy, mat_bytes)) {
        return BM_ERR_ARG;
    }
    if (row_start == row_end) {
        memset(dw_f32_out, 0, dw_bytes);
        return BM_OK;
    }

    uint32_t nrows = row_end - row_start;
    uint64_t work_bytes = (uint64_t)nrows * desc->dim * eb * 3u;
    uint32_t parts = choose_threads(threads, nrows, work_bytes, 131072u);

    int sc_slot = -1;
    float *part_dw = dw_f32_out;
    if (parts > 1u) {
        size_t need = 0u;
        if (mul_size_ovf((size_t)parts, (size_t)desc->dim, &need) ||
            mul_size_ovf(need, sizeof(float), &need)) {
            return BM_ERR_RANGE;
        }
        part_dw = (float *)cpu_scratch_borrow(need, &sc_slot);
        if (part_dw == NULL) {
            return BM_ERR_MEMORY;
        }
    }

    rms_bwd_cpu_ctx ctx = {
        .x = x,
        .weight = weight,
        .dy = dy,
        .dx = dx,
        .part_dw = part_dw,
        .row_start = row_start,
        .row_end = row_end,
        .dim = desc->dim,
        .eps = desc->eps,
        .dtype = desc->dtype,
        .parts = parts,
    };

    if (parts <= 1u) {
        rms_bwd_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(rms_bwd_worker, &ctx, parts);
        uint32_t D = desc->dim;
        memcpy(dw_f32_out, part_dw, (size_t)D * sizeof(float));
        for (uint32_t p = 1u; p < parts; p++) {
            const float *src = part_dw + (size_t)p * D;
            uint32_t j = 0u;
            for (; j + 8u <= D; j += 8u) {
                vst1q_f32(dw_f32_out + j, vaddq_f32(vld1q_f32(dw_f32_out + j),
                                                    vld1q_f32(src + j)));
                vst1q_f32(dw_f32_out + j + 4u,
                          vaddq_f32(vld1q_f32(dw_f32_out + j + 4u),
                                    vld1q_f32(src + j + 4u)));
            }
            for (; j < D; j++) {
                dw_f32_out[j] += src[j];
            }
        }
        cpu_scratch_release(sc_slot, part_dw);
    }
    return BM_OK;
}

bm_status bm_cpu_train_rmsnorm_bwd(const bm_train_rmsnorm_desc *desc,
                                   const void *x, const void *weight,
                                   const void *dy, void *dx, void *dweight,
                                   uint32_t threads)
{
    bm_status st = bm_train_rmsnorm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (dweight == NULL) {
        return BM_ERR_ARG;
    }
    size_t eb = bm_train_dtype_bytes(desc->dtype);
    size_t mat_bytes = (size_t)desc->rows * desc->dim * eb;
    size_t w_bytes = (size_t)desc->dim * eb;
    if (ranges_overlap(dweight, w_bytes, x, mat_bytes) ||
        ranges_overlap(dweight, w_bytes, weight, w_bytes) ||
        ranges_overlap(dweight, w_bytes, dy, mat_bytes) ||
        ranges_overlap(dweight, w_bytes, dx, mat_bytes)) {
        return BM_ERR_ARG;
    }
    if (desc->dtype == BM_TRAIN_F32) {
        return bm_cpu_train_rmsnorm_bwd_rows(desc, x, weight, dy, dx,
                                             (float *)dweight, threads, 0u,
                                             desc->rows);
    }
    int sc_slot = -1;
    float *dw_f32 = (float *)cpu_scratch_borrow(
        (size_t)desc->dim * sizeof(float), &sc_slot);
    if (dw_f32 == NULL) {
        return BM_ERR_MEMORY;
    }
    st = bm_cpu_train_rmsnorm_bwd_rows(desc, x, weight, dy, dx, dw_f32, threads,
                                       0u, desc->rows);
    if (st == BM_OK) {
        uint16_t *out16 = (uint16_t *)dweight;
        uint32_t j = 0u;
        for (; j + 8u <= desc->dim; j += 8u) {
            store8_f32_to_f16(out16 + j, vld1q_f32(dw_f32 + j),
                              vld1q_f32(dw_f32 + j + 4u));
        }
        for (; j < desc->dim; j++) {
            out16[j] = f32_to_f16_u16(dw_f32[j]);
        }
    }
    cpu_scratch_release(sc_slot, dw_f32);
    return st;
}

// ---------------------------------------------------------------------------
// 5. Fused SwiGLU Backward
// ---------------------------------------------------------------------------

typedef struct swiglu_bwd_cpu_ctx {
    const void *gate;
    const void *up;
    const void *dy;
    void *dgate;
    void *dup;
    uint64_t start;
    uint64_t end;
    bm_train_dtype dtype;
    uint32_t parts;
} swiglu_bwd_cpu_ctx;

static inline void swiglu_bwd_vec4(float32x4_t g, float32x4_t u, float32x4_t dy,
                                   float32x4_t *dg, float32x4_t *du)
{
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t lo = vdupq_n_f32(-88.0f);
    const float32x4_t hi = vdupq_n_f32(88.0f);

    float32x4_t gc = vmaxq_f32(vminq_f32(g, hi), lo);
    float32x4_t sig = vdivq_f32(one, vaddq_f32(one, neon_expf4(vnegq_f32(gc))));
    uint32x4_t is_lo = vcltq_f32(g, lo);
    uint32x4_t is_hi = vcgtq_f32(g, hi);
    sig = vbslq_f32(is_lo, zero, vbslq_f32(is_hi, one, sig));

    float32x4_t silu = vbslq_f32(is_lo, zero, vmulq_f32(g, sig));
    float32x4_t dsilu = vfmaq_f32(sig, silu, vsubq_f32(one, sig));
    dsilu = vbslq_f32(is_lo, zero, vbslq_f32(is_hi, one, dsilu));

    *du = vmulq_f32(dy, silu);
    *dg = vmulq_f32(vmulq_f32(dy, u), dsilu);
}

static inline void swiglu_bwd_scalar(float g, float u, float dy, float *dg,
                                     float *du)
{
    float silu, dsilu;
    if (g < -88.0f) {
        silu = 0.0f;
        dsilu = 0.0f;
    } else if (g > 88.0f) {
        silu = g;
        dsilu = 1.0f;
    } else {
        float sig = 1.0f / (1.0f + expf(-g));
        silu = g * sig;
        dsilu = sig + silu * (1.0f - sig);
    }
    *du = dy * silu;
    *dg = dy * u * dsilu;
}

static void swiglu_bwd_worker(void *vctx, uint32_t idx)
{
    const swiglu_bwd_cpu_ctx *c = (const swiglu_bwd_cpu_ctx *)vctx;
    uint64_t total = c->end - c->start;
    uint64_t i0 = c->start + (total * idx) / c->parts;
    uint64_t i1 = c->start + (total * (idx + 1u)) / c->parts;
    if (idx > 0u) {
        i0 = (i0 + 15u) & ~(uint64_t)15u;
    }
    if (idx + 1u < c->parts) {
        i1 = (i1 + 15u) & ~(uint64_t)15u;
    }
    if (i0 >= i1 || i0 >= c->end) {
        return;
    }
    if (i1 > c->end) {
        i1 = c->end;
    }
    uint64_t n = i1 - i0;

    if (c->dtype == BM_TRAIN_F32) {
        const float *gp = (const float *)c->gate + i0;
        const float *up = (const float *)c->up + i0;
        const float *dp = (const float *)c->dy + i0;
        float *dgp = (float *)c->dgate + i0;
        float *dup = (float *)c->dup + i0;
        uint64_t i = 0u;
        for (; i + 16u <= n; i += 16u) {
            float32x4_t dg0, du0, dg1, du1, dg2, du2, dg3, du3;
            swiglu_bwd_vec4(vld1q_f32(gp + i), vld1q_f32(up + i),
                            vld1q_f32(dp + i), &dg0, &du0);
            swiglu_bwd_vec4(vld1q_f32(gp + i + 4u), vld1q_f32(up + i + 4u),
                            vld1q_f32(dp + i + 4u), &dg1, &du1);
            swiglu_bwd_vec4(vld1q_f32(gp + i + 8u), vld1q_f32(up + i + 8u),
                            vld1q_f32(dp + i + 8u), &dg2, &du2);
            swiglu_bwd_vec4(vld1q_f32(gp + i + 12u), vld1q_f32(up + i + 12u),
                            vld1q_f32(dp + i + 12u), &dg3, &du3);
            vst1q_f32(dgp + i, dg0);
            vst1q_f32(dgp + i + 4u, dg1);
            vst1q_f32(dgp + i + 8u, dg2);
            vst1q_f32(dgp + i + 12u, dg3);
            vst1q_f32(dup + i, du0);
            vst1q_f32(dup + i + 4u, du1);
            vst1q_f32(dup + i + 8u, du2);
            vst1q_f32(dup + i + 12u, du3);
        }
        for (; i < n; i++) {
            float dg, du;
            swiglu_bwd_scalar(gp[i], up[i], dp[i], &dg, &du);
            dgp[i] = dg;
            dup[i] = du;
        }
    } else {
        const uint16_t *gp = (const uint16_t *)c->gate + i0;
        const uint16_t *up = (const uint16_t *)c->up + i0;
        const uint16_t *dp = (const uint16_t *)c->dy + i0;
        uint16_t *dgp = (uint16_t *)c->dgate + i0;
        uint16_t *dup = (uint16_t *)c->dup + i0;
        uint64_t i = 0u;
        for (; i + 8u <= n; i += 8u) {
            float32x4_t g0, g1, u0, u1, y0, y1, dg0, du0, dg1, du1;
            load8_f16_to_f32(gp + i, &g0, &g1);
            load8_f16_to_f32(up + i, &u0, &u1);
            load8_f16_to_f32(dp + i, &y0, &y1);
            swiglu_bwd_vec4(g0, u0, y0, &dg0, &du0);
            swiglu_bwd_vec4(g1, u1, y1, &dg1, &du1);
            store8_f32_to_f16(dgp + i, dg0, dg1);
            store8_f32_to_f16(dup + i, du0, du1);
        }
        for (; i < n; i++) {
            float dg, du;
            swiglu_bwd_scalar(f16_u16_to_f32(gp[i]), f16_u16_to_f32(up[i]),
                              f16_u16_to_f32(dp[i]), &dg, &du);
            dgp[i] = f32_to_f16_u16(dg);
            dup[i] = f32_to_f16_u16(du);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_train_swiglu_bwd_range(const bm_train_swiglu_desc *desc,
                              const void *gate, const void *up, const void *dy,
                              void *dgate, void *dup, uint64_t elem_start,
                              uint64_t elem_end, uint32_t threads)
{
    bm_status st = bm_train_swiglu_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (gate == NULL || up == NULL || dy == NULL || dgate == NULL ||
        dup == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_TRAIN_MAX_THREADS || elem_start > elem_end ||
        elem_end > desc->count) {
        return BM_ERR_RANGE;
    }
    size_t eb = bm_train_dtype_bytes(desc->dtype);
    size_t bytes = (size_t)desc->count * eb;
    if (ranges_overlap(dgate, bytes, dup, bytes) ||
        partial_overlap(dgate, bytes, gate, bytes) ||
        partial_overlap(dgate, bytes, up, bytes) ||
        partial_overlap(dgate, bytes, dy, bytes) ||
        partial_overlap(dup, bytes, gate, bytes) ||
        partial_overlap(dup, bytes, up, bytes) ||
        partial_overlap(dup, bytes, dy, bytes)) {
        return BM_ERR_ARG;
    }
    if (elem_start == elem_end) {
        return BM_OK;
    }
    uint64_t n = elem_end - elem_start;
    uint64_t work_bytes = n * eb * 5u;
    uint32_t parts =
        choose_threads(threads, (n + 1023u) / 1024u, work_bytes, 65536u);

    swiglu_bwd_cpu_ctx ctx = {
        .gate = gate,
        .up = up,
        .dy = dy,
        .dgate = dgate,
        .dup = dup,
        .start = elem_start,
        .end = elem_end,
        .dtype = desc->dtype,
        .parts = parts,
    };

    if (parts <= 1u) {
        swiglu_bwd_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(swiglu_bwd_worker, &ctx, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_train_swiglu_bwd(const bm_train_swiglu_desc *desc,
                                  const void *gate, const void *up,
                                  const void *dy, void *dgate, void *dup,
                                  uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_train_swiglu_bwd_range(desc, gate, up, dy, dgate, dup, 0u,
                                         desc->count, threads);
}
