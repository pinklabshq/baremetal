// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>
#include <baremetal/wavelet.h>

#include "sme_pool.h"

#define WAVELET_CPU_SCRATCH_SLOTS 4u
#define WAVELET_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define WAVELET_MAX_ELEMS ((size_t)1u << 30)
#define WAVELET_PI 3.14159265358979323846264338327950288
#define WAVELET_MAD_CONST 0.6745f
#define WAVELET_SURE_BINS 256u
#define WAVELET_CS_MRI_MIN_DIM 8u
#define WAVELET_CS_MRI_MAX_DIM 2048u
#define WAVELET_CS_MRI_MAX_ITERS 2048u
#define WAVELET_CS_MRI_MAX_TV_ITERS 256u
#define WAVELET_CS_MRI_DEFAULT_TV_ITERS 4u

// Exact Daubechies-Sweldens / JPEG 2000 lifting constants (float32).
#define W_HAAR_SQRT2 1.4142135623730950488f
#define W_HAAR_INV_SQRT2 0.7071067811865475244f

#define W_CDF53_ALPHA (-0.5f)
#define W_CDF53_BETA 0.25f

#define W_CDF97_ALPHA (-1.586134342059924f)
#define W_CDF97_BETA (-0.052980118572961f)
#define W_CDF97_GAMMA 0.882911075530934f
#define W_CDF97_DELTA 0.443506852043971f
#define W_CDF97_KL 1.1496043988602418f
#define W_CDF97_KH 0.8698644516247808f

#define W_DB4_C0 1.7320508075688772935f
#define W_DB4_C1 0.4330127018922193234f
#define W_DB4_C2 (-0.0669872981077806766f)
#define W_DB4_KL 0.5176380902050415247f
#define W_DB4_KH 1.9318516525781365735f

static pthread_once_t g_wav_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_wav_pcores = 1u;

static void detect_wav_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_WAVELET_MAX_THREADS) {
        cores = BM_WAVELET_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_wav_pcores = cores;
}

static uint32_t wav_pcores(void)
{
    pthread_once(&g_wav_pcores_once, detect_wav_pcores);
    return g_wav_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? wav_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) {
        n = BM_SME_MAX_THREADS;
    }
    if (min_per_thread > 0u) {
        uint64_t cap = work_items / min_per_thread;
        if (cap < 1u) {
            cap = 1u;
        }
        if ((uint64_t)n > cap) {
            n = (uint32_t)cap;
        }
    }
    if ((uint64_t)n > work_items) {
        n = work_items > 0u ? (uint32_t)work_items : 1u;
    }
    return n < 1u ? 1u : n;
}

// ---------------------------------------------------------------------------
// Bounded CPU Scratch Cache (<= 32 MiB Total, __attribute__((destructor)))
// ---------------------------------------------------------------------------

typedef struct wav_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} wav_scratch_slot;

static pthread_mutex_t g_wav_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static wav_scratch_slot g_wav_scratch[WAVELET_CPU_SCRATCH_SLOTS];
static size_t g_wav_scratch_total_cap = 0u;

static void *wav_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    if (bytes <= WAVELET_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_wav_scratch_lock);
        for (uint32_t i = 0u; i < WAVELET_CPU_SCRATCH_SLOTS; i++) {
            if (!g_wav_scratch[i].in_use && g_wav_scratch[i].cap >= bytes) {
                g_wav_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_wav_scratch[i].ptr;
                pthread_mutex_unlock(&g_wav_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < WAVELET_CPU_SCRATCH_SLOTS; i++) {
            if (!g_wav_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_wav_scratch[i].cap;
                if (g_wav_scratch_total_cap - cur_cap + new_cap <=
                    WAVELET_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_wav_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_wav_scratch_lock);
                        return NULL;
                    }
                    g_wav_scratch_total_cap =
                        g_wav_scratch_total_cap - cur_cap + new_cap;
                    g_wav_scratch[i].ptr = np;
                    g_wav_scratch[i].cap = new_cap;
                    g_wav_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_wav_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_wav_scratch_lock);
    }
    return malloc(bytes);
}

static void wav_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_wav_scratch_lock);
        g_wav_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_wav_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_wavelet_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_wav_scratch_lock);
    for (uint32_t i = 0u; i < WAVELET_CPU_SCRATCH_SLOTS; i++) {
        free(g_wav_scratch[i].ptr);
        g_wav_scratch[i].ptr = NULL;
        g_wav_scratch[i].cap = 0u;
        g_wav_scratch[i].in_use = 0;
    }
    g_wav_scratch_total_cap = 0u;
    pthread_mutex_unlock(&g_wav_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Overlap, & Descriptor Validation
// ---------------------------------------------------------------------------

static inline int mul_ovf_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int ptrs_overlap(const void *a, size_t a_bytes, const void *b,
                               size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    const uintptr_t pa = (uintptr_t)a;
    const uintptr_t pb = (uintptr_t)b;
    if (pa == pb) {
        return 1;
    }
    if (pa < pb) {
        return (pb - pa) < a_bytes;
    }
    return (pa - pb) < b_bytes;
}

static inline int ptrs_partial_overlap(const void *in, const void *out,
                                       size_t bytes)
{
    if (in == out) {
        return 0;
    }
    return ptrs_overlap(in, bytes, out, bytes);
}

static inline int valid_family(bm_wavelet_family f)
{
    return f >= BM_WAVELET_HAAR && f <= BM_WAVELET_DB4;
}

static inline int valid_boundary(bm_wavelet_boundary b)
{
    return b >= BM_WAVELET_SYMMETRIC && b <= BM_WAVELET_PERIODIC;
}

static inline int valid_thresh_mode(bm_wavelet_thresh_mode m)
{
    return m >= BM_WAVELET_THRESH_SOFT && m <= BM_WAVELET_THRESH_GARROTE;
}

static inline int valid_shrink_rule(bm_wavelet_shrink_rule r)
{
    return r >= BM_WAVELET_SHRINK_FIXED && r <= BM_WAVELET_SHRINK_SURESHRINK;
}

static inline int is_pow2_u32(uint32_t v)
{
    return v != 0u && (v & (v - 1u)) == 0u;
}

uint32_t bm_wavelet_max_levels(uint32_t len)
{
    uint32_t l = 0u;
    while (len >= 2u && l < BM_WAVELET_MAX_LEVELS) {
        len = (len + 1u) / 2u;
        l++;
    }
    return l;
}

bm_status bm_wavelet_params_check(const bm_wavelet_params *params,
                                  uint32_t allowed_flags)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_WAVELET_MAX_THREADS ||
        (params->flags & ~allowed_flags) != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_wavelet_1d_desc_check(const bm_wavelet_1d_desc *desc)
{
    if (desc == NULL || desc->batch == 0u || desc->n < 2u ||
        desc->levels == 0u || !valid_family(desc->family) ||
        !valid_boundary(desc->boundary) || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->levels > bm_wavelet_max_levels(desc->n)) {
        return BM_ERR_RANGE;
    }
    size_t elems = 0u, bytes = 0u;
    if (mul_ovf_sz((size_t)desc->batch, (size_t)desc->n, &elems) ||
        elems > WAVELET_MAX_ELEMS ||
        mul_ovf_sz(elems, sizeof(float), &bytes)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_wavelet_2d_desc_check(const bm_wavelet_2d_desc *desc)
{
    if (desc == NULL || desc->batch == 0u || desc->height < 2u ||
        desc->width < 2u || desc->levels == 0u ||
        !valid_family(desc->family) || !valid_boundary(desc->boundary) ||
        desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t min_d =
        desc->height < desc->width ? desc->height : desc->width;
    if (desc->levels > bm_wavelet_max_levels(min_d)) {
        return BM_ERR_RANGE;
    }
    size_t hw = 0u, elems = 0u, bytes = 0u;
    if (mul_ovf_sz((size_t)desc->height, (size_t)desc->width, &hw) ||
        mul_ovf_sz((size_t)desc->batch, hw, &elems) ||
        elems > WAVELET_MAX_ELEMS ||
        mul_ovf_sz(elems, sizeof(float), &bytes)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_wavelet_3d_desc_check(const bm_wavelet_3d_desc *desc)
{
    if (desc == NULL || desc->batch == 0u || desc->depth < 2u ||
        desc->height < 2u || desc->width < 2u || desc->levels == 0u ||
        !valid_family(desc->family) || !valid_boundary(desc->boundary) ||
        desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    uint32_t min_d = desc->depth < desc->height ? desc->depth : desc->height;
    if (desc->width < min_d) {
        min_d = desc->width;
    }
    if (desc->levels > bm_wavelet_max_levels(min_d)) {
        return BM_ERR_RANGE;
    }
    size_t hw = 0u, dhw = 0u, elems = 0u, bytes = 0u;
    if (mul_ovf_sz((size_t)desc->height, (size_t)desc->width, &hw) ||
        mul_ovf_sz((size_t)desc->depth, hw, &dhw) ||
        mul_ovf_sz((size_t)desc->batch, dhw, &elems) ||
        elems > WAVELET_MAX_ELEMS ||
        mul_ovf_sz(elems, sizeof(float), &bytes)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_wavelet_denoise_2d_desc_check(
    const bm_wavelet_denoise_2d_desc *desc)
{
    if (desc == NULL || desc->batch == 0u || desc->height < 2u ||
        desc->width < 2u || desc->levels == 0u ||
        !valid_family(desc->family) || !valid_boundary(desc->boundary) ||
        !valid_thresh_mode(desc->thresh_mode) ||
        !valid_shrink_rule(desc->rule) || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->threshold) || !isfinite(desc->sigma_override)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->threshold < 0.0f || desc->sigma_override < 0.0f) {
        return BM_ERR_RANGE;
    }
    const uint32_t min_d =
        desc->height < desc->width ? desc->height : desc->width;
    if (desc->levels > bm_wavelet_max_levels(min_d)) {
        return BM_ERR_RANGE;
    }
    size_t hw = 0u, elems = 0u, bytes = 0u;
    if (mul_ovf_sz((size_t)desc->height, (size_t)desc->width, &hw) ||
        mul_ovf_sz((size_t)desc->batch, hw, &elems) ||
        elems > WAVELET_MAX_ELEMS ||
        mul_ovf_sz(elems, sizeof(float), &bytes)) {
        return BM_ERR_RANGE;
    }
    if (desc->rule == BM_WAVELET_SHRINK_FIXED) {
        if (!isfinite(desc->threshold * desc->threshold)) {
            return BM_ERR_RANGE;
        }
    }
    if (desc->sigma_override > 0.0f) {
        const float s = desc->sigma_override;
        const float visu_mul = sqrtf(2.0f * logf((float)hw));
        if (!isfinite(s * s) || !isfinite(1.0f / s) ||
            !isfinite(s * visu_mul)) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_wavelet_cs_mri_desc_check(const bm_wavelet_cs_mri_desc *desc)
{
    const uint32_t allowed =
        BM_WAVELET_CS_MRI_THRESH_LL | BM_WAVELET_CS_MRI_REAL_PROJ;
    if (desc == NULL || desc->batch == 0u || desc->levels == 0u ||
        desc->max_iters == 0u || !is_pow2_u32(desc->height) ||
        !is_pow2_u32(desc->width) || !valid_family(desc->family) ||
        !valid_boundary(desc->boundary) || (desc->flags & ~allowed) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->lambda_w) || !isfinite(desc->lambda_tv) ||
        !isfinite(desc->step_size)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->height < WAVELET_CS_MRI_MIN_DIM ||
        desc->height > WAVELET_CS_MRI_MAX_DIM ||
        desc->width < WAVELET_CS_MRI_MIN_DIM ||
        desc->width > WAVELET_CS_MRI_MAX_DIM ||
        desc->max_iters > WAVELET_CS_MRI_MAX_ITERS ||
        desc->tv_iters > WAVELET_CS_MRI_MAX_TV_ITERS ||
        desc->lambda_w < 0.0f || desc->lambda_tv < 0.0f ||
        desc->step_size < 0.0f) {
        return BM_ERR_RANGE;
    }
    const uint32_t min_d =
        desc->height < desc->width ? desc->height : desc->width;
    if (desc->levels > bm_wavelet_max_levels(min_d)) {
        return BM_ERR_RANGE;
    }
    const float step = desc->step_size > 0.0f ? desc->step_size : 1.0f;
    if (!isfinite(step * desc->lambda_w) || !isfinite(step * desc->lambda_tv)) {
        return BM_ERR_RANGE;
    }
    if (desc->lambda_tv > 0.0f) {
        const float tau_tv = step * desc->lambda_tv;
        if (tau_tv <= 0.0f || !isfinite(tau_tv) || !isfinite(1.0f / tau_tv)) {
            return BM_ERR_RANGE;
        }
    }
    size_t hw = 0u, bhw = 0u, elems = 0u, bytes = 0u;
    if (mul_ovf_sz((size_t)desc->height, (size_t)desc->width, &hw) ||
        mul_ovf_sz((size_t)desc->batch, hw, &bhw) ||
        mul_ovf_sz(bhw, 2u, &elems) || elems > WAVELET_MAX_ELEMS ||
        mul_ovf_sz(elems, sizeof(float), &bytes)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Exact NEON Finite Guard & 1D Single-Level Lifting Primitives
// ---------------------------------------------------------------------------

static inline uint32_t check_finite_buf(const float *p, size_t n)
{
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    uint32x4_t acc = vdupq_n_u32(0u);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        uint32x4_t bits = vreinterpretq_u32_f32(vld1q_f32(p + i));
        acc = vorrq_u32(acc, vceqq_u32(vandq_u32(bits, exp_m), exp_m));
    }
    uint32_t bad = vmaxvq_u32(acc) != 0u ? 1u : 0u;
    for (; i < n; i++) {
        if (!isfinite(p[i])) {
            bad = 1u;
        }
    }
    return bad;
}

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

// In-place predict step on polyphase split:
//   d[k] += coeff * (s[k] + s_right(k)) for k = 0 .. nH - 1.
static inline void lift1d_predict(float *s, float *d, uint32_t nL, uint32_t nH,
                                  float coeff, bm_wavelet_boundary bnd)
{
    const uint32_t interior = nH > 0u ? nH - 1u : 0u;
    uint32_t k = 0u;
    const float32x4_t vc = vdupq_n_f32(coeff);
    for (; k + 4u <= interior; k += 4u) {
        float32x4_t s0 = vld1q_f32(s + k);
        float32x4_t s1 = vld1q_f32(s + k + 1u);
        float32x4_t dv = vld1q_f32(d + k);
        vst1q_f32(d + k, vfmaq_f32(dv, vc, vaddq_f32(s0, s1)));
    }
    for (; k < interior; k++) {
        d[k] += coeff * (s[k] + s[k + 1u]);
    }
    if (nH > 0u) {
        const uint32_t last = nH - 1u;
        const float sr =
            (last + 1u < nL)
                ? s[last + 1u]
                : (bnd == BM_WAVELET_SYMMETRIC ? s[nL - 1u] : s[0u]);
        d[last] += coeff * (s[last] + sr);
    }
}

// In-place update step on polyphase split:
//   s[k] += coeff * (d_left(k) + d_right(k)) for k = 0 .. nL - 1.
static inline void lift1d_update(float *s, const float *d, uint32_t nL,
                                 uint32_t nH, float coeff,
                                 bm_wavelet_boundary bnd)
{
    if (nL == 0u || nH == 0u) {
        return;
    }
    // k = 0
    {
        const float dl = (bnd == BM_WAVELET_SYMMETRIC) ? d[0u] : d[nH - 1u];
        s[0u] += coeff * (dl + d[0u]);
    }
    uint32_t k = 1u;
    const float32x4_t vc = vdupq_n_f32(coeff);
    for (; k + 4u <= nH; k += 4u) {
        float32x4_t dm = vld1q_f32(d + k - 1u);
        float32x4_t dp = vld1q_f32(d + k);
        float32x4_t sv = vld1q_f32(s + k);
        vst1q_f32(s + k, vfmaq_f32(sv, vc, vaddq_f32(dm, dp)));
    }
    for (; k < nH; k++) {
        s[k] += coeff * (d[k - 1u] + d[k]);
    }
    // Odd N: k = nH == nL - 1
    if (nL > nH) {
        const float dr = (bnd == BM_WAVELET_SYMMETRIC) ? d[nH - 1u] : d[0u];
        s[nH] += coeff * (d[nH - 1u] + dr);
    }
}

// Single-level 1D forward lifting: src[0..n-1] -> dst[0..nL-1]=L, dst[nL..n-1]=H.
// Uses tmp[0..n-1] if src == dst; writes directly to dst when src != dst.
static uint32_t dwt1d_step_f32(const float *src, float *dst, float *tmp,
                               uint32_t n, bm_wavelet_family fam,
                               bm_wavelet_boundary bnd)
{
    if (n < 2u) {
        if (src != dst && n == 1u) {
            dst[0] = src[0];
        }
        return (n == 1u && !isfinite(dst[0])) ? 1u : 0u;
    }
    const uint32_t nL = (n + 1u) / 2u;
    const uint32_t nH = n / 2u;
    float *s = (src == dst) ? tmp : dst;
    float *d = s + nL;

    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    uint32x4_t nf_v = vdupq_n_u32(0u);
    uint32_t k = 0u;

    if (fam == BM_WAVELET_HAAR) {
        const float32x4_t v_isq2 = vdupq_n_f32(W_HAAR_INV_SQRT2);
        for (; k + 4u <= nH; k += 4u) {
            float32x4x2_t p = vld2q_f32(src + 2u * k);
            uint32x4_t b0 = vreinterpretq_u32_f32(p.val[0]);
            uint32x4_t b1 = vreinterpretq_u32_f32(p.val[1]);
            nf_v = vorrq_u32(nf_v, vceqq_u32(vandq_u32(b0, exp_m), exp_m));
            nf_v = vorrq_u32(nf_v, vceqq_u32(vandq_u32(b1, exp_m), exp_m));
            float32x4_t sv = vmulq_f32(vaddq_f32(p.val[0], p.val[1]), v_isq2);
            float32x4_t dv = vmulq_f32(vsubq_f32(p.val[1], p.val[0]), v_isq2);
            vst1q_f32(s + k, sv);
            vst1q_f32(d + k, dv);
        }
        uint32_t nf = vmaxvq_u32(nf_v) != 0u ? 1u : 0u;
        for (; k < nH; k++) {
            const float x0 = src[2u * k];
            const float x1 = src[2u * k + 1u];
            if (!isfinite(x0) || !isfinite(x1)) {
                nf = 1u;
            }
            s[k] = (x0 + x1) * W_HAAR_INV_SQRT2;
            d[k] = (x1 - x0) * W_HAAR_INV_SQRT2;
        }
        if (nL > nH) {
            const float xl = src[2u * nH];
            if (!isfinite(xl)) {
                nf = 1u;
            }
            s[nH] = xl;
        }
        if (src == dst) {
            memcpy(dst, s, (size_t)n * sizeof(float));
        }
        return nf | check_finite_buf(dst, n);
    }

    // Polyphase deinterleave with NEON vld2q_f32.
    for (; k + 4u <= nH; k += 4u) {
        float32x4x2_t p = vld2q_f32(src + 2u * k);
        uint32x4_t b0 = vreinterpretq_u32_f32(p.val[0]);
        uint32x4_t b1 = vreinterpretq_u32_f32(p.val[1]);
        nf_v = vorrq_u32(nf_v, vceqq_u32(vandq_u32(b0, exp_m), exp_m));
        nf_v = vorrq_u32(nf_v, vceqq_u32(vandq_u32(b1, exp_m), exp_m));
        vst1q_f32(s + k, p.val[0]);
        vst1q_f32(d + k, p.val[1]);
    }
    uint32_t nf = vmaxvq_u32(nf_v) != 0u ? 1u : 0u;
    for (; k < nH; k++) {
        const float x0 = src[2u * k];
        const float x1 = src[2u * k + 1u];
        if (!isfinite(x0) || !isfinite(x1)) {
            nf = 1u;
        }
        s[k] = x0;
        d[k] = x1;
    }
    if (nL > nH) {
        const float xl = src[2u * nH];
        if (!isfinite(xl)) {
            nf = 1u;
        }
        s[nH] = xl;
    }

    if (fam == BM_WAVELET_CDF53) {
        lift1d_predict(s, d, nL, nH, W_CDF53_ALPHA, bnd);
        lift1d_update(s, d, nL, nH, W_CDF53_BETA, bnd);
    } else if (fam == BM_WAVELET_CDF97) {
        lift1d_predict(s, d, nL, nH, W_CDF97_ALPHA, bnd);
        lift1d_update(s, d, nL, nH, W_CDF97_BETA, bnd);
        lift1d_predict(s, d, nL, nH, W_CDF97_GAMMA, bnd);
        lift1d_update(s, d, nL, nH, W_CDF97_DELTA, bnd);
        const float32x4_t vkl = vdupq_n_f32(W_CDF97_KL);
        const float32x4_t vkh = vdupq_n_f32(W_CDF97_KH);
        uint32_t i = 0u;
        for (; i + 4u <= nL; i += 4u) {
            vst1q_f32(s + i, vmulq_f32(vld1q_f32(s + i), vkl));
        }
        for (; i < nL; i++) {
            s[i] *= W_CDF97_KL;
        }
        i = 0u;
        for (; i + 4u <= nH; i += 4u) {
            vst1q_f32(d + i, vmulq_f32(vld1q_f32(d + i), vkh));
        }
        for (; i < nH; i++) {
            d[i] *= W_CDF97_KH;
        }
    } else {
        // DB4 orthogonal 3-step lifting on [0..nH-1]; odd tail s[nH] stays fixed.
        const float32x4_t vc0 = vdupq_n_f32(W_DB4_C0);
        uint32_t i = 0u;
        for (; i + 4u <= nH; i += 4u) {
            vst1q_f32(s + i, vfmaq_f32(vld1q_f32(s + i), vc0, vld1q_f32(d + i)));
        }
        for (; i < nH; i++) {
            s[i] += W_DB4_C0 * d[i];
        }
        {
            const float sp = (bnd == BM_WAVELET_SYMMETRIC) ? s[0u] : s[nH - 1u];
            d[0u] -= W_DB4_C1 * s[0u] + W_DB4_C2 * sp;
        }
        const float32x4_t vc1 = vdupq_n_f32(-W_DB4_C1);
        const float32x4_t vc2 = vdupq_n_f32(-W_DB4_C2);
        i = 1u;
        for (; i + 4u <= nH; i += 4u) {
            float32x4_t dv = vld1q_f32(d + i);
            dv = vfmaq_f32(dv, vc1, vld1q_f32(s + i));
            dv = vfmaq_f32(dv, vc2, vld1q_f32(s + i - 1u));
            vst1q_f32(d + i, dv);
        }
        for (; i < nH; i++) {
            d[i] -= W_DB4_C1 * s[i] + W_DB4_C2 * s[i - 1u];
        }
        const uint32_t lim = nH > 0u ? nH - 1u : 0u;
        i = 0u;
        for (; i + 4u <= lim; i += 4u) {
            vst1q_f32(s + i, vsubq_f32(vld1q_f32(s + i), vld1q_f32(d + i + 1u)));
        }
        for (; i < lim; i++) {
            s[i] -= d[i + 1u];
        }
        if (nH > 0u) {
            const float dn = (bnd == BM_WAVELET_SYMMETRIC) ? d[nH - 1u] : d[0u];
            s[nH - 1u] -= dn;
        }
        const float32x4_t vkl = vdupq_n_f32(W_DB4_KL);
        const float32x4_t vkh = vdupq_n_f32(W_DB4_KH);
        i = 0u;
        for (; i + 4u <= nH; i += 4u) {
            vst1q_f32(s + i, vmulq_f32(vld1q_f32(s + i), vkl));
            vst1q_f32(d + i, vmulq_f32(vld1q_f32(d + i), vkh));
        }
        for (; i < nH; i++) {
            s[i] *= W_DB4_KL;
            d[i] *= W_DB4_KH;
        }
    }

    if (src == dst) {
        memcpy(dst, s, (size_t)n * sizeof(float));
    }
    return nf | check_finite_buf(dst, n);
}

// Single-level 1D inverse lifting: src[0..nL-1]=L, src[nL..n-1]=H -> dst[0..n-1].
static uint32_t idwt1d_step_f32(const float *src, float *dst, float *tmp,
                                uint32_t n, bm_wavelet_family fam,
                                bm_wavelet_boundary bnd)
{
    if (n < 2u) {
        if (src != dst && n == 1u) {
            dst[0] = src[0];
        }
        return (n == 1u && !isfinite(dst[0])) ? 1u : 0u;
    }
    const uint32_t nL = (n + 1u) / 2u;
    const uint32_t nH = n / 2u;
    uint32_t nf = check_finite_buf(src, n);

    if (fam == BM_WAVELET_HAAR) {
        const float *s = src;
        const float *d = src + nL;
        if (src == dst) {
            memcpy(tmp, src, (size_t)n * sizeof(float));
            s = tmp;
            d = tmp + nL;
        }
        const float32x4_t v_isq2 = vdupq_n_f32(W_HAAR_INV_SQRT2);
        uint32_t k = 0u;
        for (; k + 4u <= nH; k += 4u) {
            float32x4_t sv = vld1q_f32(s + k);
            float32x4_t dv = vld1q_f32(d + k);
            float32x4x2_t p;
            p.val[0] = vmulq_f32(vsubq_f32(sv, dv), v_isq2);
            p.val[1] = vmulq_f32(vaddq_f32(sv, dv), v_isq2);
            vst2q_f32(dst + 2u * k, p);
        }
        for (; k < nH; k++) {
            dst[2u * k] = (s[k] - d[k]) * W_HAAR_INV_SQRT2;
            dst[2u * k + 1u] = (s[k] + d[k]) * W_HAAR_INV_SQRT2;
        }
        if (nL > nH) {
            dst[2u * nH] = s[nH];
        }
        return nf | check_finite_buf(dst, n);
    }

    float *s = tmp;
    float *d = tmp + nL;
    memcpy(s, src, (size_t)n * sizeof(float));

    if (fam == BM_WAVELET_CDF53) {
        lift1d_update(s, d, nL, nH, -W_CDF53_BETA, bnd);
        lift1d_predict(s, d, nL, nH, -W_CDF53_ALPHA, bnd);
    } else if (fam == BM_WAVELET_CDF97) {
        const float32x4_t vkh = vdupq_n_f32(W_CDF97_KH);
        const float32x4_t vkl = vdupq_n_f32(W_CDF97_KL);
        uint32_t i = 0u;
        for (; i + 4u <= nL; i += 4u) {
            vst1q_f32(s + i, vmulq_f32(vld1q_f32(s + i), vkh));
        }
        for (; i < nL; i++) {
            s[i] *= W_CDF97_KH;
        }
        i = 0u;
        for (; i + 4u <= nH; i += 4u) {
            vst1q_f32(d + i, vmulq_f32(vld1q_f32(d + i), vkl));
        }
        for (; i < nH; i++) {
            d[i] *= W_CDF97_KL;
        }
        lift1d_update(s, d, nL, nH, -W_CDF97_DELTA, bnd);
        lift1d_predict(s, d, nL, nH, -W_CDF97_GAMMA, bnd);
        lift1d_update(s, d, nL, nH, -W_CDF97_BETA, bnd);
        lift1d_predict(s, d, nL, nH, -W_CDF97_ALPHA, bnd);
    } else {
        // DB4 inverse
        const float32x4_t vkh = vdupq_n_f32(W_DB4_KH);
        const float32x4_t vkl = vdupq_n_f32(W_DB4_KL);
        uint32_t i = 0u;
        for (; i + 4u <= nH; i += 4u) {
            vst1q_f32(s + i, vmulq_f32(vld1q_f32(s + i), vkh));
            vst1q_f32(d + i, vmulq_f32(vld1q_f32(d + i), vkl));
        }
        for (; i < nH; i++) {
            s[i] *= W_DB4_KH;
            d[i] *= W_DB4_KL;
        }
        const uint32_t lim = nH > 0u ? nH - 1u : 0u;
        i = 0u;
        for (; i + 4u <= lim; i += 4u) {
            vst1q_f32(s + i, vaddq_f32(vld1q_f32(s + i), vld1q_f32(d + i + 1u)));
        }
        for (; i < lim; i++) {
            s[i] += d[i + 1u];
        }
        if (nH > 0u) {
            const float dn = (bnd == BM_WAVELET_SYMMETRIC) ? d[nH - 1u] : d[0u];
            s[nH - 1u] += dn;
        }
        {
            const float sp = (bnd == BM_WAVELET_SYMMETRIC) ? s[0u] : s[nH - 1u];
            d[0u] += W_DB4_C1 * s[0u] + W_DB4_C2 * sp;
        }
        const float32x4_t vc1 = vdupq_n_f32(W_DB4_C1);
        const float32x4_t vc2 = vdupq_n_f32(W_DB4_C2);
        i = 1u;
        for (; i + 4u <= nH; i += 4u) {
            float32x4_t dv = vld1q_f32(d + i);
            dv = vfmaq_f32(dv, vc1, vld1q_f32(s + i));
            dv = vfmaq_f32(dv, vc2, vld1q_f32(s + i - 1u));
            vst1q_f32(d + i, dv);
        }
        for (; i < nH; i++) {
            d[i] += W_DB4_C1 * s[i] + W_DB4_C2 * s[i - 1u];
        }
        const float32x4_t vnc0 = vdupq_n_f32(-W_DB4_C0);
        i = 0u;
        for (; i + 4u <= nH; i += 4u) {
            vst1q_f32(s + i, vfmaq_f32(vld1q_f32(s + i), vnc0, vld1q_f32(d + i)));
        }
        for (; i < nH; i++) {
            s[i] -= W_DB4_C0 * d[i];
        }
    }

    // Interleave s and d back into dst with NEON vst2q_f32.
    uint32_t k = 0u;
    for (; k + 4u <= nH; k += 4u) {
        float32x4x2_t p;
        p.val[0] = vld1q_f32(s + k);
        p.val[1] = vld1q_f32(d + k);
        vst2q_f32(dst + 2u * k, p);
    }
    for (; k < nH; k++) {
        dst[2u * k] = s[k];
        dst[2u * k + 1u] = d[k];
    }
    if (nL > nH) {
        dst[2u * nH] = s[nH];
    }
    return nf | check_finite_buf(dst, n);
}

// ---------------------------------------------------------------------------
// Cache-Blocked Vertical-Strip NEON Lifting (for 2D Columns & 3D Z-Pencils)
// Processes `w_blk` contiguous floats per row (stride `row_stride`) at once
// inside L1-resident scratch buffers s[nL * w_blk] and d[nH * w_blk].
// ---------------------------------------------------------------------------

static inline void vstrip_axpy_sum(float *dst, const float *a, const float *b,
                                   uint32_t w, float coeff)
{
    const float32x4_t vc = vdupq_n_f32(coeff);
    uint32_t c = 0u;
    for (; c + 4u <= w; c += 4u) {
        float32x4_t dv = vld1q_f32(dst + c);
        float32x4_t av = vld1q_f32(a + c);
        float32x4_t bv = vld1q_f32(b + c);
        vst1q_f32(dst + c, vfmaq_f32(dv, vc, vaddq_f32(av, bv)));
    }
    for (; c < w; c++) {
        dst[c] += coeff * (a[c] + b[c]);
    }
}

static inline void vstrip_scale(float *dst, uint32_t n_rows, uint32_t w,
                                float sc)
{
    const size_t total = (size_t)n_rows * (size_t)w;
    const float32x4_t vs = vdupq_n_f32(sc);
    size_t i = 0u;
    for (; i + 4u <= total; i += 4u) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vs));
    }
    for (; i < total; i++) {
        dst[i] *= sc;
    }
}

static inline void vstrip_predict(float *s, float *d, uint32_t nL, uint32_t nH,
                                  uint32_t w, float coeff,
                                  bm_wavelet_boundary bnd)
{
    for (uint32_t k = 0u; k < nH; k++) {
        const float *sl = s + (size_t)k * w;
        const float *sr =
            (k + 1u < nL)
                ? (s + (size_t)(k + 1u) * w)
                : (bnd == BM_WAVELET_SYMMETRIC ? (s + (size_t)(nL - 1u) * w)
                                               : s);
        vstrip_axpy_sum(d + (size_t)k * w, sl, sr, w, coeff);
    }
}

static inline void vstrip_update(float *s, const float *d, uint32_t nL,
                                 uint32_t nH, uint32_t w, float coeff,
                                 bm_wavelet_boundary bnd)
{
    for (uint32_t k = 0u; k < nL; k++) {
        const float *dl =
            (k > 0u)
                ? (d + (size_t)(k - 1u) * w)
                : (bnd == BM_WAVELET_SYMMETRIC ? d
                                               : (d + (size_t)(nH - 1u) * w));
        const float *dr =
            (k < nH)
                ? (d + (size_t)k * w)
                : (bnd == BM_WAVELET_SYMMETRIC ? (d + (size_t)(nH - 1u) * w)
                                               : d);
        vstrip_axpy_sum(s + (size_t)k * w, dl, dr, w, coeff);
    }
}

static uint32_t dwt_vstrip_f32(const float *src, float *dst, size_t in_stride,
                               size_t out_stride, uint32_t h, uint32_t w,
                               bm_wavelet_family fam, bm_wavelet_boundary bnd,
                               float *buf)
{
    if (h < 2u || w == 0u) {
        return 0u;
    }
    const uint32_t nL = (h + 1u) / 2u;
    const uint32_t nH = h / 2u;
    float *s = buf;
    float *d = buf + (size_t)nL * w;

    uint32_t nf = 0u;
    if (fam == BM_WAVELET_HAAR) {
        const float32x4_t v_isq2 = vdupq_n_f32(W_HAAR_INV_SQRT2);
        const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
        uint32x4_t nf_v = vdupq_n_u32(0u);
        for (uint32_t k = 0u; k < nH; k++) {
            const float *r0 = src + (size_t)(2u * k) * in_stride;
            const float *r1 = src + (size_t)(2u * k + 1u) * in_stride;
            float *so = s + (size_t)k * w;
            float *do_ = d + (size_t)k * w;
            uint32_t c = 0u;
            for (; c + 4u <= w; c += 4u) {
                float32x4_t v0 = vld1q_f32(r0 + c);
                float32x4_t v1 = vld1q_f32(r1 + c);
                nf_v = vorrq_u32(
                    nf_v, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), exp_m),
                                    exp_m));
                nf_v = vorrq_u32(
                    nf_v, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), exp_m),
                                    exp_m));
                vst1q_f32(so + c, vmulq_f32(vaddq_f32(v0, v1), v_isq2));
                vst1q_f32(do_ + c, vmulq_f32(vsubq_f32(v1, v0), v_isq2));
            }
            for (; c < w; c++) {
                const float x0 = r0[c], x1 = r1[c];
                if (!isfinite(x0) || !isfinite(x1)) nf = 1u;
                so[c] = (x0 + x1) * W_HAAR_INV_SQRT2;
                do_[c] = (x1 - x0) * W_HAAR_INV_SQRT2;
            }
        }
        if (vmaxvq_u32(nf_v) != 0u) nf = 1u;
        if (nL > nH) {
            const float *rl = src + (size_t)(2u * nH) * in_stride;
            memcpy(s + (size_t)nH * w, rl, (size_t)w * sizeof(float));
            nf |= check_finite_buf(s + (size_t)nH * w, w);
        }
    } else {
        for (uint32_t k = 0u; k < nH; k++) {
            memcpy(s + (size_t)k * w, src + (size_t)(2u * k) * in_stride,
                   (size_t)w * sizeof(float));
            memcpy(d + (size_t)k * w, src + (size_t)(2u * k + 1u) * in_stride,
                   (size_t)w * sizeof(float));
        }
        if (nL > nH) {
            memcpy(s + (size_t)nH * w, src + (size_t)(2u * nH) * in_stride,
                   (size_t)w * sizeof(float));
        }
        nf |= check_finite_buf(buf, (size_t)h * w);

        if (fam == BM_WAVELET_CDF53) {
            vstrip_predict(s, d, nL, nH, w, W_CDF53_ALPHA, bnd);
            vstrip_update(s, d, nL, nH, w, W_CDF53_BETA, bnd);
        } else if (fam == BM_WAVELET_CDF97) {
            vstrip_predict(s, d, nL, nH, w, W_CDF97_ALPHA, bnd);
            vstrip_update(s, d, nL, nH, w, W_CDF97_BETA, bnd);
            vstrip_predict(s, d, nL, nH, w, W_CDF97_GAMMA, bnd);
            vstrip_update(s, d, nL, nH, w, W_CDF97_DELTA, bnd);
            vstrip_scale(s, nL, w, W_CDF97_KL);
            vstrip_scale(d, nH, w, W_CDF97_KH);
        } else {
            // DB4 vertical strip
            const float32x4_t vc0 = vdupq_n_f32(W_DB4_C0);
            const size_t nhw = (size_t)nH * w;
            size_t i = 0u;
            for (; i + 4u <= nhw; i += 4u) {
                vst1q_f32(s + i,
                          vfmaq_f32(vld1q_f32(s + i), vc0, vld1q_f32(d + i)));
            }
            for (; i < nhw; i++) {
                s[i] += W_DB4_C0 * d[i];
            }
            const float32x4_t vc1 = vdupq_n_f32(-W_DB4_C1);
            const float32x4_t vc2 = vdupq_n_f32(-W_DB4_C2);
            for (uint32_t k = 0u; k < nH; k++) {
                const float *sc = s + (size_t)k * w;
                const float *sp =
                    (k > 0u)
                        ? (s + (size_t)(k - 1u) * w)
                        : (bnd == BM_WAVELET_SYMMETRIC
                               ? s
                               : (s + (size_t)(nH - 1u) * w));
                float *dk = d + (size_t)k * w;
                uint32_t c = 0u;
                for (; c + 4u <= w; c += 4u) {
                    float32x4_t dv = vld1q_f32(dk + c);
                    dv = vfmaq_f32(dv, vc1, vld1q_f32(sc + c));
                    dv = vfmaq_f32(dv, vc2, vld1q_f32(sp + c));
                    vst1q_f32(dk + c, dv);
                }
                for (; c < w; c++) {
                    dk[c] -= W_DB4_C1 * sc[c] + W_DB4_C2 * sp[c];
                }
            }
            for (uint32_t k = 0u; k < nH; k++) {
                float *sk = s + (size_t)k * w;
                const float *dn =
                    (k + 1u < nH)
                        ? (d + (size_t)(k + 1u) * w)
                        : (bnd == BM_WAVELET_SYMMETRIC
                               ? (d + (size_t)(nH - 1u) * w)
                               : d);
                uint32_t c = 0u;
                for (; c + 4u <= w; c += 4u) {
                    vst1q_f32(sk + c,
                              vsubq_f32(vld1q_f32(sk + c), vld1q_f32(dn + c)));
                }
                for (; c < w; c++) {
                    sk[c] -= dn[c];
                }
            }
            vstrip_scale(s, nH, w, W_DB4_KL);
            vstrip_scale(d, nH, w, W_DB4_KH);
        }
    }

    nf |= check_finite_buf(buf, (size_t)h * w);
    for (uint32_t k = 0u; k < nL; k++) {
        memcpy(dst + (size_t)k * out_stride, s + (size_t)k * w,
               (size_t)w * sizeof(float));
    }
    for (uint32_t k = 0u; k < nH; k++) {
        memcpy(dst + (size_t)(nL + k) * out_stride, d + (size_t)k * w,
               (size_t)w * sizeof(float));
    }
    return nf;
}

static uint32_t idwt_vstrip_f32(const float *src, float *dst, size_t in_stride,
                                size_t out_stride, uint32_t h, uint32_t w,
                                bm_wavelet_family fam, bm_wavelet_boundary bnd,
                                float *buf)
{
    if (h < 2u || w == 0u) {
        return 0u;
    }
    const uint32_t nL = (h + 1u) / 2u;
    const uint32_t nH = h / 2u;
    float *s = buf;
    float *d = buf + (size_t)nL * w;

    for (uint32_t k = 0u; k < nL; k++) {
        memcpy(s + (size_t)k * w, src + (size_t)k * in_stride,
               (size_t)w * sizeof(float));
    }
    for (uint32_t k = 0u; k < nH; k++) {
        memcpy(d + (size_t)k * w, src + (size_t)(nL + k) * in_stride,
               (size_t)w * sizeof(float));
    }
    uint32_t nf = check_finite_buf(buf, (size_t)h * w);

    if (fam == BM_WAVELET_HAAR) {
        const float32x4_t v_isq2 = vdupq_n_f32(W_HAAR_INV_SQRT2);
        for (uint32_t k = 0u; k < nH; k++) {
            const float *sk = s + (size_t)k * w;
            const float *dk = d + (size_t)k * w;
            float *r0 = dst + (size_t)(2u * k) * out_stride;
            float *r1 = dst + (size_t)(2u * k + 1u) * out_stride;
            uint32_t c = 0u;
            for (; c + 4u <= w; c += 4u) {
                float32x4_t sv = vld1q_f32(sk + c);
                float32x4_t dv = vld1q_f32(dk + c);
                vst1q_f32(r0 + c, vmulq_f32(vsubq_f32(sv, dv), v_isq2));
                vst1q_f32(r1 + c, vmulq_f32(vaddq_f32(sv, dv), v_isq2));
            }
            for (; c < w; c++) {
                r0[c] = (sk[c] - dk[c]) * W_HAAR_INV_SQRT2;
                r1[c] = (sk[c] + dk[c]) * W_HAAR_INV_SQRT2;
            }
        }
        if (nL > nH) {
            memcpy(dst + (size_t)(2u * nH) * out_stride, s + (size_t)nH * w,
                   (size_t)w * sizeof(float));
        }
        for (uint32_t r = 0u; r < h; r++) {
            nf |= check_finite_buf(dst + (size_t)r * out_stride, w);
        }
        return nf;
    }

    if (fam == BM_WAVELET_CDF53) {
        vstrip_update(s, d, nL, nH, w, -W_CDF53_BETA, bnd);
        vstrip_predict(s, d, nL, nH, w, -W_CDF53_ALPHA, bnd);
    } else if (fam == BM_WAVELET_CDF97) {
        vstrip_scale(s, nL, w, W_CDF97_KH);
        vstrip_scale(d, nH, w, W_CDF97_KL);
        vstrip_update(s, d, nL, nH, w, -W_CDF97_DELTA, bnd);
        vstrip_predict(s, d, nL, nH, w, -W_CDF97_GAMMA, bnd);
        vstrip_update(s, d, nL, nH, w, -W_CDF97_BETA, bnd);
        vstrip_predict(s, d, nL, nH, w, -W_CDF97_ALPHA, bnd);
    } else {
        vstrip_scale(s, nH, w, W_DB4_KH);
        vstrip_scale(d, nH, w, W_DB4_KL);
        for (uint32_t k = 0u; k < nH; k++) {
            float *sk = s + (size_t)k * w;
            const float *dn =
                (k + 1u < nH)
                    ? (d + (size_t)(k + 1u) * w)
                    : (bnd == BM_WAVELET_SYMMETRIC
                           ? (d + (size_t)(nH - 1u) * w)
                           : d);
            uint32_t c = 0u;
            for (; c + 4u <= w; c += 4u) {
                vst1q_f32(sk + c,
                          vaddq_f32(vld1q_f32(sk + c), vld1q_f32(dn + c)));
            }
            for (; c < w; c++) {
                sk[c] += dn[c];
            }
        }
        const float32x4_t vc1 = vdupq_n_f32(W_DB4_C1);
        const float32x4_t vc2 = vdupq_n_f32(W_DB4_C2);
        for (uint32_t k = 0u; k < nH; k++) {
            const float *sc = s + (size_t)k * w;
            const float *sp =
                (k > 0u)
                    ? (s + (size_t)(k - 1u) * w)
                    : (bnd == BM_WAVELET_SYMMETRIC ? s
                                                   : (s + (size_t)(nH - 1u) * w));
            float *dk = d + (size_t)k * w;
            uint32_t c = 0u;
            for (; c + 4u <= w; c += 4u) {
                float32x4_t dv = vld1q_f32(dk + c);
                dv = vfmaq_f32(dv, vc1, vld1q_f32(sc + c));
                dv = vfmaq_f32(dv, vc2, vld1q_f32(sp + c));
                vst1q_f32(dk + c, dv);
            }
            for (; c < w; c++) {
                dk[c] += W_DB4_C1 * sc[c] + W_DB4_C2 * sp[c];
            }
        }
        const float32x4_t vnc0 = vdupq_n_f32(-W_DB4_C0);
        const size_t nhw = (size_t)nH * w;
        size_t i = 0u;
        for (; i + 4u <= nhw; i += 4u) {
            vst1q_f32(s + i,
                      vfmaq_f32(vld1q_f32(s + i), vnc0, vld1q_f32(d + i)));
        }
        for (; i < nhw; i++) {
            s[i] -= W_DB4_C0 * d[i];
        }
    }

    nf |= check_finite_buf(buf, (size_t)h * w);
    for (uint32_t k = 0u; k < nH; k++) {
        memcpy(dst + (size_t)(2u * k) * out_stride, s + (size_t)k * w,
               (size_t)w * sizeof(float));
        memcpy(dst + (size_t)(2u * k + 1u) * out_stride, d + (size_t)k * w,
               (size_t)w * sizeof(float));
    }
    if (nL > nH) {
        memcpy(dst + (size_t)(2u * nH) * out_stride, s + (size_t)nH * w,
               (size_t)w * sizeof(float));
    }
    return nf;
}

// ---------------------------------------------------------------------------
// 1. Multi-Level 1D DWT / IDWT (Batched, 10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct cpu_1d_job {
    const float *in;
    float *out;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t n;
    uint32_t levels;
    bm_wavelet_family fam;
    bm_wavelet_boundary bnd;
    int inverse;
    uint32_t parts;
    uint32_t err; // bit0=nonfinite, bit1=oom
} cpu_1d_job;

static void cpu_1d_worker(void *ctx, uint32_t tid)
{
    cpu_1d_job *j = (cpu_1d_job *)ctx;
    const uint32_t cnt = j->b_end - j->b_start;
    const uint32_t s0 = j->b_start + (uint32_t)(((uint64_t)cnt * tid) / j->parts);
    const uint32_t s1 =
        j->b_start + (uint32_t)(((uint64_t)cnt * (tid + 1u)) / j->parts);
    if (s0 >= s1) {
        return;
    }

    float stack_tmp[4096];
    float *tmp = stack_tmp;
    if (j->n > 4096u) {
        tmp = (float *)malloc((size_t)j->n * sizeof(float));
        if (tmp == NULL) {
            __atomic_fetch_or(&j->err, 2u, __ATOMIC_RELAXED);
            return;
        }
    }

    uint32_t lens[BM_WAVELET_MAX_LEVELS];
    uint32_t cur = j->n;
    for (uint32_t l = 0u; l < j->levels; l++) {
        lens[l] = cur;
        cur = (cur + 1u) / 2u;
    }

    uint32_t local_nf = 0u;
    for (uint32_t b = s0; b < s1; b++) {
        const float *xin = j->in + (size_t)b * j->n;
        float *xout = j->out + (size_t)b * j->n;
        if (!j->inverse) {
            local_nf |=
                dwt1d_step_f32(xin, xout, tmp, lens[0], j->fam, j->bnd);
            for (uint32_t l = 1u; l < j->levels; l++) {
                local_nf |=
                    dwt1d_step_f32(xout, xout, tmp, lens[l], j->fam, j->bnd);
            }
        } else {
            if (xin != xout) {
                memcpy(xout, xin, (size_t)j->n * sizeof(float));
            }
            for (uint32_t l = j->levels; l > 0u; l--) {
                local_nf |= idwt1d_step_f32(xout, xout, tmp, lens[l - 1u],
                                            j->fam, j->bnd);
            }
        }
    }

    if (tmp != stack_tmp) {
        free(tmp);
    }
    if (local_nf != 0u) {
        __atomic_fetch_or(&j->err, 1u, __ATOMIC_RELAXED);
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_wavelet_1d_range_f32(const bm_wavelet_1d_desc *desc, uint32_t b_start,
                            uint32_t b_end, const float *in, float *out,
                            int inverse, uint32_t threads)
{
    if (b_start >= b_end) {
        return BM_OK;
    }
    const uint32_t cnt = b_end - b_start;
    const uint64_t work = (uint64_t)cnt * (uint64_t)desc->n;
    uint32_t parts = resolve_threads(threads, cnt, 1u);
    if (work < 16384ull) {
        parts = 1u;
    }
    cpu_1d_job job = {in,           out,         b_start,  b_end,
                      desc->n,      desc->levels, desc->family,
                      desc->boundary, inverse,   parts,    0u};
    if (parts == 1u) {
        cpu_1d_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cpu_1d_worker, &job, parts);
    }
    const uint32_t e = __atomic_load_n(&job.err, __ATOMIC_RELAXED);
    if ((e & 2u) != 0u) return BM_ERR_MEMORY;
    if ((e & 1u) != 0u) return BM_ERR_NONFINITE;
    return BM_OK;
}

bm_status bm_cpu_wavelet_dwt_1d_f32(const bm_wavelet_1d_desc *desc,
                                    const float *in, float *out,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_info *info)
{
    bm_status st = bm_wavelet_1d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (in == NULL || out == NULL) return BM_ERR_ARG;
    const size_t bytes =
        (size_t)desc->batch * (size_t)desc->n * sizeof(float);
    if (ptrs_partial_overlap(in, out, bytes)) return BM_ERR_ARG;
    if (info != NULL) {
        info->gpu_ns = 0.0;
    }
    return bm_cpu_wavelet_1d_range_f32(desc, 0u, desc->batch, in, out, 0,
                                       params != NULL ? params->threads : 0u);
}

bm_status bm_cpu_wavelet_idwt_1d_f32(const bm_wavelet_1d_desc *desc,
                                     const float *in, float *out,
                                     const bm_wavelet_params *params,
                                     bm_wavelet_info *info)
{
    bm_status st = bm_wavelet_1d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (in == NULL || out == NULL) return BM_ERR_ARG;
    const size_t bytes =
        (size_t)desc->batch * (size_t)desc->n * sizeof(float);
    if (ptrs_partial_overlap(in, out, bytes)) return BM_ERR_ARG;
    if (info != NULL) {
        info->gpu_ns = 0.0;
    }
    return bm_cpu_wavelet_1d_range_f32(desc, 0u, desc->batch, in, out, 1,
                                       params != NULL ? params->threads : 0u);
}

// ---------------------------------------------------------------------------
// 2. Multi-Level 2D DWT / IDWT (Cache-Blocked Vertical-Strip NEON)
// ---------------------------------------------------------------------------

// Single-level 2D forward lifting on top-left (curH x curW) inside plane of
// stride `stride`, using single-threaded caller or parallelized across rows &
// vertical strips.
static uint32_t dwt2d_plane_level_st(const float *src, float *dst,
                                     uint32_t cur_h, uint32_t cur_w,
                                     size_t in_stride, size_t out_stride,
                                     bm_wavelet_family fam,
                                     bm_wavelet_boundary bnd, float *tmp_row,
                                     float *tmp_col, uint32_t strip_w)
{
    uint32_t nf = 0u;
    // Step 1: horizontal row lifting into dst
    for (uint32_t r = 0u; r < cur_h; r++) {
        nf |= dwt1d_step_f32(src + (size_t)r * in_stride,
                             dst + (size_t)r * out_stride, tmp_row, cur_w, fam,
                             bnd);
    }
    // Step 2: cache-blocked vertical strip lifting in-place on dst
    for (uint32_t c = 0u; c < cur_w; c += strip_w) {
        const uint32_t wb = (c + strip_w <= cur_w) ? strip_w : (cur_w - c);
        nf |= dwt_vstrip_f32(dst + c, dst + c, out_stride, out_stride, cur_h,
                             wb, fam, bnd, tmp_col);
    }
    return nf;
}

static uint32_t idwt2d_plane_level_st(const float *src, float *dst,
                                      uint32_t cur_h, uint32_t cur_w,
                                      size_t in_stride, size_t out_stride,
                                      bm_wavelet_family fam,
                                      bm_wavelet_boundary bnd, float *tmp_row,
                                      float *tmp_col, uint32_t strip_w)
{
    uint32_t nf = 0u;
    // Step 1: cache-blocked vertical strip inverse lifting src -> dst
    for (uint32_t c = 0u; c < cur_w; c += strip_w) {
        const uint32_t wb = (c + strip_w <= cur_w) ? strip_w : (cur_w - c);
        nf |= idwt_vstrip_f32(src + c, dst + c, in_stride, out_stride, cur_h,
                              wb, fam, bnd, tmp_col);
    }
    // Step 2: horizontal row inverse lifting in-place on dst
    for (uint32_t r = 0u; r < cur_h; r++) {
        nf |= idwt1d_step_f32(dst + (size_t)r * out_stride,
                              dst + (size_t)r * out_stride, tmp_row, cur_w, fam,
                              bnd);
    }
    return nf;
}

typedef struct cpu_2d_rows_job {
    const float *src;
    float *dst;
    uint32_t cur_h;
    uint32_t cur_w;
    size_t in_stride;
    size_t out_stride;
    bm_wavelet_family fam;
    bm_wavelet_boundary bnd;
    int inverse;
    uint32_t parts;
    uint32_t err;
} cpu_2d_rows_job;

static void cpu_2d_rows_worker(void *ctx, uint32_t tid)
{
    cpu_2d_rows_job *j = (cpu_2d_rows_job *)ctx;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->cur_h * tid) / j->parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->cur_h * (tid + 1u)) / j->parts);
    if (r0 >= r1) return;
    float stack_tmp[4096];
    float *tmp = stack_tmp;
    if (j->cur_w > 4096u) {
        tmp = (float *)malloc((size_t)j->cur_w * sizeof(float));
        if (tmp == NULL) {
            __atomic_fetch_or(&j->err, 2u, __ATOMIC_RELAXED);
            return;
        }
    }
    uint32_t nf = 0u;
    for (uint32_t r = r0; r < r1; r++) {
        if (!j->inverse) {
            nf |= dwt1d_step_f32(j->src + (size_t)r * j->in_stride,
                                 j->dst + (size_t)r * j->out_stride, tmp,
                                 j->cur_w, j->fam, j->bnd);
        } else {
            nf |= idwt1d_step_f32(j->src + (size_t)r * j->in_stride,
                                  j->dst + (size_t)r * j->out_stride, tmp,
                                  j->cur_w, j->fam, j->bnd);
        }
    }
    if (tmp != stack_tmp) free(tmp);
    if (nf != 0u) __atomic_fetch_or(&j->err, 1u, __ATOMIC_RELAXED);
}

typedef struct cpu_2d_cols_job {
    const float *src;
    float *dst;
    uint32_t cur_h;
    uint32_t cur_w;
    size_t in_stride;
    size_t out_stride;
    bm_wavelet_family fam;
    bm_wavelet_boundary bnd;
    int inverse;
    uint32_t strip_w;
    uint32_t parts;
    uint32_t err;
} cpu_2d_cols_job;

static void cpu_2d_cols_worker(void *ctx, uint32_t tid)
{
    cpu_2d_cols_job *j = (cpu_2d_cols_job *)ctx;
    const uint32_t n_strips = (j->cur_w + j->strip_w - 1u) / j->strip_w;
    const uint32_t s0 = (uint32_t)(((uint64_t)n_strips * tid) / j->parts);
    const uint32_t s1 =
        (uint32_t)(((uint64_t)n_strips * (tid + 1u)) / j->parts);
    if (s0 >= s1) return;
    const size_t need = (size_t)j->cur_h * (size_t)j->strip_w;
    float *buf = (float *)malloc(need * sizeof(float));
    if (buf == NULL) {
        __atomic_fetch_or(&j->err, 2u, __ATOMIC_RELAXED);
        return;
    }
    uint32_t nf = 0u;
    for (uint32_t s = s0; s < s1; s++) {
        const uint32_t c = s * j->strip_w;
        const uint32_t wb =
            (c + j->strip_w <= j->cur_w) ? j->strip_w : (j->cur_w - c);
        if (!j->inverse) {
            nf |= dwt_vstrip_f32(j->src + c, j->dst + c, j->in_stride,
                                 j->out_stride, j->cur_h, wb, j->fam, j->bnd,
                                 buf);
        } else {
            nf |= idwt_vstrip_f32(j->src + c, j->dst + c, j->in_stride,
                                  j->out_stride, j->cur_h, wb, j->fam, j->bnd,
                                  buf);
        }
    }
    free(buf);
    if (nf != 0u) __atomic_fetch_or(&j->err, 1u, __ATOMIC_RELAXED);
}

static bm_status cpu_2d_single_plane_mt(const float *in, float *out,
                                        uint32_t height, uint32_t width,
                                        uint32_t levels, bm_wavelet_family fam,
                                        bm_wavelet_boundary bnd, int inverse,
                                        uint32_t threads)
{
    uint32_t hs[BM_WAVELET_MAX_LEVELS], ws[BM_WAVELET_MAX_LEVELS];
    uint32_t ch = height, cw = width;
    for (uint32_t l = 0u; l < levels; l++) {
        hs[l] = ch;
        ws[l] = cw;
        ch = (ch + 1u) / 2u;
        cw = (cw + 1u) / 2u;
    }
    if (inverse && in != out) {
        memcpy(out, in, (size_t)height * (size_t)width * sizeof(float));
    }
    uint32_t strip_w = 16u;
    if (height > 2048u) strip_w = 8u;

    for (uint32_t step = 0u; step < levels; step++) {
        const uint32_t l = inverse ? (levels - 1u - step) : step;
        const uint32_t cur_h = hs[l], cur_w = ws[l];
        const uint64_t area = (uint64_t)cur_h * (uint64_t)cur_w;
        const uint32_t r_parts =
            area >= 32768ull ? resolve_threads(threads, cur_h, 8u) : 1u;
        const uint32_t n_strips = (cur_w + strip_w - 1u) / strip_w;
        const uint32_t c_parts =
            area >= 32768ull ? resolve_threads(threads, n_strips, 1u) : 1u;

        if (!inverse) {
            const float *r_src = (step == 0u) ? in : out;
            cpu_2d_rows_job rj = {r_src,   out,   cur_h, cur_w,  width, width,
                                  fam,     bnd,   0,     r_parts, 0u};
            if (r_parts == 1u) {
                cpu_2d_rows_worker(&rj, 0u);
            } else {
                bm_sme_pool_run(cpu_2d_rows_worker, &rj, r_parts);
            }
            uint32_t e = __atomic_load_n(&rj.err, __ATOMIC_RELAXED);
            if ((e & 2u) != 0u) return BM_ERR_MEMORY;
            if ((e & 1u) != 0u) return BM_ERR_NONFINITE;

            cpu_2d_cols_job cj = {out,     out,   cur_h,   cur_w, width, width,
                                  fam,     bnd,   0,       strip_w, c_parts, 0u};
            if (c_parts == 1u) {
                cpu_2d_cols_worker(&cj, 0u);
            } else {
                bm_sme_pool_run(cpu_2d_cols_worker, &cj, c_parts);
            }
            e = __atomic_load_n(&cj.err, __ATOMIC_RELAXED);
            if ((e & 2u) != 0u) return BM_ERR_MEMORY;
            if ((e & 1u) != 0u) return BM_ERR_NONFINITE;
        } else {
            cpu_2d_cols_job cj = {out,     out,   cur_h,   cur_w, width, width,
                                  fam,     bnd,   1,       strip_w, c_parts, 0u};
            if (c_parts == 1u) {
                cpu_2d_cols_worker(&cj, 0u);
            } else {
                bm_sme_pool_run(cpu_2d_cols_worker, &cj, c_parts);
            }
            uint32_t e = __atomic_load_n(&cj.err, __ATOMIC_RELAXED);
            if ((e & 2u) != 0u) return BM_ERR_MEMORY;
            if ((e & 1u) != 0u) return BM_ERR_NONFINITE;

            cpu_2d_rows_job rj = {out,     out,   cur_h, cur_w,  width, width,
                                  fam,     bnd,   1,     r_parts, 0u};
            if (r_parts == 1u) {
                cpu_2d_rows_worker(&rj, 0u);
            } else {
                bm_sme_pool_run(cpu_2d_rows_worker, &rj, r_parts);
            }
            e = __atomic_load_n(&rj.err, __ATOMIC_RELAXED);
            if ((e & 2u) != 0u) return BM_ERR_MEMORY;
            if ((e & 1u) != 0u) return BM_ERR_NONFINITE;
        }
    }
    return BM_OK;
}

typedef struct cpu_2d_batch_job {
    const float *in;
    float *out;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t height;
    uint32_t width;
    uint32_t levels;
    bm_wavelet_family fam;
    bm_wavelet_boundary bnd;
    int inverse;
    uint32_t parts;
    uint32_t err;
} cpu_2d_batch_job;

static void cpu_2d_batch_worker(void *ctx, uint32_t tid)
{
    cpu_2d_batch_job *j = (cpu_2d_batch_job *)ctx;
    const uint32_t cnt = j->b_end - j->b_start;
    const uint32_t b0 = j->b_start + (uint32_t)(((uint64_t)cnt * tid) / j->parts);
    const uint32_t b1 =
        j->b_start + (uint32_t)(((uint64_t)cnt * (tid + 1u)) / j->parts);
    if (b0 >= b1) return;

    const uint32_t strip_w = j->height > 2048u ? 8u : 16u;
    float *tmp_row = (float *)malloc((size_t)j->width * sizeof(float));
    float *tmp_col =
        (float *)malloc((size_t)j->height * (size_t)strip_w * sizeof(float));
    if (tmp_row == NULL || tmp_col == NULL) {
        free(tmp_row);
        free(tmp_col);
        __atomic_fetch_or(&j->err, 2u, __ATOMIC_RELAXED);
        return;
    }

    uint32_t hs[BM_WAVELET_MAX_LEVELS], ws[BM_WAVELET_MAX_LEVELS];
    uint32_t ch = j->height, cw = j->width;
    for (uint32_t l = 0u; l < j->levels; l++) {
        hs[l] = ch;
        ws[l] = cw;
        ch = (ch + 1u) / 2u;
        cw = (cw + 1u) / 2u;
    }

    const size_t plane = (size_t)j->height * (size_t)j->width;
    uint32_t nf = 0u;
    for (uint32_t b = b0; b < b1; b++) {
        const float *pin = j->in + (size_t)b * plane;
        float *pout = j->out + (size_t)b * plane;
        if (!j->inverse) {
            nf |= dwt2d_plane_level_st(pin, pout, hs[0], ws[0], j->width,
                                       j->width, j->fam, j->bnd, tmp_row,
                                       tmp_col, strip_w);
            for (uint32_t l = 1u; l < j->levels; l++) {
                nf |= dwt2d_plane_level_st(pout, pout, hs[l], ws[l], j->width,
                                           j->width, j->fam, j->bnd, tmp_row,
                                           tmp_col, strip_w);
            }
        } else {
            if (pin != pout) {
                memcpy(pout, pin, plane * sizeof(float));
            }
            for (uint32_t l = j->levels; l > 0u; l--) {
                nf |= idwt2d_plane_level_st(pout, pout, hs[l - 1u], ws[l - 1u],
                                            j->width, j->width, j->fam, j->bnd,
                                            tmp_row, tmp_col, strip_w);
            }
        }
    }
    free(tmp_row);
    free(tmp_col);
    if (nf != 0u) __atomic_fetch_or(&j->err, 1u, __ATOMIC_RELAXED);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_wavelet_2d_range_f32(const bm_wavelet_2d_desc *desc, uint32_t b_start,
                            uint32_t b_end, const float *in, float *out,
                            int inverse, uint32_t threads)
{
    if (b_start >= b_end) {
        return BM_OK;
    }
    const uint32_t cnt = b_end - b_start;
    const size_t plane = (size_t)desc->height * (size_t)desc->width;
    const uint32_t want_t = resolve_threads(threads, (uint64_t)cnt * plane, 1u);
    // When batch count is smaller than thread count, parallelize inside each plane.
    if (cnt < want_t && plane >= 32768u) {
        for (uint32_t b = b_start; b < b_end; b++) {
            bm_status st = cpu_2d_single_plane_mt(
                in + (size_t)b * plane, out + (size_t)b * plane, desc->height,
                desc->width, desc->levels, desc->family, desc->boundary,
                inverse, threads);
            if (st != BM_OK) return st;
        }
        return BM_OK;
    }
    const uint32_t parts = resolve_threads(threads, cnt, 1u);
    cpu_2d_batch_job job = {
        in,          out,         b_start,      b_end,         desc->height,
        desc->width, desc->levels, desc->family, desc->boundary, inverse,
        parts,       0u};
    if (parts == 1u) {
        cpu_2d_batch_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cpu_2d_batch_worker, &job, parts);
    }
    const uint32_t e = __atomic_load_n(&job.err, __ATOMIC_RELAXED);
    if ((e & 2u) != 0u) return BM_ERR_MEMORY;
    if ((e & 1u) != 0u) return BM_ERR_NONFINITE;
    return BM_OK;
}

bm_status bm_cpu_wavelet_dwt_2d_f32(const bm_wavelet_2d_desc *desc,
                                    const float *in, float *out,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_info *info)
{
    bm_status st = bm_wavelet_2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (in == NULL || out == NULL) return BM_ERR_ARG;
    const size_t bytes = (size_t)desc->batch * (size_t)desc->height *
                         (size_t)desc->width * sizeof(float);
    if (ptrs_partial_overlap(in, out, bytes)) return BM_ERR_ARG;
    if (info != NULL) info->gpu_ns = 0.0;
    return bm_cpu_wavelet_2d_range_f32(desc, 0u, desc->batch, in, out, 0,
                                       params != NULL ? params->threads : 0u);
}

bm_status bm_cpu_wavelet_idwt_2d_f32(const bm_wavelet_2d_desc *desc,
                                     const float *in, float *out,
                                     const bm_wavelet_params *params,
                                     bm_wavelet_info *info)
{
    bm_status st = bm_wavelet_2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (in == NULL || out == NULL) return BM_ERR_ARG;
    const size_t bytes = (size_t)desc->batch * (size_t)desc->height *
                         (size_t)desc->width * sizeof(float);
    if (ptrs_partial_overlap(in, out, bytes)) return BM_ERR_ARG;
    if (info != NULL) info->gpu_ns = 0.0;
    return bm_cpu_wavelet_2d_range_f32(desc, 0u, desc->batch, in, out, 1,
                                       params != NULL ? params->threads : 0u);
}

// ---------------------------------------------------------------------------
// 3. Multi-Level 3D Volumetric DWT / IDWT (XY Slice + Coalesced Z-Pencil NEON)
// ---------------------------------------------------------------------------

typedef struct cpu_3d_xy_job {
    const float *in;
    float *out;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t cur_h;
    uint32_t cur_w;
    size_t in_row_stride;
    size_t in_plane_stride;
    size_t out_row_stride;
    size_t out_plane_stride;
    bm_wavelet_family fam;
    bm_wavelet_boundary bnd;
    int inverse;
    uint32_t parts;
    uint32_t err;
} cpu_3d_xy_job;

static void cpu_3d_xy_worker(void *ctx, uint32_t tid)
{
    cpu_3d_xy_job *j = (cpu_3d_xy_job *)ctx;
    const uint32_t cnt = j->z_end - j->z_start;
    const uint32_t z0 =
        j->z_start + (uint32_t)(((uint64_t)cnt * tid) / j->parts);
    const uint32_t z1 =
        j->z_start + (uint32_t)(((uint64_t)cnt * (tid + 1u)) / j->parts);
    if (z0 >= z1) return;

    const uint32_t strip_w = j->cur_h > 2048u ? 8u : 16u;
    float *tmp_row = (float *)malloc((size_t)j->cur_w * sizeof(float));
    float *tmp_col =
        (float *)malloc((size_t)j->cur_h * (size_t)strip_w * sizeof(float));
    if (tmp_row == NULL || tmp_col == NULL) {
        free(tmp_row);
        free(tmp_col);
        __atomic_fetch_or(&j->err, 2u, __ATOMIC_RELAXED);
        return;
    }

    uint32_t nf = 0u;
    for (uint32_t z = z0; z < z1; z++) {
        const float *pin = j->in + (size_t)z * j->in_plane_stride;
        float *pout = j->out + (size_t)z * j->out_plane_stride;
        if (!j->inverse) {
            nf |= dwt2d_plane_level_st(pin, pout, j->cur_h, j->cur_w,
                                       j->in_row_stride, j->out_row_stride,
                                       j->fam, j->bnd, tmp_row, tmp_col,
                                       strip_w);
        } else {
            nf |= idwt2d_plane_level_st(pin, pout, j->cur_h, j->cur_w,
                                        j->in_row_stride, j->out_row_stride,
                                        j->fam, j->bnd, tmp_row, tmp_col,
                                        strip_w);
        }
    }
    free(tmp_row);
    free(tmp_col);
    if (nf != 0u) __atomic_fetch_or(&j->err, 1u, __ATOMIC_RELAXED);
}

typedef struct cpu_3d_z_job {
    const float *in;
    float *out;
    uint32_t y_start;
    uint32_t y_end;
    uint32_t cur_d;
    uint32_t cur_w;
    size_t in_row_stride;
    size_t in_plane_stride;
    size_t out_row_stride;
    size_t out_plane_stride;
    bm_wavelet_family fam;
    bm_wavelet_boundary bnd;
    int inverse;
    uint32_t parts;
    uint32_t err;
} cpu_3d_z_job;

static void cpu_3d_z_worker(void *ctx, uint32_t tid)
{
    cpu_3d_z_job *j = (cpu_3d_z_job *)ctx;
    const uint32_t cnt = j->y_end - j->y_start;
    const uint32_t y0 =
        j->y_start + (uint32_t)(((uint64_t)cnt * tid) / j->parts);
    const uint32_t y1 =
        j->y_start + (uint32_t)(((uint64_t)cnt * (tid + 1u)) / j->parts);
    if (y0 >= y1) return;

    const uint32_t strip_w = 32u;
    float *buf =
        (float *)malloc((size_t)j->cur_d * (size_t)strip_w * sizeof(float));
    if (buf == NULL) {
        __atomic_fetch_or(&j->err, 2u, __ATOMIC_RELAXED);
        return;
    }
    uint32_t nf = 0u;
    for (uint32_t y = y0; y < y1; y++) {
        const float *y_in = j->in + (size_t)y * j->in_row_stride;
        float *y_out = j->out + (size_t)y * j->out_row_stride;
        for (uint32_t x = 0u; x < j->cur_w; x += strip_w) {
            const uint32_t wb =
                (x + strip_w <= j->cur_w) ? strip_w : (j->cur_w - x);
            if (!j->inverse) {
                nf |= dwt_vstrip_f32(y_in + x, y_out + x, j->in_plane_stride,
                                     j->out_plane_stride, j->cur_d, wb, j->fam,
                                     j->bnd, buf);
            } else {
                nf |= idwt_vstrip_f32(y_in + x, y_out + x, j->in_plane_stride,
                                      j->out_plane_stride, j->cur_d, wb, j->fam,
                                      j->bnd, buf);
            }
        }
    }
    free(buf);
    if (nf != 0u) __atomic_fetch_or(&j->err, 1u, __ATOMIC_RELAXED);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_wavelet_3d_xy_range_f32(const bm_wavelet_3d_desc *desc,
                               uint32_t z_start, uint32_t z_end,
                               uint32_t cur_h, uint32_t cur_w,
                               size_t in_row_stride, size_t in_plane_stride,
                               size_t out_row_stride, size_t out_plane_stride,
                               const float *in, float *out, int inverse,
                               uint32_t threads)
{
    if (z_start >= z_end) return BM_OK;
    const uint32_t cnt = z_end - z_start;
    const uint64_t work = (uint64_t)cnt * (uint64_t)cur_h * (uint64_t)cur_w;
    uint32_t parts = resolve_threads(threads, cnt, 1u);
    if (work < 32768ull) parts = 1u;
    cpu_3d_xy_job job = {
        in,          out,          z_start,          z_end,
        cur_h,       cur_w,        in_row_stride,    in_plane_stride,
        out_row_stride, out_plane_stride, desc->family, desc->boundary,
        inverse,     parts,        0u};
    if (parts == 1u) {
        cpu_3d_xy_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cpu_3d_xy_worker, &job, parts);
    }
    const uint32_t e = __atomic_load_n(&job.err, __ATOMIC_RELAXED);
    if ((e & 2u) != 0u) return BM_ERR_MEMORY;
    if ((e & 1u) != 0u) return BM_ERR_NONFINITE;
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_wavelet_3d_z_range_f32(const bm_wavelet_3d_desc *desc, uint32_t y_start,
                              uint32_t y_end, uint32_t cur_d, uint32_t cur_w,
                              size_t in_row_stride, size_t in_plane_stride,
                              size_t out_row_stride, size_t out_plane_stride,
                              const float *in, float *out, int inverse,
                              uint32_t threads)
{
    if (y_start >= y_end) return BM_OK;
    const uint32_t cnt = y_end - y_start;
    const uint64_t work = (uint64_t)cnt * (uint64_t)cur_d * (uint64_t)cur_w;
    uint32_t parts = resolve_threads(threads, cnt, 1u);
    if (work < 32768ull) parts = 1u;
    cpu_3d_z_job job = {
        in,          out,          y_start,          y_end,
        cur_d,       cur_w,        in_row_stride,    in_plane_stride,
        out_row_stride, out_plane_stride, desc->family, desc->boundary,
        inverse,     parts,        0u};
    if (parts == 1u) {
        cpu_3d_z_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cpu_3d_z_worker, &job, parts);
    }
    const uint32_t e = __atomic_load_n(&job.err, __ATOMIC_RELAXED);
    if ((e & 2u) != 0u) return BM_ERR_MEMORY;
    if ((e & 1u) != 0u) return BM_ERR_NONFINITE;
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_wavelet_3d_batch_range_f32(const bm_wavelet_3d_desc *desc,
                                  uint32_t b_start, uint32_t b_end,
                                  const float *in, float *out, int inverse,
                                  uint32_t threads)
{
    if (b_start >= b_end) return BM_OK;
    const size_t row_s = desc->width;
    const size_t plane_s = (size_t)desc->height * (size_t)desc->width;
    const size_t vol_s = (size_t)desc->depth * plane_s;

    uint32_t ds[BM_WAVELET_MAX_LEVELS], hs[BM_WAVELET_MAX_LEVELS],
        ws[BM_WAVELET_MAX_LEVELS];
    uint32_t cd = desc->depth, ch = desc->height, cw = desc->width;
    for (uint32_t l = 0u; l < desc->levels; l++) {
        ds[l] = cd;
        hs[l] = ch;
        ws[l] = cw;
        cd = (cd + 1u) / 2u;
        ch = (ch + 1u) / 2u;
        cw = (cw + 1u) / 2u;
    }

    for (uint32_t b = b_start; b < b_end; b++) {
        const float *vin = in + (size_t)b * vol_s;
        float *vout = out + (size_t)b * vol_s;
        if (!inverse) {
            for (uint32_t l = 0u; l < desc->levels; l++) {
                const float *l_src = (l == 0u) ? vin : vout;
                bm_status st = bm_cpu_wavelet_3d_xy_range_f32(
                    desc, 0u, ds[l], hs[l], ws[l], row_s, plane_s, row_s,
                    plane_s, l_src, vout, 0, threads);
                if (st != BM_OK) return st;
                st = bm_cpu_wavelet_3d_z_range_f32(
                    desc, 0u, hs[l], ds[l], ws[l], row_s, plane_s, row_s,
                    plane_s, vout, vout, 0, threads);
                if (st != BM_OK) return st;
            }
        } else {
            if (vin != vout) {
                memcpy(vout, vin, vol_s * sizeof(float));
            }
            for (uint32_t l = desc->levels; l > 0u; l--) {
                const uint32_t idx = l - 1u;
                bm_status st = bm_cpu_wavelet_3d_z_range_f32(
                    desc, 0u, hs[idx], ds[idx], ws[idx], row_s, plane_s, row_s,
                    plane_s, vout, vout, 1, threads);
                if (st != BM_OK) return st;
                st = bm_cpu_wavelet_3d_xy_range_f32(
                    desc, 0u, ds[idx], hs[idx], ws[idx], row_s, plane_s, row_s,
                    plane_s, vout, vout, 1, threads);
                if (st != BM_OK) return st;
            }
        }
    }
    return BM_OK;
}

bm_status bm_cpu_wavelet_dwt_3d_f32(const bm_wavelet_3d_desc *desc,
                                    const float *in, float *out,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_info *info)
{
    bm_status st = bm_wavelet_3d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (in == NULL || out == NULL) return BM_ERR_ARG;
    const size_t bytes = (size_t)desc->batch * (size_t)desc->depth *
                         (size_t)desc->height * (size_t)desc->width *
                         sizeof(float);
    if (ptrs_partial_overlap(in, out, bytes)) return BM_ERR_ARG;
    if (info != NULL) info->gpu_ns = 0.0;
    return bm_cpu_wavelet_3d_batch_range_f32(
        desc, 0u, desc->batch, in, out, 0,
        params != NULL ? params->threads : 0u);
}

bm_status bm_cpu_wavelet_idwt_3d_f32(const bm_wavelet_3d_desc *desc,
                                     const float *in, float *out,
                                     const bm_wavelet_params *params,
                                     bm_wavelet_info *info)
{
    bm_status st = bm_wavelet_3d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (in == NULL || out == NULL) return BM_ERR_ARG;
    const size_t bytes = (size_t)desc->batch * (size_t)desc->depth *
                         (size_t)desc->height * (size_t)desc->width *
                         sizeof(float);
    if (ptrs_partial_overlap(in, out, bytes)) return BM_ERR_ARG;
    if (info != NULL) info->gpu_ns = 0.0;
    return bm_cpu_wavelet_3d_batch_range_f32(
        desc, 0u, desc->batch, in, out, 1,
        params != NULL ? params->threads : 0u);
}

// ---------------------------------------------------------------------------
// 4. Multi-Level 2D Wavelet Denoiser (Exact Radix MAD + Visu/Bayes/SureShrink)
// ---------------------------------------------------------------------------

// Exact 3-pass IEEE-754 unsigned bit radix-selection of median(|HH1|).
// Bit-for-bit identical to sorting, O(N) time, zero dynamic allocation.
static float exact_hh1_median_abs(const float *plane, uint32_t height,
                                  uint32_t width)
{
    const uint32_t r0 = (height + 1u) / 2u;
    const uint32_t c0 = (width + 1u) / 2u;
    const uint32_t hh_h = height / 2u;
    const uint32_t hh_w = width / 2u;
    const uint64_t n = (uint64_t)hh_h * (uint64_t)hh_w;
    if (n == 0ull) return 0.0f;

    const uint64_t k_lo = (n - 1ull) / 2ull;
    const uint64_t k_hi = n / 2ull;

    // Pass 0: bits [30:20] (11 bits -> 2048 bins)
    uint32_t hist0[2048];
    memset(hist0, 0, sizeof hist0);
    for (uint32_t r = 0u; r < hh_h; r++) {
        const float *row = plane + (size_t)(r0 + r) * width + c0;
        for (uint32_t c = 0u; c < hh_w; c++) {
            const uint32_t u = f32_to_u32(row[c]) & 0x7FFFFFFFu;
            hist0[u >> 20u]++;
        }
    }
    uint32_t pref_lo = 0u, pref_hi = 0u;
    uint64_t rem_lo = k_lo, rem_hi = k_hi;
    {
        uint64_t acc = 0ull;
        int found_lo = 0, found_hi = 0;
        for (uint32_t b = 0u; b < 2048u; b++) {
            const uint64_t nxt = acc + hist0[b];
            if (!found_lo && nxt > k_lo) {
                pref_lo = b << 20u;
                rem_lo = k_lo - acc;
                found_lo = 1;
            }
            if (!found_hi && nxt > k_hi) {
                pref_hi = b << 20u;
                rem_hi = k_hi - acc;
                found_hi = 1;
                break;
            }
            acc = nxt;
        }
    }

    // Pass 1: bits [19:10] (10 bits -> 1024 bins)
    uint32_t h1_lo[1024], h1_hi[1024];
    memset(h1_lo, 0, sizeof h1_lo);
    const int same1 = (pref_lo == pref_hi);
    if (!same1) memset(h1_hi, 0, sizeof h1_hi);
    for (uint32_t r = 0u; r < hh_h; r++) {
        const float *row = plane + (size_t)(r0 + r) * width + c0;
        for (uint32_t c = 0u; c < hh_w; c++) {
            const uint32_t u = f32_to_u32(row[c]) & 0x7FFFFFFFu;
            const uint32_t p = u & 0x7FF00000u;
            if (p == pref_lo) h1_lo[(u >> 10u) & 1023u]++;
            if (!same1 && p == pref_hi) h1_hi[(u >> 10u) & 1023u]++;
        }
    }
    {
        uint64_t acc = 0ull;
        for (uint32_t b = 0u; b < 1024u; b++) {
            if (acc + h1_lo[b] > rem_lo) {
                pref_lo |= (b << 10u);
                rem_lo -= acc;
                break;
            }
            acc += h1_lo[b];
        }
        const uint32_t *hh = same1 ? h1_lo : h1_hi;
        acc = 0ull;
        for (uint32_t b = 0u; b < 1024u; b++) {
            if (acc + hh[b] > rem_hi) {
                pref_hi |= (b << 10u);
                rem_hi -= acc;
                break;
            }
            acc += hh[b];
        }
    }

    // Pass 2: bits [9:0] (10 bits -> 1024 bins)
    uint32_t h2_lo[1024], h2_hi[1024];
    memset(h2_lo, 0, sizeof h2_lo);
    const int same2 = (pref_lo == pref_hi);
    if (!same2) memset(h2_hi, 0, sizeof h2_hi);
    for (uint32_t r = 0u; r < hh_h; r++) {
        const float *row = plane + (size_t)(r0 + r) * width + c0;
        for (uint32_t c = 0u; c < hh_w; c++) {
            const uint32_t u = f32_to_u32(row[c]) & 0x7FFFFFFFu;
            const uint32_t p = u & 0x7FFFFC00u;
            if (p == pref_lo) h2_lo[u & 1023u]++;
            if (!same2 && p == pref_hi) h2_hi[u & 1023u]++;
        }
    }
    uint32_t val_lo = pref_lo, val_hi = pref_hi;
    {
        uint64_t acc = 0ull;
        for (uint32_t b = 0u; b < 1024u; b++) {
            if (acc + h2_lo[b] > rem_lo) {
                val_lo |= b;
                break;
            }
            acc += h2_lo[b];
        }
        const uint32_t *hh = same2 ? h2_lo : h2_hi;
        acc = 0ull;
        for (uint32_t b = 0u; b < 1024u; b++) {
            if (acc + hh[b] > rem_hi) {
                val_hi |= b;
                break;
            }
            acc += hh[b];
        }
    }
    return 0.5f * (u32_to_f32(val_lo) + u32_to_f32(val_hi));
}

static inline float apply_shrink_scalar(float w, float thr,
                                        bm_wavelet_thresh_mode mode,
                                        uint64_t *zeroed)
{
    const float aw = fabsf(w);
    if (thr <= 0.0f) {
        if (w == 0.0f) (*zeroed)++;
        return w;
    }
    if (aw <= thr) {
        (*zeroed)++;
        return 0.0f;
    }
    if (mode == BM_WAVELET_THRESH_SOFT) {
        return copysignf(aw - thr, w);
    }
    if (mode == BM_WAVELET_THRESH_HARD) {
        return w;
    }
    // Non-negative Garrote: w - T^2 / w
    return w - (thr * thr) / w;
}

static void shrink_subband_rect(float *plane, uint32_t width, uint32_t r0,
                                uint32_t r1, uint32_t c0, uint32_t c1,
                                float thr, bm_wavelet_thresh_mode mode,
                                uint64_t *zeroed_out)
{
    uint64_t zcnt = 0ull;
    const float thr2 = thr * thr;
    const float32x4_t vt = vdupq_n_f32(thr);
    const float32x4_t vt2 = vdupq_n_f32(thr2);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const uint32x4_t sign_m = vdupq_n_u32(0x80000000u);

    for (uint32_t r = r0; r < r1; r++) {
        float *row = plane + (size_t)r * width + c0;
        const uint32_t len = c1 - c0;
        uint32_t c = 0u;
        if (thr > 0.0f) {
            for (; c + 4u <= len; c += 4u) {
                float32x4_t w = vld1q_f32(row + c);
                float32x4_t aw = vabsq_f32(w);
                uint32x4_t keep = vcgtq_f32(aw, vt);
                uint32x4_t zmask = vshrq_n_u32(vmvnq_u32(keep), 31u);
                zcnt += (uint64_t)vaddvq_u32(zmask);
                float32x4_t res;
                if (mode == BM_WAVELET_THRESH_SOFT) {
                    float32x4_t mag = vmaxq_f32(vsubq_f32(aw, vt), vzero);
                    uint32x4_t sb = vandq_u32(vreinterpretq_u32_f32(w), sign_m);
                    res = vreinterpretq_f32_u32(
                        vorrq_u32(vreinterpretq_u32_f32(mag), sb));
                } else if (mode == BM_WAVELET_THRESH_HARD) {
                    res = vbslq_f32(keep, w, vzero);
                } else {
                    float32x4_t safe_w = vbslq_f32(keep, w, vdupq_n_f32(1.0f));
                    float32x4_t g = vsubq_f32(w, vdivq_f32(vt2, safe_w));
                    res = vbslq_f32(keep, g, vzero);
                }
                vst1q_f32(row + c, res);
            }
        }
        for (; c < len; c++) {
            row[c] = apply_shrink_scalar(row[c], thr, mode, &zcnt);
        }
    }
    *zeroed_out += zcnt;
}

static float subband_compute_threshold(const float *plane, uint32_t width,
                                       uint32_t r0, uint32_t r1, uint32_t c0,
                                       uint32_t c1, float sigma,
                                       const bm_wavelet_denoise_2d_desc *desc)
{
    if (desc->rule == BM_WAVELET_SHRINK_FIXED) {
        return desc->threshold;
    }
    if (sigma <= 0.0f) {
        return 0.0f;
    }
    const uint64_t n_sb = (uint64_t)(r1 - r0) * (uint64_t)(c1 - c0);
    if (n_sb == 0ull) {
        return 0.0f;
    }
    if (desc->rule == BM_WAVELET_SHRINK_VISUSHRINK) {
        const double hw = (double)desc->height * (double)desc->width;
        return (float)((double)sigma * sqrt(2.0 * log(hw)));
    }
    double sum_sq = 0.0;
    for (uint32_t r = r0; r < r1; r++) {
        const float *row = plane + (size_t)r * width + c0;
        for (uint32_t c = 0u; c < c1 - c0; c++) {
            const double v = (double)row[c];
            sum_sq += v * v;
        }
    }
    const double var_y = sum_sq / (double)n_sb;
    const double sig2 = (double)sigma * (double)sigma;
    if (desc->rule == BM_WAVELET_SHRINK_BAYESSHRINK) {
        const double vx = var_y - sig2;
        if (vx <= 0.0) {
            return FLT_MAX;
        }
        const double sx = sqrt(vx);
        if (sx <= 1e-12 * (double)sigma) {
            return FLT_MAX;
        }
        const double t = sig2 / sx;
        return t > (double)FLT_MAX ? FLT_MAX : (float)t;
    }
    // SureShrink (256-bin grid over [0, t_u] with Donoho-Johnstone sparsity fallback)
    if (n_sb < 2ull) {
        return 0.0f;
    }
    const double inv_sig = 1.0 / (double)sigma;
    const double t_u = sqrt(2.0 * log((double)n_sb));
    const double s2 = (sum_sq * inv_sig * inv_sig) / (double)n_sb - 1.0;
    const double lg2 = log2((double)n_sb);
    const double crit = (lg2 * sqrt(lg2)) / sqrt((double)n_sb);
    if (s2 <= crit || t_u <= 0.0) {
        return (float)((double)sigma * t_u);
    }
    uint32_t cnt[WAVELET_SURE_BINS];
    double sum2[WAVELET_SURE_BINS];
    memset(cnt, 0, sizeof cnt);
    memset(sum2, 0, sizeof sum2);
    const double inv_tu_256 = (double)WAVELET_SURE_BINS / t_u;
    for (uint32_t r = r0; r < r1; r++) {
        const float *row = plane + (size_t)r * width + c0;
        for (uint32_t c = 0u; c < c1 - c0; c++) {
            const double u = fabs((double)row[c]) * inv_sig;
            if (u < t_u) {
                double scaled = floor(u * inv_tu_256);
                if (scaled < 0.0) scaled = 0.0;
                if (scaled > 255.0) scaled = 255.0;
                const uint32_t b = (uint32_t)scaled;
                cnt[b]++;
                sum2[b] += u * u;
            }
        }
    }
    double best_risk = (double)n_sb;
    uint32_t best_k = 0u;
    uint64_t cum_c = 0ull;
    double cum_s2 = 0.0;
    for (uint32_t k = 1u; k <= WAVELET_SURE_BINS; k++) {
        cum_c += cnt[k - 1u];
        cum_s2 += sum2[k - 1u];
        const double tk = ((double)k / (double)WAVELET_SURE_BINS) * t_u;
        const double risk = (double)n_sb - 2.0 * (double)cum_c + cum_s2 +
                            (double)(n_sb - cum_c) * (tk * tk);
        if (risk < best_risk) {
            best_risk = risk;
            best_k = k;
        }
    }
    return (float)((double)sigma *
                   ((double)best_k / (double)WAVELET_SURE_BINS) * t_u);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_wavelet_denoise_2d_range_f32(const bm_wavelet_denoise_2d_desc *desc,
                                    uint32_t b_start, uint32_t b_end,
                                    const float *in, float *out,
                                    uint32_t threads, double *sigma_sum_out,
                                    double *thresh_sum_out,
                                    double *zfrac_sum_out)
{
    if (b_start >= b_end) return BM_OK;
    bm_wavelet_2d_desc d2 = {desc->batch,  desc->height,   desc->width,
                             desc->levels, desc->family,   desc->boundary,
                             0u};
    // Step 1: Forward multi-level 2D DWT
    bm_status st = bm_cpu_wavelet_2d_range_f32(&d2, b_start, b_end, in, out, 0,
                                               threads);
    if (st != BM_OK) return st;

    // Step 2: Estimate sigma & shrink detail subbands per image in [b_start, b_end)
    const size_t plane = (size_t)desc->height * (size_t)desc->width;
    double sig_sum = 0.0, thr_sum = 0.0, zf_sum = 0.0;
    for (uint32_t b = b_start; b < b_end; b++) {
        float *p = out + (size_t)b * plane;
        float sigma = 0.0f;
        if (desc->rule != BM_WAVELET_SHRINK_FIXED) {
            if (desc->sigma_override > 0.0f) {
                sigma = desc->sigma_override;
            } else {
                const float med =
                    exact_hh1_median_abs(p, desc->height, desc->width);
                sigma = med / WAVELET_MAD_CONST;
                if (!isfinite(sigma) ||
                    (sigma > 0.0f && (!isfinite(sigma * sigma) ||
                                      !isfinite(1.0f / sigma)))) {
                    return BM_ERR_RANGE;
                }
            }
        }
        sig_sum += (double)sigma;

        uint32_t ch = desc->height, cw = desc->width;
        double sb_thr_acc = 0.0;
        uint32_t sb_cnt = 0u;
        uint64_t tot_detail = 0ull, tot_zero = 0ull;
        for (uint32_t l = 0u; l < desc->levels; l++) {
            const uint32_t nh = (ch + 1u) / 2u;
            const uint32_t nw = (cw + 1u) / 2u;
            const uint32_t rects[3][4] = {
                {0u, nh, nw, cw},  // LH
                {nh, ch, 0u, nw},  // HL
                {nh, ch, nw, cw},  // HH
            };
            for (int band = 0; band < 3; band++) {
                const uint32_t r0 = rects[band][0], r1 = rects[band][1];
                const uint32_t c0 = rects[band][2], c1 = rects[band][3];
                const float thr =
                    subband_compute_threshold(p, desc->width, r0, r1, c0, c1,
                                              sigma, desc);
                if (!isfinite(thr) || thr >= FLT_MAX) {
                    // Pure-noise BayesShrink subband -> zero everything cleanly
                    for (uint32_t r = r0; r < r1; r++) {
                        memset(p + (size_t)r * desc->width + c0, 0,
                               (size_t)(c1 - c0) * sizeof(float));
                    }
                    const uint64_t n_sb = (uint64_t)(r1 - r0) * (uint64_t)(c1 - c0);
                    tot_zero += n_sb;
                    tot_detail += n_sb;
                    sb_thr_acc += 0.0;
                } else {
                    shrink_subband_rect(p, desc->width, r0, r1, c0, c1, thr,
                                        desc->thresh_mode, &tot_zero);
                    tot_detail += (uint64_t)(r1 - r0) * (uint64_t)(c1 - c0);
                    sb_thr_acc += (double)thr;
                    sb_cnt++;
                }
            }
            ch = nh;
            cw = nw;
        }
        thr_sum += (sb_cnt > 0u) ? (sb_thr_acc / (double)sb_cnt) : 0.0;
        zf_sum += (tot_detail > 0ull)
                      ? ((double)tot_zero / (double)tot_detail)
                      : 0.0;
    }

    // Step 3: Inverse multi-level 2D IDWT in-place on out
    st = bm_cpu_wavelet_2d_range_f32(&d2, b_start, b_end, out, out, 1, threads);
    if (st != BM_OK) return st;

    if (sigma_sum_out != NULL) *sigma_sum_out = sig_sum;
    if (thresh_sum_out != NULL) *thresh_sum_out = thr_sum;
    if (zfrac_sum_out != NULL) *zfrac_sum_out = zf_sum;
    return BM_OK;
}

bm_status bm_cpu_wavelet_denoise_2d_f32(const bm_wavelet_denoise_2d_desc *desc,
                                        const float *in, float *out,
                                        const bm_wavelet_params *params,
                                        bm_wavelet_denoise_info *info)
{
    bm_status st = bm_wavelet_denoise_2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (in == NULL || out == NULL) return BM_ERR_ARG;
    const size_t bytes = (size_t)desc->batch * (size_t)desc->height *
                         (size_t)desc->width * sizeof(float);
    if (ptrs_partial_overlap(in, out, bytes)) return BM_ERR_ARG;

    double sig_s = 0.0, thr_s = 0.0, zf_s = 0.0;
    st = bm_cpu_wavelet_denoise_2d_range_f32(
        desc, 0u, desc->batch, in, out, params != NULL ? params->threads : 0u,
        &sig_s, &thr_s, &zf_s);
    if (st != BM_OK) return st;
    if (info != NULL) {
        const double inv_b = 1.0 / (double)desc->batch;
        info->sigma_est = sig_s * inv_b;
        info->mean_threshold = thr_s * inv_b;
        info->zero_frac = zf_s * inv_b;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 5. Baremetal NEON 2D FFT + FISTA CS-MRI Reconstruction Engine
// ---------------------------------------------------------------------------

// Self-contained radix-2 iterative Cooley-Tukey 1D complex FFT (N = 8..2048).
// dir = -1 for forward (-2*pi*i), dir = +1 for inverse (+2*pi*i).
static void cpu_fft1d_c32(float *re, float *im, uint32_t n, int dir,
                          float scale)
{
    // Bit-reversal permutation
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        const uint32_t half = len >> 1u;
        const double ang = ((double)dir * 2.0 * WAVELET_PI) / (double)len;
        const double wlr = cos(ang);
        const double wli = sin(ang);
        if (half >= 4u) {
            // Vectorized 4-wide NEON butterfly across k
            float wr_tab[1024], wi_tab[1024];
            double cur_r = 1.0, cur_i = 0.0;
            for (uint32_t k = 0u; k < half; k++) {
                wr_tab[k] = (float)cur_r;
                wi_tab[k] = (float)cur_i;
                const double nr = cur_r * wlr - cur_i * wli;
                const double ni = cur_r * wli + cur_i * wlr;
                cur_r = nr;
                cur_i = ni;
            }
            for (uint32_t i = 0u; i < n; i += len) {
                for (uint32_t k = 0u; k < half; k += 4u) {
                    float32x4_t wr = vld1q_f32(wr_tab + k);
                    float32x4_t wi = vld1q_f32(wi_tab + k);
                    float32x4_t ur = vld1q_f32(re + i + k);
                    float32x4_t ui = vld1q_f32(im + i + k);
                    float32x4_t vr = vld1q_f32(re + i + k + half);
                    float32x4_t vi = vld1q_f32(im + i + k + half);
                    float32x4_t tr = vmlsq_f32(vmulq_f32(vr, wr), vi, wi);
                    float32x4_t ti = vfmaq_f32(vmulq_f32(vr, wi), vi, wr);
                    vst1q_f32(re + i + k, vaddq_f32(ur, tr));
                    vst1q_f32(im + i + k, vaddq_f32(ui, ti));
                    vst1q_f32(re + i + k + half, vsubq_f32(ur, tr));
                    vst1q_f32(im + i + k + half, vsubq_f32(ui, ti));
                }
            }
        } else {
            for (uint32_t i = 0u; i < n; i += len) {
                double cur_r = 1.0, cur_i = 0.0;
                for (uint32_t k = 0u; k < half; k++) {
                    const float wr = (float)cur_r, wi = (float)cur_i;
                    const float vr = re[i + k + half], vi = im[i + k + half];
                    const float tr = vr * wr - vi * wi;
                    const float ti = vr * wi + vi * wr;
                    const float ur = re[i + k], ui = im[i + k];
                    re[i + k] = ur + tr;
                    im[i + k] = ui + ti;
                    re[i + k + half] = ur - tr;
                    im[i + k + half] = ui - ti;
                    const double nr = cur_r * wlr - cur_i * wli;
                    const double ni = cur_r * wli + cur_i * wlr;
                    cur_r = nr;
                    cur_i = ni;
                }
            }
        }
    }
    if (scale != 1.0f) {
        const float32x4_t vs = vdupq_n_f32(scale);
        uint32_t i = 0u;
        for (; i + 4u <= n; i += 4u) {
            vst1q_f32(re + i, vmulq_f32(vld1q_f32(re + i), vs));
            vst1q_f32(im + i, vmulq_f32(vld1q_f32(im + i), vs));
        }
        for (; i < n; i++) {
            re[i] *= scale;
            im[i] *= scale;
        }
    }
}

typedef struct cpu_fft2d_job {
    float *re;
    float *im;
    uint32_t h;
    uint32_t w;
    int dir;
    float scale;
    uint32_t parts;
} cpu_fft2d_job;

static void cpu_fft2d_rows_worker(void *ctx, uint32_t tid)
{
    cpu_fft2d_job *j = (cpu_fft2d_job *)ctx;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->h * tid) / j->parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->h * (tid + 1u)) / j->parts);
    for (uint32_t r = r0; r < r1; r++) {
        cpu_fft1d_c32(j->re + (size_t)r * j->w, j->im + (size_t)r * j->w, j->w,
                      j->dir, 1.0f);
    }
}

static void cpu_fft2d_cols_worker(void *ctx, uint32_t tid)
{
    cpu_fft2d_job *j = (cpu_fft2d_job *)ctx;
    const uint32_t c0 = (uint32_t)(((uint64_t)j->w * tid) / j->parts);
    const uint32_t c1 = (uint32_t)(((uint64_t)j->w * (tid + 1u)) / j->parts);
    float col_r[WAVELET_CS_MRI_MAX_DIM], col_i[WAVELET_CS_MRI_MAX_DIM];
    for (uint32_t c = c0; c < c1; c++) {
        for (uint32_t r = 0u; r < j->h; r++) {
            col_r[r] = j->re[(size_t)r * j->w + c];
            col_i[r] = j->im[(size_t)r * j->w + c];
        }
        cpu_fft1d_c32(col_r, col_i, j->h, j->dir, j->scale);
        for (uint32_t r = 0u; r < j->h; r++) {
            j->re[(size_t)r * j->w + c] = col_r[r];
            j->im[(size_t)r * j->w + c] = col_i[r];
        }
    }
}

static void cpu_fft2d_unitary(float *re, float *im, uint32_t h, uint32_t w,
                              int dir, uint32_t threads)
{
    const float inv_sqrt_hw = (float)(1.0 / sqrt((double)h * (double)w));
    const uint64_t hw = (uint64_t)h * (uint64_t)w;
    const uint32_t rp = hw >= 8192ull ? resolve_threads(threads, h, 4u) : 1u;
    const uint32_t cp = hw >= 8192ull ? resolve_threads(threads, w, 4u) : 1u;
    cpu_fft2d_job rj = {re, im, h, w, dir, 1.0f, rp};
    if (rp == 1u) {
        cpu_fft2d_rows_worker(&rj, 0u);
    } else {
        bm_sme_pool_run(cpu_fft2d_rows_worker, &rj, rp);
    }
    cpu_fft2d_job cj = {re, im, h, w, dir, inv_sqrt_hw, cp};
    if (cp == 1u) {
        cpu_fft2d_cols_worker(&cj, 0u);
    } else {
        bm_sme_pool_run(cpu_fft2d_cols_worker, &cj, cp);
    }
}

// Chambolle's dual projection for prox_{tau * TV}(u) on a single real HxW plane.
static void cpu_tv_prox_plane(float *u, uint32_t h, uint32_t w, float tau,
                              uint32_t iters, float *px, float *py, float *divw)
{
    const size_t hw = (size_t)h * (size_t)w;
    memset(px, 0, hw * sizeof(float));
    memset(py, 0, hw * sizeof(float));
    const float inv_tau = 1.0f / tau;

    for (uint32_t it = 0u; it < iters; it++) {
        for (uint32_t r = 0u; r < h; r++) {
            const size_t rb = (size_t)r * w;
            for (uint32_t c = 0u; c < w; c++) {
                const float dx =
                    (c == 0u)
                        ? px[rb]
                        : (c + 1u == w ? -px[rb + w - 2u]
                                       : (px[rb + c] - px[rb + c - 1u]));
                const float dy =
                    (r == 0u)
                        ? py[c]
                        : (r + 1u == h
                               ? -py[(size_t)(h - 2u) * w + c]
                               : (py[rb + c] - py[(size_t)(r - 1u) * w + c]));
                divw[rb + c] = (dx + dy) - u[rb + c] * inv_tau;
            }
        }
        for (uint32_t r = 0u; r < h; r++) {
            const size_t rb = (size_t)r * w;
            for (uint32_t c = 0u; c < w; c++) {
                const float w0 = divw[rb + c];
                const float gx = (c + 1u < w) ? (divw[rb + c + 1u] - w0) : 0.0f;
                const float gy =
                    (r + 1u < h) ? (divw[(size_t)(r + 1u) * w + c] - w0) : 0.0f;
                const float nx = px[rb + c] + 0.125f * gx;
                const float ny = py[rb + c] + 0.125f * gy;
                const float mag = sqrtf(nx * nx + ny * ny);
                const float sc = mag > 1.0f ? (1.0f / mag) : 1.0f;
                px[rb + c] = nx * sc;
                py[rb + c] = ny * sc;
            }
        }
    }
    for (uint32_t r = 0u; r < h; r++) {
        const size_t rb = (size_t)r * w;
        for (uint32_t c = 0u; c < w; c++) {
            const float dx =
                (c == 0u)
                    ? px[rb]
                    : (c + 1u == w ? -px[rb + w - 2u]
                                   : (px[rb + c] - px[rb + c - 1u]));
            const float dy =
                (r == 0u)
                    ? py[c]
                    : (r + 1u == h
                           ? -py[(size_t)(h - 2u) * w + c]
                           : (py[rb + c] - py[(size_t)(r - 1u) * w + c]));
            u[rb + c] -= tau * (dx + dy);
        }
    }
}

static double cpu_tv_norm_plane(const float *x, uint32_t h, uint32_t w)
{
    double tv = 0.0;
    for (uint32_t r = 0u; r < h; r++) {
        const size_t rb = (size_t)r * w;
        for (uint32_t c = 0u; c < w; c++) {
            const float x0 = x[rb + c];
            const float gx = (c + 1u < w) ? (x[rb + c + 1u] - x0) : 0.0f;
            const float gy =
                (r + 1u < h) ? (x[(size_t)(r + 1u) * w + c] - x0) : 0.0f;
            tv += sqrt((double)gx * (double)gx + (double)gy * (double)gy);
        }
    }
    return tv;
}

static double cpu_cs_mri_eval_obj(const bm_wavelet_cs_mri_desc *desc,
                                  const float *x_re, const float *x_im,
                                  const float *y_re, const float *y_im,
                                  const float *mask, float *tmp_re,
                                  float *tmp_im, uint32_t threads)
{
    const uint32_t h = desc->height, w = desc->width;
    const size_t hw = (size_t)h * (size_t)w;
    memcpy(tmp_re, x_re, hw * sizeof(float));
    memcpy(tmp_im, x_im, hw * sizeof(float));
    cpu_fft2d_unitary(tmp_re, tmp_im, h, w, -1, threads);
    double data_sq = 0.0;
    for (size_t i = 0u; i < hw; i++) {
        const double m = (double)mask[i];
        const double dr = m * (double)tmp_re[i] - (double)y_re[i];
        const double di = m * (double)tmp_im[i] - (double)y_im[i];
        data_sq += dr * dr + di * di;
    }
    double obj = 0.5 * data_sq;

    if (desc->lambda_w > 0.0f) {
        bm_wavelet_2d_desc d2 = {1u, h, w, desc->levels, desc->family,
                                 desc->boundary, 0u};
        (void)bm_cpu_wavelet_2d_range_f32(&d2, 0u, 1u, x_re, tmp_re, 0,
                                          threads);
        (void)bm_cpu_wavelet_2d_range_f32(&d2, 0u, 1u, x_im, tmp_im, 0,
                                          threads);
        uint32_t ll_h = h, ll_w = w;
        if ((desc->flags & BM_WAVELET_CS_MRI_THRESH_LL) == 0u) {
            for (uint32_t l = 0u; l < desc->levels; l++) {
                ll_h = (ll_h + 1u) / 2u;
                ll_w = (ll_w + 1u) / 2u;
            }
        } else {
            ll_h = 0u;
            ll_w = 0u;
        }
        double l1 = 0.0;
        for (uint32_t r = 0u; r < h; r++) {
            const size_t rb = (size_t)r * w;
            for (uint32_t c = 0u; c < w; c++) {
                if (r < ll_h && c < ll_w) continue;
                l1 += fabs((double)tmp_re[rb + c]) +
                      fabs((double)tmp_im[rb + c]);
            }
        }
        obj += (double)desc->lambda_w * l1;
    }
    if (desc->lambda_tv > 0.0f) {
        double tv = cpu_tv_norm_plane(x_re, h, w);
        if ((desc->flags & BM_WAVELET_CS_MRI_REAL_PROJ) == 0u) {
            tv += cpu_tv_norm_plane(x_im, h, w);
        }
        obj += (double)desc->lambda_tv * tv;
    }
    return obj;
}

static bm_status cpu_cs_mri_slice(const bm_wavelet_cs_mri_desc *desc,
                                  const float *y_interleaved, const float *mask,
                                  const float *x_init_slice,
                                  float *x_out_slice, uint32_t inner_threads,
                                  int want_obj, double *obj_init_out,
                                  double *obj_final_out)
{
    const uint32_t h = desc->height, w = desc->width;
    const size_t hw = (size_t)h * (size_t)w;
    const float step = desc->step_size > 0.0f ? desc->step_size : 1.0f;
    const float thr_w = step * desc->lambda_w;
    const uint32_t tv_iters =
        (desc->lambda_tv > 0.0f)
            ? (desc->tv_iters > 0u ? desc->tv_iters
                                   : WAVELET_CS_MRI_DEFAULT_TV_ITERS)
            : 0u;
    const float tau_tv = step * desc->lambda_tv;
    const int real_proj = (desc->flags & BM_WAVELET_CS_MRI_REAL_PROJ) != 0u;
    const int thresh_ll = (desc->flags & BM_WAVELET_CS_MRI_THRESH_LL) != 0u;

    const size_t n_planes = (tv_iters > 0u) ? 13u : 10u;
    int sc_slot = -1;
    float *mem = (float *)wav_scratch_borrow(n_planes * hw * sizeof(float),
                                             &sc_slot);
    if (mem == NULL) return BM_ERR_MEMORY;

    float *y_re = mem + 0u * hw;
    float *y_im = mem + 1u * hw;
    float *x_re = mem + 2u * hw;
    float *x_im = mem + 3u * hw;
    float *z_re = mem + 4u * hw;
    float *z_im = mem + 5u * hw;
    float *u_re = mem + 6u * hw;
    float *u_im = mem + 7u * hw;
    float *k_re = mem + 8u * hw;
    float *k_im = mem + 9u * hw;
    float *tv_px = (tv_iters > 0u) ? (mem + 10u * hw) : NULL;
    float *tv_py = (tv_iters > 0u) ? (mem + 11u * hw) : NULL;
    float *tv_dw = (tv_iters > 0u) ? (mem + 12u * hw) : NULL;

    // Deinterleave y and check finiteness.
    for (size_t i = 0u; i < hw; i++) {
        const float yr = y_interleaved[2u * i];
        const float yi = y_interleaved[2u * i + 1u];
        if (!isfinite(yr) || !isfinite(yi)) {
            wav_scratch_release(sc_slot, mem);
            return BM_ERR_NONFINITE;
        }
        y_re[i] = yr;
        y_im[i] = yi;
    }

    // Initialize x_0: x_init or zero-filled adjoint F^*(M * y).
    if (x_init_slice != NULL) {
        for (size_t i = 0u; i < hw; i++) {
            const float xr = x_init_slice[2u * i];
            const float xi = x_init_slice[2u * i + 1u];
            if (!isfinite(xr) || !isfinite(xi)) {
                wav_scratch_release(sc_slot, mem);
                return BM_ERR_NONFINITE;
            }
            x_re[i] = xr;
            x_im[i] = real_proj ? 0.0f : xi;
        }
    } else {
        for (size_t i = 0u; i < hw; i++) {
            x_re[i] = mask[i] * y_re[i];
            x_im[i] = mask[i] * y_im[i];
        }
        cpu_fft2d_unitary(x_re, x_im, h, w, +1, inner_threads);
        if (real_proj) {
            memset(x_im, 0, hw * sizeof(float));
        }
    }
    memcpy(z_re, x_re, hw * sizeof(float));
    memcpy(z_im, x_im, hw * sizeof(float));

    if (want_obj && obj_init_out != NULL) {
        *obj_init_out = cpu_cs_mri_eval_obj(desc, x_re, x_im, y_re, y_im, mask,
                                            k_re, k_im, inner_threads);
    }

    bm_wavelet_2d_desc d2 = {1u, h, w, desc->levels, desc->family,
                             desc->boundary, 0u};
    uint32_t ll_h = h, ll_w = w;
    if (!thresh_ll) {
        for (uint32_t l = 0u; l < desc->levels; l++) {
            ll_h = (ll_h + 1u) / 2u;
            ll_w = (ll_w + 1u) / 2u;
        }
    } else {
        ll_h = 0u;
        ll_w = 0u;
    }

    double t_k = 1.0;
    for (uint32_t it = 0u; it < desc->max_iters; it++) {
        // 1. Data-fidelity gradient: G = F^*(M * (M * F(z) - y))
        memcpy(k_re, z_re, hw * sizeof(float));
        memcpy(k_im, z_im, hw * sizeof(float));
        cpu_fft2d_unitary(k_re, k_im, h, w, -1, inner_threads);
        for (size_t i = 0u; i < hw; i++) {
            const float m = mask[i];
            k_re[i] = m * (m * k_re[i] - y_re[i]);
            k_im[i] = m * (m * k_im[i] - y_im[i]);
        }
        cpu_fft2d_unitary(k_re, k_im, h, w, +1, inner_threads);
        for (size_t i = 0u; i < hw; i++) {
            u_re[i] = z_re[i] - step * k_re[i];
            u_im[i] = real_proj ? 0.0f : (z_im[i] - step * k_im[i]);
        }

        // 2. Wavelet L1 proximal: u = W^{-1}(S_{step*lambda_w}(W(u)))
        if (thr_w > 0.0f) {
            bm_status st = bm_cpu_wavelet_2d_range_f32(&d2, 0u, 1u, u_re, u_re,
                                                       0, inner_threads);
            if (st != BM_OK) {
                wav_scratch_release(sc_slot, mem);
                return st;
            }
            uint64_t dummy_z = 0ull;
            if (thresh_ll) {
                shrink_subband_rect(u_re, w, 0u, h, 0u, w, thr_w,
                                    BM_WAVELET_THRESH_SOFT, &dummy_z);
            } else {
                shrink_subband_rect(u_re, w, 0u, ll_h, ll_w, w, thr_w,
                                    BM_WAVELET_THRESH_SOFT, &dummy_z);
                shrink_subband_rect(u_re, w, ll_h, h, 0u, w, thr_w,
                                    BM_WAVELET_THRESH_SOFT, &dummy_z);
            }
            st = bm_cpu_wavelet_2d_range_f32(&d2, 0u, 1u, u_re, u_re, 1,
                                             inner_threads);
            if (st != BM_OK) {
                wav_scratch_release(sc_slot, mem);
                return st;
            }

            if (!real_proj) {
                st = bm_cpu_wavelet_2d_range_f32(&d2, 0u, 1u, u_im, u_im, 0,
                                                 inner_threads);
                if (st != BM_OK) {
                    wav_scratch_release(sc_slot, mem);
                    return st;
                }
                if (thresh_ll) {
                    shrink_subband_rect(u_im, w, 0u, h, 0u, w, thr_w,
                                        BM_WAVELET_THRESH_SOFT, &dummy_z);
                } else {
                    shrink_subband_rect(u_im, w, 0u, ll_h, ll_w, w, thr_w,
                                        BM_WAVELET_THRESH_SOFT, &dummy_z);
                    shrink_subband_rect(u_im, w, ll_h, h, 0u, w, thr_w,
                                        BM_WAVELET_THRESH_SOFT, &dummy_z);
                }
                st = bm_cpu_wavelet_2d_range_f32(&d2, 0u, 1u, u_im, u_im, 1,
                                                 inner_threads);
                if (st != BM_OK) {
                    wav_scratch_release(sc_slot, mem);
                    return st;
                }
            }
        }

        // 3. Optional Total-Variation Chambolle proximal step
        if (tv_iters > 0u) {
            cpu_tv_prox_plane(u_re, h, w, tau_tv, tv_iters, tv_px, tv_py,
                              tv_dw);
            if (!real_proj) {
                cpu_tv_prox_plane(u_im, h, w, tau_tv, tv_iters, tv_px, tv_py,
                                  tv_dw);
            }
        }

        // 4. Nesterov acceleration
        const double t_next = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t_k * t_k));
        const float beta = (float)((t_k - 1.0) / t_next);
        t_k = t_next;

        const float32x4_t vb = vdupq_n_f32(beta);
        size_t i = 0u;
        for (; i + 4u <= hw; i += 4u) {
            float32x4_t nr = vld1q_f32(u_re + i);
            float32x4_t or_ = vld1q_f32(x_re + i);
            vst1q_f32(z_re + i, vfmaq_f32(nr, vb, vsubq_f32(nr, or_)));
            vst1q_f32(x_re + i, nr);
            if (!real_proj) {
                float32x4_t ni = vld1q_f32(u_im + i);
                float32x4_t oi = vld1q_f32(x_im + i);
                vst1q_f32(z_im + i, vfmaq_f32(ni, vb, vsubq_f32(ni, oi)));
                vst1q_f32(x_im + i, ni);
            }
        }
        for (; i < hw; i++) {
            const float nr = u_re[i];
            z_re[i] = nr + beta * (nr - x_re[i]);
            x_re[i] = nr;
            if (!real_proj) {
                const float ni = u_im[i];
                z_im[i] = ni + beta * (ni - x_im[i]);
                x_im[i] = ni;
            }
        }
    }

    if (check_finite_buf(x_re, hw) != 0u || check_finite_buf(x_im, hw) != 0u) {
        wav_scratch_release(sc_slot, mem);
        return BM_ERR_NONFINITE;
    }
    if (want_obj && obj_final_out != NULL) {
        *obj_final_out = cpu_cs_mri_eval_obj(desc, x_re, x_im, y_re, y_im, mask,
                                             k_re, k_im, inner_threads);
    }
    for (size_t i = 0u; i < hw; i++) {
        x_out_slice[2u * i] = x_re[i];
        x_out_slice[2u * i + 1u] = real_proj ? 0.0f : x_im[i];
    }
    wav_scratch_release(sc_slot, mem);
    return BM_OK;
}

typedef struct cpu_csmri_batch_job {
    const bm_wavelet_cs_mri_desc *desc;
    const float *kspace;
    const float *mask;
    const float *x_init;
    float *x_out;
    uint32_t b_start;
    uint32_t b_end;
    int want_obj;
    double obj_init[BM_SME_MAX_THREADS];
    double obj_final[BM_SME_MAX_THREADS];
    uint32_t parts;
    int32_t err;
} cpu_csmri_batch_job;

static void cpu_csmri_batch_worker(void *ctx, uint32_t tid)
{
    cpu_csmri_batch_job *j = (cpu_csmri_batch_job *)ctx;
    const uint32_t cnt = j->b_end - j->b_start;
    const uint32_t b0 = j->b_start + (uint32_t)(((uint64_t)cnt * tid) / j->parts);
    const uint32_t b1 =
        j->b_start + (uint32_t)(((uint64_t)cnt * (tid + 1u)) / j->parts);
    const size_t slice_f =
        (size_t)j->desc->height * (size_t)j->desc->width * 2u;
    double oi = 0.0, of = 0.0;
    for (uint32_t b = b0; b < b1; b++) {
        double si = 0.0, sf = 0.0;
        bm_status st = cpu_cs_mri_slice(
            j->desc, j->kspace + (size_t)b * slice_f, j->mask,
            j->x_init != NULL ? (j->x_init + (size_t)b * slice_f) : NULL,
            j->x_out + (size_t)b * slice_f, 1u, j->want_obj, &si, &sf);
        if (st != BM_OK) {
            int32_t zero = 0;
            __atomic_compare_exchange_n(&j->err, &zero, (int32_t)st, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED);
            return;
        }
        oi += si;
        of += sf;
    }
    j->obj_init[tid] = oi;
    j->obj_final[tid] = of;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_wavelet_cs_mri_range_f32(const bm_wavelet_cs_mri_desc *desc,
                                uint32_t b_start, uint32_t b_end,
                                const float *kspace_in, const float *mask,
                                const float *x_init, float *x_out,
                                uint32_t threads, int want_obj,
                                double *obj_init_out, double *obj_final_out)
{
    if (b_start >= b_end) return BM_OK;
    const size_t hw = (size_t)desc->height * (size_t)desc->width;
    // Validate mask entries: finite and in [0, 1].
    for (size_t i = 0u; i < hw; i++) {
        const float m = mask[i];
        if (!isfinite(m)) return BM_ERR_NONFINITE;
        if (m < 0.0f || m > 1.0f) return BM_ERR_RANGE;
    }
    const uint32_t cnt = b_end - b_start;
    const uint32_t want_t = resolve_threads(threads, (uint64_t)cnt * hw, 1u);
    const size_t slice_f = hw * 2u;

    if (cnt == 1u || cnt < want_t) {
        double oi = 0.0, of = 0.0;
        for (uint32_t b = b_start; b < b_end; b++) {
            double si = 0.0, sf = 0.0;
            bm_status st = cpu_cs_mri_slice(
                desc, kspace_in + (size_t)b * slice_f, mask,
                x_init != NULL ? (x_init + (size_t)b * slice_f) : NULL,
                x_out + (size_t)b * slice_f, threads, want_obj, &si, &sf);
            if (st != BM_OK) return st;
            oi += si;
            of += sf;
        }
        if (obj_init_out != NULL) *obj_init_out = oi;
        if (obj_final_out != NULL) *obj_final_out = of;
        return BM_OK;
    }

    const uint32_t parts = resolve_threads(threads, cnt, 1u);
    cpu_csmri_batch_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.kspace = kspace_in;
    job.mask = mask;
    job.x_init = x_init;
    job.x_out = x_out;
    job.b_start = b_start;
    job.b_end = b_end;
    job.want_obj = want_obj;
    job.parts = parts;
    bm_sme_pool_run(cpu_csmri_batch_worker, &job, parts);
    const int32_t e = __atomic_load_n(&job.err, __ATOMIC_RELAXED);
    if (e != 0) return (bm_status)e;
    double oi = 0.0, of = 0.0;
    for (uint32_t i = 0u; i < parts; i++) {
        oi += job.obj_init[i];
        of += job.obj_final[i];
    }
    if (obj_init_out != NULL) *obj_init_out = oi;
    if (obj_final_out != NULL) *obj_final_out = of;
    return BM_OK;
}

bm_status bm_cpu_wavelet_cs_mri_f32(const bm_wavelet_cs_mri_desc *desc,
                                    const float *kspace_in, const float *mask,
                                    const float *x_init, float *x_out,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_cs_mri_info *info)
{
    bm_status st = bm_wavelet_cs_mri_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (kspace_in == NULL || mask == NULL || x_out == NULL) return BM_ERR_ARG;

    const size_t hw = (size_t)desc->height * (size_t)desc->width;
    const size_t mask_bytes = hw * sizeof(float);
    const size_t cplx_bytes = (size_t)desc->batch * hw * 2u * sizeof(float);
    if (ptrs_overlap(x_out, cplx_bytes, kspace_in, cplx_bytes) ||
        ptrs_overlap(x_out, cplx_bytes, mask, mask_bytes) ||
        (x_init != NULL && ptrs_partial_overlap(x_init, x_out, cplx_bytes))) {
        return BM_ERR_ARG;
    }

    double oi = 0.0, of = 0.0;
    st = bm_cpu_wavelet_cs_mri_range_f32(
        desc, 0u, desc->batch, kspace_in, mask, x_init, x_out,
        params != NULL ? params->threads : 0u, info != NULL ? 1 : 0, &oi, &of);
    if (st != BM_OK) return st;
    if (info != NULL) {
        info->obj_init = oi;
        info->obj_final = of;
        info->iters_done = desc->max_iters;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}
