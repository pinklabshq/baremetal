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
#include <baremetal/vision.h>

#include "sme_pool.h"

#define VISION_CPU_SCRATCH_SLOTS 4u
#define VISION_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define VISION_MAX_ELEMS ((size_t)1u << 30)
#define VISION_DEFAULT_LM_LAMBDA 1e-3f
#define VISION_PHILOX_MAGIC 0x5649534Eu

static pthread_once_t g_vision_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_vision_pcores = 1u;

static void detect_vision_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_VISION_MAX_THREADS) cores = BM_VISION_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_vision_pcores = cores;
}

static uint32_t vision_pcores(void)
{
    pthread_once(&g_vision_pcores_once, detect_vision_pcores);
    return g_vision_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? vision_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint64_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if ((uint64_t)n > cap) n = (uint32_t)cap;
    }
    if ((uint64_t)n > work_items) {
        n = work_items > 0u ? (uint32_t)work_items : 1u;
    }
    return n < 1u ? 1u : n;
}

// ---------------------------------------------------------------------------
// Bounded CPU Scratch Cache (<= 32 MiB Total, __attribute__((destructor)))
// ---------------------------------------------------------------------------

typedef struct vision_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} vision_scratch_slot;

static pthread_mutex_t g_vision_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static vision_scratch_slot g_vision_scratch[VISION_CPU_SCRATCH_SLOTS];
static size_t g_vision_scratch_total_cap = 0u;

static void *vision_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= VISION_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_vision_scratch_lock);
        for (uint32_t i = 0u; i < VISION_CPU_SCRATCH_SLOTS; i++) {
            if (!g_vision_scratch[i].in_use &&
                g_vision_scratch[i].cap >= bytes) {
                g_vision_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_vision_scratch[i].ptr;
                pthread_mutex_unlock(&g_vision_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < VISION_CPU_SCRATCH_SLOTS; i++) {
            if (!g_vision_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_vision_scratch[i].cap;
                if (g_vision_scratch_total_cap - cur_cap + new_cap <=
                    VISION_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_vision_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_vision_scratch_lock);
                        return NULL;
                    }
                    g_vision_scratch_total_cap =
                        g_vision_scratch_total_cap - cur_cap + new_cap;
                    g_vision_scratch[i].ptr = np;
                    g_vision_scratch[i].cap = new_cap;
                    g_vision_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_vision_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_vision_scratch_lock);
    }
    return malloc(bytes);
}

static void vision_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_vision_scratch_lock);
        g_vision_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_vision_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_vision_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_vision_scratch_lock);
    for (uint32_t i = 0u; i < VISION_CPU_SCRATCH_SLOTS; i++) {
        free(g_vision_scratch[i].ptr);
        g_vision_scratch[i].ptr = NULL;
        g_vision_scratch[i].cap = 0u;
        g_vision_scratch[i].in_use = 0;
    }
    g_vision_scratch_total_cap = 0u;
    pthread_mutex_unlock(&g_vision_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Overlap, Finiteness, & Descriptor Validators
// ---------------------------------------------------------------------------

static inline int mul_ovf_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int ranges_overlap(const void *a, size_t ab, const void *b,
                                 size_t bb)
{
    if (a == NULL || b == NULL || ab == 0u || bb == 0u) return 0;
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    if (ua < ub) return (ub - ua) < ab;
    return (ua - ub) < bb;
}

typedef struct ptr_range {
    const void *p;
    size_t n;
} ptr_range;

static int check_all_overlaps(const ptr_range *outs, size_t n_outs,
                              const ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].p == NULL || outs[i].n == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ranges_overlap(outs[i].p, outs[i].n, outs[j].p, outs[j].n)) {
                return 1;
            }
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ranges_overlap(outs[i].p, outs[i].n, ins[j].p, ins[j].n)) {
                return 1;
            }
        }
    }
    return 0;
}

static inline int neon_any_nonfinite(float32x4_t v)
{
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    uint32x4_t eq = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), exp_m), exp_m);
    return vmaxvq_u32(eq) != 0u;
}

static int check_f32_finite_array(const float *p, size_t n)
{
    size_t i = 0u;
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    for (; i + 16u <= n; i += 16u) {
        uint32x4_t e0 =
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(p + i)), exp_m),
                      exp_m);
        uint32x4_t e1 = vceqq_u32(
            vandq_u32(vreinterpretq_u32_f32(vld1q_f32(p + i + 4u)), exp_m),
            exp_m);
        uint32x4_t e2 = vceqq_u32(
            vandq_u32(vreinterpretq_u32_f32(vld1q_f32(p + i + 8u)), exp_m),
            exp_m);
        uint32x4_t e3 = vceqq_u32(
            vandq_u32(vreinterpretq_u32_f32(vld1q_f32(p + i + 12u)), exp_m),
            exp_m);
        uint32x4_t any = vorrq_u32(vorrq_u32(e0, e1), vorrq_u32(e2, e3));
        if (vmaxvq_u32(any) != 0u) return 0;
    }
    for (; i + 4u <= n; i += 4u) {
        if (neon_any_nonfinite(vld1q_f32(p + i))) return 0;
    }
    for (; i < n; i++) {
        if (!isfinite(p[i])) return 0;
    }
    return 1;
}

static void pyr_dims(uint32_t w0, uint32_t h0, uint32_t levels, uint32_t *ws,
                     uint32_t *hs)
{
    ws[0] = w0;
    hs[0] = h0;
    for (uint32_t l = 1u; l < levels; l++) {
        ws[l] = (ws[l - 1u] + 1u) >> 1u;
        hs[l] = (hs[l - 1u] + 1u) >> 1u;
    }
}

bm_status bm_vision_params_check(const bm_vision_params *params,
                                 uint32_t allowed_flags)
{
    if (params == NULL) return BM_OK;
    if (params->threads > BM_VISION_MAX_THREADS) return BM_ERR_RANGE;
    if ((params->flags & ~allowed_flags) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_vision_lk_desc_check(const bm_vision_lk_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    const uint32_t allowed = BM_VISION_LK_CENTRAL_DIFF | BM_VISION_LK_FB_CHECK |
                             BM_VISION_LK_AFFINE;
    if ((desc->flags & ~allowed) != 0u) return BM_ERR_ARG;
    if (desc->height == 0u || desc->width == 0u || desc->n_pts == 0u) {
        return BM_ERR_EMPTY;
    }
    if (desc->height < 4u || desc->width < 4u ||
        desc->height > BM_VISION_MAX_IMG_DIM ||
        desc->width > BM_VISION_MAX_IMG_DIM ||
        desc->n_pts > BM_VISION_MAX_LK_POINTS || desc->pyr_levels == 0u ||
        desc->pyr_levels > BM_VISION_MAX_PYR_LEVELS || desc->win_radius == 0u ||
        desc->win_radius > BM_VISION_MAX_LK_WIN_RADIUS ||
        desc->max_iters == 0u || desc->max_iters > BM_VISION_MAX_LK_ITERS) {
        return BM_ERR_RANGE;
    }
    uint32_t ws[BM_VISION_MAX_PYR_LEVELS], hs[BM_VISION_MAX_PYR_LEVELS];
    pyr_dims(desc->width, desc->height, desc->pyr_levels, ws, hs);
    if (ws[desc->pyr_levels - 1u] < 2u || hs[desc->pyr_levels - 1u] < 2u) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->eps) || !isfinite(desc->min_eig_thresh) ||
        !isfinite(desc->fb_max_err)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->eps < 0.0f || desc->min_eig_thresh < 0.0f ||
        !isfinite(desc->eps * desc->eps)) {
        return BM_ERR_RANGE;
    }
    if ((desc->flags & BM_VISION_LK_FB_CHECK) != 0u) {
        if (desc->fb_max_err <= 0.0f ||
            !isfinite(desc->fb_max_err * desc->fb_max_err)) {
            return BM_ERR_RANGE;
        }
    } else if (desc->fb_max_err < 0.0f) {
        return BM_ERR_RANGE;
    }
    size_t hw = 0u, hw_b = 0u, pt_b = 0u;
    if (mul_ovf_sz(desc->height, desc->width, &hw) || hw > VISION_MAX_ELEMS ||
        mul_ovf_sz(hw, sizeof(float), &hw_b) ||
        mul_ovf_sz(desc->n_pts, 2u * sizeof(float), &pt_b)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_vision_flow_tvl1_desc_check(const bm_vision_flow_tvl1_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if ((desc->flags & ~BM_VISION_FLOW_MEDIAN_FILTER) != 0u) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->height == 0u || desc->width == 0u) {
        return BM_ERR_EMPTY;
    }
    if (desc->batch > BM_VISION_MAX_BATCH || desc->height < 4u ||
        desc->width < 4u || desc->height > BM_VISION_MAX_IMG_DIM ||
        desc->width > BM_VISION_MAX_IMG_DIM || desc->n_scales == 0u ||
        desc->n_scales > BM_VISION_MAX_TVL1_SCALES || desc->n_warps == 0u ||
        desc->n_warps > BM_VISION_MAX_TVL1_WARPS || desc->n_iters == 0u ||
        desc->n_iters > BM_VISION_MAX_TVL1_ITERS) {
        return BM_ERR_RANGE;
    }
    uint32_t ws[BM_VISION_MAX_TVL1_SCALES], hs[BM_VISION_MAX_TVL1_SCALES];
    pyr_dims(desc->width, desc->height, desc->n_scales, ws, hs);
    if (ws[desc->n_scales - 1u] < 2u || hs[desc->n_scales - 1u] < 2u) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->tau) || !isfinite(desc->lambda) ||
        !isfinite(desc->theta)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->tau <= 0.0f || desc->tau > 0.25f || desc->lambda <= 0.0f ||
        desc->theta <= 0.0f) {
        return BM_ERR_RANGE;
    }
    const float lt = desc->lambda * desc->theta;
    const float taut = desc->tau / desc->theta;
    if (!isfinite(lt) || lt <= 0.0f || !isfinite(taut) || taut <= 0.0f) {
        return BM_ERR_RANGE;
    }
    size_t hw = 0u, bhw = 0u, bhw_b = 0u;
    if (mul_ovf_sz(desc->height, desc->width, &hw) ||
        mul_ovf_sz(desc->batch, hw, &bhw) || bhw > VISION_MAX_ELEMS ||
        mul_ovf_sz(bhw, sizeof(float), &bhw_b)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_vision_stereo_sgm_desc_check(const bm_vision_stereo_sgm_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    const uint32_t allowed =
        BM_VISION_SGM_NO_SUBPIXEL | BM_VISION_SGM_LR_CHECK;
    if ((desc->flags & ~allowed) != 0u) return BM_ERR_ARG;
    if (desc->census != BM_VISION_CENSUS_5X5 &&
        desc->census != BM_VISION_CENSUS_7X9) {
        return BM_ERR_ARG;
    }
    if (desc->num_paths != 4u && desc->num_paths != 8u) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->height == 0u || desc->width == 0u ||
        desc->num_disparities == 0u) {
        return BM_ERR_EMPTY;
    }
    if (desc->batch > BM_VISION_MAX_BATCH || desc->height < 4u ||
        desc->width < 4u || desc->height > BM_VISION_MAX_IMG_DIM ||
        desc->width > BM_VISION_MAX_IMG_DIM ||
        desc->num_disparities > BM_VISION_MAX_SGM_DISP || desc->p1 < 1u ||
        desc->p2 < desc->p1 || desc->p2 > BM_VISION_MAX_SGM_P2 ||
        desc->lr_max_diff > BM_VISION_MAX_SGM_DISP) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->uniqueness_ratio)) return BM_ERR_NONFINITE;
    if (desc->uniqueness_ratio < 0.0f || desc->uniqueness_ratio > 1.0f) {
        return BM_ERR_RANGE;
    }
    size_t hw = 0u, bhw = 0u, bhw_b = 0u, hwd = 0u, hwd_b = 0u;
    if (mul_ovf_sz(desc->height, desc->width, &hw) ||
        mul_ovf_sz(desc->batch, hw, &bhw) || bhw > VISION_MAX_ELEMS ||
        mul_ovf_sz(bhw, sizeof(float), &bhw_b) ||
        mul_ovf_sz(hw, desc->num_disparities, &hwd) ||
        mul_ovf_sz(hwd, sizeof(uint16_t), &hwd_b)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status ransac_desc_check_common(const bm_vision_ransac_desc *desc,
                                          uint32_t allowed_flags,
                                          uint32_t min_corr)
{
    if (desc == NULL) return BM_ERR_ARG;
    if ((desc->flags & ~allowed_flags) != 0u) return BM_ERR_ARG;
    if (desc->n_corr == 0u || desc->n_hyp == 0u) return BM_ERR_EMPTY;
    if (desc->n_corr < min_corr || desc->n_corr > BM_VISION_MAX_RANSAC_CORR ||
        desc->n_hyp > BM_VISION_MAX_RANSAC_HYP ||
        desc->lm_max_iters > BM_VISION_MAX_LM_ITERS) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->inlier_thresh) || !isfinite(desc->lm_lambda)) {
        return BM_ERR_NONFINITE;
    }
    const float t2 = desc->inlier_thresh * desc->inlier_thresh;
    if (desc->inlier_thresh <= 0.0f || !isfinite(t2) || t2 <= 0.0f ||
        desc->lm_lambda < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_vision_ransac_homography_desc_check(
    const bm_vision_ransac_desc *desc)
{
    return ransac_desc_check_common(desc, 0u, 4u);
}

bm_status bm_vision_ransac_fundamental_desc_check(
    const bm_vision_ransac_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    uint32_t min_c = (desc->flags & BM_VISION_RANSAC_F_7PT) != 0u ? 7u : 8u;
    return ransac_desc_check_common(desc, BM_VISION_RANSAC_F_7PT, min_c);
}

// ---------------------------------------------------------------------------
// Shared Image Primitives: Clamp, Bilinear, 5-Tap Gaussian Pyramid, Median3x3
// ---------------------------------------------------------------------------

static inline uint32_t clamp_i32_u32(int32_t v, uint32_t hi_excl)
{
    if (v <= 0) return 0u;
    uint32_t uv = (uint32_t)v;
    return uv < hi_excl ? uv : (hi_excl - 1u);
}

static inline float bilinear_clamp_f32(const float *img, uint32_t w, uint32_t h,
                                       float x, float y)
{
    const float cx = fminf(fmaxf(x, 0.0f), (float)(w - 1u));
    const float cy = fminf(fmaxf(y, 0.0f), (float)(h - 1u));
    const float fx = floorf(cx);
    const float fy = floorf(cy);
    const uint32_t x0 = (uint32_t)fx;
    const uint32_t y0 = (uint32_t)fy;
    const uint32_t x1 = (x0 + 1u < w) ? (x0 + 1u) : x0;
    const uint32_t y1 = (y0 + 1u < h) ? (y0 + 1u) : y0;
    const float wx = cx - fx;
    const float wy = cy - fy;
    const float *r0 = img + (size_t)y0 * w;
    const float *r1 = img + (size_t)y1 * w;
    const float top = fmaf(wx, r0[x1] - r0[x0], r0[x0]);
    const float bot = fmaf(wx, r1[x1] - r1[x0], r1[x0]);
    return fmaf(wy, bot - top, top);
}

typedef struct pyr_h_ctx {
    const float *src;
    float *tmp;
    uint32_t w_src, h_src, w_dst, parts;
} pyr_h_ctx;

static void pyr_h_worker(void *vctx, uint32_t tid)
{
    const pyr_h_ctx *c = (const pyr_h_ctx *)vctx;
    const uint32_t y0 = (uint32_t)(((uint64_t)c->h_src * tid) / c->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)c->h_src * (tid + 1u)) / c->parts);
    const uint32_t ws = c->w_src, wd = c->w_dst;
    const float32x4_t vw0 = vdupq_n_f32(0.0625f);
    const float32x4_t vw1 = vdupq_n_f32(0.25f);
    const float32x4_t vw2 = vdupq_n_f32(0.375f);
    for (uint32_t y = y0; y < y1; y++) {
        const float *sr = c->src + (size_t)y * ws;
        float *tr = c->tmp + (size_t)y * wd;
        uint32_t xd = 0u;
        // Left border xd = 0
        if (wd > 0u) {
            float a = sr[0];
            float b = sr[0];
            float m = sr[0];
            float d = sr[1u < ws ? 1u : ws - 1u];
            float e = sr[2u < ws ? 2u : ws - 1u];
            tr[0] = 0.0625f * a + 0.25f * b + 0.375f * m + 0.25f * d +
                    0.0625f * e;
            xd = 1u;
        }
        // Interior NEON 4-wide: 2*xd - 2 >= 0 and 2*(xd+3) + 2 < ws => 2*xd + 8 < ws
        for (; xd + 4u <= wd && 2u * (xd + 3u) + 2u < ws; xd += 4u) {
            const float *p = sr + (2u * xd - 2u);
            float32x4x2_t q0 = vld2q_f32(p);      // [p0,p2,p4,p6], [p1,p3,p5,p7]
            float32x4x2_t q1 = vld2q_f32(p + 2u); // [p2,p4,p6,p8], [p3,p5,p7,p9]
            float32x4x2_t q2 = vld2q_f32(p + 4u); // [p4,p6,p8,p10], ...
            float32x4_t acc = vmulq_f32(vw0, q0.val[0]);
            acc = vfmaq_f32(acc, vw1, q0.val[1]);
            acc = vfmaq_f32(acc, vw2, q1.val[0]);
            acc = vfmaq_f32(acc, vw1, q1.val[1]);
            acc = vfmaq_f32(acc, vw0, q2.val[0]);
            vst1q_f32(tr + xd, acc);
        }
        for (; xd < wd; xd++) {
            int32_t xs = (int32_t)(2u * xd);
            float a = sr[clamp_i32_u32(xs - 2, ws)];
            float b = sr[clamp_i32_u32(xs - 1, ws)];
            float m = sr[clamp_i32_u32(xs, ws)];
            float d = sr[clamp_i32_u32(xs + 1, ws)];
            float e = sr[clamp_i32_u32(xs + 2, ws)];
            tr[xd] = 0.0625f * a + 0.25f * b + 0.375f * m + 0.25f * d +
                     0.0625f * e;
        }
    }
}

typedef struct pyr_v_ctx {
    const float *tmp;
    float *dst;
    uint32_t h_src, w_dst, h_dst, parts;
} pyr_v_ctx;

static void pyr_v_worker(void *vctx, uint32_t tid)
{
    const pyr_v_ctx *c = (const pyr_v_ctx *)vctx;
    const uint32_t y0 = (uint32_t)(((uint64_t)c->h_dst * tid) / c->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)c->h_dst * (tid + 1u)) / c->parts);
    const uint32_t wd = c->w_dst, hs = c->h_src;
    const float32x4_t vw0 = vdupq_n_f32(0.0625f);
    const float32x4_t vw1 = vdupq_n_f32(0.25f);
    const float32x4_t vw2 = vdupq_n_f32(0.375f);
    for (uint32_t yd = y0; yd < y1; yd++) {
        int32_t ys = (int32_t)(2u * yd);
        const float *r0 = c->tmp + (size_t)clamp_i32_u32(ys - 2, hs) * wd;
        const float *r1 = c->tmp + (size_t)clamp_i32_u32(ys - 1, hs) * wd;
        const float *r2 = c->tmp + (size_t)clamp_i32_u32(ys, hs) * wd;
        const float *r3 = c->tmp + (size_t)clamp_i32_u32(ys + 1, hs) * wd;
        const float *r4 = c->tmp + (size_t)clamp_i32_u32(ys + 2, hs) * wd;
        float *dr = c->dst + (size_t)yd * wd;
        uint32_t x = 0u;
        for (; x + 4u <= wd; x += 4u) {
            float32x4_t acc = vmulq_f32(vw0, vld1q_f32(r0 + x));
            acc = vfmaq_f32(acc, vw1, vld1q_f32(r1 + x));
            acc = vfmaq_f32(acc, vw2, vld1q_f32(r2 + x));
            acc = vfmaq_f32(acc, vw1, vld1q_f32(r3 + x));
            acc = vfmaq_f32(acc, vw0, vld1q_f32(r4 + x));
            vst1q_f32(dr + x, acc);
        }
        for (; x < wd; x++) {
            dr[x] = 0.0625f * r0[x] + 0.25f * r1[x] + 0.375f * r2[x] +
                    0.25f * r3[x] + 0.0625f * r4[x];
        }
    }
}

static void pyr_down_5tap(const float *src, uint32_t w_src, uint32_t h_src,
                          float *tmp, float *dst, uint32_t threads)
{
    const uint32_t w_dst = (w_src + 1u) >> 1u;
    const uint32_t h_dst = (h_src + 1u) >> 1u;
    uint32_t ph = resolve_threads(threads, h_src, 16u);
    pyr_h_ctx hc = {src, tmp, w_src, h_src, w_dst, ph};
    if (ph <= 1u) {
        pyr_h_worker(&hc, 0u);
    } else {
        bm_sme_pool_run(pyr_h_worker, &hc, ph);
    }
    uint32_t pv = resolve_threads(threads, h_dst, 16u);
    pyr_v_ctx vc = {tmp, dst, h_src, w_dst, h_dst, pv};
    if (pv <= 1u) {
        pyr_v_worker(&vc, 0u);
    } else {
        bm_sme_pool_run(pyr_v_worker, &vc, pv);
    }
}

static size_t pyr_extra_floats(uint32_t w0, uint32_t h0, uint32_t levels)
{
    uint32_t ws[BM_VISION_MAX_PYR_LEVELS], hs[BM_VISION_MAX_PYR_LEVELS];
    pyr_dims(w0, h0, levels, ws, hs);
    size_t tot = 0u;
    for (uint32_t l = 1u; l < levels; l++) {
        tot += (size_t)ws[l] * hs[l];
    }
    return tot;
}

static void build_pyramid_into(const float *img, uint32_t w0, uint32_t h0,
                               uint32_t levels, float *pool, float *tmp,
                               const float *ptrs_out[BM_VISION_MAX_PYR_LEVELS],
                               uint32_t threads)
{
    uint32_t ws[BM_VISION_MAX_PYR_LEVELS], hs[BM_VISION_MAX_PYR_LEVELS];
    pyr_dims(w0, h0, levels, ws, hs);
    ptrs_out[0] = img;
    size_t off = 0u;
    for (uint32_t l = 1u; l < levels; l++) {
        float *dst = pool + off;
        pyr_down_5tap(ptrs_out[l - 1u], ws[l - 1u], hs[l - 1u], tmp, dst,
                      threads);
        ptrs_out[l] = dst;
        off += (size_t)ws[l] * hs[l];
    }
}

static inline float median9_f32(float a[9])
{
#define VSWAP(i, j)                                                            \
    do {                                                                       \
        float lo = fminf(a[i], a[j]);                                          \
        float hi = fmaxf(a[i], a[j]);                                          \
        a[i] = lo;                                                             \
        a[j] = hi;                                                             \
    } while (0)
    VSWAP(0, 1); VSWAP(1, 2); VSWAP(0, 1);
    VSWAP(3, 4); VSWAP(4, 5); VSWAP(3, 4);
    VSWAP(6, 7); VSWAP(7, 8); VSWAP(6, 7);
    VSWAP(0, 3); VSWAP(3, 6);
    VSWAP(5, 8); VSWAP(2, 5);
    VSWAP(1, 4); VSWAP(4, 7); VSWAP(1, 4);
    VSWAP(2, 4); VSWAP(4, 6); VSWAP(2, 4);
#undef VSWAP
    return a[4];
}

// ---------------------------------------------------------------------------
// Pillar 1: Multi-Scale Pyramidal Lucas-Kanade Sparse Feature Tracking
// ---------------------------------------------------------------------------

static int solve_spd_6x6(const float H[21], const float b[6], float x[6])
{
    double L[6][6];
    memset(L, 0, sizeof L);
    int idx = 0;
    for (int i = 0; i < 6; i++) {
        for (int j = i; j < 6; j++) {
            L[j][i] = (double)H[idx++];
        }
    }
    for (int j = 0; j < 6; j++) {
        double s = L[j][j];
        for (int k = 0; k < j; k++) s -= L[j][k] * L[j][k];
        if (!(s > 1e-12) || !isfinite(s)) return 0;
        double d = sqrt(s);
        L[j][j] = d;
        for (int i = j + 1; i < 6; i++) {
            double t = L[i][j];
            for (int k = 0; k < j; k++) t -= L[i][k] * L[j][k];
            L[i][j] = t / d;
        }
    }
    double y[6];
    for (int i = 0; i < 6; i++) {
        double s = (double)b[i];
        for (int k = 0; k < i; k++) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = 5; i >= 0; i--) {
        double s = y[i];
        for (int k = i + 1; k < 6; k++) s -= L[k][i] * (double)x[k];
        double xi = s / L[i][i];
        if (!isfinite(xi)) return 0;
        x[i] = (float)xi;
    }
    return 1;
}

static void lk_sample_patch_trans(const float *img, uint32_t w, uint32_t h,
                                  float cx, float cy, int32_t half_r,
                                  float *out)
{
    const uint32_t side = (uint32_t)(2 * half_r + 1);
    const float fx = floorf(cx);
    const float fy = floorf(cy);
    const int32_t ix = (int32_t)fx;
    const int32_t iy = (int32_t)fy;
    const float wx = cx - fx;
    const float wy = cy - fy;
    const float w00 = (1.0f - wx) * (1.0f - wy);
    const float w10 = wx * (1.0f - wy);
    const float w01 = (1.0f - wx) * wy;
    const float w11 = wx * wy;
    if (ix - half_r >= 0 && ix + half_r + 1 < (int32_t)w && iy - half_r >= 0 &&
        iy + half_r + 1 < (int32_t)h) {
        const float32x4_t vw00 = vdupq_n_f32(w00);
        const float32x4_t vw10 = vdupq_n_f32(w10);
        const float32x4_t vw01 = vdupq_n_f32(w01);
        const float32x4_t vw11 = vdupq_n_f32(w11);
        for (uint32_t r = 0u; r < side; r++) {
            const float *r0 = img + (size_t)(iy - half_r + (int32_t)r) * w +
                              (size_t)(ix - half_r);
            const float *r1 = r0 + w;
            float *dst = out + (size_t)r * side;
            uint32_t c = 0u;
            for (; c + 4u <= side; c += 4u) {
                float32x4_t v = vmulq_f32(vw00, vld1q_f32(r0 + c));
                v = vfmaq_f32(v, vw10, vld1q_f32(r0 + c + 1u));
                v = vfmaq_f32(v, vw01, vld1q_f32(r1 + c));
                v = vfmaq_f32(v, vw11, vld1q_f32(r1 + c + 1u));
                vst1q_f32(dst + c, v);
            }
            for (; c < side; c++) {
                dst[c] = w00 * r0[c] + w10 * r0[c + 1u] + w01 * r1[c] +
                         w11 * r1[c + 1u];
            }
        }
    } else {
        for (uint32_t r = 0u; r < side; r++) {
            const float py = cy + (float)((int32_t)r - half_r);
            float *dst = out + (size_t)r * side;
            for (uint32_t c = 0u; c < side; c++) {
                const float px = cx + (float)((int32_t)c - half_r);
                dst[c] = bilinear_clamp_f32(img, w, h, px, py);
            }
        }
    }
}

static int lk_track_one_dir(const bm_vision_lk_desc *desc,
                            const float *const pyr0[BM_VISION_MAX_PYR_LEVELS],
                            const float *const pyr1[BM_VISION_MAX_PYR_LEVELS],
                            const uint32_t ws[BM_VISION_MAX_PYR_LEVELS],
                            const uint32_t hs[BM_VISION_MAX_PYR_LEVELS],
                            float x0, float y0, float init_x, float init_y,
                            float *x1_out, float *y1_out, float *err_out)
{
    const uint32_t w0 = ws[0], h0 = hs[0];
    if (x0 < 0.0f || x0 > (float)(w0 - 1u) || y0 < 0.0f ||
        y0 > (float)(h0 - 1u) || init_x < 0.0f || init_x > (float)(w0 - 1u) ||
        init_y < 0.0f || init_y > (float)(h0 - 1u)) {
        *x1_out = init_x;
        *y1_out = init_y;
        if (err_out) *err_out = 0.0f;
        return 0;
    }

    const int32_t rad = (int32_t)desc->win_radius;
    const uint32_t win = 2u * desc->win_radius + 1u;
    const uint32_t pside = win + 2u;
    const uint32_t npix = win * win;
    const float inv_npix = 1.0f / (float)npix;
    const float eps2 = desc->eps * desc->eps;
    const int use_central = (desc->flags & BM_VISION_LK_CENTRAL_DIFF) != 0u;
    const int use_affine = (desc->flags & BM_VISION_LK_AFFINE) != 0u;

    // Max win = 31 -> pside = 33 -> 1089 floats; npix = 961 floats.
    float P[33 * 33];
    float T[31 * 31];
    float GX[31 * 31];
    float GY[31 * 31];
    float W[31 * 31];

    const uint32_t top_l = desc->pyr_levels - 1u;
    const float top_scale = 1.0f / (float)(1u << top_l);
    float vx = (init_x - x0) * top_scale;
    float vy = (init_y - y0) * top_scale;
    float a00 = 1.0f, a01 = 0.0f, a10 = 0.0f, a11 = 1.0f;

    int ok = 1;
    for (int l = (int)top_l; l >= 0; l--) {
        const uint32_t wl = ws[l], hl = hs[l];
        const float scale = 1.0f / (float)(1u << (uint32_t)l);
        const float px = x0 * scale;
        const float py = y0 * scale;
        if (l < (int)top_l) {
            vx *= 2.0f;
            vy *= 2.0f;
        }
        if (px < 0.0f || px > (float)(wl - 1u) || py < 0.0f ||
            py > (float)(hl - 1u) || px + vx < 0.0f ||
            px + vx > (float)(wl - 1u) || py + vy < 0.0f ||
            py + vy > (float)(hl - 1u)) {
            ok = 0;
            break;
        }

        lk_sample_patch_trans(pyr0[l], wl, hl, px, py, rad + 1, P);

        float gxx = 0.0f, gxy = 0.0f, gyy = 0.0f;
        float H6[21];
        if (use_affine) memset(H6, 0, sizeof H6);

        for (uint32_t r = 0u; r < win; r++) {
            const float *p0 = P + (size_t)r * pside;
            const float *p1 = p0 + pside;
            const float *p2 = p1 + pside;
            float *tr = T + (size_t)r * win;
            float *gxr = GX + (size_t)r * win;
            float *gyr = GY + (size_t)r * win;
            const float dy = (float)((int32_t)r - rad);
            for (uint32_t c = 0u; c < win; c++) {
                tr[c] = p1[c + 1u];
                float gx, gy;
                if (use_central) {
                    gx = 0.5f * (p1[c + 2u] - p1[c]);
                    gy = 0.5f * (p2[c + 1u] - p0[c + 1u]);
                } else {
                    gx = (3.0f * (p0[c + 2u] - p0[c]) +
                          10.0f * (p1[c + 2u] - p1[c]) +
                          3.0f * (p2[c + 2u] - p2[c])) *
                         0.03125f;
                    gy = (3.0f * (p2[c] - p0[c]) +
                          10.0f * (p2[c + 1u] - p0[c + 1u]) +
                          3.0f * (p2[c + 2u] - p0[c + 2u])) *
                         0.03125f;
                }
                gxr[c] = gx;
                gyr[c] = gy;
                gxx = fmaf(gx, gx, gxx);
                gxy = fmaf(gx, gy, gxy);
                gyy = fmaf(gy, gy, gyy);
                if (use_affine) {
                    const float inv_rad = 1.0f / (float)desc->win_radius;
                    const float dxn = (float)((int32_t)c - rad) * inv_rad;
                    const float dyn = dy * inv_rad;
                    const float J[6] = {dxn * gx, dyn * gx, dxn * gy,
                                        dyn * gy, gx,       gy};
                    int k = 0;
                    for (int a = 0; a < 6; a++) {
                        for (int b = a; b < 6; b++) {
                            H6[k] = fmaf(J[a], J[b], H6[k]);
                            k++;
                        }
                    }
                }
            }
        }

        const float tr_g = gxx + gyy;
        const float det = gxx * gyy - gxy * gxy;
        const float dg = gxx - gyy;
        const float disc = sqrtf(fmaxf(0.0f, dg * dg + 4.0f * gxy * gxy));
        const float min_eig = 0.5f * (tr_g - disc) * inv_npix;
        if (!isfinite(det) || det <= 1e-12f || min_eig < desc->min_eig_thresh) {
            ok = 0;
            break;
        }
        const float inv_det = 1.0f / det;

        for (uint32_t it = 0u; it < desc->max_iters; it++) {
            if (!use_affine) {
                lk_sample_patch_trans(pyr1[l], wl, hl, px + vx, py + vy, rad,
                                      W);
                float32x4_t vbx = vdupq_n_f32(0.0f);
                float32x4_t vby = vdupq_n_f32(0.0f);
                uint32_t k = 0u;
                for (; k + 4u <= npix; k += 4u) {
                    float32x4_t diff =
                        vsubq_f32(vld1q_f32(T + k), vld1q_f32(W + k));
                    vbx = vfmaq_f32(vbx, vld1q_f32(GX + k), diff);
                    vby = vfmaq_f32(vby, vld1q_f32(GY + k), diff);
                }
                float bx = vaddvq_f32(vbx);
                float by = vaddvq_f32(vby);
                for (; k < npix; k++) {
                    float diff = T[k] - W[k];
                    bx = fmaf(GX[k], diff, bx);
                    by = fmaf(GY[k], diff, by);
                }
                const float dvx = (gyy * bx - gxy * by) * inv_det;
                const float dvy = (-gxy * bx + gxx * by) * inv_det;
                if (!isfinite(dvx) || !isfinite(dvy)) {
                    ok = 0;
                    break;
                }
                vx += dvx;
                vy += dvy;
                if (px + vx < 0.0f || px + vx > (float)(wl - 1u) ||
                    py + vy < 0.0f || py + vy > (float)(hl - 1u)) {
                    ok = 0;
                    break;
                }
                if (dvx * dvx + dvy * dvy <= eps2) break;
            } else {
                float b6[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                const float inv_rad = 1.0f / (float)desc->win_radius;
                for (uint32_t r = 0u; r < win; r++) {
                    const float dy = (float)((int32_t)r - rad);
                    const float dyn = dy * inv_rad;
                    const float *tr_p = T + (size_t)r * win;
                    const float *gxr = GX + (size_t)r * win;
                    const float *gyr = GY + (size_t)r * win;
                    for (uint32_t c = 0u; c < win; c++) {
                        const float dx = (float)((int32_t)c - rad);
                        const float dxn = dx * inv_rad;
                        const float wx = px + a00 * dx + a01 * dy + vx;
                        const float wy = py + a10 * dx + a11 * dy + vy;
                        const float wv =
                            bilinear_clamp_f32(pyr1[l], wl, hl, wx, wy);
                        const float diff = tr_p[c] - wv;
                        const float gx = gxr[c], gy = gyr[c];
                        b6[0] = fmaf(dxn * gx, diff, b6[0]);
                        b6[1] = fmaf(dyn * gx, diff, b6[1]);
                        b6[2] = fmaf(dxn * gy, diff, b6[2]);
                        b6[3] = fmaf(dyn * gy, diff, b6[3]);
                        b6[4] = fmaf(gx, diff, b6[4]);
                        b6[5] = fmaf(gy, diff, b6[5]);
                    }
                }
                float dp[6];
                if (!solve_spd_6x6(H6, b6, dp)) {
                    ok = 0;
                    break;
                }
                dp[0] *= inv_rad;
                dp[1] *= inv_rad;
                dp[2] *= inv_rad;
                dp[3] *= inv_rad;
                const float d_det =
                    (1.0f - dp[0]) * (1.0f - dp[3]) - dp[1] * dp[2];
                if (!isfinite(d_det) || fabsf(d_det) <= 1e-12f) {
                    ok = 0;
                    break;
                }
                const float inv_d = 1.0f / d_det;
                const float i00 = (1.0f - dp[3]) * inv_d;
                const float i01 = dp[1] * inv_d;
                const float i10 = dp[2] * inv_d;
                const float i11 = (1.0f - dp[0]) * inv_d;
                const float itx = i00 * dp[4] + i01 * dp[5];
                const float ity = i10 * dp[4] + i11 * dp[5];
                const float na00 = a00 * i00 + a01 * i10;
                const float na01 = a00 * i01 + a01 * i11;
                const float na10 = a10 * i00 + a11 * i10;
                const float na11 = a10 * i01 + a11 * i11;
                const float nvx = vx + a00 * itx + a01 * ity;
                const float nvy = vy + a10 * itx + a11 * ity;
                if (!isfinite(na00) || !isfinite(na01) || !isfinite(na10) ||
                    !isfinite(na11) || !isfinite(nvx) || !isfinite(nvy)) {
                    ok = 0;
                    break;
                }
                a00 = na00;
                a01 = na01;
                a10 = na10;
                a11 = na11;
                vx = nvx;
                vy = nvy;
                if (px + vx < 0.0f || px + vx > (float)(wl - 1u) ||
                    py + vy < 0.0f || py + vy > (float)(hl - 1u)) {
                    ok = 0;
                    break;
                }
                const float r2 = (float)(rad * rad);
                const float step2 = dp[4] * dp[4] + dp[5] * dp[5] +
                                    (dp[0] * dp[0] + dp[1] * dp[1] +
                                     dp[2] * dp[2] + dp[3] * dp[3]) *
                                        r2;
                if (step2 <= eps2) break;
            }
        }
        if (!ok) break;
    }

    if (!ok) {
        *x1_out = init_x;
        *y1_out = init_y;
        if (err_out) *err_out = 0.0f;
        return 0;
    }

    const float fx1 = x0 + vx;
    const float fy1 = y0 + vy;
    *x1_out = fx1;
    *y1_out = fy1;
    if (err_out != NULL) {
        float sum_abs = 0.0f;
        if (!use_affine) {
            lk_sample_patch_trans(pyr1[0], w0, h0, fx1, fy1, rad, W);
            for (uint32_t k = 0u; k < npix; k++) {
                sum_abs += fabsf(T[k] - W[k]);
            }
        } else {
            for (uint32_t r = 0u; r < win; r++) {
                const float dy = (float)((int32_t)r - rad);
                const float *tr_p = T + (size_t)r * win;
                for (uint32_t c = 0u; c < win; c++) {
                    const float dx = (float)((int32_t)c - rad);
                    const float wx = fx1 + a00 * dx + a01 * dy;
                    const float wy = fy1 + a10 * dx + a11 * dy;
                    sum_abs += fabsf(
                        tr_p[c] - bilinear_clamp_f32(pyr1[0], w0, h0, wx, wy));
                }
            }
        }
        *err_out = sum_abs * inv_npix;
    }
    return 1;
}

typedef struct lk_job_ctx {
    const bm_vision_lk_desc *desc;
    const float *const *pyr0;
    const float *const *pyr1;
    uint32_t ws[BM_VISION_MAX_PYR_LEVELS];
    uint32_t hs[BM_VISION_MAX_PYR_LEVELS];
    const float *pts0;
    const float *pts1_init;
    float *pts1_out;
    uint32_t *status_out;
    float *err_out;
    uint32_t p_start;
    uint32_t p_end;
    uint32_t parts;
    uint32_t part_tracked[BM_VISION_MAX_THREADS];
    double part_err_sum[BM_VISION_MAX_THREADS];
} lk_job_ctx;

static void lk_worker(void *vctx, uint32_t tid)
{
    lk_job_ctx *c = (lk_job_ctx *)vctx;
    const uint32_t total = c->p_end - c->p_start;
    const uint32_t i0 =
        c->p_start + (uint32_t)(((uint64_t)total * tid) / c->parts);
    const uint32_t i1 =
        c->p_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / c->parts);
    const int do_fb = (c->desc->flags & BM_VISION_LK_FB_CHECK) != 0u;
    const float fb2 = c->desc->fb_max_err * c->desc->fb_max_err;
    uint32_t n_tr = 0u;
    double e_sum = 0.0;
    for (uint32_t i = i0; i < i1; i++) {
        const float x0 = c->pts0[(size_t)2u * i];
        const float y0 = c->pts0[(size_t)2u * i + 1u];
        const float ix = c->pts1_init ? c->pts1_init[(size_t)2u * i] : x0;
        const float iy = c->pts1_init ? c->pts1_init[(size_t)2u * i + 1u] : y0;
        float x1 = ix, y1 = iy, err = 0.0f;
        int ok = lk_track_one_dir(c->desc, c->pyr0, c->pyr1, c->ws, c->hs, x0,
                                  y0, ix, iy, &x1, &y1, &err);
        if (ok && do_fb) {
            float bx = x1, by = y1;
            int bok = lk_track_one_dir(c->desc, c->pyr1, c->pyr0, c->ws, c->hs,
                                       x1, y1, x1, y1, &bx, &by, NULL);
            const float dx = bx - x0, dy = by - y0;
            if (!bok || !isfinite(dx) || !isfinite(dy) ||
                dx * dx + dy * dy > fb2) {
                ok = 0;
                x1 = ix;
                y1 = iy;
                err = 0.0f;
            }
        }
        c->pts1_out[(size_t)2u * i] = x1;
        c->pts1_out[(size_t)2u * i + 1u] = y1;
        c->status_out[i] = ok ? 1u : 0u;
        if (c->err_out != NULL) c->err_out[i] = err;
        if (ok) {
            n_tr++;
            e_sum += (double)err;
        }
    }
    c->part_tracked[tid] = n_tr;
    c->part_err_sum[tid] = e_sum;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_vision_lk_track_pyr_range_f32(
    const bm_vision_lk_desc *desc,
    const float *const pyr0[BM_VISION_MAX_PYR_LEVELS],
    const float *const pyr1[BM_VISION_MAX_PYR_LEVELS], const float *pts0,
    const float *pts1_init, uint32_t p_start, uint32_t p_end, float *pts1_out,
    uint32_t *status_out, float *err_out, uint32_t *tracked_out,
    double *err_sum_out, uint32_t threads)
{
    if (p_end <= p_start) {
        if (tracked_out) *tracked_out = 0u;
        if (err_sum_out) *err_sum_out = 0.0;
        return BM_OK;
    }
    const uint32_t count = p_end - p_start;
    if (!check_f32_finite_array(pts0 + (size_t)2u * p_start,
                                (size_t)2u * count)) {
        return BM_ERR_NONFINITE;
    }
    if (pts1_init != NULL &&
        !check_f32_finite_array(pts1_init + (size_t)2u * p_start,
                                (size_t)2u * count)) {
        return BM_ERR_NONFINITE;
    }
    lk_job_ctx job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.pyr0 = pyr0;
    job.pyr1 = pyr1;
    pyr_dims(desc->width, desc->height, desc->pyr_levels, job.ws, job.hs);
    job.pts0 = pts0;
    job.pts1_init = pts1_init;
    job.pts1_out = pts1_out;
    job.status_out = status_out;
    job.err_out = err_out;
    job.p_start = p_start;
    job.p_end = p_end;
    job.parts = resolve_threads(threads, count, 16u);
    if (job.parts <= 1u) {
        lk_worker(&job, 0u);
    } else {
        bm_sme_pool_run(lk_worker, &job, job.parts);
    }
    uint32_t tot_tr = 0u;
    double tot_e = 0.0;
    for (uint32_t t = 0u; t < job.parts; t++) {
        tot_tr += job.part_tracked[t];
        tot_e += job.part_err_sum[t];
    }
    if (tracked_out) *tracked_out = tot_tr;
    if (err_sum_out) *err_sum_out = tot_e;
    return BM_OK;
}

bm_status bm_cpu_vision_lk_track_f32(
    const bm_vision_lk_desc *desc, const float *img0, const float *img1,
    const float *pts0, const float *pts1_init, float *pts1_out,
    uint32_t *status_out, float *err_out, const bm_vision_params *params,
    bm_vision_lk_info *info)
{
    bm_status st = bm_vision_lk_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_vision_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (img0 == NULL || img1 == NULL || pts0 == NULL || pts1_out == NULL ||
        status_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t img_n = (size_t)desc->height * desc->width;
    const size_t img_b = img_n * sizeof(float);
    const size_t pts_b = (size_t)desc->n_pts * 2u * sizeof(float);
    const size_t st_b = (size_t)desc->n_pts * sizeof(uint32_t);
    const size_t er_b = (size_t)desc->n_pts * sizeof(float);
    ptr_range outs[3] = {{pts1_out, pts_b},
                         {status_out, st_b},
                         {err_out, err_out ? er_b : 0u}};
    ptr_range ins[4] = {{img0, img_b},
                        {img1, img_b},
                        {pts0, pts_b},
                        {pts1_init, pts1_init ? pts_b : 0u}};
    if (check_all_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

    if (!check_f32_finite_array(img0, img_n) ||
        !check_f32_finite_array(img1, img_n) ||
        !check_f32_finite_array(pts0, (size_t)desc->n_pts * 2u) ||
        (pts1_init != NULL &&
         !check_f32_finite_array(pts1_init, (size_t)desc->n_pts * 2u))) {
        return BM_ERR_NONFINITE;
    }

    const uint32_t threads = params ? params->threads : 0u;
    const size_t extra =
        pyr_extra_floats(desc->width, desc->height, desc->pyr_levels);
    const size_t tmp_n =
        (desc->pyr_levels > 1u)
            ? ((size_t)desc->height * ((desc->width + 1u) >> 1u))
            : 0u;
    const size_t need_bytes = (2u * extra + tmp_n) * sizeof(float);

    int slot = -1;
    float *scratch = NULL;
    if (need_bytes > 0u) {
        scratch = (float *)vision_scratch_borrow(need_bytes, &slot);
        if (scratch == NULL) return BM_ERR_MEMORY;
    }

    const float *pyr0[BM_VISION_MAX_PYR_LEVELS];
    const float *pyr1[BM_VISION_MAX_PYR_LEVELS];
    float *tmp = scratch ? (scratch + 2u * extra) : NULL;
    build_pyramid_into(img0, desc->width, desc->height, desc->pyr_levels,
                       scratch, tmp, pyr0, threads);
    build_pyramid_into(img1, desc->width, desc->height, desc->pyr_levels,
                       scratch ? (scratch + extra) : NULL, tmp, pyr1, threads);

    uint32_t tracked = 0u;
    double err_sum = 0.0;
    st = bm_cpu_vision_lk_track_pyr_range_f32(
        desc, pyr0, pyr1, pts0, pts1_init, 0u, desc->n_pts, pts1_out,
        status_out, err_out, &tracked, &err_sum, threads);
    if (scratch != NULL) vision_scratch_release(slot, scratch);
    if (st == BM_OK && info != NULL) {
        info->n_tracked = tracked;
        info->mean_err = tracked > 0u ? (err_sum / (double)tracked) : 0.0;
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 2: Coarse-to-Fine Dense Zach-Pock-Bischof TV-L1 Optical Flow
// ---------------------------------------------------------------------------

typedef struct tvl1_grad_ctx {
    const float *img;
    float *gx;
    float *gy;
    uint32_t w, h, parts;
} tvl1_grad_ctx;

static void tvl1_grad_worker(void *vctx, uint32_t tid)
{
    const tvl1_grad_ctx *c = (const tvl1_grad_ctx *)vctx;
    const uint32_t y0 = (uint32_t)(((uint64_t)c->h * tid) / c->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)c->h * (tid + 1u)) / c->parts);
    const uint32_t w = c->w, h = c->h;
    const float32x4_t vhalf = vdupq_n_f32(0.5f);
    for (uint32_t y = y0; y < y1; y++) {
        const float *rm = c->img + (size_t)(y > 0u ? y - 1u : 0u) * w;
        const float *rc = c->img + (size_t)y * w;
        const float *rp = c->img + (size_t)(y + 1u < h ? y + 1u : h - 1u) * w;
        float *gxr = c->gx + (size_t)y * w;
        float *gyr = c->gy + (size_t)y * w;
        gxr[0] = 0.5f * (rc[1u < w ? 1u : 0u] - rc[0]);
        uint32_t x = 1u;
        for (; x + 4u < w; x += 4u) {
            vst1q_f32(gxr + x,
                      vmulq_f32(vhalf, vsubq_f32(vld1q_f32(rc + x + 1u),
                                                 vld1q_f32(rc + x - 1u))));
        }
        for (; x + 1u < w; x++) gxr[x] = 0.5f * (rc[x + 1u] - rc[x - 1u]);
        if (w > 1u) gxr[w - 1u] = 0.5f * (rc[w - 1u] - rc[w - 2u]);

        x = 0u;
        for (; x + 4u <= w; x += 4u) {
            vst1q_f32(gyr + x, vmulq_f32(vhalf, vsubq_f32(vld1q_f32(rp + x),
                                                          vld1q_f32(rm + x))));
        }
        for (; x < w; x++) gyr[x] = 0.5f * (rp[x] - rm[x]);
    }
}

typedef struct tvl1_up_ctx {
    const float *src;
    float *dst;
    uint32_t sw, sh, dw, dh, parts;
    float scale;
} tvl1_up_ctx;

static void tvl1_up_worker(void *vctx, uint32_t tid)
{
    const tvl1_up_ctx *c = (const tvl1_up_ctx *)vctx;
    const uint32_t y0 = (uint32_t)(((uint64_t)c->dh * tid) / c->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)c->dh * (tid + 1u)) / c->parts);
    for (uint32_t y = y0; y < y1; y++) {
        const float sy = 0.5f * (float)y;
        float *dr = c->dst + (size_t)y * c->dw;
        for (uint32_t x = 0u; x < c->dw; x++) {
            dr[x] =
                c->scale * bilinear_clamp_f32(c->src, c->sw, c->sh,
                                              0.5f * (float)x, sy);
        }
    }
}

typedef struct tvl1_warp_ctx {
    const float *i0;
    const float *i1;
    const float *i1x;
    const float *i1y;
    const float *u;
    const float *v;
    float *gx;
    float *gy;
    float *rho_c;
    float *grad2;
    uint32_t w, h, parts;
} tvl1_warp_ctx;

static void tvl1_warp_worker(void *vctx, uint32_t tid)
{
    const tvl1_warp_ctx *c = (const tvl1_warp_ctx *)vctx;
    const uint32_t y0 = (uint32_t)(((uint64_t)c->h * tid) / c->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)c->h * (tid + 1u)) / c->parts);
    const uint32_t w = c->w, h = c->h;
    const float max_x = (float)(w - 1u), max_y = (float)(h - 1u);
    for (uint32_t y = y0; y < y1; y++) {
        const size_t row = (size_t)y * w;
        for (uint32_t x = 0u; x < w; x++) {
            const size_t idx = row + x;
            const float u0 = c->u[idx];
            const float v0 = c->v[idx];
            const float wx = (float)x + u0;
            const float wy = (float)y + v0;
            if (!isfinite(wx) || !isfinite(wy) || wx < 0.0f || wx > max_x ||
                wy < 0.0f || wy > max_y) {
                c->gx[idx] = 0.0f;
                c->gy[idx] = 0.0f;
                c->rho_c[idx] = 0.0f;
                c->grad2[idx] = 0.0f;
            } else {
                const float i1w = bilinear_clamp_f32(c->i1, w, h, wx, wy);
                const float gx = bilinear_clamp_f32(c->i1x, w, h, wx, wy);
                const float gy = bilinear_clamp_f32(c->i1y, w, h, wx, wy);
                c->gx[idx] = gx;
                c->gy[idx] = gy;
                c->rho_c[idx] = i1w - gx * u0 - gy * v0 - c->i0[idx];
                c->grad2[idx] = gx * gx + gy * gy;
            }
        }
    }
}

typedef struct tvl1_pd_ctx {
    float *u, *v;
    float *p11, *p12, *p21, *p22;
    const float *gx, *gy, *rho_c, *grad2;
    uint32_t w, h, parts;
    float lt, theta, taut;
} tvl1_pd_ctx;

static void tvl1_primal_worker(void *vctx, uint32_t tid)
{
    const tvl1_pd_ctx *c = (const tvl1_pd_ctx *)vctx;
    const uint32_t y0 = (uint32_t)(((uint64_t)c->h * tid) / c->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)c->h * (tid + 1u)) / c->parts);
    const uint32_t w = c->w, h = c->h;
    const float lt = c->lt, theta = c->theta;
    const float32x4_t vlt = vdupq_n_f32(lt);
    const float32x4_t vmlt = vdupq_n_f32(-lt);
    const float32x4_t vth = vdupq_n_f32(theta);
    const float32x4_t veps = vdupq_n_f32(1e-10f);
    const float32x4_t vzero = vdupq_n_f32(0.0f);

    for (uint32_t y = y0; y < y1; y++) {
        const size_t row = (size_t)y * w;
        const int has_up = (y > 0u);
        const int has_dn = (y + 1u < h);
        const float *p11_r = c->p11 + row;
        const float *p12_r = c->p12 + row;
        const float *p12_u = has_up ? (c->p12 + row - w) : NULL;
        const float *p21_r = c->p21 + row;
        const float *p22_r = c->p22 + row;
        const float *p22_u = has_up ? (c->p22 + row - w) : NULL;
        float *ur = c->u + row;
        float *vr = c->v + row;
        const float *gxr = c->gx + row;
        const float *gyr = c->gy + row;
        const float *rcr = c->rho_c + row;
        const float *g2r = c->grad2 + row;

        // x = 0 scalar
        {
            const float u0 = ur[0], v0 = vr[0];
            const float gx = gxr[0], gy = gyr[0], g2 = g2r[0];
            const float rho = rcr[0] + gx * u0 + gy * v0;
            float du = 0.0f, dv = 0.0f;
            if (rho < -lt * g2) {
                du = lt * gx;
                dv = lt * gy;
            } else if (rho > lt * g2) {
                du = -lt * gx;
                dv = -lt * gy;
            } else if (g2 > 1e-10f) {
                const float s = -rho / g2;
                du = s * gx;
                dv = s * gy;
            }
            const float d1 = (w > 1u ? p11_r[0] : 0.0f) +
                             (has_dn ? p12_r[0] : 0.0f) -
                             (has_up ? p12_u[0] : 0.0f);
            const float d2 = (w > 1u ? p21_r[0] : 0.0f) +
                             (has_dn ? p22_r[0] : 0.0f) -
                             (has_up ? p22_u[0] : 0.0f);
            ur[0] = (u0 + du) + theta * d1;
            vr[0] = (v0 + dv) + theta * d2;
        }

        // Interior x in [1, w - 1) NEON 4-wide
        uint32_t x = 1u;
        for (; x + 4u < w; x += 4u) {
            float32x4_t vu = vld1q_f32(ur + x);
            float32x4_t vv = vld1q_f32(vr + x);
            float32x4_t vgx = vld1q_f32(gxr + x);
            float32x4_t vgy = vld1q_f32(gyr + x);
            float32x4_t vg2 = vld1q_f32(g2r + x);
            float32x4_t vrho =
                vfmaq_f32(vfmaq_f32(vld1q_f32(rcr + x), vgx, vu), vgy, vv);
            float32x4_t thr = vmulq_f32(vlt, vg2);
            uint32x4_t m_lo = vcltq_f32(vrho, vnegq_f32(thr));
            uint32x4_t m_hi = vcgtq_f32(vrho, thr);
            uint32x4_t m_g2 = vcgtq_f32(vg2, veps);
            float32x4_t safe_g2 = vbslq_f32(m_g2, vg2, vdupq_n_f32(1.0f));
            float32x4_t s_mid = vbslq_f32(
                m_g2, vdivq_f32(vnegq_f32(vrho), safe_g2), vzero);
            float32x4_t s = vbslq_f32(m_lo, vlt, vbslq_f32(m_hi, vmlt, s_mid));
            float32x4_t v1 = vfmaq_f32(vu, s, vgx);
            float32x4_t v2 = vfmaq_f32(vv, s, vgy);

            float32x4_t d1 =
                vsubq_f32(vld1q_f32(p11_r + x), vld1q_f32(p11_r + x - 1u));
            float32x4_t d2 =
                vsubq_f32(vld1q_f32(p21_r + x), vld1q_f32(p21_r + x - 1u));
            if (has_dn) {
                d1 = vaddq_f32(d1, vld1q_f32(p12_r + x));
                d2 = vaddq_f32(d2, vld1q_f32(p22_r + x));
            }
            if (has_up) {
                d1 = vsubq_f32(d1, vld1q_f32(p12_u + x));
                d2 = vsubq_f32(d2, vld1q_f32(p22_u + x));
            }
            vst1q_f32(ur + x, vfmaq_f32(v1, vth, d1));
            vst1q_f32(vr + x, vfmaq_f32(v2, vth, d2));
        }

        // Tail x in [x, w)
        for (; x < w; x++) {
            const float u0 = ur[x], v0 = vr[x];
            const float gx = gxr[x], gy = gyr[x], g2 = g2r[x];
            const float rho = rcr[x] + gx * u0 + gy * v0;
            float du = 0.0f, dv = 0.0f;
            if (rho < -lt * g2) {
                du = lt * gx;
                dv = lt * gy;
            } else if (rho > lt * g2) {
                du = -lt * gx;
                dv = -lt * gy;
            } else if (g2 > 1e-10f) {
                const float s = -rho / g2;
                du = s * gx;
                dv = s * gy;
            }
            const float d1 = (x + 1u < w ? p11_r[x] : 0.0f) - p11_r[x - 1u] +
                             (has_dn ? p12_r[x] : 0.0f) -
                             (has_up ? p12_u[x] : 0.0f);
            const float d2 = (x + 1u < w ? p21_r[x] : 0.0f) - p21_r[x - 1u] +
                             (has_dn ? p22_r[x] : 0.0f) -
                             (has_up ? p22_u[x] : 0.0f);
            ur[x] = (u0 + du) + theta * d1;
            vr[x] = (v0 + dv) + theta * d2;
        }
    }
}

static void tvl1_dual_worker(void *vctx, uint32_t tid)
{
    const tvl1_pd_ctx *c = (const tvl1_pd_ctx *)vctx;
    const uint32_t y0 = (uint32_t)(((uint64_t)c->h * tid) / c->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)c->h * (tid + 1u)) / c->parts);
    const uint32_t w = c->w, h = c->h;
    const float taut = c->taut;
    const float32x4_t vtaut = vdupq_n_f32(taut);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vzero = vdupq_n_f32(0.0f);

    for (uint32_t y = y0; y < y1; y++) {
        const size_t row = (size_t)y * w;
        const int has_dn = (y + 1u < h);
        const float *ur = c->u + row;
        const float *ur_d = has_dn ? (ur + w) : NULL;
        const float *vr = c->v + row;
        const float *vr_d = has_dn ? (vr + w) : NULL;
        float *p11_r = c->p11 + row;
        float *p12_r = c->p12 + row;
        float *p21_r = c->p21 + row;
        float *p22_r = c->p22 + row;

        uint32_t x = 0u;
        for (; x + 4u < w; x += 4u) {
            float32x4_t uc = vld1q_f32(ur + x);
            float32x4_t ux = vsubq_f32(vld1q_f32(ur + x + 1u), uc);
            float32x4_t uy =
                has_dn ? vsubq_f32(vld1q_f32(ur_d + x), uc) : vzero;
            float32x4_t g1 = vsqrtq_f32(vfmaq_f32(vmulq_f32(ux, ux), uy, uy));
            float32x4_t inv1 = vdivq_f32(vone, vfmaq_f32(vone, vtaut, g1));
            vst1q_f32(p11_r + x,
                      vmulq_f32(vfmaq_f32(vld1q_f32(p11_r + x), vtaut, ux),
                                inv1));
            vst1q_f32(p12_r + x,
                      vmulq_f32(vfmaq_f32(vld1q_f32(p12_r + x), vtaut, uy),
                                inv1));

            float32x4_t vc = vld1q_f32(vr + x);
            float32x4_t vx = vsubq_f32(vld1q_f32(vr + x + 1u), vc);
            float32x4_t vy =
                has_dn ? vsubq_f32(vld1q_f32(vr_d + x), vc) : vzero;
            float32x4_t g2 = vsqrtq_f32(vfmaq_f32(vmulq_f32(vx, vx), vy, vy));
            float32x4_t inv2 = vdivq_f32(vone, vfmaq_f32(vone, vtaut, g2));
            vst1q_f32(p21_r + x,
                      vmulq_f32(vfmaq_f32(vld1q_f32(p21_r + x), vtaut, vx),
                                inv2));
            vst1q_f32(p22_r + x,
                      vmulq_f32(vfmaq_f32(vld1q_f32(p22_r + x), vtaut, vy),
                                inv2));
        }
        for (; x < w; x++) {
            const float ux = (x + 1u < w) ? (ur[x + 1u] - ur[x]) : 0.0f;
            const float uy = has_dn ? (ur_d[x] - ur[x]) : 0.0f;
            const float inv1 = 1.0f / (1.0f + taut * sqrtf(ux * ux + uy * uy));
            p11_r[x] = (p11_r[x] + taut * ux) * inv1;
            p12_r[x] = (p12_r[x] + taut * uy) * inv1;

            const float vx = (x + 1u < w) ? (vr[x + 1u] - vr[x]) : 0.0f;
            const float vy = has_dn ? (vr_d[x] - vr[x]) : 0.0f;
            const float inv2 = 1.0f / (1.0f + taut * sqrtf(vx * vx + vy * vy));
            p21_r[x] = (p21_r[x] + taut * vx) * inv2;
            p22_r[x] = (p22_r[x] + taut * vy) * inv2;
        }
    }
}

typedef struct tvl1_med_ctx {
    const float *src;
    float *dst;
    uint32_t w, h, parts;
} tvl1_med_ctx;

static void tvl1_med_worker(void *vctx, uint32_t tid)
{
    const tvl1_med_ctx *c = (const tvl1_med_ctx *)vctx;
    const uint32_t y0 = (uint32_t)(((uint64_t)c->h * tid) / c->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)c->h * (tid + 1u)) / c->parts);
    const uint32_t w = c->w, h = c->h;
    for (uint32_t y = y0; y < y1; y++) {
        const float *r0 = c->src + (size_t)(y > 0u ? y - 1u : 0u) * w;
        const float *r1 = c->src + (size_t)y * w;
        const float *r2 = c->src + (size_t)(y + 1u < h ? y + 1u : h - 1u) * w;
        float *dr = c->dst + (size_t)y * w;
        for (uint32_t x = 0u; x < w; x++) {
            const uint32_t xm = x > 0u ? x - 1u : 0u;
            const uint32_t xp = x + 1u < w ? x + 1u : w - 1u;
            float a[9] = {r0[xm], r0[x], r0[xp], r1[xm], r1[x],
                          r1[xp], r2[xm], r2[x], r2[xp]};
            dr[x] = median9_f32(a);
        }
    }
}

static void run_pool_or_inline(void (*fn)(void *, uint32_t), void *ctx,
                               uint32_t parts)
{
    if (parts <= 1u) {
        fn(ctx, 0u);
    } else {
        bm_sme_pool_run(fn, ctx, parts);
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_vision_flow_tvl1_batch_range_f32(
    const bm_vision_flow_tvl1_desc *desc, const float *img0, const float *img1,
    uint32_t b_start, uint32_t b_end, float *flow_u_out, float *flow_v_out,
    double *mag_sum_out, double *max_mag_out, uint32_t threads)
{
    if (b_end <= b_start) {
        if (mag_sum_out) *mag_sum_out = 0.0;
        if (max_mag_out) *max_mag_out = 0.0;
        return BM_OK;
    }
    const uint32_t w0 = desc->width, h0 = desc->height;
    const size_t hw = (size_t)w0 * h0;
    const size_t slice_n = (size_t)(b_end - b_start) * hw;
    if (!check_f32_finite_array(img0 + (size_t)b_start * hw, slice_n) ||
        !check_f32_finite_array(img1 + (size_t)b_start * hw, slice_n)) {
        return BM_ERR_NONFINITE;
    }

    uint32_t ws[BM_VISION_MAX_TVL1_SCALES], hs[BM_VISION_MAX_TVL1_SCALES];
    pyr_dims(w0, h0, desc->n_scales, ws, hs);
    const size_t extra = pyr_extra_floats(w0, h0, desc->n_scales);
    const size_t pyr_tmp_n =
        (desc->n_scales > 1u) ? ((size_t)h0 * ((w0 + 1u) >> 1u)) : 0u;
    // Working fields at full scale (12 * hw + 2 * extra + pyr_tmp_n):
    // u_a, v_a, u_b, v_b, p11, p12, p21, p22, p_tmp, gx, gy, rho_c, grad2
    // We share u_b / v_b for upsampling & median filter, i1x/i1y in gx/gy?
    // Keep clean separate buffers: 14 * hw + 2 * extra + pyr_tmp_n floats.
    const size_t total_f = 14u * hw + 2u * extra + pyr_tmp_n;
    int slot = -1;
    float *mem =
        (float *)vision_scratch_borrow(total_f * sizeof(float), &slot);
    if (mem == NULL) return BM_ERR_MEMORY;

    float *u_cur = mem + 0u * hw;
    float *v_cur = mem + 1u * hw;
    float *u_alt = mem + 2u * hw;
    float *v_alt = mem + 3u * hw;
    float *p11 = mem + 4u * hw;
    float *p12 = mem + 5u * hw;
    float *p21 = mem + 6u * hw;
    float *p22 = mem + 7u * hw;
    float *i1x = mem + 8u * hw;
    float *i1y = mem + 9u * hw;
    float *gx = mem + 10u * hw;
    float *gy = mem + 11u * hw;
    float *rho_c = mem + 12u * hw;
    float *grad2 = mem + 13u * hw;
    float *pyr_pool0 = mem + 14u * hw;
    float *pyr_pool1 = pyr_pool0 + extra;
    float *pyr_tmp = pyr_pool1 + extra;

    const float lt = desc->lambda * desc->theta;
    const float taut = desc->tau / desc->theta;
    const int do_med = (desc->flags & BM_VISION_FLOW_MEDIAN_FILTER) != 0u;
    double mag_sum = 0.0;
    double max_mag = 0.0;

    for (uint32_t b = b_start; b < b_end; b++) {
        const float *f0 = img0 + (size_t)b * hw;
        const float *f1 = img1 + (size_t)b * hw;
        const float *pyr0[BM_VISION_MAX_TVL1_SCALES];
        const float *pyr1[BM_VISION_MAX_TVL1_SCALES];
        build_pyramid_into(f0, w0, h0, desc->n_scales, pyr_pool0, pyr_tmp, pyr0,
                           threads);
        build_pyramid_into(f1, w0, h0, desc->n_scales, pyr_pool1, pyr_tmp, pyr1,
                           threads);

        for (int s = (int)desc->n_scales - 1; s >= 0; s--) {
            const uint32_t sw = ws[s], sh = hs[s];
            const size_t sn = (size_t)sw * sh;
            const uint32_t parts = resolve_threads(threads, sh, 16u);

            if (s == (int)desc->n_scales - 1) {
                memset(u_cur, 0, sn * sizeof(float));
                memset(v_cur, 0, sn * sizeof(float));
                memset(p11, 0, sn * sizeof(float));
                memset(p12, 0, sn * sizeof(float));
                memset(p21, 0, sn * sizeof(float));
                memset(p22, 0, sn * sizeof(float));
            } else {
                const uint32_t pw = ws[s + 1], ph = hs[s + 1];
                tvl1_up_ctx uc = {u_cur, u_alt, pw, ph, sw, sh, parts, 2.0f};
                run_pool_or_inline(tvl1_up_worker, &uc, parts);
                memcpy(u_cur, u_alt, sn * sizeof(float));

                tvl1_up_ctx vc = {v_cur, v_alt, pw, ph, sw, sh, parts, 2.0f};
                run_pool_or_inline(tvl1_up_worker, &vc, parts);
                memcpy(v_cur, v_alt, sn * sizeof(float));

                float *ps[4] = {p11, p12, p21, p22};
                for (int k = 0; k < 4; k++) {
                    tvl1_up_ctx pc = {ps[k], u_alt, pw, ph,
                                      sw,    sh,    parts, 1.0f};
                    run_pool_or_inline(tvl1_up_worker, &pc, parts);
                    memcpy(ps[k], u_alt, sn * sizeof(float));
                }
            }

            tvl1_grad_ctx gc = {pyr1[s], i1x, i1y, sw, sh, parts};
            run_pool_or_inline(tvl1_grad_worker, &gc, parts);

            for (uint32_t warp = 0u; warp < desc->n_warps; warp++) {
                tvl1_warp_ctx wc = {pyr0[s], pyr1[s], i1x,   i1y, u_cur, v_cur,
                                    gx,      gy,      rho_c, grad2, sw,  sh,
                                    parts};
                run_pool_or_inline(tvl1_warp_worker, &wc, parts);

                tvl1_pd_ctx pd = {u_cur, v_cur, p11, p12,   p21,
                                  p22,   gx,    gy,  rho_c, grad2,
                                  sw,    sh,    parts, lt,  desc->theta,
                                  taut};
                for (uint32_t it = 0u; it < desc->n_iters; it++) {
                    run_pool_or_inline(tvl1_primal_worker, &pd, parts);
                    run_pool_or_inline(tvl1_dual_worker, &pd, parts);
                }
                if (do_med) {
                    tvl1_med_ctx mu = {u_cur, u_alt, sw, sh, parts};
                    run_pool_or_inline(tvl1_med_worker, &mu, parts);
                    memcpy(u_cur, u_alt, sn * sizeof(float));

                    tvl1_med_ctx mv = {v_cur, v_alt, sw, sh, parts};
                    run_pool_or_inline(tvl1_med_worker, &mv, parts);
                    memcpy(v_cur, v_alt, sn * sizeof(float));
                }
            }
        }

        float *ou = flow_u_out + (size_t)b * hw;
        float *ov = flow_v_out + (size_t)b * hw;
        memcpy(ou, u_cur, hw * sizeof(float));
        memcpy(ov, v_cur, hw * sizeof(float));
        for (size_t i = 0u; i < hw; i++) {
            const float u = ou[i], v = ov[i];
            if (!isfinite(u) || !isfinite(v)) {
                vision_scratch_release(slot, mem);
                return BM_ERR_NONFINITE;
            }
            const double m = hypot((double)u, (double)v);
            mag_sum += m;
            if (m > max_mag) max_mag = m;
        }
    }

    vision_scratch_release(slot, mem);
    if (mag_sum_out) *mag_sum_out = mag_sum;
    if (max_mag_out) *max_mag_out = max_mag;
    return BM_OK;
}

bm_status bm_cpu_vision_flow_tvl1_f32(
    const bm_vision_flow_tvl1_desc *desc, const float *img0, const float *img1,
    float *flow_u_out, float *flow_v_out, const bm_vision_params *params,
    bm_vision_flow_info *info)
{
    bm_status st = bm_vision_flow_tvl1_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_vision_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (img0 == NULL || img1 == NULL || flow_u_out == NULL ||
        flow_v_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t tot = (size_t)desc->batch * desc->height * desc->width;
    const size_t tot_b = tot * sizeof(float);
    ptr_range outs[2] = {{flow_u_out, tot_b}, {flow_v_out, tot_b}};
    ptr_range ins[2] = {{img0, tot_b}, {img1, tot_b}};
    if (check_all_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

    double mag_sum = 0.0, max_mag = 0.0;
    const uint32_t threads = params ? params->threads : 0u;
    st = bm_cpu_vision_flow_tvl1_batch_range_f32(desc, img0, img1, 0u,
                                                 desc->batch, flow_u_out,
                                                 flow_v_out, &mag_sum, &max_mag,
                                                 threads);
    if (st == BM_OK && info != NULL) {
        info->mean_mag = mag_sum / (double)tot;
        info->max_mag = max_mag;
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 3: Dense Census + 4/8-Path Semi-Global Stereo Matching (SGM)
// ---------------------------------------------------------------------------

typedef struct census_ctx {
    const float *img;
    uint64_t *out;
    uint32_t w, h, parts;
    bm_vision_census_size csz;
} census_ctx;

static void census_worker(void *vctx, uint32_t tid)
{
    const census_ctx *c = (const census_ctx *)vctx;
    const uint32_t y0 = (uint32_t)(((uint64_t)c->h * tid) / c->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)c->h * (tid + 1u)) / c->parts);
    const uint32_t w = c->w, h = c->h;
    const int32_t ry = (c->csz == BM_VISION_CENSUS_5X5) ? 2 : 3;
    const int32_t rx = (c->csz == BM_VISION_CENSUS_5X5) ? 2 : 4;
    for (uint32_t y = y0; y < y1; y++) {
        uint64_t *orow = c->out + (size_t)y * w;
        const float *crow = c->img + (size_t)y * w;
        for (uint32_t x = 0u; x < w; x++) {
            const float center = crow[x];
            uint64_t bits = 0ull;
            uint32_t b = 0u;
            for (int32_t dy = -ry; dy <= ry; dy++) {
                const uint32_t sy = clamp_i32_u32((int32_t)y + dy, h);
                const float *srow = c->img + (size_t)sy * w;
                for (int32_t dx = -rx; dx <= rx; dx++) {
                    if (dy == 0 && dx == 0) continue;
                    const uint32_t sx = clamp_i32_u32((int32_t)x + dx, w);
                    if (srow[sx] < center) bits |= (1ull << b);
                    b++;
                }
            }
            orow[x] = bits;
        }
    }
}

typedef struct sgm_path_ctx {
    const uint64_t *c_l;
    const uint64_t *c_r;
    uint16_t *s_vol;
    uint32_t w, h, d, d_pad;
    uint16_t p1, p2, max_bits;
    int32_t dy, dx;
    uint32_t n_lines;
    uint32_t parts;
    int first_pass;
} sgm_path_ctx;

static inline void sgm_step_pixel_neon(const uint64_t *c_l, const uint64_t *c_r,
                                       uint16_t *s_vol, uint32_t w, uint32_t d,
                                       uint32_t d_pad, uint32_t y, uint32_t x,
                                       uint16_t p1, uint16_t p2,
                                       uint16_t max_bits, int is_start,
                                       int first_pass, uint16_t *prev_l,
                                       uint16_t *curr_l)
{
    const uint64_t cl = c_l[(size_t)y * w + x];
    const uint64_t *cr_row = c_r + (size_t)y * w;
    uint16_t *s_dst = s_vol + ((size_t)y * w + x) * d;

    if (is_start) {
        for (uint32_t k = 0u; k < d; k++) {
            uint16_t cost =
                (x >= k) ? (uint16_t)__builtin_popcountll(cl ^ cr_row[x - k])
                         : max_bits;
            prev_l[k] = cost;
            if (first_pass) {
                s_dst[k] = cost;
            } else {
                s_dst[k] = (uint16_t)(s_dst[k] + cost);
            }
        }
        for (uint32_t k = d; k < d_pad; k++) prev_l[k] = 0xFFFFu;
        return;
    }

    uint16x8_t vmin_v = vdupq_n_u16(0xFFFFu);
    for (uint32_t k = 0u; k < d_pad; k += 8u) {
        vmin_v = vminq_u16(vmin_v, vld1q_u16(prev_l + k));
    }
    const uint16_t min_prev = vminvq_u16(vmin_v);
    const uint16x8_t vp1 = vdupq_n_u16(p1);
    const uint16x8_t vmp2 = vdupq_n_u16((uint16_t)(min_prev + p2));
    const uint16x8_t vmp = vdupq_n_u16(min_prev);
    const uint16x8_t vinf = vdupq_n_u16(0xFFFFu);

    for (uint32_t k = 0u; k < d_pad; k += 8u) {
        uint16_t cost8[8];
        for (uint32_t j = 0u; j < 8u; j++) {
            const uint32_t dk = k + j;
            if (dk < d) {
                cost8[j] = (x >= dk) ? (uint16_t)__builtin_popcountll(
                                           cl ^ cr_row[x - dk])
                                     : max_bits;
            } else {
                cost8[j] = 0u;
            }
        }
        uint16x8_t vc = vld1q_u16(cost8);
        uint16x8_t vl = vld1q_u16(prev_l + k);
        uint16x8_t vl_m1 =
            (k > 0u) ? vld1q_u16(prev_l + k - 1u)
                     : vextq_u16(vinf, vl, 7); // [0xFFFF, l0..l6]
        uint16x8_t vl_p1 =
            (k + 8u < d_pad) ? vld1q_u16(prev_l + k + 1u)
                             : vextq_u16(vl, vinf, 1); // [l1..l7, 0xFFFF]
        uint16x8_t m = vminq_u16(vl, vqaddq_u16(vl_m1, vp1));
        m = vminq_u16(m, vqaddq_u16(vl_p1, vp1));
        m = vminq_u16(m, vmp2);
        uint16x8_t ln = vaddq_u16(vc, vsubq_u16(m, vmp));
        vst1q_u16(curr_l + k, ln);
        if (k + 8u <= d) {
            if (first_pass) {
                vst1q_u16(s_dst + k, ln);
            } else {
                vst1q_u16(s_dst + k, vaddq_u16(vld1q_u16(s_dst + k), ln));
            }
        } else {
            for (uint32_t j = 0u; k + j < d; j++) {
                if (first_pass) {
                    s_dst[k + j] = curr_l[k + j];
                } else {
                    s_dst[k + j] = (uint16_t)(s_dst[k + j] + curr_l[k + j]);
                }
            }
        }
    }
    for (uint32_t k = d; k < d_pad; k++) curr_l[k] = 0xFFFFu;
    memcpy(prev_l, curr_l, d_pad * sizeof(uint16_t));
}

static void sgm_path_worker(void *vctx, uint32_t tid)
{
    const sgm_path_ctx *c = (const sgm_path_ctx *)vctx;
    const uint32_t l0 = (uint32_t)(((uint64_t)c->n_lines * tid) / c->parts);
    const uint32_t l1 =
        (uint32_t)(((uint64_t)c->n_lines * (tid + 1u)) / c->parts);
    const uint32_t w = c->w, h = c->h, d = c->d, d_pad = c->d_pad;
    uint16_t prev_l[BM_VISION_MAX_SGM_DISP + 8u];
    uint16_t curr_l[BM_VISION_MAX_SGM_DISP + 8u];

    for (uint32_t li = l0; li < l1; li++) {
        int32_t sy = 0, sx = 0;
        if (c->dy == 0 && c->dx == 1) {
            sy = (int32_t)li;
            sx = 0;
        } else if (c->dy == 0 && c->dx == -1) {
            sy = (int32_t)li;
            sx = (int32_t)w - 1;
        } else if (c->dy == 1 && c->dx == 0) {
            sy = 0;
            sx = (int32_t)li;
        } else if (c->dy == -1 && c->dx == 0) {
            sy = (int32_t)h - 1;
            sx = (int32_t)li;
        } else if (c->dy == 1 && c->dx == 1) {
            if (li < w) {
                sy = 0;
                sx = (int32_t)li;
            } else {
                sy = (int32_t)(li - w + 1u);
                sx = 0;
            }
        } else if (c->dy == -1 && c->dx == -1) {
            if (li < w) {
                sy = (int32_t)h - 1;
                sx = (int32_t)li;
            } else {
                sy = (int32_t)(h - 1u - (li - w + 1u));
                sx = (int32_t)w - 1;
            }
        } else if (c->dy == 1 && c->dx == -1) {
            if (li < w) {
                sy = 0;
                sx = (int32_t)li;
            } else {
                sy = (int32_t)(li - w + 1u);
                sx = (int32_t)w - 1;
            }
        } else {
            // dy == -1, dx == 1
            if (li < w) {
                sy = (int32_t)h - 1;
                sx = (int32_t)li;
            } else {
                sy = (int32_t)(h - 1u - (li - w + 1u));
                sx = 0;
            }
        }

        int is_start = 1;
        while (sy >= 0 && sy < (int32_t)h && sx >= 0 && sx < (int32_t)w) {
            sgm_step_pixel_neon(c->c_l, c->c_r, c->s_vol, w, d, d_pad,
                                (uint32_t)sy, (uint32_t)sx, c->p1, c->p2,
                                c->max_bits, is_start, c->first_pass, prev_l,
                                curr_l);
            is_start = 0;
            sy += c->dy;
            sx += c->dx;
        }
    }
}

typedef struct sgm_wta_ctx {
    const uint16_t *s_vol;
    uint16_t *disp_r;
    float *disp_out;
    uint32_t w, h, d, lr_max_diff, parts;
    float uniq_ratio;
    int subpixel;
    int lr_check;
    uint32_t part_valid[BM_VISION_MAX_THREADS];
    double part_sum[BM_VISION_MAX_THREADS];
} sgm_wta_ctx;

static void sgm_wta_r_worker(void *vctx, uint32_t tid)
{
    const sgm_wta_ctx *c = (const sgm_wta_ctx *)vctx;
    const uint32_t y0 = (uint32_t)(((uint64_t)c->h * tid) / c->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)c->h * (tid + 1u)) / c->parts);
    const uint32_t w = c->w, d = c->d;
    for (uint32_t y = y0; y < y1; y++) {
        uint16_t *dr_row = c->disp_r + (size_t)y * w;
        const uint16_t *s_row = c->s_vol + (size_t)y * w * d;
        for (uint32_t xr = 0u; xr < w; xr++) {
            const uint32_t d_lim = (w - xr < d) ? (w - xr) : d;
            uint16_t best_c = 0xFFFFu;
            uint16_t best_d = 0u;
            for (uint32_t k = 0u; k < d_lim; k++) {
                const uint16_t v = s_row[(size_t)(xr + k) * d + k];
                if (v < best_c) {
                    best_c = v;
                    best_d = (uint16_t)k;
                }
            }
            dr_row[xr] = best_d;
        }
    }
}

static void sgm_wta_l_worker(void *vctx, uint32_t tid)
{
    sgm_wta_ctx *c = (sgm_wta_ctx *)vctx;
    const uint32_t y0 = (uint32_t)(((uint64_t)c->h * tid) / c->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)c->h * (tid + 1u)) / c->parts);
    const uint32_t w = c->w, d = c->d;
    uint32_t n_val = 0u;
    double d_sum = 0.0;

    for (uint32_t y = y0; y < y1; y++) {
        const uint16_t *s_row = c->s_vol + (size_t)y * w * d;
        const uint16_t *dr_row = c->lr_check ? (c->disp_r + (size_t)y * w) : NULL;
        float *out_row = c->disp_out + (size_t)y * w;
        for (uint32_t x = 0u; x < w; x++) {
            const uint16_t *sp = s_row + (size_t)x * d;
            uint16_t best_c = sp[0];
            uint32_t best_d = 0u;
            for (uint32_t k = 1u; k < d; k++) {
                if (sp[k] < best_c) {
                    best_c = sp[k];
                    best_d = k;
                }
            }
            int valid = 1;
            if (c->uniq_ratio > 0.0f && d > 2u) {
                uint16_t sec_c = 0xFFFFu;
                for (uint32_t k = 0u; k < d; k++) {
                    uint32_t diff =
                        (k >= best_d) ? (k - best_d) : (best_d - k);
                    if (diff > 1u && sp[k] < sec_c) sec_c = sp[k];
                }
                if (sec_c != 0xFFFFu) {
                    float bc = (float)best_c;
                    if ((float)sec_c < bc + bc * c->uniq_ratio) valid = 0;
                }
            }
            if (valid && c->lr_check) {
                if (x < best_d) {
                    valid = 0;
                } else {
                    const uint32_t dr = (uint32_t)dr_row[x - best_d];
                    const uint32_t ad =
                        (best_d >= dr) ? (best_d - dr) : (dr - best_d);
                    if (ad > c->lr_max_diff) valid = 0;
                }
            }
            if (!valid) {
                out_row[x] = BM_VISION_DISP_INVALID;
            } else {
                float disp = (float)best_d;
                if (c->subpixel && best_d > 0u && best_d + 1u < d) {
                    const float cp = (float)sp[best_d - 1u];
                    const float cc = (float)best_c;
                    const float cn = (float)sp[best_d + 1u];
                    const float denom = 2.0f * (cp - 2.0f * cc + cn);
                    if (denom > 0.0f) disp += (cp - cn) / denom;
                }
                out_row[x] = disp;
                n_val++;
                d_sum += (double)disp;
            }
        }
    }
    c->part_valid[tid] = n_val;
    c->part_sum[tid] = d_sum;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_vision_stereo_sgm_batch_range_f32(
    const bm_vision_stereo_sgm_desc *desc, const float *img_left,
    const float *img_right, uint32_t b_start, uint32_t b_end, float *disp_out,
    uint32_t *valid_out, double *disp_sum_out, uint32_t threads)
{
    if (b_end <= b_start) {
        if (valid_out) *valid_out = 0u;
        if (disp_sum_out) *disp_sum_out = 0.0;
        return BM_OK;
    }
    const uint32_t w = desc->width, h = desc->height;
    const uint32_t d = desc->num_disparities;
    const uint32_t d_pad = (d + 7u) & ~7u;
    const size_t hw = (size_t)w * h;
    const size_t slice_n = (size_t)(b_end - b_start) * hw;
    if (!check_f32_finite_array(img_left + (size_t)b_start * hw, slice_n) ||
        !check_f32_finite_array(img_right + (size_t)b_start * hw, slice_n)) {
        return BM_ERR_NONFINITE;
    }

    const size_t c_bytes = hw * sizeof(uint64_t);
    const size_t s_bytes = hw * d * sizeof(uint16_t);
    const size_t dr_bytes = hw * sizeof(uint16_t);
    const size_t tot_bytes = 2u * c_bytes + s_bytes + dr_bytes;
    int slot = -1;
    uint8_t *mem = (uint8_t *)vision_scratch_borrow(tot_bytes, &slot);
    if (mem == NULL) return BM_ERR_MEMORY;

    uint64_t *c_l = (uint64_t *)mem;
    uint64_t *c_r = (uint64_t *)(mem + c_bytes);
    uint16_t *s_vol = (uint16_t *)(mem + 2u * c_bytes);
    uint16_t *disp_r = (uint16_t *)(mem + 2u * c_bytes + s_bytes);

    static const int32_t dirs[8][2] = {{0, 1},  {0, -1},  {1, 0},  {-1, 0},
                                       {1, 1},  {-1, -1}, {1, -1}, {-1, 1}};
    const uint16_t max_bits =
        (desc->census == BM_VISION_CENSUS_5X5) ? 24u : 62u;
    const int subpixel = (desc->flags & BM_VISION_SGM_NO_SUBPIXEL) == 0u;
    const int lr_check = (desc->flags & BM_VISION_SGM_LR_CHECK) != 0u;

    uint32_t tot_valid = 0u;
    double tot_sum = 0.0;

    for (uint32_t b = b_start; b < b_end; b++) {
        const float *il = img_left + (size_t)b * hw;
        const float *ir = img_right + (size_t)b * hw;
        float *dout = disp_out + (size_t)b * hw;

        const uint32_t p_rows = resolve_threads(threads, h, 8u);
        census_ctx cl_c = {il, c_l, w, h, p_rows, desc->census};
        run_pool_or_inline(census_worker, &cl_c, p_rows);
        census_ctx cr_c = {ir, c_r, w, h, p_rows, desc->census};
        run_pool_or_inline(census_worker, &cr_c, p_rows);

        for (uint32_t pi = 0u; pi < desc->num_paths; pi++) {
            const int32_t dy = dirs[pi][0], dx = dirs[pi][1];
            uint32_t n_lines =
                (dy == 0) ? h : ((dx == 0) ? w : (w + h - 1u));
            uint32_t pp = resolve_threads(threads, n_lines, 4u);
            sgm_path_ctx pc = {c_l,
                               c_r,
                               s_vol,
                               w,
                               h,
                               d,
                               d_pad,
                               (uint16_t)desc->p1,
                               (uint16_t)desc->p2,
                               max_bits,
                               dy,
                               dx,
                               n_lines,
                               pp,
                               pi == 0u};
            run_pool_or_inline(sgm_path_worker, &pc, pp);
        }

        sgm_wta_ctx wc;
        memset(&wc, 0, sizeof wc);
        wc.s_vol = s_vol;
        wc.disp_r = disp_r;
        wc.disp_out = dout;
        wc.w = w;
        wc.h = h;
        wc.d = d;
        wc.lr_max_diff = desc->lr_max_diff;
        wc.parts = p_rows;
        wc.uniq_ratio = desc->uniqueness_ratio;
        wc.subpixel = subpixel;
        wc.lr_check = lr_check;
        if (lr_check) run_pool_or_inline(sgm_wta_r_worker, &wc, p_rows);
        run_pool_or_inline(sgm_wta_l_worker, &wc, p_rows);
        for (uint32_t t = 0u; t < p_rows; t++) {
            tot_valid += wc.part_valid[t];
            tot_sum += wc.part_sum[t];
        }
    }

    vision_scratch_release(slot, mem);
    if (valid_out) *valid_out = tot_valid;
    if (disp_sum_out) *disp_sum_out = tot_sum;
    return BM_OK;
}

bm_status bm_cpu_vision_stereo_sgm_f32(
    const bm_vision_stereo_sgm_desc *desc, const float *img_left,
    const float *img_right, float *disp_out, const bm_vision_params *params,
    bm_vision_sgm_info *info)
{
    bm_status st = bm_vision_stereo_sgm_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_vision_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (img_left == NULL || img_right == NULL || disp_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t tot = (size_t)desc->batch * desc->height * desc->width;
    const size_t tot_b = tot * sizeof(float);
    ptr_range outs[1] = {{disp_out, tot_b}};
    ptr_range ins[2] = {{img_left, tot_b}, {img_right, tot_b}};
    if (check_all_overlaps(outs, 1u, ins, 2u)) return BM_ERR_ARG;

    uint32_t n_valid = 0u;
    double d_sum = 0.0;
    const uint32_t threads = params ? params->threads : 0u;
    st = bm_cpu_vision_stereo_sgm_batch_range_f32(
        desc, img_left, img_right, 0u, desc->batch, disp_out, &n_valid, &d_sum,
        threads);
    if (st == BM_OK && info != NULL) {
        info->n_valid = n_valid;
        info->mean_disp = n_valid > 0u ? (d_sum / (double)n_valid) : 0.0;
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 4: Philox-4x32-10 Epipolar Geometry & Homography RANSAC + Exact LM
// ---------------------------------------------------------------------------

static inline void philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                 uint32_t c3, uint32_t k0, uint32_t k1,
                                 uint32_t out[4])
{
    const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (int step = 0; step < 10; step++) {
        uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        uint32_t nc0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t nc1 = (uint32_t)p1;
        uint32_t nc2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t nc3 = (uint32_t)p0;
        c0 = nc0;
        c1 = nc1;
        c2 = nc2;
        c3 = nc3;
        k0 += W0;
        k1 += W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static void philox_sample_distinct(uint32_t hyp_idx, uint32_t tag,
                                   uint64_t seed, uint32_t n_corr, uint32_t k,
                                   uint32_t *idx_out)
{
    const uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(seed >> 32);
    uint32_t r0[4], r1[4];
    philox4x32_10(hyp_idx, 0u, VISION_PHILOX_MAGIC, tag, k0, k1, r0);
    if (k > 4u) {
        philox4x32_10(hyp_idx, 1u, VISION_PHILOX_MAGIC, tag, k0, k1, r1);
    }
    for (uint32_t i = 0u; i < k; i++) {
        uint32_t raw = (i < 4u) ? r0[i] : r1[i - 4u];
        uint32_t cand = raw % n_corr;
        for (uint32_t probe = 0u; probe < k; probe++) {
            int dup = 0;
            for (uint32_t j = 0u; j < i; j++) {
                if (idx_out[j] == cand) {
                    dup = 1;
                    break;
                }
            }
            if (!dup) break;
            cand = (cand + 1u < n_corr) ? (cand + 1u) : 0u;
        }
        idx_out[i] = cand;
    }
}

static inline void canonicalize_mat3(float m[9])
{
    float n2 = 0.0f;
    uint32_t kmax = 0u;
    float amax = -1.0f;
    for (uint32_t i = 0u; i < 9u; i++) {
        n2 = fmaf(m[i], m[i], n2);
        float a = fabsf(m[i]);
        if (a > amax) {
            amax = a;
            kmax = i;
        }
    }
    if (!(n2 > 0.0f) || !isfinite(n2)) return;
    float inv_n = 1.0f / sqrtf(n2);
    if (m[kmax] < 0.0f) inv_n = -inv_n;
    for (uint32_t i = 0u; i < 9u; i++) m[i] *= inv_n;
}

static inline int invert_3x3(const float m[9], float inv[9])
{
    const float c00 = m[4] * m[8] - m[5] * m[7];
    const float c01 = -(m[3] * m[8] - m[5] * m[6]);
    const float c02 = m[3] * m[7] - m[4] * m[6];
    const float det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (!isfinite(det) || fabsf(det) < 1e-12f) return 0;
    const float id = 1.0f / det;
    inv[0] = c00 * id;
    inv[1] = -(m[1] * m[8] - m[2] * m[7]) * id;
    inv[2] = (m[1] * m[5] - m[2] * m[4]) * id;
    inv[3] = c01 * id;
    inv[4] = (m[0] * m[8] - m[2] * m[6]) * id;
    inv[5] = -(m[0] * m[5] - m[2] * m[3]) * id;
    inv[6] = c02 * id;
    inv[7] = -(m[0] * m[7] - m[1] * m[6]) * id;
    inv[8] = (m[0] * m[4] - m[1] * m[3]) * id;
    return 1;
}

static inline float det_3x3(const float m[9])
{
    return m[0] * (m[4] * m[8] - m[5] * m[7]) -
           m[1] * (m[3] * m[8] - m[5] * m[6]) +
           m[2] * (m[3] * m[7] - m[4] * m[6]);
}

// Complete-pivoting Gaussian elimination on an (nrows x 9) matrix to extract
// a (9 - nrows)-dimensional nullspace (nrows = 8 -> 1 vector, nrows = 7 -> 2).
static int nullspace_nx9(float A[8][9], int nrows, float nv0[9], float nv1[9])
{
    int col_perm[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    for (int k = 0; k < nrows; k++) {
        int pr = k, pc = k;
        float best = -1.0f;
        for (int r = k; r < nrows; r++) {
            for (int c = k; c < 9; c++) {
                float a = fabsf(A[r][c]);
                if (a > best) {
                    best = a;
                    pr = r;
                    pc = c;
                }
            }
        }
        if (!(best > 1e-10f) || !isfinite(best)) return 0;
        if (pr != k) {
            for (int c = 0; c < 9; c++) {
                float t = A[k][c];
                A[k][c] = A[pr][c];
                A[pr][c] = t;
            }
        }
        if (pc != k) {
            for (int r = 0; r < nrows; r++) {
                float t = A[r][k];
                A[r][k] = A[r][pc];
                A[r][pc] = t;
            }
            int tc = col_perm[k];
            col_perm[k] = col_perm[pc];
            col_perm[pc] = tc;
        }
        const float inv_p = 1.0f / A[k][k];
        for (int c = k; c < 9; c++) A[k][c] *= inv_p;
        for (int r = 0; r < nrows; r++) {
            if (r == k) continue;
            const float f = A[r][k];
            if (f == 0.0f) continue;
            for (int c = k; c < 9; c++) A[r][c] -= f * A[k][c];
        }
    }
    // Null vector 0 corresponds to free column 8
    float v[9];
    for (int i = 0; i < 9; i++) v[i] = 0.0f;
    v[col_perm[8]] = 1.0f;
    for (int r = 0; r < nrows; r++) v[col_perm[r]] = -A[r][8];
    memcpy(nv0, v, 9u * sizeof(float));
    canonicalize_mat3(nv0);

    if (nrows == 7 && nv1 != NULL) {
        for (int i = 0; i < 9; i++) v[i] = 0.0f;
        v[col_perm[7]] = 1.0f;
        for (int r = 0; r < 7; r++) v[col_perm[r]] = -A[r][7];
        memcpy(nv1, v, 9u * sizeof(float));
        canonicalize_mat3(nv1);
    }
    return 1;
}

static int hartley_norm_pts(const float *xs, const float *ys, int n, float *u,
                            float *v, float *cx_out, float *cy_out,
                            float *s_out)
{
    float cx = 0.0f, cy = 0.0f;
    for (int i = 0; i < n; i++) {
        cx += xs[i];
        cy += ys[i];
    }
    cx /= (float)n;
    cy /= (float)n;
    float md = 0.0f;
    for (int i = 0; i < n; i++) {
        const float dx = xs[i] - cx, dy = ys[i] - cy;
        md += sqrtf(dx * dx + dy * dy);
    }
    md /= (float)n;
    if (!(md > 1e-8f) || !isfinite(md)) return 0;
    const float s = 1.4142135623730950488f / md;
    for (int i = 0; i < n; i++) {
        u[i] = (xs[i] - cx) * s;
        v[i] = (ys[i] - cy) * s;
    }
    *cx_out = cx;
    *cy_out = cy;
    *s_out = s;
    return 1;
}

// 3x3 symmetric cyclic Jacobi eigendecomposition: A = V * diag(eval) * V^T
// Sorted descending eval[0] >= eval[1] >= eval[2].
static void sym_eig_3x3(const float a_in[6], float eval[3], float V[9])
{
    float A[3][3] = {{a_in[0], a_in[1], a_in[2]},
                     {a_in[1], a_in[3], a_in[4]},
                     {a_in[2], a_in[4], a_in[5]}};
    float Q[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    static const int pq[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sw = 0; sw < 15; sw++) {
        for (int k = 0; k < 3; k++) {
            const int p = pq[k][0], q = pq[k][1];
            const float apq = A[p][q];
            if (fabsf(apq) <= 1e-15f) continue;
            const float tau = (A[q][q] - A[p][p]) / (2.0f * apq);
            const float t = (tau >= 0.0f)
                                ? (1.0f / (tau + sqrtf(1.0f + tau * tau)))
                                : (-1.0f / (-tau + sqrtf(1.0f + tau * tau)));
            const float c = 1.0f / sqrtf(1.0f + t * t);
            const float s = t * c;
            const float app = A[p][p], aqq = A[q][q];
            A[p][p] = app - t * apq;
            A[q][q] = aqq + t * apq;
            A[p][q] = A[q][p] = 0.0f;
            const int r = 3 - p - q;
            const float arp = A[r][p], arq = A[r][q];
            A[r][p] = A[p][r] = c * arp - s * arq;
            A[r][q] = A[q][r] = s * arp + c * arq;
            for (int i = 0; i < 3; i++) {
                const float qip = Q[i][p], qiq = Q[i][q];
                Q[i][p] = c * qip - s * qiq;
                Q[i][q] = s * qip + c * qiq;
            }
        }
    }
    int ord[3] = {0, 1, 2};
    float ev[3] = {A[0][0], A[1][1], A[2][2]};
    if (ev[ord[0]] < ev[ord[1]]) {
        int t = ord[0]; ord[0] = ord[1]; ord[1] = t;
    }
    if (ev[ord[1]] < ev[ord[2]]) {
        int t = ord[1]; ord[1] = ord[2]; ord[2] = t;
    }
    if (ev[ord[0]] < ev[ord[1]]) {
        int t = ord[0]; ord[0] = ord[1]; ord[1] = t;
    }
    for (int j = 0; j < 3; j++) {
        eval[j] = fmaxf(ev[ord[j]], 0.0f);
        for (int i = 0; i < 3; i++) V[i * 3 + j] = Q[i][ord[j]];
    }
    // Ensure det(V) = +1 (SO(3))
    if (det_3x3(V) < 0.0f) {
        V[2] = -V[2];
        V[5] = -V[5];
        V[8] = -V[8];
    }
}

// Exact rank-2 SVD enforcement: F_r2 = F - (F * v2) * v2^T (det == 0!)
static int enforce_rank2_f(float F[9])
{
    float ft_f[6];
    ft_f[0] = F[0] * F[0] + F[3] * F[3] + F[6] * F[6];
    ft_f[1] = F[0] * F[1] + F[3] * F[4] + F[6] * F[7];
    ft_f[2] = F[0] * F[2] + F[3] * F[5] + F[6] * F[8];
    ft_f[3] = F[1] * F[1] + F[4] * F[4] + F[7] * F[7];
    ft_f[4] = F[1] * F[2] + F[4] * F[5] + F[7] * F[8];
    ft_f[5] = F[2] * F[2] + F[5] * F[5] + F[8] * F[8];
    float ev[3], V[9];
    sym_eig_3x3(ft_f, ev, V);
    if (!(ev[0] > 1e-18f) || !(ev[1] > 1e-18f)) return 0;
    const float v2[3] = {V[2], V[5], V[8]};
    const float fv2[3] = {F[0] * v2[0] + F[1] * v2[1] + F[2] * v2[2],
                          F[3] * v2[0] + F[4] * v2[1] + F[5] * v2[2],
                          F[6] * v2[0] + F[7] * v2[1] + F[8] * v2[2]};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            F[i * 3 + j] -= fv2[i] * v2[j];
        }
    }
    canonicalize_mat3(F);
    return 1;
}

static int solve_4pt_homography(const float x0[4], const float y0[4],
                                const float x1[4], const float y1[4],
                                float H_out[9], float Hinv_out[9])
{
    float u0[4], v0[4], u1[4], v1[4];
    float cx0, cy0, s0, cx1, cy1, s1;
    if (!hartley_norm_pts(x0, y0, 4, u0, v0, &cx0, &cy0, &s0) ||
        !hartley_norm_pts(x1, y1, 4, u1, v1, &cx1, &cy1, &s1)) {
        return 0;
    }
    // Reject near-collinear triples in normalized coordinates
    static const int tri[4][3] = {{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}};
    for (int t = 0; t < 4; t++) {
        int a = tri[t][0], b = tri[t][1], c = tri[t][2];
        float ar0 = fabsf((u0[b] - u0[a]) * (v0[c] - v0[a]) -
                          (v0[b] - v0[a]) * (u0[c] - u0[a]));
        float ar1 = fabsf((u1[b] - u1[a]) * (v1[c] - v1[a]) -
                          (v1[b] - v1[a]) * (u1[c] - u1[a]));
        if (ar0 < 1e-4f || ar1 < 1e-4f) return 0;
    }
    float A[8][9];
    for (int i = 0; i < 4; i++) {
        A[2 * i][0] = -u0[i]; A[2 * i][1] = -v0[i]; A[2 * i][2] = -1.0f;
        A[2 * i][3] = 0.0f;   A[2 * i][4] = 0.0f;   A[2 * i][5] = 0.0f;
        A[2 * i][6] = u1[i] * u0[i];
        A[2 * i][7] = u1[i] * v0[i];
        A[2 * i][8] = u1[i];
        A[2 * i + 1][0] = 0.0f;   A[2 * i + 1][1] = 0.0f;   A[2 * i + 1][2] = 0.0f;
        A[2 * i + 1][3] = -u0[i]; A[2 * i + 1][4] = -v0[i]; A[2 * i + 1][5] = -1.0f;
        A[2 * i + 1][6] = v1[i] * u0[i];
        A[2 * i + 1][7] = v1[i] * v0[i];
        A[2 * i + 1][8] = v1[i];
    }
    float Hn[9];
    if (!nullspace_nx9(A, 8, Hn, NULL)) return 0;
    // Denormalize: H = T1^{-1} * Hn * T0
    const float inv_s1 = 1.0f / s1;
    // First M = Hn * T0
    float M[9];
    for (int r = 0; r < 3; r++) {
        const float h0 = Hn[r * 3 + 0], h1 = Hn[r * 3 + 1], h2 = Hn[r * 3 + 2];
        M[r * 3 + 0] = h0 * s0;
        M[r * 3 + 1] = h1 * s0;
        M[r * 3 + 2] = -h0 * s0 * cx0 - h1 * s0 * cy0 + h2;
    }
    for (int c = 0; c < 3; c++) {
        const float m0 = M[0 * 3 + c], m1 = M[1 * 3 + c], m2 = M[2 * 3 + c];
        H_out[0 * 3 + c] = m0 * inv_s1 + cx1 * m2;
        H_out[1 * 3 + c] = m1 * inv_s1 + cy1 * m2;
        H_out[2 * 3 + c] = m2;
    }
    canonicalize_mat3(H_out);
    if (!invert_3x3(H_out, Hinv_out)) return 0;
    return 1;
}

static void denorm_f_mat(const float Fn[9], float cx0, float cy0, float s0,
                         float cx1, float cy1, float s1, float F_out[9])
{
    // F = T1^T * Fn * T0
    float M[9];
    for (int r = 0; r < 3; r++) {
        const float f0 = Fn[r * 3 + 0], f1 = Fn[r * 3 + 1], f2 = Fn[r * 3 + 2];
        M[r * 3 + 0] = f0 * s0;
        M[r * 3 + 1] = f1 * s0;
        M[r * 3 + 2] = -f0 * s0 * cx0 - f1 * s0 * cy0 + f2;
    }
    for (int c = 0; c < 3; c++) {
        const float m0 = M[0 * 3 + c], m1 = M[1 * 3 + c], m2 = M[2 * 3 + c];
        F_out[0 * 3 + c] = s1 * m0;
        F_out[1 * 3 + c] = s1 * m1;
        F_out[2 * 3 + c] = -s1 * cx1 * m0 - s1 * cy1 * m1 + m2;
    }
}

static int solve_8pt_fundamental(const float x0[8], const float y0[8],
                                 const float x1[8], const float y1[8],
                                 float F_out[9])
{
    float u0[8], v0[8], u1[8], v1[8];
    float cx0, cy0, s0, cx1, cy1, s1;
    if (!hartley_norm_pts(x0, y0, 8, u0, v0, &cx0, &cy0, &s0) ||
        !hartley_norm_pts(x1, y1, 8, u1, v1, &cx1, &cy1, &s1)) {
        return 0;
    }
    float A[8][9];
    for (int i = 0; i < 8; i++) {
        A[i][0] = u1[i] * u0[i]; A[i][1] = u1[i] * v0[i]; A[i][2] = u1[i];
        A[i][3] = v1[i] * u0[i]; A[i][4] = v1[i] * v0[i]; A[i][5] = v1[i];
        A[i][6] = u0[i];         A[i][7] = v0[i];         A[i][8] = 1.0f;
    }
    float Fn[9];
    if (!nullspace_nx9(A, 8, Fn, NULL)) return 0;
    if (!enforce_rank2_f(Fn)) return 0;
    denorm_f_mat(Fn, cx0, cy0, s0, cx1, cy1, s1, F_out);
    canonicalize_mat3(F_out);
    return 1;
}

static int solve_cubic_real(double a, double b, double c, double d,
                            double roots[3])
{
    if (fabs(a) < 1e-12) {
        if (fabs(b) < 1e-12) {
            if (fabs(c) < 1e-12) return 0;
            roots[0] = -d / c;
            return 1;
        }
        double disc = c * c - 4.0 * b * d;
        if (disc < 0.0) return 0;
        double sd = sqrt(disc);
        roots[0] = (-c - sd) / (2.0 * b);
        roots[1] = (-c + sd) / (2.0 * b);
        return (disc > 0.0) ? 2 : 1;
    }
    double p = b / a, q = c / a, r = d / a;
    double p3 = p / 3.0;
    double Q = (p * p - 3.0 * q) / 9.0;
    double R = (2.0 * p * p * p - 9.0 * p * q + 27.0 * r) / 54.0;
    double D = R * R - Q * Q * Q;
    if (D <= 0.0 && Q > 0.0) {
        double sq = sqrt(Q);
        double arg = R / (sq * sq * sq);
        if (arg < -1.0) arg = -1.0;
        if (arg > 1.0) arg = 1.0;
        double th = acos(arg);
        const double two_pi = 6.28318530717958647692;
        roots[0] = -2.0 * sq * cos(th / 3.0) - p3;
        roots[1] = -2.0 * sq * cos((th + two_pi) / 3.0) - p3;
        roots[2] = -2.0 * sq * cos((th - two_pi) / 3.0) - p3;
        return 3;
    }
    double sd = sqrt(D > 0.0 ? D : 0.0);
    double s_val = cbrt(-R + sd);
    double t_val = cbrt(-R - sd);
    roots[0] = s_val + t_val - p3;
    return 1;
}

static int solve_7pt_fundamental(const float x0[7], const float y0[7],
                                 const float x1[7], const float y1[7],
                                 float F_cands[3][9])
{
    float u0[7], v0[7], u1[7], v1[7];
    float cx0, cy0, s0, cx1, cy1, s1;
    if (!hartley_norm_pts(x0, y0, 7, u0, v0, &cx0, &cy0, &s0) ||
        !hartley_norm_pts(x1, y1, 7, u1, v1, &cx1, &cy1, &s1)) {
        return 0;
    }
    float A[8][9];
    memset(A, 0, sizeof A);
    for (int i = 0; i < 7; i++) {
        A[i][0] = u1[i] * u0[i]; A[i][1] = u1[i] * v0[i]; A[i][2] = u1[i];
        A[i][3] = v1[i] * u0[i]; A[i][4] = v1[i] * v0[i]; A[i][5] = v1[i];
        A[i][6] = u0[i];         A[i][7] = v0[i];         A[i][8] = 1.0f;
    }
    float F1[9], F2[9];
    if (!nullspace_nx9(A, 7, F1, F2)) return 0;
    // Cubic polynomial P(t) = det(t * F1 + (1 - t) * F2) = det(F2 + t * D), D = F1 - F2
    // Evaluate at t = 0, 1, -1, 2 to recover exact coefficients c3 t^3 + c2 t^2 + c1 t + c0!
    double vals[4];
    const double ts[4] = {0.0, 1.0, -1.0, 2.0};
    for (int k = 0; k < 4; k++) {
        float M[9];
        float tf = (float)ts[k], om = 1.0f - tf;
        for (int i = 0; i < 9; i++) M[i] = tf * F1[i] + om * F2[i];
        vals[k] = (double)det_3x3(M);
    }
    // P(0) = c0
    // P(1) - P(0) = c3 + c2 + c1
    // P(-1) - P(0) = -c3 + c2 - c1 => c2 = 0.5*(P(1)+P(-1)) - P(0)
    // P(2) - P(0) = 8*c3 + 4*c2 + 2*c1 => 6*c3 = (P(2)-P(0)) - 2*(P(1)-P(0)) - 2*c2
    const double c0 = vals[0];
    const double c2 = 0.5 * (vals[1] + vals[2]) - c0;
    const double c3 = ((vals[3] - c0) - 2.0 * (vals[1] - c0) - 2.0 * c2) / 6.0;
    const double c1 = (vals[1] - c0) - c3 - c2;

    double roots[3];
    int nr = solve_cubic_real(c3, c2, c1, c0, roots);
    int out_n = 0;
    for (int r = 0; r < nr; r++) {
        if (!isfinite(roots[r])) continue;
        float tf = (float)roots[r], om = 1.0f - tf;
        float Fn[9];
        for (int i = 0; i < 9; i++) Fn[i] = tf * F1[i] + om * F2[i];
        if (!enforce_rank2_f(Fn)) continue;
        denorm_f_mat(Fn, cx0, cy0, s0, cx1, cy1, s1, F_cands[out_n]);
        canonicalize_mat3(F_cands[out_n]);
        out_n++;
    }
    return out_n;
}

typedef struct ransac_best {
    int valid;
    uint32_t inliers;
    float cost;
    uint32_t hyp_idx;
    float model[9];
} ransac_best;

static inline int ransac_better(const ransac_best *a, const ransac_best *b)
{
    if (!a->valid) return 0;
    if (!b->valid) return 1;
    if (a->cost != b->cost) return a->cost < b->cost;
    if (a->inliers != b->inliers) return a->inliers > b->inliers;
    return a->hyp_idx < b->hyp_idx;
}

static void score_homography_neon(const float H[9], const float Hi[9],
                                  const float *px, const float *py,
                                  const float *qx, const float *qy,
                                  uint32_t n_corr, float t2,
                                  uint32_t *inl_out, float *cost_out)
{
    const float32x4_t h0 = vdupq_n_f32(H[0]), h1 = vdupq_n_f32(H[1]),
                      h2 = vdupq_n_f32(H[2]);
    const float32x4_t h3 = vdupq_n_f32(H[3]), h4 = vdupq_n_f32(H[4]),
                      h5 = vdupq_n_f32(H[5]);
    const float32x4_t h6 = vdupq_n_f32(H[6]), h7 = vdupq_n_f32(H[7]),
                      h8 = vdupq_n_f32(H[8]);
    const float32x4_t i0 = vdupq_n_f32(Hi[0]), i1 = vdupq_n_f32(Hi[1]),
                      i2 = vdupq_n_f32(Hi[2]);
    const float32x4_t i3 = vdupq_n_f32(Hi[3]), i4 = vdupq_n_f32(Hi[4]),
                      i5 = vdupq_n_f32(Hi[5]);
    const float32x4_t i6 = vdupq_n_f32(Hi[6]), i7 = vdupq_n_f32(Hi[7]),
                      i8 = vdupq_n_f32(Hi[8]);
    const float32x4_t vt2 = vdupq_n_f32(t2);
    const float32x4_t veps = vdupq_n_f32(1e-8f);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const uint32x4_t uone = vdupq_n_u32(1u);

    uint32x4_t vinl = vdupq_n_u32(0u);
    float32x4_t vcost = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 4u <= n_corr; k += 4u) {
        float32x4_t x = vld1q_f32(px + k), y = vld1q_f32(py + k);
        float32x4_t xp = vld1q_f32(qx + k), yp = vld1q_f32(qy + k);
        float32x4_t w1 = vfmaq_f32(vfmaq_f32(h8, h6, x), h7, y);
        float32x4_t w0 = vfmaq_f32(vfmaq_f32(i8, i6, xp), i7, yp);
        uint32x4_t ok =
            vandq_u32(vcgtq_f32(vabsq_f32(w1), veps),
                      vcgtq_f32(vabsq_f32(w0), veps));
        float32x4_t iw1 = vdivq_f32(vone, vbslq_f32(ok, w1, vone));
        float32x4_t iw0 = vdivq_f32(vone, vbslq_f32(ok, w0, vone));
        float32x4_t dx1 =
            vsubq_f32(vmulq_f32(vfmaq_f32(vfmaq_f32(h2, h0, x), h1, y), iw1),
                      xp);
        float32x4_t dy1 =
            vsubq_f32(vmulq_f32(vfmaq_f32(vfmaq_f32(h5, h3, x), h4, y), iw1),
                      yp);
        float32x4_t dx0 =
            vsubq_f32(vmulq_f32(vfmaq_f32(vfmaq_f32(i2, i0, xp), i1, yp), iw0),
                      x);
        float32x4_t dy0 =
            vsubq_f32(vmulq_f32(vfmaq_f32(vfmaq_f32(i5, i3, xp), i4, yp), iw0),
                      y);
        float32x4_t e2 =
            vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(dx1, dx1), dy1, dy1), dx0,
                                dx0),
                      dy0, dy0);
        uint32x4_t inl = vandq_u32(ok, vcleq_f32(e2, vt2));
        vinl = vaddq_u32(vinl, vandq_u32(inl, uone));
        vcost = vaddq_f32(vcost, vbslq_f32(inl, e2, vt2));
    }
    uint32_t inl_s = vaddvq_u32(vinl);
    double cost_s = (double)vaddvq_f32(vcost);
    for (; k < n_corr; k++) {
        const float x = px[k], y = py[k], xp = qx[k], yp = qy[k];
        const float w1 = H[6] * x + H[7] * y + H[8];
        const float w0 = Hi[6] * xp + Hi[7] * yp + Hi[8];
        if (fabsf(w1) > 1e-8f && fabsf(w0) > 1e-8f) {
            const float dx1 = (H[0] * x + H[1] * y + H[2]) / w1 - xp;
            const float dy1 = (H[3] * x + H[4] * y + H[5]) / w1 - yp;
            const float dx0 = (Hi[0] * xp + Hi[1] * yp + Hi[2]) / w0 - x;
            const float dy0 = (Hi[3] * xp + Hi[4] * yp + Hi[5]) / w0 - y;
            const float e2 = dx1 * dx1 + dy1 * dy1 + dx0 * dx0 + dy0 * dy0;
            if (e2 <= t2) {
                inl_s++;
                cost_s += (double)e2;
                continue;
            }
        }
        cost_s += (double)t2;
    }
    *inl_out = inl_s;
    *cost_out = (float)cost_s;
}

static void score_fundamental_neon(const float F[9], const float *px,
                                   const float *py, const float *qx,
                                   const float *qy, uint32_t n_corr, float t2,
                                   uint32_t *inl_out, float *cost_out)
{
    const float32x4_t f0 = vdupq_n_f32(F[0]), f1 = vdupq_n_f32(F[1]),
                      f2 = vdupq_n_f32(F[2]);
    const float32x4_t f3 = vdupq_n_f32(F[3]), f4 = vdupq_n_f32(F[4]),
                      f5 = vdupq_n_f32(F[5]);
    const float32x4_t f6 = vdupq_n_f32(F[6]), f7 = vdupq_n_f32(F[7]),
                      f8 = vdupq_n_f32(F[8]);
    const float32x4_t vt2 = vdupq_n_f32(t2);
    const float32x4_t veps = vdupq_n_f32(1e-18f);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const uint32x4_t uone = vdupq_n_u32(1u);

    uint32x4_t vinl = vdupq_n_u32(0u);
    float32x4_t vcost = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 4u <= n_corr; k += 4u) {
        float32x4_t x = vld1q_f32(px + k), y = vld1q_f32(py + k);
        float32x4_t xp = vld1q_f32(qx + k), yp = vld1q_f32(qy + k);
        float32x4_t fx0 = vfmaq_f32(vfmaq_f32(f2, f0, x), f1, y);
        float32x4_t fx1 = vfmaq_f32(vfmaq_f32(f5, f3, x), f4, y);
        float32x4_t fx2 = vfmaq_f32(vfmaq_f32(f8, f6, x), f7, y);
        float32x4_t ftx0 = vfmaq_f32(vfmaq_f32(f6, f0, xp), f3, yp);
        float32x4_t ftx1 = vfmaq_f32(vfmaq_f32(f7, f1, xp), f4, yp);
        float32x4_t num = vfmaq_f32(vfmaq_f32(fx2, fx0, xp), fx1, yp);
        float32x4_t den =
            vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(fx0, fx0), fx1, fx1), ftx0,
                                ftx0),
                      ftx1, ftx1);
        uint32x4_t ok = vcgtq_f32(den, veps);
        float32x4_t sden = vbslq_f32(ok, den, vone);
        float32x4_t e2 = vdivq_f32(vmulq_f32(num, num), sden);
        uint32x4_t inl = vandq_u32(ok, vcleq_f32(e2, vt2));
        vinl = vaddq_u32(vinl, vandq_u32(inl, uone));
        vcost = vaddq_f32(vcost, vbslq_f32(inl, e2, vt2));
    }
    uint32_t inl_s = vaddvq_u32(vinl);
    double cost_s = (double)vaddvq_f32(vcost);
    for (; k < n_corr; k++) {
        const float x = px[k], y = py[k], xp = qx[k], yp = qy[k];
        const float fx0 = F[0] * x + F[1] * y + F[2];
        const float fx1 = F[3] * x + F[4] * y + F[5];
        const float fx2 = F[6] * x + F[7] * y + F[8];
        const float ftx0 = F[0] * xp + F[3] * yp + F[6];
        const float ftx1 = F[1] * xp + F[4] * yp + F[7];
        const float num = xp * fx0 + yp * fx1 + fx2;
        const float den = fx0 * fx0 + fx1 * fx1 + ftx0 * ftx0 + ftx1 * ftx1;
        if (den > 1e-18f) {
            const float e2 = (num * num) / den;
            if (e2 <= t2) {
                inl_s++;
                cost_s += (double)e2;
                continue;
            }
        }
        cost_s += (double)t2;
    }
    *inl_out = inl_s;
    *cost_out = (float)cost_s;
}

typedef struct ransac_job_ctx {
    const bm_vision_ransac_desc *desc;
    const float *px, *py, *qx, *qy;
    uint32_t h_start, h_end, parts;
    int is_fundamental;
    ransac_best part_best[BM_VISION_MAX_THREADS];
} ransac_job_ctx;

static void ransac_hyp_worker(void *vctx, uint32_t tid)
{
    ransac_job_ctx *c = (ransac_job_ctx *)vctx;
    const uint32_t total = c->h_end - c->h_start;
    const uint32_t h0 =
        c->h_start + (uint32_t)(((uint64_t)total * tid) / c->parts);
    const uint32_t h1 =
        c->h_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / c->parts);
    const uint32_t n_corr = c->desc->n_corr;
    const float t2 = c->desc->inlier_thresh * c->desc->inlier_thresh;
    const uint64_t seed = c->desc->seed;
    const int is_7pt =
        c->is_fundamental && ((c->desc->flags & BM_VISION_RANSAC_F_7PT) != 0u);
    const uint32_t tag = c->is_fundamental ? (is_7pt ? 3u : 2u) : 1u;

    ransac_best best;
    memset(&best, 0, sizeof best);

    for (uint32_t h = h0; h < h1; h++) {
        if (!c->is_fundamental) {
            uint32_t idx[4];
            philox_sample_distinct(h, tag, seed, n_corr, 4u, idx);
            float sx0[4], sy0[4], sx1[4], sy1[4];
            for (int i = 0; i < 4; i++) {
                sx0[i] = c->px[idx[i]]; sy0[i] = c->py[idx[i]];
                sx1[i] = c->qx[idx[i]]; sy1[i] = c->qy[idx[i]];
            }
            float H[9], Hi[9];
            if (!solve_4pt_homography(sx0, sy0, sx1, sy1, H, Hi)) continue;
            uint32_t inl = 0u;
            float cost = 0.0f;
            score_homography_neon(H, Hi, c->px, c->py, c->qx, c->qy, n_corr, t2,
                                  &inl, &cost);
            ransac_best cur = {1, inl, cost, h, {0}};
            memcpy(cur.model, H, 9u * sizeof(float));
            if (ransac_better(&cur, &best)) best = cur;
        } else if (!is_7pt) {
            uint32_t idx[8];
            philox_sample_distinct(h, tag, seed, n_corr, 8u, idx);
            float sx0[8], sy0[8], sx1[8], sy1[8];
            for (int i = 0; i < 8; i++) {
                sx0[i] = c->px[idx[i]]; sy0[i] = c->py[idx[i]];
                sx1[i] = c->qx[idx[i]]; sy1[i] = c->qy[idx[i]];
            }
            float F[9];
            if (!solve_8pt_fundamental(sx0, sy0, sx1, sy1, F)) continue;
            uint32_t inl = 0u;
            float cost = 0.0f;
            score_fundamental_neon(F, c->px, c->py, c->qx, c->qy, n_corr, t2,
                                   &inl, &cost);
            ransac_best cur = {1, inl, cost, h, {0}};
            memcpy(cur.model, F, 9u * sizeof(float));
            if (ransac_better(&cur, &best)) best = cur;
        } else {
            uint32_t idx[7];
            philox_sample_distinct(h, tag, seed, n_corr, 7u, idx);
            float sx0[7], sy0[7], sx1[7], sy1[7];
            for (int i = 0; i < 7; i++) {
                sx0[i] = c->px[idx[i]]; sy0[i] = c->py[idx[i]];
                sx1[i] = c->qx[idx[i]]; sy1[i] = c->qy[idx[i]];
            }
            float cands[3][9];
            int nc = solve_7pt_fundamental(sx0, sy0, sx1, sy1, cands);
            for (int r = 0; r < nc; r++) {
                uint32_t inl = 0u;
                float cost = 0.0f;
                score_fundamental_neon(cands[r], c->px, c->py, c->qx, c->qy,
                                       n_corr, t2, &inl, &cost);
                ransac_best cur = {1, inl, cost, h, {0}};
                memcpy(cur.model, cands[r], 9u * sizeof(float));
                if (ransac_better(&cur, &best)) best = cur;
            }
        }
    }
    c->part_best[tid] = best;
}

static int solve_sym_damped_d(int dim, const double *A_in, const double *b,
                              double lambda, double *x)
{
    double L[8][8];
    memset(L, 0, sizeof L);
    int idx = 0;
    for (int i = 0; i < dim; i++) {
        for (int j = i; j < dim; j++) {
            double v = A_in[idx++];
            if (i == j) v += lambda * (v > 1e-6 ? v : 1e-6);
            L[j][i] = v;
        }
    }
    for (int j = 0; j < dim; j++) {
        double s = L[j][j];
        for (int k = 0; k < j; k++) s -= L[j][k] * L[j][k];
        if (!(s > 1e-18) || !isfinite(s)) return 0;
        double d = sqrt(s);
        L[j][j] = d;
        for (int i = j + 1; i < dim; i++) {
            double t = L[i][j];
            for (int k = 0; k < j; k++) t -= L[i][k] * L[j][k];
            L[i][j] = t / d;
        }
    }
    double y[8];
    for (int i = 0; i < dim; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = dim - 1; i >= 0; i--) {
        double s = y[i];
        for (int k = i + 1; k < dim; k++) s -= L[k][i] * x[k];
        x[i] = s / L[i][i];
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

static void rodrigues_3x3_d(const double w[3], double R[9])
{
    const double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    double s_coef, c_coef;
    if (th2 < 1e-12) {
        s_coef = 1.0 - th2 / 6.0;
        c_coef = 0.5 - th2 / 24.0;
    } else {
        const double th = sqrt(th2);
        s_coef = sin(th) / th;
        c_coef = (1.0 - cos(th)) / th2;
    }
    const double wx = w[0], wy = w[1], wz = w[2];
    R[0] = 1.0 - c_coef * (wy * wy + wz * wz);
    R[1] = -s_coef * wz + c_coef * wx * wy;
    R[2] = s_coef * wy + c_coef * wx * wz;
    R[3] = s_coef * wz + c_coef * wx * wy;
    R[4] = 1.0 - c_coef * (wx * wx + wz * wz);
    R[5] = -s_coef * wx + c_coef * wy * wz;
    R[6] = -s_coef * wy + c_coef * wx * wz;
    R[7] = s_coef * wx + c_coef * wy * wz;
    R[8] = 1.0 - c_coef * (wx * wx + wy * wy);
}

static void mat3_mul_d(const double A[9], const double B[9], double C[9])
{
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            C[i * 3 + j] = A[i * 3 + 0] * B[0 * 3 + j] +
                           A[i * 3 + 1] * B[1 * 3 + j] +
                           A[i * 3 + 2] * B[2 * 3 + j];
        }
    }
}

// Compute exact rank-2 SVD F = U * diag(cos(phi), sin(phi), 0) * V^T with
// U, V in SO(3).
static int svd_rank2_so3_d(const float F_in[9], double U[9], double V[9],
                           double *phi_out)
{
    float ft_f[6];
    ft_f[0] = F_in[0] * F_in[0] + F_in[3] * F_in[3] + F_in[6] * F_in[6];
    ft_f[1] = F_in[0] * F_in[1] + F_in[3] * F_in[4] + F_in[6] * F_in[7];
    ft_f[2] = F_in[0] * F_in[2] + F_in[3] * F_in[5] + F_in[6] * F_in[8];
    ft_f[3] = F_in[1] * F_in[1] + F_in[4] * F_in[4] + F_in[7] * F_in[7];
    ft_f[4] = F_in[1] * F_in[2] + F_in[4] * F_in[5] + F_in[7] * F_in[8];
    ft_f[5] = F_in[2] * F_in[2] + F_in[5] * F_in[5] + F_in[8] * F_in[8];
    float ev[3], Vf[9];
    sym_eig_3x3(ft_f, ev, Vf);
    if (!(ev[0] > 1e-18f) || !(ev[1] > 1e-18f)) return 0;
    for (int i = 0; i < 9; i++) V[i] = (double)Vf[i];

    double u0[3] = {0}, u1[3] = {0};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            u0[i] += (double)F_in[i * 3 + j] * V[j * 3 + 0];
            u1[i] += (double)F_in[i * 3 + j] * V[j * 3 + 1];
        }
    }
    double s0 = sqrt(u0[0] * u0[0] + u0[1] * u0[1] + u0[2] * u0[2]);
    if (!(s0 > 1e-12)) return 0;
    for (int i = 0; i < 3; i++) u0[i] /= s0;
    double dot01 = u0[0] * u1[0] + u0[1] * u1[1] + u0[2] * u1[2];
    for (int i = 0; i < 3; i++) u1[i] -= dot01 * u0[i];
    double s1 = sqrt(u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]);
    if (!(s1 > 1e-12)) return 0;
    for (int i = 0; i < 3; i++) u1[i] /= s1;
    // u2 = u0 x u1 so det(U) == +1!
    double u2[3] = {u0[1] * u1[2] - u0[2] * u1[1],
                    u0[2] * u1[0] - u0[0] * u1[2],
                    u0[0] * u1[1] - u0[1] * u1[0]};
    for (int i = 0; i < 3; i++) {
        U[i * 3 + 0] = u0[i];
        U[i * 3 + 1] = u1[i];
        U[i * 3 + 2] = u2[i];
    }
    *phi_out = atan2(s1, s0);
    return 1;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_vision_ransac_homography_lm_f32(
    const bm_vision_ransac_desc *desc, const float *pts0, const float *pts1,
    const float h_init[9], float h_out[9], uint32_t *inlier_mask_out,
    uint32_t *n_inliers_out, uint32_t *lm_iters_out, double *refined_cost_out)
{
    const uint32_t n = desc->n_corr;
    const float t2 = desc->inlier_thresh * desc->inlier_thresh;
    float H[9], Hi[9];
    memcpy(H, h_init, 9u * sizeof(float));
    canonicalize_mat3(H);
    if (!invert_3x3(H, Hi)) return BM_ERR_RANGE;

    // Identify fixed RANSAC inlier set for smooth monotone LM refinement
    uint8_t *inl_flag = (uint8_t *)malloc(n);
    if (inl_flag == NULL) return BM_ERR_MEMORY;
    uint32_t n_init_inl = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        const float x = pts0[2u * i], y = pts0[2u * i + 1u];
        const float xp = pts1[2u * i], yp = pts1[2u * i + 1u];
        const float w1 = H[6] * x + H[7] * y + H[8];
        const float w0 = Hi[6] * xp + Hi[7] * yp + Hi[8];
        int ok = 0;
        if (fabsf(w1) > 1e-8f && fabsf(w0) > 1e-8f) {
            const float dx1 = (H[0] * x + H[1] * y + H[2]) / w1 - xp;
            const float dy1 = (H[3] * x + H[4] * y + H[5]) / w1 - yp;
            const float dx0 = (Hi[0] * xp + Hi[1] * yp + Hi[2]) / w0 - x;
            const float dy0 = (Hi[3] * xp + Hi[4] * yp + Hi[5]) / w0 - y;
            if (dx1 * dx1 + dy1 * dy1 + dx0 * dx0 + dy0 * dy0 <= t2) ok = 1;
        }
        inl_flag[i] = (uint8_t)ok;
        n_init_inl += (uint32_t)ok;
    }

    uint32_t iters_done = 0u;
    double lam =
        (desc->lm_lambda > 0.0f) ? (double)desc->lm_lambda
                                 : (double)VISION_DEFAULT_LM_LAMBDA;

    if (desc->lm_max_iters > 0u && n_init_inl >= 4u) {
        double Hd[9];
        for (int i = 0; i < 9; i++) Hd[i] = (double)H[i];
        int k_fix = 0;
        for (int i = 1; i < 9; i++) {
            if (fabs(Hd[i]) > fabs(Hd[k_fix])) k_fix = i;
        }
        int free_idx[8];
        for (int i = 0, p = 0; i < 9; i++) {
            if (i != k_fix) free_idx[p++] = i;
        }

        double cur_cost = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            if (!inl_flag[i]) continue;
            const double x = pts0[2u * i], y = pts0[2u * i + 1u];
            const double xp = pts1[2u * i], yp = pts1[2u * i + 1u];
            const double w = Hd[6] * x + Hd[7] * y + Hd[8];
            if (fabs(w) <= 1e-12) continue;
            const double rx = (Hd[0] * x + Hd[1] * y + Hd[2]) / w - xp;
            const double ry = (Hd[3] * x + Hd[4] * y + Hd[5]) / w - yp;
            cur_cost += 0.5 * (rx * rx + ry * ry);
        }

        for (uint32_t it = 0u; it < desc->lm_max_iters; it++) {
            double JtJ[36], neg_g[8];
            memset(JtJ, 0, sizeof JtJ);
            memset(neg_g, 0, sizeof neg_g);
            for (uint32_t i = 0u; i < n; i++) {
                if (!inl_flag[i]) continue;
                const double x = pts0[2u * i], y = pts0[2u * i + 1u];
                const double xp = pts1[2u * i], yp = pts1[2u * i + 1u];
                const double w = Hd[6] * x + Hd[7] * y + Hd[8];
                if (fabs(w) <= 1e-12) continue;
                const double iw = 1.0 / w;
                const double xh = (Hd[0] * x + Hd[1] * y + Hd[2]) * iw;
                const double yh = (Hd[3] * x + Hd[4] * y + Hd[5]) * iw;
                const double rx = xh - xp, ry = yh - yp;
                const double jx9[9] = {x * iw,  y * iw,  iw,
                                       0.0,     0.0,     0.0,
                                       -xh * x * iw, -xh * y * iw, -xh * iw};
                const double jy9[9] = {0.0,     0.0,     0.0,
                                       x * iw,  y * iw,  iw,
                                       -yh * x * iw, -yh * y * iw, -yh * iw};
                double jx[8], jy[8];
                for (int a = 0; a < 8; a++) {
                    jx[a] = jx9[free_idx[a]];
                    jy[a] = jy9[free_idx[a]];
                    neg_g[a] -= (jx[a] * rx + jy[a] * ry);
                }
                int p = 0;
                for (int a = 0; a < 8; a++) {
                    for (int b = a; b < 8; b++) {
                        JtJ[p++] += jx[a] * jx[b] + jy[a] * jy[b];
                    }
                }
            }
            double delta[8];
            if (!solve_sym_damped_d(8, JtJ, neg_g, lam, delta)) {
                lam *= 10.0;
                if (lam > 1e12) break;
                continue;
            }
            double Hc[9];
            memcpy(Hc, Hd, sizeof Hc);
            double dnorm2 = 0.0;
            for (int a = 0; a < 8; a++) {
                Hc[free_idx[a]] += delta[a];
                dnorm2 += delta[a] * delta[a];
            }
            double cand_cost = 0.0;
            int valid_c = 1;
            for (uint32_t i = 0u; i < n; i++) {
                if (!inl_flag[i]) continue;
                const double x = pts0[2u * i], y = pts0[2u * i + 1u];
                const double xp = pts1[2u * i], yp = pts1[2u * i + 1u];
                const double w = Hc[6] * x + Hc[7] * y + Hc[8];
                if (fabs(w) <= 1e-12 || !isfinite(w)) {
                    valid_c = 0;
                    break;
                }
                const double rx = (Hc[0] * x + Hc[1] * y + Hc[2]) / w - xp;
                const double ry = (Hc[3] * x + Hc[4] * y + Hc[5]) / w - yp;
                cand_cost += 0.5 * (rx * rx + ry * ry);
            }
            iters_done++;
            if (valid_c && isfinite(cand_cost) && cand_cost < cur_cost) {
                memcpy(Hd, Hc, sizeof Hd);
                const double rel = (cur_cost - cand_cost) / (cur_cost + 1e-12);
                cur_cost = cand_cost;
                lam = fmax(lam * 0.3, 1e-12);
                if (rel < 1e-9 || dnorm2 < 1e-18) break;
            } else {
                lam *= 5.0;
                if (lam > 1e12) break;
            }
        }
        float H_ref[9], Hi_ref[9];
        for (int i = 0; i < 9; i++) H_ref[i] = (float)Hd[i];
        canonicalize_mat3(H_ref);
        if (invert_3x3(H_ref, Hi_ref)) {
            memcpy(H, H_ref, sizeof H);
            memcpy(Hi, Hi_ref, sizeof Hi);
        }
    }

    free(inl_flag);
    memcpy(h_out, H, 9u * sizeof(float));

    // Final inlier mask & MSAC cost on output model H
    uint32_t final_inl = 0u;
    double final_cost = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        const float x = pts0[2u * i], y = pts0[2u * i + 1u];
        const float xp = pts1[2u * i], yp = pts1[2u * i + 1u];
        const float w1 = H[6] * x + H[7] * y + H[8];
        const float w0 = Hi[6] * xp + Hi[7] * yp + Hi[8];
        int ok = 0;
        float e2 = t2;
        if (fabsf(w1) > 1e-8f && fabsf(w0) > 1e-8f) {
            const float dx1 = (H[0] * x + H[1] * y + H[2]) / w1 - xp;
            const float dy1 = (H[3] * x + H[4] * y + H[5]) / w1 - yp;
            const float dx0 = (Hi[0] * xp + Hi[1] * yp + Hi[2]) / w0 - x;
            const float dy0 = (Hi[3] * xp + Hi[4] * yp + Hi[5]) / w0 - y;
            e2 = dx1 * dx1 + dy1 * dy1 + dx0 * dx0 + dy0 * dy0;
            if (e2 <= t2) ok = 1;
        }
        if (inlier_mask_out != NULL) inlier_mask_out[i] = ok ? 1u : 0u;
        if (ok) {
            final_inl++;
            final_cost += (double)e2;
        } else {
            final_cost += (double)t2;
        }
    }
    if (n_inliers_out) *n_inliers_out = final_inl;
    if (lm_iters_out) *lm_iters_out = iters_done;
    if (refined_cost_out) *refined_cost_out = final_cost;
    return BM_OK;
}

static void norm_f_mat_d(const double F[9], double cx0, double cy0, double s0,
                         double cx1, double cy1, double s1, double Fn[9])
{
    // Fn = T1^{-T} * F * T0^{-1}
    // T0^{-1} = [1/s0, 0, cx0; 0, 1/s0, cy0; 0, 0, 1]
    // T1^{-T} = [1/s1, 0, 0; 0, 1/s1, 0; cx1, cy1, 1]
    const double is0 = 1.0 / s0, is1 = 1.0 / s1;
    double M[9];
    for (int r = 0; r < 3; r++) {
        const double f0 = F[r * 3 + 0], f1 = F[r * 3 + 1], f2 = F[r * 3 + 2];
        M[r * 3 + 0] = f0 * is0;
        M[r * 3 + 1] = f1 * is0;
        M[r * 3 + 2] = f0 * cx0 + f1 * cy0 + f2;
    }
    for (int c = 0; c < 3; c++) {
        const double m0 = M[0 * 3 + c], m1 = M[1 * 3 + c], m2 = M[2 * 3 + c];
        Fn[0 * 3 + c] = m0 * is1;
        Fn[1 * 3 + c] = m1 * is1;
        Fn[2 * 3 + c] = cx1 * m0 + cy1 * m1 + m2;
    }
}

static void denorm_f_mat_d(const double Fn[9], double cx0, double cy0,
                           double s0, double cx1, double cy1, double s1,
                           double F[9])
{
    // F = T1^T * Fn * T0
    double M[9];
    for (int r = 0; r < 3; r++) {
        const double f0 = Fn[r * 3 + 0], f1 = Fn[r * 3 + 1], f2 = Fn[r * 3 + 2];
        M[r * 3 + 0] = f0 * s0;
        M[r * 3 + 1] = f1 * s0;
        M[r * 3 + 2] = -f0 * s0 * cx0 - f1 * s0 * cy0 + f2;
    }
    for (int c = 0; c < 3; c++) {
        const double m0 = M[0 * 3 + c], m1 = M[1 * 3 + c], m2 = M[2 * 3 + c];
        F[0 * 3 + c] = s1 * m0;
        F[1 * 3 + c] = s1 * m1;
        F[2 * 3 + c] = -s1 * cx1 * m0 - s1 * cy1 * m1 + m2;
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_vision_ransac_fundamental_lm_f32(
    const bm_vision_ransac_desc *desc, const float *pts0, const float *pts1,
    const float f_init[9], float f_out[9], uint32_t *inlier_mask_out,
    uint32_t *n_inliers_out, uint32_t *lm_iters_out, double *refined_cost_out)
{
    const uint32_t n = desc->n_corr;
    const float t2 = desc->inlier_thresh * desc->inlier_thresh;
    float F[9];
    memcpy(F, f_init, 9u * sizeof(float));
    canonicalize_mat3(F);

    uint8_t *inl_flag = (uint8_t *)malloc(n);
    if (inl_flag == NULL) return BM_ERR_MEMORY;
    uint32_t n_init_inl = 0u;
    double cx0 = 0.0, cy0 = 0.0, cx1 = 0.0, cy1 = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        const float x = pts0[2u * i], y = pts0[2u * i + 1u];
        const float xp = pts1[2u * i], yp = pts1[2u * i + 1u];
        const float fx0 = F[0] * x + F[1] * y + F[2];
        const float fx1 = F[3] * x + F[4] * y + F[5];
        const float fx2 = F[6] * x + F[7] * y + F[8];
        const float ftx0 = F[0] * xp + F[3] * yp + F[6];
        const float ftx1 = F[1] * xp + F[4] * yp + F[7];
        const float num = xp * fx0 + yp * fx1 + fx2;
        const float den = fx0 * fx0 + fx1 * fx1 + ftx0 * ftx0 + ftx1 * ftx1;
        int ok = (den > 1e-18f && (num * num) / den <= t2) ? 1 : 0;
        inl_flag[i] = (uint8_t)ok;
        if (ok) {
            n_init_inl++;
            cx0 += (double)x;
            cy0 += (double)y;
            cx1 += (double)xp;
            cy1 += (double)yp;
        }
    }

    uint32_t iters_done = 0u;
    double lam =
        (desc->lm_lambda > 0.0f) ? (double)desc->lm_lambda
                                 : (double)VISION_DEFAULT_LM_LAMBDA;

    double s0 = 1.0, s1 = 1.0;
    int norm_ok = 0;
    if (desc->lm_max_iters > 0u && n_init_inl >= 7u) {
        cx0 /= (double)n_init_inl;
        cy0 /= (double)n_init_inl;
        cx1 /= (double)n_init_inl;
        cy1 /= (double)n_init_inl;
        double md0 = 0.0, md1 = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            if (!inl_flag[i]) continue;
            md0 += hypot((double)pts0[2u * i] - cx0,
                         (double)pts0[2u * i + 1u] - cy0);
            md1 += hypot((double)pts1[2u * i] - cx1,
                         (double)pts1[2u * i + 1u] - cy1);
        }
        md0 /= (double)n_init_inl;
        md1 /= (double)n_init_inl;
        if (md0 > 1e-8 && md1 > 1e-8 && isfinite(md0) && isfinite(md1)) {
            s0 = 1.4142135623730950488 / md0;
            s1 = 1.4142135623730950488 / md1;
            norm_ok = 1;
        }
    }

    double U[9], V[9], phi = 0.0;
    float Fn_init[9] = {0};
    if (norm_ok) {
        double Fd0[9], Fnd[9];
        for (int i = 0; i < 9; i++) Fd0[i] = (double)F[i];
        norm_f_mat_d(Fd0, cx0, cy0, s0, cx1, cy1, s1, Fnd);
        for (int i = 0; i < 9; i++) Fn_init[i] = (float)Fnd[i];
        canonicalize_mat3(Fn_init);
    }

    if (norm_ok && svd_rank2_so3_d(Fn_init, U, V, &phi)) {
        // Compute current pixel-space Sampson cost from F = T1^T * Fn * T0
        double Fnd[9], Fd[9];
        const double cs0 = cos(phi), cs1 = sin(phi);
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                Fnd[r * 3 + c] = cs0 * U[r * 3 + 0] * V[c * 3 + 0] +
                                 cs1 * U[r * 3 + 1] * V[c * 3 + 1];
            }
        }
        denorm_f_mat_d(Fnd, cx0, cy0, s0, cx1, cy1, s1, Fd);
        double cur_cost = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            if (!inl_flag[i]) continue;
            const double x = pts0[2u * i], y = pts0[2u * i + 1u];
            const double xp = pts1[2u * i], yp = pts1[2u * i + 1u];
            const double fx0 = Fd[0] * x + Fd[1] * y + Fd[2];
            const double fx1 = Fd[3] * x + Fd[4] * y + Fd[5];
            const double fx2 = Fd[6] * x + Fd[7] * y + Fd[8];
            const double ftx0 = Fd[0] * xp + Fd[3] * yp + Fd[6];
            const double ftx1 = Fd[1] * xp + Fd[4] * yp + Fd[7];
            const double num = xp * fx0 + yp * fx1 + fx2;
            const double den =
                fx0 * fx0 + fx1 * fx1 + ftx0 * ftx0 + ftx1 * ftx1;
            if (den > 1e-24) cur_cost += 0.5 * (num * num) / den;
        }

        // Skew generators [e_0]_x, [e_1]_x, [e_2]_x
        static const double E[3][9] = {
            {0, 0, 0, 0, 0, -1, 0, 1, 0},
            {0, 0, 1, 0, 0, 0, -1, 0, 0},
            {0, -1, 0, 1, 0, 0, 0, 0, 0}};

        for (uint32_t it = 0u; it < desc->lm_max_iters; it++) {
            const double sn0 = cos(phi), sn1 = sin(phi);
            double Dmat[9] = {sn0, 0, 0, 0, sn1, 0, 0, 0, 0};
            double Vt[9];
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) Vt[r * 3 + c] = V[c * 3 + r];
            double DVt[9], UD[9];
            mat3_mul_d(Dmat, Vt, DVt);
            mat3_mul_d(U, Dmat, UD);

            // 7 well-conditioned normalized tangent basis -> mapped to pixel space
            // via B_pix[k] = T1^T * B_norm[k] * T0!
            double B[7][9];
            for (int k = 0; k < 3; k++) {
                double UE[9], Bn[9];
                mat3_mul_d(U, E[k], UE);
                mat3_mul_d(UE, DVt, Bn);
                denorm_f_mat_d(Bn, cx0, cy0, s0, cx1, cy1, s1, B[k]);

                double EVt[9];
                mat3_mul_d(E[k], Vt, EVt);
                mat3_mul_d(UD, EVt, Bn);
                for (int j = 0; j < 9; j++) Bn[j] = -Bn[j];
                denorm_f_mat_d(Bn, cx0, cy0, s0, cx1, cy1, s1, B[3 + k]);
            }
            double Bn6[9];
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    Bn6[r * 3 + c] = -sn1 * U[r * 3 + 0] * V[c * 3 + 0] +
                                     sn0 * U[r * 3 + 1] * V[c * 3 + 1];
                }
            }
            denorm_f_mat_d(Bn6, cx0, cy0, s0, cx1, cy1, s1, B[6]);

            double JtJ[28], neg_g[7];
            memset(JtJ, 0, sizeof JtJ);
            memset(neg_g, 0, sizeof neg_g);
            for (uint32_t i = 0u; i < n; i++) {
                if (!inl_flag[i]) continue;
                const double x = pts0[2u * i], y = pts0[2u * i + 1u];
                const double xp = pts1[2u * i], yp = pts1[2u * i + 1u];
                const double fx0 = Fd[0] * x + Fd[1] * y + Fd[2];
                const double fx1 = Fd[3] * x + Fd[4] * y + Fd[5];
                const double fx2 = Fd[6] * x + Fd[7] * y + Fd[8];
                const double ftx0 = Fd[0] * xp + Fd[3] * yp + Fd[6];
                const double ftx1 = Fd[1] * xp + Fd[4] * yp + Fd[7];
                const double num = xp * fx0 + yp * fx1 + fx2;
                const double den =
                    fx0 * fx0 + fx1 * fx1 + ftx0 * ftx0 + ftx1 * ftx1;
                if (den <= 1e-24) continue;
                const double sden = sqrt(den);
                const double inv_s = 1.0 / sden;
                const double r_val = num * inv_s;
                const double coef = -num / (den * sden);
                const double dr_dF[9] = {
                    inv_s * xp * x + coef * (fx0 * x + ftx0 * xp),
                    inv_s * xp * y + coef * (fx0 * y + ftx1 * xp),
                    inv_s * xp + coef * fx0,
                    inv_s * yp * x + coef * (fx1 * x + ftx0 * yp),
                    inv_s * yp * y + coef * (fx1 * y + ftx1 * yp),
                    inv_s * yp + coef * fx1,
                    inv_s * x + coef * ftx0,
                    inv_s * y + coef * ftx1,
                    inv_s};
                double J[7];
                for (int k = 0; k < 7; k++) {
                    double sm = 0.0;
                    for (int m = 0; m < 9; m++) sm += dr_dF[m] * B[k][m];
                    J[k] = sm;
                    neg_g[k] -= sm * r_val;
                }
                int p = 0;
                for (int a = 0; a < 7; a++) {
                    for (int b = a; b < 7; b++) JtJ[p++] += J[a] * J[b];
                }
            }

            double delta[7];
            if (!solve_sym_damped_d(7, JtJ, neg_g, lam, delta)) {
                lam *= 10.0;
                if (lam > 1e12) break;
                continue;
            }
            double Ru[9], Rv[9], Uc[9], Vc[9];
            rodrigues_3x3_d(delta, Ru);
            rodrigues_3x3_d(delta + 3, Rv);
            mat3_mul_d(U, Ru, Uc);
            mat3_mul_d(V, Rv, Vc);
            const double phic = phi + delta[6];
            const double s0c = cos(phic), s1c = sin(phic);
            double Fnc[9], Fc[9];
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    Fnc[r * 3 + c] = s0c * Uc[r * 3 + 0] * Vc[c * 3 + 0] +
                                     s1c * Uc[r * 3 + 1] * Vc[c * 3 + 1];
                }
            }
            denorm_f_mat_d(Fnc, cx0, cy0, s0, cx1, cy1, s1, Fc);
            double cand_cost = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                if (!inl_flag[i]) continue;
                const double x = pts0[2u * i], y = pts0[2u * i + 1u];
                const double xp = pts1[2u * i], yp = pts1[2u * i + 1u];
                const double fx0 = Fc[0] * x + Fc[1] * y + Fc[2];
                const double fx1 = Fc[3] * x + Fc[4] * y + Fc[5];
                const double fx2 = Fc[6] * x + Fc[7] * y + Fc[8];
                const double ftx0 = Fc[0] * xp + Fc[3] * yp + Fc[6];
                const double ftx1 = Fc[1] * xp + Fc[4] * yp + Fc[7];
                const double num = xp * fx0 + yp * fx1 + fx2;
                const double den =
                    fx0 * fx0 + fx1 * fx1 + ftx0 * ftx0 + ftx1 * ftx1;
                if (den > 1e-24) cand_cost += 0.5 * (num * num) / den;
            }
            iters_done++;
            if (isfinite(cand_cost) && cand_cost < cur_cost) {
                memcpy(U, Uc, sizeof U);
                memcpy(V, Vc, sizeof V);
                memcpy(Fd, Fc, sizeof Fd);
                phi = phic;
                const double rel = (cur_cost - cand_cost) / (cur_cost + 1e-12);
                cur_cost = cand_cost;
                lam = fmax(lam * 0.3, 1e-12);
                double dn2 = 0.0;
                for (int k = 0; k < 7; k++) dn2 += delta[k] * delta[k];
                if (rel < 1e-9 || dn2 < 1e-18) break;
            } else {
                lam *= 5.0;
                if (lam > 1e12) break;
            }
        }
        for (int i = 0; i < 9; i++) F[i] = (float)Fd[i];
        canonicalize_mat3(F);
    }

    free(inl_flag);
    memcpy(f_out, F, 9u * sizeof(float));

    uint32_t final_inl = 0u;
    double final_cost = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        const float x = pts0[2u * i], y = pts0[2u * i + 1u];
        const float xp = pts1[2u * i], yp = pts1[2u * i + 1u];
        const float fx0 = F[0] * x + F[1] * y + F[2];
        const float fx1 = F[3] * x + F[4] * y + F[5];
        const float fx2 = F[6] * x + F[7] * y + F[8];
        const float ftx0 = F[0] * xp + F[3] * yp + F[6];
        const float ftx1 = F[1] * xp + F[4] * yp + F[7];
        const float num = xp * fx0 + yp * fx1 + fx2;
        const float den = fx0 * fx0 + fx1 * fx1 + ftx0 * ftx0 + ftx1 * ftx1;
        int ok = 0;
        float e2 = t2;
        if (den > 1e-18f) {
            e2 = (num * num) / den;
            if (e2 <= t2) ok = 1;
        }
        if (inlier_mask_out != NULL) inlier_mask_out[i] = ok ? 1u : 0u;
        if (ok) {
            final_inl++;
            final_cost += (double)e2;
        } else {
            final_cost += (double)t2;
        }
    }
    if (n_inliers_out) *n_inliers_out = final_inl;
    if (lm_iters_out) *lm_iters_out = iters_done;
    if (refined_cost_out) *refined_cost_out = final_cost;
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_vision_ransac_hyp_range_f32(
    const bm_vision_ransac_desc *desc, const float *pts0, const float *pts1,
    int is_fundamental, uint32_t h_start, uint32_t h_end, int *valid_out,
    uint32_t *best_inl_out, float *best_cost_out, uint32_t *best_hyp_out,
    float best_model_out[9], uint32_t threads)
{
    *valid_out = 0;
    *best_inl_out = 0u;
    *best_cost_out = FLT_MAX;
    *best_hyp_out = 0u;
    if (h_end <= h_start) return BM_OK;

    const uint32_t n = desc->n_corr;
    if (!check_f32_finite_array(pts0, (size_t)2u * n) ||
        !check_f32_finite_array(pts1, (size_t)2u * n)) {
        return BM_ERR_NONFINITE;
    }

    int slot = -1;
    float *soa =
        (float *)vision_scratch_borrow((size_t)4u * n * sizeof(float), &slot);
    if (soa == NULL) return BM_ERR_MEMORY;
    float *px = soa + 0u * n;
    float *py = soa + 1u * n;
    float *qx = soa + 2u * n;
    float *qy = soa + 3u * n;
    uint32_t k = 0u;
    for (; k + 4u <= n; k += 4u) {
        float32x4x2_t p = vld2q_f32(pts0 + 2u * k);
        float32x4x2_t q = vld2q_f32(pts1 + 2u * k);
        vst1q_f32(px + k, p.val[0]);
        vst1q_f32(py + k, p.val[1]);
        vst1q_f32(qx + k, q.val[0]);
        vst1q_f32(qy + k, q.val[1]);
    }
    for (; k < n; k++) {
        px[k] = pts0[2u * k];
        py[k] = pts0[2u * k + 1u];
        qx[k] = pts1[2u * k];
        qy[k] = pts1[2u * k + 1u];
    }

    ransac_job_ctx job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.px = px;
    job.py = py;
    job.qx = qx;
    job.qy = qy;
    job.h_start = h_start;
    job.h_end = h_end;
    job.is_fundamental = is_fundamental;
    job.parts = resolve_threads(threads, h_end - h_start, 8u);
    run_pool_or_inline(ransac_hyp_worker, &job, job.parts);
    vision_scratch_release(slot, soa);

    ransac_best best;
    memset(&best, 0, sizeof best);
    for (uint32_t t = 0u; t < job.parts; t++) {
        if (ransac_better(&job.part_best[t], &best)) best = job.part_best[t];
    }
    if (best.valid) {
        *valid_out = 1;
        *best_inl_out = best.inliers;
        *best_cost_out = best.cost;
        *best_hyp_out = best.hyp_idx;
        memcpy(best_model_out, best.model, 9u * sizeof(float));
    }
    return BM_OK;
}

static bm_status cpu_ransac_common(const bm_vision_ransac_desc *desc,
                                   const float *pts0, const float *pts1,
                                   int is_fundamental, float *model_out,
                                   uint32_t *inlier_mask_out,
                                   const bm_vision_params *params,
                                   bm_vision_ransac_info *info)
{
    bm_status st = is_fundamental
                       ? bm_vision_ransac_fundamental_desc_check(desc)
                       : bm_vision_ransac_homography_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_vision_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (pts0 == NULL || pts1 == NULL || model_out == NULL) return BM_ERR_ARG;

    const size_t pts_b = (size_t)desc->n_corr * 2u * sizeof(float);
    const size_t mod_b = 9u * sizeof(float);
    const size_t msk_b = (size_t)desc->n_corr * sizeof(uint32_t);
    ptr_range outs[2] = {{model_out, mod_b},
                         {inlier_mask_out, inlier_mask_out ? msk_b : 0u}};
    ptr_range ins[2] = {{pts0, pts_b}, {pts1, pts_b}};
    if (check_all_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

    int valid = 0;
    uint32_t best_inl = 0u, best_hyp = 0u;
    float best_cost = FLT_MAX;
    float init_m[9] = {0};
    const uint32_t threads = params ? params->threads : 0u;
    st = bm_cpu_vision_ransac_hyp_range_f32(
        desc, pts0, pts1, is_fundamental, 0u, desc->n_hyp, &valid, &best_inl,
        &best_cost, &best_hyp, init_m, threads);
    if (st != BM_OK) return st;
    if (!valid) return BM_ERR_RANGE;

    uint32_t final_inl = 0u, lm_iters = 0u;
    double refined_cost = 0.0;
    if (is_fundamental) {
        st = bm_cpu_vision_ransac_fundamental_lm_f32(
            desc, pts0, pts1, init_m, model_out, inlier_mask_out, &final_inl,
            &lm_iters, &refined_cost);
    } else {
        st = bm_cpu_vision_ransac_homography_lm_f32(
            desc, pts0, pts1, init_m, model_out, inlier_mask_out, &final_inl,
            &lm_iters, &refined_cost);
    }
    if (st == BM_OK && info != NULL) {
        info->n_inliers = final_inl;
        info->best_hyp = best_hyp;
        info->lm_iters_done = lm_iters;
        info->best_cost = (double)best_cost;
        info->refined_cost = refined_cost;
        info->gpu_ns = 0.0;
    }
    return st;
}

bm_status bm_cpu_vision_ransac_homography_f32(
    const bm_vision_ransac_desc *desc, const float *pts0, const float *pts1,
    float *h_out, uint32_t *inlier_mask_out, const bm_vision_params *params,
    bm_vision_ransac_info *info)
{
    return cpu_ransac_common(desc, pts0, pts1, 0, h_out, inlier_mask_out,
                             params, info);
}

bm_status bm_cpu_vision_ransac_fundamental_f32(
    const bm_vision_ransac_desc *desc, const float *pts0, const float *pts1,
    float *f_out, uint32_t *inlier_mask_out, const bm_vision_params *params,
    bm_vision_ransac_info *info)
{
    return cpu_ransac_common(desc, pts0, pts1, 1, f_out, inlier_mask_out,
                             params, info);
}
