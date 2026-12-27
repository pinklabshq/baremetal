// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <assert.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/comb.h>
#include <baremetal/sme.h>

#define HIDDEN __attribute__((visibility("hidden")))

// ---------------------------------------------------------------------------
// Per-thread scratch (cleaned up by pthread_key_t destructor on thread exit)
// ---------------------------------------------------------------------------

typedef struct comb_tls {
    uint8_t *buf;
    size_t cap;
} comb_tls;

static pthread_key_t g_comb_tls_key;
static pthread_once_t g_comb_tls_once = PTHREAD_ONCE_INIT;
static int g_comb_tls_ready = 0;

static void comb_tls_free(void *ptr)
{
    comb_tls *t = (comb_tls *)ptr;
    if (t == NULL) return;
    free(t->buf);
    free(t);
}

static void comb_tls_init(void)
{
    if (pthread_key_create(&g_comb_tls_key, comb_tls_free) == 0) {
        g_comb_tls_ready = 1;
    }
}

static uint8_t *comb_tls_get(size_t need, uint8_t **fallback_out)
{
    *fallback_out = NULL;
    if (need < 64u) need = 64u;
    pthread_once(&g_comb_tls_once, comb_tls_init);
    if (g_comb_tls_ready) {
        comb_tls *t = (comb_tls *)pthread_getspecific(g_comb_tls_key);
        if (t == NULL) {
            t = (comb_tls *)calloc(1u, sizeof *t);
            if (t != NULL && pthread_setspecific(g_comb_tls_key, t) != 0) {
                free(t);
                t = NULL;
            }
        }
        if (t != NULL) {
            if (t->cap < need) {
                uint8_t *nb = (uint8_t *)malloc(need);
                if (nb == NULL) return NULL;
                free(t->buf);
                t->buf = nb;
                t->cap = need;
            }
            return t->buf;
        }
    }
    uint8_t *fb = (uint8_t *)malloc(need);
    *fallback_out = fb;
    return fb;
}

// ---------------------------------------------------------------------------
// Common helpers, Philox-4x32-10, and validation
// ---------------------------------------------------------------------------

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int ptr_overlap(const void *a, uint64_t alen, const void *b,
                              uint64_t blen)
{
    if (a == NULL || b == NULL || alen == 0ull || blen == 0ull) return 0;
    const uintptr_t ua = (uintptr_t)a;
    const uintptr_t ub = (uintptr_t)b;
    if (ua < ub) return (uint64_t)(ub - ua) < alen;
    return (uint64_t)(ua - ub) < blen;
}

typedef struct ptr_range {
    const void *ptr;
    uint64_t len;
} ptr_range;

static int check_ptr_overlaps(const ptr_range *outs, size_t n_outs,
                              const ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].len == 0ull) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptr_overlap(outs[i].ptr, outs[i].len, outs[j].ptr, outs[j].len)) {
                return 1;
            }
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptr_overlap(outs[i].ptr, outs[i].len, ins[j].ptr, ins[j].len)) {
                return 1;
            }
        }
    }
    return 0;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static uint32_t resolve_threads(const bm_comb_params *params, uint64_t work)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    uint32_t nt = bm_linalg_parts_for((size_t)(work > (1ull << 30) ? (1ull << 30) : work));
    if (nt == 0u) nt = 1u;
    if (nt > BM_COMB_MAX_THREADS) nt = BM_COMB_MAX_THREADS;
    return nt;
}

static inline size_t align64(size_t n)
{
    return (n + 63u) & ~(size_t)63u;
}

// Counter-based Philox-4x32-10 matching the GPU implementation bit for bit.
static inline void philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                 uint32_t c3, uint32_t k0, uint32_t k1,
                                 uint32_t out[4])
{
    const uint32_t M0 = 0xD2511F53u;
    const uint32_t M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u;
    const uint32_t W1 = 0xBB67AE85u;
    for (uint32_t s = 0u; s < 10u; s++) {
        const uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        const uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        const uint32_t n1 = (uint32_t)p1;
        const uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        const uint32_t n3 = (uint32_t)p0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += W0;
        k1 += W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static inline float u32_to_u01(uint32_t w)
{
    return (float)((w >> 8) | 1u) * 5.9604644775390625e-8f;
}

// Scaled RMS/peak accumulator over double values (immune to overflow/underflow).
static void stats_from_f32(const float *vals, uint32_t count, double *rms_out,
                           double *peak_out)
{
    double pk = 0.0;
    for (uint32_t i = 0u; i < count; i++) {
        const double a = fabs((double)vals[i]);
        if (a > pk) pk = a;
    }
    double rms = 0.0;
    if (pk > 0.0 && count > 0u) {
        double ssq = 0.0;
        for (uint32_t i = 0u; i < count; i++) {
            const double r = (double)vals[i] / pk;
            ssq += r * r;
        }
        rms = pk * sqrt(ssq / (double)count);
    }
    *rms_out = rms;
    *peak_out = pk;
}

static void stats_from_u32(const uint32_t *vals, uint32_t count,
                           double *rms_out, double *peak_out)
{
    double pk = 0.0;
    for (uint32_t i = 0u; i < count; i++) {
        const double a = (double)vals[i];
        if (a > pk) pk = a;
    }
    double rms = 0.0;
    if (pk > 0.0 && count > 0u) {
        double ssq = 0.0;
        for (uint32_t i = 0u; i < count; i++) {
            const double r = (double)vals[i] / pk;
            ssq += r * r;
        }
        rms = pk * sqrt(ssq / (double)count);
    }
    *rms_out = rms;
    *peak_out = pk;
}

// ---------------------------------------------------------------------------
// Public descriptor checks
// ---------------------------------------------------------------------------

bm_status bm_comb_params_check(const bm_comb_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->threads > BM_COMB_MAX_THREADS || params->flags != 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_comb_sb_desc_check(const bm_comb_sb_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (!isfinite(desc->dt) || !isfinite(desc->a0) || !isfinite(desc->c0)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->n == 0u || desc->n > BM_COMB_SB_MAX_N || desc->replicas == 0u ||
        desc->replicas > BM_COMB_MAX_BATCH || desc->steps == 0u ||
        desc->steps > 65536u || desc->variant > BM_COMB_SB_DISCRETE ||
        desc->dt < 0.0f || desc->a0 < 0.0f || desc->c0 < 0.0f ||
        desc->flags != 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_comb_pt_desc_check(const bm_comb_pt_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (!isfinite(desc->beta_min) || !isfinite(desc->beta_max)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->n == 0u || desc->n > BM_COMB_PT_MAX_N || desc->replicas == 0u ||
        desc->replicas > BM_COMB_MAX_BATCH || desc->sweeps == 0u ||
        desc->sweeps > 65536u || desc->beta_min <= 0.0f ||
        desc->beta_max < desc->beta_min || desc->flags != 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_comb_tsp_desc_check(const bm_comb_tsp_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    const uint32_t valid_flags = BM_COMB_TSP_FLAG_OR_OPT1 |
                                 BM_COMB_TSP_FLAG_FIRST_IMP |
                                 BM_COMB_TSP_FLAG_BATCHED_GEOM;
    if (desc->n < 3u || desc->n > BM_COMB_TSP_MAX_N || desc->batch == 0u ||
        desc->batch > BM_COMB_MAX_BATCH ||
        desc->input_kind > BM_COMB_TSP_DIST_MAT ||
        (desc->flags & ~valid_flags) != 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_comb_lap_desc_check(const bm_comb_lap_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->n == 0u || desc->n > BM_COMB_LAP_MAX_N || desc->batch == 0u ||
        desc->batch > BM_COMB_MAX_BATCH || desc->flags != 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_comb_sat_desc_check(const bm_comb_sat_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (!isfinite(desc->param_cb) || !isfinite(desc->param_eps)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->n_vars == 0u || desc->n_vars > BM_COMB_SAT_MAX_VARS ||
        desc->n_clauses == 0u || desc->n_clauses > BM_COMB_SAT_MAX_CLAUSES ||
        desc->nnz < desc->n_clauses || desc->nnz > BM_COMB_SAT_MAX_NNZ ||
        desc->replicas == 0u || desc->replicas > BM_COMB_MAX_BATCH ||
        desc->max_flips > 10000000u || desc->mode > BM_COMB_SAT_WALKSAT_SKC ||
        desc->param_cb < 0.0f || desc->param_eps < 0.0f ||
        (desc->mode == BM_COMB_SAT_WALKSAT_SKC && desc->param_cb > 1.0f) ||
        desc->flags != 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_comb_maxflow_desc_check(const bm_comb_maxflow_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->n_verts < 2u || desc->n_verts > BM_COMB_MF_MAX_VERTS ||
        desc->n_edges > BM_COMB_MF_MAX_EDGES || desc->batch == 0u ||
        desc->batch > BM_COMB_MAX_BATCH || desc->source >= desc->n_verts ||
        desc->sink >= desc->n_verts || desc->source == desc->sink ||
        desc->flags != 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 1. Simulated Bifurcation QUBO / Ising (bSB and dSB)
// ---------------------------------------------------------------------------

typedef struct sb_neon_gemm_ctx {
    uint32_t n;
    uint32_t r;
    const float *J;
    const float *Q;
    float *U;
} sb_neon_gemm_ctx;

static void sb_neon_gemm_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    const sb_neon_gemm_ctx *c = (const sb_neon_gemm_ctx *)vctx;
    const uint32_t n = c->n, r = c->r;
    const uint32_t i0 = (uint32_t)((uint64_t)n * idx / chunks);
    const uint32_t i1 = (uint32_t)((uint64_t)n * (idx + 1u) / chunks);
    for (uint32_t i = i0; i < i1; i++) {
        const float *ji = c->J + (size_t)i * n;
        float *ui = c->U + (size_t)i * r;
        memset(ui, 0, (size_t)r * sizeof(float));
        for (uint32_t k = 0u; k < n; k++) {
            const float jik = ji[k];
            if (jik == 0.0f) continue;
            const float *qk = c->Q + (size_t)k * r;
            const float32x4_t vj = vdupq_n_f32(jik);
            uint32_t j = 0u;
            for (; j + 16u <= r; j += 16u) {
                vst1q_f32(ui + j,
                          vfmaq_f32(vld1q_f32(ui + j), vj, vld1q_f32(qk + j)));
                vst1q_f32(ui + j + 4,
                          vfmaq_f32(vld1q_f32(ui + j + 4), vj,
                                    vld1q_f32(qk + j + 4)));
                vst1q_f32(ui + j + 8,
                          vfmaq_f32(vld1q_f32(ui + j + 8), vj,
                                    vld1q_f32(qk + j + 8)));
                vst1q_f32(ui + j + 12,
                          vfmaq_f32(vld1q_f32(ui + j + 12), vj,
                                    vld1q_f32(qk + j + 12)));
            }
            for (; j + 4u <= r; j += 4u) {
                vst1q_f32(ui + j,
                          vfmaq_f32(vld1q_f32(ui + j), vj, vld1q_f32(qk + j)));
            }
            for (; j < r; j++) ui[j] = fmaf(jik, qk[j], ui[j]);
        }
    }
}

typedef struct sb_euler_ctx {
    uint32_t n;
    uint32_t r;
    uint32_t variant;
    float dt;
    float a0;
    float a_diff;
    float c0;
    const float *h_s;
    const float *U;
    float *X;
    float *Y;
    float *Q;
    _Atomic uint32_t nonfin;
} sb_euler_ctx;

static void sb_euler_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    sb_euler_ctx *c = (sb_euler_ctx *)vctx;
    const uint32_t n = c->n, r = c->r;
    const uint32_t i0 = (uint32_t)((uint64_t)n * idx / chunks);
    const uint32_t i1 = (uint32_t)((uint64_t)n * (idx + 1u) / chunks);
    const float dt = c->dt, dt_a0 = dt * c->a0;
    const float neg_adiff = -c->a_diff, c0 = c->c0;
    const int disc = (c->variant == BM_COMB_SB_DISCRETE);
    const float32x4_t v_dt = vdupq_n_f32(dt);
    const float32x4_t v_dta0 = vdupq_n_f32(dt_a0);
    const float32x4_t v_nad = vdupq_n_f32(neg_adiff);
    const float32x4_t v_c0 = vdupq_n_f32(c0);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_mone = vdupq_n_f32(-1.0f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_fltmax = vdupq_n_f32(FLT_MAX);
    uint32x4_t v_ok = vdupq_n_u32(0xFFFFFFFFu);
    uint32_t nf = 0u;

    for (uint32_t i = i0; i < i1; i++) {
        const float hi = c->h_s != NULL ? c->h_s[i] : 0.0f;
        const float32x4_t v_hi = vdupq_n_f32(hi);
        const float *ui = c->U + (size_t)i * r;
        float *xi = c->X + (size_t)i * r;
        float *yi = c->Y + (size_t)i * r;
        float *qi = c->Q + (size_t)i * r;
        uint32_t j = 0u;
        for (; j + 4u <= r; j += 4u) {
            const float32x4_t xv = vld1q_f32(xi + j);
            const float32x4_t yv = vld1q_f32(yi + j);
            const float32x4_t uv = vaddq_f32(vld1q_f32(ui + j), v_hi);
            const float32x4_t force = vfmaq_f32(vmulq_f32(v_nad, xv), v_c0, uv);
            float32x4_t yn = vfmaq_f32(yv, v_dt, force);
            float32x4_t xn = vfmaq_f32(xv, v_dta0, yn);
            const uint32x4_t hit = vcgtq_f32(vabsq_f32(xn), v_one);
            const uint32x4_t pos = vcgeq_f32(xn, v_zero);
            const float32x4_t sgn = vbslq_f32(pos, v_one, v_mone);
            xn = vbslq_f32(hit, sgn, xn);
            yn = vbslq_f32(hit, v_zero, yn);
            v_ok = vandq_u32(v_ok, vcleq_f32(vabsq_f32(xn), v_fltmax));
            v_ok = vandq_u32(v_ok, vcleq_f32(vabsq_f32(yn), v_fltmax));
            vst1q_f32(xi + j, xn);
            vst1q_f32(yi + j, yn);
            if (disc) {
                const uint32x4_t npos = vcgeq_f32(xn, v_zero);
                vst1q_f32(qi + j, vbslq_f32(npos, v_one, v_mone));
            }
        }
        for (; j < r; j++) {
            const float xv = xi[j];
            const float force = fmaf(neg_adiff, xv, c0 * (ui[j] + hi));
            float yn = fmaf(dt, force, yi[j]);
            float xn = fmaf(dt_a0, yn, xv);
            if (fabsf(xn) > 1.0f) {
                xn = xn >= 0.0f ? 1.0f : -1.0f;
                yn = 0.0f;
            }
            if (!isfinite(xn) || !isfinite(yn)) nf = 1u;
            xi[j] = xn;
            yi[j] = yn;
            if (disc) qi[j] = xn >= 0.0f ? 1.0f : -1.0f;
        }
    }
    if (nf != 0u || vminvq_u32(v_ok) != 0xFFFFFFFFu) {
        atomic_store_explicit(&c->nonfin, 1u, memory_order_relaxed);
    }
}

typedef struct sb_energy_ctx {
    uint32_t n;
    uint32_t r0;
    uint32_t r_cnt;
    int scale_exp;
    const float *J_s;
    const float *h_s;
    const float *X;
    int8_t *spins_out;
    float *energies_out;
    _Atomic uint32_t nonfin;
} sb_energy_ctx;

static void sb_energy_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    sb_energy_ctx *c = (sb_energy_ctx *)vctx;
    const uint32_t n = c->n, rc = c->r_cnt;
    const uint32_t j0 = (uint32_t)((uint64_t)rc * idx / chunks);
    const uint32_t j1 = (uint32_t)((uint64_t)rc * (idx + 1u) / chunks);
    for (uint32_t loc = j0; loc < j1; loc++) {
        const uint32_t g = c->r0 + loc;
        int8_t *sp = c->spins_out + (size_t)g * n;
        for (uint32_t i = 0u; i < n; i++) {
            sp[i] = c->X[(size_t)i * rc + loc] >= 0.0f ? (int8_t)1 : (int8_t)-1;
        }
        double e_quad = 0.0;
        double e_lin = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            const float *ji = c->J_s + (size_t)i * n;
            double row_dot = 0.0;
            for (uint32_t k = 0u; k < n; k++) {
                row_dot += (double)ji[k] * (double)sp[k];
            }
            const double si = (double)sp[i];
            e_quad += si * row_dot;
            if (c->h_s != NULL) e_lin += (double)c->h_s[i] * si;
        }
        const double e_tot = ldexp(-0.5 * e_quad - e_lin, c->scale_exp);
        const float ef = (float)e_tot;
        c->energies_out[g] = ef;
        if (!isfinite(ef)) {
            atomic_store_explicit(&c->nonfin, 1u, memory_order_relaxed);
        }
    }
}

typedef struct sb_scan_ctx {
    uint32_t n;
    int do_raw_sq;
    const float *J;
    float p_max[BM_POOL_MAX_CHUNKS];
    double p_sq[BM_POOL_MAX_CHUNKS];
    uint32_t p_nf[BM_POOL_MAX_CHUNKS];
} sb_scan_ctx;

static void sb_scan_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    sb_scan_ctx *c = (sb_scan_ctx *)vctx;
    const uint32_t n = c->n;
    const uint32_t i0 = (uint32_t)((uint64_t)n * idx / chunks);
    const uint32_t i1 = (uint32_t)((uint64_t)n * (idx + 1u) / chunks);
    const float32x4_t vflt_max = vdupq_n_f32(FLT_MAX);
    float32x4_t vmax = vdupq_n_f32(0.0f);
    uint32x4_t vok = vdupq_n_u32(0xFFFFFFFFu);
    double sum_sq = 0.0;
    uint32_t nf = 0u;

    if (c->do_raw_sq) {
        for (uint32_t i = i0; i < i1; i++) {
            const float *jr = c->J + (size_t)i * n;
            float64x2_t sq0 = vdupq_n_f64(0.0);
            float64x2_t sq1 = vdupq_n_f64(0.0);
            uint32_t j = 0u;
            for (; j + 4u <= n; j += 4u) {
                float32x4_t v = vld1q_f32(jr + j);
                const float32x4_t va = vabsq_f32(v);
                vok = vandq_u32(vok, vcleq_f32(va, vflt_max));
                vmax = vmaxnmq_f32(vmax, va);
                // Zero out the diagonal lane before squaring to avoid
                // catastrophic cancellation when |J_ii| >> |J_ij|.
                if (i >= j && i < j + 4u) {
                    float tmp4[4];
                    vst1q_f32(tmp4, v);
                    tmp4[i - j] = 0.0f;
                    v = vld1q_f32(tmp4);
                }
                const float64x2_t d0 = vcvt_f64_f32(vget_low_f32(v));
                const float64x2_t d1 = vcvt_high_f64_f32(v);
                sq0 = vfmaq_f64(sq0, d0, d0);
                sq1 = vfmaq_f64(sq1, d1, d1);
            }
            double row_sq = vaddvq_f64(vaddq_f64(sq0, sq1));
            for (; j < n; j++) {
                const float v = jr[j];
                if (!isfinite(v)) nf = 1u;
                const float a = fabsf(v);
                if (a > 0.0f) {
                    const float cur = vmaxvq_f32(vmax);
                    if (a > cur) vmax = vdupq_n_f32(a);
                }
                if (j != i) {
                    const double dv = (double)v;
                    row_sq += dv * dv;
                }
            }
            sum_sq += row_sq;
        }
    } else {
        const uint64_t k0 = (uint64_t)i0 * n;
        const uint64_t k1 = (uint64_t)i1 * n;
        const float *p = c->J;
        uint64_t k = k0;
        for (; k + 16ull <= k1; k += 16ull) {
            const float32x4_t a0 = vabsq_f32(vld1q_f32(p + k));
            const float32x4_t a1 = vabsq_f32(vld1q_f32(p + k + 4));
            const float32x4_t a2 = vabsq_f32(vld1q_f32(p + k + 8));
            const float32x4_t a3 = vabsq_f32(vld1q_f32(p + k + 12));
            vok = vandq_u32(vok, vcleq_f32(a0, vflt_max));
            vok = vandq_u32(vok, vcleq_f32(a1, vflt_max));
            vok = vandq_u32(vok, vcleq_f32(a2, vflt_max));
            vok = vandq_u32(vok, vcleq_f32(a3, vflt_max));
            vmax = vmaxnmq_f32(vmax, vmaxnmq_f32(vmaxnmq_f32(a0, a1),
                                                 vmaxnmq_f32(a2, a3)));
        }
        for (; k + 4ull <= k1; k += 4ull) {
            const float32x4_t va = vabsq_f32(vld1q_f32(p + k));
            vok = vandq_u32(vok, vcleq_f32(va, vflt_max));
            vmax = vmaxnmq_f32(vmax, va);
        }
        float mx = vmaxvq_f32(vmax);
        for (; k < k1; k++) {
            const float v = p[k];
            if (!isfinite(v)) nf = 1u;
            const float a = fabsf(v);
            if (a > mx) mx = a;
        }
        vmax = vdupq_n_f32(mx);
    }
    if (vminvq_u32(vok) != 0xFFFFFFFFu) nf = 1u;
    c->p_max[idx] = vmaxvq_f32(vmax);
    c->p_sq[idx] = sum_sq;
    c->p_nf[idx] = nf;
}

HIDDEN bm_status bm_comb_sb_prepare_inputs(
    uint32_t n, const float *J, const float *h, float c0_user, int need_c0,
    const float **J_use_out, const float **h_use_out, float **J_owned_out,
    float **h_owned_out, int *scale_exp_out, float *c0_scaled_out)
{
    *J_use_out = NULL;
    *h_use_out = NULL;
    *J_owned_out = NULL;
    *h_owned_out = NULL;

    const uint64_t nn = (uint64_t)n * (uint64_t)n;
    float max_abs = 0.0f;
    double raw_sum_sq = 0.0;
    const int do_raw_sq = need_c0 && (c0_user == 0.0f) && (n > 1u);
    if (n >= 128u) {
        sb_scan_ctx sc;
        sc.n = n;
        sc.do_raw_sq = do_raw_sq;
        sc.J = J;
        const uint32_t nt = resolve_threads(NULL, nn * 4ull);
        const uint32_t chunks =
            (nt > 1u && n >= 256u)
                ? (nt <= BM_POOL_MAX_CHUNKS ? nt : BM_POOL_MAX_CHUNKS)
                : 1u;
        if (chunks > 1u) {
            bm_pool_run(sb_scan_part, &sc, nt, chunks);
        } else {
            sb_scan_part(&sc, 0u, 1u);
        }
        for (uint32_t k = 0u; k < chunks; k++) {
            if (sc.p_nf[k] != 0u) return BM_ERR_NONFINITE;
            if (sc.p_max[k] > max_abs) max_abs = sc.p_max[k];
            raw_sum_sq += sc.p_sq[k];
        }
    } else if (do_raw_sq) {
        for (uint32_t i = 0u; i < n; i++) {
            const float *jr = J + (size_t)i * n;
            double row_sq = 0.0;
            for (uint32_t j = 0u; j < n; j++) {
                const float v = jr[j];
                if (!isfinite(v)) return BM_ERR_NONFINITE;
                const float a = fabsf(v);
                if (a > max_abs) max_abs = a;
                if (i != j) {
                    const double dv = (double)v;
                    row_sq += dv * dv;
                }
            }
            raw_sum_sq += row_sq;
        }
    } else {
        for (uint64_t k = 0ull; k < nn; k++) {
            const float v = J[k];
            if (!isfinite(v)) return BM_ERR_NONFINITE;
            const float a = fabsf(v);
            if (a > max_abs) max_abs = a;
        }
    }
    if (h != NULL) {
        for (uint32_t i = 0u; i < n; i++) {
            const float v = h[i];
            if (!isfinite(v)) return BM_ERR_NONFINITE;
            const float a = fabsf(v);
            if (a > max_abs) max_abs = a;
        }
    }

    int se = 0;
    const float *J_use = J;
    const float *h_use = h;
    float *J_own = NULL;
    float *h_own = NULL;
    const int need_scale =
        (max_abs > 0.0f) && (max_abs < 1e-8f || max_abs > 1e8f);
    if (need_scale) {
        (void)frexpf(max_abs, &se);
        J_own = (float *)malloc((size_t)nn * sizeof(float));
        h_own = h != NULL ? (float *)malloc((size_t)n * sizeof(float)) : NULL;
        if (J_own == NULL || (h != NULL && h_own == NULL)) {
            free(J_own);
            free(h_own);
            return BM_ERR_MEMORY;
        }
        for (uint64_t k = 0ull; k < nn; k++) J_own[k] = ldexpf(J[k], -se);
        if (h != NULL) {
            for (uint32_t i = 0u; i < n; i++) h_own[i] = ldexpf(h[i], -se);
        }
        J_use = J_own;
        h_use = h_own;
    }

    float c0_s = 0.5f;
    if (need_c0) {
        if (c0_user > 0.0f) {
            const double d = ldexp((double)c0_user, se);
            if (!isfinite((float)d)) {
                free(J_own);
                free(h_own);
                return BM_ERR_NONFINITE;
            }
            c0_s = (float)d;
        } else if (max_abs > 0.0f && n > 1u) {
            double sum_sq = 0.0;
            if (!need_scale && isfinite(raw_sum_sq) && raw_sum_sq > 0.0) {
                sum_sq = raw_sum_sq;
            } else {
                for (uint32_t i = 0u; i < n; i++) {
                    const float *jr = J_use + (size_t)i * n;
                    for (uint32_t j = 0u; j < n; j++) {
                        if (i == j) continue;
                        const double v = (double)jr[j];
                        sum_sq += v * v;
                    }
                }
            }
            if (sum_sq > 0.0) {
                const double mean_sq = sum_sq / ((double)n * (double)(n - 1u));
                c0_s = (float)(0.5 / sqrt(mean_sq * (double)n));
            }
        }
    }
    *J_use_out = J_use;
    *h_use_out = h_use;
    *J_owned_out = J_own;
    *h_owned_out = h_own;
    *scale_exp_out = se;
    *c0_scaled_out = c0_s;
    return BM_OK;
}

HIDDEN bm_status bm_comb_cpu_sb_range(const bm_comb_sb_desc *desc,
                                      const float *J_s, const float *h_s,
                                      int scale_exp, float c0_s, uint32_t r0,
                                      uint32_t r1, int8_t *spins_out,
                                      float *energies_out, uint32_t threads)
{
    if (r1 <= r0) return BM_OK;
    const uint32_t n = desc->n;
    const uint32_t rc = r1 - r0;
    const uint32_t steps = desc->steps;
    const float dt = desc->dt > 0.0f ? desc->dt : 1.0f;
    const float a0 = desc->a0 > 0.0f ? desc->a0 : 1.0f;
    if (!isfinite(dt * a0)) return BM_ERR_NONFINITE;
    const int disc = (desc->variant == BM_COMB_SB_DISCRETE);
    const size_t nr = (size_t)n * (size_t)rc;
    const size_t need = (disc ? 4u : 3u) * align64(nr * sizeof(float));

    uint8_t *fb = NULL;
    uint8_t *mem = comb_tls_get(need, &fb);
    if (mem == NULL) return BM_ERR_MEMORY;
    const size_t stride = align64(nr * sizeof(float));
    float *X = (float *)(void *)mem;
    float *Y = (float *)(void *)(mem + stride);
    float *U = (float *)(void *)(mem + 2u * stride);
    float *Q = disc ? (float *)(void *)(mem + 3u * stride) : X;

    const uint32_t k0 = (uint32_t)(desc->seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(desc->seed >> 32);
    for (uint32_t i = 0u; i < n; i++) {
        float *xi = X + (size_t)i * rc;
        float *yi = Y + (size_t)i * rc;
        float *qi = Q + (size_t)i * rc;
        for (uint32_t loc = 0u; loc < rc; loc++) {
            const uint32_t g = r0 + loc;
            uint32_t rw[4];
            philox4x32_10(i, g, 0x53423031u, 0u, k0, k1, rw);
            xi[loc] = 0.0f;
            yi[loc] = 0.2f * u32_to_u01(rw[0]) - 0.1f;
            if (disc) qi[loc] = 1.0f;
        }
    }

    const int use_sme = bm_sme_present() &&
                        ((uint64_t)n * (uint64_t)n * (uint64_t)rc >= 65536ull);
    const uint32_t sme_t = (threads == 1u) ? 1u : 0u;
    const uint32_t chunks =
        threads > 1u ? (threads * 2u <= BM_POOL_MAX_CHUNKS ? threads * 2u
                                                           : BM_POOL_MAX_CHUNKS)
                     : 1u;

    for (uint32_t t = 0u; t < steps; t++) {
        if (use_sme) {
            const bm_status st = bm_sme_sgemm(n, rc, n, J_s, Q, U, sme_t);
            if (st != BM_OK) {
                free(fb);
                return st;
            }
        } else {
            sb_neon_gemm_ctx gctx = {n, rc, J_s, Q, U};
            if (threads > 1u && n >= 16u) {
                bm_pool_run(sb_neon_gemm_part, &gctx, threads,
                            n < chunks ? n : chunks);
            } else {
                sb_neon_gemm_part(&gctx, 0u, 1u);
            }
        }
        const float a_t = a0 * ((float)t / (float)steps);
        sb_euler_ctx ectx = {n, rc, desc->variant, dt, a0, a0 - a_t,
                             c0_s, h_s, U, X, Y, Q, 0u};
        if (threads > 1u && nr >= 4096u) {
            bm_pool_run(sb_euler_part, &ectx, threads, n < chunks ? n : chunks);
        } else {
            sb_euler_part(&ectx, 0u, 1u);
        }
        if (atomic_load_explicit(&ectx.nonfin, memory_order_relaxed) != 0u) {
            free(fb);
            return BM_ERR_NONFINITE;
        }
    }

    if (use_sme && n >= 256u) {
        // Compute S_f [n x rc] and U = J_s * S_f via SME SGEMM, then exact double dot.
        for (uint32_t i = 0u; i < n; i++) {
            float *xi = X + (size_t)i * rc;
            for (uint32_t loc = 0u; loc < rc; loc++) {
                const int8_t sv = xi[loc] >= 0.0f ? (int8_t)1 : (int8_t)-1;
                spins_out[(size_t)(r0 + loc) * n + i] = sv;
                xi[loc] = (float)sv;
            }
        }
        const bm_status st = bm_sme_sgemm(n, rc, n, J_s, X, U, sme_t);
        if (st != BM_OK) {
            free(fb);
            return st;
        }
        bm_status nf = BM_OK;
        for (uint32_t loc = 0u; loc < rc; loc++) {
            double eq = 0.0, el = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                const double si = (double)X[(size_t)i * rc + loc];
                eq += si * (double)U[(size_t)i * rc + loc];
                if (h_s != NULL) el += (double)h_s[i] * si;
            }
            const float ef = (float)ldexp(-0.5 * eq - el, scale_exp);
            energies_out[r0 + loc] = ef;
            if (!isfinite(ef)) nf = BM_ERR_NONFINITE;
        }
        free(fb);
        return nf;
    }

    sb_energy_ctx en = {n, r0, rc, scale_exp, J_s, h_s, X, spins_out,
                        energies_out, 0u};
    if (threads > 1u && rc >= 2u && (uint64_t)n * n * rc >= 16384ull) {
        bm_pool_run(sb_energy_part, &en, threads, rc < chunks ? rc : chunks);
    } else {
        sb_energy_part(&en, 0u, 1u);
    }
    free(fb);
    return atomic_load_explicit(&en.nonfin, memory_order_relaxed) != 0u
               ? BM_ERR_NONFINITE
               : BM_OK;
}

bm_status bm_cpu_comb_sb_f32(const bm_comb_sb_desc *desc, const float *J,
                             const float *h, int8_t *spins_out,
                             float *energies_out, int8_t *best_spins_out,
                             float *best_energy_out,
                             const bm_comb_params *params, bm_comb_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || J == NULL || spins_out == NULL ||
        energies_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_params_check(params);
    if (st != BM_OK) return st;
    st = bm_comb_sb_desc_check(desc);
    if (st != BM_OK) return st;

    const uint64_t j_bytes = (uint64_t)desc->n * (uint64_t)desc->n * 4ull;
    const uint64_t h_bytes = h != NULL ? (uint64_t)desc->n * 4ull : 0ull;
    const uint64_t sp_bytes = (uint64_t)desc->replicas * (uint64_t)desc->n;
    const uint64_t en_bytes = (uint64_t)desc->replicas * 4ull;
    const ptr_range outs[4] = {
        {spins_out, sp_bytes},
        {energies_out, en_bytes},
        {best_spins_out, best_spins_out != NULL ? (uint64_t)desc->n : 0ull},
        {best_energy_out, best_energy_out != NULL ? 4ull : 0ull}};
    const ptr_range ins[2] = {{J, j_bytes}, {h, h_bytes}};
    if (check_ptr_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    const float *J_s = NULL, *h_s = NULL;
    float *J_own = NULL, *h_own = NULL;
    int scale_exp = 0;
    float c0_s = 0.0f;
    st = bm_comb_sb_prepare_inputs(desc->n, J, h, desc->c0, 1, &J_s, &h_s,
                                   &J_own, &h_own, &scale_exp, &c0_s);
    if (st != BM_OK) return st;

    const uint64_t work =
        (uint64_t)desc->n * desc->n * desc->replicas * desc->steps * 4ull;
    const uint32_t nt = resolve_threads(params, work);
    st = bm_comb_cpu_sb_range(desc, J_s, h_s, scale_exp, c0_s, 0u,
                              desc->replicas, spins_out, energies_out, nt);
    free(J_own);
    free(h_own);
    if (st != BM_OK) return st;

    uint32_t best_idx = 0u;
    float best_e = energies_out[0];
    for (uint32_t r = 1u; r < desc->replicas; r++) {
        if (energies_out[r] < best_e) {
            best_e = energies_out[r];
            best_idx = r;
        }
    }
    if (best_energy_out != NULL) *best_energy_out = best_e;
    if (best_spins_out != NULL) {
        memcpy(best_spins_out, spins_out + (size_t)best_idx * desc->n, desc->n);
    }
    if (info != NULL) {
        info->cpu_items = desc->replicas;
        stats_from_f32(energies_out, desc->replicas, &info->output_rms,
                       &info->output_peak);
        info->best_value = (double)best_e;
        info->best_index = best_idx;
        info->converged_count = desc->replicas;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. Parallel Tempering QUBO / Ising (Replica-Exchange MCMC)
// ---------------------------------------------------------------------------

static void pt_build_ladder(uint32_t R, float beta_min, float beta_max,
                            double *betas)
{
    if (R == 1u || beta_min == beta_max) {
        for (uint32_t r = 0u; r < R; r++) betas[r] = (double)beta_min;
        return;
    }
    const double lo = (double)beta_min;
    const double ratio = log((double)beta_max / lo);
    for (uint32_t r = 0u; r < R; r++) {
        betas[r] = lo * exp(ratio * ((double)r / (double)(R - 1u)));
    }
}

static void pt_recompute_fields(uint32_t n, const float *J_s, const float *h_s,
                                const int8_t *s, float *f, double *e_out)
{
    double sd_stk[2048];
    double *sd = n <= 2048u ? sd_stk : (double *)malloc((size_t)n * sizeof(double));
    if (sd == NULL) {
        double e_quad = 0.0, e_lin = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            const float *ji = J_s + (size_t)i * n;
            double acc = 0.0;
            for (uint32_t j = 0u; j < n; j++) {
                if (j == i) continue;
                acc += (double)ji[j] * (double)s[j];
            }
            const double hi = h_s != NULL ? (double)h_s[i] : 0.0;
            f[i] = (float)(acc + hi);
            const double si = (double)s[i];
            e_quad += si * (acc + (double)ji[i] * si);
            e_lin += hi * si;
        }
        *e_out = -0.5 * e_quad - e_lin;
        return;
    }
    for (uint32_t j = 0u; j < n; j++) sd[j] = (double)s[j];
    double e_quad = 0.0, e_lin = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        const float *ji = J_s + (size_t)i * n;
        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
        uint32_t j = 0u;
        for (; j + 8u <= n; j += 8u) {
            const float32x4_t jv0 = vld1q_f32(ji + j);
            const float32x4_t jv1 = vld1q_f32(ji + j + 4);
            a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(jv0)), vld1q_f64(sd + j));
            a1 = vfmaq_f64(a1, vcvt_high_f64_f32(jv0), vld1q_f64(sd + j + 2));
            a2 = vfmaq_f64(a2, vcvt_f64_f32(vget_low_f32(jv1)), vld1q_f64(sd + j + 4));
            a3 = vfmaq_f64(a3, vcvt_high_f64_f32(jv1), vld1q_f64(sd + j + 6));
        }
        double tot = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
        for (; j < n; j++) tot += (double)ji[j] * sd[j];
        const double si = sd[i];
        const double acc = tot - (double)ji[i] * si;
        const double hi = h_s != NULL ? (double)h_s[i] : 0.0;
        f[i] = (float)(acc + hi);
        e_quad += si * tot;
        e_lin += hi * si;
    }
    if (sd != sd_stk) free(sd);
    *e_out = -0.5 * e_quad - e_lin;
}

static void pt_recompute_fields_batch(uint32_t n, const float *J_s,
                                      const float *h_s, uint32_t m,
                                      int8_t *const *sp, float *const *fp,
                                      double *e_out)
{
    if (m <= 1u || n > 2048u) {
        for (uint32_t t = 0u; t < m; t++) {
            pt_recompute_fields(n, J_s, h_s, sp[t], fp[t], &e_out[t]);
        }
        return;
    }
    double sd[4][2048];
    double eq[4] = {0.0, 0.0, 0.0, 0.0};
    double el[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint32_t t = 0u; t < m; t++) {
        const int8_t *st = sp[t];
        for (uint32_t j = 0u; j < n; j++) sd[t][j] = (double)st[j];
    }
    for (uint32_t i = 0u; i < n; i++) {
        const float *ji = J_s + (size_t)i * n;
        const double hi = h_s != NULL ? (double)h_s[i] : 0.0;
        const double jii = (double)ji[i];
        if (m == 4u) {
            float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
            float64x2_t b0 = vdupq_n_f64(0.0), b1 = vdupq_n_f64(0.0);
            float64x2_t c0 = vdupq_n_f64(0.0), c1 = vdupq_n_f64(0.0);
            float64x2_t d0 = vdupq_n_f64(0.0), d1 = vdupq_n_f64(0.0);
            uint32_t j = 0u;
            for (; j + 4u <= n; j += 4u) {
                const float32x4_t jv = vld1q_f32(ji + j);
                const float64x2_t j0 = vcvt_f64_f32(vget_low_f32(jv));
                const float64x2_t j1 = vcvt_high_f64_f32(jv);
                a0 = vfmaq_f64(a0, j0, vld1q_f64(sd[0] + j));
                a1 = vfmaq_f64(a1, j1, vld1q_f64(sd[0] + j + 2));
                b0 = vfmaq_f64(b0, j0, vld1q_f64(sd[1] + j));
                b1 = vfmaq_f64(b1, j1, vld1q_f64(sd[1] + j + 2));
                c0 = vfmaq_f64(c0, j0, vld1q_f64(sd[2] + j));
                c1 = vfmaq_f64(c1, j1, vld1q_f64(sd[2] + j + 2));
                d0 = vfmaq_f64(d0, j0, vld1q_f64(sd[3] + j));
                d1 = vfmaq_f64(d1, j1, vld1q_f64(sd[3] + j + 2));
            }
            double t0 = vaddvq_f64(vaddq_f64(a0, a1));
            double t1 = vaddvq_f64(vaddq_f64(b0, b1));
            double t2 = vaddvq_f64(vaddq_f64(c0, c1));
            double t3 = vaddvq_f64(vaddq_f64(d0, d1));
            for (; j < n; j++) {
                const double jj = (double)ji[j];
                t0 += jj * sd[0][j];
                t1 += jj * sd[1][j];
                t2 += jj * sd[2][j];
                t3 += jj * sd[3][j];
            }
            const double ts[4] = {t0, t1, t2, t3};
            for (uint32_t t = 0u; t < 4u; t++) {
                const double si = sd[t][i];
                fp[t][i] = (float)(ts[t] - jii * si + hi);
                eq[t] += si * ts[t];
                el[t] += hi * si;
            }
        } else {
            double ts[4] = {0.0, 0.0, 0.0, 0.0};
            float64x2_t acc0[4], acc1[4];
            for (uint32_t t = 0u; t < m; t++) {
                acc0[t] = vdupq_n_f64(0.0);
                acc1[t] = vdupq_n_f64(0.0);
            }
            uint32_t j = 0u;
            for (; j + 4u <= n; j += 4u) {
                const float32x4_t jv = vld1q_f32(ji + j);
                const float64x2_t j0 = vcvt_f64_f32(vget_low_f32(jv));
                const float64x2_t j1 = vcvt_high_f64_f32(jv);
                for (uint32_t t = 0u; t < m; t++) {
                    acc0[t] = vfmaq_f64(acc0[t], j0, vld1q_f64(sd[t] + j));
                    acc1[t] = vfmaq_f64(acc1[t], j1, vld1q_f64(sd[t] + j + 2));
                }
            }
            for (uint32_t t = 0u; t < m; t++) {
                ts[t] = vaddvq_f64(vaddq_f64(acc0[t], acc1[t]));
            }
            for (; j < n; j++) {
                const double jj = (double)ji[j];
                for (uint32_t t = 0u; t < m; t++) ts[t] += jj * sd[t][j];
            }
            for (uint32_t t = 0u; t < m; t++) {
                const double si = sd[t][i];
                fp[t][i] = (float)(ts[t] - jii * si + hi);
                eq[t] += si * ts[t];
                el[t] += hi * si;
            }
        }
    }
    for (uint32_t t = 0u; t < m; t++) e_out[t] = -0.5 * eq[t] - el[t];
}

typedef struct pt_epoch_ctx {
    uint32_t n;
    uint32_t r0;
    uint32_t r_cnt;
    uint32_t sweep_base;
    uint32_t n_sweeps;
    int scale_exp;
    uint32_t k0;
    uint32_t k1;
    const float *J_s;
    const float *h_s;
    const double *beta_of_rep;
    int8_t *spins;
    float *h_loc;
    double *energies;
    double *mean_e_acc;
    const uint32_t *temp_of_rep;
    const uint32_t *grp_rep;
    const uint32_t *grp_off;
    uint32_t n_grps;
    _Atomic uint32_t next_grp;
} pt_epoch_ctx;

static inline void pt_update_fields_k(uint32_t n, uint32_t i, const float *jr,
                                      uint32_t k, float *const *af,
                                      const float *ad, const float *afi)
{
    if (k == 1u) {
        float *f0 = af[0];
        const float d0 = ad[0];
        const float32x4_t vd0 = vdupq_n_f32(d0);
        uint32_t j = 0u;
        for (; j + 16u <= n; j += 16u) {
            vst1q_f32(f0 + j, vfmaq_f32(vld1q_f32(f0 + j), vd0, vld1q_f32(jr + j)));
            vst1q_f32(f0 + j + 4, vfmaq_f32(vld1q_f32(f0 + j + 4), vd0, vld1q_f32(jr + j + 4)));
            vst1q_f32(f0 + j + 8, vfmaq_f32(vld1q_f32(f0 + j + 8), vd0, vld1q_f32(jr + j + 8)));
            vst1q_f32(f0 + j + 12, vfmaq_f32(vld1q_f32(f0 + j + 12), vd0, vld1q_f32(jr + j + 12)));
        }
        for (; j + 4u <= n; j += 4u) {
            vst1q_f32(f0 + j, vfmaq_f32(vld1q_f32(f0 + j), vd0, vld1q_f32(jr + j)));
        }
        for (; j < n; j++) f0[j] = fmaf(d0, jr[j], f0[j]);
        f0[i] = afi[0];
    } else if (k == 2u) {
        float *f0 = af[0], *f1 = af[1];
        const float d0 = ad[0], d1 = ad[1];
        const float32x4_t vd0 = vdupq_n_f32(d0), vd1 = vdupq_n_f32(d1);
        uint32_t j = 0u;
        for (; j + 16u <= n; j += 16u) {
            const float32x4_t j0 = vld1q_f32(jr + j);
            const float32x4_t j1 = vld1q_f32(jr + j + 4);
            const float32x4_t j2 = vld1q_f32(jr + j + 8);
            const float32x4_t j3 = vld1q_f32(jr + j + 12);
            vst1q_f32(f0 + j, vfmaq_f32(vld1q_f32(f0 + j), vd0, j0));
            vst1q_f32(f0 + j + 4, vfmaq_f32(vld1q_f32(f0 + j + 4), vd0, j1));
            vst1q_f32(f0 + j + 8, vfmaq_f32(vld1q_f32(f0 + j + 8), vd0, j2));
            vst1q_f32(f0 + j + 12, vfmaq_f32(vld1q_f32(f0 + j + 12), vd0, j3));
            vst1q_f32(f1 + j, vfmaq_f32(vld1q_f32(f1 + j), vd1, j0));
            vst1q_f32(f1 + j + 4, vfmaq_f32(vld1q_f32(f1 + j + 4), vd1, j1));
            vst1q_f32(f1 + j + 8, vfmaq_f32(vld1q_f32(f1 + j + 8), vd1, j2));
            vst1q_f32(f1 + j + 12, vfmaq_f32(vld1q_f32(f1 + j + 12), vd1, j3));
        }
        for (; j + 4u <= n; j += 4u) {
            const float32x4_t j0 = vld1q_f32(jr + j);
            vst1q_f32(f0 + j, vfmaq_f32(vld1q_f32(f0 + j), vd0, j0));
            vst1q_f32(f1 + j, vfmaq_f32(vld1q_f32(f1 + j), vd1, j0));
        }
        for (; j < n; j++) {
            const float jv = jr[j];
            f0[j] = fmaf(d0, jv, f0[j]);
            f1[j] = fmaf(d1, jv, f1[j]);
        }
        f0[i] = afi[0];
        f1[i] = afi[1];
    } else if (k == 3u) {
        float *f0 = af[0], *f1 = af[1], *f2 = af[2];
        const float d0 = ad[0], d1 = ad[1], d2 = ad[2];
        const float32x4_t vd0 = vdupq_n_f32(d0), vd1 = vdupq_n_f32(d1), vd2 = vdupq_n_f32(d2);
        uint32_t j = 0u;
        for (; j + 16u <= n; j += 16u) {
            const float32x4_t j0 = vld1q_f32(jr + j);
            const float32x4_t j1 = vld1q_f32(jr + j + 4);
            const float32x4_t j2 = vld1q_f32(jr + j + 8);
            const float32x4_t j3 = vld1q_f32(jr + j + 12);
            vst1q_f32(f0 + j, vfmaq_f32(vld1q_f32(f0 + j), vd0, j0));
            vst1q_f32(f0 + j + 4, vfmaq_f32(vld1q_f32(f0 + j + 4), vd0, j1));
            vst1q_f32(f0 + j + 8, vfmaq_f32(vld1q_f32(f0 + j + 8), vd0, j2));
            vst1q_f32(f0 + j + 12, vfmaq_f32(vld1q_f32(f0 + j + 12), vd0, j3));
            vst1q_f32(f1 + j, vfmaq_f32(vld1q_f32(f1 + j), vd1, j0));
            vst1q_f32(f1 + j + 4, vfmaq_f32(vld1q_f32(f1 + j + 4), vd1, j1));
            vst1q_f32(f1 + j + 8, vfmaq_f32(vld1q_f32(f1 + j + 8), vd1, j2));
            vst1q_f32(f1 + j + 12, vfmaq_f32(vld1q_f32(f1 + j + 12), vd1, j3));
            vst1q_f32(f2 + j, vfmaq_f32(vld1q_f32(f2 + j), vd2, j0));
            vst1q_f32(f2 + j + 4, vfmaq_f32(vld1q_f32(f2 + j + 4), vd2, j1));
            vst1q_f32(f2 + j + 8, vfmaq_f32(vld1q_f32(f2 + j + 8), vd2, j2));
            vst1q_f32(f2 + j + 12, vfmaq_f32(vld1q_f32(f2 + j + 12), vd2, j3));
        }
        for (; j + 4u <= n; j += 4u) {
            const float32x4_t j0 = vld1q_f32(jr + j);
            vst1q_f32(f0 + j, vfmaq_f32(vld1q_f32(f0 + j), vd0, j0));
            vst1q_f32(f1 + j, vfmaq_f32(vld1q_f32(f1 + j), vd1, j0));
            vst1q_f32(f2 + j, vfmaq_f32(vld1q_f32(f2 + j), vd2, j0));
        }
        for (; j < n; j++) {
            const float jv = jr[j];
            f0[j] = fmaf(d0, jv, f0[j]);
            f1[j] = fmaf(d1, jv, f1[j]);
            f2[j] = fmaf(d2, jv, f2[j]);
        }
        f0[i] = afi[0];
        f1[i] = afi[1];
        f2[i] = afi[2];
    } else {
        float *f0 = af[0], *f1 = af[1], *f2 = af[2], *f3 = af[3];
        const float d0 = ad[0], d1 = ad[1], d2 = ad[2], d3 = ad[3];
        const float32x4_t vd0 = vdupq_n_f32(d0), vd1 = vdupq_n_f32(d1);
        const float32x4_t vd2 = vdupq_n_f32(d2), vd3 = vdupq_n_f32(d3);
        uint32_t j = 0u;
        for (; j + 16u <= n; j += 16u) {
            const float32x4_t j0 = vld1q_f32(jr + j);
            const float32x4_t j1 = vld1q_f32(jr + j + 4);
            const float32x4_t j2 = vld1q_f32(jr + j + 8);
            const float32x4_t j3 = vld1q_f32(jr + j + 12);
            vst1q_f32(f0 + j, vfmaq_f32(vld1q_f32(f0 + j), vd0, j0));
            vst1q_f32(f0 + j + 4, vfmaq_f32(vld1q_f32(f0 + j + 4), vd0, j1));
            vst1q_f32(f0 + j + 8, vfmaq_f32(vld1q_f32(f0 + j + 8), vd0, j2));
            vst1q_f32(f0 + j + 12, vfmaq_f32(vld1q_f32(f0 + j + 12), vd0, j3));
            vst1q_f32(f1 + j, vfmaq_f32(vld1q_f32(f1 + j), vd1, j0));
            vst1q_f32(f1 + j + 4, vfmaq_f32(vld1q_f32(f1 + j + 4), vd1, j1));
            vst1q_f32(f1 + j + 8, vfmaq_f32(vld1q_f32(f1 + j + 8), vd1, j2));
            vst1q_f32(f1 + j + 12, vfmaq_f32(vld1q_f32(f1 + j + 12), vd1, j3));
            vst1q_f32(f2 + j, vfmaq_f32(vld1q_f32(f2 + j), vd2, j0));
            vst1q_f32(f2 + j + 4, vfmaq_f32(vld1q_f32(f2 + j + 4), vd2, j1));
            vst1q_f32(f2 + j + 8, vfmaq_f32(vld1q_f32(f2 + j + 8), vd2, j2));
            vst1q_f32(f2 + j + 12, vfmaq_f32(vld1q_f32(f2 + j + 12), vd2, j3));
            vst1q_f32(f3 + j, vfmaq_f32(vld1q_f32(f3 + j), vd3, j0));
            vst1q_f32(f3 + j + 4, vfmaq_f32(vld1q_f32(f3 + j + 4), vd3, j1));
            vst1q_f32(f3 + j + 8, vfmaq_f32(vld1q_f32(f3 + j + 8), vd3, j2));
            vst1q_f32(f3 + j + 12, vfmaq_f32(vld1q_f32(f3 + j + 12), vd3, j3));
        }
        for (; j + 4u <= n; j += 4u) {
            const float32x4_t j0 = vld1q_f32(jr + j);
            vst1q_f32(f0 + j, vfmaq_f32(vld1q_f32(f0 + j), vd0, j0));
            vst1q_f32(f1 + j, vfmaq_f32(vld1q_f32(f1 + j), vd1, j0));
            vst1q_f32(f2 + j, vfmaq_f32(vld1q_f32(f2 + j), vd2, j0));
            vst1q_f32(f3 + j, vfmaq_f32(vld1q_f32(f3 + j), vd3, j0));
        }
        for (; j < n; j++) {
            const float jv = jr[j];
            f0[j] = fmaf(d0, jv, f0[j]);
            f1[j] = fmaf(d1, jv, f1[j]);
            f2[j] = fmaf(d2, jv, f2[j]);
            f3[j] = fmaf(d3, jv, f3[j]);
        }
        f0[i] = afi[0];
        f1[i] = afi[1];
        f2[i] = afi[2];
        f3[i] = afi[3];
    }
}

static void pt_epoch_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    (void)idx;
    (void)chunks;
    pt_epoch_ctx *c = (pt_epoch_ctx *)vctx;
    const uint32_t n = c->n;
    const int se = c->scale_exp;

    for (;;) {
        const uint32_t gi =
            atomic_fetch_add_explicit(&c->next_grp, 1u, memory_order_relaxed);
        if (gi >= c->n_grps) break;
        const uint32_t g0 = c->grp_off[gi];
        const uint32_t m = c->grp_off[gi + 1u] - g0;
        uint32_t rv[4];
        int8_t *sp[4];
        float *fp[4];
        double ev[4], bv[4], acc_m[4];
        float bvf[4];
        uint32_t ts[4];
        for (uint32_t t = 0u; t < m; t++) {
            const uint32_t r = c->grp_rep[g0 + t];
            rv[t] = r;
            sp[t] = c->spins + (size_t)r * n;
            fp[t] = c->h_loc + (size_t)r * n;
            ev[t] = c->energies[r];
            bv[t] = c->beta_of_rep[r];
            bvf[t] = (float)bv[t];
            ts[t] = c->temp_of_rep[r];
            acc_m[t] = 0.0;
        }

        for (uint32_t sw = 0u; sw < c->n_sweeps; sw++) {
            const uint32_t gsw = c->sweep_base + sw;
            for (uint32_t i0 = 0u; i0 < n; i0 += 4u) {
                uint32_t rw[4][4];
                uint8_t have_rng[4] = {0u, 0u, 0u, 0u};
                const uint32_t qlim = (i0 + 4u <= n) ? 4u : (n - i0);
                for (uint32_t q = 0u; q < qlim; q++) {
                    const uint32_t i = i0 + q;
                    float *af[4];
                    float ad[4], afi[4];
                    uint32_t k = 0u;
                    for (uint32_t t = 0u; t < m; t++) {
                        const int8_t si = sp[t][i];
                        const float fi = fp[t][i];
                        const float dE = 2.0f * (float)si * fi;
                        int accept = 0;
                        if (dE <= 0.0f) {
                            accept = 1;
                        } else {
                            const float xf =
                                (se == 0)
                                    ? (bvf[t] * dE)
                                    : (float)ldexp(bv[t] * (double)dE, se);
                            if (xf < 88.0f) {
                                if (!have_rng[t]) {
                                    philox4x32_10(i0 >> 2, rv[t], gsw,
                                                  0x50543031u, c->k0, c->k1,
                                                  rw[t]);
                                    have_rng[t] = 1u;
                                }
                                const float u = u32_to_u01(rw[t][q]);
                                if (u < expf(-xf)) accept = 1;
                            }
                        }
                        if (accept) {
                            const int8_t sn = (int8_t)(-si);
                            sp[t][i] = sn;
                            ev[t] += (double)dE;
                            af[k] = fp[t];
                            ad[k] = 2.0f * (float)sn;
                            afi[k] = fi;
                            k++;
                        }
                    }
                    if (k > 0u) {
                        pt_update_fields_k(n, i, c->J_s + (size_t)i * n, k, af,
                                           ad, afi);
                    }
                }
            }
            if (((gsw + 1u) & 63u) == 0u) {
                pt_recompute_fields_batch(n, c->J_s, c->h_s, m, sp, fp, ev);
            }
            for (uint32_t t = 0u; t < m; t++) acc_m[t] += ev[t];
        }
        for (uint32_t t = 0u; t < m; t++) {
            c->energies[rv[t]] = ev[t];
            if (c->mean_e_acc != NULL) c->mean_e_acc[ts[t]] += acc_m[t];
        }
    }
}

typedef struct pt_init_ctx {
    uint32_t n;
    uint32_t r0;
    uint32_t rc;
    uint32_t k0;
    uint32_t k1;
    const float *J_s;
    const float *h_s;
    const int8_t *init_spins;
    int8_t *spins;
    float *h_loc;
    double *energies;
} pt_init_ctx;

static void pt_init_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    const pt_init_ctx *c = (const pt_init_ctx *)vctx;
    const uint32_t n = c->n, rc = c->rc;
    const uint32_t j0 = (uint32_t)((uint64_t)rc * idx / chunks);
    const uint32_t j1 = (uint32_t)((uint64_t)rc * (idx + 1u) / chunks);
    for (uint32_t loc = j0; loc < j1; ) {
        const uint32_t m = (j1 - loc >= 4u) ? 4u : (j1 - loc);
        int8_t *sp[4];
        float *fp[4];
        double ev[4];
        for (uint32_t t = 0u; t < m; t++) {
            const uint32_t r = c->r0 + loc + t;
            int8_t *s = c->spins + (size_t)r * n;
            sp[t] = s;
            fp[t] = c->h_loc + (size_t)r * n;
            if (c->init_spins != NULL) {
                memcpy(s, c->init_spins + (size_t)r * n, n);
            } else {
                for (uint32_t i = 0u; i < n; i += 4u) {
                    uint32_t rw[4];
                    philox4x32_10(i >> 2, r, 0u, 0x5054494Eu, c->k0, c->k1, rw);
                    for (uint32_t q = 0u; q < 4u && i + q < n; q++) {
                        s[i + q] = (rw[q] & 1u) ? (int8_t)1 : (int8_t)-1;
                    }
                }
            }
        }
        pt_recompute_fields_batch(n, c->J_s, c->h_s, m, sp, fp, ev);
        for (uint32_t t = 0u; t < m; t++) {
            c->energies[c->r0 + loc + t] = ev[t];
        }
        loc += m;
    }
}

static void pt_init_range_mt(uint32_t n, uint64_t seed, const float *J_s,
                             const float *h_s, const int8_t *init_spins,
                             uint32_t r0, uint32_t r1, int8_t *spins,
                             float *h_loc, double *energies, uint32_t threads)
{
    if (r1 <= r0) return;
    const uint32_t rc = r1 - r0;
    pt_init_ctx ctx = {n,
                       r0,
                       rc,
                       (uint32_t)(seed & 0xFFFFFFFFull),
                       (uint32_t)(seed >> 32),
                       J_s,
                       h_s,
                       init_spins,
                       spins,
                       h_loc,
                       energies};
    const uint32_t chunks = threads > 1u ? (rc < threads ? rc : threads) : 1u;
    if (chunks > 1u && (uint64_t)n * n * rc >= 65536ull) {
        bm_pool_run(pt_init_part, &ctx, threads,
                    chunks <= BM_POOL_MAX_CHUNKS ? chunks : BM_POOL_MAX_CHUNKS);
    } else {
        pt_init_part(&ctx, 0u, 1u);
    }
}

HIDDEN void bm_comb_cpu_pt_init_range(uint32_t n, uint64_t seed,
                                      const float *J_s, const float *h_s,
                                      const int8_t *init_spins, uint32_t r0,
                                      uint32_t r1, int8_t *spins, float *h_loc,
                                      double *energies)
{
    if (r1 <= r0) return;
    const uint64_t work = (uint64_t)n * n * (r1 - r0);
    const uint32_t nt = resolve_threads(NULL, work);
    pt_init_range_mt(n, seed, J_s, h_s, init_spins, r0, r1, spins, h_loc,
                     energies, nt);
}

HIDDEN double bm_comb_cpu_pt_exact_energy(uint32_t n, const float *J_s,
                                          const float *h_s, const int8_t *s)
{
    double e_quad = 0.0, e_lin = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        const float *ji = J_s + (size_t)i * n;
        double acc = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            acc += (double)ji[j] * (double)s[j];
        }
        const double si = (double)s[i];
        e_quad += si * acc;
        if (h_s != NULL) e_lin += (double)h_s[i] * si;
    }
    return -0.5 * e_quad - e_lin;
}

HIDDEN bm_status bm_comb_cpu_pt_epoch_range(
    uint32_t n, uint64_t seed, int scale_exp, const float *J_s,
    const float *h_s, const double *beta_of_rep, const uint32_t *temp_of_rep,
    uint32_t r0, uint32_t r1, uint32_t sweep_base, uint32_t n_sweeps,
    int8_t *spins, float *h_loc, double *energies, double *mean_e_acc,
    uint32_t threads)
{
    if (r1 <= r0 || n_sweeps == 0u) return BM_OK;
    const uint32_t rc = r1 - r0;
    const uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(seed >> 32);

    // Order replicas hottest-first (lowest beta first) so dynamic work-stealing
    // dispatches high-acceptance replicas first and eliminates tail stragglers.
    uint32_t rep_stk[256], off_stk[257];
    uint32_t *grp_rep =
        rc <= 256u ? rep_stk : (uint32_t *)malloc((size_t)rc * sizeof(uint32_t));
    uint32_t *grp_off =
        rc <= 256u ? off_stk
                   : (uint32_t *)malloc(((size_t)rc + 1u) * sizeof(uint32_t));
    if (grp_rep == NULL || grp_off == NULL) {
        if (grp_rep != rep_stk) free(grp_rep);
        if (grp_off != off_stk) free(grp_off);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < rc; i++) grp_rep[i] = r0 + i;
    // Insertion sort by beta_of_rep (rc is typically <= 128; O(rc^2) < 1 us).
    if (rc <= 256u) {
        for (uint32_t i = 1u; i < rc; i++) {
            const uint32_t key = grp_rep[i];
            const double kb = beta_of_rep[key];
            uint32_t j = i;
            while (j > 0u && beta_of_rep[grp_rep[j - 1u]] > kb) {
                grp_rep[j] = grp_rep[j - 1u];
                j--;
            }
            grp_rep[j] = key;
        }
    }
    // Partition into lockstep groups: use pairs (size 2) when rc <= 40 to keep
    // all 10 P-cores balanced, quads (size 4) when rc > 40 for 4x J row reuse.
    uint32_t n_grps = 0u, pos = 0u;
    const uint32_t hot_pair_lim =
        (threads > 1u && rc > 8u && rc <= 40u) ? rc : 0u;
    while (pos < rc) {
        grp_off[n_grps++] = pos;
        const uint32_t gsz = (pos < hot_pair_lim) ? 2u : 4u;
        pos += (rc - pos < gsz) ? (rc - pos) : gsz;
    }
    grp_off[n_grps] = rc;

    pt_epoch_ctx ctx = {n,           r0,        rc,          sweep_base,
                        n_sweeps,    scale_exp, k0,          k1,
                        J_s,         h_s,       beta_of_rep, spins,
                        h_loc,       energies,  mean_e_acc,  temp_of_rep,
                        grp_rep,     grp_off,   n_grps,      0u};
    const uint32_t chunks =
        threads > 1u ? (n_grps < threads ? n_grps : threads) : 1u;
    if (chunks > 1u) {
        bm_pool_run(pt_epoch_part, &ctx, threads,
                    chunks <= BM_POOL_MAX_CHUNKS ? chunks : BM_POOL_MAX_CHUNKS);
    } else {
        pt_epoch_part(&ctx, 0u, 1u);
    }
    if (grp_rep != rep_stk) free(grp_rep);
    if (grp_off != off_stk) free(grp_off);
    return BM_OK;
}

HIDDEN void bm_comb_pt_swap_step(uint32_t R, uint64_t seed, uint32_t swap_idx,
                                 int scale_exp, const double *betas,
                                 const double *energies, uint32_t *rep_of_temp,
                                 uint32_t *temp_of_rep, double *beta_of_rep)
{
    if (R < 2u) return;
    const uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(seed >> 32);
    const uint32_t start = swap_idx & 1u;
    for (uint32_t t = start; t + 1u < R; t += 2u) {
        const uint32_t r0 = rep_of_temp[t];
        const uint32_t r1 = rep_of_temp[t + 1u];
        const double db = betas[t + 1u] - betas[t];
        const double dE = energies[r1] - energies[r0];
        const double arg = ldexp(db * dE, scale_exp);
        int do_swap = 0;
        if (arg >= 0.0) {
            do_swap = 1;
        } else if (arg > -88.0) {
            uint32_t rw[4];
            philox4x32_10(t >> 1, swap_idx, 0x50545357u, 0u, k0, k1, rw);
            if ((double)u32_to_u01(rw[0]) < exp(arg)) do_swap = 1;
        }
        if (do_swap) {
            rep_of_temp[t] = r1;
            rep_of_temp[t + 1u] = r0;
            temp_of_rep[r0] = t + 1u;
            temp_of_rep[r1] = t;
            beta_of_rep[r0] = betas[t + 1u];
            beta_of_rep[r1] = betas[t];
        }
    }
}

typedef struct pt_fin_ctx {
    uint32_t n;
    uint32_t R;
    uint32_t sweeps;
    int scale_exp;
    const float *J_s;
    const float *h_s;
    const uint32_t *rep_of_temp;
    int8_t *spins;
    float *h_loc;
    const double *mean_acc;
    int8_t *spins_out;
    float *energies_out;
    float *mean_energies_out;
    _Atomic uint32_t nonfin;
} pt_fin_ctx;

static void pt_finalize_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    pt_fin_ctx *c = (pt_fin_ctx *)vctx;
    const uint32_t n = c->n, R = c->R;
    const uint32_t t0 = (uint32_t)((uint64_t)R * idx / chunks);
    const uint32_t t1 = (uint32_t)((uint64_t)R * (idx + 1u) / chunks);
    uint32_t nf = 0u;
    for (uint32_t t = t0; t < t1; ) {
        const uint32_t m = (t1 - t >= 4u) ? 4u : (t1 - t);
        int8_t *sp[4];
        float *fp[4];
        double ev[4];
        for (uint32_t q = 0u; q < m; q++) {
            const uint32_t r = c->rep_of_temp[t + q];
            sp[q] = c->spins + (size_t)r * n;
            fp[q] = c->h_loc + (size_t)r * n;
            memcpy(c->spins_out + (size_t)(t + q) * n, sp[q], n);
        }
        pt_recompute_fields_batch(n, c->J_s, c->h_s, m, sp, fp, ev);
        for (uint32_t q = 0u; q < m; q++) {
            const float ef = (float)ldexp(ev[q], c->scale_exp);
            c->energies_out[t + q] = ef;
            if (!isfinite(ef)) nf = 1u;
            if (c->mean_energies_out != NULL) {
                const float mf = (float)ldexp(
                    c->mean_acc[t + q] / (double)c->sweeps, c->scale_exp);
                c->mean_energies_out[t + q] = mf;
                if (!isfinite(mf)) nf = 1u;
            }
        }
        t += m;
    }
    if (nf != 0u) {
        atomic_store_explicit(&c->nonfin, 1u, memory_order_relaxed);
    }
}

bm_status bm_cpu_comb_pt_f32(const bm_comb_pt_desc *desc, const float *J,
                             const float *h, const int8_t *init_spins,
                             int8_t *spins_out, float *energies_out,
                             float *mean_energies_out, int8_t *best_spins_out,
                             float *best_energy_out,
                             const bm_comb_params *params, bm_comb_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || J == NULL || spins_out == NULL ||
        energies_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_params_check(params);
    if (st != BM_OK) return st;
    st = bm_comb_pt_desc_check(desc);
    if (st != BM_OK) return st;

    const uint32_t n = desc->n, R = desc->replicas;
    const uint64_t j_bytes = (uint64_t)n * (uint64_t)n * 4ull;
    const uint64_t h_bytes = h != NULL ? (uint64_t)n * 4ull : 0ull;
    const uint64_t sp_bytes = (uint64_t)R * (uint64_t)n;
    const uint64_t en_bytes = (uint64_t)R * 4ull;
    const ptr_range outs[5] = {
        {spins_out, sp_bytes},
        {energies_out, en_bytes},
        {mean_energies_out, mean_energies_out != NULL ? en_bytes : 0ull},
        {best_spins_out, best_spins_out != NULL ? (uint64_t)n : 0ull},
        {best_energy_out, best_energy_out != NULL ? 4ull : 0ull}};
    const ptr_range ins[3] = {
        {J, j_bytes},
        {h, h_bytes},
        {init_spins, init_spins != NULL ? sp_bytes : 0ull}};
    if (check_ptr_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

    // Validate J, h finiteness FIRST (NONFINITE strictly outranks RANGE).
    const float *J_s = NULL, *h_s = NULL;
    float *J_own = NULL, *h_own = NULL;
    int scale_exp = 0;
    float dummy_c0 = 0.0f;
    st = bm_comb_sb_prepare_inputs(n, J, h, 0.0f, 0, &J_s, &h_s, &J_own, &h_own,
                                   &scale_exp, &dummy_c0);
    if (st != BM_OK) return st;
    if (init_spins != NULL) {
        for (uint64_t k = 0ull; k < sp_bytes; k++) {
            if (init_spins[k] != (int8_t)-1 && init_spins[k] != (int8_t)1) {
                free(J_own);
                free(h_own);
                return BM_ERR_RANGE;
            }
        }
    }

    const size_t s_sp = align64((size_t)sp_bytes);
    const size_t s_hl = align64((size_t)sp_bytes * sizeof(float));
    const size_t s_d = align64((size_t)R * sizeof(double));
    const size_t s_u = align64((size_t)R * sizeof(uint32_t));
    const size_t need = s_sp + s_hl + 4u * s_d + 2u * s_u;
    uint8_t *fb = NULL;
    uint8_t *mem = comb_tls_get(need, &fb);
    if (mem == NULL) {
        free(J_own);
        free(h_own);
        return BM_ERR_MEMORY;
    }
    int8_t *spins = (int8_t *)(void *)mem;
    float *h_loc = (float *)(void *)(mem + s_sp);
    double *betas = (double *)(void *)(mem + s_sp + s_hl);
    double *beta_of_rep = (double *)(void *)(mem + s_sp + s_hl + s_d);
    double *energies = (double *)(void *)(mem + s_sp + s_hl + 2u * s_d);
    double *mean_acc = (double *)(void *)(mem + s_sp + s_hl + 3u * s_d);
    uint32_t *rep_of_temp = (uint32_t *)(void *)(mem + s_sp + s_hl + 4u * s_d);
    uint32_t *temp_of_rep =
        (uint32_t *)(void *)(mem + s_sp + s_hl + 4u * s_d + s_u);
    memset(mean_acc, 0, (size_t)R * sizeof(double));

    const uint32_t sw_int =
        desc->swap_interval == 0u ? 1u : desc->swap_interval;
    const uint64_t work = (uint64_t)n * n * R * desc->sweeps;
    const uint32_t nt = resolve_threads(params, work);

    pt_build_ladder(R, desc->beta_min, desc->beta_max, betas);
    for (uint32_t r = 0u; r < R; r++) {
        rep_of_temp[r] = r;
        temp_of_rep[r] = r;
        beta_of_rep[r] = betas[r];
    }
    pt_init_range_mt(n, desc->seed, J_s, h_s, init_spins, 0u, R, spins, h_loc,
                     energies, nt);

    uint32_t sw = 0u, swap_idx = 0u;
    while (sw < desc->sweeps) {
        const uint32_t step =
            (desc->sweeps - sw < sw_int) ? (desc->sweeps - sw) : sw_int;
        st = bm_comb_cpu_pt_epoch_range(
            n, desc->seed, scale_exp, J_s, h_s, beta_of_rep, temp_of_rep, 0u, R,
            sw, step, spins, h_loc, energies,
            mean_energies_out != NULL ? mean_acc : NULL, nt);
        if (st != BM_OK) {
            free(J_own);
            free(h_own);
            free(fb);
            return st;
        }
        sw += step;
        if (sw < desc->sweeps && sw_int <= desc->sweeps) {
            bm_comb_pt_swap_step(R, desc->seed, swap_idx++, scale_exp, betas,
                                 energies, rep_of_temp, temp_of_rep,
                                 beta_of_rep);
        }
    }

    // Recompute exact final energy in temperature order 0 .. R-1 in parallel.
    pt_fin_ctx fctx = {n,          R,          desc->sweeps,      scale_exp,
                       J_s,        h_s,        rep_of_temp,       spins,
                       h_loc,      mean_acc,   spins_out,         energies_out,
                       mean_energies_out,      0u};
    const uint32_t fchunks = nt > 1u ? (R < nt ? R : nt) : 1u;
    if (fchunks > 1u && (uint64_t)n * n * R >= 65536ull) {
        bm_pool_run(pt_finalize_part, &fctx, nt,
                    fchunks <= BM_POOL_MAX_CHUNKS ? fchunks : BM_POOL_MAX_CHUNKS);
    } else {
        pt_finalize_part(&fctx, 0u, 1u);
    }
    const bm_status out_st =
        atomic_load_explicit(&fctx.nonfin, memory_order_relaxed) != 0u
            ? BM_ERR_NONFINITE
            : BM_OK;
    free(J_own);
    free(h_own);
    free(fb);
    if (out_st != BM_OK) return out_st;

    uint32_t best_idx = 0u;
    float best_e = energies_out[0];
    for (uint32_t t = 1u; t < R; t++) {
        if (energies_out[t] < best_e) {
            best_e = energies_out[t];
            best_idx = t;
        }
    }

    if (best_energy_out != NULL) *best_energy_out = best_e;
    if (best_spins_out != NULL) {
        memcpy(best_spins_out, spins_out + (size_t)best_idx * n, n);
    }
    if (info != NULL) {
        info->cpu_items = R;
        stats_from_f32(energies_out, R, &info->output_rms, &info->output_peak);
        info->best_value = (double)best_e;
        info->best_index = best_idx;
        info->converged_count = R;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. Batched Multi-Start 2-Opt + Or-Opt1 Traveling Salesman (TSP)
// ---------------------------------------------------------------------------

static inline uint64_t tsp_geom_floats_one(uint32_t n, uint32_t kind)
{
    if (kind == BM_COMB_TSP_COORDS_2D) return (uint64_t)n * 2ull;
    if (kind == BM_COMB_TSP_COORDS_3D) return (uint64_t)n * 3ull;
    return (uint64_t)n * (uint64_t)n;
}

static inline float tsp_dist_2d(float x0, float y0, float x1, float y1)
{
    const float dx = x0 - x1;
    const float dy = y0 - y1;
    return sqrtf(fmaf(dx, dx, dy * dy));
}

static inline float tsp_dist_3d(float x0, float y0, float z0, float x1,
                                float y1, float z1)
{
    const float dx = x0 - x1;
    const float dy = y0 - y1;
    const float dz = z0 - z1;
    return sqrtf(fmaf(dx, dx, fmaf(dy, dy, dz * dz)));
}

static bm_status tsp_validate_geom(const float *geom, uint32_t n, uint32_t kind,
                                   int *scale_exp_out)
{
    const uint64_t cnt = tsp_geom_floats_one(n, kind);
    float max_abs = 0.0f;
    int bad_range = 0;
    for (uint64_t k = 0ull; k < cnt; k++) {
        const float v = geom[k];
        if (!isfinite(v)) return BM_ERR_NONFINITE;
        if (kind == BM_COMB_TSP_DIST_MAT && v < 0.0f) bad_range = 1;
        const float a = fabsf(v);
        if (a > max_abs) max_abs = a;
    }
    if (bad_range) return BM_ERR_RANGE;
    int se = 0;
    if (max_abs > 0.0f) (void)frexpf(max_abs, &se);
    *scale_exp_out = se;
    return BM_OK;
}

typedef struct tsp_range_ctx {
    const bm_comb_tsp_desc *desc;
    const float *geom;
    const uint32_t *init_tours;
    uint32_t b0;
    uint32_t b1;
    int shared_se;
    uint32_t *tours_out;
    float *lengths_out;
    uint32_t *converged_out;
    uint32_t *iters_out;
    _Atomic uint32_t err_flags; // bit0=RANGE, bit1=NONFIN, bit2=MEM
} tsp_range_ctx;

static void tsp_solve_one(const bm_comb_tsp_desc *desc, const float *geom_b,
                          int se, const uint32_t *init_b, uint32_t b_global,
                          uint32_t *tour_out, float *len_out,
                          uint32_t *conv_out, uint32_t *iter_out,
                          _Atomic uint32_t *err_flags)
{
    const uint32_t n = desc->n;
    const uint32_t kind = desc->input_kind;
    const uint32_t max_it = desc->max_iters == 0u ? 4u * n : desc->max_iters;
    const int do_or1 = (desc->flags & BM_COMB_TSP_FLAG_OR_OPT1) != 0u;
    const int first_imp = (desc->flags & BM_COMB_TSP_FLAG_FIRST_IMP) != 0u;

    const size_t need = align64((size_t)n * sizeof(uint32_t)) +
                        align64((size_t)(n + 4u) * sizeof(float)) *
                            (kind == BM_COMB_TSP_COORDS_3D ? 4u : 3u) +
                        align64((size_t)n * sizeof(uint8_t));
    uint8_t *fb = NULL;
    uint8_t *mem = comb_tls_get(need, &fb);
    if (mem == NULL) {
        atomic_fetch_or_explicit(err_flags, 4u, memory_order_relaxed);
        return;
    }
    uint32_t *pi = (uint32_t *)(void *)mem;
    size_t off = align64((size_t)n * sizeof(uint32_t));
    float *cx = (float *)(void *)(mem + off);
    off += align64((size_t)(n + 4u) * sizeof(float));
    float *cy = (float *)(void *)(mem + off);
    off += align64((size_t)(n + 4u) * sizeof(float));
    float *cz = NULL;
    if (kind == BM_COMB_TSP_COORDS_3D) {
        cz = (float *)(void *)(mem + off);
        off += align64((size_t)(n + 4u) * sizeof(float));
    }
    float *elen = (float *)(void *)(mem + off);
    off += align64((size_t)(n + 4u) * sizeof(float));
    uint8_t *seen = mem + off;

    if (init_b != NULL) {
        memset(seen, 0, n);
        for (uint32_t i = 0u; i < n; i++) {
            const uint32_t c = init_b[i];
            if (c >= n || seen[c] != 0u) {
                atomic_fetch_or_explicit(err_flags, 1u, memory_order_relaxed);
                free(fb);
                return;
            }
            seen[c] = 1u;
            pi[i] = c;
        }
    } else {
        for (uint32_t i = 0u; i < n; i++) pi[i] = i;
        const uint32_t k0 = (uint32_t)(desc->seed & 0xFFFFFFFFull);
        const uint32_t k1 = (uint32_t)(desc->seed >> 32);
        for (uint32_t i = n - 1u; i > 0u; i--) {
            uint32_t rw[4];
            philox4x32_10(i >> 2, b_global, 0x54535031u, 0u, k0, k1, rw);
            const uint32_t j =
                (uint32_t)(((uint64_t)rw[i & 3u] * (uint64_t)(i + 1u)) >> 32);
            const uint32_t tmp = pi[i];
            pi[i] = pi[j];
            pi[j] = tmp;
        }
    }

    // Load scaled coordinates along tour order (for 2D/3D).
    if (kind == BM_COMB_TSP_COORDS_2D) {
        for (uint32_t k = 0u; k < n; k++) {
            const uint32_t city = pi[k];
            cx[k] = ldexpf(geom_b[(size_t)city * 2u], -se);
            cy[k] = ldexpf(geom_b[(size_t)city * 2u + 1u], -se);
        }
        cx[n] = cx[0];
        cy[n] = cy[0];
    } else if (kind == BM_COMB_TSP_COORDS_3D) {
        for (uint32_t k = 0u; k < n; k++) {
            const uint32_t city = pi[k];
            cx[k] = ldexpf(geom_b[(size_t)city * 3u], -se);
            cy[k] = ldexpf(geom_b[(size_t)city * 3u + 1u], -se);
            cz[k] = ldexpf(geom_b[(size_t)city * 3u + 2u], -se);
        }
        cx[n] = cx[0];
        cy[n] = cy[0];
        cz[n] = cz[0];
    }

    for (uint32_t k = 0u; k < n; k++) {
        const uint32_t kn = (k + 1u == n) ? 0u : k + 1u;
        if (kind == BM_COMB_TSP_COORDS_2D) {
            elen[k] = tsp_dist_2d(cx[k], cy[k], cx[kn], cy[kn]);
        } else if (kind == BM_COMB_TSP_COORDS_3D) {
            elen[k] = tsp_dist_3d(cx[k], cy[k], cz[k], cx[kn], cy[kn], cz[kn]);
        } else {
            elen[k] = ldexpf(geom_b[(size_t)pi[k] * n + pi[kn]], -se);
        }
    }

    uint32_t iters = 0u;
    uint32_t converged = 0u;
    while (iters < max_it) {
        float best_gain = 0.0f;
        uint32_t best_i = 0u, best_j = 0u;
        int found = 0;

        for (uint32_t i = 0u; i + 2u < n; i++) {
            const uint32_t j_end = (i == 0u) ? (n - 1u) : n;
            const float ei = elen[i];
            if (kind == BM_COMB_TSP_COORDS_2D) {
                const float ax = cx[i], ay = cy[i];
                const float bx = cx[i + 1u], by = cy[i + 1u];
                const float32x4_t vax = vdupq_n_f32(ax), vay = vdupq_n_f32(ay);
                const float32x4_t vbx = vdupq_n_f32(bx), vby = vdupq_n_f32(by);
                const float32x4_t vei = vdupq_n_f32(ei);
                const float32x4_t veps = vdupq_n_f32(1e-6f);
                uint32_t j = i + 2u;
                for (; j + 4u <= j_end; j += 4u) {
                    const float32x4_t vcx = vld1q_f32(cx + j);
                    const float32x4_t vcy = vld1q_f32(cy + j);
                    const float32x4_t vdx = vld1q_f32(cx + j + 1u);
                    const float32x4_t vdy = vld1q_f32(cy + j + 1u);
                    const float32x4_t dac =
                        vsqrtq_f32(vfmaq_f32(vmulq_f32(vsubq_f32(vax, vcx),
                                                       vsubq_f32(vax, vcx)),
                                             vsubq_f32(vay, vcy),
                                             vsubq_f32(vay, vcy)));
                    const float32x4_t dbd =
                        vsqrtq_f32(vfmaq_f32(vmulq_f32(vsubq_f32(vbx, vdx),
                                                       vsubq_f32(vbx, vdx)),
                                             vsubq_f32(vby, vdy),
                                             vsubq_f32(vby, vdy)));
                    const float32x4_t cur = vaddq_f32(vei, vld1q_f32(elen + j));
                    const float32x4_t gain =
                        vsubq_f32(cur, vaddq_f32(dac, dbd));
                    const float32x4_t thr =
                        vmaxq_f32(vmulq_f32(veps, cur), vdupq_n_f32(best_gain));
                    if (vmaxvq_u32(vcgtq_f32(gain, thr)) != 0u) {
                        float g4[4], c4[4];
                        vst1q_f32(g4, gain);
                        vst1q_f32(c4, cur);
                        for (uint32_t q = 0u; q < 4u; q++) {
                            if (g4[q] > 1e-6f * c4[q] && g4[q] > best_gain) {
                                best_gain = g4[q];
                                best_i = i;
                                best_j = j + q;
                                found = 1;
                                if (first_imp) break;
                            }
                        }
                        if (found && first_imp) break;
                    }
                }
                if (!(found && first_imp)) {
                    for (; j < j_end; j++) {
                        const float cur = ei + elen[j];
                        const float alt =
                            tsp_dist_2d(ax, ay, cx[j], cy[j]) +
                            tsp_dist_2d(bx, by, cx[j + 1u], cy[j + 1u]);
                        const float gain = cur - alt;
                        if (gain > 1e-6f * cur && gain > best_gain) {
                            best_gain = gain;
                            best_i = i;
                            best_j = j;
                            found = 1;
                            if (first_imp) break;
                        }
                    }
                }
            } else if (kind == BM_COMB_TSP_COORDS_3D) {
                const float ax = cx[i], ay = cy[i], az = cz[i];
                const float bx = cx[i + 1u], by = cy[i + 1u], bz = cz[i + 1u];
                for (uint32_t j = i + 2u; j < j_end; j++) {
                    const float cur = ei + elen[j];
                    const float alt =
                        tsp_dist_3d(ax, ay, az, cx[j], cy[j], cz[j]) +
                        tsp_dist_3d(bx, by, bz, cx[j + 1u], cy[j + 1u],
                                    cz[j + 1u]);
                    const float gain = cur - alt;
                    if (gain > 1e-6f * cur && gain > best_gain) {
                        best_gain = gain;
                        best_i = i;
                        best_j = j;
                        found = 1;
                        if (first_imp) break;
                    }
                }
            } else {
                const float *da = geom_b + (size_t)pi[i] * n;
                const float *db = geom_b + (size_t)pi[i + 1u] * n;
                for (uint32_t j = i + 2u; j < j_end; j++) {
                    const uint32_t jn = (j + 1u == n) ? 0u : j + 1u;
                    const float cur = ei + elen[j];
                    const float alt = ldexpf(da[pi[j]], -se) +
                                      ldexpf(db[pi[jn]], -se);
                    const float gain = cur - alt;
                    if (gain > 1e-6f * cur && gain > best_gain) {
                        best_gain = gain;
                        best_i = i;
                        best_j = j;
                        found = 1;
                        if (first_imp) break;
                    }
                }
            }
            if (found && first_imp) break;
        }

        if (found) {
            uint32_t l = best_i + 1u, r = best_j;
            while (l < r) {
                const uint32_t tp = pi[l];
                pi[l] = pi[r];
                pi[r] = tp;
                if (kind != BM_COMB_TSP_DIST_MAT) {
                    const float tx = cx[l];
                    cx[l] = cx[r];
                    cx[r] = tx;
                    const float ty = cy[l];
                    cy[l] = cy[r];
                    cy[r] = ty;
                    if (kind == BM_COMB_TSP_COORDS_3D) {
                        const float tz = cz[l];
                        cz[l] = cz[r];
                        cz[r] = tz;
                    }
                }
                l++;
                r--;
            }
            // Reverse interior edge lengths [best_i + 1 .. best_j - 1].
            if (best_j > best_i + 2u) {
                uint32_t el = best_i + 1u, er = best_j - 1u;
                while (el < er) {
                    const float te = elen[el];
                    elen[el] = elen[er];
                    elen[er] = te;
                    el++;
                    er--;
                }
            }
            if (kind == BM_COMB_TSP_COORDS_2D) {
                cx[n] = cx[0];
                cy[n] = cy[0];
                elen[best_i] = tsp_dist_2d(cx[best_i], cy[best_i],
                                           cx[best_i + 1u], cy[best_i + 1u]);
                elen[best_j] = tsp_dist_2d(cx[best_j], cy[best_j],
                                           cx[best_j + 1u], cy[best_j + 1u]);
            } else if (kind == BM_COMB_TSP_COORDS_3D) {
                cx[n] = cx[0];
                cy[n] = cy[0];
                cz[n] = cz[0];
                elen[best_i] = tsp_dist_3d(cx[best_i], cy[best_i], cz[best_i],
                                           cx[best_i + 1u], cy[best_i + 1u],
                                           cz[best_i + 1u]);
                elen[best_j] = tsp_dist_3d(cx[best_j], cy[best_j], cz[best_j],
                                           cx[best_j + 1u], cy[best_j + 1u],
                                           cz[best_j + 1u]);
            } else {
                const uint32_t jn = (best_j + 1u == n) ? 0u : best_j + 1u;
                elen[best_i] =
                    ldexpf(geom_b[(size_t)pi[best_i] * n + pi[best_i + 1u]], -se);
                elen[best_j] =
                    ldexpf(geom_b[(size_t)pi[best_j] * n + pi[jn]], -se);
            }
            iters++;
            continue;
        }

        // Optional Or-Opt 1-node relocation once 2-Opt is locally optimal.
        if (do_or1 && n >= 4u) {
            float or_gain = 0.0f;
            uint32_t or_i = 0u, or_p = 0u;
            int or_found = 0;
            for (uint32_t i = 0u; i < n; i++) {
                const uint32_t pr = (i == 0u) ? (n - 1u) : (i - 1u);
                const uint32_t nx = (i + 1u == n) ? 0u : (i + 1u);
                float d_pr_nx;
                if (kind == BM_COMB_TSP_COORDS_2D) {
                    d_pr_nx = tsp_dist_2d(cx[pr], cy[pr], cx[nx], cy[nx]);
                } else if (kind == BM_COMB_TSP_COORDS_3D) {
                    d_pr_nx = tsp_dist_3d(cx[pr], cy[pr], cz[pr], cx[nx],
                                          cy[nx], cz[nx]);
                } else {
                    d_pr_nx = ldexpf(geom_b[(size_t)pi[pr] * n + pi[nx]], -se);
                }
                const float rem_save = elen[pr] + elen[i] - d_pr_nx;
                for (uint32_t p = 0u; p < n; p++) {
                    if (p == i || p == pr) continue;
                    const uint32_t pn = (p + 1u == n) ? 0u : (p + 1u);
                    float d_p_i, d_i_pn;
                    if (kind == BM_COMB_TSP_COORDS_2D) {
                        d_p_i = tsp_dist_2d(cx[p], cy[p], cx[i], cy[i]);
                        d_i_pn = tsp_dist_2d(cx[i], cy[i], cx[pn], cy[pn]);
                    } else if (kind == BM_COMB_TSP_COORDS_3D) {
                        d_p_i = tsp_dist_3d(cx[p], cy[p], cz[p], cx[i], cy[i],
                                            cz[i]);
                        d_i_pn = tsp_dist_3d(cx[i], cy[i], cz[i], cx[pn],
                                             cy[pn], cz[pn]);
                    } else {
                        d_p_i = ldexpf(geom_b[(size_t)pi[p] * n + pi[i]], -se);
                        d_i_pn =
                            ldexpf(geom_b[(size_t)pi[i] * n + pi[pn]], -se);
                    }
                    const float cur = elen[pr] + elen[i] + elen[p];
                    const float gain = rem_save + elen[p] - d_p_i - d_i_pn;
                    if (gain > 1e-6f * cur && gain > or_gain) {
                        or_gain = gain;
                        or_i = i;
                        or_p = p;
                        or_found = 1;
                    }
                }
            }
            if (or_found) {
                const uint32_t city = pi[or_i];
                const float vx = kind != BM_COMB_TSP_DIST_MAT ? cx[or_i] : 0.0f;
                const float vy = kind != BM_COMB_TSP_DIST_MAT ? cy[or_i] : 0.0f;
                const float vz =
                    kind == BM_COMB_TSP_COORDS_3D ? cz[or_i] : 0.0f;
                if (or_i < or_p) {
                    for (uint32_t k = or_i; k < or_p; k++) {
                        pi[k] = pi[k + 1u];
                        if (kind != BM_COMB_TSP_DIST_MAT) {
                            cx[k] = cx[k + 1u];
                            cy[k] = cy[k + 1u];
                            if (kind == BM_COMB_TSP_COORDS_3D) cz[k] = cz[k + 1u];
                        }
                    }
                    pi[or_p] = city;
                    if (kind != BM_COMB_TSP_DIST_MAT) {
                        cx[or_p] = vx;
                        cy[or_p] = vy;
                        if (kind == BM_COMB_TSP_COORDS_3D) cz[or_p] = vz;
                    }
                } else {
                    const uint32_t dst = or_p + 1u;
                    for (uint32_t k = or_i; k > dst; k--) {
                        pi[k] = pi[k - 1u];
                        if (kind != BM_COMB_TSP_DIST_MAT) {
                            cx[k] = cx[k - 1u];
                            cy[k] = cy[k - 1u];
                            if (kind == BM_COMB_TSP_COORDS_3D) cz[k] = cz[k - 1u];
                        }
                    }
                    pi[dst] = city;
                    if (kind != BM_COMB_TSP_DIST_MAT) {
                        cx[dst] = vx;
                        cy[dst] = vy;
                        if (kind == BM_COMB_TSP_COORDS_3D) cz[dst] = vz;
                    }
                }
                if (kind != BM_COMB_TSP_DIST_MAT) {
                    cx[n] = cx[0];
                    cy[n] = cy[0];
                    if (kind == BM_COMB_TSP_COORDS_3D) cz[n] = cz[0];
                }
                for (uint32_t k = 0u; k < n; k++) {
                    const uint32_t kn = (k + 1u == n) ? 0u : k + 1u;
                    if (kind == BM_COMB_TSP_COORDS_2D) {
                        elen[k] = tsp_dist_2d(cx[k], cy[k], cx[kn], cy[kn]);
                    } else if (kind == BM_COMB_TSP_COORDS_3D) {
                        elen[k] = tsp_dist_3d(cx[k], cy[k], cz[k], cx[kn],
                                              cy[kn], cz[kn]);
                    } else {
                        elen[k] =
                            ldexpf(geom_b[(size_t)pi[k] * n + pi[kn]], -se);
                    }
                }
                iters++;
                continue;
            }
        }
        converged = 1u;
        break;
    }

    // Recompute exact closed tour length in double.
    double total = 0.0;
    for (uint32_t k = 0u; k < n; k++) {
        const uint32_t kn = (k + 1u == n) ? 0u : k + 1u;
        if (kind == BM_COMB_TSP_COORDS_2D) {
            const double dx = (double)cx[k] - (double)cx[kn];
            const double dy = (double)cy[k] - (double)cy[kn];
            total += sqrt(dx * dx + dy * dy);
        } else if (kind == BM_COMB_TSP_COORDS_3D) {
            const double dx = (double)cx[k] - (double)cx[kn];
            const double dy = (double)cy[k] - (double)cy[kn];
            const double dz = (double)cz[k] - (double)cz[kn];
            total += sqrt(dx * dx + dy * dy + dz * dz);
        } else {
            total += (double)ldexpf(geom_b[(size_t)pi[k] * n + pi[kn]], -se);
        }
    }
    const float lf = (float)ldexp(total, se);
    memcpy(tour_out, pi, (size_t)n * sizeof(uint32_t));
    *len_out = lf;
    if (conv_out != NULL) *conv_out = converged;
    if (iter_out != NULL) *iter_out = iters;
    if (!isfinite(lf)) {
        atomic_fetch_or_explicit(err_flags, 2u, memory_order_relaxed);
    }
    free(fb);
}

static void tsp_range_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    tsp_range_ctx *c = (tsp_range_ctx *)vctx;
    const uint32_t cnt = c->b1 - c->b0;
    const uint32_t j0 = (uint32_t)((uint64_t)cnt * idx / chunks);
    const uint32_t j1 = (uint32_t)((uint64_t)cnt * (idx + 1u) / chunks);
    const uint32_t n = c->desc->n;
    const uint64_t gstride =
        (c->desc->flags & BM_COMB_TSP_FLAG_BATCHED_GEOM) != 0u
            ? tsp_geom_floats_one(n, c->desc->input_kind)
            : 0ull;
    for (uint32_t loc = j0; loc < j1; loc++) {
        const uint32_t b = c->b0 + loc;
        const float *gb = c->geom + (size_t)b * gstride;
        int se = c->shared_se;
        if (gstride != 0ull) {
            const bm_status vst =
                tsp_validate_geom(gb, n, c->desc->input_kind, &se);
            if (vst != BM_OK) {
                atomic_fetch_or_explicit(&c->err_flags,
                                         vst == BM_ERR_NONFINITE ? 2u : 1u,
                                         memory_order_relaxed);
                continue;
            }
        }
        tsp_solve_one(c->desc, gb, se,
                      c->init_tours != NULL ? c->init_tours + (size_t)b * n
                                            : NULL,
                      b, c->tours_out + (size_t)b * n, &c->lengths_out[b],
                      c->converged_out != NULL ? &c->converged_out[b] : NULL,
                      c->iters_out != NULL ? &c->iters_out[b] : NULL,
                      &c->err_flags);
    }
}

HIDDEN bm_status bm_comb_cpu_tsp_range(const bm_comb_tsp_desc *desc,
                                       const float *geom,
                                       const uint32_t *init_tours,
                                       int shared_se, uint32_t b0, uint32_t b1,
                                       uint32_t *tours_out, float *lengths_out,
                                       uint32_t *converged_out,
                                       uint32_t *iters_out, uint32_t threads)
{
    if (b1 <= b0) return BM_OK;
    const uint32_t cnt = b1 - b0;
    tsp_range_ctx ctx = {desc,          geom,          init_tours,
                         b0,            b1,            shared_se,
                         tours_out,     lengths_out,   converged_out,
                         iters_out,     0u};
    uint32_t chunks = threads > 1u ? threads * 4u : 1u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > cnt) chunks = cnt;
    if (threads > 1u && cnt >= 2u) {
        bm_pool_run(tsp_range_part, &ctx, threads, chunks);
    } else {
        tsp_range_part(&ctx, 0u, 1u);
    }
    const uint32_t fl = atomic_load_explicit(&ctx.err_flags, memory_order_relaxed);
    if ((fl & 4u) != 0u) return BM_ERR_MEMORY;
    if ((fl & 2u) != 0u) return BM_ERR_NONFINITE;
    if ((fl & 1u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_cpu_comb_tsp_2opt_f32(const bm_comb_tsp_desc *desc,
                                   const float *geom,
                                   const uint32_t *init_tours,
                                   uint32_t *tours_out, float *lengths_out,
                                   uint32_t *converged_out,
                                   uint32_t *iters_out,
                                   const bm_comb_params *params,
                                   bm_comb_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || geom == NULL || tours_out == NULL ||
        lengths_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_params_check(params);
    if (st != BM_OK) return st;
    st = bm_comb_tsp_desc_check(desc);
    if (st != BM_OK) return st;

    const uint32_t n = desc->n, B = desc->batch;
    const int batched_g = (desc->flags & BM_COMB_TSP_FLAG_BATCHED_GEOM) != 0u;
    const uint64_t g_one = tsp_geom_floats_one(n, desc->input_kind);
    const uint64_t g_bytes = g_one * (batched_g ? (uint64_t)B : 1ull) * 4ull;
    const uint64_t t_bytes = (uint64_t)B * (uint64_t)n * 4ull;
    const uint64_t b_bytes = (uint64_t)B * 4ull;
    const ptr_range outs[4] = {
        {tours_out, t_bytes},
        {lengths_out, b_bytes},
        {converged_out, converged_out != NULL ? b_bytes : 0ull},
        {iters_out, iters_out != NULL ? b_bytes : 0ull}};
    const ptr_range ins[2] = {
        {geom, g_bytes},
        {init_tours, init_tours != NULL ? t_bytes : 0ull}};
    if (check_ptr_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    // Validate all geometries FIRST so NONFINITE outranks RANGE everywhere.
    int shared_se = 0;
    bm_status val_st = BM_OK;
    if (!batched_g) {
        val_st = tsp_validate_geom(geom, n, desc->input_kind, &shared_se);
    } else {
        for (uint32_t b = 0u; b < B; b++) {
            int se_b = 0;
            val_st = merge_err(val_st,
                               tsp_validate_geom(geom + (size_t)b * g_one, n,
                                                 desc->input_kind, &se_b));
        }
    }
    if (val_st != BM_OK) return val_st;

    uint32_t *conv_tmp =
        (info != NULL && converged_out == NULL)
            ? (uint32_t *)malloc((size_t)B * sizeof(uint32_t))
            : NULL;
    if (info != NULL && converged_out == NULL && conv_tmp == NULL) {
        return BM_ERR_MEMORY;
    }
    uint32_t *conv_ptr = converged_out != NULL ? converged_out : conv_tmp;

    const uint64_t work = (uint64_t)B * n * n * 4ull;
    const uint32_t nt = resolve_threads(params, work);
    st = bm_comb_cpu_tsp_range(desc, geom, init_tours, shared_se, 0u, B,
                               tours_out, lengths_out, conv_ptr, iters_out, nt);
    if (st != BM_OK) {
        free(conv_tmp);
        return st;
    }

    if (info != NULL) {
        uint32_t best_idx = 0u, conv_cnt = 0u;
        float best_l = lengths_out[0];
        for (uint32_t b = 0u; b < B; b++) {
            if (lengths_out[b] < best_l) {
                best_l = lengths_out[b];
                best_idx = b;
            }
            if (conv_ptr != NULL && conv_ptr[b] != 0u) conv_cnt++;
        }
        info->cpu_items = B;
        stats_from_f32(lengths_out, B, &info->output_rms, &info->output_peak);
        info->best_value = (double)best_l;
        info->best_index = best_idx;
        info->converged_count = conv_cnt;
    }
    free(conv_tmp);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4. Batched Exact Primal-Dual Linear Sum Assignment (Jonker-Volgenant)
// ---------------------------------------------------------------------------

typedef struct lap_range_ctx {
    uint32_t n;
    uint32_t b0;
    uint32_t b1;
    const float *cost;
    uint32_t *assign_out;
    float *u_out;
    float *v_out;
    float *total_cost_out;
    _Atomic uint32_t err_flags; // bit0=NONFIN, bit1=MEM
} lap_range_ctx;

static void lap_solve_one(uint32_t n, const float *C, uint32_t *assign_out,
                          float *u_out, float *v_out, float *total_out,
                          _Atomic uint32_t *err_flags)
{
    const uint64_t nn = (uint64_t)n * (uint64_t)n;
    float max_abs = 0.0f;
    for (uint64_t k = 0ull; k < nn; k++) {
        const float v = C[k];
        if (!isfinite(v)) {
            atomic_fetch_or_explicit(err_flags, 1u, memory_order_relaxed);
            return;
        }
        const float a = fabsf(v);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs == 0.0f) {
        for (uint32_t i = 0u; i < n; i++) {
            assign_out[i] = i;
            if (u_out != NULL) u_out[i] = 0.0f;
            if (v_out != NULL) v_out[i] = 0.0f;
        }
        *total_out = 0.0f;
        return;
    }

    int se = 0;
    (void)frexpf(max_abs, &se);
    const size_t need = align64((size_t)n * sizeof(double)) * 3u +
                        align64((size_t)n * sizeof(int32_t)) * 3u +
                        align64((size_t)n * sizeof(uint8_t)) * 2u +
                        align64((size_t)nn * sizeof(double));
    uint8_t *fb = NULL;
    uint8_t *mem = comb_tls_get(need, &fb);
    if (mem == NULL) {
        atomic_fetch_or_explicit(err_flags, 2u, memory_order_relaxed);
        return;
    }
    size_t off = 0u;
    double *u = (double *)(void *)(mem + off);
    off += align64((size_t)n * sizeof(double));
    double *v = (double *)(void *)(mem + off);
    off += align64((size_t)n * sizeof(double));
    double *min_val = (double *)(void *)(mem + off);
    off += align64((size_t)n * sizeof(double));
    int32_t *row2col = (int32_t *)(void *)(mem + off);
    off += align64((size_t)n * sizeof(int32_t));
    int32_t *col2row = (int32_t *)(void *)(mem + off);
    off += align64((size_t)n * sizeof(int32_t));
    int32_t *pred = (int32_t *)(void *)(mem + off);
    off += align64((size_t)n * sizeof(int32_t));
    uint8_t *sr = mem + off;
    off += align64((size_t)n * sizeof(uint8_t));
    uint8_t *sc = mem + off;
    off += align64((size_t)n * sizeof(uint8_t));
    double *Cs = (double *)(void *)(mem + off);

    // Exact power-of-2 scaled matrix in [-1, +1] (zero mantissa loss).
    for (uint64_t k = 0ull; k < nn; k++) Cs[k] = (double)ldexpf(C[k], -se);

    // Step 1: Row reduction u_i = min_j Cs[i, j].
    for (uint32_t i = 0u; i < n; i++) {
        const double *row = Cs + (size_t)i * n;
        double mn = row[0];
        for (uint32_t j = 1u; j < n; j++) {
            if (row[j] < mn) mn = row[j];
        }
        u[i] = mn;
        row2col[i] = -1;
        col2row[i] = -1;
    }

    // Step 2: Column reduction v_j = min_i (Cs[i, j] - u_i).
    for (uint32_t j = 0u; j < n; j++) v[j] = DBL_MAX;
    for (uint32_t i = 0u; i < n; i++) {
        const double *row = Cs + (size_t)i * n;
        const double ui = u[i];
        for (uint32_t j = 0u; j < n; j++) {
            const double rc = row[j] - ui;
            if (rc < v[j]) v[j] = rc;
        }
    }

    // Step 3: Greedy initial matching on tight zero-reduced-cost edges.
    for (uint32_t i = 0u; i < n; i++) {
        const double *row = Cs + (size_t)i * n;
        const double ui = u[i];
        for (uint32_t j = 0u; j < n; j++) {
            if (col2row[j] == -1 && row[j] - ui - v[j] <= 0.0) {
                row2col[i] = (int32_t)j;
                col2row[j] = (int32_t)i;
                break;
            }
        }
    }

    // Step 4: Crouse shortest augmenting path per unmatched row.
    for (uint32_t r0 = 0u; r0 < n; r0++) {
        if (row2col[r0] != -1) continue;
        for (uint32_t j = 0u; j < n; j++) {
            min_val[j] = DBL_MAX;
            sc[j] = 0u;
            sr[j] = 0u;
            pred[j] = -1;
        }
        uint32_t i = r0;
        double minVal = 0.0;
        int32_t sink = -1;
        while (sink == -1) {
            sr[i] = 1u;
            const double *row = Cs + (size_t)i * n;
            const double ui = u[i];
            double best_d = DBL_MAX;
            uint32_t best_j = 0u;
            for (uint32_t j = 0u; j < n; j++) {
                if (sc[j] != 0u) continue;
                double rc = row[j] - ui - v[j];
                if (rc < 0.0) rc = 0.0;
                const double cand = minVal + rc;
                if (cand < min_val[j]) {
                    min_val[j] = cand;
                    pred[j] = (int32_t)i;
                }
                if (min_val[j] < best_d) {
                    best_d = min_val[j];
                    best_j = j;
                }
            }
            minVal = best_d;
            sc[best_j] = 1u;
            if (col2row[best_j] == -1) {
                sink = (int32_t)best_j;
            } else {
                i = (uint32_t)col2row[best_j];
            }
        }

        // Single dual update for the entire augmenting path.
        u[r0] += minVal;
        for (uint32_t r = 0u; r < n; r++) {
            if (sr[r] != 0u && r != r0) {
                u[r] += minVal - min_val[row2col[r]];
            }
        }
        for (uint32_t j = 0u; j < n; j++) {
            if (sc[j] != 0u) {
                v[j] -= minVal - min_val[j];
            }
        }

        // Augment backwards from sink to r0.
        int32_t j = sink;
        for (;;) {
            const int32_t p = pred[j];
            col2row[j] = p;
            const int32_t prev_j = row2col[p];
            row2col[p] = j;
            if ((uint32_t)p == r0) break;
            j = prev_j;
        }
    }

    double sum_s = 0.0;
    int nonfin = 0;
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t c = (uint32_t)row2col[i];
        assign_out[i] = c;
        sum_s += Cs[(size_t)i * n + c];
        if (u_out != NULL) {
            const float uf = (float)ldexp(u[i], se);
            u_out[i] = uf;
            if (!isfinite(uf)) nonfin = 1;
        }
        if (v_out != NULL) {
            const float vf = (float)ldexp(v[i], se);
            v_out[i] = vf;
            if (!isfinite(vf)) nonfin = 1;
        }
    }
    const float tf = (float)ldexp(sum_s, se);
    *total_out = tf;
    if (!isfinite(tf) || nonfin) {
        atomic_fetch_or_explicit(err_flags, 1u, memory_order_relaxed);
    }
    free(fb);
}

static void lap_range_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    lap_range_ctx *c = (lap_range_ctx *)vctx;
    const uint32_t cnt = c->b1 - c->b0;
    const uint32_t j0 = (uint32_t)((uint64_t)cnt * idx / chunks);
    const uint32_t j1 = (uint32_t)((uint64_t)cnt * (idx + 1u) / chunks);
    const uint32_t n = c->n;
    const size_t nn = (size_t)n * (size_t)n;
    for (uint32_t loc = j0; loc < j1; loc++) {
        const uint32_t b = c->b0 + loc;
        lap_solve_one(n, c->cost + (size_t)b * nn,
                      c->assign_out + (size_t)b * n,
                      c->u_out != NULL ? c->u_out + (size_t)b * n : NULL,
                      c->v_out != NULL ? c->v_out + (size_t)b * n : NULL,
                      &c->total_cost_out[b], &c->err_flags);
    }
}

HIDDEN bm_status bm_comb_cpu_lap_range(uint32_t n, const float *cost,
                                       uint32_t b0, uint32_t b1,
                                       uint32_t *assign_out, float *u_out,
                                       float *v_out, float *total_cost_out,
                                       uint32_t threads)
{
    if (b1 <= b0) return BM_OK;
    const uint32_t cnt = b1 - b0;
    lap_range_ctx ctx = {n,     b0,    b1,             cost, assign_out,
                         u_out, v_out, total_cost_out, 0u};
    uint32_t chunks = threads > 1u ? threads * 4u : 1u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > cnt) chunks = cnt;
    if (threads > 1u && cnt >= 2u) {
        bm_pool_run(lap_range_part, &ctx, threads, chunks);
    } else {
        lap_range_part(&ctx, 0u, 1u);
    }
    const uint32_t fl = atomic_load_explicit(&ctx.err_flags, memory_order_relaxed);
    if ((fl & 2u) != 0u) return BM_ERR_MEMORY;
    if ((fl & 1u) != 0u) return BM_ERR_NONFINITE;
    return BM_OK;
}

bm_status bm_cpu_comb_lap_f32(const bm_comb_lap_desc *desc, const float *cost,
                              uint32_t *assign_out, float *u_out, float *v_out,
                              float *total_cost_out,
                              const bm_comb_params *params, bm_comb_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || cost == NULL || assign_out == NULL ||
        total_cost_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_params_check(params);
    if (st != BM_OK) return st;
    st = bm_comb_lap_desc_check(desc);
    if (st != BM_OK) return st;

    const uint32_t n = desc->n, B = desc->batch;
    uint64_t c_bytes = 0ull;
    if (mul_u64_ovf((uint64_t)B * (uint64_t)n, (uint64_t)n * 4ull, &c_bytes)) {
        return BM_ERR_RANGE;
    }
    const uint64_t vn_bytes = (uint64_t)B * (uint64_t)n * 4ull;
    const uint64_t b_bytes = (uint64_t)B * 4ull;
    const ptr_range outs[4] = {{assign_out, vn_bytes},
                               {u_out, u_out != NULL ? vn_bytes : 0ull},
                               {v_out, v_out != NULL ? vn_bytes : 0ull},
                               {total_cost_out, b_bytes}};
    const ptr_range ins[1] = {{cost, c_bytes}};
    if (check_ptr_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

    const uint64_t work = (uint64_t)B * n * n * n;
    const uint32_t nt = resolve_threads(params, work);
    st = bm_comb_cpu_lap_range(n, cost, 0u, B, assign_out, u_out, v_out,
                               total_cost_out, nt);
    if (st != BM_OK) return st;

    if (info != NULL) {
        uint32_t best_idx = 0u;
        float best_c = total_cost_out[0];
        for (uint32_t b = 1u; b < B; b++) {
            if (total_cost_out[b] < best_c) {
                best_c = total_cost_out[b];
                best_idx = b;
            }
        }
        info->cpu_items = B;
        stats_from_f32(total_cost_out, B, &info->output_rms,
                       &info->output_peak);
        info->best_value = (double)best_c;
        info->best_index = best_idx;
        info->converged_count = B;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 5. Batched Multi-Restart Parallel ProbSAT / WalkSAT k-SAT
// ---------------------------------------------------------------------------

#define SAT_WTAB_SIZE 64u

typedef struct sat_prep {
    uint32_t n_vars;
    uint32_t n_clauses;
    uint32_t nnz_clean;
    uint32_t *c_ptr;      // [n_clauses + 1] deduplicated literals per clause
    int32_t *c_lits;      // [nnz_clean]
    uint8_t *is_taut;     // [n_clauses] 1 if clause has both +v and -v
    uint32_t *occ_ptr;    // [2 * n_vars + 1]
    uint32_t *occ_clause; // [nnz_clean]
    float w_tab[SAT_WTAB_SIZE];
    float cb;
    float eps;
} sat_prep;

static void sat_prep_free(sat_prep *p)
{
    free(p->c_ptr);
    free(p->c_lits);
    free(p->is_taut);
    free(p->occ_ptr);
    free(p->occ_clause);
    memset(p, 0, sizeof *p);
}

static inline uint32_t lit_to_idx(int32_t lit)
{
    const uint32_t v = (uint32_t)(lit > 0 ? lit - 1 : -lit - 1);
    return (v << 1) | (lit > 0 ? 1u : 0u);
}

HIDDEN bm_status bm_comb_sat_prepare(const bm_comb_sat_desc *desc,
                                     const uint32_t *clause_ptr,
                                     const int32_t *clause_lits, sat_prep *out)
{
    memset(out, 0, sizeof *out);
    const uint32_t nv = desc->n_vars;
    const uint32_t nc = desc->n_clauses;
    const uint32_t nnz = desc->nnz;
    if (clause_ptr[0] != 0u || clause_ptr[nc] != nnz) return BM_ERR_RANGE;
    for (uint32_t c = 0u; c < nc; c++) {
        if (clause_ptr[c + 1u] <= clause_ptr[c]) return BM_ERR_RANGE;
    }
    for (uint32_t k = 0u; k < nnz; k++) {
        const int32_t lit = clause_lits[k];
        if (lit == 0 || lit == INT32_MIN) return BM_ERR_RANGE;
        const uint32_t v = (uint32_t)(lit > 0 ? lit : -lit);
        if (v == 0u || v > nv) return BM_ERR_RANGE;
    }

    out->n_vars = nv;
    out->n_clauses = nc;
    out->c_ptr = (uint32_t *)malloc(((size_t)nc + 1u) * sizeof(uint32_t));
    out->c_lits = (int32_t *)malloc((size_t)(nnz > 0u ? nnz : 1u) * sizeof(int32_t));
    out->is_taut = (uint8_t *)calloc((size_t)nc, sizeof(uint8_t));
    out->occ_ptr = (uint32_t *)calloc((size_t)2u * nv + 1u, sizeof(uint32_t));
    uint32_t *seen_gen = (uint32_t *)calloc((size_t)nv, sizeof(uint32_t));
    int8_t *seen_sgn = (int8_t *)calloc((size_t)nv, sizeof(int8_t));
    if (out->c_ptr == NULL || out->c_lits == NULL || out->is_taut == NULL ||
        out->occ_ptr == NULL || seen_gen == NULL || seen_sgn == NULL) {
        free(seen_gen);
        free(seen_sgn);
        sat_prep_free(out);
        return BM_ERR_MEMORY;
    }

    uint32_t write_pos = 0u;
    out->c_ptr[0] = 0u;
    for (uint32_t c = 0u; c < nc; c++) {
        const uint32_t gen = c + 1u;
        const uint32_t p0 = clause_ptr[c], p1 = clause_ptr[c + 1u];
        uint32_t start = write_pos;
        int taut = 0;
        for (uint32_t k = p0; k < p1; k++) {
            const int32_t lit = clause_lits[k];
            const uint32_t v = (uint32_t)(lit > 0 ? lit - 1 : -lit - 1);
            const int8_t sg = lit > 0 ? (int8_t)1 : (int8_t)-1;
            if (seen_gen[v] == gen) {
                if (seen_sgn[v] != sg) {
                    taut = 1;
                    break;
                }
                continue;
            }
            seen_gen[v] = gen;
            seen_sgn[v] = sg;
            out->c_lits[write_pos++] = lit;
        }
        if (taut) {
            out->is_taut[c] = 1u;
            write_pos = start;
        } else {
            for (uint32_t k = start; k < write_pos; k++) {
                out->occ_ptr[lit_to_idx(out->c_lits[k]) + 1u]++;
            }
        }
        out->c_ptr[c + 1u] = write_pos;
    }
    free(seen_gen);
    free(seen_sgn);
    out->nnz_clean = write_pos;

    for (uint32_t l = 0u; l < 2u * nv; l++) {
        out->occ_ptr[l + 1u] += out->occ_ptr[l];
    }
    out->occ_clause = (uint32_t *)malloc(
        (size_t)(write_pos > 0u ? write_pos : 1u) * sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)malloc((size_t)2u * nv * sizeof(uint32_t));
    if (out->occ_clause == NULL || cur == NULL) {
        free(cur);
        sat_prep_free(out);
        return BM_ERR_MEMORY;
    }
    memcpy(cur, out->occ_ptr, (size_t)2u * nv * sizeof(uint32_t));
    for (uint32_t c = 0u; c < nc; c++) {
        for (uint32_t k = out->c_ptr[c]; k < out->c_ptr[c + 1u]; k++) {
            const uint32_t li = lit_to_idx(out->c_lits[k]);
            out->occ_clause[cur[li]++] = c;
        }
    }
    free(cur);

    if (desc->mode == BM_COMB_SAT_PROBSAT_POLY) {
        out->cb = desc->param_cb > 0.0f ? desc->param_cb : 2.3f;
        out->eps = desc->param_eps > 0.0f ? desc->param_eps : 1.0f;
        for (uint32_t b = 0u; b < SAT_WTAB_SIZE; b++) {
            out->w_tab[b] =
                (float)pow((double)out->eps + (double)b, -(double)out->cb);
        }
    } else if (desc->mode == BM_COMB_SAT_PROBSAT_EXP) {
        out->cb = desc->param_cb > 0.0f ? desc->param_cb : 2.06f;
        out->eps = 0.0f;
        for (uint32_t b = 0u; b < SAT_WTAB_SIZE; b++) {
            out->w_tab[b] = (float)pow((double)out->cb, -(double)b);
        }
    } else {
        out->cb = desc->param_cb > 0.0f ? desc->param_cb : 0.5f;
        out->eps = 0.0f;
        for (uint32_t b = 0u; b < SAT_WTAB_SIZE; b++) out->w_tab[b] = 1.0f;
    }
    return BM_OK;
}

typedef struct sat_range_ctx {
    const bm_comb_sat_desc *desc;
    const sat_prep *prep;
    uint32_t r0;
    uint32_t r1;
    uint8_t *assign_out;
    uint32_t *unsat_out;
    uint32_t *flips_out;
    _Atomic uint32_t oom;
} sat_range_ctx;

static void sat_run_restart(const bm_comb_sat_desc *desc, const sat_prep *P,
                            uint32_t r, uint8_t *assign_r, uint32_t *unsat_r,
                            uint32_t *flips_r, _Atomic uint32_t *oom)
{
    const uint32_t nv = P->n_vars, nc = P->n_clauses;
    const size_t need = align64((size_t)nv) +
                        align64((size_t)nc * sizeof(uint32_t)) * 3u;
    uint8_t *fb = NULL;
    uint8_t *mem = comb_tls_get(need, &fb);
    if (mem == NULL) {
        atomic_store_explicit(oom, 1u, memory_order_relaxed);
        return;
    }
    uint8_t *val = mem;
    size_t off = align64((size_t)nv);
    uint32_t *sat_cnt = (uint32_t *)(void *)(mem + off);
    off += align64((size_t)nc * sizeof(uint32_t));
    uint32_t *unsat_list = (uint32_t *)(void *)(mem + off);
    off += align64((size_t)nc * sizeof(uint32_t));
    uint32_t *unsat_pos = (uint32_t *)(void *)(mem + off);

    const uint32_t k0 = (uint32_t)(desc->seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(desc->seed >> 32);

    // Deterministic random initial assignment.
    for (uint32_t v = 0u; v < nv; v += 4u) {
        uint32_t rw[4];
        philox4x32_10(v >> 2, r, 0u, 0x53415449u, k0, k1, rw);
        for (uint32_t q = 0u; q < 4u && v + q < nv; q++) {
            val[v + q] = (uint8_t)(rw[q] & 1u);
        }
    }

    // Initial clause satisfaction counts and unsat list.
    uint32_t n_unsat = 0u;
    for (uint32_t c = 0u; c < nc; c++) {
        if (P->is_taut[c] != 0u) {
            sat_cnt[c] = 1u;
            unsat_pos[c] = UINT32_MAX;
            continue;
        }
        uint32_t cnt = 0u;
        for (uint32_t k = P->c_ptr[c]; k < P->c_ptr[c + 1u]; k++) {
            const int32_t lit = P->c_lits[k];
            const uint32_t v = (uint32_t)(lit > 0 ? lit - 1 : -lit - 1);
            if ((lit > 0 && val[v] != 0u) || (lit < 0 && val[v] == 0u)) cnt++;
        }
        sat_cnt[c] = cnt;
        if (cnt == 0u) {
            unsat_pos[c] = n_unsat;
            unsat_list[n_unsat++] = c;
        } else {
            unsat_pos[c] = UINT32_MAX;
        }
    }

    uint32_t flips = 0u;
    const uint32_t max_flips = desc->max_flips;
    const uint32_t mode = desc->mode;
    while (n_unsat > 0u && flips < max_flips) {
        uint32_t rw[4];
        philox4x32_10(flips, r, 0x53415446u, 0u, k0, k1, rw);
        const uint32_t uc_idx =
            (uint32_t)(((uint64_t)rw[0] * (uint64_t)n_unsat) >> 32);
        const uint32_t cl = unsat_list[uc_idx];
        const uint32_t p0 = P->c_ptr[cl], p1 = P->c_ptr[cl + 1u];
        const uint32_t klen = p1 - p0;

        uint32_t chosen_v = 0u;
        if (klen == 1u) {
            const int32_t lit = P->c_lits[p0];
            chosen_v = (uint32_t)(lit > 0 ? lit - 1 : -lit - 1);
        } else if (mode == BM_COMB_SAT_WALKSAT_SKC) {
            uint32_t min_brk = UINT32_MAX;
            uint32_t min_v = 0u;
            uint32_t zero_cnt = 0u;
            uint32_t zero_v = 0u;
            for (uint32_t k = p0; k < p1; k++) {
                const int32_t lit = P->c_lits[k];
                const uint32_t v = (uint32_t)(lit > 0 ? lit - 1 : -lit - 1);
                const uint32_t true_li = (v << 1) | (uint32_t)val[v];
                uint32_t brk = 0u;
                for (uint32_t t = P->occ_ptr[true_li];
                     t < P->occ_ptr[true_li + 1u]; t++) {
                    if (sat_cnt[P->occ_clause[t]] == 1u) brk++;
                }
                if (brk == 0u) {
                    zero_cnt++;
                    if (zero_cnt == 1u ||
                        (((uint64_t)rw[1] * zero_cnt) >> 32) == 0u) {
                        zero_v = v;
                    }
                }
                if (brk < min_brk) {
                    min_brk = brk;
                    min_v = v;
                }
            }
            if (zero_cnt > 0u) {
                chosen_v = zero_v;
            } else if (u32_to_u01(rw[2]) < P->cb) {
                const uint32_t pick =
                    (uint32_t)(((uint64_t)rw[3] * (uint64_t)klen) >> 32);
                const int32_t lit = P->c_lits[p0 + pick];
                chosen_v = (uint32_t)(lit > 0 ? lit - 1 : -lit - 1);
            } else {
                chosen_v = min_v;
            }
        } else {
            // ProbSAT (poly or exp): two-pass O(1) memory weighted selection.
            float sum_w = 0.0f;
            float w_small[16];
            for (uint32_t i = 0u; i < klen; i++) {
                const int32_t lit = P->c_lits[p0 + i];
                const uint32_t v = (uint32_t)(lit > 0 ? lit - 1 : -lit - 1);
                const uint32_t true_li = (v << 1) | (uint32_t)val[v];
                uint32_t brk = 0u;
                for (uint32_t t = P->occ_ptr[true_li];
                     t < P->occ_ptr[true_li + 1u]; t++) {
                    if (sat_cnt[P->occ_clause[t]] == 1u) brk++;
                }
                float w;
                if (brk < SAT_WTAB_SIZE) {
                    w = P->w_tab[brk];
                } else if (mode == BM_COMB_SAT_PROBSAT_POLY) {
                    w = (float)pow((double)P->eps + (double)brk,
                                   -(double)P->cb);
                } else {
                    w = (float)pow((double)P->cb, -(double)brk);
                }
                if (i < 16u) w_small[i] = w;
                sum_w += w;
            }
            const float target = u32_to_u01(rw[1]) * sum_w;
            float acc = 0.0f;
            uint32_t picked = klen - 1u;
            if (klen <= 16u) {
                for (uint32_t i = 0u; i < klen; i++) {
                    acc += w_small[i];
                    if (acc >= target) {
                        picked = i;
                        break;
                    }
                }
            } else {
                for (uint32_t i = 0u; i < klen; i++) {
                    const int32_t lit = P->c_lits[p0 + i];
                    const uint32_t v = (uint32_t)(lit > 0 ? lit - 1 : -lit - 1);
                    const uint32_t true_li = (v << 1) | (uint32_t)val[v];
                    uint32_t brk = 0u;
                    for (uint32_t t = P->occ_ptr[true_li];
                         t < P->occ_ptr[true_li + 1u]; t++) {
                        if (sat_cnt[P->occ_clause[t]] == 1u) brk++;
                    }
                    const float w =
                        brk < SAT_WTAB_SIZE
                            ? P->w_tab[brk]
                            : (mode == BM_COMB_SAT_PROBSAT_POLY
                                   ? (float)pow((double)P->eps + (double)brk,
                                                -(double)P->cb)
                                   : (float)pow((double)P->cb, -(double)brk));
                    acc += w;
                    if (acc >= target) {
                        picked = i;
                        break;
                    }
                }
            }
            const int32_t lit = P->c_lits[p0 + picked];
            chosen_v = (uint32_t)(lit > 0 ? lit - 1 : -lit - 1);
        }

        // Flip chosen_v: update false->true occurrences first, then true->false.
        const uint32_t old_b = (uint32_t)val[chosen_v];
        const uint32_t new_b = old_b ^ 1u;
        val[chosen_v] = (uint8_t)new_b;
        const uint32_t now_true = (chosen_v << 1) | new_b;
        const uint32_t now_false = (chosen_v << 1) | old_b;

        for (uint32_t t = P->occ_ptr[now_true]; t < P->occ_ptr[now_true + 1u];
             t++) {
            const uint32_t c = P->occ_clause[t];
            if (sat_cnt[c]++ == 0u) {
                const uint32_t pos = unsat_pos[c];
                const uint32_t last_c = unsat_list[--n_unsat];
                unsat_list[pos] = last_c;
                unsat_pos[last_c] = pos;
                unsat_pos[c] = UINT32_MAX;
            }
        }
        for (uint32_t t = P->occ_ptr[now_false]; t < P->occ_ptr[now_false + 1u];
             t++) {
            const uint32_t c = P->occ_clause[t];
            if (--sat_cnt[c] == 0u) {
                unsat_pos[c] = n_unsat;
                unsat_list[n_unsat++] = c;
            }
        }
        flips++;
    }

    memcpy(assign_r, val, nv);
    *unsat_r = n_unsat;
    if (flips_r != NULL) *flips_r = flips;
    free(fb);
}

static void sat_range_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    sat_range_ctx *c = (sat_range_ctx *)vctx;
    const uint32_t cnt = c->r1 - c->r0;
    const uint32_t j0 = (uint32_t)((uint64_t)cnt * idx / chunks);
    const uint32_t j1 = (uint32_t)((uint64_t)cnt * (idx + 1u) / chunks);
    const uint32_t nv = c->prep->n_vars;
    for (uint32_t loc = j0; loc < j1; loc++) {
        const uint32_t r = c->r0 + loc;
        sat_run_restart(c->desc, c->prep, r, c->assign_out + (size_t)r * nv,
                        &c->unsat_out[r],
                        c->flips_out != NULL ? &c->flips_out[r] : NULL,
                        &c->oom);
    }
}

HIDDEN bm_status bm_comb_cpu_sat_range(const bm_comb_sat_desc *desc,
                                       const uint32_t *clause_ptr,
                                       const int32_t *clause_lits, uint32_t r0,
                                       uint32_t r1, uint8_t *assign_out,
                                       uint32_t *unsat_out, uint32_t *flips_out,
                                       uint32_t threads)
{
    if (r1 <= r0) return BM_OK;
    sat_prep prep;
    bm_status st = bm_comb_sat_prepare(desc, clause_ptr, clause_lits, &prep);
    if (st != BM_OK) return st;

    const uint32_t cnt = r1 - r0;
    sat_range_ctx ctx = {desc,       &prep,     r0,        r1,
                         assign_out, unsat_out, flips_out, 0u};
    uint32_t chunks = threads > 1u ? threads * 4u : 1u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > cnt) chunks = cnt;
    if (threads > 1u && cnt >= 2u) {
        bm_pool_run(sat_range_part, &ctx, threads, chunks);
    } else {
        sat_range_part(&ctx, 0u, 1u);
    }
    sat_prep_free(&prep);
    return atomic_load_explicit(&ctx.oom, memory_order_relaxed) != 0u
               ? BM_ERR_MEMORY
               : BM_OK;
}

bm_status bm_cpu_comb_sat_u32(const bm_comb_sat_desc *desc,
                              const uint32_t *clause_ptr,
                              const int32_t *clause_lits, uint8_t *assign_out,
                              uint32_t *unsat_out, uint32_t *flips_out,
                              uint8_t *best_assign_out,
                              uint32_t *best_unsat_out,
                              const bm_comb_params *params, bm_comb_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || clause_ptr == NULL || clause_lits == NULL ||
        assign_out == NULL || unsat_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_params_check(params);
    if (st != BM_OK) return st;
    st = bm_comb_sat_desc_check(desc);
    if (st != BM_OK) return st;

    const uint32_t nv = desc->n_vars, nc = desc->n_clauses, R = desc->replicas;
    const uint64_t cp_bytes = ((uint64_t)nc + 1ull) * 4ull;
    const uint64_t cl_bytes = (uint64_t)desc->nnz * 4ull;
    const uint64_t as_bytes = (uint64_t)R * (uint64_t)nv;
    const uint64_t r_bytes = (uint64_t)R * 4ull;
    const ptr_range outs[5] = {
        {assign_out, as_bytes},
        {unsat_out, r_bytes},
        {flips_out, flips_out != NULL ? r_bytes : 0ull},
        {best_assign_out, best_assign_out != NULL ? (uint64_t)nv : 0ull},
        {best_unsat_out, best_unsat_out != NULL ? 4ull : 0ull}};
    const ptr_range ins[2] = {{clause_ptr, cp_bytes}, {clause_lits, cl_bytes}};
    if (check_ptr_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

    const uint64_t work =
        (uint64_t)R * (uint64_t)(desc->max_flips > 0u ? desc->max_flips : 1u) *
        16ull;
    const uint32_t nt = resolve_threads(params, work);
    st = bm_comb_cpu_sat_range(desc, clause_ptr, clause_lits, 0u, R, assign_out,
                               unsat_out, flips_out, nt);
    if (st != BM_OK) return st;

    uint32_t best_idx = 0u, best_u = unsat_out[0], solved = 0u;
    for (uint32_t r = 0u; r < R; r++) {
        if (unsat_out[r] == 0u) solved++;
        if (unsat_out[r] < best_u) {
            best_u = unsat_out[r];
            best_idx = r;
        }
    }
    if (best_unsat_out != NULL) *best_unsat_out = best_u;
    if (best_assign_out != NULL) {
        memcpy(best_assign_out, assign_out + (size_t)best_idx * nv, nv);
    }
    if (info != NULL) {
        info->cpu_items = R;
        stats_from_u32(unsat_out, R, &info->output_rms, &info->output_peak);
        info->best_value = (double)best_u;
        info->best_index = best_idx;
        info->converged_count = solved;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 6. Parallel Push-Relabel Maximum Flow / Minimum s-t Cut
// ---------------------------------------------------------------------------

typedef struct mf_topo {
    uint32_t V;
    uint32_t E;
    uint32_t n_arcs;
    uint32_t *head;        // [V + 1] residual CSR row pointer
    uint32_t *to;          // [n_arcs] destination vertex
    uint32_t *rev;         // [n_arcs] reverse arc index
    uint8_t *is_rev;       // [n_arcs] 0 = forward input arc, 1 = reverse arc
    uint32_t *edge_to_arc; // [E] forward arc index or UINT32_MAX for self-loop
} mf_topo;

static void mf_topo_free(mf_topo *g)
{
    free(g->head);
    free(g->to);
    free(g->rev);
    free(g->is_rev);
    free(g->edge_to_arc);
    memset(g, 0, sizeof *g);
}

static bm_status mf_topo_build(uint32_t V, uint32_t E, const uint32_t *row_ptr,
                               const uint32_t *col_idx, mf_topo *g)
{
    memset(g, 0, sizeof *g);
    if (row_ptr[0] != 0u || row_ptr[V] != E) return BM_ERR_RANGE;
    for (uint32_t u = 0u; u < V; u++) {
        if (row_ptr[u + 1u] < row_ptr[u]) return BM_ERR_RANGE;
    }
    for (uint32_t e = 0u; e < E; e++) {
        if (col_idx[e] >= V) return BM_ERR_RANGE;
    }

    g->V = V;
    g->E = E;
    g->head = (uint32_t *)calloc((size_t)V + 1u, sizeof(uint32_t));
    g->edge_to_arc = (uint32_t *)malloc((size_t)(E > 0u ? E : 1u) * sizeof(uint32_t));
    if (g->head == NULL || g->edge_to_arc == NULL) {
        mf_topo_free(g);
        return BM_ERR_MEMORY;
    }
    uint32_t active_edges = 0u;
    for (uint32_t u = 0u; u < V; u++) {
        for (uint32_t e = row_ptr[u]; e < row_ptr[u + 1u]; e++) {
            const uint32_t v = col_idx[e];
            if (u == v) {
                g->edge_to_arc[e] = UINT32_MAX;
                continue;
            }
            g->head[u + 1u]++;
            g->head[v + 1u]++;
            active_edges++;
        }
    }
    for (uint32_t u = 0u; u < V; u++) g->head[u + 1u] += g->head[u];
    g->n_arcs = 2u * active_edges;
    const size_t na = g->n_arcs > 0u ? g->n_arcs : 1u;
    g->to = (uint32_t *)malloc(na * sizeof(uint32_t));
    g->rev = (uint32_t *)malloc(na * sizeof(uint32_t));
    g->is_rev = (uint8_t *)malloc(na * sizeof(uint8_t));
    uint32_t *cur = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
    if (g->to == NULL || g->rev == NULL || g->is_rev == NULL || cur == NULL) {
        free(cur);
        mf_topo_free(g);
        return BM_ERR_MEMORY;
    }
    memcpy(cur, g->head, (size_t)V * sizeof(uint32_t));
    for (uint32_t u = 0u; u < V; u++) {
        for (uint32_t e = row_ptr[u]; e < row_ptr[u + 1u]; e++) {
            const uint32_t v = col_idx[e];
            if (u == v) continue;
            const uint32_t fa = cur[u]++;
            const uint32_t ra = cur[v]++;
            g->to[fa] = v;
            g->to[ra] = u;
            g->rev[fa] = ra;
            g->rev[ra] = fa;
            g->is_rev[fa] = 0u;
            g->is_rev[ra] = 1u;
            g->edge_to_arc[e] = fa;
        }
    }
    free(cur);
    return BM_OK;
}

// A gap relabel costs O(V) with the flat scan and O(classes above the gap) with
// height classes, but the classes cost a constant per relabel, measured at ~23 ns
// against ~0.5 ns per height the rescan touches: a maintained relabel is worth
// about MF_GAP_SCAN_COST_RATIO heights walked. Graphs where gaps are rare
// relative to relabels (chains, dense graphs, one gap in 170k relabels) stay
// faster on the scan, so phase 1 starts there and hands over only once gaps have
// proven frequent both in count and against the relabels already done: a single
// early gap says nothing about the rest of the phase. See mf_gap_hands_over.
#define MF_GAP_SCAN_COST_RATIO 46u
#define MF_GAP_SCANS_BEFORE_CLASSES 32u

typedef struct mf_work {
    double *res;
    double *excess;
    uint32_t *h;
    uint32_t *h_cnt;
    uint32_t *cur_arc;
    uint32_t *q;
    uint32_t *b_head;
    uint32_t *b_next;
    uint8_t *in_b;
    uint32_t *h_head;   // [V + 1] first vertex of each height class
    uint32_t *h_next;   // [V] next vertex in the same class
    uint32_t *h_prev;   // [V] previous vertex, UINT32_MAX at the head
    uint32_t h_top;     // highest non-empty class
    uint32_t gap_scans; // gap relabels done in this cycle
    uint64_t p1_relabels; // relabels finished before this cycle
    int classes_live;   // classes are maintained, phase 1 runs the class loop
    int classes_failed; // the classes were tried and gave the phase back
} mf_work;

// Hand over to the classes once the heights the flat scan has walked on gap
// events (gap_scans passes over V) outweigh the relabels it has done by the
// ratio. A graph that gaps a few times in hundreds of thousands of relabels
// keeps the scan; one that gaps on most relabels switches within a few gaps.
// Whether the gap work done so far is worth the class bookkeeping done so far.
static int mf_classes_pay(const mf_work *w, uint32_t V, uint32_t relabels)
{
    return (uint64_t)w->gap_scans * (uint64_t)V >
           (uint64_t)MF_GAP_SCAN_COST_RATIO * (w->p1_relabels + (uint64_t)relabels);
}

static int mf_gap_hands_over(const mf_work *w, uint32_t V, uint32_t relabels)
{
    if (w->classes_failed) return 0;
    if (w->gap_scans < MF_GAP_SCANS_BEFORE_CLASSES) return 0;
    return mf_classes_pay(w, V, relabels);
}

// Height classes are doubly linked lists over the vertices, h_head[h] being one
// end, and h_top the highest non-empty class. A gap then walks the classes above
// it and relabels what it finds instead of testing every vertex: a flat scan
// costs O(V) per gap and a cut network fires O(V) gaps.
static void mf_class_unlink(mf_work *w, uint32_t v)
{
    const uint32_t h = w->h[v];
    if (w->h_prev[v] != UINT32_MAX) {
        w->h_next[w->h_prev[v]] = w->h_next[v];
    } else {
        w->h_head[h] = w->h_next[v];
    }
    if (w->h_next[v] != UINT32_MAX) w->h_prev[w->h_next[v]] = w->h_prev[v];
}

static void mf_class_link(mf_work *w, uint32_t v, uint32_t h)
{
    w->h[v] = h;
    w->h_prev[v] = UINT32_MAX;
    w->h_next[v] = w->h_head[h];
    if (w->h_head[h] != UINT32_MAX) w->h_prev[w->h_head[h]] = v;
    w->h_head[h] = v;
}

// Build the classes from the heights a global relabel just assigned.
static void mf_classes_rebuild(const mf_topo *g, mf_work *w)
{
    const uint32_t V = g->V;
    for (uint32_t h = 0u; h <= V; h++) w->h_head[h] = UINT32_MAX;
    w->h_top = 0u;
    for (uint32_t v = 0u; v < V; v++) {
        const uint32_t h = w->h[v];
        w->h_prev[v] = UINT32_MAX;
        w->h_next[v] = w->h_head[h];
        if (w->h_head[h] != UINT32_MAX) w->h_prev[w->h_head[h]] = v;
        w->h_head[h] = v;
        if (h < V && h > w->h_top) w->h_top = h;
    }
}

// Lower h_top after its class emptied; each height is stepped over once per
// relabel epoch, so this stays linear overall.
static void mf_top_lower(mf_work *w)
{
    uint32_t h = w->h_top;
    while (h > 0u && w->h_head[h] == UINT32_MAX) h--;
    w->h_top = h;
}

#ifndef NDEBUG
// Debug builds prove the three views of a class agree (the list, h_cnt and
// h_head's emptiness) and that a gap left nothing above it. Release removes it.
static void mf_classes_check(const mf_topo *g, const mf_work *w, uint32_t gap_h,
                             int after_gap)
{
    const uint32_t V = g->V;
    uint32_t *count = (uint32_t *)calloc((size_t)V, sizeof(uint32_t));
    if (count == NULL) return;
    for (uint32_t v = 0u; v < V; v++) {
        const uint32_t h = w->h[v];
        if (h >= V) continue;
        count[h]++;
        const uint32_t prev = w->h_prev[v];
        const uint32_t next = w->h_next[v];
        if (prev == UINT32_MAX) {
            assert(w->h_head[h] == v);
        } else {
            assert(w->h_next[prev] == v);
            assert(w->h[prev] == h);
        }
        if (next != UINT32_MAX) {
            assert(w->h_prev[next] == v);
            assert(w->h[next] == h);
        }
        if (after_gap && h > gap_h) assert(0 && "gap left a vertex above it");
    }
    for (uint32_t h = 0u; h < V; h++) {
        assert(count[h] == w->h_cnt[h]);
        assert((w->h_head[h] == UINT32_MAX) == (count[h] == 0u));
        if (count[h] > 0u) assert(w->h_top >= h);
    }
    free(count);
}
#endif


static void mf_global_relabel_p1(const mf_topo *g, uint32_t s, uint32_t t,
                                 mf_work *w, uint32_t *max_h_out)
{
    const uint32_t V = g->V;
    for (uint32_t v = 0u; v < V; v++) {
        w->h[v] = V;
        w->h_cnt[v] = 0u;
        w->b_head[v] = UINT32_MAX;
        w->in_b[v] = 0u;
        w->cur_arc[v] = g->head[v];
    }
    w->h_cnt[V] = 0u;
    w->h[t] = 0u;
    w->h_cnt[0] = 1u;
    uint32_t qh = 0u, qt = 0u;
    w->q[qt++] = t;
    uint32_t max_h = 0u;
    while (qh < qt) {
        const uint32_t v = w->q[qh++];
        const uint32_t nh = w->h[v] + 1u;
        for (uint32_t a = g->head[v]; a < g->head[v + 1u]; a++) {
            const uint32_t u = g->to[a];
            if (u == s || w->h[u] != V) continue;
            if (w->res[g->rev[a]] > 0.0) {
                w->h[u] = nh;
                w->h_cnt[nh]++;
                w->q[qt++] = u;
                if (u != t && w->excess[u] > 0.0 && nh < V) {
                    w->b_next[u] = w->b_head[nh];
                    w->b_head[nh] = u;
                    w->in_b[u] = 1u;
                    if (nh > max_h) max_h = nh;
                }
            }
        }
    }
    if (w->classes_live) {
        mf_classes_rebuild(g, w);
#ifndef NDEBUG
        mf_classes_check(g, w, 0u, 0);
#endif
    }
    *max_h_out = max_h;
}

static void mf_global_relabel_p2(const mf_topo *g, uint32_t s, uint32_t t,
                                 mf_work *w, uint32_t *max_h_out)
{
    const uint32_t V = g->V;
    for (uint32_t v = 0u; v < V; v++) {
        w->h[v] = V;
        w->h_cnt[v] = 0u;
        w->b_head[v] = UINT32_MAX;
        w->in_b[v] = 0u;
        w->cur_arc[v] = g->head[v];
    }
    w->h_cnt[V] = 0u;
    w->h[s] = 0u;
    w->h_cnt[0] = 1u;
    uint32_t qh = 0u, qt = 0u;
    w->q[qt++] = s;
    uint32_t max_h = 0u;
    while (qh < qt) {
        const uint32_t v = w->q[qh++];
        const uint32_t nh = w->h[v] + 1u;
        for (uint32_t a = g->head[v]; a < g->head[v + 1u]; a++) {
            // We want u -> v to be a reverse arc carrying positive flow.
            // That means a is a forward arc (is_rev[a] == 0) whose rev[a]
            // (u -> v) has res[rev[a]] > 0!
            if (g->is_rev[a] != 0u) continue;
            const uint32_t u = g->to[a];
            if (u == t || w->h[u] != V) continue;
            if (w->res[g->rev[a]] > 0.0) {
                w->h[u] = nh;
                w->h_cnt[nh]++;
                w->q[qt++] = u;
                if (u != s && w->excess[u] > 0.0 && nh < V) {
                    w->b_next[u] = w->b_head[nh];
                    w->b_head[nh] = u;
                    w->in_b[u] = 1u;
                    if (nh > max_h) max_h = nh;
                }
            }
        }
    }
    *max_h_out = max_h;
}

// Phase 1 with the flat gap scan: the loop below relabels heights directly and
// counts the gaps it has survived. Returns 1 when the classes take over.
static int mf_drain_scan(const mf_topo *g, uint32_t s, uint32_t t, mf_work *w,
                         uint32_t *max_h_io, uint32_t relabel_freq)
{
    const uint32_t V = g->V;
    uint32_t max_h = *max_h_io;
    uint32_t relabels = 0u;

    for (;;) {
        while (max_h > 0u && w->b_head[max_h] == UINT32_MAX) max_h--;
        if (w->b_head[max_h] == UINT32_MAX) break;
        const uint32_t u = w->b_head[max_h];
        w->b_head[max_h] = w->b_next[u];
        w->in_b[u] = 0u;
        if (w->excess[u] <= 0.0 || w->h[u] >= V) continue;

        while (w->excess[u] > 0.0 && w->h[u] < V) {
            const uint32_t end = g->head[u + 1u];
            uint32_t a = w->cur_arc[u];
            for (; a < end; a++) {
                const double ra = w->res[a];
                if (ra <= 0.0) continue;
                const uint32_t v = g->to[a];
                if (w->h[u] != w->h[v] + 1u) continue;
                const double d = w->excess[u] < ra ? w->excess[u] : ra;
                if (d == ra) {
                    w->res[a] = 0.0;
                } else {
                    w->res[a] = ra - d;
                }
                w->res[g->rev[a]] += d;
                if (d == w->excess[u]) {
                    w->excess[u] = 0.0;
                } else {
                    w->excess[u] -= d;
                }
                w->excess[v] += d;
                if (v != s && v != t && w->in_b[v] == 0u && w->h[v] < V) {
                    const uint32_t hv = w->h[v];
                    w->b_next[v] = w->b_head[hv];
                    w->b_head[hv] = v;
                    w->in_b[v] = 1u;
                    if (hv > max_h) max_h = hv;
                }
                if (w->excess[u] <= 0.0) break;
            }
            w->cur_arc[u] = a;
            if (w->excess[u] <= 0.0) break;

            // Relabel u.
            const uint32_t old_h = w->h[u];
            uint32_t min_nh = V;
            for (uint32_t k = g->head[u]; k < end; k++) {
                if (w->res[k] > 0.0) {
                    const uint32_t hv = w->h[g->to[k]];
                    if (hv + 1u < min_nh) min_nh = hv + 1u;
                }
            }
            if (w->h_cnt[old_h] > 0u) w->h_cnt[old_h]--;
            w->h[u] = min_nh;
            if (min_nh < V) {
                w->h_cnt[min_nh]++;
                if (min_nh > max_h) max_h = min_nh;
            }
            w->cur_arc[u] = g->head[u];
            relabels++;

            // Gap heuristic.
            if (w->h_cnt[old_h] == 0u && old_h < V) {
                for (uint32_t v = 0u; v < V; v++) {
                    if (v != s && v != t && w->h[v] > old_h && w->h[v] < V) {
                        w->h_cnt[w->h[v]]--;
                        w->h[v] = V;
                    }
                }
                w->gap_scans++;
                if (mf_gap_hands_over(w, V, relabels)) return 1;
            }
            if (relabels >= relabel_freq) {
                w->p1_relabels += relabels;
                relabels = 0u;
                mf_global_relabel_p1(g, s, t, w, &max_h);
                break;
            }
        }
    }
    *max_h_io = max_h;
    return 0;
}

// Phase 1 with height classes: the same loop, with every relabel keeping the
// classes current and the gap relabel walking only the classes above it.
static int mf_drain_classes(const mf_topo *g, uint32_t s, uint32_t t, mf_work *w,
                            uint32_t *max_h_io, uint32_t relabel_freq)
{
    const uint32_t V = g->V;
    uint32_t max_h = *max_h_io;
    uint32_t relabels = 0u;
    uint32_t win = 0u;
    const uint32_t eval_freq = relabel_freq / 8u > 0u ? relabel_freq / 8u : 1u;

    for (;;) {
        while (max_h > 0u && w->b_head[max_h] == UINT32_MAX) max_h--;
        if (w->b_head[max_h] == UINT32_MAX) break;
        const uint32_t u = w->b_head[max_h];
        w->b_head[max_h] = w->b_next[u];
        w->in_b[u] = 0u;
        if (w->excess[u] <= 0.0 || w->h[u] >= V) continue;

        while (w->excess[u] > 0.0 && w->h[u] < V) {
            const uint32_t end = g->head[u + 1u];
            uint32_t a = w->cur_arc[u];
            for (; a < end; a++) {
                const double ra = w->res[a];
                if (ra <= 0.0) continue;
                const uint32_t v = g->to[a];
                if (w->h[u] != w->h[v] + 1u) continue;
                const double d = w->excess[u] < ra ? w->excess[u] : ra;
                if (d == ra) {
                    w->res[a] = 0.0;
                } else {
                    w->res[a] = ra - d;
                }
                w->res[g->rev[a]] += d;
                if (d == w->excess[u]) {
                    w->excess[u] = 0.0;
                } else {
                    w->excess[u] -= d;
                }
                w->excess[v] += d;
                if (v != s && v != t && w->in_b[v] == 0u && w->h[v] < V) {
                    const uint32_t hv = w->h[v];
                    w->b_next[v] = w->b_head[hv];
                    w->b_head[hv] = v;
                    w->in_b[v] = 1u;
                    if (hv > max_h) max_h = hv;
                }
                if (w->excess[u] <= 0.0) break;
            }
            w->cur_arc[u] = a;
            if (w->excess[u] <= 0.0) break;

            // Relabel u.
            const uint32_t old_h = w->h[u];
            uint32_t min_nh = V;
            for (uint32_t k = g->head[u]; k < end; k++) {
                if (w->res[k] > 0.0) {
                    const uint32_t hv = w->h[g->to[k]];
                    if (hv + 1u < min_nh) min_nh = hv + 1u;
                }
            }
            mf_class_unlink(w, u);
            if (w->h_cnt[old_h] > 0u) w->h_cnt[old_h]--;
            if (w->h_cnt[old_h] == 0u && w->h_top == old_h) mf_top_lower(w);
            if (min_nh < V) {
                mf_class_link(w, u, min_nh);
                w->h_cnt[min_nh]++;
                if (min_nh > w->h_top) w->h_top = min_nh;
                if (min_nh > max_h) max_h = min_nh;
            } else {
                w->h[u] = min_nh;
            }
            w->cur_arc[u] = g->head[u];
            relabels++;
            win++;

            // The classes are on trial: if this stretch of relabels has not
            // produced the gaps that pay for it, the phase returns to the scan
            // for good. Checked inside one global-relabel period so giving up
            // costs a fraction of one.
            if (win >= eval_freq) {
                win = 0u;
                if (!mf_classes_pay(w, V, relabels)) {
                    w->classes_failed = 1;
                    w->gap_scans = 0u;
                    w->p1_relabels = 0u;
                    return 1;
                }
            }

            // Gap heuristic: every class above an emptied one is unreachable
            // from t, so its excess can only return to s. The classes name
            // those vertices, so this touches what it kills, not all V.
            if (w->h_cnt[old_h] == 0u && old_h < V && w->h_top > old_h) {
                w->gap_scans++;
                for (uint32_t hh = w->h_top; hh > old_h; hh--) {
                    if (w->h_head[hh] == UINT32_MAX) continue;
                    uint32_t v = w->h_head[hh];
                    while (v != UINT32_MAX) {
                        const uint32_t next = w->h_next[v];
                        mf_class_unlink(w, v);
                        w->h[v] = V;
                        v = next;
                    }
                    w->h_cnt[hh] = 0u;
                }
                mf_top_lower(w);
#ifndef NDEBUG
                mf_classes_check(g, w, old_h, 1);
#endif
            }
            if (relabels >= relabel_freq) {
                w->p1_relabels += relabels;
                relabels = 0u;
                mf_global_relabel_p1(g, s, t, w, &max_h);
                break;
            }
        }
    }
    *max_h_io = max_h;
    return 0;
}

static bm_status mf_solve_one(const mf_topo *g, uint32_t s, uint32_t t,
                              const float *cap, float *flow_out,
                              float *max_flow_out, uint8_t *cut_out)
{
    const uint32_t V = g->V, E = g->E;
    float max_cap = 0.0f;
    int bad_range = 0;
    for (uint32_t e = 0u; e < E; e++) {
        const float c = cap[e];
        if (!isfinite(c)) return BM_ERR_NONFINITE;
        if (c < 0.0f) bad_range = 1;
        if (c > max_cap) max_cap = c;
    }
    if (bad_range) return BM_ERR_RANGE;

    if (max_cap == 0.0f || g->n_arcs == 0u) {
        if (E > 0u) memset(flow_out, 0, (size_t)E * sizeof(float));
        *max_flow_out = 0.0f;
        if (cut_out != NULL) {
            memset(cut_out, 0, V);
            cut_out[s] = 1u;
        }
        return BM_OK;
    }

    int se = 0;
    (void)frexpf(max_cap, &se);
    const size_t na = g->n_arcs;
    const size_t need = align64(na * sizeof(double)) +
                        align64((size_t)V * sizeof(double)) +
                        align64(((size_t)V + 1u) * sizeof(uint32_t)) * 6u +
                        align64((size_t)V * sizeof(uint8_t));
    uint8_t *fb = NULL;
    uint8_t *mem = comb_tls_get(need, &fb);
    if (mem == NULL) return BM_ERR_MEMORY;

    mf_work w;
    size_t off = 0u;
    w.res = (double *)(void *)(mem + off);
    off += align64(na * sizeof(double));
    w.excess = (double *)(void *)(mem + off);
    off += align64((size_t)V * sizeof(double));
    w.h = (uint32_t *)(void *)(mem + off);
    off += align64(((size_t)V + 1u) * sizeof(uint32_t));
    w.h_cnt = (uint32_t *)(void *)(mem + off);
    off += align64(((size_t)V + 1u) * sizeof(uint32_t));
    w.cur_arc = (uint32_t *)(void *)(mem + off);
    off += align64(((size_t)V + 1u) * sizeof(uint32_t));
    w.q = (uint32_t *)(void *)(mem + off);
    off += align64(((size_t)V + 1u) * sizeof(uint32_t));
    w.b_head = (uint32_t *)(void *)(mem + off);
    off += align64(((size_t)V + 1u) * sizeof(uint32_t));
    w.b_next = (uint32_t *)(void *)(mem + off);
    off += align64(((size_t)V + 1u) * sizeof(uint32_t));
    w.in_b = mem + off;
    off += align64((size_t)V * sizeof(uint8_t));
    w.h_head = NULL;
    w.h_next = NULL;
    w.h_prev = NULL;
    w.h_top = 0u;
    w.gap_scans = 0u;
    w.p1_relabels = 0u;
    w.classes_live = 0;
    w.classes_failed = 0;

    memset(w.res, 0, na * sizeof(double));
    memset(w.excess, 0, (size_t)V * sizeof(double));
    for (uint32_t e = 0u; e < E; e++) {
        const uint32_t fa = g->edge_to_arc[e];
        if (fa != UINT32_MAX) {
            w.res[fa] = (double)ldexpf(cap[e], -se);
        }
    }

    // Saturate all outgoing arcs from s.
    for (uint32_t a = g->head[s]; a < g->head[s + 1u]; a++) {
        if (g->is_rev[a] != 0u) continue;
        const double c = w.res[a];
        if (c > 0.0) {
            const uint32_t v = g->to[a];
            w.res[a] = 0.0;
            w.res[g->rev[a]] += c;
            w.excess[v] += c;
            w.excess[s] -= c;
        }
    }

    // Phase 1: Highest-Label Push-Relabel with gap heuristic & global relabel.
    uint32_t max_h = 0u;
    mf_global_relabel_p1(g, s, t, &w, &max_h);
    const uint32_t relabel_freq = V < 256u ? 256u : 2u * V;

    if (mf_drain_scan(g, s, t, &w, &max_h, relabel_freq)) {
        const size_t cn = (size_t)V + 1u;
        uint32_t *cls = (uint32_t *)malloc(3u * cn * sizeof(uint32_t));
        if (cls == NULL) return BM_ERR_MEMORY;
        w.h_head = cls;
        w.h_next = cls + cn;
        w.h_prev = cls + 2u * cn;
        for (;;) {
            w.classes_live = 1;
            mf_classes_rebuild(g, &w);
            if (mf_drain_classes(g, s, t, &w, &max_h, relabel_freq) == 0) break;
            w.classes_live = 0;
            if (mf_drain_scan(g, s, t, &w, &max_h, relabel_freq) == 0) break;
        }
        free(w.h_head);
        w.h_head = NULL;
        w.h_next = NULL;
        w.h_prev = NULL;
        w.classes_live = 0;
    }

    const double max_flow_s = w.excess[t];

    // Phase 2: Return all trapped non-terminal excess back to s strictly along
    // positive-flow reverse arcs (preserving excess[t] == max_flow_s). The
    // height classes are a phase-1 structure and no longer maintained here.
    uint32_t relabels = 0u;
    int has_excess = 0;
    for (uint32_t v = 0u; v < V; v++) {
        if (v != s && v != t && w.excess[v] > 0.0) {
            has_excess = 1;
            break;
        }
    }
    if (has_excess) {
        max_h = 0u;
        mf_global_relabel_p2(g, s, t, &w, &max_h);
        relabels = 0u;
        for (;;) {
            while (max_h > 0u && w.b_head[max_h] == UINT32_MAX) max_h--;
            if (w.b_head[max_h] == UINT32_MAX) break;
            const uint32_t u = w.b_head[max_h];
            w.b_head[max_h] = w.b_next[u];
            w.in_b[u] = 0u;
            if (w.excess[u] <= 0.0 || w.h[u] >= V) continue;

            while (w.excess[u] > 0.0 && w.h[u] < V) {
                const uint32_t end = g->head[u + 1u];
                uint32_t a = w.cur_arc[u];
                for (; a < end; a++) {
                    if (g->is_rev[a] == 0u) continue;
                    const double ra = w.res[a];
                    if (ra <= 0.0) continue;
                    const uint32_t v = g->to[a];
                    if (v == t || w.h[u] != w.h[v] + 1u) continue;
                    const double d = w.excess[u] < ra ? w.excess[u] : ra;
                    if (d == ra) {
                        w.res[a] = 0.0;
                    } else {
                        w.res[a] = ra - d;
                    }
                    w.res[g->rev[a]] += d;
                    if (d == w.excess[u]) {
                        w.excess[u] = 0.0;
                    } else {
                        w.excess[u] -= d;
                    }
                    w.excess[v] += d;
                    if (v != s && v != t && w.in_b[v] == 0u && w.h[v] < V) {
                        const uint32_t hv = w.h[v];
                        w.b_next[v] = w.b_head[hv];
                        w.b_head[hv] = v;
                        w.in_b[v] = 1u;
                        if (hv > max_h) max_h = hv;
                    }
                    if (w.excess[u] <= 0.0) break;
                }
                w.cur_arc[u] = a;
                if (w.excess[u] <= 0.0) break;

                const uint32_t old_h = w.h[u];
                uint32_t min_nh = V;
                for (uint32_t k = g->head[u]; k < end; k++) {
                    if (g->is_rev[k] != 0u && w.res[k] > 0.0) {
                        const uint32_t hv = w.h[g->to[k]];
                        if (hv + 1u < min_nh) min_nh = hv + 1u;
                    }
                }
                if (w.h_cnt[old_h] > 0u) w.h_cnt[old_h]--;
                w.h[u] = min_nh;
                if (min_nh < V) {
                    w.h_cnt[min_nh]++;
                    if (min_nh > max_h) max_h = min_nh;
                }
                w.cur_arc[u] = g->head[u];
                relabels++;
                if (relabels >= relabel_freq) {
                    relabels = 0u;
                    mf_global_relabel_p2(g, s, t, &w, &max_h);
                    break;
                }
            }
        }
    }

    // Residual forward BFS from s on the final valid flow for exact min-cut S.
    if (cut_out != NULL) {
        memset(cut_out, 0, V);
        cut_out[s] = 1u;
        uint32_t qh = 0u, qt = 0u;
        w.q[qt++] = s;
        while (qh < qt) {
            const uint32_t u = w.q[qh++];
            for (uint32_t a = g->head[u]; a < g->head[u + 1u]; a++) {
                const double cap_pair = w.res[a] + w.res[g->rev[a]];
                if (w.res[a] > 1e-13 * cap_pair) {
                    const uint32_t v = g->to[a];
                    if (cut_out[v] == 0u) {
                        cut_out[v] = 1u;
                        w.q[qt++] = v;
                    }
                }
            }
        }
    }

    int nonfin = 0;
    for (uint32_t e = 0u; e < E; e++) {
        const uint32_t fa = g->edge_to_arc[e];
        if (fa == UINT32_MAX) {
            flow_out[e] = 0.0f;
        } else {
            const float f = (float)ldexp(w.res[g->rev[fa]], se);
            flow_out[e] = f;
            if (!isfinite(f)) nonfin = 1;
        }
    }
    const float mff = (float)ldexp(max_flow_s, se);
    *max_flow_out = mff;
    if (!isfinite(mff)) nonfin = 1;
    free(fb);
    return nonfin ? BM_ERR_NONFINITE : BM_OK;
}

typedef struct mf_range_ctx {
    const mf_topo *g;
    uint32_t source;
    uint32_t sink;
    uint32_t b0;
    uint32_t b1;
    const float *cap;
    float *flow_out;
    float *max_flow_out;
    uint8_t *cut_mask_out;
    _Atomic uint32_t err_flags; // bit0=RANGE, bit1=NONFIN, bit2=MEM
} mf_range_ctx;

static void mf_range_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    mf_range_ctx *c = (mf_range_ctx *)vctx;
    const uint32_t cnt = c->b1 - c->b0;
    const uint32_t j0 = (uint32_t)((uint64_t)cnt * idx / chunks);
    const uint32_t j1 = (uint32_t)((uint64_t)cnt * (idx + 1u) / chunks);
    const uint32_t V = c->g->V, E = c->g->E;
    for (uint32_t loc = j0; loc < j1; loc++) {
        const uint32_t b = c->b0 + loc;
        const bm_status st = mf_solve_one(
            c->g, c->source, c->sink, c->cap + (size_t)b * E,
            c->flow_out + (size_t)b * E, &c->max_flow_out[b],
            c->cut_mask_out != NULL ? c->cut_mask_out + (size_t)b * V : NULL);
        if (st != BM_OK) {
            const uint32_t bit = st == BM_ERR_MEMORY
                                     ? 4u
                                     : (st == BM_ERR_NONFINITE ? 2u : 1u);
            atomic_fetch_or_explicit(&c->err_flags, bit, memory_order_relaxed);
        }
    }
}

HIDDEN bm_status bm_comb_cpu_maxflow_range(
    const bm_comb_maxflow_desc *desc, const uint32_t *row_ptr,
    const uint32_t *col_idx, const float *cap, uint32_t b0, uint32_t b1,
    float *flow_out, float *max_flow_out, uint8_t *cut_mask_out,
    uint32_t threads)
{
    if (b1 <= b0) return BM_OK;
    // Validate cap finiteness before topology errors so NONFINITE > RANGE.
    const uint32_t E = desc->n_edges;
    for (uint32_t b = b0; b < b1; b++) {
        const float *cb = cap + (size_t)b * E;
        for (uint32_t e = 0u; e < E; e++) {
            if (!isfinite(cb[e])) return BM_ERR_NONFINITE;
        }
    }

    mf_topo topo;
    bm_status st = mf_topo_build(desc->n_verts, E, row_ptr, col_idx, &topo);
    if (st != BM_OK) return st;

    const uint32_t cnt = b1 - b0;
    mf_range_ctx ctx = {&topo,        desc->source, desc->sink,   b0,
                        b1,           cap,          flow_out,     max_flow_out,
                        cut_mask_out, 0u};
    uint32_t chunks = threads > 1u ? threads * 2u : 1u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > cnt) chunks = cnt;
    if (threads > 1u && cnt >= 2u) {
        bm_pool_run(mf_range_part, &ctx, threads, chunks);
    } else {
        mf_range_part(&ctx, 0u, 1u);
    }
    mf_topo_free(&topo);

    const uint32_t fl = atomic_load_explicit(&ctx.err_flags, memory_order_relaxed);
    if ((fl & 4u) != 0u) return BM_ERR_MEMORY;
    if ((fl & 2u) != 0u) return BM_ERR_NONFINITE;
    if ((fl & 1u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_cpu_comb_maxflow_f32(const bm_comb_maxflow_desc *desc,
                                  const uint32_t *row_ptr,
                                  const uint32_t *col_idx, const float *cap,
                                  float *flow_out, float *max_flow_out,
                                  uint8_t *cut_mask_out,
                                  const bm_comb_params *params,
                                  bm_comb_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || row_ptr == NULL || max_flow_out == NULL ||
        (desc->n_edges > 0u &&
         (col_idx == NULL || cap == NULL || flow_out == NULL))) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_params_check(params);
    if (st != BM_OK) return st;
    st = bm_comb_maxflow_desc_check(desc);
    if (st != BM_OK) return st;

    const uint32_t V = desc->n_verts, E = desc->n_edges, B = desc->batch;
    const uint64_t rp_bytes = ((uint64_t)V + 1ull) * 4ull;
    const uint64_t ci_bytes = (uint64_t)E * 4ull;
    const uint64_t be_bytes = (uint64_t)B * (uint64_t)E * 4ull;
    const uint64_t b_bytes = (uint64_t)B * 4ull;
    const uint64_t cm_bytes = cut_mask_out != NULL ? (uint64_t)B * (uint64_t)V : 0ull;
    const ptr_range outs[3] = {
        {flow_out, be_bytes}, {max_flow_out, b_bytes}, {cut_mask_out, cm_bytes}};
    const ptr_range ins[3] = {
        {row_ptr, rp_bytes}, {col_idx, ci_bytes}, {cap, be_bytes}};
    if (check_ptr_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    const uint64_t work = (uint64_t)B * ((uint64_t)V + (uint64_t)E) * 32ull;
    const uint32_t nt = resolve_threads(params, work);
    st = bm_comb_cpu_maxflow_range(desc, row_ptr, col_idx, cap, 0u, B, flow_out,
                                   max_flow_out, cut_mask_out, nt);
    if (st != BM_OK) return st;

    if (info != NULL) {
        uint32_t best_idx = 0u;
        float best_f = max_flow_out[0];
        for (uint32_t b = 1u; b < B; b++) {
            if (max_flow_out[b] > best_f) {
                best_f = max_flow_out[b];
                best_idx = b;
            }
        }
        info->cpu_items = B;
        stats_from_f32(max_flow_out, B, &info->output_rms, &info->output_peak);
        info->best_value = (double)best_f;
        info->best_index = best_idx;
        info->converged_count = B;
    }
    return BM_OK;
}
