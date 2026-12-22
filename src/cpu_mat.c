// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/mat.h>

#define HIDDEN __attribute__((visibility("hidden")))
#define MAT_PI 3.14159265358979323846264338327950288
#define MAT_TWO_PI 6.28318530717958647692528676655900577
#define MAT_MAX_BUF_BYTES ((size_t)UINT32_MAX)
#define MAT_XRD_WSCALE 64u

// ---------------------------------------------------------------------------
// Utility Helpers, Safe Math, and Error Merging (NONFINITE > RANGE)
// ---------------------------------------------------------------------------

static inline int is_pow2_u32(uint32_t x)
{
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline int mul_ovf_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int ptr_overlap(const void *a, size_t na, const void *b,
                              size_t nb)
{
    if (a == NULL || b == NULL || na == 0u || nb == 0u) return 0;
    uintptr_t ua = (uintptr_t)a, ub = (uintptr_t)b;
    if (ua < ub) return (size_t)(ub - ua) < na;
    return (size_t)(ua - ub) < nb;
}

typedef struct ptr_span {
    const void *ptr;
    size_t len;
} ptr_span;

static int check_ptr_overlaps(const ptr_span *outs, size_t n_outs,
                              const ptr_span *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptr_overlap(outs[i].ptr, outs[i].len, outs[j].ptr, outs[j].len))
                return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptr_overlap(outs[i].ptr, outs[i].len, ins[j].ptr, ins[j].len))
                return 1;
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

static inline void atomic_record_err(_Atomic int *dst, bm_status st)
{
    if (st == BM_OK) return;
    int cur = atomic_load_explicit(dst, memory_order_relaxed);
    for (;;) {
        bm_status nxt = merge_err((bm_status)cur, st);
        if ((int)nxt == cur) return;
        if (atomic_compare_exchange_weak_explicit(
                dst, &cur, (int)nxt, memory_order_relaxed,
                memory_order_relaxed)) {
            return;
        }
    }
}

static uint32_t resolve_threads(const bm_mat_params *params, uint64_t work)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    const size_t cap =
        work > (1ull << 30) ? (size_t)(1ull << 30) : (size_t)work;
    uint32_t nt = bm_linalg_parts_for(cap);
    if (nt == 0u) nt = 1u;
    if (nt > BM_MAT_MAX_THREADS) nt = BM_MAT_MAX_THREADS;
    return nt;
}

static inline uint32_t pick_chunks(uint32_t threads, uint64_t items)
{
    if (threads <= 1u || items <= 1u) return 1u;
    uint64_t ch = (uint64_t)threads * 2ull;
    if (ch > items) ch = items;
    if (ch > BM_POOL_MAX_CHUNKS) ch = BM_POOL_MAX_CHUNKS;
    return (uint32_t)ch;
}

static int check_finite_f32(const float *p, size_t n)
{
    size_t i = 0u;
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    for (; i + 4u <= n; i += 4u) {
        uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(p + i));
        uint32x4_t bad = vceqq_u32(vandq_u32(u, exp_m), exp_m);
        if (vmaxvq_u32(bad) != 0u) return 0;
    }
    for (; i < n; i++) {
        if (!isfinite(p[i])) return 0;
    }
    return 1;
}

static void vec_rms_peak(const float *a, size_t n, double *rms_out,
                         double *peak_out)
{
    double pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = fabs((double)a[i]);
        if (v > pk) pk = v;
    }
    double rms = 0.0;
    if (pk > 0.0 && n > 0u) {
        double ssq = 0.0;
        for (size_t i = 0u; i < n; i++) {
            double q = (double)a[i] / pk;
            ssq += q * q;
        }
        rms = pk * sqrt(ssq / (double)n);
    }
    *rms_out = rms;
    *peak_out = pk;
}

// Fast accurate normal-mode ARM64 NEON expf4 (Cody-Waite + degree-6 minimax).
// Caller validates finiteness before calling or checks outputs.
static inline float32x4_t neon_expf4(float32x4_t x)
{
    const float32x4_t v_hi = vdupq_n_f32(88.3762626647949f);
    const float32x4_t v_lo = vdupq_n_f32(-87.3365447504f);
    float32x4_t xc = vminq_f32(vmaxq_f32(x, v_lo), v_hi);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(xc, inv_ln2));
    int32x4_t ki = vcvtnq_s32_f32(fx);
    float32x4_t r = vfmsq_f32(vfmsq_f32(xc, fx, ln2_hi), fx, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t pow2_bits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2_bits));
}

// Fast accurate normal-mode ARM64 NEON logf4 for strictly positive x > 0.
static inline float32x4_t neon_logf4(float32x4_t x)
{
    const float32x4_t sqrt2 = vdupq_n_f32(1.4142135623730950488f);
    const int32x4_t xi = vreinterpretq_s32_f32(x);
    int32x4_t e = vsubq_s32(vshrq_n_s32(xi, 23), vdupq_n_s32(127));
    float32x4_t m = vreinterpretq_f32_s32(
        vorrq_s32(vandq_s32(xi, vdupq_n_s32(0x007FFFFF)),
                  vdupq_n_s32(0x3F800000)));
    uint32x4_t gt = vcgtq_f32(m, sqrt2);
    e = vsubq_s32(e, vreinterpretq_s32_u32(gt));
    m = vbslq_f32(gt, vmulq_f32(m, vdupq_n_f32(0.5f)), m);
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
    float32x4_t ef = vcvtq_f32_s32(e);
    float32x4_t res = vmulq_f32(p, vmulq_f32(f2, f));
    res = vfmaq_f32(res, vdupq_n_f32(-0.5f), f2);
    res = vaddq_f32(res, f);
    res = vfmaq_f32(res, ef, vdupq_n_f32(-2.12194440e-4f));
    res = vfmaq_f32(res, ef, vdupq_n_f32(0.693359375f));
    return res;
}

// Fast accurate normal-mode ARM64 NEON sinf4 for moderate |x| < 1e6.
static inline float32x4_t neon_sinf4(float32x4_t x)
{
    const float32x4_t inv_pio2 = vdupq_n_f32(0.636619772367581343f);
    const float32x4_t pio2_1 = vdupq_n_f32(1.5707962512969970703125f);
    const float32x4_t pio2_2 = vdupq_n_f32(7.54978941586159635335e-8f);
    const float32x4_t pio2_3 = vdupq_n_f32(5.39030252995776476554e-15f);
    float32x4_t qf = vrndnq_f32(vmulq_f32(x, inv_pio2));
    int32x4_t qi = vcvtnq_s32_f32(qf);
    float32x4_t r = vfmsq_f32(vfmsq_f32(vfmsq_f32(x, qf, pio2_1), qf, pio2_2),
                              qf, pio2_3);
    float32x4_t r2 = vmulq_f32(r, r);
    // sin(r)
    float32x4_t sp = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f),
                               vdupq_n_f32(-1.9515295891e-4f), r2);
    sp = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), sp, r2);
    float32x4_t sv = vfmaq_f32(r, vmulq_f32(r2, r), sp);
    // cos(r)
    float32x4_t cp = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f),
                               vdupq_n_f32(2.443315711809948e-5f), r2);
    cp = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), cp, r2);
    float32x4_t cv = vfmaq_f32(vdupq_n_f32(1.0f), r2,
                               vfmaq_f32(vdupq_n_f32(-0.5f), cp, r2));
    uint32x4_t use_cos = vtstq_u32(vreinterpretq_u32_s32(qi), vdupq_n_u32(1u));
    float32x4_t out = vbslq_f32(use_cos, cv, sv);
    uint32x4_t neg = vshlq_n_u32(
        vandq_u32(vreinterpretq_u32_s32(qi), vdupq_n_u32(2u)), 30);
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(out), neg));
}

// ---------------------------------------------------------------------------
// Descriptor Defaults and Strict NONFINITE > RANGE > ARG Validators
// ---------------------------------------------------------------------------

bm_mat_ch_desc bm_mat_ch_desc_default(uint32_t batch, uint32_t nz, uint32_t ny,
                                      uint32_t nx, uint32_t n_steps,
                                      bm_mat_ch_potential potential)
{
    bm_mat_ch_desc d;
    memset(&d, 0, sizeof d);
    d.batch = batch;
    d.nz = nz;
    d.ny = ny;
    d.nx = nx;
    d.n_steps = n_steps;
    d.potential = potential;
    d.dt = 0.05f;
    d.mobility = 1.0f;
    d.kappa = 0.5f;
    d.well_w = 1.0f;
    d.s_stab = (potential == BM_MAT_CH_SYM_11) ? 2.0f : 0.5f;
    d.dx = 1.0f;
    d.dy = 1.0f;
    d.dz = 1.0f;
    return d;
}

bm_mat_ac_desc bm_mat_ac_desc_default(uint32_t nz, uint32_t ny, uint32_t nx,
                                      uint32_t n_orders, uint32_t n_steps)
{
    bm_mat_ac_desc d;
    memset(&d, 0, sizeof d);
    d.nz = nz;
    d.ny = ny;
    d.nx = nx;
    d.n_orders = n_orders;
    d.n_steps = n_steps;
    d.dt = 0.05f;
    d.mobility = 1.0f;
    d.kappa = 1.0f;
    d.alpha = 1.0f;
    d.beta = 1.0f;
    d.gamma = 1.5f;
    d.dx = 1.0f;
    d.dy = 1.0f;
    d.dz = 1.0f;
    return d;
}

bm_mat_homog_desc bm_mat_homog_desc_default(uint32_t nz, uint32_t ny,
                                            uint32_t nx, uint32_t n_iters,
                                            bm_mat_homog_solver solver)
{
    bm_mat_homog_desc d;
    memset(&d, 0, sizeof d);
    d.nz = nz;
    d.ny = ny;
    d.nx = nx;
    d.n_iters = n_iters;
    d.solver = solver;
    d.macro_strain[0] = 0.01f;
    d.dx = 1.0f;
    d.dy = 1.0f;
    d.dz = 1.0f;
    return d;
}

bm_mat_cp_desc bm_mat_cp_desc_default(uint32_t n_grains, uint32_t n_steps,
                                      bm_mat_cp_lattice lattice)
{
    bm_mat_cp_desc d;
    memset(&d, 0, sizeof d);
    d.n_grains = n_grains;
    d.n_steps = n_steps;
    d.lattice = lattice;
    d.dt = 1e-3f;
    d.young_e = 110e3f; // Cu-like MPa
    d.poisson_nu = 0.34f;
    d.gamma0_dot = 1e-3f;
    d.rate_sens_m = 0.05f;
    d.h0 = 250.0f;
    d.g_sat = 148.0f;
    d.voce_a = 2.0f;
    d.latent_q = 1.4f;
    d.max_slip_inc = 0.05f;
    return d;
}

bm_mat_eam_desc bm_mat_eam_desc_default(uint32_t n_atoms, uint32_t n_r,
                                        uint32_t n_rho, float box_len,
                                        float r_cut, float rho_max)
{
    bm_mat_eam_desc d;
    memset(&d, 0, sizeof d);
    d.n_atoms = n_atoms;
    d.n_r = n_r;
    d.n_rho = n_rho;
    d.box_x = box_len;
    d.box_y = box_len;
    d.box_z = box_len;
    d.r_cut = r_cut;
    d.rho_max = rho_max;
    return d;
}

bm_mat_xrd_desc bm_mat_xrd_desc_default(uint32_t n_atoms, uint32_t n_species,
                                        uint32_t n_q, bm_mat_xrd_method method)
{
    bm_mat_xrd_desc d;
    memset(&d, 0, sizeof d);
    d.n_atoms = n_atoms;
    d.n_species = n_species;
    d.n_q = n_q;
    d.n_bins = (method == BM_MAT_XRD_HIST) ? 4096u : 0u;
    d.method = method;
    d.r_max = (method == BM_MAT_XRD_HIST) ? 100.0f : 0.0f;
    return d;
}

bm_status bm_mat_params_check(const bm_mat_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->flags != 0u) return BM_ERR_ARG;
    if (params->threads > BM_MAT_MAX_THREADS) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_mat_ch_desc_check(const bm_mat_ch_desc *d)
{
    if (d == NULL) return BM_ERR_ARG;
    if (d->flags != 0u) return BM_ERR_ARG;
    if (d->potential != BM_MAT_CH_ASYM_01 && d->potential != BM_MAT_CH_SYM_11) {
        return BM_ERR_ARG;
    }
    if (d->batch == 0u || d->batch > BM_MAT_MAX_BATCH || d->n_steps == 0u ||
        d->n_steps > BM_MAT_MAX_STEPS) {
        return BM_ERR_ARG;
    }
    if (d->nz == 1u) {
        if (d->ny < BM_MAT_MIN_FFT_2D || d->ny > BM_MAT_MAX_FFT_2D ||
            d->nx < BM_MAT_MIN_FFT_2D || d->nx > BM_MAT_MAX_FFT_2D ||
            !is_pow2_u32(d->ny) || !is_pow2_u32(d->nx)) {
            return BM_ERR_ARG;
        }
    } else {
        if (d->nz < BM_MAT_MIN_FFT_3D || d->nz > BM_MAT_MAX_FFT_3D ||
            d->ny < BM_MAT_MIN_FFT_3D || d->ny > BM_MAT_MAX_FFT_3D ||
            d->nx < BM_MAT_MIN_FFT_3D || d->nx > BM_MAT_MAX_FFT_3D ||
            !is_pow2_u32(d->nz) || !is_pow2_u32(d->ny) || !is_pow2_u32(d->nx)) {
            return BM_ERR_ARG;
        }
    }
    // Check ALL floats for NONFINITE before any RANGE check.
    if (!isfinite(d->dt) || !isfinite(d->mobility) || !isfinite(d->kappa) ||
        !isfinite(d->well_w) || !isfinite(d->s_stab) || !isfinite(d->dx) ||
        !isfinite(d->dy) || !isfinite(d->dz)) {
        return BM_ERR_NONFINITE;
    }
    if (d->dt <= 0.0f || d->mobility <= 0.0f || d->kappa <= 0.0f ||
        d->well_w < 0.0f || d->s_stab < 0.0f || d->dx <= 0.0f ||
        d->dy <= 0.0f || d->dz <= 0.0f) {
        return BM_ERR_RANGE;
    }
    const float kx_max = (float)MAT_PI / d->dx;
    const float ky_max = (float)MAT_PI / d->dy;
    const float kz_max = d->nz > 1u ? ((float)MAT_PI / d->dz) : 0.0f;
    const float k2_max = kx_max * kx_max + ky_max * ky_max + kz_max * kz_max;
    const float dtm = d->dt * d->mobility;
    const float den_max =
        1.0f + dtm * (d->kappa * k2_max * k2_max + d->s_stab * k2_max);
    if (!isfinite(k2_max) || !isfinite(dtm) || !isfinite(den_max)) {
        return BM_ERR_RANGE;
    }
    size_t vox = 0u, tot = 0u, bytes = 0u, c_hat_bytes = 0u;
    if (mul_ovf_sz(d->nz, d->ny, &vox) || mul_ovf_sz(vox, d->nx, &vox) ||
        mul_ovf_sz(d->batch, vox, &tot) ||
        mul_ovf_sz(tot, sizeof(float), &bytes) || bytes > MAT_MAX_BUF_BYTES) {
        return BM_ERR_ARG;
    }
    size_t nxh = (size_t)(d->nx >> 1u) + 1u;
    if (mul_ovf_sz((size_t)d->batch * d->nz * d->ny, nxh * 8u, &c_hat_bytes) ||
        c_hat_bytes > MAT_MAX_BUF_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_mat_ac_desc_check(const bm_mat_ac_desc *d)
{
    if (d == NULL) return BM_ERR_ARG;
    if (d->flags != 0u) return BM_ERR_ARG;
    if (d->n_orders == 0u || d->n_orders > BM_MAT_MAX_ORDERS ||
        d->n_steps == 0u || d->n_steps > BM_MAT_MAX_STEPS) {
        return BM_ERR_ARG;
    }
    if (d->nz != 1u &&
        (d->nz < BM_MAT_MIN_AC_DIM || d->nz > BM_MAT_MAX_AC_DIM)) {
        return BM_ERR_ARG;
    }
    if (d->ny < BM_MAT_MIN_AC_DIM || d->ny > BM_MAT_MAX_AC_DIM ||
        d->nx < BM_MAT_MIN_AC_DIM || d->nx > BM_MAT_MAX_AC_DIM) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->dt) || !isfinite(d->mobility) || !isfinite(d->kappa) ||
        !isfinite(d->alpha) || !isfinite(d->beta) || !isfinite(d->gamma) ||
        !isfinite(d->dx) || !isfinite(d->dy) || !isfinite(d->dz)) {
        return BM_ERR_NONFINITE;
    }
    if (d->dt <= 0.0f || d->mobility <= 0.0f || d->kappa < 0.0f ||
        d->alpha < 0.0f || d->beta < 0.0f || d->gamma < 0.0f ||
        d->dx <= 0.0f || d->dy <= 0.0f || d->dz <= 0.0f) {
        return BM_ERR_RANGE;
    }
    const float inv_dx2 = 1.0f / (d->dx * d->dx);
    const float inv_dy2 = 1.0f / (d->dy * d->dy);
    const float inv_dz2 = d->nz > 1u ? (1.0f / (d->dz * d->dz)) : 0.0f;
    if (!isfinite(inv_dx2) || !isfinite(inv_dy2) || !isfinite(inv_dz2) ||
        !isfinite(d->dt * d->mobility)) {
        return BM_ERR_RANGE;
    }
    size_t vox = 0u, tot = 0u, bytes = 0u;
    if (mul_ovf_sz(d->nz, d->ny, &vox) || mul_ovf_sz(vox, d->nx, &vox) ||
        mul_ovf_sz(d->n_orders, vox, &tot) ||
        mul_ovf_sz(tot, sizeof(float), &bytes) || bytes > MAT_MAX_BUF_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_mat_homog_desc_check(const bm_mat_homog_desc *d)
{
    if (d == NULL) return BM_ERR_ARG;
    if (d->flags != 0u) return BM_ERR_ARG;
    if (d->solver != BM_MAT_HOMOG_BASIC && d->solver != BM_MAT_HOMOG_CG) {
        return BM_ERR_ARG;
    }
    if (d->n_iters == 0u || d->n_iters > BM_MAT_MAX_HOMOG_ITERS) {
        return BM_ERR_ARG;
    }
    const int is_3d = (d->nz > 1u);
    if (!is_3d) {
        if (d->nz != 1u || d->ny < BM_MAT_MIN_FFT_2D ||
            d->ny > BM_MAT_MAX_FFT_2D || d->nx < BM_MAT_MIN_FFT_2D ||
            d->nx > BM_MAT_MAX_FFT_2D || !is_pow2_u32(d->ny) ||
            !is_pow2_u32(d->nx)) {
            return BM_ERR_ARG;
        }
    } else {
        if (d->nz < BM_MAT_MIN_FFT_3D || d->nz > 128u ||
            d->ny < BM_MAT_MIN_FFT_3D || d->ny > 128u ||
            d->nx < BM_MAT_MIN_FFT_3D || d->nx > 128u || !is_pow2_u32(d->nz) ||
            !is_pow2_u32(d->ny) || !is_pow2_u32(d->nx)) {
            return BM_ERR_ARG;
        }
    }
    for (int i = 0; i < 6; i++) {
        if (!isfinite(d->macro_strain[i])) return BM_ERR_NONFINITE;
    }
    if (!isfinite(d->lambda0) || !isfinite(d->mu0) || !isfinite(d->dx) ||
        !isfinite(d->dy) || !isfinite(d->dz)) {
        return BM_ERR_NONFINITE;
    }
    if (d->dx <= 0.0f || d->dy <= 0.0f || d->dz <= 0.0f) {
        return BM_ERR_RANGE;
    }
    if (!(d->lambda0 == 0.0f && d->mu0 == 0.0f)) {
        if (d->mu0 <= 0.0f) return BM_ERR_RANGE;
        const float k_min =
            is_3d ? (d->lambda0 + (2.0f / 3.0f) * d->mu0)
                  : (d->lambda0 + d->mu0);
        if (!(k_min > 0.0f) || !isfinite(d->lambda0 + 2.0f * d->mu0) ||
            !(d->lambda0 + 2.0f * d->mu0 > 0.0f)) {
            return BM_ERR_RANGE;
        }
    }
    const float dkx = (float)MAT_TWO_PI / ((float)d->nx * d->dx);
    const float dky = (float)MAT_TWO_PI / ((float)d->ny * d->dy);
    const float dkz =
        is_3d ? ((float)MAT_TWO_PI / ((float)d->nz * d->dz)) : 0.0f;
    if (!isfinite(dkx) || !isfinite(dky) || !isfinite(dkz) || dkx <= 0.0f ||
        dky <= 0.0f || (is_3d && dkz <= 0.0f)) {
        return BM_ERR_RANGE;
    }
    const size_t nc = is_3d ? 6u : 3u;
    size_t vox = 0u, tot = 0u, bytes = 0u, cbytes = 0u;
    if (mul_ovf_sz(d->nz, d->ny, &vox) || mul_ovf_sz(vox, d->nx, &vox) ||
        mul_ovf_sz(nc, vox, &tot) || mul_ovf_sz(tot, sizeof(float), &bytes) ||
        bytes > MAT_MAX_BUF_BYTES) {
        return BM_ERR_ARG;
    }
    size_t nxh = (size_t)(d->nx >> 1u) + 1u;
    if (mul_ovf_sz(nc * (size_t)d->nz * d->ny, nxh * 8u, &cbytes) ||
        cbytes > MAT_MAX_BUF_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_mat_cp_desc_check(const bm_mat_cp_desc *d)
{
    if (d == NULL) return BM_ERR_ARG;
    if ((d->flags & ~BM_MAT_CP_VEL_GRAD_PER_STEP) != 0u) return BM_ERR_ARG;
    if (d->lattice != BM_MAT_CP_FCC && d->lattice != BM_MAT_CP_BCC) {
        return BM_ERR_ARG;
    }
    if (d->n_grains == 0u || d->n_grains > BM_MAT_MAX_GRAINS ||
        d->n_steps == 0u || d->n_steps > 4096u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->dt) || !isfinite(d->young_e) || !isfinite(d->poisson_nu) ||
        !isfinite(d->gamma0_dot) || !isfinite(d->rate_sens_m) ||
        !isfinite(d->h0) || !isfinite(d->g_sat) || !isfinite(d->voce_a) ||
        !isfinite(d->latent_q) || !isfinite(d->max_slip_inc)) {
        return BM_ERR_NONFINITE;
    }
    if (d->dt <= 0.0f || d->young_e <= 0.0f || d->poisson_nu <= -0.99f ||
        d->poisson_nu >= 0.499f || d->gamma0_dot <= 0.0f ||
        d->rate_sens_m < 0.02f || d->rate_sens_m > 1.0f || d->h0 < 0.0f ||
        d->g_sat <= 0.0f || d->voce_a < 0.0f || d->latent_q < 0.0f ||
        d->max_slip_inc <= 0.0f) {
        return BM_ERR_RANGE;
    }
    size_t b12 = 0u, vg = 0u;
    if (mul_ovf_sz(d->n_grains, 48u, &b12) || b12 > MAT_MAX_BUF_BYTES) {
        return BM_ERR_ARG;
    }
    if ((d->flags & BM_MAT_CP_VEL_GRAD_PER_STEP) != 0u) {
        if (mul_ovf_sz(d->n_grains, (size_t)d->n_steps * 36u, &vg) ||
            vg > MAT_MAX_BUF_BYTES) {
            return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

bm_status bm_mat_eam_desc_check(const bm_mat_eam_desc *d)
{
    if (d == NULL) return BM_ERR_ARG;
    if (d->flags != 0u) return BM_ERR_ARG;
    if (d->n_atoms == 0u || d->n_atoms > BM_MAT_MAX_ATOMS ||
        d->n_r < BM_MAT_MIN_SPLINE_KNOTS || d->n_r > BM_MAT_MAX_SPLINE_KNOTS ||
        d->n_rho < BM_MAT_MIN_SPLINE_KNOTS ||
        d->n_rho > BM_MAT_MAX_SPLINE_KNOTS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->box_x) || !isfinite(d->box_y) || !isfinite(d->box_z) ||
        !isfinite(d->r_cut) || !isfinite(d->rho_max)) {
        return BM_ERR_NONFINITE;
    }
    if (d->box_x <= 0.0f || d->box_y <= 0.0f || d->box_z <= 0.0f ||
        d->r_cut <= 0.0f || d->rho_max <= 0.0f) {
        return BM_ERR_RANGE;
    }
    const float min_box = fminf(d->box_x, fminf(d->box_y, d->box_z));
    if (2.0f * d->r_cut > min_box * (1.0f + 1e-6f)) {
        return BM_ERR_RANGE;
    }
    const float dr = d->r_cut / (float)(d->n_r - 1u);
    const float drho = d->rho_max / (float)(d->n_rho - 1u);
    if (!isfinite(1.0f / dr) || !isfinite(1.0f / drho) ||
        !isfinite(d->r_cut * d->r_cut)) {
        return BM_ERR_RANGE;
    }
    size_t pos_b = 0u;
    if (mul_ovf_sz(d->n_atoms, 12u, &pos_b) || pos_b > MAT_MAX_BUF_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_mat_xrd_desc_check(const bm_mat_xrd_desc *d)
{
    if (d == NULL) return BM_ERR_ARG;
    if (d->flags != 0u) return BM_ERR_ARG;
    if (d->method != BM_MAT_XRD_DIRECT && d->method != BM_MAT_XRD_HIST) {
        return BM_ERR_ARG;
    }
    if (d->n_atoms == 0u || d->n_atoms > BM_MAT_MAX_XRD_ATOMS ||
        d->n_species == 0u || d->n_species > BM_MAT_MAX_XRD_SPECIES ||
        d->n_q == 0u || d->n_q > BM_MAT_MAX_XRD_Q) {
        return BM_ERR_ARG;
    }
    if (d->method == BM_MAT_XRD_HIST && d->n_bins != 0u &&
        (d->n_bins < BM_MAT_MIN_XRD_BINS || d->n_bins > BM_MAT_MAX_XRD_BINS)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->r_max)) return BM_ERR_NONFINITE;
    if (d->method == BM_MAT_XRD_HIST) {
        if (d->r_max <= 0.0f) return BM_ERR_RANGE;
        const uint32_t nb = d->n_bins == 0u ? 4096u : d->n_bins;
        if (!isfinite((float)nb / d->r_max)) return BM_ERR_RANGE;
    } else if (d->r_max < 0.0f) {
        return BM_ERR_RANGE;
    }
    size_t pos_b = 0u, ff_b = 0u;
    if (mul_ovf_sz(d->n_atoms, 12u, &pos_b) || pos_b > MAT_MAX_BUF_BYTES ||
        mul_ovf_sz((size_t)d->n_species * d->n_q, 4u, &ff_b) ||
        ff_b > MAT_MAX_BUF_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Baremetal Pure-NEON 1D/2D/3D Stockham FFT (M in {4, 8, ..., 4096})
// ---------------------------------------------------------------------------

typedef struct mat_c2 {
    float re;
    float im;
} mat_c2;

// Cached twiddle tables for powers of 2 from 4..4096 (indexed by log2(M)).
static pthread_mutex_t g_tw_lock = PTHREAD_MUTEX_INITIALIZER;
static mat_c2 *g_tw_c2c[13];  // M = 1<<lg, length M
static mat_c2 *g_tw_half[13]; // length M/2 + 1 for R2C/C2R of real length 2M

static uint32_t u32_log2(uint32_t m)
{
    uint32_t lg = 0u;
    while ((1u << lg) < m) lg++;
    return lg;
}

static int ensure_cpu_twiddles(uint32_t m)
{
    uint32_t lg = u32_log2(m);
    if (lg < 2u || lg > 12u) return 0;
    pthread_mutex_lock(&g_tw_lock);
    int ok = 1;
    if (g_tw_c2c[lg] == NULL) {
        mat_c2 *c = (mat_c2 *)malloc((size_t)m * sizeof *c);
        mat_c2 *h = (mat_c2 *)malloc(((size_t)(m >> 1u) + 1u) * sizeof *h);
        if (c == NULL || h == NULL) {
            free(c);
            free(h);
            ok = 0;
        } else {
            const double ang0 = -MAT_TWO_PI / (double)m;
            for (uint32_t k = 0u; k < m; k++) {
                double a = ang0 * (double)k;
                c[k].re = (float)cos(a);
                c[k].im = (float)sin(a);
            }
            const double ang1 = -MAT_PI / (double)m; // -2*pi / (2*M)
            for (uint32_t k = 0u; k <= (m >> 1u); k++) {
                double a = ang1 * (double)k;
                h[k].re = (float)cos(a);
                h[k].im = (float)sin(a);
            }
            g_tw_c2c[lg] = c;
            g_tw_half[lg] = h;
        }
    }
    pthread_mutex_unlock(&g_tw_lock);
    return ok;
}

static __attribute__((destructor)) void cpu_mat_tw_cleanup(void)
{
    pthread_mutex_lock(&g_tw_lock);
    for (int i = 0; i < 13; i++) {
        free(g_tw_c2c[i]);
        free(g_tw_half[i]);
        g_tw_c2c[i] = NULL;
        g_tw_half[i] = NULL;
    }
    pthread_mutex_unlock(&g_tw_lock);
}

static inline mat_c2 c2_mul_tw(mat_c2 a, mat_c2 w, int inv)
{
    float wi = inv ? -w.im : w.im;
    return (mat_c2){fmaf(a.re, w.re, -a.im * wi), fmaf(a.re, wi, a.im * w.re)};
}

// Stockham out-of-place C2C FFT for M = 2^lg (M >= 4); src and tmp both [M].
// Leaves result in src.
static void cpu_fft_c2c(mat_c2 *src, mat_c2 *tmp, uint32_t M, int inv)
{
    const uint32_t lg = u32_log2(M);
    const mat_c2 *tw = g_tw_c2c[lg];
    mat_c2 *a = src;
    mat_c2 *b = tmp;
    uint32_t m_cur = 1u;
    uint32_t s = M;
    while (s >= 4u) {
        s >>= 2u;
        const uint32_t nbf = M >> 2u;
        const uint32_t mask = M - 1u;
        for (uint32_t t = 0u; t < nbf; t++) {
            const uint32_t j = t / m_cur;
            const uint32_t r = t & (m_cur - 1u);
            mat_c2 v0 = a[(j + 0u * s) * m_cur + r];
            mat_c2 v1 = a[(j + 1u * s) * m_cur + r];
            mat_c2 v2 = a[(j + 2u * s) * m_cur + r];
            mat_c2 v3 = a[(j + 3u * s) * m_cur + r];
            if (m_cur > 1u && r > 0u) {
                const uint32_t step = r * s;
                v1 = c2_mul_tw(v1, tw[(1u * step) & mask], inv);
                v2 = c2_mul_tw(v2, tw[(2u * step) & mask], inv);
                v3 = c2_mul_tw(v3, tw[(3u * step) & mask], inv);
            }
            mat_c2 a0 = {v0.re + v2.re, v0.im + v2.im};
            mat_c2 a1 = {v0.re - v2.re, v0.im - v2.im};
            mat_c2 a2 = {v1.re + v3.re, v1.im + v3.im};
            mat_c2 a3 = {v1.re - v3.re, v1.im - v3.im};
            const uint32_t ob = j * (4u * m_cur) + r;
            b[ob + 0u * m_cur] = (mat_c2){a0.re + a2.re, a0.im + a2.im};
            b[ob + 2u * m_cur] = (mat_c2){a0.re - a2.re, a0.im - a2.im};
            if (!inv) {
                b[ob + 1u * m_cur] = (mat_c2){a1.re + a3.im, a1.im - a3.re};
                b[ob + 3u * m_cur] = (mat_c2){a1.re - a3.im, a1.im + a3.re};
            } else {
                b[ob + 1u * m_cur] = (mat_c2){a1.re - a3.im, a1.im + a3.re};
                b[ob + 3u * m_cur] = (mat_c2){a1.re + a3.im, a1.im - a3.re};
            }
        }
        m_cur <<= 2u;
        mat_c2 *sw = a;
        a = b;
        b = sw;
    }
    if (s == 2u) {
        const uint32_t nbf = M >> 1u;
        for (uint32_t r = 0u; r < nbf; r++) {
            mat_c2 v0 = a[r];
            mat_c2 v1 = a[nbf + r];
            if (r > 0u) v1 = c2_mul_tw(v1, tw[r], inv);
            b[r] = (mat_c2){v0.re + v1.re, v0.im + v1.im};
            b[nbf + r] = (mat_c2){v0.re - v1.re, v0.im - v1.im};
        }
        mat_c2 *sw = a;
        a = b;
        b = sw;
    }
    if (a != src) memcpy(src, a, (size_t)M * sizeof(mat_c2));
}

// 1D R2C of real[N] (N >= 8 pow2) -> out[N/2 + 1]. Needs tmp_a, tmp_b [N/2].
static void cpu_fft_r2c_1d(const float *in, mat_c2 *out, mat_c2 *tmp_a,
                           mat_c2 *tmp_b, uint32_t N)
{
    const uint32_t M = N >> 1u;
    const uint32_t mh = M >> 1u;
    const mat_c2 *twh = g_tw_half[u32_log2(M)];
    for (uint32_t j = 0u; j < M; j++) {
        tmp_a[j].re = in[2u * j];
        tmp_a[j].im = in[2u * j + 1u];
    }
    cpu_fft_c2c(tmp_a, tmp_b, M, 0);
    out[0] = (mat_c2){tmp_a[0].re + tmp_a[0].im, 0.0f};
    out[M] = (mat_c2){tmp_a[0].re - tmp_a[0].im, 0.0f};
    out[mh] = (mat_c2){tmp_a[mh].re, -tmp_a[mh].im};
    for (uint32_t k = 1u; k < mh; k++) {
        const uint32_t mk = M - k;
        mat_c2 a = tmp_a[k], b = tmp_a[mk];
        mat_c2 e = {0.5f * a.re + 0.5f * b.re, 0.5f * a.im - 0.5f * b.im};
        mat_c2 o = {0.5f * a.im + 0.5f * b.im, 0.5f * b.re - 0.5f * a.re};
        mat_c2 w = c2_mul_tw(o, twh[k], 0);
        out[k] = (mat_c2){e.re + w.re, e.im + w.im};
        out[mk] = (mat_c2){e.re - w.re, -(e.im - w.im)};
    }
}

// 1D C2R of in[N/2 + 1] -> out[N], scaled by scale (1/N or 1/(N*H*D)).
static void cpu_fft_c2r_1d(const mat_c2 *in, float *out, mat_c2 *tmp_a,
                           mat_c2 *tmp_b, uint32_t N, float scale)
{
    const uint32_t M = N >> 1u;
    const uint32_t mh = M >> 1u;
    const mat_c2 *twh = g_tw_half[u32_log2(M)];
    tmp_a[0] = (mat_c2){in[0].re + in[M].re, in[0].re - in[M].re};
    tmp_a[mh] = (mat_c2){2.0f * in[mh].re, -2.0f * in[mh].im};
    for (uint32_t k = 1u; k < mh; k++) {
        const uint32_t mk = M - k;
        mat_c2 a = in[k], b = in[mk];
        mat_c2 e2 = {a.re + b.re, a.im - b.im};
        mat_c2 d = {a.re - b.re, a.im + b.im};
        mat_c2 w = twh[k];
        mat_c2 o2 = {fmaf(w.re, d.re, w.im * d.im),
                     fmaf(w.re, d.im, -w.im * d.re)};
        tmp_a[k] = (mat_c2){e2.re - o2.im, e2.im + o2.re};
        tmp_a[mk] = (mat_c2){e2.re + o2.im, -e2.im + o2.re};
    }
    cpu_fft_c2c(tmp_a, tmp_b, M, 1);
    for (uint32_t j = 0u; j < M; j++) {
        out[2u * j] = tmp_a[j].re * scale;
        out[2u * j + 1u] = tmp_a[j].im * scale;
    }
}

typedef struct fft_grid_ctx {
    const float *r_in;
    float *r_out;
    mat_c2 *c_buf;
    uint32_t nz, ny, nx, nxh;
    float scale;
    int inv;
    _Atomic int err;
} fft_grid_ctx;

static void fft_rows_r2c_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    fft_grid_ctx *c = (fft_grid_ctx *)arg;
    const uint32_t rows = c->nz * c->ny;
    const uint32_t r0 = (uint32_t)(((uint64_t)rows * idx) / chunks);
    const uint32_t r1 = (uint32_t)(((uint64_t)rows * (idx + 1u)) / chunks);
    const uint32_t M = c->nx >> 1u;
    mat_c2 *ta = (mat_c2 *)malloc((size_t)M * 2u * sizeof(mat_c2));
    if (ta == NULL) {
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }
    mat_c2 *tb = ta + M;
    for (uint32_t r = r0; r < r1; r++) {
        cpu_fft_r2c_1d(c->r_in + (size_t)r * c->nx,
                       c->c_buf + (size_t)r * c->nxh, ta, tb, c->nx);
    }
    free(ta);
}

static void fft_rows_c2r_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    fft_grid_ctx *c = (fft_grid_ctx *)arg;
    const uint32_t rows = c->nz * c->ny;
    const uint32_t r0 = (uint32_t)(((uint64_t)rows * idx) / chunks);
    const uint32_t r1 = (uint32_t)(((uint64_t)rows * (idx + 1u)) / chunks);
    const uint32_t M = c->nx >> 1u;
    mat_c2 *ta = (mat_c2 *)malloc((size_t)M * 2u * sizeof(mat_c2));
    if (ta == NULL) {
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }
    mat_c2 *tb = ta + M;
    for (uint32_t r = r0; r < r1; r++) {
        cpu_fft_c2r_1d(c->c_buf + (size_t)r * c->nxh,
                       c->r_out + (size_t)r * c->nx, ta, tb, c->nx, c->scale);
    }
    free(ta);
}

static void fft_cols_y_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    fft_grid_ctx *c = (fft_grid_ctx *)arg;
    const uint32_t total = c->nz * c->nxh;
    const uint32_t i0 = (uint32_t)(((uint64_t)total * idx) / chunks);
    const uint32_t i1 = (uint32_t)(((uint64_t)total * (idx + 1u)) / chunks);
    const uint32_t ny = c->ny, nxh = c->nxh;
    mat_c2 *ta = (mat_c2 *)malloc((size_t)ny * 2u * sizeof(mat_c2));
    if (ta == NULL) {
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }
    mat_c2 *tb = ta + ny;
    for (uint32_t it = i0; it < i1; it++) {
        const uint32_t z = it / nxh, col = it % nxh;
        mat_c2 *sl = c->c_buf + (size_t)z * ny * nxh + col;
        for (uint32_t y = 0u; y < ny; y++) ta[y] = sl[(size_t)y * nxh];
        cpu_fft_c2c(ta, tb, ny, c->inv);
        for (uint32_t y = 0u; y < ny; y++) sl[(size_t)y * nxh] = ta[y];
    }
    free(ta);
}

static void fft_depth_z_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    fft_grid_ctx *c = (fft_grid_ctx *)arg;
    const uint32_t plane = c->ny * c->nxh;
    const uint32_t i0 = (uint32_t)(((uint64_t)plane * idx) / chunks);
    const uint32_t i1 = (uint32_t)(((uint64_t)plane * (idx + 1u)) / chunks);
    const uint32_t nz = c->nz;
    mat_c2 *ta = (mat_c2 *)malloc((size_t)nz * 2u * sizeof(mat_c2));
    if (ta == NULL) {
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }
    mat_c2 *tb = ta + nz;
    for (uint32_t it = i0; it < i1; it++) {
        mat_c2 *base = c->c_buf + it;
        for (uint32_t z = 0u; z < nz; z++) ta[z] = base[(size_t)z * plane];
        cpu_fft_c2c(ta, tb, nz, c->inv);
        for (uint32_t z = 0u; z < nz; z++) base[(size_t)z * plane] = ta[z];
    }
    free(ta);
}

static bm_status cpu_fft_r2c_grid(const float *in, mat_c2 *out, uint32_t nz,
                                  uint32_t ny, uint32_t nx, uint32_t threads)
{
    if (!ensure_cpu_twiddles(nx >> 1u) || !ensure_cpu_twiddles(ny) ||
        (nz > 1u && !ensure_cpu_twiddles(nz))) {
        return BM_ERR_MEMORY;
    }
    fft_grid_ctx ctx = {in, NULL, out, nz, ny, nx, (nx >> 1u) + 1u, 1.0f, 0, 0};
    bm_pool_run(fft_rows_r2c_worker, &ctx, threads,
                pick_chunks(threads, (uint64_t)nz * ny));
    bm_status st = (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
    if (st != BM_OK) return st;
    bm_pool_run(fft_cols_y_worker, &ctx, threads,
                pick_chunks(threads, (uint64_t)nz * ctx.nxh));
    st = (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
    if (st != BM_OK) return st;
    if (nz > 1u) {
        bm_pool_run(fft_depth_z_worker, &ctx, threads,
                    pick_chunks(threads, (uint64_t)ny * ctx.nxh));
        st = (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
    }
    return st;
}

static bm_status cpu_fft_c2r_grid(mat_c2 *in_scratch, float *out, uint32_t nz,
                                  uint32_t ny, uint32_t nx, uint32_t threads)
{
    if (!ensure_cpu_twiddles(nx >> 1u) || !ensure_cpu_twiddles(ny) ||
        (nz > 1u && !ensure_cpu_twiddles(nz))) {
        return BM_ERR_MEMORY;
    }
    const float inv_n =
        1.0f / ((float)nz * (float)ny * (float)nx);
    fft_grid_ctx ctx = {NULL, out, in_scratch, nz, ny, nx, (nx >> 1u) + 1u,
                        inv_n, 1, 0};
    bm_status st = BM_OK;
    if (nz > 1u) {
        bm_pool_run(fft_depth_z_worker, &ctx, threads,
                    pick_chunks(threads, (uint64_t)ny * ctx.nxh));
        st = (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
        if (st != BM_OK) return st;
    }
    bm_pool_run(fft_cols_y_worker, &ctx, threads,
                pick_chunks(threads, (uint64_t)nz * ctx.nxh));
    st = (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
    if (st != BM_OK) return st;
    bm_pool_run(fft_rows_c2r_worker, &ctx, threads,
                pick_chunks(threads, (uint64_t)nz * ny));
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Pillar 1: Semi-Implicit Spectral Cahn-Hilliard Spinodal Decomposition
// ---------------------------------------------------------------------------

typedef struct ch_fprime_ctx {
    const float *c_cur;
    float *fp_out;
    size_t n;
    float w;
    int is_sym;
    _Atomic int err;
} ch_fprime_ctx;

static void ch_fprime_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    ch_fprime_ctx *c = (ch_fprime_ctx *)arg;
    const size_t i0 = ((uint64_t)c->n * idx) / chunks;
    const size_t i1 = ((uint64_t)c->n * (idx + 1u)) / chunks;
    const float w = c->w;
    const float half_w = 0.5f * w;
    size_t i = i0;
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    int bad = 0;
    if (c->is_sym) {
        const float32x4_t vw = vdupq_n_f32(w);
        const float32x4_t vone = vdupq_n_f32(1.0f);
        for (; i + 4u <= i1; i += 4u) {
            float32x4_t vc = vld1q_f32(c->c_cur + i);
            float32x4_t fp =
                vmulq_f32(vw, vmulq_f32(vc, vfmsq_f32(vnegq_f32(vone),
                                                      vnegq_f32(vc), vc)));
            uint32x4_t u = vreinterpretq_u32_f32(fp);
            if (vmaxvq_u32(vceqq_u32(vandq_u32(u, exp_m), exp_m)) != 0u) {
                bad = 1;
            }
            vst1q_f32(c->fp_out + i, fp);
        }
        for (; i < i1; i++) {
            float v = c->c_cur[i];
            float fp = w * v * (v * v - 1.0f);
            if (!isfinite(fp)) bad = 1;
            c->fp_out[i] = fp;
        }
    } else {
        const float32x4_t vhw = vdupq_n_f32(half_w);
        const float32x4_t vone = vdupq_n_f32(1.0f);
        const float32x4_t vtwo = vdupq_n_f32(2.0f);
        for (; i + 4u <= i1; i += 4u) {
            float32x4_t vc = vld1q_f32(c->c_cur + i);
            float32x4_t t1 = vsubq_f32(vone, vc);
            float32x4_t t2 = vfmsq_f32(vone, vtwo, vc);
            float32x4_t fp = vmulq_f32(vhw, vmulq_f32(vc, vmulq_f32(t1, t2)));
            uint32x4_t u = vreinterpretq_u32_f32(fp);
            if (vmaxvq_u32(vceqq_u32(vandq_u32(u, exp_m), exp_m)) != 0u) {
                bad = 1;
            }
            vst1q_f32(c->fp_out + i, fp);
        }
        for (; i < i1; i++) {
            float v = c->c_cur[i];
            float fp = half_w * v * (1.0f - v) * (1.0f - 2.0f * v);
            if (!isfinite(fp)) bad = 1;
            c->fp_out[i] = fp;
        }
    }
    if (bad) atomic_record_err(&c->err, BM_ERR_NONFINITE);
}

typedef struct ch_spec_ctx {
    mat_c2 *c_hat;
    mat_c2 *g_hat;
    uint32_t nz, ny, nx, nxh;
    float dkx, dky, dkz;
    float dtm, kappa, s_stab;
} ch_spec_ctx;

static void ch_spec_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    ch_spec_ctx *c = (ch_spec_ctx *)arg;
    const uint32_t rows = c->nz * c->ny;
    const uint32_t r0 = (uint32_t)(((uint64_t)rows * idx) / chunks);
    const uint32_t r1 = (uint32_t)(((uint64_t)rows * (idx + 1u)) / chunks);
    const uint32_t ny = c->ny, nz = c->nz, nxh = c->nxh;
    for (uint32_t r = r0; r < r1; r++) {
        const uint32_t z = r / ny, y = r % ny;
        const int qi = (y <= (ny >> 1u)) ? (int)y : ((int)y - (int)ny);
        const int ri =
            (nz > 1u) ? ((z <= (nz >> 1u)) ? (int)z : ((int)z - (int)nz)) : 0;
        const float ky = c->dky * (float)qi;
        const float kz = c->dkz * (float)ri;
        const float kyz2 = ky * ky + kz * kz;
        mat_c2 *ch = c->c_hat + (size_t)r * nxh;
        mat_c2 *gh = c->g_hat + (size_t)r * nxh;
        for (uint32_t p = 0u; p < nxh; p++) {
            const float kx = c->dkx * (float)p;
            const float k2 = kx * kx + kyz2;
            const float dtm_k2 = c->dtm * k2;
            const float num_c = 1.0f + dtm_k2 * c->s_stab;
            const float den = 1.0f + dtm_k2 * (c->kappa * k2 + c->s_stab);
            const mat_c2 cv = ch[p];
            const mat_c2 gv = gh[p];
            mat_c2 nv = {fmaf(num_c, cv.re, -dtm_k2 * gv.re) / den,
                         fmaf(num_c, cv.im, -dtm_k2 * gv.im) / den};
            ch[p] = nv;
            gh[p] = nv;
        }
    }
}

HIDDEN bm_status bm_mat_cpu_ch_range(const bm_mat_ch_desc *desc,
                                     const float *c_in, float *c_out,
                                     uint32_t b_lo, uint32_t b_hi,
                                     uint32_t threads, double *mean_c_out,
                                     double *free_e_out)
{
    const uint32_t nz = desc->nz, ny = desc->ny, nx = desc->nx;
    const uint32_t nxh = (nx >> 1u) + 1u;
    const size_t vox = (size_t)nz * ny * nx;
    const size_t spec_n = (size_t)nz * ny * nxh;
    const size_t span_n = (size_t)(b_hi - b_lo) * vox;
    if (!check_finite_f32(c_in + (size_t)b_lo * vox, span_n)) {
        return BM_ERR_NONFINITE;
    }
    float *fp = (float *)malloc(vox * sizeof(float));
    mat_c2 *c_hat = (mat_c2 *)malloc(spec_n * sizeof(mat_c2));
    mat_c2 *g_hat = (mat_c2 *)malloc(spec_n * sizeof(mat_c2));
    if (fp == NULL || c_hat == NULL || g_hat == NULL) {
        free(fp);
        free(c_hat);
        free(g_hat);
        return BM_ERR_MEMORY;
    }
    const float dkx = (float)MAT_TWO_PI / ((float)nx * desc->dx);
    const float dky = (float)MAT_TWO_PI / ((float)ny * desc->dy);
    const float dkz =
        nz > 1u ? ((float)MAT_TWO_PI / ((float)nz * desc->dz)) : 0.0f;
    const float dtm = desc->dt * desc->mobility;
    const int is_sym = (desc->potential == BM_MAT_CH_SYM_11);
    const uint32_t ch_fp = pick_chunks(threads, vox);
    const uint32_t ch_sp = pick_chunks(threads, (uint64_t)nz * ny);

    double mean_acc = 0.0, fe_acc = 0.0;
    const double dvol =
        (double)desc->dx * (double)desc->dy * (nz > 1u ? (double)desc->dz : 1.0);

    bm_status st = BM_OK;
    for (uint32_t b = b_lo; b < b_hi && st == BM_OK; b++) {
        const float *src = c_in + (size_t)b * vox;
        float *dst = c_out + (size_t)b * vox;
        st = cpu_fft_r2c_grid(src, c_hat, nz, ny, nx, threads);
        if (st != BM_OK) break;
        for (uint32_t s = 0u; s < desc->n_steps; s++) {
            ch_fprime_ctx fc = {s == 0u ? src : dst, fp, vox, desc->well_w,
                                is_sym, 0};
            bm_pool_run(ch_fprime_worker, &fc, threads, ch_fp);
            st = (bm_status)atomic_load_explicit(&fc.err, memory_order_relaxed);
            if (st != BM_OK) break;
            st = cpu_fft_r2c_grid(fp, g_hat, nz, ny, nx, threads);
            if (st != BM_OK) break;
            ch_spec_ctx sc = {c_hat, g_hat, nz,    ny,         nx,          nxh,
                              dkx,   dky,   dkz,   dtm,        desc->kappa,
                              desc->s_stab};
            bm_pool_run(ch_spec_worker, &sc, threads, ch_sp);
            st = cpu_fft_c2r_grid(g_hat, dst, nz, ny, nx, threads);
            if (st != BM_OK) break;
        }
        if (st == BM_OK && !check_finite_f32(dst, vox)) {
            st = BM_ERR_NONFINITE;
            break;
        }
        if (st == BM_OK && (mean_c_out != NULL || free_e_out != NULL)) {
            double csum = 0.0, fbulk = 0.0;
            const double wq = 0.25 * (double)desc->well_w;
            for (size_t i = 0u; i < vox; i++) {
                double cv = (double)dst[i];
                csum += cv;
                if (is_sym) {
                    double t = cv * cv - 1.0;
                    fbulk += wq * t * t;
                } else {
                    double t = cv * (1.0 - cv);
                    fbulk += wq * t * t;
                }
            }
            double grad_sq = 0.0;
            for (uint32_t z = 0u; z < nz; z++) {
                int ri =
                    nz > 1u ? ((z <= (nz >> 1u)) ? (int)z : (int)z - (int)nz)
                            : 0;
                double kz = (double)dkz * (double)ri;
                for (uint32_t y = 0u; y < ny; y++) {
                    int qi = (y <= (ny >> 1u)) ? (int)y : (int)y - (int)ny;
                    double ky = (double)dky * (double)qi;
                    const mat_c2 *ch =
                        c_hat + ((size_t)z * ny + y) * nxh;
                    for (uint32_t p = 0u; p < nxh; p++) {
                        double kx = (double)dkx * (double)p;
                        double k2 = kx * kx + ky * ky + kz * kz;
                        double wt = (p == 0u || p == (nx >> 1u)) ? 1.0 : 2.0;
                        double mag2 = (double)ch[p].re * (double)ch[p].re +
                                      (double)ch[p].im * (double)ch[p].im;
                        grad_sq += wt * k2 * mag2;
                    }
                }
            }
            mean_acc += csum / (double)vox;
            fe_acc += dvol * (fbulk + 0.5 * (double)desc->kappa *
                                          (grad_sq / (double)vox));
        }
    }
    free(fp);
    free(c_hat);
    free(g_hat);
    if (st != BM_OK) return st;
    if (mean_c_out != NULL) *mean_c_out = mean_acc / (double)(b_hi - b_lo);
    if (free_e_out != NULL) *free_e_out = fe_acc / (double)(b_hi - b_lo);
    return BM_OK;
}

bm_status bm_cpu_mat_cahn_hilliard_f32(const bm_mat_ch_desc *desc,
                                       const float *c_in, float *c_out,
                                       const bm_mat_params *params,
                                       bm_mat_info *info)
{
    bm_status st = bm_mat_ch_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_mat_params_check(params);
    if (st != BM_OK) return st;
    if (c_in == NULL || c_out == NULL) return BM_ERR_ARG;
    const size_t tot = (size_t)desc->batch * desc->nz * desc->ny * desc->nx;
    const size_t bytes = tot * sizeof(float);
    if (ptr_overlap(c_in, bytes, c_out, bytes)) return BM_ERR_ARG;

    const uint32_t nt = resolve_threads(params, (uint64_t)tot * desc->n_steps);
    double mc = 0.0, fe = 0.0;
    st = bm_mat_cpu_ch_range(desc, c_in, c_out, 0u, desc->batch, nt,
                             info != NULL ? &mc : NULL,
                             info != NULL ? &fe : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->batch;
        vec_rms_peak(c_out, tot, &info->output_rms, &info->output_peak);
        info->mean_conc = mc;
        info->free_energy = fe;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Multi-Order-Parameter Allen-Cahn Grain Growth
// ---------------------------------------------------------------------------

typedef struct ac_step_ctx {
    const float *src;
    float *dst;
    uint32_t nz, ny, nx, P;
    float dt_l, kappa, alpha, beta_m2g, two_gamma;
    float inv_dx2, inv_dy2, inv_dz2;
    _Atomic int err;
} ac_step_ctx;

static void ac_step_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    ac_step_ctx *c = (ac_step_ctx *)arg;
    const uint32_t nz = c->nz, ny = c->ny, nx = c->nx, P = c->P;
    const uint32_t rows = nz * ny;
    const uint32_t r0 = (uint32_t)(((uint64_t)rows * idx) / chunks);
    const uint32_t r1 = (uint32_t)(((uint64_t)rows * (idx + 1u)) / chunks);
    if (r0 >= r1) return;
    float *s2_row = (float *)malloc((size_t)nx * sizeof(float));
    if (s2_row == NULL) {
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }
    const size_t plane_sz = (size_t)nz * ny * nx;
    const size_t slice_sz = (size_t)ny * nx;
    const float32x4_t v_dtl = vdupq_n_f32(c->dt_l);
    const float32x4_t v_kap = vdupq_n_f32(c->kappa);
    const float32x4_t v_nalpha = vdupq_n_f32(-c->alpha);
    const float32x4_t v_bm2g = vdupq_n_f32(c->beta_m2g);
    const float32x4_t v_2g = vdupq_n_f32(c->two_gamma);
    const float32x4_t v_idx2 = vdupq_n_f32(c->inv_dx2);
    const float32x4_t v_idy2 = vdupq_n_f32(c->inv_dy2);
    const float32x4_t v_idz2 = vdupq_n_f32(c->inv_dz2);
    const float32x4_t v_neg2 = vdupq_n_f32(-2.0f);
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    int bad = 0;

    for (uint32_t r = r0; r < r1; r++) {
        const uint32_t z = r / ny, y = r % ny;
        const uint32_t ym = (y == 0u) ? (ny - 1u) : (y - 1u);
        const uint32_t yp = (y + 1u == ny) ? 0u : (y + 1u);
        const uint32_t zm = (z == 0u) ? (nz - 1u) : (z - 1u);
        const uint32_t zp = (z + 1u == nz) ? 0u : (z + 1u);
        const size_t cur_off = (size_t)z * slice_sz + (size_t)y * nx;
        const size_t ym_off = (size_t)z * slice_sz + (size_t)ym * nx;
        const size_t yp_off = (size_t)z * slice_sz + (size_t)yp * nx;
        const size_t zm_off = (size_t)zm * slice_sz + (size_t)y * nx;
        const size_t zp_off = (size_t)zp * slice_sz + (size_t)y * nx;

        memset(s2_row, 0, (size_t)nx * sizeof(float));
        for (uint32_t p = 0u; p < P; p++) {
            const float *ep = c->src + (size_t)p * plane_sz + cur_off;
            uint32_t x = 0u;
            for (; x + 4u <= nx; x += 4u) {
                float32x4_t ve = vld1q_f32(ep + x);
                float32x4_t vs = vld1q_f32(s2_row + x);
                vst1q_f32(s2_row + x, vfmaq_f32(vs, ve, ve));
            }
            for (; x < nx; x++) s2_row[x] = fmaf(ep[x], ep[x], s2_row[x]);
        }

        for (uint32_t p = 0u; p < P; p++) {
            const float *base = c->src + (size_t)p * plane_sz;
            const float *ec = base + cur_off;
            const float *eym = base + ym_off;
            const float *eyp = base + yp_off;
            const float *ezm = base + zm_off;
            const float *ezp = base + zp_off;
            float *out = c->dst + (size_t)p * plane_sz + cur_off;

            // x == 0
            {
                float e0 = ec[0];
                float lap = (ec[nx - 1u] - 2.0f * e0 + ec[1]) * c->inv_dx2 +
                            (eym[0] - 2.0f * e0 + eyp[0]) * c->inv_dy2;
                if (nz > 1u) lap += (ezm[0] - 2.0f * e0 + ezp[0]) * c->inv_dz2;
                float react =
                    e0 * (fmaf(c->beta_m2g, e0 * e0,
                               fmaf(c->two_gamma, s2_row[0], -c->alpha)));
                float nv = fmaf(-c->dt_l, fmaf(-c->kappa, lap, react), e0);
                if (!isfinite(nv)) bad = 1;
                out[0] = nv;
            }
            uint32_t x = 1u;
            for (; x + 4u <= nx - 1u; x += 4u) {
                float32x4_t ve = vld1q_f32(ec + x);
                float32x4_t vl = vld1q_f32(ec + x - 1u);
                float32x4_t vr = vld1q_f32(ec + x + 1u);
                float32x4_t vu = vld1q_f32(eym + x);
                float32x4_t vd = vld1q_f32(eyp + x);
                float32x4_t lx = vfmaq_f32(vaddq_f32(vl, vr), v_neg2, ve);
                float32x4_t ly = vfmaq_f32(vaddq_f32(vu, vd), v_neg2, ve);
                float32x4_t lap = vfmaq_f32(vmulq_f32(lx, v_idx2), ly, v_idy2);
                if (nz > 1u) {
                    float32x4_t vzm = vld1q_f32(ezm + x);
                    float32x4_t vzp = vld1q_f32(ezp + x);
                    float32x4_t lz = vfmaq_f32(vaddq_f32(vzm, vzp), v_neg2, ve);
                    lap = vfmaq_f32(lap, lz, v_idz2);
                }
                float32x4_t vs2 = vld1q_f32(s2_row + x);
                float32x4_t coef = vfmaq_f32(
                    vfmaq_f32(v_nalpha, v_2g, vs2), v_bm2g, vmulq_f32(ve, ve));
                float32x4_t rhs = vfmsq_f32(vmulq_f32(ve, coef), v_kap, lap);
                float32x4_t nv = vfmsq_f32(ve, v_dtl, rhs);
                uint32x4_t u = vreinterpretq_u32_f32(nv);
                if (vmaxvq_u32(vceqq_u32(vandq_u32(u, exp_m), exp_m)) != 0u) {
                    bad = 1;
                }
                vst1q_f32(out + x, nv);
            }
            for (; x < nx; x++) {
                const uint32_t xm = x - 1u;
                const uint32_t xp = (x + 1u == nx) ? 0u : (x + 1u);
                float e0 = ec[x];
                float lap = (ec[xm] - 2.0f * e0 + ec[xp]) * c->inv_dx2 +
                            (eym[x] - 2.0f * e0 + eyp[x]) * c->inv_dy2;
                if (nz > 1u) lap += (ezm[x] - 2.0f * e0 + ezp[x]) * c->inv_dz2;
                float react =
                    e0 * (fmaf(c->beta_m2g, e0 * e0,
                               fmaf(c->two_gamma, s2_row[x], -c->alpha)));
                float nv = fmaf(-c->dt_l, fmaf(-c->kappa, lap, react), e0);
                if (!isfinite(nv)) bad = 1;
                out[x] = nv;
            }
        }
    }
    free(s2_row);
    if (bad) atomic_record_err(&c->err, BM_ERR_NONFINITE);
}

bm_status bm_cpu_mat_allen_cahn_f32(const bm_mat_ac_desc *desc,
                                    const float *eta_in, float *eta_out,
                                    const bm_mat_params *params,
                                    bm_mat_info *info)
{
    bm_status st = bm_mat_ac_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_mat_params_check(params);
    if (st != BM_OK) return st;
    if (eta_in == NULL || eta_out == NULL) return BM_ERR_ARG;
    const size_t vox = (size_t)desc->nz * desc->ny * desc->nx;
    const size_t tot = (size_t)desc->n_orders * vox;
    const size_t bytes = tot * sizeof(float);
    if (ptr_overlap(eta_in, bytes, eta_out, bytes)) return BM_ERR_ARG;
    if (!check_finite_f32(eta_in, tot)) return BM_ERR_NONFINITE;

    float *tmp = NULL;
    if (desc->n_steps > 1u) {
        tmp = (float *)malloc(bytes);
        if (tmp == NULL) return BM_ERR_MEMORY;
    }
    const uint32_t nt = resolve_threads(params, (uint64_t)tot * desc->n_steps);
    const uint32_t ch = pick_chunks(nt, (uint64_t)desc->nz * desc->ny);
    const float inv_dx2 = 1.0f / (desc->dx * desc->dx);
    const float inv_dy2 = 1.0f / (desc->dy * desc->dy);
    const float inv_dz2 =
        desc->nz > 1u ? (1.0f / (desc->dz * desc->dz)) : 0.0f;

    // Choose initial target so the final step lands directly in eta_out.
    for (uint32_t s = 0u; s < desc->n_steps; s++) {
        const uint32_t rem = desc->n_steps - s;
        const float *src =
            (s == 0u) ? eta_in : ((rem & 1u) ? tmp : eta_out);
        float *dst = (rem & 1u) ? eta_out : tmp;
        ac_step_ctx sc = {src,
                          dst,
                          desc->nz,
                          desc->ny,
                          desc->nx,
                          desc->n_orders,
                          desc->dt * desc->mobility,
                          desc->kappa,
                          desc->alpha,
                          desc->beta - 2.0f * desc->gamma,
                          2.0f * desc->gamma,
                          inv_dx2,
                          inv_dy2,
                          inv_dz2,
                          0};
        bm_pool_run(ac_step_worker, &sc, nt, ch);
        st = (bm_status)atomic_load_explicit(&sc.err, memory_order_relaxed);
        if (st != BM_OK) break;
    }
    free(tmp);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint64_t)desc->nz * desc->ny * desc->nx;
        vec_rms_peak(eta_out, tot, &info->output_rms, &info->output_peak);
        double sum_e = 0.0;
        uint64_t pos_cnt = 0ull;
        for (size_t i = 0u; i < tot; i++) sum_e += (double)eta_out[i];
        for (size_t i = 0u; i < vox; i++) {
            if (eta_out[i] > 0.0f) pos_cnt++;
        }
        info->mean_order = sum_e / (double)tot;
        info->grain_area_frac = (double)pos_cnt / (double)vox;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Periodic FFT Lippmann-Schwinger Elastic Homogenization
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_mat_validate_homog(const bm_mat_homog_desc *desc,
                                       const float *lam, const float *mu,
                                       float *lam0_out, float *mu0_out)
{
    const size_t vox = (size_t)desc->nz * desc->ny * desc->nx;
    const int is_3d = (desc->nz > 1u);
    int has_nf = 0, has_rng = 0;
    float lmin = FLT_MAX, lmax = -FLT_MAX;
    float mmin = FLT_MAX, mmax = -FLT_MAX;
    for (size_t i = 0u; i < vox; i++) {
        float lv = lam[i], mv = mu[i];
        if (!isfinite(lv) || !isfinite(mv)) {
            has_nf = 1;
            continue;
        }
        float k_mod = is_3d ? (lv + (2.0f / 3.0f) * mv) : (lv + mv);
        if (!(mv > 0.0f) || !(k_mod > 0.0f) || !isfinite(lv + 2.0f * mv)) {
            has_rng = 1;
            continue;
        }
        if (lv < lmin) lmin = lv;
        if (lv > lmax) lmax = lv;
        if (mv < mmin) mmin = mv;
        if (mv > mmax) mmax = mv;
    }
    if (has_nf) return BM_ERR_NONFINITE;
    if (has_rng) return BM_ERR_RANGE;
    if (desc->lambda0 == 0.0f && desc->mu0 == 0.0f) {
        *lam0_out = 0.5f * lmin + 0.5f * lmax;
        *mu0_out = 0.5f * mmin + 0.5f * mmax;
    } else {
        *lam0_out = desc->lambda0;
        *mu0_out = desc->mu0;
    }
    if (!isfinite(*lam0_out) || !isfinite(*mu0_out) || !(*mu0_out > 0.0f) ||
        !isfinite(*lam0_out + 2.0f * (*mu0_out)) ||
        !(*lam0_out + 2.0f * (*mu0_out) > 0.0f)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static inline void hooke_apply_vox(float lv, float mv, const float *e, float *s,
                                   int is_3d)
{
    const float two_m = 2.0f * mv;
    if (!is_3d) {
        const float ltr = lv * (e[0] + e[1]);
        s[0] = fmaf(two_m, e[0], ltr);
        s[1] = fmaf(two_m, e[1], ltr);
        s[2] = two_m * e[2];
    } else {
        const float ltr = lv * (e[0] + e[1] + e[2]);
        s[0] = fmaf(two_m, e[0], ltr);
        s[1] = fmaf(two_m, e[1], ltr);
        s[2] = fmaf(two_m, e[2], ltr);
        s[3] = two_m * e[3];
        s[4] = two_m * e[4];
        s[5] = two_m * e[5];
    }
}

typedef struct hom_gamma_ctx {
    mat_c2 *tau[6];
    uint32_t nz, ny, nx, nxh;
    float dkx, dky, dkz;
    float mu0, alpha0; // alpha0 = (lam0 + mu0) / (mu0 * (lam0 + 2*mu0))
    float macro_e[6];
    int is_3d;
    int set_dc_macro; // 1 for BASIC, 0 for CG (zero-mean z = -Gamma0 * s)
} hom_gamma_ctx;

static void hom_gamma_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    hom_gamma_ctx *c = (hom_gamma_ctx *)arg;
    const uint32_t ny = c->ny, nz = c->nz, nx = c->nx, nxh = c->nxh;
    const uint32_t rows = nz * ny;
    const uint32_t r0 = (uint32_t)(((uint64_t)rows * idx) / chunks);
    const uint32_t r1 = (uint32_t)(((uint64_t)rows * (idx + 1u)) / chunks);
    const float inv_mu0 = 1.0f / c->mu0;
    const float half_inv_mu0 = 0.5f * inv_mu0;
    const float a0 = c->alpha0;
    const float ntot = (float)nz * (float)ny * (float)nx;

    for (uint32_t r = r0; r < r1; r++) {
        const uint32_t z = r / ny, y = r % ny;
        const float ky = (y == (ny >> 1u))
                             ? 0.0f
                             : (c->dky * (float)((y < (ny >> 1u))
                                                     ? (int)y
                                                     : ((int)y - (int)ny)));
        const float kz =
            (nz == 1u || z == (nz >> 1u))
                ? 0.0f
                : (c->dkz * (float)((z < (nz >> 1u)) ? (int)z
                                                     : ((int)z - (int)nz)));
        const size_t row_off = (size_t)r * nxh;
        for (uint32_t p = 0u; p < nxh; p++) {
            const float kx =
                (p == (nx >> 1u)) ? 0.0f : (c->dkx * (float)p);
            const size_t o = row_off + p;
            if (p == 0u && y == 0u && z == 0u) {
                const uint32_t nc = c->is_3d ? 6u : 3u;
                for (uint32_t k = 0u; k < nc; k++) {
                    c->tau[k][o] =
                        c->set_dc_macro
                            ? (mat_c2){ntot * c->macro_e[k], 0.0f}
                            : (mat_c2){0.0f, 0.0f};
                }
                continue;
            }
            const float k2 = kx * kx + ky * ky + kz * kz;
            if (k2 == 0.0f) {
                const uint32_t nc = c->is_3d ? 6u : 3u;
                for (uint32_t k = 0u; k < nc; k++)
                    c->tau[k][o] = (mat_c2){0.0f, 0.0f};
                continue;
            }
            const float inv_k = 1.0f / sqrtf(k2);
            const float nx_u = kx * inv_k, ny_u = ky * inv_k, nz_u = kz * inv_k;
            if (!c->is_3d) {
                mat_c2 txx = c->tau[0][o], tyy = c->tau[1][o],
                       txy = c->tau[2][o];
                for (int ri_part = 0; ri_part < 2; ri_part++) {
                    float axx = ri_part == 0 ? txx.re : txx.im;
                    float ayy = ri_part == 0 ? tyy.re : tyy.im;
                    float axy = ri_part == 0 ? txy.re : txy.im;
                    float tx = fmaf(axx, nx_u, axy * ny_u);
                    float ty = fmaf(axy, nx_u, ayy * ny_u);
                    float s = fmaf(nx_u, tx, ny_u * ty);
                    float exx = -(inv_mu0 * nx_u * tx - a0 * s * nx_u * nx_u);
                    float eyy = -(inv_mu0 * ny_u * ty - a0 * s * ny_u * ny_u);
                    float exy = -(half_inv_mu0 * (nx_u * ty + ny_u * tx) -
                                  a0 * s * nx_u * ny_u);
                    if (ri_part == 0) {
                        txx.re = exx;
                        tyy.re = eyy;
                        txy.re = exy;
                    } else {
                        txx.im = exx;
                        tyy.im = eyy;
                        txy.im = exy;
                    }
                }
                c->tau[0][o] = txx;
                c->tau[1][o] = tyy;
                c->tau[2][o] = txy;
            } else {
                mat_c2 tv[6];
                for (int k = 0; k < 6; k++) tv[k] = c->tau[k][o];
                for (int rp = 0; rp < 2; rp++) {
                    float a00 = rp ? tv[0].im : tv[0].re;
                    float a11 = rp ? tv[1].im : tv[1].re;
                    float a22 = rp ? tv[2].im : tv[2].re;
                    float a12 = rp ? tv[3].im : tv[3].re;
                    float a02 = rp ? tv[4].im : tv[4].re;
                    float a01 = rp ? tv[5].im : tv[5].re;
                    float t0 = a00 * nx_u + a01 * ny_u + a02 * nz_u;
                    float t1 = a01 * nx_u + a11 * ny_u + a12 * nz_u;
                    float t2 = a02 * nx_u + a12 * ny_u + a22 * nz_u;
                    float s = nx_u * t0 + ny_u * t1 + nz_u * t2;
                    float e0 = -(inv_mu0 * nx_u * t0 - a0 * s * nx_u * nx_u);
                    float e1 = -(inv_mu0 * ny_u * t1 - a0 * s * ny_u * ny_u);
                    float e2 = -(inv_mu0 * nz_u * t2 - a0 * s * nz_u * nz_u);
                    float e3 = -(half_inv_mu0 * (ny_u * t2 + nz_u * t1) -
                                 a0 * s * ny_u * nz_u);
                    float e4 = -(half_inv_mu0 * (nx_u * t2 + nz_u * t0) -
                                 a0 * s * nx_u * nz_u);
                    float e5 = -(half_inv_mu0 * (nx_u * t1 + ny_u * t0) -
                                 a0 * s * nx_u * ny_u);
                    if (rp == 0) {
                        tv[0].re = e0; tv[1].re = e1; tv[2].re = e2;
                        tv[3].re = e3; tv[4].re = e4; tv[5].re = e5;
                    } else {
                        tv[0].im = e0; tv[1].im = e1; tv[2].im = e2;
                        tv[3].im = e3; tv[4].im = e4; tv[5].im = e5;
                    }
                }
                for (int k = 0; k < 6; k++) c->tau[k][o] = tv[k];
            }
        }
    }
}

static bm_status homog_apply_neg_gamma(const float *in_field, float *out_field,
                                       mat_c2 *c_work, uint32_t nz, uint32_t ny,
                                       uint32_t nx, float dkx, float dky,
                                       float dkz, float lam0, float mu0,
                                       const float macro_e[6], int is_3d,
                                       int set_dc_macro, uint32_t threads)
{
    const uint32_t nc = is_3d ? 6u : 3u;
    const uint32_t nxh = (nx >> 1u) + 1u;
    const size_t vox = (size_t)nz * ny * nx;
    const size_t spec_n = (size_t)nz * ny * nxh;
    for (uint32_t k = 0u; k < nc; k++) {
        bm_status st = cpu_fft_r2c_grid(in_field + (size_t)k * vox,
                                        c_work + (size_t)k * spec_n, nz, ny, nx,
                                        threads);
        if (st != BM_OK) return st;
    }
    hom_gamma_ctx gc;
    memset(&gc, 0, sizeof gc);
    for (uint32_t k = 0u; k < nc; k++) gc.tau[k] = c_work + (size_t)k * spec_n;
    gc.nz = nz; gc.ny = ny; gc.nx = nx; gc.nxh = nxh;
    gc.dkx = dkx; gc.dky = dky; gc.dkz = dkz;
    gc.mu0 = mu0;
    gc.alpha0 = (float)(((double)lam0 + (double)mu0) /
                        ((double)mu0 * ((double)lam0 + 2.0 * (double)mu0)));
    if (!isfinite(1.0f / mu0) || !isfinite(gc.alpha0)) {
        return BM_ERR_NONFINITE;
    }
    memcpy(gc.macro_e, macro_e, sizeof gc.macro_e);
    gc.is_3d = is_3d;
    gc.set_dc_macro = set_dc_macro;
    bm_pool_run(hom_gamma_worker, &gc, threads,
                pick_chunks(threads, (uint64_t)nz * ny));
    for (uint32_t k = 0u; k < nc; k++) {
        bm_status st = cpu_fft_c2r_grid(c_work + (size_t)k * spec_n,
                                        out_field + (size_t)k * vox, nz, ny, nx,
                                        threads);
        if (st != BM_OK) return st;
    }
    return BM_OK;
}

static double homog_frob_dot(const float *a, const float *b, size_t vox,
                             int is_3d)
{
    double sum = 0.0;
    if (!is_3d) {
        const float *a0 = a, *a1 = a + vox, *a2 = a + 2u * vox;
        const float *b0 = b, *b1 = b + vox, *b2 = b + 2u * vox;
        for (size_t i = 0u; i < vox; i++) {
            sum += (double)a0[i] * (double)b0[i] +
                   (double)a1[i] * (double)b1[i] +
                   2.0 * (double)a2[i] * (double)b2[i];
        }
    } else {
        for (int k = 0; k < 6; k++) {
            const double w = (k < 3) ? 1.0 : 2.0;
            const float *ak = a + (size_t)k * vox;
            const float *bk = b + (size_t)k * vox;
            double sub = 0.0;
            for (size_t i = 0u; i < vox; i++) sub += (double)ak[i] * (double)bk[i];
            sum += w * sub;
        }
    }
    return sum;
}

bm_status bm_cpu_mat_fft_homog_f32(const bm_mat_homog_desc *desc,
                                   const float *lambda_in, const float *mu_in,
                                   float *eps_out, float *sig_out,
                                   float *macro_sig_out,
                                   const bm_mat_params *params,
                                   bm_mat_info *info)
{
    bm_status st = bm_mat_homog_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_mat_params_check(params);
    if (st != BM_OK) return st;
    if (lambda_in == NULL || mu_in == NULL || eps_out == NULL ||
        macro_sig_out == NULL) {
        return BM_ERR_ARG;
    }
    const int is_3d = (desc->nz > 1u);
    const uint32_t nc = is_3d ? 6u : 3u;
    const size_t vox = (size_t)desc->nz * desc->ny * desc->nx;
    const size_t field_b = (size_t)nc * vox * sizeof(float);
    const size_t vox_b = vox * sizeof(float);
    ptr_span outs[3] = {{eps_out, field_b},
                        {sig_out, sig_out != NULL ? field_b : 0u},
                        {macro_sig_out, 6u * sizeof(float)}};
    ptr_span ins[2] = {{lambda_in, vox_b}, {mu_in, vox_b}};
    if (check_ptr_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    float lam0 = 0.0f, mu0 = 0.0f;
    st = bm_mat_validate_homog(desc, lambda_in, mu_in, &lam0, &mu0);
    if (st != BM_OK) return st;

    const uint32_t nz = desc->nz, ny = desc->ny, nx = desc->nx;
    const uint32_t nxh = (nx >> 1u) + 1u;
    const size_t spec_n = (size_t)nz * ny * nxh;
    const uint32_t nt = resolve_threads(params, (uint64_t)vox * nc * desc->n_iters);
    const float dkx = (float)MAT_TWO_PI / ((float)nx * desc->dx);
    const float dky = (float)MAT_TWO_PI / ((float)ny * desc->dy);
    const float dkz =
        is_3d ? ((float)MAT_TWO_PI / ((float)nz * desc->dz)) : 0.0f;

    mat_c2 *c_work = (mat_c2 *)malloc((size_t)nc * spec_n * sizeof(mat_c2));
    float *s_buf = (float *)malloc(field_b);
    float *z_buf = NULL, *p_buf = NULL, *q_buf = NULL;
    if (desc->solver == BM_MAT_HOMOG_CG) {
        z_buf = (float *)malloc(field_b);
        p_buf = (float *)malloc(field_b);
        q_buf = (float *)malloc(field_b);
    }
    if (c_work == NULL || s_buf == NULL ||
        (desc->solver == BM_MAT_HOMOG_CG &&
         (z_buf == NULL || p_buf == NULL || q_buf == NULL))) {
        free(c_work); free(s_buf); free(z_buf); free(p_buf); free(q_buf);
        return BM_ERR_MEMORY;
    }

    // Initialize eps_out = macro_strain everywhere.
    for (uint32_t k = 0u; k < nc; k++) {
        float *ek = eps_out + (size_t)k * vox;
        const float ev = desc->macro_strain[k];
        for (size_t i = 0u; i < vox; i++) ek[i] = ev;
    }

    if (desc->solver == BM_MAT_HOMOG_BASIC) {
        for (uint32_t it = 0u; it < desc->n_iters && st == BM_OK; it++) {
            for (size_t i = 0u; i < vox; i++) {
                float ev[6], tv[6];
                for (uint32_t k = 0u; k < nc; k++)
                    ev[k] = eps_out[(size_t)k * vox + i];
                hooke_apply_vox(lambda_in[i] - lam0, mu_in[i] - mu0, ev, tv,
                                is_3d);
                for (uint32_t k = 0u; k < nc; k++)
                    s_buf[(size_t)k * vox + i] = tv[k];
            }
            st = homog_apply_neg_gamma(s_buf, eps_out, c_work, nz, ny, nx, dkx,
                                       dky, dkz, lam0, mu0, desc->macro_strain,
                                       is_3d, 1, nt);
        }
    } else {
        // Preconditioned CG-FFT: s = C : eps, z = -Gamma0 * s, p = z
        for (size_t i = 0u; i < vox; i++) {
            float ev[6], sv[6];
            for (uint32_t k = 0u; k < nc; k++)
                ev[k] = eps_out[(size_t)k * vox + i];
            hooke_apply_vox(lambda_in[i], mu_in[i], ev, sv, is_3d);
            for (uint32_t k = 0u; k < nc; k++) s_buf[(size_t)k * vox + i] = sv[k];
        }
        st = homog_apply_neg_gamma(s_buf, z_buf, c_work, nz, ny, nx, dkx, dky,
                                   dkz, lam0, mu0, desc->macro_strain, is_3d, 0,
                                   nt);
        if (st == BM_OK) {
            memcpy(p_buf, z_buf, field_b);
            double rho = -homog_frob_dot(s_buf, z_buf, vox, is_3d);
            for (uint32_t it = 0u; it < desc->n_iters && st == BM_OK; it++) {
                if (!(rho > 1e-30)) break;
                for (size_t i = 0u; i < vox; i++) {
                    float pv[6], qv[6];
                    for (uint32_t k = 0u; k < nc; k++)
                        pv[k] = p_buf[(size_t)k * vox + i];
                    hooke_apply_vox(lambda_in[i], mu_in[i], pv, qv, is_3d);
                    for (uint32_t k = 0u; k < nc; k++)
                        q_buf[(size_t)k * vox + i] = qv[k];
                }
                double delta = homog_frob_dot(p_buf, q_buf, vox, is_3d);
                if (!(delta > 1e-30)) break;
                const float alpha = (float)(rho / delta);
                const size_t tot_f = (size_t)nc * vox;
                for (size_t i = 0u; i < tot_f; i++) {
                    eps_out[i] = fmaf(alpha, p_buf[i], eps_out[i]);
                    s_buf[i] = fmaf(alpha, q_buf[i], s_buf[i]);
                }
                st = homog_apply_neg_gamma(s_buf, z_buf, c_work, nz, ny, nx,
                                           dkx, dky, dkz, lam0, mu0,
                                           desc->macro_strain, is_3d, 0, nt);
                if (st != BM_OK) break;
                double rho_new = -homog_frob_dot(s_buf, z_buf, vox, is_3d);
                if (!(rho_new > 1e-30)) break;
                const float beta = (float)(rho_new / rho);
                for (size_t i = 0u; i < tot_f; i++) {
                    p_buf[i] = fmaf(beta, p_buf[i], z_buf[i]);
                }
                rho = rho_new;
            }
        }
    }

    if (st == BM_OK) {
        double msum[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (size_t i = 0u; i < vox; i++) {
            float ev[6], sv[6];
            for (uint32_t k = 0u; k < nc; k++)
                ev[k] = eps_out[(size_t)k * vox + i];
            hooke_apply_vox(lambda_in[i], mu_in[i], ev, sv, is_3d);
            for (uint32_t k = 0u; k < nc; k++) {
                s_buf[(size_t)k * vox + i] = sv[k];
                if (sig_out != NULL) sig_out[(size_t)k * vox + i] = sv[k];
                msum[k] += (double)sv[k];
            }
        }
        for (int k = 0; k < 6; k++) {
            macro_sig_out[k] =
                (k < (int)nc) ? (float)(msum[k] / (double)vox) : 0.0f;
        }
        if (!check_finite_f32(eps_out, (size_t)nc * vox) ||
            !check_finite_f32(s_buf, (size_t)nc * vox) ||
            !check_finite_f32(macro_sig_out, 6u)) {
            st = BM_ERR_NONFINITE;
        }
    }

    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = vox;
        vec_rms_peak(eps_out, (size_t)nc * vox, &info->output_rms,
                     &info->output_peak);
        for (int k = 0; k < 6; k++) info->macro_stress[k] = macro_sig_out[k];
        // Compute exact Fourier equilibrium residual ||k . sigma_hat|| / ||k|| ||sigma_hat||
        for (uint32_t k = 0u; k < nc && st == BM_OK; k++) {
            st = cpu_fft_r2c_grid(s_buf + (size_t)k * vox,
                                  c_work + (size_t)k * spec_n, nz, ny, nx, nt);
        }
        if (st == BM_OK) {
            double num = 0.0, den = 0.0;
            for (uint32_t z = 0u; z < nz; z++) {
                float kz =
                    (nz == 1u || z == (nz >> 1u))
                        ? 0.0f
                        : dkz * (float)((z < (nz >> 1u)) ? (int)z
                                                         : (int)z - (int)nz);
                for (uint32_t y = 0u; y < ny; y++) {
                    float ky =
                        (y == (ny >> 1u))
                            ? 0.0f
                            : dky * (float)((y < (ny >> 1u))
                                                ? (int)y
                                                : (int)y - (int)ny);
                    const size_t ro = ((size_t)z * ny + y) * nxh;
                    for (uint32_t p = 0u; p < nxh; p++) {
                        float kx = (p == (nx >> 1u)) ? 0.0f : dkx * (float)p;
                        double k2 = (double)kx * kx + (double)ky * ky +
                                    (double)kz * kz;
                        double wt = (p == 0u || p == (nx >> 1u)) ? 1.0 : 2.0;
                        const size_t o = ro + p;
                        if (!is_3d) {
                            mat_c2 s0 = c_work[o], s1 = c_work[spec_n + o],
                                   s2 = c_work[2u * spec_n + o];
                            double s_n2 =
                                (double)s0.re * s0.re + (double)s0.im * s0.im +
                                (double)s1.re * s1.re + (double)s1.im * s1.im +
                                2.0 * ((double)s2.re * s2.re +
                                       (double)s2.im * s2.im);
                            den += wt * s_n2;
                            if (k2 > 0.0) {
                                double inv_k = 1.0 / sqrt(k2);
                                double ux = kx * inv_k, uy = ky * inv_k;
                                double dxr = ux * s0.re + uy * s2.re;
                                double dxi = ux * s0.im + uy * s2.im;
                                double dyr = ux * s2.re + uy * s1.re;
                                double dyi = ux * s2.im + uy * s1.im;
                                num += wt * (dxr * dxr + dxi * dxi + dyr * dyr +
                                             dyi * dyi);
                            }
                        } else {
                            mat_c2 sv[6];
                            for (int k = 0; k < 6; k++)
                                sv[k] = c_work[(size_t)k * spec_n + o];
                            double s_n2 = 0.0;
                            for (int k = 0; k < 6; k++) {
                                double w = k < 3 ? 1.0 : 2.0;
                                s_n2 += w * ((double)sv[k].re * sv[k].re +
                                             (double)sv[k].im * sv[k].im);
                            }
                            den += wt * s_n2;
                            if (k2 > 0.0) {
                                double inv_k = 1.0 / sqrt(k2);
                                double ux = kx * inv_k, uy = ky * inv_k,
                                       uz = kz * inv_k;
                                double d0r = ux * sv[0].re + uy * sv[5].re +
                                             uz * sv[4].re;
                                double d0i = ux * sv[0].im + uy * sv[5].im +
                                             uz * sv[4].im;
                                double d1r = ux * sv[5].re + uy * sv[1].re +
                                             uz * sv[3].re;
                                double d1i = ux * sv[5].im + uy * sv[1].im +
                                             uz * sv[3].im;
                                double d2r = ux * sv[4].re + uy * sv[3].re +
                                             uz * sv[2].re;
                                double d2i = ux * sv[4].im + uy * sv[3].im +
                                             uz * sv[2].im;
                                num += wt * (d0r * d0r + d0i * d0i + d1r * d1r +
                                             d1i * d1i + d2r * d2r + d2i * d2i);
                            }
                        }
                    }
                }
            }
            info->eq_residual = den > 0.0 ? sqrt(num / den) : 0.0;
        }
    }

    free(c_work);
    free(s_buf);
    free(z_buf);
    free(p_buf);
    free(q_buf);
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched Rate-Dependent Crystal Plasticity (FCC / BCC)
// ---------------------------------------------------------------------------

typedef struct cp_slip_table {
    float p[12][6]; // sym(s x m): (00, 11, 22, 12, 02, 01)
    float q[12][3]; // skew(s x m) axial: (w21, w02, w10)
} cp_slip_table;

static void build_slip_table(bm_mat_cp_lattice lat, cp_slip_table *out)
{
    static const float fcc_m[12][3] = {
        {1, 1, 1},   {1, 1, 1},   {1, 1, 1},   {-1, 1, 1},
        {-1, 1, 1},  {-1, 1, 1},  {1, -1, 1},  {1, -1, 1},
        {1, -1, 1},  {1, 1, -1},  {1, 1, -1},  {1, 1, -1},
    };
    static const float fcc_s[12][3] = {
        {0, 1, -1},  {-1, 0, 1},  {1, -1, 0},  {0, 1, -1},
        {1, 0, 1},   {-1, -1, 0}, {0, 1, 1},   {-1, 0, 1},
        {1, 1, 0},   {0, 1, 1},   {1, 0, 1},   {1, -1, 0},
    };
    static const float bcc_m[12][3] = {
        {0, 1, 1},  {0, 1, 1},  {0, 1, -1}, {0, 1, -1},
        {1, 0, 1},  {1, 0, 1},  {1, 0, -1}, {1, 0, -1},
        {1, 1, 0},  {1, 1, 0},  {1, -1, 0}, {1, -1, 0},
    };
    static const float bcc_s[12][3] = {
        {1, -1, 1}, {-1, -1, 1}, {1, 1, 1},  {-1, 1, 1},
        {-1, 1, 1}, {-1, -1, 1}, {1, 1, 1},  {1, -1, 1},
        {-1, 1, 1}, {-1, 1, -1}, {1, 1, 1},  {1, 1, -1},
    };
    const float inv_s6 = (float)(1.0 / sqrt(6.0));
    const float (*m_tab)[3] = (lat == BM_MAT_CP_FCC) ? fcc_m : bcc_m;
    const float (*s_tab)[3] = (lat == BM_MAT_CP_FCC) ? fcc_s : bcc_s;
    for (int a = 0; a < 12; a++) {
        const float s0 = s_tab[a][0], s1 = s_tab[a][1], s2 = s_tab[a][2];
        const float m0 = m_tab[a][0], m1 = m_tab[a][1], m2 = m_tab[a][2];
        out->p[a][0] = s0 * m0 * inv_s6;
        out->p[a][1] = s1 * m1 * inv_s6;
        out->p[a][2] = s2 * m2 * inv_s6;
        out->p[a][3] = 0.5f * (s1 * m2 + s2 * m1) * inv_s6;
        out->p[a][4] = 0.5f * (s0 * m2 + s2 * m0) * inv_s6;
        out->p[a][5] = 0.5f * (s0 * m1 + s1 * m0) * inv_s6;
        out->q[a][0] = 0.5f * (s2 * m1 - s1 * m2) * inv_s6; // W_21
        out->q[a][1] = 0.5f * (s0 * m2 - s2 * m0) * inv_s6; // W_02
        out->q[a][2] = 0.5f * (s1 * m0 - s0 * m1) * inv_s6; // W_10
    }
}

typedef struct cp_val_ctx {
    const bm_mat_cp_desc *desc;
    const float *r_in, *g_in, *stress_in, *vel_grad;
    uint32_t b_lo, b_hi;
    _Atomic int err;
} cp_val_ctx;

static void cp_val_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    cp_val_ctx *c = (cp_val_ctx *)arg;
    const uint32_t span = c->b_hi - c->b_lo;
    const uint32_t b0 = c->b_lo + (uint32_t)(((uint64_t)span * idx) / chunks);
    const uint32_t b1 =
        c->b_lo + (uint32_t)(((uint64_t)span * (idx + 1u)) / chunks);
    const int per_step = (c->desc->flags & BM_MAT_CP_VEL_GRAD_PER_STEP) != 0u;
    const size_t vg_stride = per_step ? (size_t)c->desc->n_steps * 9u : 9u;
    int has_nf = 0, has_rng = 0;
    for (uint32_t b = b0; b < b1; b++) {
        const float *r = c->r_in + (size_t)b * 9u;
        int r_ok = 1;
        for (int k = 0; k < 9; k++) {
            if (!isfinite(r[k])) {
                has_nf = 1;
                r_ok = 0;
            }
        }
        if (r_ok) {
            double err2 = 0.0;
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    double dot = (double)r[0 * 3 + i] * r[0 * 3 + j] +
                                 (double)r[1 * 3 + i] * r[1 * 3 + j] +
                                 (double)r[2 * 3 + i] * r[2 * 3 + j];
                    double d = dot - (i == j ? 1.0 : 0.0);
                    err2 += d * d;
                }
            }
            double det =
                (double)r[0] * ((double)r[4] * r[8] - (double)r[5] * r[7]) -
                (double)r[1] * ((double)r[3] * r[8] - (double)r[5] * r[6]) +
                (double)r[2] * ((double)r[3] * r[7] - (double)r[4] * r[6]);
            if (!isfinite(err2) || !isfinite(det) || err2 > 1e-4 ||
                det < 0.5) {
                has_rng = 1;
            }
        }
        const float *g = c->g_in + (size_t)b * 12u;
        for (int a = 0; a < 12; a++) {
            if (!isfinite(g[a])) {
                has_nf = 1;
            } else if (!(g[a] > 0.0f)) {
                has_rng = 1;
            }
        }
        if (c->stress_in != NULL) {
            const float *si = c->stress_in + (size_t)b * 6u;
            for (int k = 0; k < 6; k++) {
                if (!isfinite(si[k])) has_nf = 1;
            }
        }
        const float *vg = c->vel_grad + (size_t)b * vg_stride;
        if (!check_finite_f32(vg, vg_stride)) has_nf = 1;
    }
    if (has_nf) atomic_record_err(&c->err, BM_ERR_NONFINITE);
    else if (has_rng) atomic_record_err(&c->err, BM_ERR_RANGE);
}

HIDDEN bm_status bm_mat_validate_cp_range(const bm_mat_cp_desc *desc,
                                          const float *r_in, const float *g_in,
                                          const float *stress_in,
                                          const float *vel_grad, uint32_t b_lo,
                                          uint32_t b_hi, uint32_t threads)
{
    if (b_lo >= b_hi) return BM_OK;
    cp_val_ctx vc = {desc, r_in, g_in, stress_in, vel_grad, b_lo, b_hi, 0};
    bm_pool_run(cp_val_worker, &vc, threads,
                pick_chunks(threads, b_hi - b_lo));
    return (bm_status)atomic_load_explicit(&vc.err, memory_order_relaxed);
}

HIDDEN bm_status bm_mat_validate_cp(const bm_mat_cp_desc *desc,
                                    const float *r_in, const float *g_in,
                                    const float *stress_in,
                                    const float *vel_grad, uint32_t threads)
{
    return bm_mat_validate_cp_range(desc, r_in, g_in, stress_in, vel_grad, 0u,
                                    desc->n_grains, threads);
}

typedef struct cp_range_ctx {
    const bm_mat_cp_desc *desc;
    cp_slip_table slip;
    const float *r_in, *g_in, *stress_in, *vel_grad;
    float *r_out, *g_out, *stress_out, *dp_out;
    uint32_t b_lo, b_hi;
    float lam, two_mu, inv_m;
    _Atomic int err;
} cp_range_ctx;

// Vectorized 4-grain crystal plasticity kernel (pure normal-mode ARM64 NEON).
static void cp_solve_4_grains(const cp_range_ctx *c, uint32_t b0, uint32_t cnt)
{
    const bm_mat_cp_desc *d = c->desc;
    const int per_step = (d->flags & BM_MAT_CP_VEL_GRAD_PER_STEP) != 0u;
    const size_t vg_stride = per_step ? (size_t)d->n_steps * 9u : 9u;

    float32x4_t R[9], g[12], s[6], dp[6];
    float rb[9][4], gb[12][4], sb[6][4];
    for (uint32_t k = 0u; k < 4u; k++) {
        const uint32_t b = b0 + (k < cnt ? k : 0u);
        const float *ri = c->r_in + (size_t)b * 9u;
        const float *gi = c->g_in + (size_t)b * 12u;
        for (int i = 0; i < 9; i++) rb[i][k] = ri[i];
        for (int a = 0; a < 12; a++) gb[a][k] = gi[a];
        if (c->stress_in != NULL) {
            const float *si = c->stress_in + (size_t)b * 6u;
            for (int i = 0; i < 6; i++) sb[i][k] = si[i];
        } else {
            for (int i = 0; i < 6; i++) sb[i][k] = 0.0f;
        }
    }
    for (int i = 0; i < 9; i++) R[i] = vld1q_f32(rb[i]);
    for (int a = 0; a < 12; a++) g[a] = vld1q_f32(gb[a]);

    // Rotate initial lab stress s_lab into crystal frame: s_c = R^T s_lab R
    if (c->stress_in != NULL) {
        float32x4_t sl[6];
        for (int i = 0; i < 6; i++) sl[i] = vld1q_f32(sb[i]);
        // M = s_lab * R (3x3)
        float32x4_t M[9];
        for (int j = 0; j < 3; j++) {
            float32x4_t r0 = R[0 * 3 + j], r1 = R[1 * 3 + j], r2 = R[2 * 3 + j];
            M[0 * 3 + j] = vfmaq_f32(vfmaq_f32(vmulq_f32(sl[0], r0), sl[5], r1),
                                     sl[4], r2);
            M[1 * 3 + j] = vfmaq_f32(vfmaq_f32(vmulq_f32(sl[5], r0), sl[1], r1),
                                     sl[3], r2);
            M[2 * 3 + j] = vfmaq_f32(vfmaq_f32(vmulq_f32(sl[4], r0), sl[3], r1),
                                     sl[2], r2);
        }
        // s_c = R^T * M (symmetric)
        s[0] = vfmaq_f32(vfmaq_f32(vmulq_f32(R[0], M[0]), R[3], M[3]), R[6],
                         M[6]);
        s[1] = vfmaq_f32(vfmaq_f32(vmulq_f32(R[1], M[1]), R[4], M[4]), R[7],
                         M[7]);
        s[2] = vfmaq_f32(vfmaq_f32(vmulq_f32(R[2], M[2]), R[5], M[5]), R[8],
                         M[8]);
        s[3] = vfmaq_f32(vfmaq_f32(vmulq_f32(R[1], M[2]), R[4], M[5]), R[7],
                         M[8]);
        s[4] = vfmaq_f32(vfmaq_f32(vmulq_f32(R[0], M[2]), R[3], M[5]), R[6],
                         M[8]);
        s[5] = vfmaq_f32(vfmaq_f32(vmulq_f32(R[0], M[1]), R[3], M[4]), R[6],
                         M[7]);
    } else {
        for (int i = 0; i < 6; i++) s[i] = vdupq_n_f32(0.0f);
    }
    for (int i = 0; i < 6; i++) dp[i] = vdupq_n_f32(0.0f);

    const float32x4_t v_dt = vdupq_n_f32(d->dt);
    const float32x4_t v_lam_dt = vdupq_n_f32(c->lam * d->dt);
    const float32x4_t v_2mu_dt = vdupq_n_f32(c->two_mu * d->dt);
    const float32x4_t v_g0_dt = vdupq_n_f32(d->gamma0_dot * d->dt);
    const float32x4_t v_invm = vdupq_n_f32(c->inv_m);
    const float32x4_t v_maxs = vdupq_n_f32(d->max_slip_inc);
    const float32x4_t v_h0 = vdupq_n_f32(d->h0);
    const float32x4_t v_gsat = vdupq_n_f32(d->g_sat);
    const float32x4_t v_vocea = vdupq_n_f32(d->voce_a);
    const float32x4_t v_latq = vdupq_n_f32(d->latent_q);
    const float32x4_t v_1mq = vdupq_n_f32(1.0f - d->latent_q);
    const float32x4_t v_gmin = vdupq_n_f32(fmaxf(1e-7f * d->g_sat, 1e-30f));
    const float32x4_t v_half = vdupq_n_f32(0.5f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_tiny = vdupq_n_f32(1e-37f);
    const float32x4_t v_lcap = vdupq_n_f32(80.0f);
    const float32x4_t v_lflo = vdupq_n_f32(-80.0f);
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    const uint32x4_t sgn_m = vdupq_n_u32(0x80000000u);

    float32x4_t L_const[9];
    if (!per_step) {
        float lb[9][4];
        for (uint32_t k = 0u; k < 4u; k++) {
            const uint32_t b = b0 + (k < cnt ? k : 0u);
            const float *vi = c->vel_grad + (size_t)b * 9u;
            for (int i = 0; i < 9; i++) lb[i][k] = vi[i];
        }
        for (int i = 0; i < 9; i++) L_const[i] = vld1q_f32(lb[i]);
    }

    int bad = 0;
    for (uint32_t step = 0u; step < d->n_steps; step++) {
        float32x4_t L[9];
        if (!per_step) {
            for (int i = 0; i < 9; i++) L[i] = L_const[i];
        } else {
            float lb[9][4];
            for (uint32_t k = 0u; k < 4u; k++) {
                const uint32_t b = b0 + (k < cnt ? k : 0u);
                const float *vi =
                    c->vel_grad + (size_t)b * vg_stride + (size_t)step * 9u;
                for (int i = 0; i < 9; i++) lb[i][k] = vi[i];
            }
            for (int i = 0; i < 9; i++) L[i] = vld1q_f32(lb[i]);
        }

        // Lc = R^T * L * R
        float32x4_t LR[9], Lc[9];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                LR[i * 3 + j] =
                    vfmaq_f32(vfmaq_f32(vmulq_f32(L[i * 3 + 0], R[0 * 3 + j]),
                                        L[i * 3 + 1], R[1 * 3 + j]),
                              L[i * 3 + 2], R[2 * 3 + j]);
            }
        }
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                Lc[i * 3 + j] =
                    vfmaq_f32(vfmaq_f32(vmulq_f32(R[0 * 3 + i], LR[0 * 3 + j]),
                                        R[1 * 3 + i], LR[1 * 3 + j]),
                              R[2 * 3 + i], LR[2 * 3 + j]);
            }
        }

        // Symmetric Dc and skew Wc (overflow-safe 0.5*a +/- 0.5*b)
        float32x4_t Dc0 = Lc[0], Dc1 = Lc[4], Dc2 = Lc[8];
        float32x4_t Dc3 =
            vfmaq_f32(vmulq_f32(v_half, Lc[5]), v_half, Lc[7]); // 12
        float32x4_t Dc4 =
            vfmaq_f32(vmulq_f32(v_half, Lc[2]), v_half, Lc[6]); // 02
        float32x4_t Dc5 =
            vfmaq_f32(vmulq_f32(v_half, Lc[1]), v_half, Lc[3]); // 01
        float32x4_t Wc_x =
            vfmsq_f32(vmulq_f32(v_half, Lc[7]), v_half, Lc[5]); // W_21
        float32x4_t Wc_y =
            vfmsq_f32(vmulq_f32(v_half, Lc[2]), v_half, Lc[6]); // W_02
        float32x4_t Wc_z =
            vfmsq_f32(vmulq_f32(v_half, Lc[3]), v_half, Lc[1]); // W_10

        // Trial elastic stress
        float32x4_t trD = vaddq_f32(vaddq_f32(Dc0, Dc1), Dc2);
        float32x4_t ltr = vmulq_f32(v_lam_dt, trD);
        float32x4_t st0 = vaddq_f32(vfmaq_f32(s[0], v_2mu_dt, Dc0), ltr);
        float32x4_t st1 = vaddq_f32(vfmaq_f32(s[1], v_2mu_dt, Dc1), ltr);
        float32x4_t st2 = vaddq_f32(vfmaq_f32(s[2], v_2mu_dt, Dc2), ltr);
        float32x4_t st3 = vfmaq_f32(s[3], v_2mu_dt, Dc3);
        float32x4_t st4 = vfmaq_f32(s[4], v_2mu_dt, Dc4);
        float32x4_t st5 = vfmaq_f32(s[5], v_2mu_dt, Dc5);
        float32x4_t st3_2 = vaddq_f32(st3, st3);
        float32x4_t st4_2 = vaddq_f32(st4, st4);
        float32x4_t st5_2 = vaddq_f32(st5, st5);

        float32x4_t dp0 = v_zero, dp1 = v_zero, dp2 = v_zero;
        float32x4_t dp3 = v_zero, dp4 = v_zero, dp5 = v_zero;
        float32x4_t wp_x = v_zero, wp_y = v_zero, wp_z = v_zero;
        float32x4_t h_dg_abs[12];
        float32x4_t sum_h_dg = v_zero;

        for (int a = 0; a < 12; a++) {
            const float *pa = c->slip.p[a];
            const float *qa = c->slip.q[a];
            float32x4_t tau = vmulq_f32(st0, vdupq_n_f32(pa[0]));
            tau = vfmaq_f32(tau, st1, vdupq_n_f32(pa[1]));
            tau = vfmaq_f32(tau, st2, vdupq_n_f32(pa[2]));
            tau = vfmaq_f32(tau, st3_2, vdupq_n_f32(pa[3]));
            tau = vfmaq_f32(tau, st4_2, vdupq_n_f32(pa[4]));
            tau = vfmaq_f32(tau, st5_2, vdupq_n_f32(pa[5]));

            uint32x4_t u_tau = vreinterpretq_u32_f32(tau);
            if (vmaxvq_u32(vceqq_u32(vandq_u32(u_tau, exp_m), exp_m)) != 0u) {
                bad = 1;
            }
            float32x4_t ratio = vdivq_f32(vabsq_f32(tau), g[a]);
            uint32x4_t u_r = vreinterpretq_u32_f32(ratio);
            if (vmaxvq_u32(vceqq_u32(vandq_u32(u_r, exp_m), exp_m)) != 0u) {
                bad = 1;
            }
            uint32x4_t pos_r = vcgtq_f32(ratio, v_zero);
            float32x4_t rsafe = vbslq_f32(pos_r, vmaxq_f32(ratio, v_tiny), v_one);
            float32x4_t ex = vmulq_f32(v_invm, neon_logf4(rsafe));
            ex = vminq_f32(vmaxq_f32(ex, v_lflo), v_lcap);
            float32x4_t dg_abs = vmulq_f32(v_g0_dt, neon_expf4(ex));
            dg_abs = vbslq_f32(pos_r, vminq_f32(dg_abs, v_maxs), v_zero);
            float32x4_t dg = vreinterpretq_f32_u32(vorrq_u32(
                vreinterpretq_u32_f32(dg_abs),
                vandq_u32(vreinterpretq_u32_f32(tau), sgn_m)));

            dp0 = vfmaq_f32(dp0, dg, vdupq_n_f32(pa[0]));
            dp1 = vfmaq_f32(dp1, dg, vdupq_n_f32(pa[1]));
            dp2 = vfmaq_f32(dp2, dg, vdupq_n_f32(pa[2]));
            dp3 = vfmaq_f32(dp3, dg, vdupq_n_f32(pa[3]));
            dp4 = vfmaq_f32(dp4, dg, vdupq_n_f32(pa[4]));
            dp5 = vfmaq_f32(dp5, dg, vdupq_n_f32(pa[5]));
            wp_x = vfmaq_f32(wp_x, dg, vdupq_n_f32(qa[0]));
            wp_y = vfmaq_f32(wp_y, dg, vdupq_n_f32(qa[1]));
            wp_z = vfmaq_f32(wp_z, dg, vdupq_n_f32(qa[2]));

            // Voce modulus h_a = h0 * |1 - g_a / g_sat|^a * sgn(1 - g_a / g_sat)
            float32x4_t diff = vsubq_f32(v_one, vdivq_f32(g[a], v_gsat));
            uint32x4_t u_d = vreinterpretq_u32_f32(diff);
            if (vmaxvq_u32(vceqq_u32(vandq_u32(u_d, exp_m), exp_m)) != 0u) {
                bad = 1;
            }
            float32x4_t adiff = vabsq_f32(diff);
            float32x4_t ha;
            if (d->voce_a == 0.0f) {
                ha = v_h0;
            } else {
                uint32x4_t nz_d = vcgtq_f32(adiff, v_zero);
                float32x4_t ds = vbslq_f32(nz_d, vmaxq_f32(adiff, v_tiny), v_one);
                float32x4_t pex = vmulq_f32(v_vocea, neon_logf4(ds));
                pex = vminq_f32(vmaxq_f32(pex, v_lflo), v_lcap);
                float32x4_t pw = vbslq_f32(nz_d, neon_expf4(pex), v_zero);
                ha = vmulq_f32(v_h0, pw);
            }
            ha = vreinterpretq_f32_u32(
                vorrq_u32(vreinterpretq_u32_f32(ha),
                          vandq_u32(vreinterpretq_u32_f32(diff), sgn_m)));
            h_dg_abs[a] = vmulq_f32(ha, dg_abs);
            sum_h_dg = vaddq_f32(sum_h_dg, h_dg_abs[a]);
        }

        // Stress update: s_c = st - 2*mu * (dt * Dp)
        // Note: dp0..dp5 hold dt * Dp_c directly!
        const float32x4_t v_2mu = vdupq_n_f32(c->two_mu);
        s[0] = vfmsq_f32(st0, v_2mu, dp0);
        s[1] = vfmsq_f32(st1, v_2mu, dp1);
        s[2] = vfmsq_f32(st2, v_2mu, dp2);
        s[3] = vfmsq_f32(st3, v_2mu, dp3);
        s[4] = vfmsq_f32(st4, v_2mu, dp4);
        s[5] = vfmsq_f32(st5, v_2mu, dp5);

        // Hardening update
        float32x4_t q_sum = vmulq_f32(v_latq, sum_h_dg);
        for (int a = 0; a < 12; a++) {
            float32x4_t g_new =
                vaddq_f32(g[a], vfmaq_f32(q_sum, v_1mq, h_dg_abs[a]));
            uint32x4_t u_g = vreinterpretq_u32_f32(g_new);
            if (vmaxvq_u32(vceqq_u32(vandq_u32(u_g, exp_m), exp_m)) != 0u) {
                bad = 1;
            }
            g[a] = vmaxq_f32(g_new, v_gmin);
        }

        // Exact Rodrigues SO(3) rotation update: R <- R * exp(dt * Wc - dt * Wp)
        // Note: wp_x..wp_z already contain dt * Wp_c.
        float32x4_t wx = vfmsq_f32(vmulq_f32(v_dt, Wc_x), v_one, wp_x);
        float32x4_t wy = vfmsq_f32(vmulq_f32(v_dt, Wc_y), v_one, wp_y);
        float32x4_t wz = vfmsq_f32(vmulq_f32(v_dt, Wc_z), v_one, wp_z);
        float wx_a[4], wy_a[4], wz_a[4], A_a[4], B_a[4];
        vst1q_f32(wx_a, wx);
        vst1q_f32(wy_a, wy);
        vst1q_f32(wz_a, wz);
        for (int k = 0; k < 4; k++) {
            float th2 =
                wx_a[k] * wx_a[k] + wy_a[k] * wy_a[k] + wz_a[k] * wz_a[k];
            if (!isfinite(th2)) {
                bad = 1;
                A_a[k] = 1.0f;
                B_a[k] = 0.5f;
            } else if (th2 < 1e-4f) {
                A_a[k] = 1.0f - th2 * ((1.0f / 6.0f) - th2 * (1.0f / 120.0f));
                B_a[k] = 0.5f - th2 * ((1.0f / 24.0f) - th2 * (1.0f / 720.0f));
            } else {
                float th = sqrtf(th2);
                A_a[k] = sinf(th) / th;
                B_a[k] = (1.0f - cosf(th)) / th2;
            }
        }
        float32x4_t vA = vld1q_f32(A_a), vB = vld1q_f32(B_a);
        float32x4_t wx2 = vmulq_f32(wx, wx), wy2 = vmulq_f32(wy, wy),
                    wz2 = vmulq_f32(wz, wz);
        float32x4_t wxy = vmulq_f32(wx, wy), wxz = vmulq_f32(wx, wz),
                    wyz = vmulq_f32(wy, wz);
        float32x4_t dR[9];
        dR[0] = vfmsq_f32(v_one, vB, vaddq_f32(wy2, wz2));
        dR[1] = vfmsq_f32(vmulq_f32(vB, wxy), vA, wz);
        dR[2] = vfmaq_f32(vmulq_f32(vB, wxz), vA, wy);
        dR[3] = vfmaq_f32(vmulq_f32(vB, wxy), vA, wz);
        dR[4] = vfmsq_f32(v_one, vB, vaddq_f32(wx2, wz2));
        dR[5] = vfmsq_f32(vmulq_f32(vB, wyz), vA, wx);
        dR[6] = vfmsq_f32(vmulq_f32(vB, wxz), vA, wy);
        dR[7] = vfmaq_f32(vmulq_f32(vB, wyz), vA, wx);
        dR[8] = vfmsq_f32(v_one, vB, vaddq_f32(wx2, wy2));

        float32x4_t Rn[9];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                Rn[i * 3 + j] =
                    vfmaq_f32(vfmaq_f32(vmulq_f32(R[i * 3 + 0], dR[0 * 3 + j]),
                                        R[i * 3 + 1], dR[1 * 3 + j]),
                              R[i * 3 + 2], dR[2 * 3 + j]);
            }
        }
        for (int i = 0; i < 9; i++) R[i] = Rn[i];

        if (step + 1u == d->n_steps) {
            dp[0] = vdivq_f32(dp0, v_dt);
            dp[1] = vdivq_f32(dp1, v_dt);
            dp[2] = vdivq_f32(dp2, v_dt);
            dp[3] = vdivq_f32(dp3, v_dt);
            dp[4] = vdivq_f32(dp4, v_dt);
            dp[5] = vdivq_f32(dp5, v_dt);
        }
    }

    // Rotate final s_c and dp_c to lab frame: A_lab = R * A_c * R^T
    float32x4_t slab[6], dplab[6];
    {
        float32x4_t M[9];
        for (int i = 0; i < 3; i++) {
            float32x4_t r0 = R[i * 3 + 0], r1 = R[i * 3 + 1], r2 = R[i * 3 + 2];
            M[i * 3 + 0] = vfmaq_f32(vfmaq_f32(vmulq_f32(r0, s[0]), r1, s[5]),
                                     r2, s[4]);
            M[i * 3 + 1] = vfmaq_f32(vfmaq_f32(vmulq_f32(r0, s[5]), r1, s[1]),
                                     r2, s[3]);
            M[i * 3 + 2] = vfmaq_f32(vfmaq_f32(vmulq_f32(r0, s[4]), r1, s[3]),
                                     r2, s[2]);
        }
        slab[0] = vfmaq_f32(vfmaq_f32(vmulq_f32(M[0], R[0]), M[1], R[1]), M[2],
                            R[2]);
        slab[1] = vfmaq_f32(vfmaq_f32(vmulq_f32(M[3], R[3]), M[4], R[4]), M[5],
                            R[5]);
        slab[2] = vfmaq_f32(vfmaq_f32(vmulq_f32(M[6], R[6]), M[7], R[7]), M[8],
                            R[8]);
        slab[3] = vfmaq_f32(vfmaq_f32(vmulq_f32(M[3], R[6]), M[4], R[7]), M[5],
                            R[8]);
        slab[4] = vfmaq_f32(vfmaq_f32(vmulq_f32(M[0], R[6]), M[1], R[7]), M[2],
                            R[8]);
        slab[5] = vfmaq_f32(vfmaq_f32(vmulq_f32(M[0], R[3]), M[1], R[4]), M[2],
                            R[5]);
    }
    if (c->dp_out != NULL) {
        float32x4_t M[9];
        for (int i = 0; i < 3; i++) {
            float32x4_t r0 = R[i * 3 + 0], r1 = R[i * 3 + 1], r2 = R[i * 3 + 2];
            M[i * 3 + 0] = vfmaq_f32(vfmaq_f32(vmulq_f32(r0, dp[0]), r1, dp[5]),
                                     r2, dp[4]);
            M[i * 3 + 1] = vfmaq_f32(vfmaq_f32(vmulq_f32(r0, dp[5]), r1, dp[1]),
                                     r2, dp[3]);
            M[i * 3 + 2] = vfmaq_f32(vfmaq_f32(vmulq_f32(r0, dp[4]), r1, dp[3]),
                                     r2, dp[2]);
        }
        dplab[0] = vfmaq_f32(vfmaq_f32(vmulq_f32(M[0], R[0]), M[1], R[1]), M[2],
                             R[2]);
        dplab[1] = vfmaq_f32(vfmaq_f32(vmulq_f32(M[3], R[3]), M[4], R[4]), M[5],
                             R[5]);
        dplab[2] = vfmaq_f32(vfmaq_f32(vmulq_f32(M[6], R[6]), M[7], R[7]), M[8],
                             R[8]);
        dplab[3] = vfmaq_f32(vfmaq_f32(vmulq_f32(M[3], R[6]), M[4], R[7]), M[5],
                             R[8]);
        dplab[4] = vfmaq_f32(vfmaq_f32(vmulq_f32(M[0], R[6]), M[1], R[7]), M[2],
                             R[8]);
        dplab[5] = vfmaq_f32(vfmaq_f32(vmulq_f32(M[0], R[3]), M[1], R[4]), M[2],
                             R[5]);
    }

    float dpb[6][4];
    for (int i = 0; i < 9; i++) vst1q_f32(rb[i], R[i]);
    for (int a = 0; a < 12; a++) vst1q_f32(gb[a], g[a]);
    for (int i = 0; i < 6; i++) vst1q_f32(sb[i], slab[i]);
    if (c->dp_out != NULL) {
        for (int i = 0; i < 6; i++) vst1q_f32(dpb[i], dplab[i]);
    }
    for (uint32_t k = 0u; k < cnt; k++) {
        const uint32_t b = b0 + k;
        float *ro = c->r_out + (size_t)b * 9u;
        float *go = c->g_out + (size_t)b * 12u;
        float *so = c->stress_out + (size_t)b * 6u;
        for (int i = 0; i < 9; i++) {
            if (!isfinite(rb[i][k])) bad = 1;
            ro[i] = rb[i][k];
        }
        for (int a = 0; a < 12; a++) {
            if (!isfinite(gb[a][k])) bad = 1;
            go[a] = gb[a][k];
        }
        for (int i = 0; i < 6; i++) {
            if (!isfinite(sb[i][k])) bad = 1;
            so[i] = sb[i][k];
        }
        if (c->dp_out != NULL) {
            float *dpo = c->dp_out + (size_t)b * 6u;
            for (int i = 0; i < 6; i++) {
                if (!isfinite(dpb[i][k])) bad = 1;
                dpo[i] = dpb[i][k];
            }
        }
    }
    if (bad) atomic_record_err((_Atomic int *)&c->err, BM_ERR_NONFINITE);
}

static void cp_range_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    cp_range_ctx *c = (cp_range_ctx *)arg;
    const uint32_t span = c->b_hi - c->b_lo;
    const uint32_t lo = c->b_lo + (uint32_t)(((uint64_t)span * idx) / chunks);
    const uint32_t hi =
        c->b_lo + (uint32_t)(((uint64_t)span * (idx + 1u)) / chunks);
    for (uint32_t b = lo; b < hi; b += 4u) {
        const uint32_t cnt = (hi - b) < 4u ? (hi - b) : 4u;
        cp_solve_4_grains(c, b, cnt);
    }
}

HIDDEN bm_status bm_mat_cpu_cp_range(
    const bm_mat_cp_desc *desc, const float *r_in, const float *g_in,
    const float *stress_in, const float *vel_grad, uint32_t b_lo, uint32_t b_hi,
    float *r_out, float *g_out, float *stress_out, float *dp_out,
    uint32_t threads)
{
    if (b_lo >= b_hi) return BM_OK;
    const double E = (double)desc->young_e;
    const double nu = (double)desc->poisson_nu;
    const double mu = E / (2.0 * (1.0 + nu));
    const double lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    cp_range_ctx rc;
    memset(&rc, 0, sizeof rc);
    rc.desc = desc;
    build_slip_table(desc->lattice, &rc.slip);
    rc.r_in = r_in; rc.g_in = g_in; rc.stress_in = stress_in;
    rc.vel_grad = vel_grad;
    rc.r_out = r_out; rc.g_out = g_out; rc.stress_out = stress_out;
    rc.dp_out = dp_out;
    rc.b_lo = b_lo; rc.b_hi = b_hi;
    rc.lam = (float)lam;
    rc.two_mu = (float)(2.0 * mu);
    rc.inv_m = (float)(1.0 / (double)desc->rate_sens_m);
    bm_pool_run(cp_range_worker, &rc, threads,
                pick_chunks(threads, (uint64_t)(b_hi - b_lo)));
    return (bm_status)atomic_load_explicit(&rc.err, memory_order_relaxed);
}

bm_status bm_cpu_mat_crystal_plast_f32(
    const bm_mat_cp_desc *desc, const float *r_in, const float *g_in,
    const float *stress_in, const float *vel_grad, float *r_out, float *g_out,
    float *stress_out, float *dp_out, const bm_mat_params *params,
    bm_mat_info *info)
{
    bm_status st = bm_mat_cp_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_mat_params_check(params);
    if (st != BM_OK) return st;
    if (r_in == NULL || g_in == NULL || vel_grad == NULL || r_out == NULL ||
        g_out == NULL || stress_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = desc->n_grains;
    const size_t r_b = B * 9u * sizeof(float);
    const size_t g_b = B * 12u * sizeof(float);
    const size_t s_b = B * 6u * sizeof(float);
    const size_t vg_b =
        ((desc->flags & BM_MAT_CP_VEL_GRAD_PER_STEP) != 0u)
            ? (B * desc->n_steps * 9u * sizeof(float))
            : r_b;
    ptr_span outs[4] = {{r_out, r_b},
                        {g_out, g_b},
                        {stress_out, s_b},
                        {dp_out, dp_out != NULL ? s_b : 0u}};
    ptr_span ins[4] = {{r_in, r_b},
                       {g_in, g_b},
                       {stress_in, stress_in != NULL ? s_b : 0u},
                       {vel_grad, vg_b}};
    if (check_ptr_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

    const uint32_t nt =
        resolve_threads(params, (uint64_t)B * desc->n_steps * 128ull);
    st = bm_mat_validate_cp(desc, r_in, g_in, stress_in, vel_grad, nt);
    if (st != BM_OK) return st;
    st = bm_mat_cpu_cp_range(desc, r_in, g_in, stress_in, vel_grad, 0u,
                             desc->n_grains, r_out, g_out, stress_out, dp_out,
                             nt);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        vec_rms_peak(stress_out, B * 6u, &info->output_rms, &info->output_peak);
        double vm_sum = 0.0, g_sum = 0.0, max_orth = 0.0;
        for (size_t b = 0u; b < B; b++) {
            const float *s = stress_out + b * 6u;
            double d01 = (double)s[0] - s[1];
            double d12 = (double)s[1] - s[2];
            double d20 = (double)s[2] - s[0];
            double vm = sqrt(0.5 * (d01 * d01 + d12 * d12 + d20 * d20) +
                             3.0 * ((double)s[3] * s[3] + (double)s[4] * s[4] +
                                    (double)s[5] * s[5]));
            vm_sum += vm;
            const float *g = g_out + b * 12u;
            for (int a = 0; a < 12; a++) g_sum += (double)g[a];
            const float *r = r_out + b * 9u;
            double e2 = 0.0;
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    double dot = (double)r[0 * 3 + i] * r[0 * 3 + j] +
                                 (double)r[1 * 3 + i] * r[1 * 3 + j] +
                                 (double)r[2 * 3 + i] * r[2 * 3 + j];
                    double d = dot - (i == j ? 1.0 : 0.0);
                    e2 += d * d;
                }
            }
            double oe = sqrt(e2);
            if (oe > max_orth) max_orth = oe;
        }
        info->mean_equiv_stress = vm_sum / (double)B;
        info->mean_crss = g_sum / (double)(B * 12u);
        info->max_rot_orth_err = max_orth;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Embedded-Atom Method (EAM) Many-Body Metallic Potentials
// ---------------------------------------------------------------------------

typedef struct eam_vec4 {
    float x, y, z, w;
} eam_vec4;

HIDDEN void bm_mat_eam_grid_dims(float lx, float ly, float lz, float rc,
                                 uint32_t *nx_o, uint32_t *ny_o,
                                 uint32_t *nz_o)
{
    float rx = lx / rc;
    float ry = ly / rc;
    float rz = lz / rc;
    uint32_t nx = !(rx < 64.0f) ? 64u : (rx < 1.0f ? 1u : (uint32_t)rx);
    uint32_t ny = !(ry < 64.0f) ? 64u : (ry < 1.0f ? 1u : (uint32_t)ry);
    uint32_t nz = !(rz < 64.0f) ? 64u : (rz < 1.0f ? 1u : (uint32_t)rz);
    while ((uint64_t)nx * ny * nz > 65536ull) {
        if (nx >= ny && nx >= nz && nx > 1u) nx >>= 1u;
        else if (ny >= nz && ny > 1u) ny >>= 1u;
        else nz >>= 1u;
    }
    *nx_o = nx;
    *ny_o = ny;
    *nz_o = nz;
}

// Builds exact C^1 cubic-Hermite coefficient array [K] of eam_vec4.
// Intervals k = 0..K-2 store {c0, c1, c2, c3}; entry K-1 stores {y[K-1], m[K-1], 0, 0}.
HIDDEN void bm_mat_eam_build_spline(const float *y, uint32_t K,
                                    int zero_end_slope, float *coeff4_out)
{
    eam_vec4 *c = (eam_vec4 *)coeff4_out;
    for (uint32_t k = 0u; k + 1u < K; k++) {
        float m0 = (k == 0u)
                       ? (-1.5f * y[0] + 2.0f * y[1] - 0.5f * y[2])
                       : (0.5f * (y[k + 1u] - y[k - 1u]));
        float m1;
        if (k + 1u == K - 1u) {
            m1 = zero_end_slope
                     ? 0.0f
                     : (1.5f * y[K - 1u] - 2.0f * y[K - 2u] + 0.5f * y[K - 3u]);
        } else {
            m1 = 0.5f * (y[k + 2u] - y[k]);
        }
        float dy = y[k + 1u] - y[k];
        c[k].x = y[k];
        c[k].y = m0;
        c[k].z = 3.0f * dy - 2.0f * m0 - m1;
        c[k].w = -2.0f * dy + m0 + m1;
    }
    float mend =
        zero_end_slope
            ? 0.0f
            : (1.5f * y[K - 1u] - 2.0f * y[K - 2u] + 0.5f * y[K - 3u]);
    c[K - 1u] = (eam_vec4){y[K - 1u], mend, 0.0f, 0.0f};
}

static inline void eval_spline_val_deriv(const eam_vec4 *c, uint32_t K,
                                         float inv_h, float x, int clamp_lin,
                                         float *val_o, float *der_o)
{
    if (!isfinite(x)) {
        *val_o = NAN;
        *der_o = NAN;
        return;
    }
    const float u_max = (float)(K - 1u);
    if (x <= 0.0f) {
        *val_o = c[0].x;
        *der_o = c[0].y * inv_h;
        return;
    }
    float u = x * inv_h;
    if (!(u < u_max)) {
        if (clamp_lin) {
            float m_end = c[K - 1u].y * inv_h;
            *val_o = fmaf(m_end, x - u_max / inv_h, c[K - 1u].x);
            *der_o = m_end;
        } else {
            *val_o = 0.0f;
            *der_o = 0.0f;
        }
        return;
    }
    uint32_t k = (uint32_t)u;
    if (k + 1u >= K) k = K - 2u;
    float t = u - (float)k;
    eam_vec4 ck = c[k];
    *val_o = fmaf(t, fmaf(t, fmaf(t, ck.w, ck.z), ck.y), ck.x);
    *der_o = fmaf(t, fmaf(3.0f * ck.w, t, 2.0f * ck.z), ck.y) * inv_h;
}

static inline float eval_spline_val(const eam_vec4 *c, uint32_t K, float inv_h,
                                    float x)
{
    if (!isfinite(x)) return NAN;
    const float u_max = (float)(K - 1u);
    if (x <= 0.0f) return c[0].x;
    float u = x * inv_h;
    if (!(u < u_max)) return 0.0f;
    uint32_t k = (uint32_t)u;
    if (k + 1u >= K) k = K - 2u;
    float t = u - (float)k;
    eam_vec4 ck = c[k];
    return fmaf(t, fmaf(t, fmaf(t, ck.w, ck.z), ck.y), ck.x);
}

static inline float wrap_box(float x, float L)
{
    float w = fmodf(x, L);
    if (w < 0.0f) w += L;
    if (!(w >= 0.0f) || w >= L) w = 0.0f;
    return w;
}

static inline float min_img_f(float d, float L, float hL)
{
    if (d > hL) d -= L;
    else if (d < -hL) d += L;
    return d;
}

static inline uint32_t find_cell_bin(const uint32_t *cstart, uint32_t ncells,
                                     uint32_t s)
{
    uint32_t lo = 0u, hi = ncells;
    while (lo + 1u < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1u);
        if (cstart[mid] <= s) lo = mid;
        else hi = mid;
    }
    return lo;
}

HIDDEN bm_status bm_mat_validate_eam(const bm_mat_eam_desc *desc,
                                     const float *pos, const float *phi_tab,
                                     const float *rho_tab, const float *emb_tab)
{
    if (!check_finite_f32(pos, (size_t)desc->n_atoms * 3u) ||
        !check_finite_f32(phi_tab, desc->n_r) ||
        !check_finite_f32(rho_tab, desc->n_r) ||
        !check_finite_f32(emb_tab, desc->n_rho)) {
        return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

HIDDEN bm_status bm_mat_eam_build_cells_cpu(const float *pos, uint32_t n,
                                            float lx, float ly, float lz,
                                            uint32_t nx, uint32_t ny,
                                            uint32_t nz, float *spos4_out,
                                            uint32_t *sorig_out,
                                            uint32_t *cstart_out)
{
    const uint32_t ncells = nx * ny * nz;
    uint32_t *counts = (uint32_t *)calloc(ncells, sizeof(uint32_t));
    uint32_t *atom_cell = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (counts == NULL || atom_cell == NULL) {
        free(counts);
        free(atom_cell);
        return BM_ERR_MEMORY;
    }
    const float inv_hx = (float)nx / lx;
    const float inv_hy = (float)ny / ly;
    const float inv_hz = (float)nz / lz;
    const uint32_t nxy = nx * ny;
    eam_vec4 *spos = (eam_vec4 *)spos4_out;
    for (uint32_t i = 0u; i < n; i++) {
        float x = wrap_box(pos[(size_t)i * 3u + 0u], lx);
        float y = wrap_box(pos[(size_t)i * 3u + 1u], ly);
        float z = wrap_box(pos[(size_t)i * 3u + 2u], lz);
        float fx = x * inv_hx;
        float fy = y * inv_hy;
        float fz = z * inv_hz;
        uint32_t cx = !(fx < (float)nx) ? (nx - 1u)
                                        : (fx <= 0.0f ? 0u : (uint32_t)fx);
        uint32_t cy = !(fy < (float)ny) ? (ny - 1u)
                                        : (fy <= 0.0f ? 0u : (uint32_t)fy);
        uint32_t cz = !(fz < (float)nz) ? (nz - 1u)
                                        : (fz <= 0.0f ? 0u : (uint32_t)fz);
        uint32_t cid = cz * nxy + cy * nx + cx;
        atom_cell[i] = cid;
        counts[cid]++;
    }
    uint32_t acc = 0u;
    for (uint32_t c = 0u; c < ncells; c++) {
        cstart_out[c] = acc;
        uint32_t cnt = counts[c];
        counts[c] = acc;
        acc += cnt;
    }
    cstart_out[ncells] = acc;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t cid = atom_cell[i];
        uint32_t dst = counts[cid]++;
        float x = wrap_box(pos[(size_t)i * 3u + 0u], lx);
        float y = wrap_box(pos[(size_t)i * 3u + 1u], ly);
        float z = wrap_box(pos[(size_t)i * 3u + 2u], lz);
        spos[dst] = (eam_vec4){x, y, z, 0.0f};
        sorig_out[dst] = i;
    }
    free(counts);
    free(atom_cell);
    return BM_OK;
}

typedef struct eam_p1_ctx {
    const bm_mat_eam_desc *desc;
    eam_vec4 *spos; // writes fp into spos[s].w
    float *sFi;     // writes F(rho_s)
    const uint32_t *cstart;
    const eam_vec4 *rho_c, *emb_c;
    uint32_t nx, ny, nz, s_lo, s_hi;
    float inv_dr, inv_drho, rc2;
    _Atomic int err;
} eam_p1_ctx;

static void eam_p1_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    eam_p1_ctx *c = (eam_p1_ctx *)arg;
    const uint32_t span = c->s_hi - c->s_lo;
    const uint32_t lo = c->s_lo + (uint32_t)(((uint64_t)span * idx) / chunks);
    const uint32_t hi =
        c->s_lo + (uint32_t)(((uint64_t)span * (idx + 1u)) / chunks);
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz, nxy = nx * ny;
    const uint32_t ncells = nxy * nz;
    const float lx = c->desc->box_x, ly = c->desc->box_y, lz = c->desc->box_z;
    const float hlx = 0.5f * lx, hly = 0.5f * ly, hlz = 0.5f * lz;
    const float rc2 = c->rc2;
    const float32x4_t v_rc2 = vdupq_n_f32(rc2);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    int bad = 0;

    uint32_t cid = (lo < hi) ? find_cell_bin(c->cstart, ncells, lo) : 0u;
    for (uint32_t s = lo; s < hi; s++) {
        while (cid + 1u < ncells && s >= c->cstart[cid + 1u]) cid++;
        const uint32_t cz = cid / nxy;
        const uint32_t rem = cid - cz * nxy;
        const uint32_t cy = rem / nx;
        const uint32_t cx = rem - cy * nx;
        const float px = c->spos[s].x, py = c->spos[s].y, pz = c->spos[s].z;
        const float32x4_t vpx = vdupq_n_f32(px);
        const float32x4_t vpy = vdupq_n_f32(py);
        const float32x4_t vpz = vdupq_n_f32(pz);
        const int interior = (nx >= 3u && ny >= 3u && nz >= 3u && cx > 0u &&
                              cx + 1u < nx && cy > 0u && cy + 1u < ny &&
                              cz > 0u && cz + 1u < nz);
        float rho_i = 0.0f;
        if (interior) {
            for (int dz = -1; dz <= 1; dz++) {
                uint32_t zb = (uint32_t)((int)cz + dz) * nxy;
                for (int dy = -1; dy <= 1; dy++) {
                    uint32_t yb = zb + (uint32_t)((int)cy + dy) * nx;
                    uint32_t j0 = c->cstart[yb + cx - 1u];
                    uint32_t j1 = c->cstart[yb + cx + 2u];
                    uint32_t j = j0;
                    for (; j + 4u <= j1; j += 4u) {
                        float32x4x4_t q = vld4q_f32((const float *)&c->spos[j]);
                        float32x4_t dx = vsubq_f32(vpx, q.val[0]);
                        float32x4_t dyv = vsubq_f32(vpy, q.val[1]);
                        float32x4_t dzv = vsubq_f32(vpz, q.val[2]);
                        float32x4_t r2 = vfmaq_f32(
                            vfmaq_f32(vmulq_f32(dx, dx), dyv, dyv), dzv, dzv);
                        uint32x4_t ok = vandq_u32(vcgtq_f32(r2, v_zero),
                                                  vcltq_f32(r2, v_rc2));
                        if (vmaxvq_u32(ok) != 0u) {
                            float r2a[4];
                            uint32_t oka[4];
                            vst1q_f32(r2a, r2);
                            vst1q_u32(oka, ok);
                            for (int k = 0; k < 4; k++) {
                                if (oka[k] && (j + (uint32_t)k) != s) {
                                    rho_i += eval_spline_val(
                                        c->rho_c, c->desc->n_r, c->inv_dr,
                                        sqrtf(r2a[k]));
                                }
                            }
                        }
                    }
                    for (; j < j1; j++) {
                        if (j == s) continue;
                        float dx = px - c->spos[j].x;
                        float dyv = py - c->spos[j].y;
                        float dzv = pz - c->spos[j].z;
                        float r2 = fmaf(dx, dx, fmaf(dyv, dyv, dzv * dzv));
                        if (r2 > 0.0f && r2 < rc2) {
                            rho_i += eval_spline_val(c->rho_c, c->desc->n_r,
                                                     c->inv_dr, sqrtf(r2));
                        }
                    }
                }
            }
        } else {
            int dz_lo = nz >= 3u ? -1 : 0, dz_hi = nz >= 3u ? 1 : (int)nz - 1;
            int dy_lo = ny >= 3u ? -1 : 0, dy_hi = ny >= 3u ? 1 : (int)ny - 1;
            for (int dz = dz_lo; dz <= dz_hi; dz++) {
                uint32_t ncz = (uint32_t)(((int)cz + dz + (int)nz) % (int)nz);
                uint32_t zb = ncz * nxy;
                for (int dy = dy_lo; dy <= dy_hi; dy++) {
                    uint32_t ncy =
                        (uint32_t)(((int)cy + dy + (int)ny) % (int)ny);
                    uint32_t yb = zb + ncy * nx;
                    uint32_t a0, b0, a1 = 0u, b1 = 0u;
                    if (nx <= 3u) {
                        a0 = c->cstart[yb];
                        b0 = c->cstart[yb + nx];
                    } else if (cx > 0u && cx + 1u < nx) {
                        a0 = c->cstart[yb + cx - 1u];
                        b0 = c->cstart[yb + cx + 2u];
                    } else if (cx == 0u) {
                        a0 = c->cstart[yb];
                        b0 = c->cstart[yb + 2u];
                        a1 = c->cstart[yb + nx - 1u];
                        b1 = c->cstart[yb + nx];
                    } else {
                        a0 = c->cstart[yb];
                        b0 = c->cstart[yb + 1u];
                        a1 = c->cstart[yb + nx - 2u];
                        b1 = c->cstart[yb + nx];
                    }
                    for (int pass = 0; pass < 2; pass++) {
                        uint32_t j0 = pass == 0 ? a0 : a1;
                        uint32_t j1 = pass == 0 ? b0 : b1;
                        for (uint32_t j = j0; j < j1; j++) {
                            if (j == s) continue;
                            float dx = min_img_f(px - c->spos[j].x, lx, hlx);
                            float dyv = min_img_f(py - c->spos[j].y, ly, hly);
                            float dzv = min_img_f(pz - c->spos[j].z, lz, hlz);
                            float r2 = fmaf(dx, dx, fmaf(dyv, dyv, dzv * dzv));
                            if (r2 > 0.0f && r2 < rc2) {
                                rho_i += eval_spline_val(c->rho_c, c->desc->n_r,
                                                         c->inv_dr, sqrtf(r2));
                            }
                        }
                    }
                }
            }
        }
        float Fi = 0.0f, fp = 0.0f;
        eval_spline_val_deriv(c->emb_c, c->desc->n_rho, c->inv_drho, rho_i, 1,
                              &Fi, &fp);
        if (!isfinite(rho_i) || !isfinite(Fi) || !isfinite(fp)) bad = 1;
        c->spos[s].w = fp;
        c->sFi[s] = Fi;
    }
    if (bad) atomic_record_err(&c->err, BM_ERR_NONFINITE);
}

HIDDEN bm_status bm_mat_eam_pass1_range_cpu(
    const bm_mat_eam_desc *desc, float *spos4, float *sFi,
    const uint32_t *cstart, const float *rho_c4, const float *emb_c4,
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t s_lo, uint32_t s_hi,
    uint32_t threads)
{
    if (s_lo >= s_hi) return BM_OK;
    eam_p1_ctx pc = {desc,
                     (eam_vec4 *)spos4,
                     sFi,
                     cstart,
                     (const eam_vec4 *)rho_c4,
                     (const eam_vec4 *)emb_c4,
                     nx,
                     ny,
                     nz,
                     s_lo,
                     s_hi,
                     (float)(desc->n_r - 1u) / desc->r_cut,
                     (float)(desc->n_rho - 1u) / desc->rho_max,
                     desc->r_cut * desc->r_cut,
                     0};
    bm_pool_run(eam_p1_worker, &pc, threads,
                pick_chunks(threads, (uint64_t)(s_hi - s_lo)));
    return (bm_status)atomic_load_explicit(&pc.err, memory_order_relaxed);
}

typedef struct eam_p2_ctx {
    const bm_mat_eam_desc *desc;
    const eam_vec4 *spos;
    const float *sFi;
    const uint32_t *cstart;
    const eam_vec4 *phi_c, *rho_c;
    eam_vec4 *sforce_e; // {fx, fy, fz, E_i} in sorted order
    uint32_t nx, ny, nz, s_lo, s_hi;
    float inv_dr, rc2;
    double part_vir[BM_POOL_MAX_CHUNKS][6];
    _Atomic int err;
} eam_p2_ctx;

static void eam_p2_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    eam_p2_ctx *c = (eam_p2_ctx *)arg;
    const uint32_t span = c->s_hi - c->s_lo;
    const uint32_t lo = c->s_lo + (uint32_t)(((uint64_t)span * idx) / chunks);
    const uint32_t hi =
        c->s_lo + (uint32_t)(((uint64_t)span * (idx + 1u)) / chunks);
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz, nxy = nx * ny;
    const uint32_t ncells = nxy * nz;
    const float lx = c->desc->box_x, ly = c->desc->box_y, lz = c->desc->box_z;
    const float hlx = 0.5f * lx, hly = 0.5f * ly, hlz = 0.5f * lz;
    const float rc2 = c->rc2;
    const float32x4_t v_rc2 = vdupq_n_f32(rc2);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    double w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0, w5 = 0.0;
    int bad = 0;

    uint32_t cid = (lo < hi) ? find_cell_bin(c->cstart, ncells, lo) : 0u;
    for (uint32_t s = lo; s < hi; s++) {
        while (cid + 1u < ncells && s >= c->cstart[cid + 1u]) cid++;
        const uint32_t cz = cid / nxy;
        const uint32_t rem = cid - cz * nxy;
        const uint32_t cy = rem / nx;
        const uint32_t cx = rem - cy * nx;
        const eam_vec4 pi = c->spos[s];
        const float px = pi.x, py = pi.y, pz = pi.z, fpi = pi.w;
        const float32x4_t vpx = vdupq_n_f32(px);
        const float32x4_t vpy = vdupq_n_f32(py);
        const float32x4_t vpz = vdupq_n_f32(pz);
        const int interior = (nx >= 3u && ny >= 3u && nz >= 3u && cx > 0u &&
                              cx + 1u < nx && cy > 0u && cy + 1u < ny &&
                              cz > 0u && cz + 1u < nz);
        float fx = 0.0f, fy = 0.0f, fz = 0.0f, epair = 0.0f;
        if (interior) {
            for (int dz = -1; dz <= 1; dz++) {
                uint32_t zb = (uint32_t)((int)cz + dz) * nxy;
                for (int dy = -1; dy <= 1; dy++) {
                    uint32_t yb = zb + (uint32_t)((int)cy + dy) * nx;
                    uint32_t j0 = c->cstart[yb + cx - 1u];
                    uint32_t j1 = c->cstart[yb + cx + 2u];
                    uint32_t j = j0;
                    for (; j + 4u <= j1; j += 4u) {
                        float32x4x4_t q = vld4q_f32((const float *)&c->spos[j]);
                        float32x4_t dx = vsubq_f32(vpx, q.val[0]);
                        float32x4_t dyv = vsubq_f32(vpy, q.val[1]);
                        float32x4_t dzv = vsubq_f32(vpz, q.val[2]);
                        float32x4_t r2 = vfmaq_f32(
                            vfmaq_f32(vmulq_f32(dx, dx), dyv, dyv), dzv, dzv);
                        uint32x4_t ok = vandq_u32(vcgtq_f32(r2, v_zero),
                                                  vcltq_f32(r2, v_rc2));
                        if (vmaxvq_u32(ok) != 0u) {
                            float r2a[4], dxa[4], dya[4], dza[4], fpja[4];
                            uint32_t oka[4];
                            vst1q_f32(r2a, r2);
                            vst1q_f32(dxa, dx);
                            vst1q_f32(dya, dyv);
                            vst1q_f32(dza, dzv);
                            vst1q_f32(fpja, q.val[3]);
                            vst1q_u32(oka, ok);
                            for (int k = 0; k < 4; k++) {
                                if (oka[k] && (j + (uint32_t)k) != s) {
                                    float r = sqrtf(r2a[k]);
                                    float pv = 0.0f, dpv = 0.0f, rv = 0.0f,
                                          drv = 0.0f;
                                    eval_spline_val_deriv(c->phi_c,
                                                          c->desc->n_r,
                                                          c->inv_dr, r, 0, &pv,
                                                          &dpv);
                                    eval_spline_val_deriv(c->rho_c,
                                                          c->desc->n_r,
                                                          c->inv_dr, r, 0, &rv,
                                                          &drv);
                                    float gij =
                                        -(dpv + (fpi + fpja[k]) * drv) / r;
                                    float lfx = gij * dxa[k];
                                    float lfy = gij * dya[k];
                                    float lfz = gij * dza[k];
                                    fx += lfx;
                                    fy += lfy;
                                    fz += lfz;
                                    epair += pv;
                                    w0 += (double)dxa[k] * lfx;
                                    w1 += (double)dya[k] * lfy;
                                    w2 += (double)dza[k] * lfz;
                                    w3 += (double)dxa[k] * lfy;
                                    w4 += (double)dxa[k] * lfz;
                                    w5 += (double)dya[k] * lfz;
                                }
                            }
                        }
                    }
                    for (; j < j1; j++) {
                        if (j == s) continue;
                        eam_vec4 qj = c->spos[j];
                        float dx = px - qj.x, dyv = py - qj.y, dzv = pz - qj.z;
                        float r2 = fmaf(dx, dx, fmaf(dyv, dyv, dzv * dzv));
                        if (r2 > 0.0f && r2 < rc2) {
                            float r = sqrtf(r2);
                            float pv = 0.0f, dpv = 0.0f, rv = 0.0f, drv = 0.0f;
                            eval_spline_val_deriv(c->phi_c, c->desc->n_r,
                                                  c->inv_dr, r, 0, &pv, &dpv);
                            eval_spline_val_deriv(c->rho_c, c->desc->n_r,
                                                  c->inv_dr, r, 0, &rv, &drv);
                            float gij = -(dpv + (fpi + qj.w) * drv) / r;
                            float lfx = gij * dx, lfy = gij * dyv,
                                  lfz = gij * dzv;
                            fx += lfx; fy += lfy; fz += lfz; epair += pv;
                            w0 += (double)dx * lfx; w1 += (double)dyv * lfy;
                            w2 += (double)dzv * lfz; w3 += (double)dx * lfy;
                            w4 += (double)dx * lfz; w5 += (double)dyv * lfz;
                        }
                    }
                }
            }
        } else {
            int dz_lo = nz >= 3u ? -1 : 0, dz_hi = nz >= 3u ? 1 : (int)nz - 1;
            int dy_lo = ny >= 3u ? -1 : 0, dy_hi = ny >= 3u ? 1 : (int)ny - 1;
            for (int dz = dz_lo; dz <= dz_hi; dz++) {
                uint32_t ncz = (uint32_t)(((int)cz + dz + (int)nz) % (int)nz);
                uint32_t zb = ncz * nxy;
                for (int dy = dy_lo; dy <= dy_hi; dy++) {
                    uint32_t ncy =
                        (uint32_t)(((int)cy + dy + (int)ny) % (int)ny);
                    uint32_t yb = zb + ncy * nx;
                    uint32_t a0, b0, a1 = 0u, b1 = 0u;
                    if (nx <= 3u) {
                        a0 = c->cstart[yb];
                        b0 = c->cstart[yb + nx];
                    } else if (cx > 0u && cx + 1u < nx) {
                        a0 = c->cstart[yb + cx - 1u];
                        b0 = c->cstart[yb + cx + 2u];
                    } else if (cx == 0u) {
                        a0 = c->cstart[yb];
                        b0 = c->cstart[yb + 2u];
                        a1 = c->cstart[yb + nx - 1u];
                        b1 = c->cstart[yb + nx];
                    } else {
                        a0 = c->cstart[yb];
                        b0 = c->cstart[yb + 1u];
                        a1 = c->cstart[yb + nx - 2u];
                        b1 = c->cstart[yb + nx];
                    }
                    for (int pass = 0; pass < 2; pass++) {
                        uint32_t j0 = pass == 0 ? a0 : a1;
                        uint32_t j1 = pass == 0 ? b0 : b1;
                        for (uint32_t j = j0; j < j1; j++) {
                            if (j == s) continue;
                            eam_vec4 qj = c->spos[j];
                            float dx = min_img_f(px - qj.x, lx, hlx);
                            float dyv = min_img_f(py - qj.y, ly, hly);
                            float dzv = min_img_f(pz - qj.z, lz, hlz);
                            float r2 = fmaf(dx, dx, fmaf(dyv, dyv, dzv * dzv));
                            if (r2 > 0.0f && r2 < rc2) {
                                float r = sqrtf(r2);
                                float pv = 0.0f, dpv = 0.0f, rv = 0.0f,
                                      drv = 0.0f;
                                eval_spline_val_deriv(c->phi_c, c->desc->n_r,
                                                      c->inv_dr, r, 0, &pv,
                                                      &dpv);
                                eval_spline_val_deriv(c->rho_c, c->desc->n_r,
                                                      c->inv_dr, r, 0, &rv,
                                                      &drv);
                                float gij = -(dpv + (fpi + qj.w) * drv) / r;
                                float lfx = gij * dx, lfy = gij * dyv,
                                      lfz = gij * dzv;
                                fx += lfx; fy += lfy; fz += lfz; epair += pv;
                                w0 += (double)dx * lfx; w1 += (double)dyv * lfy;
                                w2 += (double)dzv * lfz; w3 += (double)dx * lfy;
                                w4 += (double)dx * lfz; w5 += (double)dyv * lfz;
                            }
                        }
                    }
                }
            }
        }
        float ei = c->sFi[s] + 0.5f * epair;
        if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz) || !isfinite(ei)) {
            bad = 1;
        }
        c->sforce_e[s] = (eam_vec4){fx, fy, fz, ei};
    }
    c->part_vir[idx][0] = 0.5 * w0;
    c->part_vir[idx][1] = 0.5 * w1;
    c->part_vir[idx][2] = 0.5 * w2;
    c->part_vir[idx][3] = 0.5 * w3;
    c->part_vir[idx][4] = 0.5 * w4;
    c->part_vir[idx][5] = 0.5 * w5;
    if (bad) atomic_record_err(&c->err, BM_ERR_NONFINITE);
}

HIDDEN bm_status bm_mat_eam_pass2_range_cpu(
    const bm_mat_eam_desc *desc, const float *spos4, const float *sFi,
    const uint32_t *cstart, const float *phi_c4, const float *rho_c4,
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t s_lo, uint32_t s_hi,
    float *sforce_e4_out, double virial6_out[6], uint32_t threads)
{
    if (virial6_out != NULL) memset(virial6_out, 0, 6u * sizeof(double));
    if (s_lo >= s_hi) return BM_OK;
    eam_p2_ctx pc;
    memset(&pc, 0, sizeof pc);
    pc.desc = desc;
    pc.spos = (const eam_vec4 *)spos4;
    pc.sFi = sFi;
    pc.cstart = cstart;
    pc.phi_c = (const eam_vec4 *)phi_c4;
    pc.rho_c = (const eam_vec4 *)rho_c4;
    pc.sforce_e = (eam_vec4 *)sforce_e4_out;
    pc.nx = nx; pc.ny = ny; pc.nz = nz;
    pc.s_lo = s_lo; pc.s_hi = s_hi;
    pc.inv_dr = (float)(desc->n_r - 1u) / desc->r_cut;
    pc.rc2 = desc->r_cut * desc->r_cut;
    const uint32_t ch = pick_chunks(threads, (uint64_t)(s_hi - s_lo));
    bm_pool_run(eam_p2_worker, &pc, threads, ch);
    bm_status st = (bm_status)atomic_load_explicit(&pc.err, memory_order_relaxed);
    if (st == BM_OK && virial6_out != NULL) {
        for (uint32_t k = 0u; k < ch; k++) {
            for (int m = 0; m < 6; m++) virial6_out[m] += pc.part_vir[k][m];
        }
    }
    return st;
}

typedef struct eam_scat_ctx {
    const eam_vec4 *sfe;
    const uint32_t *sorig;
    float *force_out, *energy_out;
    uint32_t n;
} eam_scat_ctx;

static void eam_scat_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    eam_scat_ctx *c = (eam_scat_ctx *)arg;
    const uint32_t i0 = (uint32_t)(((uint64_t)c->n * idx) / chunks);
    const uint32_t i1 = (uint32_t)(((uint64_t)c->n * (idx + 1u)) / chunks);
    for (uint32_t s = i0; s < i1; s++) {
        uint32_t oi = c->sorig[s];
        eam_vec4 v = c->sfe[s];
        c->force_out[(size_t)oi * 3u + 0u] = v.x;
        c->force_out[(size_t)oi * 3u + 1u] = v.y;
        c->force_out[(size_t)oi * 3u + 2u] = v.z;
        c->energy_out[oi] = v.w;
    }
}

HIDDEN void bm_mat_eam_scatter_cpu(const float *sforce_e4,
                                   const uint32_t *sorig, float *force_out,
                                   float *energy_out, uint32_t n,
                                   uint32_t threads)
{
    eam_scat_ctx sc = {(const eam_vec4 *)sforce_e4, sorig, force_out,
                       energy_out, n};
    bm_pool_run(eam_scat_worker, &sc, threads, pick_chunks(threads, n));
}

bm_status bm_cpu_mat_eam_f32(const bm_mat_eam_desc *desc, const float *pos,
                             const float *phi_tab, const float *rho_tab,
                             const float *emb_tab, float *force_out,
                             float *energy_out, float *virial_out,
                             const bm_mat_params *params, bm_mat_info *info)
{
    bm_status st = bm_mat_eam_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_mat_params_check(params);
    if (st != BM_OK) return st;
    if (pos == NULL || phi_tab == NULL || rho_tab == NULL || emb_tab == NULL ||
        force_out == NULL || energy_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t N = desc->n_atoms;
    const size_t pos_b = N * 3u * sizeof(float);
    const size_t e_b = N * sizeof(float);
    ptr_span outs[3] = {{force_out, pos_b},
                        {energy_out, e_b},
                        {virial_out, virial_out != NULL ? 24u : 0u}};
    ptr_span ins[4] = {{pos, pos_b},
                       {phi_tab, (size_t)desc->n_r * 4u},
                       {rho_tab, (size_t)desc->n_r * 4u},
                       {emb_tab, (size_t)desc->n_rho * 4u}};
    if (check_ptr_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

    st = bm_mat_validate_eam(desc, pos, phi_tab, rho_tab, emb_tab);
    if (st != BM_OK) return st;

    uint32_t nx = 1u, ny = 1u, nz = 1u;
    bm_mat_eam_grid_dims(desc->box_x, desc->box_y, desc->box_z, desc->r_cut,
                         &nx, &ny, &nz);
    const uint32_t ncells = nx * ny * nz;
    float *phi_c = (float *)malloc((size_t)desc->n_r * 4u * sizeof(float));
    float *rho_c = (float *)malloc((size_t)desc->n_r * 4u * sizeof(float));
    float *emb_c = (float *)malloc((size_t)desc->n_rho * 4u * sizeof(float));
    float *spos = (float *)malloc(N * 4u * sizeof(float));
    float *sFi = (float *)malloc(N * sizeof(float));
    float *sfe = (float *)malloc(N * 4u * sizeof(float));
    uint32_t *sorig = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *cstart =
        (uint32_t *)malloc(((size_t)ncells + 1u) * sizeof(uint32_t));
    if (!phi_c || !rho_c || !emb_c || !spos || !sFi || !sfe || !sorig ||
        !cstart) {
        free(phi_c); free(rho_c); free(emb_c); free(spos); free(sFi);
        free(sfe); free(sorig); free(cstart);
        return BM_ERR_MEMORY;
    }

    bm_mat_eam_build_spline(phi_tab, desc->n_r, 1, phi_c);
    bm_mat_eam_build_spline(rho_tab, desc->n_r, 1, rho_c);
    bm_mat_eam_build_spline(emb_tab, desc->n_rho, 0, emb_c);
    st = bm_mat_eam_build_cells_cpu(pos, desc->n_atoms, desc->box_x,
                                    desc->box_y, desc->box_z, nx, ny, nz, spos,
                                    sorig, cstart);
    const uint32_t nt = resolve_threads(params, (uint64_t)N * 256ull);
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (st == BM_OK) {
        st = bm_mat_eam_pass1_range_cpu(desc, spos, sFi, cstart, rho_c, emb_c,
                                        nx, ny, nz, 0u, desc->n_atoms, nt);
    }
    if (st == BM_OK) {
        st = bm_mat_eam_pass2_range_cpu(desc, spos, sFi, cstart, phi_c, rho_c,
                                        nx, ny, nz, 0u, desc->n_atoms, sfe, vir,
                                        nt);
    }
    if (st == BM_OK) {
        bm_mat_eam_scatter_cpu(sfe, sorig, force_out, energy_out, desc->n_atoms,
                               nt);
        if (virial_out != NULL) {
            for (int m = 0; m < 6; m++) {
                virial_out[m] = (float)vir[m];
                if (!isfinite(virial_out[m])) st = BM_ERR_NONFINITE;
            }
        }
    }
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = N;
        vec_rms_peak(force_out, N * 3u, &info->output_rms, &info->output_peak);
        double etot = 0.0, mf = 0.0;
        for (size_t i = 0u; i < N; i++) {
            etot += (double)energy_out[i];
            double fx = force_out[i * 3u + 0u], fy = force_out[i * 3u + 1u],
                   fz = force_out[i * 3u + 2u];
            double fm = sqrt(fx * fx + fy * fy + fz * fz);
            if (fm > mf) mf = fm;
        }
        info->total_energy = etot;
        for (int m = 0; m < 6; m++) info->virial[m] = vir[m];
        info->max_force = mf;
    }

    free(phi_c); free(rho_c); free(emb_c); free(spos); free(sFi);
    free(sfe); free(sorig); free(cstart);
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 6: Isotropic Debye Scattering Powder XRD Intensity Profile
// ---------------------------------------------------------------------------

static inline uint32_t xrd_pair_idx(uint32_t a, uint32_t b, uint32_t S)
{
    if (a > b) {
        uint32_t t = a;
        a = b;
        b = t;
    }
    return a * S - (a * (a - 1u)) / 2u + (b - a);
}

HIDDEN bm_status bm_mat_validate_xrd(const bm_mat_xrd_desc *desc,
                                     const float *pos, const uint32_t *species,
                                     const float *form_factors,
                                     const float *q_vals)
{
    int has_nf = 0, has_rng = 0;
    if (!check_finite_f32(pos, (size_t)desc->n_atoms * 3u)) has_nf = 1;
    if (!check_finite_f32(form_factors, (size_t)desc->n_species * desc->n_q)) {
        has_nf = 1;
    }
    for (uint32_t k = 0u; k < desc->n_q; k++) {
        if (!isfinite(q_vals[k])) has_nf = 1;
        else if (q_vals[k] < 0.0f) has_rng = 1;
    }
    if (species != NULL) {
        for (uint32_t i = 0u; i < desc->n_atoms; i++) {
            if (species[i] >= desc->n_species) has_rng = 1;
        }
    }
    if (has_nf) return BM_ERR_NONFINITE;
    if (has_rng) return BM_ERR_RANGE;
    return BM_OK;
}

static inline float sinc_f32(float x)
{
    if (isnan(x)) return NAN;
    if (isinf(x)) return 0.0f;
    float ax = fabsf(x);
    if (ax < 1e-3f) {
        float x2 = x * x;
        return 1.0f - x2 * ((1.0f / 6.0f) - x2 * (1.0f / 120.0f));
    }
    return sinf(x) / x;
}

static inline float xrd_norm3_safe(float dx, float dy, float dz)
{
    float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (isfinite(r2) && r2 > 0.0f) return sqrtf(r2);
    float ax = fabsf(dx), ay = fabsf(dy), az = fabsf(dz);
    float mx = fmaxf(ax, fmaxf(ay, az));
    if (mx == 0.0f || !isfinite(mx)) return mx;
    float sx = dx / mx, sy = dy / mx, sz = dz / mx;
    return mx * sqrtf(fmaf(sx, sx, fmaf(sy, sy, sz * sz)));
}

typedef struct xrd_dir_ctx {
    const bm_mat_xrd_desc *desc;
    const float *pos, *ff, *q_vals;
    const uint32_t *species;
    float *out;
    uint32_t q_lo, q_hi;
    _Atomic int err;
} xrd_dir_ctx;

static void xrd_direct_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    xrd_dir_ctx *c = (xrd_dir_ctx *)arg;
    const uint32_t span = c->q_hi - c->q_lo;
    const uint32_t lo = c->q_lo + (uint32_t)(((uint64_t)span * idx) / chunks);
    const uint32_t hi =
        c->q_lo + (uint32_t)(((uint64_t)span * (idx + 1u)) / chunks);
    const uint32_t N = c->desc->n_atoms;
    const uint32_t Q = c->desc->n_q;
    const uint32_t S = c->desc->n_species;
    int bad = 0;

    // Precompute species counts once per worker (S <= 16).
    uint32_t sp_cnt[BM_MAT_MAX_XRD_SPECIES] = {0};
    if (c->species == NULL) {
        sp_cnt[0] = N;
    } else {
        for (uint32_t i = 0u; i < N; i++) sp_cnt[c->species[i]]++;
    }

    for (uint32_t iq = lo; iq < hi; iq++) {
        const float q = c->q_vals[iq];
        double self = 0.0;
        float fq[BM_MAT_MAX_XRD_SPECIES];
        for (uint32_t s = 0u; s < S; s++) {
            fq[s] = c->ff[(size_t)s * Q + iq];
            self += (double)sp_cnt[s] * (double)fq[s] * (double)fq[s];
        }
        double pair_sum = 0.0;
        const float32x4_t vq = vdupq_n_f32(q);
        const float32x4_t v_eps = vdupq_n_f32(1e-3f);
        const float32x4_t v_one = vdupq_n_f32(1.0f);
        const float32x4_t v_c1 = vdupq_n_f32(1.0f / 6.0f);
        const float32x4_t v_c2 = vdupq_n_f32(1.0f / 120.0f);
        const float32x4_t v_hi = vdupq_n_f32(1e5f);
        const uint32x4_t exp_m = vdupq_n_u32(0x7f800000u);

        if (q == 0.0f) {
            double sum_f = 0.0;
            for (uint32_t s = 0u; s < S; s++) {
                sum_f += (double)sp_cnt[s] * (double)fq[s];
            }
            float val = (float)(sum_f * sum_f);
            if (!isfinite(val)) bad = 1;
            c->out[iq] = val;
            continue;
        }

        for (uint32_t i = 0u; i < N; i++) {
            const float xi = c->pos[(size_t)i * 3u + 0u];
            const float yi = c->pos[(size_t)i * 3u + 1u];
            const float zi = c->pos[(size_t)i * 3u + 2u];
            const float fi = fq[c->species ? c->species[i] : 0u];
            const float32x4_t vxi = vdupq_n_f32(xi);
            const float32x4_t vyi = vdupq_n_f32(yi);
            const float32x4_t vzi = vdupq_n_f32(zi);
            float acc_i = 0.0f;
            uint32_t j = i + 1u;
            if (S == 1u) {
                float32x4_t vacc = vdupq_n_f32(0.0f);
                for (; j + 4u <= N; j += 4u) {
                    float32x4x3_t pj = vld3q_f32(c->pos + (size_t)j * 3u);
                    float32x4_t dx = vsubq_f32(vxi, pj.val[0]);
                    float32x4_t dy = vsubq_f32(vyi, pj.val[1]);
                    float32x4_t dz = vsubq_f32(vzi, pj.val[2]);
                    float32x4_t r2 = vfmaq_f32(
                        vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                    uint32x4_t r2_nf = vceqq_u32(
                        vandq_u32(vreinterpretq_u32_f32(r2), exp_m), exp_m);
                    float32x4_t r = vsqrtq_f32(r2);
                    float32x4_t qr = vmulq_f32(vq, r);
                    uint32x4_t qr_big = vcgtq_f32(qr, v_hi);
                    uint32x4_t qr_nf = vceqq_u32(
                        vandq_u32(vreinterpretq_u32_f32(qr), exp_m), exp_m);
                    if (vmaxvq_u32(vorrq_u32(vorrq_u32(r2_nf, qr_big), qr_nf)) !=
                        0u) {
                        for (uint32_t k = 0u; k < 4u; k++) {
                            float dxk = xi - c->pos[(size_t)(j + k) * 3u + 0u];
                            float dyk = yi - c->pos[(size_t)(j + k) * 3u + 1u];
                            float dzk = zi - c->pos[(size_t)(j + k) * 3u + 2u];
                            acc_i += sinc_f32(q * xrd_norm3_safe(dxk, dyk, dzk));
                        }
                        continue;
                    }
                    uint32x4_t small = vcltq_f32(qr, v_eps);
                    float32x4_t qr2 = vmulq_f32(qr, qr);
                    float32x4_t t_sinc = vfmsq_f32(
                        v_one, qr2, vfmsq_f32(v_c1, qr2, v_c2));
                    float32x4_t safe_qr = vbslq_f32(small, v_one, qr);
                    float32x4_t g_sinc =
                        vdivq_f32(neon_sinf4(safe_qr), safe_qr);
                    vacc = vaddq_f32(vacc, vbslq_f32(small, t_sinc, g_sinc));
                }
                acc_i += vaddvq_f32(vacc);
                for (; j < N; j++) {
                    float dx = xi - c->pos[(size_t)j * 3u + 0u];
                    float dy = yi - c->pos[(size_t)j * 3u + 1u];
                    float dz = zi - c->pos[(size_t)j * 3u + 2u];
                    acc_i += sinc_f32(q * xrd_norm3_safe(dx, dy, dz));
                }
                pair_sum += (double)fi * (double)fq[0] * (double)acc_i;
            } else {
                for (; j < N; j++) {
                    float dx = xi - c->pos[(size_t)j * 3u + 0u];
                    float dy = yi - c->pos[(size_t)j * 3u + 1u];
                    float dz = zi - c->pos[(size_t)j * 3u + 2u];
                    float r = xrd_norm3_safe(dx, dy, dz);
                    float fj = fq[c->species[j]];
                    pair_sum += (double)fi * (double)fj * (double)sinc_f32(q * r);
                }
            }
        }
        float val = (float)(self + 2.0 * pair_sum);
        if (!isfinite(val)) bad = 1;
        c->out[iq] = val;
    }
    if (bad) atomic_record_err(&c->err, BM_ERR_NONFINITE);
}

HIDDEN bm_status bm_mat_cpu_xrd_direct_range(
    const bm_mat_xrd_desc *desc, const float *pos, const uint32_t *species,
    const float *form_factors, const float *q_vals, uint32_t q_lo,
    uint32_t q_hi, float *intensity_out, uint32_t threads)
{
    if (q_lo >= q_hi) return BM_OK;
    xrd_dir_ctx dc = {desc, pos, form_factors, q_vals, species,
                      intensity_out, q_lo, q_hi, 0};
    bm_pool_run(xrd_direct_worker, &dc, threads,
                pick_chunks(threads, (uint64_t)(q_hi - q_lo)));
    return (bm_status)atomic_load_explicit(&dc.err, memory_order_relaxed);
}

typedef struct xrd_hist_ctx {
    const float *pos;
    const uint32_t *species;
    uint32_t N, S, n_pairs, nb, row_lo, row_hi;
    float r_max, inv_dr;
    uint64_t *part_hists[BM_POOL_MAX_CHUNKS];
    _Atomic int err;
} xrd_hist_ctx;

static void xrd_hist_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    xrd_hist_ctx *c = (xrd_hist_ctx *)arg;
    const uint32_t N = c->N, S = c->S, nb = c->nb;
    const uint32_t stride = nb + 1u;
    const size_t hlen = (size_t)c->n_pairs * stride;
    uint64_t *h = (uint64_t *)calloc(hlen, sizeof(uint64_t));
    if (h == NULL) {
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }
    c->part_hists[idx] = h;

    // Equal-pair triangular partitioning of [row_lo, row_hi).
    const double r_lo_rem = (double)(N - c->row_lo);
    const double r_hi_rem = (double)(N - c->row_hi);
    const double area_tot = r_lo_rem * r_lo_rem - r_hi_rem * r_hi_rem;
    const double a0 = r_lo_rem * r_lo_rem - area_tot * ((double)idx / chunks);
    const double a1 =
        r_lo_rem * r_lo_rem - area_tot * ((double)(idx + 1u) / chunks);
    uint32_t i0 = (idx == 0u) ? c->row_lo : (N - (uint32_t)llround(sqrt(fmax(0.0, a0))));
    uint32_t i1 = (idx + 1u == chunks)
                      ? c->row_hi
                      : (N - (uint32_t)llround(sqrt(fmax(0.0, a1))));
    if (i0 < c->row_lo) i0 = c->row_lo;
    if (i1 > c->row_hi) i1 = c->row_hi;

    const float rmax2 = c->r_max * c->r_max;
    const int fast_r2 = (rmax2 > 1e-30f && isfinite(rmax2));
    const float f_nb = (float)nb;
    const float32x4_t v_rmax2 = vdupq_n_f32(rmax2);
    const float32x4_t v_invdr = vdupq_n_f32(c->inv_dr);

    if (!fast_r2) {
        const float inv_rmax = 1.0f / c->r_max;
        for (uint32_t i = i0; i < i1; i++) {
            const float xi = c->pos[(size_t)i * 3u + 0u];
            const float yi = c->pos[(size_t)i * 3u + 1u];
            const float zi = c->pos[(size_t)i * 3u + 2u];
            const uint32_t si = c->species ? c->species[i] : 0u;
            const uint32_t si_cl = si < S ? si : 0u;
            for (uint32_t j = i + 1u; j < N; j++) {
                float dx = xi - c->pos[(size_t)j * 3u + 0u];
                float dy = yi - c->pos[(size_t)j * 3u + 1u];
                float dz = zi - c->pos[(size_t)j * 3u + 2u];
                float r = xrd_norm3_safe(dx, dy, dz);
                if (r <= c->r_max) {
                    float u = isfinite(inv_rmax) ? ((r * inv_rmax) * f_nb)
                                                 : ((r / c->r_max) * f_nb);
                    uint32_t m;
                    float frac;
                    if (!(u < f_nb)) {
                        m = nb - 1u;
                        frac = 1.0f;
                    } else if (u <= 0.0f) {
                        m = 0u;
                        frac = 0.0f;
                    } else {
                        m = (uint32_t)u;
                        frac = u - (float)m;
                    }
                    uint32_t w1 =
                        (uint32_t)(frac * (float)MAT_XRD_WSCALE + 0.5f);
                    if (w1 > MAT_XRD_WSCALE) w1 = MAT_XRD_WSCALE;
                    uint64_t *hp = h;
                    if (S > 1u) {
                        uint32_t sj = c->species[j];
                        if (sj >= S) sj = 0u;
                        uint32_t pid =
                            (S == 2u) ? (si_cl + sj) : xrd_pair_idx(si_cl, sj, S);
                        hp = h + (size_t)pid * stride;
                    }
                    hp[m] += (uint64_t)(MAT_XRD_WSCALE - w1);
                    hp[m + 1u] += (uint64_t)w1;
                }
            }
        }
        return;
    }

    for (uint32_t i = i0; i < i1; i++) {
        const float xi = c->pos[(size_t)i * 3u + 0u];
        const float yi = c->pos[(size_t)i * 3u + 1u];
        const float zi = c->pos[(size_t)i * 3u + 2u];
        const uint32_t si = c->species ? c->species[i] : 0u;
        const float32x4_t vxi = vdupq_n_f32(xi);
        const float32x4_t vyi = vdupq_n_f32(yi);
        const float32x4_t vzi = vdupq_n_f32(zi);
        uint32_t j = i + 1u;
        if (S == 1u) {
            for (; j + 4u <= N; j += 4u) {
                float32x4x3_t pj = vld3q_f32(c->pos + (size_t)j * 3u);
                float32x4_t dx = vsubq_f32(vxi, pj.val[0]);
                float32x4_t dy = vsubq_f32(vyi, pj.val[1]);
                float32x4_t dz = vsubq_f32(vzi, pj.val[2]);
                float32x4_t r2 =
                    vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                uint32x4_t ok = vcleq_f32(r2, v_rmax2);
                if (vmaxvq_u32(ok) != 0u) {
                    float32x4_t u = vmulq_f32(vsqrtq_f32(r2), v_invdr);
                    float ua[4];
                    uint32_t oka[4];
                    vst1q_f32(ua, u);
                    vst1q_u32(oka, ok);
                    for (int k = 0; k < 4; k++) {
                        if (!oka[k]) continue;
                        uint32_t m;
                        float frac;
                        if (!(ua[k] < f_nb)) {
                            m = nb - 1u;
                            frac = 1.0f;
                        } else if (ua[k] <= 0.0f) {
                            m = 0u;
                            frac = 0.0f;
                        } else {
                            m = (uint32_t)ua[k];
                            frac = ua[k] - (float)m;
                        }
                        uint32_t w1 = (uint32_t)(frac * (float)MAT_XRD_WSCALE +
                                                 0.5f);
                        if (w1 > MAT_XRD_WSCALE) w1 = MAT_XRD_WSCALE;
                        h[m] += (uint64_t)(MAT_XRD_WSCALE - w1);
                        h[m + 1u] += (uint64_t)w1;
                    }
                }
            }
            for (; j < N; j++) {
                float dx = xi - c->pos[(size_t)j * 3u + 0u];
                float dy = yi - c->pos[(size_t)j * 3u + 1u];
                float dz = zi - c->pos[(size_t)j * 3u + 2u];
                float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                if (r2 <= rmax2) {
                    float u = sqrtf(r2) * c->inv_dr;
                    uint32_t m;
                    float frac;
                    if (!(u < f_nb)) {
                        m = nb - 1u;
                        frac = 1.0f;
                    } else if (u <= 0.0f) {
                        m = 0u;
                        frac = 0.0f;
                    } else {
                        m = (uint32_t)u;
                        frac = u - (float)m;
                    }
                    uint32_t w1 =
                        (uint32_t)(frac * (float)MAT_XRD_WSCALE + 0.5f);
                    if (w1 > MAT_XRD_WSCALE) w1 = MAT_XRD_WSCALE;
                    h[m] += (uint64_t)(MAT_XRD_WSCALE - w1);
                    h[m + 1u] += (uint64_t)w1;
                }
            }
        } else {
            const uint32_t si_cl = si < S ? si : 0u;
            for (; j + 4u <= N; j += 4u) {
                float32x4x3_t pj = vld3q_f32(c->pos + (size_t)j * 3u);
                float32x4_t dx = vsubq_f32(vxi, pj.val[0]);
                float32x4_t dy = vsubq_f32(vyi, pj.val[1]);
                float32x4_t dz = vsubq_f32(vzi, pj.val[2]);
                float32x4_t r2 =
                    vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                uint32x4_t ok = vcleq_f32(r2, v_rmax2);
                if (vmaxvq_u32(ok) != 0u) {
                    float32x4_t u = vmulq_f32(vsqrtq_f32(r2), v_invdr);
                    float ua[4];
                    uint32_t oka[4];
                    vst1q_f32(ua, u);
                    vst1q_u32(oka, ok);
                    for (int k = 0; k < 4; k++) {
                        if (!oka[k]) continue;
                        uint32_t m;
                        float frac;
                        if (!(ua[k] < f_nb)) {
                            m = nb - 1u;
                            frac = 1.0f;
                        } else if (ua[k] <= 0.0f) {
                            m = 0u;
                            frac = 0.0f;
                        } else {
                            m = (uint32_t)ua[k];
                            frac = ua[k] - (float)m;
                        }
                        uint32_t w1 = (uint32_t)(frac * (float)MAT_XRD_WSCALE +
                                                 0.5f);
                        if (w1 > MAT_XRD_WSCALE) w1 = MAT_XRD_WSCALE;
                        uint32_t sj = c->species[j + (uint32_t)k];
                        if (sj >= S) sj = 0u;
                        uint32_t pid =
                            (S == 2u) ? (si_cl + sj) : xrd_pair_idx(si_cl, sj, S);
                        uint64_t *hp = h + (size_t)pid * stride;
                        hp[m] += (uint64_t)(MAT_XRD_WSCALE - w1);
                        hp[m + 1u] += (uint64_t)w1;
                    }
                }
            }
            for (; j < N; j++) {
                float dx = xi - c->pos[(size_t)j * 3u + 0u];
                float dy = yi - c->pos[(size_t)j * 3u + 1u];
                float dz = zi - c->pos[(size_t)j * 3u + 2u];
                float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                if (r2 <= rmax2) {
                    float u = sqrtf(r2) * c->inv_dr;
                    uint32_t m;
                    float frac;
                    if (!(u < f_nb)) {
                        m = nb - 1u;
                        frac = 1.0f;
                    } else if (u <= 0.0f) {
                        m = 0u;
                        frac = 0.0f;
                    } else {
                        m = (uint32_t)u;
                        frac = u - (float)m;
                    }
                    uint32_t w1 =
                        (uint32_t)(frac * (float)MAT_XRD_WSCALE + 0.5f);
                    if (w1 > MAT_XRD_WSCALE) w1 = MAT_XRD_WSCALE;
                    uint32_t sj = c->species[j];
                    if (sj >= S) sj = 0u;
                    uint32_t pid =
                        (S == 2u) ? (si_cl + sj) : xrd_pair_idx(si_cl, sj, S);
                    uint64_t *hp = h + (size_t)pid * stride;
                    hp[m] += (uint64_t)(MAT_XRD_WSCALE - w1);
                    hp[m + 1u] += (uint64_t)w1;
                }
            }
        }
    }
}

HIDDEN bm_status bm_mat_cpu_xrd_hist_rows(const bm_mat_xrd_desc *desc,
                                          const float *pos,
                                          const uint32_t *species,
                                          uint32_t row_lo, uint32_t row_hi,
                                          uint64_t *hist_out, uint32_t threads)
{
    const uint32_t nb = desc->n_bins == 0u ? 4096u : desc->n_bins;
    const uint32_t S = desc->n_species;
    const uint32_t n_pairs = (S * (S + 1u)) / 2u;
    const size_t hlen = (size_t)n_pairs * ((size_t)nb + 1u);
    memset(hist_out, 0, hlen * sizeof(uint64_t));
    if (row_lo >= row_hi) return BM_OK;
    xrd_hist_ctx hc;
    memset(&hc, 0, sizeof hc);
    hc.pos = pos;
    hc.species = species;
    hc.N = desc->n_atoms;
    hc.S = S;
    hc.n_pairs = n_pairs;
    hc.nb = nb;
    hc.row_lo = row_lo;
    hc.row_hi = row_hi;
    hc.r_max = desc->r_max;
    hc.inv_dr = (float)nb / desc->r_max;
    const uint32_t ch = pick_chunks(threads, (uint64_t)(row_hi - row_lo));
    bm_pool_run(xrd_hist_worker, &hc, threads, ch);
    bm_status st = (bm_status)atomic_load_explicit(&hc.err, memory_order_relaxed);
    for (uint32_t k = 0u; k < ch; k++) {
        if (hc.part_hists[k] != NULL) {
            if (st == BM_OK) {
                for (size_t b = 0u; b < hlen; b++) {
                    hist_out[b] += hc.part_hists[k][b];
                }
            }
            free(hc.part_hists[k]);
        }
    }
    return st;
}

typedef struct xrd_ft_ctx {
    const bm_mat_xrd_desc *desc;
    const uint32_t *sp_cnt;
    const float *ff, *q_vals;
    const float *hist_f; // [n_pairs * (nb + 1)]
    float *out;
    uint32_t nb;
    float dr;
    _Atomic int err;
} xrd_ft_ctx;

static void xrd_ft_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    xrd_ft_ctx *c = (xrd_ft_ctx *)arg;
    const uint32_t Q = c->desc->n_q, S = c->desc->n_species;
    const uint32_t nb = c->nb, stride = nb + 1u;
    const uint32_t q0 = (uint32_t)(((uint64_t)Q * idx) / chunks);
    const uint32_t q1 = (uint32_t)(((uint64_t)Q * (idx + 1u)) / chunks);
    const float dr = c->dr;
    const float32x4_t v_eps = vdupq_n_f32(1e-3f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_c1 = vdupq_n_f32(1.0f / 6.0f);
    const float32x4_t v_c2 = vdupq_n_f32(1.0f / 120.0f);
    const float32x4_t v_0123 = {0.0f, 1.0f, 2.0f, 3.0f};
    int bad = 0;

    for (uint32_t iq = q0; iq < q1; iq++) {
        const float q = c->q_vals[iq];
        double self = 0.0;
        float fq[BM_MAT_MAX_XRD_SPECIES];
        for (uint32_t s = 0u; s < S; s++) {
            fq[s] = c->ff[(size_t)s * Q + iq];
            self += (double)c->sp_cnt[s] * (double)fq[s] * (double)fq[s];
        }
        double pair_sum = 0.0;
        const float qdr = q * dr;
        const int use_neon_ft =
            (q > 0.0f && isfinite(qdr) && qdr * (float)nb <= 1e5f);
        const float32x4_t v_qdr = vdupq_n_f32(qdr);
        for (uint32_t a = 0u; a < S; a++) {
            for (uint32_t b = a; b < S; b++) {
                const uint32_t pid = xrd_pair_idx(a, b, S);
                const float *hp = c->hist_f + (size_t)pid * stride;
                double sub = 0.0;
                if (q == 0.0f) {
                    for (uint32_t m = 0u; m < stride; m++) {
                        sub += (double)hp[m];
                    }
                } else if (use_neon_ft) {
                    float32x4_t vacc = vdupq_n_f32(0.0f);
                    uint32_t m = 0u;
                    for (; m + 4u <= stride; m += 4u) {
                        float32x4_t vh = vld1q_f32(hp + m);
                        float32x4_t vm =
                            vaddq_f32(vdupq_n_f32((float)m), v_0123);
                        float32x4_t qr = vmulq_f32(v_qdr, vm);
                        uint32x4_t small = vcltq_f32(qr, v_eps);
                        float32x4_t qr2 = vmulq_f32(qr, qr);
                        float32x4_t t_sinc = vfmsq_f32(
                            v_one, qr2, vfmsq_f32(v_c1, qr2, v_c2));
                        float32x4_t safe_qr = vbslq_f32(small, v_one, qr);
                        float32x4_t g_sinc =
                            vdivq_f32(neon_sinf4(safe_qr), safe_qr);
                        vacc = vfmaq_f32(vacc, vh,
                                         vbslq_f32(small, t_sinc, g_sinc));
                    }
                    sub = (double)vaddvq_f32(vacc);
                    for (; m < stride; m++) {
                        sub += (double)hp[m] * (double)sinc_f32(qdr * (float)m);
                    }
                } else {
                    for (uint32_t m = 0u; m < stride; m++) {
                        float qr = (m == 0u) ? 0.0f : (q * ((float)m * dr));
                        sub += (double)hp[m] * (double)sinc_f32(qr);
                    }
                }
                pair_sum += (double)fq[a] * (double)fq[b] * sub;
            }
        }
        float val = (float)(self + 2.0 * pair_sum);
        if (!isfinite(val)) bad = 1;
        c->out[iq] = val;
    }
    if (bad) atomic_record_err(&c->err, BM_ERR_NONFINITE);
}

HIDDEN bm_status bm_mat_cpu_xrd_hist_to_iq(
    const bm_mat_xrd_desc *desc, const uint32_t *species,
    const float *form_factors, const float *q_vals, const uint64_t *hist64,
    float *intensity_out, uint32_t threads)
{
    const uint32_t nb = desc->n_bins == 0u ? 4096u : desc->n_bins;
    const uint32_t S = desc->n_species;
    const uint32_t n_pairs = (S * (S + 1u)) / 2u;
    const size_t hlen = (size_t)n_pairs * ((size_t)nb + 1u);
    float *hist_f = (float *)malloc(hlen * sizeof(float));
    if (hist_f == NULL) return BM_ERR_MEMORY;
    const double inv_ws = 1.0 / (double)MAT_XRD_WSCALE;
    for (size_t i = 0u; i < hlen; i++) hist_f[i] = (float)((double)hist64[i] * inv_ws);
    uint32_t sp_cnt[BM_MAT_MAX_XRD_SPECIES] = {0};
    if (species == NULL) {
        sp_cnt[0] = desc->n_atoms;
    } else {
        for (uint32_t i = 0u; i < desc->n_atoms; i++) sp_cnt[species[i]]++;
    }
    xrd_ft_ctx fc = {desc, sp_cnt, form_factors, q_vals, hist_f,
                     intensity_out, nb, desc->r_max / (float)nb, 0};
    bm_pool_run(xrd_ft_worker, &fc, threads, pick_chunks(threads, desc->n_q));
    free(hist_f);
    return (bm_status)atomic_load_explicit(&fc.err, memory_order_relaxed);
}

bm_status bm_cpu_mat_debye_xrd_f32(const bm_mat_xrd_desc *desc,
                                   const float *pos, const uint32_t *species,
                                   const float *form_factors,
                                   const float *q_vals, float *intensity_out,
                                   const bm_mat_params *params,
                                   bm_mat_info *info)
{
    bm_status st = bm_mat_xrd_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_mat_params_check(params);
    if (st != BM_OK) return st;
    if (pos == NULL || form_factors == NULL || q_vals == NULL ||
        intensity_out == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->n_species > 1u && species == NULL) return BM_ERR_ARG;
    const size_t pos_b = (size_t)desc->n_atoms * 3u * sizeof(float);
    const size_t sp_b =
        species != NULL ? ((size_t)desc->n_atoms * sizeof(uint32_t)) : 0u;
    const size_t ff_b =
        (size_t)desc->n_species * desc->n_q * sizeof(float);
    const size_t q_b = (size_t)desc->n_q * sizeof(float);
    ptr_span outs[1] = {{intensity_out, q_b}};
    ptr_span ins[4] = {{pos, pos_b}, {species, sp_b}, {form_factors, ff_b},
                       {q_vals, q_b}};
    if (check_ptr_overlaps(outs, 1u, ins, 4u)) return BM_ERR_ARG;

    st = bm_mat_validate_xrd(desc, pos, species, form_factors, q_vals);
    if (st != BM_OK) return st;

    const uint32_t nt = resolve_threads(
        params, (uint64_t)desc->n_atoms * desc->n_atoms);
    if (desc->method == BM_MAT_XRD_DIRECT) {
        st = bm_mat_cpu_xrd_direct_range(desc, pos, species, form_factors,
                                         q_vals, 0u, desc->n_q, intensity_out,
                                         nt);
    } else {
        const uint32_t nb = desc->n_bins == 0u ? 4096u : desc->n_bins;
        const uint32_t n_pairs =
            (desc->n_species * (desc->n_species + 1u)) / 2u;
        const size_t hlen = (size_t)n_pairs * ((size_t)nb + 1u);
        uint64_t *hist = (uint64_t *)malloc(hlen * sizeof(uint64_t));
        if (hist == NULL) return BM_ERR_MEMORY;
        st = bm_mat_cpu_xrd_hist_rows(desc, pos, species, 0u, desc->n_atoms,
                                      hist, nt);
        if (st == BM_OK) {
            st = bm_mat_cpu_xrd_hist_to_iq(desc, species, form_factors, q_vals,
                                           hist, intensity_out, nt);
        }
        free(hist);
    }
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->n_q;
        vec_rms_peak(intensity_out, desc->n_q, &info->output_rms,
                     &info->output_peak);
        double pk = -DBL_MAX;
        for (uint32_t k = 0u; k < desc->n_q; k++) {
            if ((double)intensity_out[k] > pk) pk = (double)intensity_out[k];
        }
        info->peak_intensity = pk;
        info->zero_q_intensity = (double)intensity_out[0];
    }
    return BM_OK;
}
